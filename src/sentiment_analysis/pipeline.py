"""End-to-end orchestration: EDA, model training, evaluation and reporting."""

from __future__ import annotations

import json
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from . import config, evaluate, explain, plots
from .aspects import aspect_frame
from .data import load_clean, make_binary, make_ordinal
from .modeling import (
    ModelBundle,
    build_binary_models,
    build_multiclass_models,
    build_ordinal_regressor,
    scores,
    tune_threshold,
)
from .preprocess import clean_for_tfidf, clean_for_transformer


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _split(texts, y):
    """Stratified 70 / 10 / 20 train / val / test split."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED
    )
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=config.VAL_SIZE / (1 - config.TEST_SIZE),
        stratify=y_tr, random_state=config.SEED,
    )
    return X_tr, X_va, X_te, np.asarray(y_tr), np.asarray(y_va), np.asarray(y_te)


def _clean_all(texts):
    return [clean_for_tfidf(t) for t in tqdm(texts, desc="cleaning", leave=False)]


# --------------------------------------------------------------------------
# EDA
# --------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> dict:
    print("EDA ...", flush=True)
    plots.rating_distribution(df)
    plots.rating_by_department(df)
    plots.review_length(df)
    plots.binary_balance(make_binary(df))
    plots.wordcloud_by_rating(df)

    summary = {
        "n_reviews": int(len(df)),
        "n_duplicates_removed": int(df.attrs.get("duplicates_removed", 0)),
        "rating_counts": {str(k): int(v) for k, v in df["rating"].value_counts().sort_index().items()},
        "median_words": int(df["n_words"].median()),
        "p90_words": int(df["n_words"].quantile(0.9)),
        "recommended_rate": round(float(df["Recommended IND"].mean()), 4),
        "departments": {str(k): int(v) for k, v in df["Department Name"].value_counts().items()},
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# --------------------------------------------------------------------------
# Binary sentiment
# --------------------------------------------------------------------------
def run_binary(df: pd.DataFrame, save: bool = True) -> dict:
    print("\nBinary sentiment ...", flush=True)
    bdf = make_binary(df)
    texts = _clean_all(bdf["text"].tolist())
    y = bdf["sentiment"].to_numpy()

    X_tr, X_va, X_te, y_tr, y_va, y_te = _split(texts, y)
    print(f"train={len(y_tr)} val={len(y_va)} test={len(y_te)}", flush=True)

    # Majority-class baseline.
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    dummy_prob = dummy.predict_proba(X_te)[:, 1]
    baseline = {
        "accuracy": round(float((dummy.predict(X_te) == y_te).mean()), 4),
        "macro_f1": round(float(f1_score(y_te, dummy.predict(X_te), average="macro")), 4),
    }

    results: dict[str, dict] = {}
    bundles: dict[str, ModelBundle] = {}
    for name, pipe in build_binary_models().items():
        t0 = time.time()
        pipe.fit(X_tr, y_tr)
        val_scores = scores(pipe, X_va)
        threshold, _ = tune_threshold(val_scores, y_va)
        test_scores = scores(pipe, X_te)
        metrics = evaluate.binary_metrics(y_te, test_scores, threshold)
        metrics["val_macro_f1"] = evaluate.binary_metrics(y_va, val_scores, threshold)["macro_f1"]
        metrics["fit_seconds"] = round(time.time() - t0, 1)
        results[name] = metrics
        bundles[name] = ModelBundle(name=name, pipeline=pipe, threshold=threshold,
                                    metadata={"task": "binary", "n_train": int(len(y_tr))})
        print(f"  {name:20s} acc={metrics['accuracy']:.3f} macroF1={metrics['macro_f1']:.3f} "
              f"pr_auc={metrics['pr_auc']:.3f} thr={threshold:.3f} ({metrics['fit_seconds']}s)", flush=True)

    # Model selection happens on the validation split, never on test.
    best_name = max(results, key=lambda n: results[n]["val_macro_f1"])
    best = bundles[best_name]
    best_test = scores(best.pipeline, X_te)
    y_pred = (best_test >= best.threshold).astype(int)

    ci = evaluate.bootstrap_ci(
        lambda a, b: f1_score(a, b, average="macro"), y_te, y_pred
    )

    # Figures for the winner.
    plots.confusion(
        np.array(results[best_name]["confusion_matrix"]),
        ["negative", "positive"],
        f"{best_name} (threshold={best.threshold:.2f})",
        "05_confusion_binary.png",
    )
    plots.calibration(y_te, best_test, f"Calibration - {best_name}")
    plots.model_comparison(results)

    top = explain.top_coefficients(best.pipeline, n=20)
    log_odds = explain.log_odds_ratio(X_tr, y_tr, n=15)
    plots.distinctive_words(log_odds, labels={0: "negative", 1: "positive"})
    example = explain.explain_text(best.pipeline, X_te[0])
    plots.token_importance(example)

    if save:
        best.save()
        (config.ARTIFACTS_DIR / "best_model.json").write_text(
            json.dumps({"name": best_name, "threshold": round(float(best.threshold), 4)}, indent=2)
        )

    return {
        "task": "binary",
        "n_total": int(len(y)),
        "splits": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
        "positive_rate": round(float(y.mean()), 4),
        "baseline_majority": baseline,
        "models": results,
        "best_model": best_name,
        "best_threshold": round(float(best.threshold), 4),
        "macro_f1_ci95": ci,
        "top_coefficients": top,
        "log_odds": {str(k): v for k, v in log_odds.items()},
        "example_explanation": example,
    }


# --------------------------------------------------------------------------
# Full 1-5 star task
# --------------------------------------------------------------------------
def run_multiclass(df: pd.DataFrame) -> dict:
    print("\nFive-class rating ...", flush=True)
    odf = make_ordinal(df)
    texts = _clean_all(odf["text"].tolist())
    y = odf["rating"].to_numpy()  # 1..5
    X_tr, X_va, X_te, y_tr, y_va, y_te = _split(texts, y)

    out: dict[str, dict] = {}

    clf = build_multiclass_models()["logreg_5class"]
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    out["logreg_5class"] = evaluate.multiclass_metrics(y_te, pred)
    plots.confusion(
        np.array(out["logreg_5class"]["confusion_matrix"]),
        ["1", "2", "3", "4", "5"],
        "5-class logistic regression",
        "06_confusion_multiclass.png",
    )

    reg = build_ordinal_regressor()
    reg.fit(X_tr, y_tr)
    reg_pred = reg.predict(X_te)
    out["ridge_ordinal"] = evaluate.ordinal_metrics(y_te, reg_pred)
    out["ridge_ordinal"]["note"] = "treats stars as a continuous ordinal target"

    print(f"  logreg_5class acc={out['logreg_5class']['accuracy']:.3f} "
          f"macroF1={out['logreg_5class']['macro_f1']:.3f} "
          f"QWK={out['logreg_5class']['quadratic_weighted_kappa']:.3f}", flush=True)
    print(f"  ridge_ordinal MAE={out['ridge_ordinal']['mae']:.3f} "
          f"QWK={out['ridge_ordinal']['quadratic_weighted_kappa']:.3f}", flush=True)

    return {"task": "multiclass", "n_total": int(len(y)), "models": out}


# --------------------------------------------------------------------------
# Aspect-based analysis
# --------------------------------------------------------------------------
def _load_best_bundle():
    """Load the persisted best binary model, if one exists."""
    from .modeling import ModelBundle

    pointer_path = config.ARTIFACTS_DIR / "best_model.json"
    if not pointer_path.exists():
        return None
    try:
        pointer = json.loads(pointer_path.read_text())
        return ModelBundle.load(config.ARTIFACTS_DIR / f"{pointer['name']}.joblib")
    except Exception:  # pragma: no cover - corrupt/missing artifact
        return None


def run_aspects(df: pd.DataFrame, max_reviews: int | None = None) -> dict:
    print("\nAspect analysis ...", flush=True)
    frame = df if max_reviews is None else df.sample(max_reviews, random_state=config.SEED)
    rows = list(zip(frame["text"].tolist(), frame["rating"].tolist()))

    bundle = _load_best_bundle()
    classifier = bundle.pipeline if bundle else None
    threshold = bundle.threshold if bundle else 0.5
    scorer = "model" if classifier is not None else "vader"
    print(f"  aspect sentiment scorer: {scorer}", flush=True)

    records = aspect_frame(
        tqdm(rows, desc="aspects", leave=False), classifier=classifier, threshold=threshold
    )
    adf = pd.DataFrame(records)
    if adf.empty:
        return {"task": "aspects", "note": "no aspects detected"}

    reviews_per_rating = frame["rating"].value_counts().sort_index()

    agg = (
        adf.groupby(["aspect", "aspect_label"])
        .agg(
            mentions=("review_id", "nunique"),
            negative_rate=("sentiment", lambda s: round(float((s == "negative").mean()), 4)),
            positive_rate=("sentiment", lambda s: round(float((s == "positive").mean()), 4)),
            mean_score=("score", lambda s: round(float(s.mean()), 4)),
            mean_rating=("rating", lambda s: round(float(s.mean()), 4)),
        )
        .reset_index()
        .sort_values("mentions", ascending=False)
    )

    # Share of reviews at each rating that mention an aspect.
    mention_counts = (
        adf.pivot_table(index="aspect_label", columns="rating", values="review_id", aggfunc="count")
        .fillna(0)
        .reindex(columns=reviews_per_rating.index, fill_value=0)
    )
    share = mention_counts.div(reviews_per_rating, axis=1) * 100

    # Complaints: negative-sentiment rate among low-star mentions only.
    low = adf[adf["rating"] <= config.NEGATIVE_MAX]
    low_counts = low.groupby("aspect_label").size()
    low_neg = low.groupby("aspect_label")["sentiment"].apply(
        lambda s: round(float((s == "negative").mean()), 4)
    )
    if len(low_neg) == 0:
        low_neg = pd.Series(dtype=float)

    examples = {
        label: grp["example"].head(2).tolist()
        for label, grp in low[low["sentiment"] == "negative"].groupby("aspect_label")
    }

    plots.aspect_mention_share(share)
    plots.aspect_negative_rate(low_neg, low_counts)

    corr = {
        str(a): round(float(adf.loc[adf["aspect"] == a, "score"].corr(
            adf.loc[adf["aspect"] == a, "rating"])), 4)
        for a in agg["aspect"]
    }

    summary = {
        "task": "aspects",
        "scorer": scorer,
        "n_reviews": int(len(frame)),
        "n_mentions": int(len(adf)),
        "reviews_per_rating": {str(k): int(v) for k, v in reviews_per_rating.items()},
        "aspects": agg.to_dict(orient="records"),
        "mention_share_by_rating": {
            label: {str(k): round(float(v), 2) for k, v in row.items()}
            for label, row in share.iterrows()
        },
        "low_star_negative_rate": {k: float(v) for k, v in low_neg.items()},
        "low_star_mentions": {k: int(v) for k, v in low_counts.items()},
        "complaint_examples": examples,
        "score_rating_correlation": corr,
    }
    print(agg.to_string(index=False), flush=True)
    return summary


# --------------------------------------------------------------------------
# Optional transformer
# --------------------------------------------------------------------------
def run_transformer(df: pd.DataFrame, max_samples: int | None = None, epochs: int = 2) -> dict:
    from . import transformer

    print("\nTransformer baseline ...", flush=True)
    bdf = make_binary(df)
    if max_samples:
        bdf = bdf.sample(min(max_samples, len(bdf)), random_state=config.SEED)
    texts = [clean_for_transformer(t) for t in bdf["text"].tolist()]
    y = bdf["sentiment"].to_numpy()
    X_tr, X_va, X_te, y_tr, y_va, y_te = _split(texts, y)

    t0 = time.time()
    info = transformer.train(X_tr, y_tr, X_va, y_va, epochs=epochs)
    prob = transformer.score_texts(X_te, info["output_dir"])
    metrics = evaluate.binary_metrics(y_te, prob, 0.5)
    metrics["fit_seconds"] = round(time.time() - t0, 1)
    plots.calibration(y_te, prob, "Calibration - DistilBERT", "07_calibration_transformer.png")
    print(f"  distilbert acc={metrics['accuracy']:.3f} macroF1={metrics['macro_f1']:.3f} "
          f"pr_auc={metrics['pr_auc']:.3f}", flush=True)
    return {"task": "transformer", "n_total": int(len(y)), "train": info, "metrics": metrics}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def write_results(metrics: dict) -> None:
    b = metrics.get("binary", {})
    m = metrics.get("multiclass", {}).get("models", {})
    a = metrics.get("aspects", {})

    lines = ["# Results", "", "Auto-generated by `python -m sentiment_analysis.cli all`.", ""]

    if b:
        lines += [
            "## Binary sentiment (negative 1-2★ vs positive 4-5★)",
            "",
            f"- Reviews: **{b['n_total']:,}** (positive rate {b['positive_rate']:.1%})",
            f"- Split: train {b['splits']['train']:,} / val {b['splits']['val']:,} / test {b['splits']['test']:,}",
            f"- Majority-class baseline: accuracy {b['baseline_majority']['accuracy']:.3f}, "
            f"macro-F1 {b['baseline_majority']['macro_f1']:.3f}",
            "",
            "| Model | Acc | Macro-F1 | F1 (neg) | F1 (pos) | PR-AUC | ROC-AUC | Brier |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, r in b["models"].items():
            lines.append(
                f"| {name} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['f1_neg']:.3f} | "
                f"{r['f1_pos']:.3f} | {r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['brier']:.3f} |"
            )
        ci = b["macro_f1_ci95"]
        lines += [
            "",
            f"**Best model:** `{b['best_model']}` (threshold {b['best_threshold']:.3f}), "
            f"macro-F1 95% bootstrap CI [{ci['lo']:.3f}, {ci['hi']:.3f}].",
            "",
        ]

    if m:
        lines += ["## Five-class rating", ""]
        r = m.get("logreg_5class", {})
        if r:
            lines += [
                f"- Accuracy **{r['accuracy']:.3f}**, macro-F1 **{r['macro_f1']:.3f}**, "
                f"quadratic weighted kappa **{r['quadratic_weighted_kappa']:.3f}**",
                f"- Majority-class baseline accuracy: {r['baseline_accuracy']:.3f}",
                "",
                "| Class | Precision | Recall | F1 | Support |",
                "|---|---|---|---|---|",
            ]
            for k, v in r["per_class"].items():
                lines.append(f"| {int(k)}★ | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1-score']:.3f} | {v['support']} |")
            lines.append("")
        o = m.get("ridge_ordinal", {})
        if o:
            lines += [
                f"Ordinal ridge regression: MAE **{o['mae']:.3f}**, QWK **{o['quadratic_weighted_kappa']:.3f}**, "
                f"within one star {o['off_by_at_most_one']:.1%}.",
                "",
            ]

    if a.get("aspects"):
        low_neg = a.get("low_star_negative_rate", {})
        lines += [
            "## Aspect-based analysis",
            "",
            f"- Reviews analysed: **{a['n_reviews']:,}**; review-aspect pairs: **{a['n_mentions']:,}**",
            "",
            "| Aspect | Reviews mentioning | Mean rating | % negative in 1-2★ reviews |",
            "|---|---|---|---|",
        ]
        for row in a["aspects"]:
            neg = low_neg.get(row["aspect_label"])
            neg_s = f"{neg:.0%}" if neg is not None else "–"
            lines.append(
                f"| {row['aspect_label']} | {row['mentions']:,} | {row['mean_rating']:.2f} | {neg_s} |"
            )

        share = a.get("mention_share_by_rating", {})
        if share:
            lines += [
                "",
                "**Share of reviews mentioning each aspect, by star rating (%)**",
                "",
                "| Aspect | 1★ | 2★ | 3★ | 4★ | 5★ |",
                "|---|---|---|---|---|---|",
            ]
            for label, by_rating in share.items():
                cells = " | ".join(f"{by_rating.get(k, 0):.0f}" for k in ("1", "2", "3", "4", "5"))
                lines.append(f"| {label} | {cells} |")

        examples = a.get("complaint_examples", {})
        if examples:
            lines += ["", "**Example complaints from 1-2★ reviews**", ""]
            for label, ex in examples.items():
                lines.append(f"- *{label}*: “{ex[0].strip()}”")

        lines += ["", "Aspect-score vs star-rating correlation: "
                  + ", ".join(f"{k} {v:+.2f}" for k, v in a.get("score_rating_correlation", {}).items()), ""]

    t = metrics.get("transformer")
    if t:
        r = t["metrics"]
        lines += [
            "## Transformer baseline (DistilBERT)",
            "",
            f"- Accuracy {r['accuracy']:.3f}, macro-F1 {r['macro_f1']:.3f}, "
            f"PR-AUC {r['pr_auc']:.3f}, fit {r['fit_seconds']}s",
            "",
        ]

    config.RESULTS_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {config.RESULTS_PATH}", flush=True)


# --------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------
def run_all(use_transformer: bool = False, transformer_samples: int | None = None,
            transformer_epochs: int = 2, aspects_max: int | None = None) -> dict:
    t0 = time.time()
    df = load_clean()
    metrics = {"eda": run_eda(df)}
    metrics["binary"] = run_binary(df)
    metrics["multiclass"] = run_multiclass(df)
    metrics["aspects"] = run_aspects(df, max_reviews=aspects_max)
    if use_transformer:
        metrics["transformer"] = run_transformer(
            df, max_samples=transformer_samples, epochs=transformer_epochs
        )
    metrics["runtime_seconds"] = round(time.time() - t0, 1)

    evaluate.save_metrics(metrics)
    write_results(metrics)
    print(f"\ndone in {metrics['runtime_seconds']}s", flush=True)
    return metrics
