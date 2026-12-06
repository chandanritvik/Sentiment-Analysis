"""Command-line entry point.

    python -m sentiment_analysis.cli eda
    python -m sentiment_analysis.cli train
    python -m sentiment_analysis.cli multiclass
    python -m sentiment_analysis.cli aspects
    python -m sentiment_analysis.cli all --transformer
    python -m sentiment_analysis.cli predict --text "love this dress"
"""

from __future__ import annotations

import argparse
import json

from . import config


def _load_df():
    from .data import load_clean

    return load_clean()


def cmd_eda(_args):
    from . import pipeline

    pipeline.run_eda(_load_df())


def cmd_train(_args):
    from . import pipeline

    metrics = pipeline.run_binary(_load_df())
    _merge_metrics({"binary": metrics})


def cmd_multiclass(_args):
    from . import pipeline

    metrics = pipeline.run_multiclass(_load_df())
    _merge_metrics({"multiclass": metrics})


def cmd_aspects(args):
    from . import pipeline

    metrics = pipeline.run_aspects(_load_df(), max_reviews=args.max_reviews)
    _merge_metrics({"aspects": metrics})


def cmd_all(args):
    from . import pipeline

    pipeline.run_all(
        use_transformer=args.transformer,
        transformer_samples=args.transformer_samples,
        transformer_epochs=args.transformer_epochs,
        aspects_max=args.aspects_max,
    )


def cmd_predict(args):
    from .modeling import ModelBundle
    from .preprocess import clean_for_tfidf

    pointer = json.loads((config.ARTIFACTS_DIR / "best_model.json").read_text())
    bundle = ModelBundle.load(config.ARTIFACTS_DIR / f"{pointer['name']}.joblib")
    cleaned = clean_for_tfidf(args.text)
    prob = float(bundle.predict_proba([cleaned])[0, 1])
    label = "positive" if prob >= bundle.threshold else "negative"

    from .aspects import analyze_review

    print(json.dumps(
        {
            "text": args.text,
            "model": pointer["name"],
            "threshold": bundle.threshold,
            "positive_probability": round(prob, 4),
            "label": label,
            "aspects": analyze_review(
                args.text, classifier=bundle.pipeline, threshold=bundle.threshold
            )["aspects"],
        },
        indent=2,
    ))


def _merge_metrics(update: dict) -> None:
    from . import evaluate

    existing = {}
    if config.METRICS_PATH.exists():
        try:
            existing = evaluate.load_metrics()
        except json.JSONDecodeError:
            existing = {}
    existing.update(update)
    evaluate.save_metrics(existing)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sentiment_analysis", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("eda", help="generate EDA figures and a summary").set_defaults(func=cmd_eda)
    sub.add_parser("train", help="train and evaluate binary models").set_defaults(func=cmd_train)
    sub.add_parser("multiclass", help="train the 5-class and ordinal models").set_defaults(func=cmd_multiclass)

    a = sub.add_parser("aspects", help="run the aspect-based analysis")
    a.add_argument("--max-reviews", type=int, default=None)
    a.set_defaults(func=cmd_aspects)

    all_p = sub.add_parser("all", help="run the whole pipeline")
    all_p.add_argument("--transformer", action="store_true", help="also fine-tune DistilBERT")
    all_p.add_argument("--transformer-samples", type=int, default=None)
    all_p.add_argument("--transformer-epochs", type=int, default=2)
    all_p.add_argument("--aspects-max", type=int, default=None)
    all_p.set_defaults(func=cmd_all)

    pr = sub.add_parser("predict", help="score a single review")
    pr.add_argument("--text", required=True)
    pr.set_defaults(func=cmd_predict)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
