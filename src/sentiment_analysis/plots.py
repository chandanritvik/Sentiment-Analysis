"""All figures are written to ``reports/figures`` as PNGs (headless-safe)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from . import config  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = sns.color_palette("deep")


def _save(fig, name: str) -> Path:
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def rating_distribution(df, name="01_rating_distribution.png"):
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df["rating"].value_counts().sort_index()
    pct = counts / counts.sum() * 100
    bars = ax.bar(counts.index.astype(str), counts.values, color=PALETTE[0])
    for bar, p in zip(bars, pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{p:.1f}%",
                ha="center", va="bottom", fontsize=9)
    ax.set_title("Rating distribution (n=%d)" % len(df))
    ax.set_xlabel("stars")
    ax.set_ylabel("reviews")
    return _save(fig, name)


def rating_by_department(df, name="02_rating_by_department.png"):
    ct = (
        df.groupby(["Department Name", "rating"]).size().rename("n").reset_index()
    )
    ct["share"] = ct.groupby("Department Name")["n"].transform(lambda s: s / s.sum() * 100)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=ct, x="Department Name", y="share", hue="rating", ax=ax, palette="viridis")
    ax.set_ylabel("% of reviews in department")
    ax.set_title("Rating mix by department")
    ax.legend(title="stars", ncol=5, fontsize=8)
    return _save(fig, name)


def review_length(df, name="03_review_length.png"):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(np.clip(df["n_words"], 0, 400), bins=50, ax=ax, color=PALETTE[0])
    ax.set_title("Review length (words, clipped at 400)")
    ax.set_xlabel("words")
    return _save(fig, name)


def binary_balance(df, name="04_binary_balance.png"):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["sentiment"].map({0: "negative (1-2 stars)", 1: "positive (4-5 stars)"}).value_counts()
    ax.bar(counts.index, counts.values, color=[PALETTE[3], PALETTE[2]])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / counts.sum() * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_title("Binary task class balance")
    ax.set_ylabel("reviews")
    return _save(fig, name)


def confusion(cm, labels, title, name):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
    return _save(fig, name)


def calibration(y_true, y_prob, title, name="08_calibration.png"):
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    ax.plot(mean_pred, frac_pos, "o-", label="model")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed positive rate")
    ax.set_title(title)
    ax.legend()
    return _save(fig, name)


def model_comparison(results: dict, name="09_model_comparison.png"):
    names = list(results)
    acc = [results[n]["accuracy"] for n in names]
    f1 = [results[n]["macro_f1"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, acc, 0.4, label="accuracy", color=PALETTE[0])
    ax.bar(x + 0.2, f1, 0.4, label="macro-F1", color=PALETTE[2])
    ax.axhline(results[names[0]]["baseline_accuracy"], ls="--", color="black",
               label="majority baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison (binary sentiment)")
    ax.legend()
    return _save(fig, name)


def aspect_negative_rate(neg_rate, counts, name="11_aspect_negative_rate.png"):
    """Bar chart of negative-sentiment rate, restricted to low-star reviews."""
    order = neg_rate.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(order.index, order.values * 100, color=PALETTE[3])
    for i, (label, v) in enumerate(order.items()):
        ax.text(v * 100, i, f" {v:.0%}  (n={int(counts[label]):,})", va="center", fontsize=9)
    ax.set_xlim(0, max(order.values) * 100 * 1.35 + 1)
    ax.set_xlabel("% of low-star (1-2) mentions that are negative")
    ax.set_title("What do unhappy customers complain about?")
    return _save(fig, name)


def aspect_mention_share(share, name="10_aspect_mentions_by_rating.png"):
    """Heatmap: share of reviews at each rating that mention each aspect."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sns.heatmap(share, annot=True, fmt=".0f", cmap="rocket_r", ax=ax,
                cbar_kws={"label": "% of reviews at that rating"})
    ax.set_xlabel("star rating")
    ax.set_ylabel("")
    ax.set_title("Aspect mentions by rating (% of reviews mentioning the aspect)")
    return _save(fig, name)


def distinctive_words(log_odds: dict, labels: dict | None = None, name="12_distinctive_words.png"):
    classes = sorted(log_odds)
    fig, axes = plt.subplots(1, len(classes), figsize=(3.6 * len(classes), 4.2), sharey=False)
    if len(classes) == 1:
        axes = [axes]
    for ax, c in zip(axes, classes):
        words = log_odds[c][:10][::-1]
        names = [w for w, _ in words]
        vals = [s for _, s in words]
        ax.barh(names, vals, color=PALETTE[0])
        ax.set_title((labels or {}).get(c, f"{c + 1} star"))
        ax.tick_params(labelsize=8)
    fig.suptitle("Distinctive words (log-odds ratio)", y=1.02)
    return _save(fig, name)


def wordcloud_by_rating(df, name="13_wordclouds.png", max_words=120):
    from wordcloud import STOPWORDS, WordCloud

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    for ax, rating in zip(axes, sorted(df["rating"].unique())):
        text = " ".join(df.loc[df["rating"] == rating, "text"].astype(str))
        wc = WordCloud(width=500, height=400, background_color="white",
                       stopwords=set(STOPWORDS), max_words=max_words,
                       colormap="viridis", random_state=config.SEED).generate(text)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(f"{rating} stars (n={int((df['rating'] == rating).sum()):,})")
        ax.axis("off")
    return _save(fig, name)


def token_importance(explanation: dict, name="14_token_importance.png"):
    items = [(w, s, "positive") for w, s in explanation["positive"][:10]]
    items += [(w, s, "negative") for w, s in explanation["negative"][:10]]
    if not items:
        return None
    labels = [w for w, _, _ in items][::-1]
    vals = [s for _, s, _ in items][::-1]
    colors = ["#2a9d8f" if t == "positive" else "#e76f51" for _, _, t in items][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(labels, vals, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Token contributions for one review")
    ax.set_xlabel("tf-idf weight x coefficient")
    return _save(fig, name)
