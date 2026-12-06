"""Model interpretability: global coefficients and per-review token attribution."""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline


def _final_estimator(pipeline: Pipeline):
    clf = pipeline.named_steps["clf"]
    # Unwrap CalibratedClassifierCV so we can read linear coefficients.
    if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        inner = clf.calibrated_classifiers_[0]
        for attr in ("estimator", "base_estimator"):
            if hasattr(inner, attr):
                return getattr(inner, attr)
    return clf


def top_coefficients(pipeline: Pipeline, n: int = 20) -> dict[str, list[tuple[str, float]]]:
    """Most positive / negative tokens for a binary linear model."""
    vec: "TfidfVectorizer" = pipeline.named_steps["tfidf"]
    clf = _final_estimator(pipeline)
    if not hasattr(clf, "coef_"):
        return {"positive": [], "negative": []}
    coef = clf.coef_.ravel()
    names = vec.get_feature_names_out()
    order = np.argsort(coef)
    negative = [(names[i], round(float(coef[i]), 4)) for i in order[:n]]
    positive = [(names[i], round(float(coef[i]), 4)) for i in order[::-1][:n]]
    return {"positive": positive, "negative": negative}


def explain_text(pipeline: Pipeline, text: str, n: int = 10) -> dict:
    """Per-token contribution to the positive-class score for one review.

    Contribution = tf-idf weight x coefficient.  This is a linear-model
    explanation, not a causal one, but it is exact for the model shown.
    """
    vec: "TfidfVectorizer" = pipeline.named_steps["tfidf"]
    clf = _final_estimator(pipeline)
    if not hasattr(clf, "coef_"):
        return {"positive": [], "negative": []}

    row = vec.transform([text])
    coef = clf.coef_.ravel()
    names = vec.get_feature_names_out()
    contrib = row.toarray().ravel() * coef

    nz = np.flatnonzero(contrib)
    if len(nz) == 0:
        return {"positive": [], "negative": []}
    order = nz[np.argsort(contrib[nz])]
    negative = [(names[i], round(float(contrib[i]), 4)) for i in order[:n]]
    positive = [(names[i], round(float(contrib[i]), 4)) for i in order[::-1][:n]]
    return {"positive": positive, "negative": negative}


def log_odds_ratio(texts, labels, n: int = 15) -> dict[int, list[tuple[str, float]]]:
    """Monroe et al. log-odds ratio with an informative Dirichlet prior.

    Shows which words are distinctive of each star rating, which is more
    informative than a word cloud shared across all reviews.
    """
    from collections import Counter

    labels = np.asarray(labels)
    classes = sorted(set(labels.tolist()))
    counts = {c: Counter() for c in classes}
    for text, y in zip(texts, labels):
        counts[int(y)].update(text.split())

    vocab = set().union(*[set(c) for c in counts.values()])
    totals = {c: sum(counts[c].values()) for c in classes}
    prior = 0.5
    prior_total = prior * len(vocab)

    out: dict[int, list[tuple[str, float]]] = {}
    for c in classes:
        others = [o for o in classes if o != c]
        other_counts = Counter()
        for o in others:
            other_counts.update(counts[o])
        other_total = sum(other_counts.values())
        scores = []
        for w in vocab:
            a = counts[c][w] + prior
            b = other_counts[w] + prior
            p1 = a / (totals[c] + prior_total)
            p2 = b / (other_total + prior_total)
            delta = np.log(p1 / (1 - p1)) - np.log(p2 / (1 - p2))
            var = 1 / a + 1 / b
            scores.append((w, float(delta / np.sqrt(var))))
        scores.sort(key=lambda kv: kv[1], reverse=True)
        out[c] = [(w, round(s, 3)) for w, s in scores[:n]]
    return out
