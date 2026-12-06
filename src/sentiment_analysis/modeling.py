"""Sparse-text models, threshold tuning, and persistence.

All models operate on text that has already been through
:func:`sentiment_analysis.preprocess.clean_for_tfidf`.  The orchestrator cleans
each review once and reuses the result across every model, which keeps the
comparison apples-to-apples and the runtime sane.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(**config.TFIDF_KWARGS)


def build_binary_models() -> dict[str, Pipeline]:
    """Return the untrained candidate models for binary sentiment."""
    return {
        "logreg": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        C=4.0, max_iter=3000, class_weight="balanced", solver="liblinear"
                    ),
                ),
            ]
        ),
        "calibrated_logreg": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LogisticRegression(
                            C=4.0, max_iter=3000, class_weight="balanced", solver="liblinear"
                        ),
                        method="sigmoid",
                        cv=3,
                    ),
                ),
            ]
        ),
        "linear_svc": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                ("clf", LinearSVC(C=1.0, class_weight="balanced")),
            ]
        ),
        "complement_nb": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                ("clf", ComplementNB(alpha=0.5)),
            ]
        ),
        "sgd_log": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    SGDClassifier(
                        loss="log_loss",
                        penalty="l2",
                        alpha=1e-5,
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=config.SEED,
                    ),
                ),
            ]
        ),
    }


def build_multiclass_models() -> dict[str, Pipeline]:
    """Return models for the full 1-5 star task."""
    return {
        "logreg_5class": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        C=4.0, max_iter=3000, class_weight="balanced", solver="lbfgs"
                    ),
                ),
            ]
        ),
    }


def build_ordinal_regressor() -> Pipeline:
    """Ridge regression on the 1-5 scale; predictions are rounded at eval time."""
    return Pipeline(
        [
            ("tfidf", build_vectorizer()),
            ("clf", Ridge(alpha=1.0)),
        ]
    )


def scores(model: Pipeline, texts) -> np.ndarray:
    """Return a positive-class score in [0, 1] for any of the candidates."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(texts)[:, 1]
    decision = model.decision_function(texts)
    # Map arbitrary margins to (0, 1) for thresholding; ranking is preserved.
    return 1.0 / (1.0 + np.exp(-decision))


def tune_threshold(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Pick the probability threshold that maximises positive-class F1."""
    from sklearn.metrics import f1_score

    candidates = np.unique(np.round(scores, 4))
    if len(candidates) > 500:
        candidates = np.quantile(scores, np.linspace(0.01, 0.99, 500))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        f1 = f1_score(y, (scores >= t).astype(int), pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def cross_val_scores(model: Pipeline, texts, y, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold positive-class scores (used for honest threshold tuning)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    if hasattr(model, "predict_proba"):
        return cross_val_predict(model, texts, y, cv=cv, method="predict_proba")[:, 1]
    return cross_val_predict(model, texts, y, cv=cv, method="decision_function")


@dataclass
class ModelBundle:
    """A fitted model plus the metadata needed to use it safely."""

    name: str
    pipeline: Pipeline
    threshold: float = 0.5
    metadata: dict = field(default_factory=dict)

    def predict(self, texts) -> np.ndarray:
        return (scores(self.pipeline, texts) >= self.threshold).astype(int)

    def predict_proba(self, texts) -> np.ndarray:
        s = scores(self.pipeline, texts)
        return np.column_stack([1 - s, s])

    def save(self, path=None):
        path = path or config.ARTIFACTS_DIR / f"{self.name}.joblib"
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path) -> "ModelBundle":
        return joblib.load(path)
