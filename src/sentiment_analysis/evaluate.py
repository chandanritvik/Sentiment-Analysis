"""Evaluation metrics with an emphasis on imbalance-aware reporting.

Accuracy alone is misleading on this dataset: a constant "always 5 stars"
predictor scores ~56%.  Every report here therefore includes the majority-class
baseline, macro-F1, per-class recall, and a confusion matrix, plus PR-AUC for
the binary task (far more informative than ROC-AUC under 88/12 imbalance).
"""

from __future__ import annotations

import json
from typing import Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    roc_auc_score,
)

from . import config


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        "threshold": round(float(threshold), 4),
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "precision_pos": round(float(precision[1]), 4),
        "recall_pos": round(float(recall[1]), 4),
        "f1_pos": round(float(f1[1]), 4),
        "precision_neg": round(float(precision[0]), 4),
        "recall_neg": round(float(recall[0]), 4),
        "f1_neg": round(float(f1[0]), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))), 4),
        "support": {"negative": int(support[0]), "positive": int(support[1])},
        "confusion_matrix": cm.tolist(),
        "baseline_always_positive": round(float((y_true == 1).mean()), 4),
        "baseline_accuracy": round(float(max((y_true == 1).mean(), (y_true == 0).mean())), 4),
    }


def multiclass_metrics(y_true, y_pred, labels=(1, 2, 3, 4, 5)) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    report = classification_report(
        y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "quadratic_weighted_kappa": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4),
        "per_class": {
            str(k): {m: round(float(v[m]), 4) for m in ("precision", "recall", "f1-score")}
            | {"support": int(v["support"])}
            for k, v in report.items()
            if k.isdigit()
        },
        "confusion_matrix": cm.tolist(),
        "baseline_accuracy": round(float(np.bincount(y_true).max() / len(y_true)), 4),
    }


def ordinal_metrics(y_true, y_pred_continuous) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred_continuous, dtype=float)
    rounded = np.clip(np.rint(pred), 1, 5)
    return {
        "n": int(len(y_true)),
        "mae": round(float(mean_absolute_error(y_true, pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, pred))), 4),
        "accuracy_rounded": round(float(accuracy_score(y_true, rounded)), 4),
        "quadratic_weighted_kappa": round(
            float(cohen_kappa_score(y_true, rounded, weights="quadratic")), 4
        ),
        "off_by_at_most_one": round(float((np.abs(y_true - rounded) <= 1).mean()), 4),
    }


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true,
    y_pred,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = config.SEED,
) -> dict:
    """Percentile bootstrap confidence interval for a scalar metric."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            stats.append(metric(y_true[idx], y_pred[idx]))
        except ValueError:
            continue
    stats = np.asarray(stats)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"mean": round(float(stats.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def save_metrics(metrics: dict, path=None) -> None:
    path = path or config.METRICS_PATH
    path.write_text(json.dumps(metrics, indent=2) + "\n")


def load_metrics(path=None) -> dict:
    path = path or config.METRICS_PATH
    return json.loads(path.read_text())
