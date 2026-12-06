import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sentiment_analysis.evaluate import (
    binary_metrics,
    bootstrap_ci,
    multiclass_metrics,
    ordinal_metrics,
)
from sentiment_analysis.modeling import ModelBundle, scores, tune_threshold


@pytest.fixture
def toy():
    texts = [
        "love it great dress",
        "beautiful and comfortable",
        "excellent quality love",
        "amazing fit perfect",
        "terrible cheap fabric",
        "awful fit returned it",
        "hate the material ugly",
        "poor quality disappointed",
    ]
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())])
    pipe.fit(texts, y)
    return pipe, texts, y


def test_scores_are_probabilities(toy):
    pipe, texts, _ = toy
    s = scores(pipe, texts)
    assert s.shape == (len(texts),)
    assert np.all((s >= 0) & (s <= 1))


def test_tune_threshold_returns_unit_interval(toy):
    pipe, texts, y = toy
    thr, f1 = tune_threshold(scores(pipe, texts), y)
    assert 0 <= thr <= 1
    assert 0 <= f1 <= 1


def test_model_bundle_roundtrip(toy, tmp_path):
    pipe, texts, y = toy
    bundle = ModelBundle(name="toy", pipeline=pipe, threshold=0.5)
    path = bundle.save(tmp_path / "toy.joblib")
    loaded = ModelBundle.load(path)
    assert loaded.threshold == 0.5
    assert loaded.predict(texts).shape == (len(texts),)
    assert loaded.predict_proba(texts).shape == (len(texts), 2)


def test_binary_metrics_keys():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.1, 0.2, 0.9, 0.8, 0.4, 0.3])
    m = binary_metrics(y, p, 0.5)
    for key in ("accuracy", "macro_f1", "pr_auc", "roc_auc", "brier", "confusion_matrix"):
        assert key in m
    assert m["n"] == 6


def test_multiclass_qwk():
    y = np.array([0, 1, 2, 3, 4, 4])
    m = multiclass_metrics(y, y)
    assert m["accuracy"] == 1.0
    assert m["quadratic_weighted_kappa"] == 1.0


def test_ordinal_metrics():
    y = np.array([1, 2, 3, 4, 5])
    m = ordinal_metrics(y, np.array([1.1, 2.2, 3.4, 3.8, 4.9]))
    assert m["mae"] < 0.5
    assert m["off_by_at_most_one"] == 1.0


def test_bootstrap_ci_bounds():
    from sklearn.metrics import f1_score

    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    p = np.array([0, 1, 0, 0, 1, 1, 1, 0])
    ci = bootstrap_ci(lambda a, b: f1_score(a, b, average="macro"), y, p, n_boot=100)
    assert ci["lo"] <= ci["mean"] <= ci["hi"]
