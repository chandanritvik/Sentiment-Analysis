from sentiment_analysis.aspects import (
    analyze_review,
    aspect_label,
    detect_aspects,
)


class _StubClassifier:
    """Tiny stand-in for a trained model: negative on 'small'/'cheap'."""

    def predict_proba(self, texts):
        import numpy as np

        p = np.array([0.05 if ("small" in t or "cheap" in t) else 0.95 for t in texts])
        return np.column_stack([1 - p, p])


def test_detects_sizing():
    found = detect_aspects("This dress runs small and the waist is tight.")
    assert "fit_sizing" in found


def test_detects_fabric():
    found = detect_aspects("The fabric felt cheap and the seams fell apart.")
    assert "fabric_quality" in found


def test_detects_multiple_aspects():
    found = detect_aspects("Cute style but the material is scratchy and overpriced.")
    assert {"style_look", "fabric_quality", "value_price"} <= set(found)


def test_no_false_positive_on_unrelated_text():
    found = detect_aspects("The package arrived on Tuesday.")
    assert "fit_sizing" not in found


def test_analyze_review_shape():
    result = analyze_review("Love the color, but it runs small and feels cheap.")
    assert set(result) == {"overall_score", "overall_sentiment", "aspects", "scorer"}
    assert result["scorer"] == "vader"
    assert "fit_sizing" in result["aspects"]
    for aspect in result["aspects"].values():
        assert aspect["sentiment"] in {"positive", "negative", "neutral"}
        assert aspect["evidence"]


def test_mixed_sentence_keeps_aspect_polarity():
    result = analyze_review(
        "Cute dress, but it runs small and the fabric feels cheap.",
        classifier=_StubClassifier(),
        threshold=0.5,
    )
    assert result["scorer"] == "model"
    assert result["aspects"]["style_look"]["sentiment"] == "positive"
    assert result["aspects"]["fit_sizing"]["sentiment"] == "negative"
    assert result["aspects"]["fabric_quality"]["sentiment"] == "negative"


def test_aspect_labels_are_human_readable():
    assert aspect_label("fit_sizing") == "Fit & sizing"
