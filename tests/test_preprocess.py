from sentiment_analysis.preprocess import (
    clean_for_tfidf,
    clean_for_transformer,
    normalize_text,
    split_clauses,
    split_sentences,
    vader_sentiment,
)


def test_normalize_lowercases_and_strips_noise():
    out = normalize_text("<b>LOVE</b> this DRESS!!! 100% yes http://x.co")
    assert out == out.lower()
    assert "100" not in out
    assert "http" not in out
    assert "!" not in out
    assert "love" in out and "dress" in out


def test_normalize_collapses_repeated_chars():
    assert "soo" in normalize_text("sooooo good")


def test_clean_for_tfidf_returns_string_without_digits():
    out = clean_for_tfidf("I bought 2 dresses and they fit great!")
    assert isinstance(out, str)
    assert "2" not in out
    assert "dress" in out


def test_clean_for_transformer_preserves_case():
    out = clean_for_transformer("Love <b>This</b> Dress")
    assert "Love" in out and "This" in out
    assert "<b>" not in out


def test_split_sentences():
    sents = split_sentences("It was great. The fit was off! Would not buy again.")
    assert len(sents) == 3


def test_split_clauses_handles_contrast():
    clauses = split_clauses("Cute dress, but it runs small and the fabric feels cheap")
    assert clauses[0] == "Cute dress"
    assert any("runs small" in c for c in clauses)


def test_vader_returns_bounded_float():
    score = vader_sentiment("I absolutely love this dress")
    assert isinstance(score, float)
    assert -1.0 <= score <= 1.0
