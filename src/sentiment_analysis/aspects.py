"""Aspect extraction and aspect-level sentiment.

Reviews are split into sentences, each sentence is tagged with the product
aspects it mentions using a curated lexicon, and VADER provides a sentiment
score for the sentences belonging to each aspect.  This turns "this review is
2 stars" into "this review is negative *about sizing*", which is the question a
merchandiser actually cares about.

The lexicon is intentionally explicit and auditable -- it is a domain prior, not
a learned model -- and every pattern is a compiled word-boundary regex.
"""

from __future__ import annotations

import re

import numpy as np

from .preprocess import split_clauses, split_sentences, vader_sentiment

# aspect key -> (human label, list of regex patterns)
ASPECTS: dict[str, tuple[str, list[str]]] = {
    "fit_sizing": (
        "Fit & sizing",
        [
            r"\bsiz(?:e|es|ing)\b", r"\bfit(?:s|ted|ting)?\b", r"\btight\b", r"\bloose\b",
            r"\bbaggy\b", r"\bsmall\b", r"\blarge\b", r"\bpetite\b", r"\blength\b",
            r"\bshort\b", r"\blong\b", r"\bwaist\b", r"\bchest\b", r"\bbust\b",
            r"\bsleeve\b", r"\bshoulder\b", r"\bhem\b", r"\bruns?\s+(?:small|big|large)\b",
            r"\btrue\s+to\s+size\b",
        ],
    ),
    "fabric_quality": (
        "Fabric & quality",
        [
            r"\bfabric\b", r"\bmaterial\b", r"\bquality\b", r"\bcheap(?:ly)?\b", r"\bthin\b",
            r"\bthick\b", r"\bscratchy\b", r"\bitchy\b", r"\bsoft\b", r"\bsilk(?:y)?\b",
            r"\bcotton\b", r"\blinen\b", r"\bpolyester\b", r"\bsheer\b", r"\blined\b",
            r"\bstitch(?:ing|ed)?\b", r"\bseam\b", r"\bzipper\b", r"\bfell\s+apart\b",
            r"\bwell\s+made\b", r"\bpoorly\s+made\b", r"\bwrinkl(?:e|ed|y)\b",
        ],
    ),
    "style_look": (
        "Style & look",
        [
            r"\bstyle\b", r"\blook(?:s|ed)?\b", r"\bcolor\b", r"\bcolour\b", r"\bpattern\b",
            r"\bprint\b", r"\bdesign\b", r"\bcute\b", r"\bpretty\b", r"\bbeautiful\b",
            r"\bugly\b", r"\bflattering\b", r"\bunflattering\b", r"\bgorgeous\b",
            r"\bodd\b", r"\bweird\b",
        ],
    ),
    "comfort": (
        "Comfort",
        [
            r"\bcomfort(?:able|ably)?\b", r"\buncomfortable\b", r"\bcozy\b", r"\bcosy\b",
            r"\bstiff\b", r"\bbreathable\b", r"\bstretch(?:y)?\b", r"\bitch\b",
        ],
    ),
    "value_price": (
        "Value & price",
        [
            r"\bprice\b", r"\bexpensive\b", r"\bcheap\b", r"\bworth\b", r"\bvalue\b",
            r"\bcost\b", r"\bmoney\b", r"\boverpriced\b", r"\bbargain\b", r"\bdeal\b",
        ],
    ),
    "shipping_service": (
        "Shipping & service",
        [
            r"\bshipping\b", r"\bshipped\b", r"\bdelivery\b", r"\barrived\b", r"\breturn(?:ed|s|ing)?\b",
            r"\bexchange\b", r"\brefund\b", r"\bcustomer\s+service\b", r"\border(?:ed|ing)?\b",
            r"\bpackag(?:e|ing)\b", r"\bbackorder\b",
        ],
    ),
}

_COMPILED: dict[str, list[re.Pattern]] = {
    key: [re.compile(p, re.IGNORECASE) for p in patterns]
    for key, (_, patterns) in ASPECTS.items()
}


def aspect_label(key: str) -> str:
    return ASPECTS[key][0]


def detect_aspects(text: str) -> dict[str, list[str]]:
    """Return {aspect: [matched surface forms]} for a piece of text."""
    found: dict[str, list[str]] = {}
    for key, patterns in _COMPILED.items():
        hits = sorted({m.group(0).lower() for p in patterns for m in p.finditer(text)})
        if hits:
            found[key] = hits
    return found


def aspect_evidence(text: str) -> dict[str, list[str]]:
    """Map each aspect to the clauses that mention it."""
    out: dict[str, list[str]] = {}
    for clause in split_clauses(text):
        for key in detect_aspects(clause):
            out.setdefault(key, []).append(clause)
    return out


def _score(sentences: list[str]) -> float:
    """Mean VADER compound score across clauses."""
    if not sentences:
        return 0.0
    return sum(vader_sentiment(s) for s in sentences) / len(sentences)


def _score_clauses(clauses, classifier=None, threshold: float = 0.5):
    """Return (score, label) for the clauses belonging to one aspect.

    When a trained classifier is supplied, the score is the mean predicted
    positive probability over the clauses -- the model has learned domain terms
    ("runs small", "cheap fabric") that VADER does not know.  Without a model we
    fall back to VADER's compound score.
    """
    if not clauses:
        return 0.0, "neutral"
    if classifier is not None:
        from .modeling import scores
        from .preprocess import clean_for_tfidf

        probs = scores(classifier, [clean_for_tfidf(c) for c in clauses])
        p = float(np.mean(probs))
        return p, ("positive" if p >= threshold else "negative")
    s = _score(clauses)
    return s, _label(s)


def _label(score: float, pos: float = 0.05, neg: float = -0.05) -> str:
    if score >= pos:
        return "positive"
    if score <= neg:
        return "negative"
    return "neutral"


def analyze_review(text: str, classifier=None, threshold: float = 0.5) -> dict:
    """Full aspect breakdown for one review.

    Returns a dict with the overall VADER score and, per detected aspect, the
    score, label, and the clauses that triggered it.  Pass a fitted binary
    classifier (e.g. ``bundle.pipeline``) for domain-aware aspect sentiment.
    """
    text = str(text)
    overall = _score(split_sentences(text)) if text.strip() else 0.0
    per_clause = aspect_evidence(text)

    aspects = {}
    for key, clauses in per_clause.items():
        score, label = _score_clauses(clauses, classifier, threshold)
        aspects[key] = {
            "label": aspect_label(key),
            "score": round(float(score), 3),
            "sentiment": label,
            "evidence": clauses,
        }

    return {
        "overall_score": round(overall, 3),
        "overall_sentiment": _label(overall),
        "aspects": aspects,
        "scorer": "model" if classifier is not None else "vader",
    }


def aspect_frame(rows, classifier=None, threshold: float = 0.5) -> "list[dict]":
    """Corpus-level aspect table: one row per (review, aspect).

    Clauses mentioning the same aspect within one review are merged so a long
    review cannot dominate the corpus statistics.  Pass a fitted classifier for
    model-based (domain-aware) sentiment; otherwise VADER is used.
    """
    records = []
    for review_id, (text, rating) in enumerate(rows):
        per_clause = {}
        for clause in split_clauses(str(text)):
            for key in detect_aspects(clause):
                per_clause.setdefault(key, []).append(clause)
        for key, clauses in per_clause.items():
            if classifier is not None:
                from .modeling import scores
                from .preprocess import clean_for_tfidf

                clause_scores = np.asarray(
                    scores(classifier, [clean_for_tfidf(c) for c in clauses])
                )
                score = float(clause_scores.mean())
                label = "positive" if score >= threshold else "negative"
            else:
                clause_scores = np.asarray([vader_sentiment(c) for c in clauses])
                score = float(clause_scores.mean())
                label = _label(score)

            # Keep the most negative clause as the representative example.
            worst = clauses[int(np.argmin(clause_scores))]

            records.append(
                {
                    "review_id": review_id,
                    "aspect": key,
                    "aspect_label": aspect_label(key),
                    "score": float(score),
                    "sentiment": label,
                    "rating": int(rating),
                    "n_clauses": len(clauses),
                    "example": " ".join(worst.split())[:300],
                }
            )
    return records
