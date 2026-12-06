"""Text normalisation.

Two variants are provided:

``clean_for_tfidf``
    Aggressive normalisation for sparse bag-of-words models: lowercase, strip
    HTML/URLs/numbers/punctuation, drop stop words, lemmatise.

``clean_for_transformer``
    Light normalisation for contextual models: collapse whitespace and strip
    HTML/URLs only, preserving casing and punctuation.

Everything degrades gracefully when the NLTK corpora are unavailable, so the
test-suite and the app work offline.
"""

from __future__ import annotations

import re
import string

import nltk

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_RE = re.compile(
    r"\s*[,;]\s*|\s+(?:but|however|although|though|yet|while)\s+", re.IGNORECASE
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^<]+?>")
_WS_RE = re.compile(r"\s+")
_REPEAT_RE = re.compile(r"(.)\1{2,}")

_STOPWORDS: set[str] | None = None
_LEMMATIZER = None
_NLTK_READY = False

_CONTRACTIONS = {
    "won't": "will not",
    "can't": "cannot",
    "n't": " not",
    "'re": " are",
    "'ve": " have",
    "'ll": " will",
    "'d": " would",
    "'m": " am",
    "it's": "it is",
    "that's": "that is",
}


def ensure_nltk(quiet: bool = True) -> bool:
    """Download the corpora we need once. Returns True if NLTK is usable."""
    global _STOPWORDS, _LEMMATIZER, _NLTK_READY
    if _NLTK_READY:
        return True
    for pkg in ("punkt", "punkt_tab", "wordnet", "stopwords", "omw-1.4", "vader_lexicon"):
        try:
            nltk.download(pkg, quiet=quiet)
        except Exception:  # pragma: no cover - network/corpus issues
            pass
    try:
        from nltk.corpus import stopwords

        _STOPWORDS = set(stopwords.words("english"))
    except Exception:  # pragma: no cover
        _STOPWORDS = None
    try:
        from nltk.stem import WordNetLemmatizer

        _LEMMATIZER = WordNetLemmatizer()
    except Exception:  # pragma: no cover
        _LEMMATIZER = None
    _NLTK_READY = True
    return _STOPWORDS is not None


def _stopwords() -> set[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        ensure_nltk()
    return _STOPWORDS or set()


def tokenize(text: str) -> list[str]:
    """Word tokenise, falling back to a regex tokenizer if punkt is missing."""
    try:
        return nltk.word_tokenize(text)
    except Exception:  # pragma: no cover
        return _TOKEN_RE.findall(text.lower())


def split_sentences(text: str) -> list[str]:
    """Sentence tokenise, falling back to a regex splitter."""
    text = text.strip()
    if not text:
        return []
    try:
        return [s for s in nltk.sent_tokenize(text) if s.strip()]
    except Exception:  # pragma: no cover
        return [s for s in _SENT_RE.split(text) if s.strip()]


def split_clauses(text: str) -> list[str]:
    """Split into short clauses at commas, semicolons and contrast words.

    Aspect sentiment is scored per clause rather than per sentence so that a
    mixed review ("cute dress, but it runs small and the fabric feels cheap")
    does not let the positive half mask the negative aspects.
    """
    text = str(text).strip()
    if not text:
        return []
    parts = [p.strip(" .") for p in _CLAUSE_RE.split(text)]
    return [p for p in parts if len(p.split()) >= 1]


def _expand_contractions(text: str) -> str:
    for short, long in _CONTRACTIONS.items():
        text = text.replace(short, long)
    return text


def normalize_text(text: str) -> str:
    """Lowercase and strip noise while keeping word content."""
    text = str(text)
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.lower()
    text = _expand_contractions(text)
    text = _REPEAT_RE.sub(r"\1\1", text)  # sooooo -> soo
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = _WS_RE.sub(" ", text).strip()
    return text


def clean_for_tfidf(text: str) -> str:
    """Normalise, tokenise, drop stop words and lemmatise."""
    if _LEMMATIZER is None:
        ensure_nltk()
    tokens = tokenize(normalize_text(text))
    stop = _stopwords()
    out: list[str] = []
    for tok in tokens:
        if tok in stop or len(tok) < 2:
            continue
        if _LEMMATIZER is not None:
            tok = _LEMMATIZER.lemmatize(tok)
        out.append(tok)
    return " ".join(out)


def clean_for_transformer(text: str) -> str:
    """Light normalisation that preserves case and punctuation."""
    text = str(text)
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


_VADER = None


def vader_sentiment(text: str) -> float:
    """VADER compound score in [-1, 1]. Returns 0.0 if VADER is unavailable."""
    global _VADER
    try:
        if _VADER is None:
            from nltk.sentiment.vader import SentimentIntensityAnalyzer

            ensure_nltk()
            _VADER = SentimentIntensityAnalyzer()
        return _VADER.polarity_scores(str(text))["compound"]
    except Exception:  # pragma: no cover
        return 0.0
