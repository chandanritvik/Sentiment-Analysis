"""Sentiment analysis on women's e-commerce clothing reviews.

Public API
----------
``load_clean``      load and clean the raw dataset
``analyze_review``  aspect-level breakdown of a single review
``ModelBundle``     a persisted binary classifier with its tuned threshold
"""

from __future__ import annotations

__version__ = "1.0.0"

from .data import load_clean, load_raw  # noqa: F401
from .aspects import analyze_review, detect_aspects  # noqa: F401
from .modeling import ModelBundle  # noqa: F401
