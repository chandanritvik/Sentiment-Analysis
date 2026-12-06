"""Loading and cleaning the raw e-commerce review dataset.

The raw file is the public *Women's E-Commerce Clothing Reviews* dataset
(23,486 rows, 10 columns).  Cleaning here is deliberately conservative:

* the unnamed index column is dropped;
* rows with no review text are dropped (we do **not** drop a row just because
  the optional ``Title`` is blank -- the original notebook did, losing ~3.8k
  usable reviews);
* ``Title`` and ``Review Text`` are combined into a single modelling field;
* exact duplicate (text, rating) pairs are removed so they cannot straddle a
  train/test split.
"""

from __future__ import annotations

import pandas as pd

from . import config


def load_raw(path=None) -> pd.DataFrame:
    """Load the raw CSV exactly as shipped."""
    path = path or config.RAW_CSV
    df = pd.read_csv(path)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned frame with a ``text`` column and a ``rating`` column."""
    df = df.copy()

    # Drop the unnamed index column written out by pandas in the original file.
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    df = df.drop(columns=unnamed)

    df = df.rename(columns={"Review Text": "review", "Title": "title", "Rating": "rating"})

    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["review"] = df["review"].fillna("").astype(str).str.strip()

    # Only reviews without *any* body text are unusable.
    df = df[df["review"].str.len() > 0]

    # Combine title + body.  Skip the title when it is already the review start.
    def _combine(row: pd.Series) -> str:
        title, review = row["title"], row["review"]
        if not title:
            return review
        if review.lower().startswith(title.lower()):
            return review
        return f"{title}. {review}"

    df["text"] = df.apply(_combine, axis=1)

    df["rating"] = df["rating"].astype(int)
    df["sentiment"] = (df["rating"] >= config.POSITIVE_MIN).astype(int)
    df.loc[df["rating"] == 3, "sentiment"] = -1  # neutral / excluded

    # Exact duplicates can leak between splits; keep the first occurrence.
    before = len(df)
    df = df.drop_duplicates(subset=["text", "rating"]).reset_index(drop=True)
    df.attrs["duplicates_removed"] = before - len(df)

    # Convenience features used by EDA.
    df["n_words"] = df["text"].str.split().str.len()
    df["n_chars"] = df["text"].str.len()

    return df


def make_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only clearly positive/negative reviews (drop 3-star neutral)."""
    out = df[df["rating"] != 3].copy()
    out["sentiment"] = (out["rating"] >= config.POSITIVE_MIN).astype(int)
    return out.reset_index(drop=True)


def make_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    """Return the frame for the full 1-5 star task."""
    out = df.copy()
    out["label"] = out["rating"] - 1  # 0..4 for sklearn
    return out.reset_index(drop=True)


def load_clean() -> pd.DataFrame:
    """Convenience: raw -> clean."""
    return clean(load_raw())
