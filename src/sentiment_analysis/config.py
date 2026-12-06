"""Project-wide configuration: paths, seeds, and label definitions."""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_CSV = ROOT / "E-Commerce Reviews.csv"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"
METRICS_PATH = REPORTS_DIR / "metrics.json"
RESULTS_PATH = REPORTS_DIR / "RESULTS.md"

for _d in (REPORTS_DIR, FIGURES_DIR, ARTIFACTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1  # carved out of train, used only for early stopping / calibration

# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------
# The raw data has a 1-5 star rating. We model two tasks:
#   * binary  : negative (1-2 stars) vs positive (4-5 stars); 3 stars dropped
#   * ordinal : the full 1-5 scale, reported with quadratic weighted kappa
RATING_COL = "Rating"
POSITIVE_MIN = 4
NEGATIVE_MAX = 2

BINARY_LABELS = {0: "negative", 1: "positive"}

# --------------------------------------------------------------------------
# Modeling
# --------------------------------------------------------------------------
TFIDF_KWARGS = dict(
    max_features=30_000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9,
    sublinear_tf=True,
    strip_accents="unicode",
)

TRANSFORMER_MODEL = "distilbert-base-uncased"
TRANSFORMER_MAX_LEN = 160
