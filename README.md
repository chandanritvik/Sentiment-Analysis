# Sentiment Analysis — Women's E-Commerce Clothing Reviews

[![CI](https://github.com/chandanritvik/Sentiment-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/chandanritvik/Sentiment-Analysis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Binary sentiment classification **and** aspect-level analysis of ~22k clothing
reviews, with an evaluation that leads with imbalance-aware metrics instead of
accuracy.

The interesting part is not the classifier. It is the question the classifier
lets you answer: **what are unhappy customers actually complaining about?**

```
$ sentiment-analysis predict --text "Cute dress, but it runs small and the fabric feels cheap"
positive_probability: 0.257   -> negative
aspects:
  Style & look      positive  (p=0.96)
  Fit & sizing      negative  (p=0.09)
  Fabric & quality  negative  (p=0.09)
```

---

## Highlights

- **Honest evaluation.** Majority-class baseline, macro-F1, per-class recall,
  PR-AUC, Brier score, calibration curve, and bootstrap confidence intervals.
  Accuracy is reported, but never alone.
- **Aspect-based sentiment.** A curated, auditable lexicon tags six product
  aspects (fit/sizing, fabric/quality, style/look, comfort, value/price,
  shipping/service); the trained classifier scores the clauses mentioning each
  (VADER is the dependency-free fallback).
- **Leak-free pipeline.** Split first, fit the vectoriser on train only, tune
  the decision threshold on a held-out validation split, report on a test set
  that is never touched during model selection.
- **Reproducible and tested.** One command regenerates every number and figure;
  21 offline-friendly tests run in CI.
- **Interpretable.** Per-token contributions for any review, plus log-odds
  distinctive words per star rating.
- **Ships with a demo.** A Streamlit app for scoring a review and seeing the
  aspect breakdown.

---

## Results

<!-- RESULTS:START -->
### Binary sentiment — 1-2★ vs 4-5★ (n = 19,813)

| Model | Acc | Macro-F1 | F1 (neg) | F1 (pos) | PR-AUC | Brier |
|---|---|---|---|---|---|---|
| logreg | 0.951 | 0.878 | 0.783 | 0.973 | 0.995 | 0.044 |
| calibrated_logreg | 0.950 | 0.871 | 0.771 | 0.972 | 0.995 | 0.037 |
| linear_svc | 0.950 | 0.872 | 0.773 | 0.972 | 0.995 | 0.084 |
| complement_nb | 0.942 | 0.864 | 0.761 | 0.967 | 0.995 | 0.046 |
| **sgd_log** | **0.952** | **0.881** | **0.790** | **0.973** | **0.995** | 0.041 |
| majority baseline | 0.880 | 0.468 | 0.000 | 0.936 | — | — |

Best model: `sgd_log`, threshold 0.349, macro-F1 **0.881** (95% bootstrap CI
0.865–0.898), negative-class recall **0.757**. All five models beat the
majority baseline by ~0.41 macro-F1.

### Five-class rating (n = 22,636)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1★ | 0.409 | 0.329 | 0.365 | 164 |
| 2★ | 0.311 | 0.352 | 0.330 | 310 |
| 3★ | 0.397 | 0.404 | 0.400 | 565 |
| 4★ | 0.433 | 0.463 | 0.448 | 982 |
| 5★ | 0.831 | 0.802 | 0.816 | 2,507 |

Accuracy **0.631**, macro-F1 **0.472**, quadratic weighted kappa **0.727**.
Majority-class baseline accuracy is **0.554**, so accuracy overstates the model;
the per-class table shows it is really only good at 4★/5★.

Ordinal ridge regression: MAE **0.549**, QWK **0.712**, within one star **95.7%**.

### Aspect analysis (n = 22,636, 58,999 review-aspect pairs)

Aspect sentiment is scored clause-by-clause by the trained classifier.

| Aspect | Reviews mentioning | Mean rating | % negative in 1-2★ reviews |
|---|---|---|---|
| Value & price | 2,239 | 3.86 | 83% |
| Shipping & service | 5,811 | 3.83 | 80% |
| Fabric & quality | 11,687 | 4.09 | 77% |
| Fit & sizing | 16,920 | 4.18 | 65% |
| Style & look | 17,477 | 4.16 | 63% |
| Comfort | 4,865 | 4.48 | 59% |

**Share of reviews mentioning each aspect, by rating (%)** — the sharper signal:

| Aspect | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|
| Shipping & service | 41 | 42 | 38 | 28 | 19 |
| Value & price | 22 | 15 | 13 | 8 | 8 |
| Comfort | 9 | 11 | 13 | 21 | 26 |
| Fabric & quality | 60 | 59 | 58 | 52 | 48 |
| Fit & sizing | 63 | 73 | 79 | 79 | 73 |
| Style & look | 74 | 79 | 82 | 79 | 75 |

Clause-level sentiment correlates with the star rating at r ≈ 0.61–0.70 across
aspects.

### Transformer baseline (DistilBERT)

Fine-tuned `distilbert-base-uncased` for 2 epochs (max length 160, batch 32) on
the same split:

| Model | Acc | Macro-F1 | F1 (neg) | PR-AUC | Brier | Train time |
|---|---|---|---|---|---|---|
| sgd_log (TF-IDF) | 0.952 | 0.881 | 0.790 | 0.995 | 0.041 | ~1 s |
| DistilBERT | **0.960** | **0.908** | **0.839** | **0.997** | **0.032** | ~16 min |

The transformer buys **+0.027 macro-F1** and **+0.049 F1 on the negative class**
for roughly a thousand-fold increase in training cost (Apple MPS). That is a
real but modest gain: on this dataset the classical model is the sensible
default, and the transformer is a ceiling check rather than a requirement.

_Every number above is regenerated by `python -m sentiment_analysis.cli all`._
<!-- RESULTS:END -->

---

## What the data says

The corpus is heavily skewed positive (≈56% of reviews are 5★, and ≈88% of
clearly-signed reviews are 4-5★), so a constant "positive" predictor already
scores high accuracy. The useful signal is in the **minority class** and in
**aspect-level** analysis.

Two findings worth highlighting:

1. **Accuracy is a trap here.** The five-class model reaches 0.631 accuracy —
   which sounds fine until you notice the majority-class baseline is 0.554 and
   macro-F1 is only 0.472. Star ratings are ordinal and concentrated; the model
   is good at 5★ (F1 0.816) and mediocre at 1★–3★ (F1 0.33–0.40). Quadratic
   weighted kappa (0.727) is the honest summary. Binary sentiment is much more
   tractable: macro-F1 0.881 versus a 0.468 baseline, with 0.757 recall on the
   negative class.
2. **Unhappy reviews are about service and value, not just fit.** Reviews that
   mention *Shipping & service* or *Value & price* are far more common among
   1★ reviews (41% and 22%) than among 5★ reviews (19% and 8%), while *Comfort*
   runs the other way (9% → 26%). Within 1-2★ reviews, the most negative clauses
   are about value (83%), shipping (80%) and fabric (77%). Fit is mentioned
   everywhere (63–79% of reviews at every rating), so raw mention counts alone
   would miss the story.

See [`reports/figures/`](reports/figures) for the charts.

---

## Repository layout

```
.
├── E-Commerce Reviews.csv    source data (original upload, unchanged)
├── Sentiment_Analysis.ipynb  original notebook (unchanged, kept for provenance)
├── src/sentiment_analysis/
│   ├── config.py        paths, seed, label definitions
│   ├── data.py          loading + conservative cleaning
│   ├── preprocess.py    TF-IDF and transformer text normalisation
│   ├── aspects.py       aspect lexicon + clause-level aspect sentiment
│   ├── modeling.py      candidate models, threshold tuning, persistence
│   ├── evaluate.py      imbalance-aware metrics + bootstrap CIs
│   ├── explain.py       token attribution + log-odds distinctive words
│   ├── plots.py         every figure, headless-safe
│   ├── transformer.py   optional DistilBERT fine-tune (manual loop)
│   ├── pipeline.py      orchestration + RESULTS.md generation
│   └── cli.py           `python -m sentiment_analysis.cli ...`
├── app/streamlit_app.py interactive demo
├── tests/               21 tests, no network required
├── notebooks/           quickstart notebook (thin client over the package)
├── reports/             metrics.json, RESULTS.md, figures/
└── data/README.md       dataset provenance
```

---

## Quickstart

```bash
git clone https://github.com/chandanritvik/Sentiment-Analysis.git
cd Sentiment-Analysis

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# regenerate everything (EDA, models, metrics, figures, RESULTS.md)
python -m sentiment_analysis.cli all

# optional: fine-tune DistilBERT as well
pip install -e ".[transformer]"
python -m sentiment_analysis.cli all --transformer
```

Run the demo:

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

### CLI

```bash
python -m sentiment_analysis.cli eda          # figures + dataset summary
python -m sentiment_analysis.cli train        # binary models + evaluation
python -m sentiment_analysis.cli multiclass   # 5-class + ordinal models
python -m sentiment_analysis.cli aspects      # aspect analysis
python -m sentiment_analysis.cli all          # everything, then RESULTS.md
python -m sentiment_analysis.cli predict --text "..."
```

`make help` lists the same targets.

### As a library

```python
from sentiment_analysis import load_clean, analyze_review
from sentiment_analysis.modeling import ModelBundle
from sentiment_analysis.preprocess import clean_for_tfidf

df = load_clean()                          # 22,636 usable reviews
bundle = ModelBundle.load("artifacts/sgd_log.joblib")   # see artifacts/best_model.json

prob = bundle.predict_proba([clean_for_tfidf("runs small, cheap fabric")])[0, 1]
print(round(prob, 3))                      # ~0.04

analyze_review(
    "Cute, but it runs small and the fabric feels cheap",
    classifier=bundle.pipeline, threshold=bundle.threshold,
)
# -> {'scorer': 'model', 'aspects': {'fit_sizing': {...}, 'fabric_quality': {...}}}
```

---

## Methodology

### Data cleaning

The raw file has 23,486 rows. Cleaning is deliberately conservative:

- drop the unnamed index column;
- drop only rows with **no review body** (not rows whose optional `Title` is
  blank — the original notebook discarded ~3.8k usable reviews that way);
- combine `Title` + `Review Text`, avoiding duplication when the title is
  already the start of the body;
- remove exact duplicate `(text, rating)` pairs so they cannot straddle a split.

That leaves **22,636** usable reviews.

### Two tasks

| Task | Labels | Why |
|---|---|---|
| Binary | negative (1-2★) vs positive (4-5★), 3★ dropped | the repo's name promises sentiment; 3★ is genuinely ambiguous |
| Ordinal | full 1-5 scale | keeps the information binary throws away, reported with QWK |

### Splits and leakage

70 / 10 / 20 stratified train / validation / test. The TF-IDF vectoriser is
fitted on the training split only. The decision threshold is tuned on the
validation split to maximise macro-F1, then frozen and applied to the test set.
The test set is never used for model selection.

### Models compared

- `logreg` — TF-IDF (1-2 grams, 30k features, sublinear TF) + balanced logistic regression
- `calibrated_logreg` — same, wrapped in sigmoid calibration (3-fold)
- `linear_svc` — balanced linear SVM
- `complement_nb` — Complement Naive Bayes
- `sgd_log` — SGD with log loss
- `ridge_ordinal` — Ridge regression on the 1-5 scale (ordinal view)
- `distilbert` — optional fine-tune, 2 epochs, manual training loop (MPS/CUDA/CPU)

### Metrics

Binary: accuracy, macro-F1, per-class precision/recall/F1, ROC-AUC, PR-AUC,
Brier score, log loss, confusion matrix, and a 95% bootstrap CI on macro-F1.

Ordinal: MAE, RMSE, quadratic weighted kappa, "within one star" rate.

---

## Design decisions

**Why binary is the headline task.** Five-class star prediction on this dataset
is a well-known trap: the classes are ordered and wildly imbalanced, so accuracy
flatters models that mostly predict 5★. Binary sentiment is better-posed, and
the aspect layer recovers the nuance that collapsing to two classes loses.

**Why a lexicon for aspects instead of a learned tagger.** The lexicon is a
transparent domain prior: you can read `aspects.py` and know exactly why a
sentence was tagged. It needs no labelled aspect data (which this dataset does
not have) and no GPU. It is a deliberate trade of recall for auditability; the
limitations are listed below.

**Why clause-level scoring, and why the trained model.** Aspect sentiment is
scored per *clause* (split on commas and contrast words), not per sentence, so
"cute dress, but it runs small" produces a positive style signal and a negative
fit signal instead of one muddy score. The clauses are scored by the trained
binary classifier, which has learned domain terms ("runs small", "cheap fabric")
that VADER does not know; VADER remains the dependency-free fallback when no
model is available.

**Why keep the classical model as the default.** It trains in about a second, is
interpretable, and lands within 0.03 macro-F1 of a fine-tuned DistilBERT that
takes ~16 minutes. The transformer is included to quantify what the extra
compute buys, not because it is assumed to be better.

---

## Limitations

- **Aspect detection is lexicon-based.** It misses paraphrases ("couldn't get it
  over my hips") and can fire on incidental mentions. Treat aspect rates as
  directional, not exact.
- **VADER is sentence-level and context-free.** Sarcasm and negation are only
  partly handled.
- **The dataset is not representative.** It is self-selected reviews of one
  retailer's catalogue, overwhelmingly positive, and English-only.
- **Binary labels are derived from stars.** A 4★ review can contain a serious
  complaint; the label is a proxy, not ground truth.
- **No aspect-level ground truth.** Aspect sentiment is validated only by its
  correlation with the overall rating.
- **Transformer results are optional** and, on CPU-only machines, slow; the
  committed results are from the classical pipeline unless noted.

---

## Reproducibility

- Single seed (`config.SEED = 42`) for splits, models and bootstrap.
- All figures and tables are generated from code — nothing is hand-edited.
- `reports/metrics.json` is the machine-readable source of truth;
  `reports/RESULTS.md` is rendered from it.
- Tests are offline-friendly: NLTK corpora are optional and the code falls back
  to regex tokenisation.

---

## License

MIT — see [LICENSE](LICENSE). Dataset © its original authors; see
[`data/README.md`](data/README.md).
