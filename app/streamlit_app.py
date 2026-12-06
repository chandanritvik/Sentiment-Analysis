"""Streamlit demo: score a review and break it down by aspect.

    streamlit run app/streamlit_app.py

Expects the classical model to have been trained first:

    python -m sentiment_analysis.cli train
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentiment_analysis import config  # noqa: E402
from sentiment_analysis.aspects import analyze_review  # noqa: E402
from sentiment_analysis.explain import explain_text  # noqa: E402
from sentiment_analysis.modeling import ModelBundle  # noqa: E402
from sentiment_analysis.preprocess import clean_for_tfidf  # noqa: E402

st.set_page_config(page_title="Review Sentiment", page_icon="🛍️", layout="wide")

SAMPLES = {
    "Positive": "I love this dress! The fabric is soft, the fit is perfect, and it looks beautiful on.",
    "Negative (sizing)": "The dress runs extremely small. I ordered my usual size and could not zip it up.",
    "Mixed (fabric)": "Cute style and the color is gorgeous, but the material feels cheap and the seams are rough.",
    "Negative (service)": "Arrived three weeks late and the return process was a nightmare.",
}


@st.cache_resource(show_spinner="Loading model ...")
def load_bundle():
    pointer_path = config.ARTIFACTS_DIR / "best_model.json"
    if not pointer_path.exists():
        return None
    pointer = json.loads(pointer_path.read_text())
    return ModelBundle.load(config.ARTIFACTS_DIR / f"{pointer['name']}.joblib")


def sentiment_emoji(label: str) -> str:
    return {"positive": "🟢", "negative": "🔴", "neutral": "🟡"}.get(label, "⚪")


bundle = load_bundle()

st.title("🛍️ Review Sentiment & Aspect Analysis")
st.caption(
    "Binary sentiment from a calibrated TF-IDF model, plus aspect-level sentiment "
    "(fit, fabric, style, comfort, value, service) from a curated lexicon + VADER."
)

if bundle is None:
    st.error(
        "No trained model found in `artifacts/`. Run:\n\n"
        "```bash\npython -m sentiment_analysis.cli train\n```"
    )
    st.stop()

with st.sidebar:
    st.header("Try a sample")
    choice = st.radio("Pick a review", list(SAMPLES), label_visibility="collapsed")
    st.divider()
    st.metric("Model", bundle.name)
    st.metric("Decision threshold", f"{bundle.threshold:.3f}")
    st.caption("Threshold tuned on a held-out validation split to maximise macro-F1.")

text = st.text_area("Review text", value=SAMPLES[choice], height=140)

if text.strip():
    cleaned = clean_for_tfidf(text)
    prob = float(bundle.predict_proba([cleaned])[0, 1])
    label = "positive" if prob >= bundle.threshold else "negative"

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Overall sentiment")
        st.metric("Positive probability", f"{prob:.1%}")
        st.progress(prob)
        st.markdown(f"### {sentiment_emoji(label)} {label.title()}")
        st.caption(f"Decision at p ≥ {bundle.threshold:.3f}")

    with right:
        st.subheader("What drove the prediction")
        explanation = explain_text(bundle.pipeline, cleaned, n=8)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Pushes positive**")
            for token, weight in explanation["positive"]:
                st.markdown(f"`{token}` &nbsp; {weight:+.3f}")
        with c2:
            st.markdown("**Pushes negative**")
            for token, weight in explanation["negative"]:
                st.markdown(f"`{token}` &nbsp; {weight:+.3f}")

    st.divider()
    st.subheader("Aspect breakdown")
    analysis = analyze_review(text, classifier=bundle.pipeline, threshold=bundle.threshold)
    if not analysis["aspects"]:
        st.info("No product aspects detected in this review.")
    else:
        rows = []
        for key, info in analysis["aspects"].items():
            rows.append(
                {
                    "aspect": info["label"],
                    "sentiment": f"{sentiment_emoji(info['sentiment'])} {info['sentiment']}",
                    "score": info["score"],
                    "evidence": " ".join(info["evidence"]),
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Built with scikit-learn, NLTK/VADER and Streamlit. "
    "See `reports/RESULTS.md` for the full evaluation."
)
