"""Interactive Streamlit app for real-time Quora Duplicate Question Pair detection."""

from __future__ import annotations

from pathlib import Path
import joblib
import streamlit as st

from src.features import FEATURE_NAMES, extract_pair_features
from src.train import MODEL_PATH, predict_pair, train_model

st.set_page_config(page_title="Quora Duplicate Question Detector", page_icon="🔍", layout="centered")

st.title("🔍 Quora Duplicate Question Pair Detector")
st.caption("NLP Similarity Analytics — 22 Statistical & Semantic Text Features + TF-IDF + Random Forest")


@st.cache_resource
def load_model_bundle():
    if not Path(MODEL_PATH).exists():
        train_model()
    return joblib.load(MODEL_PATH)


bundle = load_model_bundle()

q1 = st.text_input("Question 1", placeholder="e.g., How can I learn Python programming quickly?")
q2 = st.text_input("Question 2", placeholder="e.g., What is the fastest way to learn Python?")

if st.button("Check Duplicate Intent", type="primary"):
    if not q1.strip() or not q2.strip():
        st.warning("Please enter both Question 1 and Question 2.")
    else:
        pred, prob = predict_pair(bundle, q1, q2)
        if pred == 1:
            st.success(f"**Duplicate Question Pair** (Confidence: {prob * 100:.1f}%)")
        else:
            st.info(f"**Not Duplicate** (Duplicate Probability: {prob * 100:.1f}%)")

        with st.expander("Inspect 22 Engineered NLP Features"):
            vals = extract_pair_features(q1, q2)
            st.dataframe(
                {"Feature": FEATURE_NAMES, "Value": [round(v, 4) for v in vals]},
                use_container_width=True,
                hide_index=True,
            )
