"""LeafLens prototype UI (FR-05).   Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st
from PIL import Image

from src import config
from src.models import available_models
from src.predict import LeafLensPredictor

st.set_page_config(page_title="LeafLens", page_icon="🍃")
st.title("🍃 LeafLens")
st.warning(config.SCOPE_NOTICE)
st.caption(config.PRIVACY_NOTICE)

models = available_models()
if not models:
    st.error("No trained model found. Train one first (see README).")
    st.stop()


@st.cache_resource
def get_predictor(name):
    return LeafLensPredictor(name)


choice = st.sidebar.selectbox("Model", models, index=models.index("transfer") if "transfer" in models else 0)
pred = get_predictor(choice)
st.sidebar.write(f"Model version: `{pred.version}`")
st.sidebar.write(f"Abstains below confidence {pred.threshold:.2f}")
if not pred.calibrated:
    st.sidebar.warning("No calibration file found - run src.evaluate first.")

up = st.file_uploader("Upload a leaf photo (JPG/PNG)", type=["jpg", "jpeg", "png"])
if up is not None:
    try:
        img = Image.open(up)
        img.load()
    except Exception:
        st.error("That file could not be read as an image. Please try another photo.")
        st.stop()
    st.image(img, caption="Your upload (not stored)", use_container_width=True)
    r = pred.predict(img)
    for w in r.get("warnings", []):
        st.warning("Quality warning: " + w)
    if r["status"] == "error":
        st.error(r["warnings"][0])
    elif r["status"] == "abstained":
        st.error("⚠️ Not sure - LeafLens will not guess. Reason: " + "; ".join(r["abstain_reasons"]) +
                 ". Try a sharp, well-lit photo of one leaf on a plain background.")
        st.caption(f"Closest category (low confidence): {r['best_guess']} ({r['confidence']:.0%})")
    else:
        st.success(f"Looks like: **{r['label']}** (confidence {r['confidence']:.0%})")
        st.caption("This describes visual appearance only - it is not a disease diagnosis.")
    if r["status"] != "error":
        st.bar_chart(pd.Series(r["probabilities"], name="probability"))
