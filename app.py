"""Streamlit app for the Disaster Event Severity Prediction System.
Run:  streamlit run app.py     (needs the champion model: run the pipeline first)
"""
from pathlib import Path
import json
import pickle

import pandas as pd
import streamlit as st
import yaml

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="Disaster Severity Prediction", page_icon="🌍", layout="centered")
st.title("🌍 Disaster Event Severity Prediction")

# model.pkl next to app.py (deployment repo) or models/model.pkl (pipeline output)
MODEL_PATH = next((p for p in (HERE / "model.pkl", HERE / "models" / "model.pkl") if p.exists()), None)
if MODEL_PATH is None:
    st.error("model.pkl not found. Run the pipeline first (dvc repro, or the five scripts in src/).")
    st.stop()
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(HERE / "params.yaml", encoding="utf-8") as f:
    FEATURES = yaml.safe_load(f)["features"]

st.write("Will this disaster become a **major disaster**? Enter the event details:")

INPUTS = {
    "severity_level": lambda: st.slider("Severity level (1 = minor, 10 = extreme)", 1, 10, 5),
    "affected_population": lambda: st.number_input("Affected population", 0, 10_000_000, 25_000, step=1_000),
    "estimated_economic_loss_usd": lambda: st.number_input("Estimated economic loss (USD)", 0.0, 1e9, 4_000_000.0, step=100_000.0),
    "infrastructure_damage_index": lambda: st.slider("Infrastructure damage index (0 = none, 1 = total)", 0.0, 1.0, 0.55, 0.01),
}
values = {name: INPUTS[name]() for name in FEATURES}

if st.button("Predict"):
    row = pd.DataFrame([values])[FEATURES]
    pred = int(model.predict(row)[0])
    if pred == 1:
        st.error("🚨 Prediction: Major Disaster")
    else:
        st.success("✅ Prediction: Not a Major Disaster")
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(row)[0][1])
        st.write(f"Probability of major disaster: **{prob:.1%}**")
        st.progress(min(max(prob, 0.0), 1.0))

sel = HERE / "reports" / "model_selection.json"
if sel.exists():
    champ = json.loads(sel.read_text())["champion"]
    with st.expander("Model info"):
        st.write(f"Champion model: **{champ['display_name']}**")
        st.write(champ["explanation"])
        st.json(champ["criteria"])
