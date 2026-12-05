"""
Streamlit app - engine predictive maintenance.

Loads the model and the alert threshold that the GitHub Actions pipeline committed to
predictive_maintenance/deployment/, collects the six sensor readings into a dataframe and
tells the user whether the engine needs maintenance. A second tab scores a CSV of engines.
"""
import json
import os

import joblib
import pandas as pd
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "best_predictive_maintenance_model_v1.joblib")
METRICS_PATH = os.path.join(APP_DIR, "best_model_metrics.json")

# Training column name: (label, min, max, default, step). Defaults are the dataset medians.
SENSORS = {
    "engine_rpm":       ("Engine RPM", 0.0, 2500.0, 746.0, 10.0),
    "lub_oil_pressure": ("Lub oil pressure (bar)", 0.0, 10.0, 3.16, 0.1),
    "fuel_pressure":    ("Fuel pressure (bar)", 0.0, 25.0, 6.20, 0.1),
    "coolant_pressure": ("Coolant pressure (bar)", 0.0, 10.0, 2.17, 0.1),
    "lub_oil_temp":     ("Lub oil temperature (°C)", 50.0, 120.0, 76.8, 0.1),
    "coolant_temp":     ("Coolant temperature (°C)", 50.0, 200.0, 78.3, 0.1),
}
# Column names in the original dataset, so a raw export can be uploaded as it is
RAW_NAMES = {"Engine rpm": "engine_rpm", "Lub oil pressure": "lub_oil_pressure",
             "Fuel pressure": "fuel_pressure", "Coolant pressure": "coolant_pressure",
             "lub oil temp": "lub_oil_temp", "Coolant temp": "coolant_temp"}


@st.cache_resource
def load_model():
    """Load the trained model and the thresholds saved next to it."""
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH) as f:
        meta = json.load(f)
    return model, meta


def recommendation(probability, alert, high):
    """Turn a probability into an action for the maintenance team."""
    if probability >= high:
        return "Inspect first", "error"
    if probability >= alert:
        return "Schedule maintenance", "warning"
    return "Normal - keep monitoring", "success"


st.set_page_config(page_title="Engine Predictive Maintenance", layout="wide")
st.title("Engine Predictive Maintenance")
st.write("Enter an engine's sensor readings to check whether it needs maintenance.")

if not (os.path.exists(MODEL_PATH) and os.path.exists(METRICS_PATH)):
    st.error("Model files not found. Run the GitHub Actions pipeline so it commits the trained model.")
    st.stop()

model, meta = load_model()
FEATURES = meta["features"]
ALERT = float(meta.get("alert_threshold", meta.get("classification_threshold", 0.5)))
HIGH = max(float(meta.get("high_priority_cutoff", 1.0)), ALERT)

with st.sidebar:
    st.header("Model")
    st.write(f"**{meta['model']}**, test ROC-AUC {meta['test_metrics']['roc_auc']:.3f}")
    st.write(f"Alert threshold: **{ALERT:.2f}**")
    st.write(f"Inspect-first cut-off: **{HIGH:.2f}** (riskiest 10% of engines)")
    costs = meta.get("cost_assumptions")
    if costs:
        st.caption(f"Threshold chosen for the lowest expected cost, assuming a missed fault costs "
                   f"{costs['breakdown_cost'] / costs['inspection_cost']:g}x an inspection.")

single, batch = st.tabs(["Single engine", "Batch (CSV)"])

with single:
    cols = st.columns(3)
    values = {}
    for i, (name, (label, lo, hi, default, step)) in enumerate(SENSORS.items()):
        with cols[i % 3]:
            values[name] = st.number_input(label, min_value=lo, max_value=hi, value=default, step=step)

    # Save the inputs into a single-row dataframe with the training column names and order
    input_df = pd.DataFrame([values])[FEATURES]
    st.subheader("Input dataframe")
    st.dataframe(input_df, width="stretch", hide_index=True)

    if st.button("Predict", type="primary"):
        probability = float(model.predict_proba(input_df)[0, 1])
        action, level = recommendation(probability, ALERT, HIGH)
        getattr(st, level)(f"**{action}** - probability of a fault {probability:.1%} "
                           f"(alert threshold {ALERT:.0%})")
        st.progress(min(probability, 1.0))

        # Keep every prediction of this session in a dataframe
        history = st.session_state.setdefault("history", [])
        history.append({**values, "fault_probability": round(probability, 4), "recommendation": action})

    if st.session_state.get("history"):
        st.subheader("Predictions in this session")
        st.dataframe(pd.DataFrame(st.session_state["history"]), width="stretch", hide_index=True)

with batch:
    st.write("Upload a CSV with the six sensor columns (dataset or snake_case names). "
             "Engines are returned sorted by risk, so the riskiest are inspected first.")
    upload = st.file_uploader("Sensor readings", type="csv")
    if upload is not None:
        data = pd.read_csv(upload).rename(columns=RAW_NAMES)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            data["fault_probability"] = model.predict_proba(data[FEATURES])[:, 1].round(4)
            data["recommendation"] = [recommendation(p, ALERT, HIGH)[0] for p in data["fault_probability"]]
            data = data.sort_values("fault_probability", ascending=False)
            c1, c2, c3 = st.columns(3)
            c1.metric("Engines", len(data))
            c2.metric("Flagged for maintenance", f"{(data['fault_probability'] >= ALERT).mean():.0%}")
            c3.metric("Inspect first", int((data["fault_probability"] >= HIGH).sum()))
            st.dataframe(data, width="stretch", hide_index=True)
            st.download_button("Download results", data.to_csv(index=False), "engine_risk_scores.csv", "text/csv")
