"""Streamlit dashboard for the Disaster Event Severity Prediction System.

Run:  streamlit run app.py     (requires the champion model from `dvc repro`)
"""
from pathlib import Path
import json
import pickle

import pandas as pd
import streamlit as st
import yaml

from src.monitor_drift import (
    DRIFT_ALERT_MD_PATH,
    DRIFT_HTML_PATH,
    DRIFT_JSON_PATH,
    RAW_DATA_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    generate_alert_markdown,
    load_inference_logs,
    log_inference,
    render_html_report,
)

HERE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Disaster Event Severity Prediction",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        margin-bottom: 1.25rem;
        border: 1px solid #334155;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin: 0;
    }
    .result-card {
        padding: 1.25rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin-bottom: 1rem;
    }
    .result-major {
        background: #fef2f2;
        border-color: #fecaca;
        color: #991b1b;
    }
    .result-minor {
        background: #ecfdf5;
        border-color: #a7f3d0;
        color: #065f46;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🌍 Disaster Event Severity Prediction</div>
        <p class="hero-sub">
            Predict whether a disaster event escalates into a <b>Major Disaster</b>, inspect champion model benchmarks,
            and monitor live production data drift.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = next((p for p in (HERE / "models" / "model.pkl", HERE / "model.pkl") if p.exists()), None)
if MODEL_PATH is None:
    st.error("model.pkl not found. Run the pipeline first (`dvc repro`, or the scripts in `src/`).")
    st.stop()


@st.cache_resource
def load_champion_model(path_str: str, mtime: float):
    with open(path_str, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_json_if_exists(path_str: str, mtime: float):
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def read_json(path: Path):
    if not path.exists():
        return None
    return load_json_if_exists(str(path), path.stat().st_mtime)


model = load_champion_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
with open(HERE / "params.yaml", encoding="utf-8") as f:
    PARAMS = yaml.safe_load(f)
FEATURES = list(PARAMS["features"])

selection_data = read_json(HERE / "reports" / "model_selection.json")
metrics_data = read_json(HERE / "reports" / "metrics.json")
eval_details = read_json(HERE / "reports" / "evaluation_details.json")
comparison_csv_path = HERE / "reports" / "model_comparison.csv"

DEFAULTS = {
    "severity_level": 5,
    "affected_population": 25_000,
    "estimated_economic_loss_usd": 4_000_000.0,
    "infrastructure_damage_index": 0.55,
}
PRESETS = {
    "Mild Event": {
        "severity_level": 2,
        "affected_population": 3_000,
        "estimated_economic_loss_usd": 350_000.0,
        "infrastructure_damage_index": 0.12,
    },
    "Borderline Event": {
        "severity_level": 6,
        "affected_population": 30_000,
        "estimated_economic_loss_usd": 5_000_000.0,
        "infrastructure_damage_index": 0.52,
    },
    "Extreme Disaster": {
        "severity_level": 9,
        "affected_population": 65_000,
        "estimated_economic_loss_usd": 18_000_000.0,
        "infrastructure_damage_index": 0.91,
    },
}

for feat, default_val in DEFAULTS.items():
    key = f"input_{feat}"
    if key not in st.session_state:
        st.session_state[key] = default_val


def apply_preset(preset_values: dict):
    for feat, val in preset_values.items():
        st.session_state[f"input_{feat}"] = val


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚡ Quick Scenarios")
    st.caption("Load representative event profiles into the prediction form:")
    for label, preset in PRESETS.items():
        st.button(label, on_click=apply_preset, args=(preset,), width="stretch")

    st.divider()
    st.header("🤖 Champion Summary")
    if selection_data and "champion" in selection_data:
        champ = selection_data["champion"]
        st.metric("Selected Model", champ["display_name"])
        c1, c2 = st.columns(2)
        c1.metric("Val Acc", f"{champ['criteria']['validation_accuracy_pct']:.2f}%")
        if metrics_data:
            c2.metric("Test Acc", f"{metrics_data['accuracy'] * 100:.2f}%")
        else:
            c2.metric("Gap", f"{champ['criteria']['accuracy_gap_pct']:.2f} pp")
        st.caption(
            f"Size: `{champ['criteria']['model_size_mb']:.4f} MB` · "
            f"Latency: `{champ['criteria']['prediction_time_ms']:.2f} ms`"
        )
    else:
        st.info("Run `dvc repro` to generate champion benchmark metadata.")

    st.divider()
    st.caption(f"Active features ({len(FEATURES)}): " + ", ".join(f"`{f}`" for f in FEATURES))


# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_models, tab_drift = st.tabs(
    ["🔮 Live Prediction", "🏆 Model Comparison & Evaluation", "📡 Drift Monitoring"]
)

with tab_predict:
    col_form, col_result = st.columns([1.15, 1.0], gap="large")

    with col_form:
        st.subheader("Event Parameters")
        st.write("Adjust the event indicators below and run prediction:")

        INPUT_WIDGETS = {
            "severity_level": lambda: st.slider(
                "Severity level (1 = minor, 10 = extreme)",
                min_value=1,
                max_value=10,
                step=1,
                key="input_severity_level",
            ),
            "affected_population": lambda: st.number_input(
                "Affected population",
                min_value=0,
                max_value=10_000_000,
                step=1_000,
                key="input_affected_population",
            ),
            "estimated_economic_loss_usd": lambda: st.number_input(
                "Estimated economic loss (USD)",
                min_value=0.0,
                max_value=1_000_000_000.0,
                step=100_000.0,
                format="%.2f",
                key="input_estimated_economic_loss_usd",
            ),
            "infrastructure_damage_index": lambda: st.slider(
                "Infrastructure damage index (0 = none, 1 = total)",
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                key="input_infrastructure_damage_index",
            ),
        }

        values = {name: INPUT_WIDGETS[name]() for name in FEATURES}
        submitted = st.button("🚀 Predict Severity", type="primary", width="stretch")

        if submitted:
            row = pd.DataFrame([values])[FEATURES]
            pred = int(model.predict(row)[0])
            prob = float(model.predict_proba(row)[0][1]) if hasattr(model, "predict_proba") else None

            log_status = None
            try:
                log_inference(
                    row,
                    "Major Disaster" if pred == 1 else "Not a Major Disaster",
                    {"Not_Major": 1.0 - prob, "Major": prob} if prob is not None else None,
                )
                log_status = "Logged to `data/monitoring/inference_logs.csv`."
            except Exception as exc:
                log_status = f"Prediction logging skipped: {exc}"

            st.session_state["last_prediction"] = {
                "pred": pred,
                "prob": prob,
                "values": values,
                "log_status": log_status,
            }

    with col_result:
        st.subheader("Prediction Result")
        last = st.session_state.get("last_prediction")
        if last is None:
            st.info("Choose a scenario from the sidebar or enter parameters on the left, then click **Predict Severity**.")
        else:
            if last["pred"] == 1:
                st.markdown(
                    '<div class="result-card result-major"><h3 style="margin:0;">🚨 Prediction: Major Disaster</h3>'
                    '<p style="margin:0.35rem 0 0 0;">High-impact event requiring escalated emergency response.</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="result-card result-minor"><h3 style="margin:0;">✅ Prediction: Not a Major Disaster</h3>'
                    '<p style="margin:0.35rem 0 0 0;">Event indicators are below the major disaster threshold.</p></div>',
                    unsafe_allow_html=True,
                )

            if last["prob"] is not None:
                p_major = last["prob"]
                p_minor = 1.0 - p_major
                m1, m2 = st.columns(2)
                m1.metric("Major Disaster Prob.", f"{p_major:.1%}")
                m2.metric("Not Major Prob.", f"{p_minor:.1%}")
                st.progress(min(max(p_major, 0.0), 1.0))

            st.markdown("**Submitted Inputs**")
            summary_df = pd.DataFrame(
                [{"Feature": k, "Value": v} for k, v in last["values"].items()]
            )
            st.dataframe(summary_df, width="stretch", hide_index=True)
            if last["log_status"]:
                st.caption(last["log_status"])


with tab_models:
    if not selection_data or not comparison_csv_path.exists():
        st.info("Model comparison reports are not present in this environment. Run `dvc repro` to generate `reports/`.")
    else:
        champ = selection_data["champion"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Champion Model", champ["display_name"])
        k2.metric(
            "Test Accuracy",
            f"{metrics_data['accuracy'] * 100:.2f}%" if metrics_data else "N/A",
        )
        k3.metric("CV Validation Acc", f"{champ['criteria']['validation_accuracy_pct']:.2f}%")
        k4.metric("Overfitting Gap", f"{champ['criteria']['accuracy_gap_pct']:.2f} pp")

        st.success(champ["explanation"])

        comp_df = pd.read_csv(comparison_csv_path)
        st.subheader("All Candidate Models (Training & Validation Criteria)")
        st.dataframe(comp_df, width="stretch", hide_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Validation Accuracy (%) by Model**")
            st.bar_chart(comp_df.set_index("Model")["Val acc %"])
        with c_right:
            st.markdown("**Single-Row Prediction Latency (ms)**")
            st.bar_chart(comp_df.set_index("Model")["Predict ms"])

        if eval_details:
            st.subheader("Holdout Test Evaluation Details")
            cm = eval_details["champion_confusion_matrix"]
            cm_df = pd.DataFrame(cm["matrix"], index=[f"Actual: {l}" for l in cm["labels"]], columns=[f"Pred: {l}" for l in cm["labels"]])
            cm_col, rep_col = st.columns(2)
            with cm_col:
                st.markdown("**Confusion Matrix**")
                st.dataframe(cm_df, width="stretch")
            with rep_col:
                st.markdown("**All Models Holdout Test Accuracy**")
                test_df = pd.DataFrame(
                    [
                        {
                            "Model": name,
                            "Accuracy": round(m["accuracy"] * 100, 2),
                            "F1 Macro": round(m["f1_macro"] * 100, 2),
                        }
                        for name, m in eval_details["all_models_test_metrics"].items()
                    ]
                )
                st.dataframe(test_df, width="stretch", hide_index=True)

        with st.expander("Selection Policy & Champion Criteria JSON"):
            st.json(
                {
                    "champion": champ,
                    "selection_policy": selection_data.get("selection_policy", {}),
                }
            )


with tab_drift:
    logs_df = load_inference_logs()
    d1, d2 = st.columns([2, 1])
    d1.subheader("Production Inference Logs & KS Data Drift")
    d2.metric("Logged Predictions", len(logs_df))

    ref_path = REFERENCE_DATA_PATH if REFERENCE_DATA_PATH.exists() else (RAW_DATA_PATH if RAW_DATA_PATH.exists() else None)
    if ref_path is not None and len(logs_df) >= 5:
        if st.button("🔬 Run KS Drift Analysis Now"):
            ref_df = pd.read_csv(ref_path)
            new_report = analyze_drift(ref_df, logs_df)
            DRIFT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
            DRIFT_JSON_PATH.write_text(json.dumps(new_report, indent=4), encoding="utf-8")
            render_html_report(new_report, DRIFT_HTML_PATH)
            generate_alert_markdown(new_report, DRIFT_ALERT_MD_PATH)
            load_json_if_exists.clear()
            st.success("Drift report updated.")
    elif ref_path is None:
        st.caption("Reference baseline CSV is not bundled here; showing latest saved drift report if available.")
    else:
        st.caption("Log at least 5 predictions to run an interactive KS drift test.")

    drift_report = read_json(HERE / "reports" / "drift_report.json")
    if drift_report:
        if drift_report["dataset_drift_detected"]:
            st.error(
                f"🚨 Dataset Drift Detected: {drift_report['drifted_features']} / "
                f"{drift_report['total_features']} features drifted ({drift_report['drift_share_pct']}%)."
            )
        else:
            st.success(
                f"✅ Distribution Healthy: {drift_report['drifted_features']} / "
                f"{drift_report['total_features']} features drifted ({drift_report['drift_share_pct']}%)."
            )

        feat_rows = [
            {
                "Feature": feat,
                "Status": "DRIFT" if info["drift_detected"] else "OK",
                "p-value": round(info["p_value"], 6),
                "KS Stat": round(info["ks_statistic"], 4),
                "Ref Mean": round(info["reference_mean"], 2),
                "Prod Mean": round(info["current_mean"], 2),
                "Mean Shift": round(info["mean_shift"], 2),
            }
            for feat, info in drift_report["features"].items()
        ]
        st.dataframe(pd.DataFrame(feat_rows), width="stretch", hide_index=True)

    if not logs_df.empty:
        st.markdown("**Recent Inference Logs (Latest 20)**")
        st.dataframe(logs_df.tail(20).iloc[::-1], width="stretch", hide_index=True)
    else:
        st.info("No inference logs recorded yet. Make a prediction in the Live Prediction tab.")
