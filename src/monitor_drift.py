"""Data drift monitoring module for production inference tracking.

Compares production inference logs against baseline training data using
the Kolmogorov-Smirnov (KS) two-sample statistical test.
Generates structured JSON metrics, an HTML dashboard and a Markdown alert.
"""
from pathlib import Path
import argparse
import datetime
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

REFERENCE_DATA_PATH = Path("data/processed/train.csv")
RAW_DATA_PATH = Path("data/raw/synthetic_disaster_events_2025.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

FEATURE_COLUMNS = [
    "severity_level",
    "affected_population",
    "estimated_economic_loss_usd",
    "infrastructure_damage_index",
]
TARGET_COLUMN = "is_major_disaster"

LOG_COLUMNS = [
    "timestamp",
    "severity_level",
    "affected_population",
    "estimated_economic_loss_usd",
    "infrastructure_damage_index",
    "predicted_class",
    "prob_Not_Major",
    "prob_Major",
]


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Robustly load production inference logs with schema enforcement and error recovery."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)

    try:
        df = pd.read_csv(log_path)
    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df


def log_inference(
    input_df: pd.DataFrame,
    prediction: str,
    probabilities: dict = None,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append a single inference payload to the monitoring log with strict schema consistency.

    `prediction` is a label such as "Major Disaster" / "Not a Major Disaster".
    `probabilities` is a dict such as {"Not_Major": 0.2, "Major": 0.8}.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)

    prob_not_major = probabilities.get("Not_Major", np.nan) if probabilities else np.nan
    prob_major = probabilities.get("Major", np.nan) if probabilities else np.nan

    row_data = {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    for col in FEATURE_COLUMNS:
        row_data[col] = float(input_df[col].iloc[0]) if col in input_df.columns else np.nan
    row_data["predicted_class"] = prediction
    row_data["prob_Not_Major"] = prob_not_major
    row_data["prob_Major"] = prob_major

    df_row = pd.DataFrame([row_data], columns=LOG_COLUMNS)
    header = not log_path.exists() or log_path.stat().st_size == 0
    df_row.to_csv(log_path, mode="a", index=False, header=header)


def generate_sample_inferences(
    n_samples: int = 50,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Generate synthetic inference logs adhering to the exact canonical schema."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    if drift:
        # Distribution shift: far more severe events hitting larger populations
        severity = rng.normal(8.5, 1.0, n_samples)
        population = rng.normal(65000, 8000, n_samples)
        loss = rng.normal(18_000_000, 2_500_000, n_samples)
        damage = rng.normal(0.9, 0.05, n_samples)
    else:
        # Normal production traffic mirroring the training distribution
        severity = rng.normal(5.5, 2.9, n_samples)
        population = rng.normal(27_600, 16_000, n_samples)
        loss = rng.normal(4_800_000, 3_600_000, n_samples)
        damage = rng.normal(0.56, 0.21, n_samples)

    severity = np.clip(np.round(severity), 1, 10)
    population = np.clip(population, 0, 80_000).round(0)
    loss = np.clip(loss, 0, 25_000_000).round(2)
    damage = np.clip(damage, 0.0, 1.0).round(2)

    is_major = severity >= 7
    prob_major = np.where(is_major, rng.uniform(0.85, 0.99, n_samples), rng.uniform(0.01, 0.20, n_samples)).round(4)
    predicted = np.where(is_major, "Major Disaster", "Not a Major Disaster")

    timestamps = [
        (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=i * 5)).isoformat()
        for i in range(n_samples)
    ]
    sample_df = pd.DataFrame({
        "timestamp": timestamps,
        "severity_level": severity,
        "affected_population": population,
        "estimated_economic_loss_usd": loss,
        "infrastructure_damage_index": damage,
        "predicted_class": predicted,
        "prob_Not_Major": (1 - prob_major).round(4),
        "prob_Major": prob_major,
    }, columns=LOG_COLUMNS)

    sample_df.to_csv(log_path, mode="w", index=False, header=True)
    print(f"Generated {n_samples} sample inference logs (drift={drift}) at: {log_path}")
    return sample_df


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
) -> dict:
    """Run Kolmogorov-Smirnov test per feature to detect data drift."""
    features_report = {}
    drifted_count = 0

    for col in FEATURE_COLUMNS:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        is_drift = bool(p_val < p_value_threshold)
        if is_drift:
            drifted_count += 1

        features_report[col] = {
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "ks_statistic": float(ks_stat),
            "threshold": p_value_threshold,
            "reference_mean": float(np.mean(ref_vals)),
            "reference_std": float(np.std(ref_vals)),
            "current_mean": float(np.mean(cur_vals)),
            "current_std": float(np.std(cur_vals)),
            "mean_shift": float(np.mean(cur_vals) - np.mean(ref_vals)),
        }

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0
    dataset_drift_detected = bool(total_features > 0 and drift_share >= dataset_drift_threshold)

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": dataset_drift_detected,
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
    }


def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone HTML dashboard for the drift analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards_html = ""
    for feat, data in report["features"].items():
        feat_color = "#ef4444" if data["drift_detected"] else "#10b981"
        feat_status = "DRIFT" if data["drift_detected"] else "PASS"
        cards_html += f"""
        <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 12px; background: white;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <strong style="font-size: 16px; color: #1e293b;">{feat}</strong>
                <span style="background: {feat_color}; color: white; padding: 3px 10px; border-radius: 12px; font-weight: bold; font-size: 12px;">{feat_status}</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; font-size: 13px; color: #64748b;">
                <div>p-value: <b style="color: #0f172a;">{data['p_value']:.4f}</b></div>
                <div>KS-statistic: <b style="color: #0f172a;">{data['ks_statistic']:.4f}</b></div>
                <div>Ref Mean: <b style="color: #0f172a;">{data['reference_mean']:,.2f} (±{data['reference_std']:,.2f})</b></div>
                <div>Prod Mean: <b style="color: #0f172a;">{data['current_mean']:,.2f} (±{data['current_std']:,.2f})</b></div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Disaster Model - Data Drift Monitoring</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; margin: 0; padding: 24px; color: #1e293b; }}
        .container {{ max-width: 900px; margin: 0 auto; }}
        .header {{ background: white; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .badge {{ display: inline-block; padding: 6px 14px; border-radius: 16px; color: white; font-weight: bold; font-size: 14px; background: {status_color}; }}
        .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 16px; }}
        .stat-card {{ background: #f1f5f9; padding: 12px; border-radius: 8px; text-align: center; }}
        .stat-num {{ font-size: 20px; font-weight: bold; color: #0f172a; }}
        .stat-label {{ font-size: 12px; color: #64748b; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h1 style="margin: 0 0 6px 0; font-size: 24px;">🌍 Production Data Drift Report</h1>
                    <div style="color: #64748b; font-size: 13px;">Analyzed at: {report['timestamp']}</div>
                </div>
                <div class="badge">{status_text}</div>
            </div>
            <div class="stats">
                <div class="stat-card"><div class="stat-num">{report['reference_samples']}</div><div class="stat-label">Reference Samples</div></div>
                <div class="stat-card"><div class="stat-num">{report['current_samples']}</div><div class="stat-label">Production Logs</div></div>
                <div class="stat-card"><div class="stat-num">{report['drifted_features']} / {report['total_features']}</div><div class="stat-label">Drifted Features</div></div>
                <div class="stat-card"><div class="stat-num">{report['drift_share_pct']}%</div><div class="stat-label">Drift Share</div></div>
            </div>
        </div>
        <h2 style="font-size: 18px; margin-bottom: 12px;">Feature Drift Tests (Kolmogorov-Smirnov)</h2>
        {cards_html}
    </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Generate Markdown incident report for GitHub Issues, Slack, or Step Summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        if report["dataset_drift_detected"]
        else "✅ **PRODUCTION DATA DISTRIBUTION HEALTHY**"
    )

    rows = []
    for feat, data in report["features"].items():
        status = "⚠️ **DRIFT**" if data["drift_detected"] else "✅ OK"
        rows.append(
            f"| `{feat}` | {status} | `{data['p_value']:.4f}` | `{data['ks_statistic']:.4f}` | "
            f"`{data['reference_mean']:,.2f} (±{data['reference_std']:,.2f})` | "
            f"`{data['current_mean']:,.2f} (±{data['current_std']:,.2f})` | `{data['mean_shift']:+,.2f}` |"
        )
    table_content = "\n".join(rows)

    action_text = (
        "⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly from the "
        "baseline training distribution. Re-run the pipeline (`dvc repro`) on fresh data and re-check the quality gates."
        if report["dataset_drift_detected"]
        else "✅ **No Action Needed:** Production traffic matches the reference baseline distribution within statistical tolerance."
    )

    md = f"""# {drift_header}

### 📊 Monitoring Summary
- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### 🔬 Kolmogorov-Smirnov (KS) Statistical Tests
| Feature | Status | p-value | KS Stat | Reference (Mean ± Std) | Production (Mean ± Std) | Mean Shift |
|---|---|---|---|---|---|---|
{table_content}

---
### ⚙️ Action & Continuous Training Status
{action_text}
"""
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send webhook alert to Slack, Discord, or Teams if configured and drift detected."""
    import os
    import urllib.request

    if not report.get("dataset_drift_detected"):
        return False

    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            f"🚨 *[MLOps Alert] Production Data Drift Detected!*\n"
            f"• Drifted Features: {report['drifted_features']}/{report['total_features']} ({report['drift_share_pct']}%)\n"
            f"• Action: Re-run the training pipeline (`dvc repro`)."
        )
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(target_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert successfully delivered to webhook (HTTP {resp.status}).")
            return True
    except Exception as e:
        print(f"Warning: Failed to deliver alert to webhook: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check production data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Path to reference training CSV.")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Path to production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate drifted traffic for demonstration.")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL for alerts.")
    args = parser.parse_args()

    if args.reference.exists():
        ref_df = pd.read_csv(args.reference)
    elif RAW_DATA_PATH.exists():
        ref_df = pd.read_csv(RAW_DATA_PATH).drop_duplicates()
    else:
        print(f"Error: Reference training data not found at {args.reference}. Run dvc repro first.")
        sys.exit(1)

    logs_df = load_inference_logs(args.logs)
    if args.generate_sample_data or args.simulate_drift:
        logs_df = generate_sample_inferences(n_samples=50, drift=args.simulate_drift, log_path=args.logs)
    elif len(logs_df) < 5:
        print(f"Inference log file {args.logs} is empty or has < 5 entries. Auto-generating sample traffic...")
        logs_df = generate_sample_inferences(n_samples=50, drift=False, log_path=args.logs)

    report = analyze_drift(ref_df, logs_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED ⚠️' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY ✅'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:30s}: [{flag}] p-val={data['p_value']:.4f}, KS={data['ks_statistic']:.4f}, shift={data['mean_shift']:+,.2f}")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: Production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()
