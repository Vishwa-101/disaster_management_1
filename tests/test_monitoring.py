from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.monitor_drift import (
    FEATURE_COLUMNS,
    analyze_drift,
    generate_alert_markdown,
    log_inference,
    send_drift_alert,
)


def make_reference(rng, n=200):
    return pd.DataFrame({
        "severity_level": rng.randint(1, 11, n),
        "affected_population": rng.normal(27000, 16000, n),
        "estimated_economic_loss_usd": rng.normal(4_800_000, 3_600_000, n),
        "infrastructure_damage_index": rng.normal(0.56, 0.21, n),
    })


def test_log_inference_writes_record(tmp_path):
    """Verify that logging inference appends a valid structured record."""
    test_log = tmp_path / "test_logs.csv"
    input_sample = pd.DataFrame([[7, 40000, 9_000_000.0, 0.8]], columns=FEATURE_COLUMNS)

    log_inference(input_sample, "Major Disaster", {"Not_Major": 0.10, "Major": 0.90}, log_path=test_log)

    assert test_log.exists()
    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 1
    assert logged_df.iloc[0]["predicted_class"] == "Major Disaster"
    assert "timestamp" in logged_df.columns
    assert logged_df.iloc[0]["prob_Major"] == 0.90


def test_log_inference_appends_without_repeating_header(tmp_path):
    """Two predictions produce two rows and a single header line."""
    test_log = tmp_path / "test_logs.csv"
    sample = pd.DataFrame([[3, 5000, 400000.0, 0.2]], columns=FEATURE_COLUMNS)
    log_inference(sample, "Not a Major Disaster", {"Not_Major": 0.95, "Major": 0.05}, log_path=test_log)
    log_inference(sample, "Not a Major Disaster", {"Not_Major": 0.90, "Major": 0.10}, log_path=test_log)
    assert len(pd.read_csv(test_log)) == 2
    assert test_log.read_text().count("timestamp") == 1


def test_analyze_drift_no_drift_when_identical():
    """Verify that identical distributions report no drift."""
    ref_df = make_reference(np.random.RandomState(42))
    curr_df = ref_df.copy()

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0


def test_analyze_drift_detects_distribution_shift():
    """Verify that significant shifts are detected by the KS test."""
    rng = np.random.RandomState(42)
    ref_df = make_reference(rng)
    curr_df = pd.DataFrame({
        "severity_level": rng.randint(9, 11, 150),
        "affected_population": rng.normal(70000, 3000, 150),
        "estimated_economic_loss_usd": rng.normal(20_000_000, 1_000_000, 150),
        "infrastructure_damage_index": rng.normal(0.95, 0.02, 150),
    })

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == len(FEATURE_COLUMNS)


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    """Verify that alert markdown is written with all tables and headers."""
    alert_path = tmp_path / "test_alert.md"
    rng = np.random.RandomState(42)
    ref_df = make_reference(rng)
    curr_df = make_reference(rng) + 1_000_000  # large shift in every column

    report = analyze_drift(ref_df, curr_df)
    md_text = generate_alert_markdown(report, output_path=alert_path)

    assert alert_path.exists()
    assert "DATA DRIFT DETECTED" in md_text
    assert "Continuous Training Required" in md_text
    assert "Kolmogorov-Smirnov" in md_text


def test_log_inference_handles_missing_optional_features(tmp_path):
    """Verify logging succeeds with NaN when a feature (e.g. severity_level) is omitted."""
    test_log = tmp_path / "test_logs_partial.csv"
    partial_sample = pd.DataFrame([[25000, 4_000_000.0, 0.55]], columns=FEATURE_COLUMNS[1:])
    log_inference(partial_sample, "Not a Major Disaster", {"Not_Major": 0.85, "Major": 0.15}, log_path=test_log)
    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 1
    assert np.isnan(logged_df.iloc[0]["severity_level"])
    assert logged_df.iloc[0]["affected_population"] == 25000


def test_send_drift_alert_graceful_without_webhook(monkeypatch):
    """Verify send_drift_alert handles a missing webhook without crashing."""
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    report = {"dataset_drift_detected": True, "drifted_features": 4, "total_features": 4, "drift_share_pct": 100.0}
    assert send_drift_alert(report, webhook_url=None) is False
