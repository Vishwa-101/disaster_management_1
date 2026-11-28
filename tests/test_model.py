from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

MODEL_PATH = Path("models/model.pkl")
TEST_DATA_PATH = Path("data/processed/test.csv")
FEATURES = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["features"]
TARGET = "is_major_disaster"
VALID_CLASSES = {0, 1}

MINOR_EVENT = {"severity_level": 2, "affected_population": 3000,
               "estimated_economic_loss_usd": 300000.0, "infrastructure_damage_index": 0.10}
MAJOR_EVENT = {"severity_level": 9, "affected_population": 60000,
               "estimated_economic_loss_usd": 15000000.0, "infrastructure_damage_index": 0.90}


def make_frame(*events):
    return pd.DataFrame(list(events))[FEATURES]


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


def test_model_pipeline_structure(model):
    """Ensure the champion is a Pipeline (preprocessing + classifier) that can predict."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    assert len(model.steps) >= 2, "Pipeline should contain a scaler and a model stage"
    assert hasattr(model, "predict")


def test_single_row_inference(model):
    """A single event returns exactly one valid class."""
    pred = model.predict(make_frame(MAJOR_EVENT))
    assert len(pred) == 1
    assert int(pred[0]) in VALID_CLASSES


def test_obvious_cases_when_severity_is_used(model):
    """With severity_level as a feature, extreme events are major and mild events are not."""
    if "severity_level" not in FEATURES:
        pytest.skip("severity_level is not a model feature in params.yaml")
    assert int(model.predict(make_frame(MAJOR_EVENT))[0]) == 1
    assert int(model.predict(make_frame(MINOR_EVENT))[0]) == 0


def test_batch_inference_and_probabilities(model):
    """Batch inference works and probability rows sum to ~1.0."""
    batch = make_frame(MINOR_EVENT, MAJOR_EVENT,
                       {"severity_level": 5, "affected_population": 25000,
                        "estimated_economic_loss_usd": 4000000.0, "infrastructure_damage_index": 0.55})
    preds = model.predict(batch)
    assert len(preds) == 3
    for p in preds:
        assert int(p) in VALID_CLASSES

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch)
        assert probas.shape == (3, 2)
        for row in probas:
            assert np.isclose(np.sum(row), 1.0, atol=1e-5)


def test_prediction_determinism(model):
    """Identical inputs yield identical outputs."""
    sample = make_frame({"severity_level": 6, "affected_population": 30000,
                         "estimated_economic_loss_usd": 5000000.0, "infrastructure_damage_index": 0.5})
    assert model.predict(sample)[0] == model.predict(sample)[0]


def test_quality_gate_on_holdout_data(model):
    """Quality gate: the champion must reach at least 80% accuracy on unseen test data."""
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"
    test_df = pd.read_csv(TEST_DATA_PATH)
    accuracy = float((model.predict(test_df[FEATURES]) == test_df[TARGET]).mean())
    assert accuracy >= 0.80, f"Test accuracy {accuracy:.3f} is below the 0.80 quality gate"
