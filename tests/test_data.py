from pathlib import Path
import pandas as pd
import yaml

RAW_DATA_PATH = Path("data/raw/synthetic_disaster_events_2025.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")
PARAMS_PATH = Path("params.yaml")

EXPECTED_TARGET = "is_major_disaster"
VALID_CLASSES = {0, 1}
# Features come from params.yaml, so the tests also work for the "no severity" run.
EXPECTED_FEATURES = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))["features"]


def test_raw_dataset_exists_and_valid():
    """Verify raw disaster dataset exists, has expected columns, no nulls and a binary target."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == 20000, f"Expected 20000 rows in raw data, got {len(df)}"
    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in df.columns, f"Missing column {col} in raw data"

    assert df[EXPECTED_FEATURES].isnull().sum().sum() == 0, "Null values found in features"
    assert set(df[EXPECTED_TARGET].unique()) == VALID_CLASSES
    assert df["severity_level"].between(1, 10).all(), "severity_level must be between 1 and 10"
    assert df["infrastructure_damage_index"].between(0, 1).all(), "damage index must be between 0 and 1"
    assert (df["affected_population"] >= 0).all()
    assert (df["estimated_economic_loss_usd"] >= 0).all()


def test_preprocessed_splits_exist_and_consistent():
    """Verify train/test sets exist, match the deduplicated total and keep both classes (stratified)."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    raw_df = pd.read_csv(RAW_DATA_PATH)
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    # The ingestion stage keeps the model columns and drops duplicate rows
    expected_total = len(raw_df[EXPECTED_FEATURES + [EXPECTED_TARGET]].drop_duplicates())
    total_rows = len(train_df) + len(test_df)
    assert total_rows == expected_total, f"Expected {expected_total} deduplicated rows across splits, got {total_rows}"

    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in train_df.columns
        assert col in test_df.columns

    test_share = len(test_df) / total_rows
    assert 0.18 <= test_share <= 0.22, f"Expected ~20% test split, got {test_share:.1%}"

    assert set(train_df[EXPECTED_TARGET].unique()) == VALID_CLASSES
    assert set(test_df[EXPECTED_TARGET].unique()) == VALID_CLASSES
    # Stratified split keeps the class balance almost identical
    assert abs(train_df[EXPECTED_TARGET].mean() - test_df[EXPECTED_TARGET].mean()) < 0.02
