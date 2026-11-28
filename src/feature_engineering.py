from pathlib import Path
import pandas as pd
import yaml

TRAIN_INPUT = Path("data/processed/train.csv")
TEST_INPUT = Path("data/processed/test.csv")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

TARGET = "is_major_disaster"


def transform_split(input_path, feature_columns):
    data = pd.read_csv(input_path)

    missing = sorted(set(feature_columns + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns in {input_path}: {missing}")

    # Feature selection (Sprint 3): correlation, importance and RFE showed that only
    # these four measured features carry signal, so no extra features are invented
    # here. Scaling is kept inside the sklearn Pipeline (see model_building.py) to
    # prevent cross-validation and train/test leakage.
    X = data[feature_columns].copy()
    y = data[TARGET].copy()

    return X, y


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)
    feature_columns = list(params["features"])

    X_train, y_train = transform_split(TRAIN_INPUT, feature_columns)
    X_test, y_test = transform_split(TEST_INPUT, feature_columns)

    X_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_train.to_frame(name=TARGET).to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_frame(name=TARGET).to_csv(Y_TEST_PATH, index=False)

    print("Feature selection and target separation completed.")
    print(f"Features used: {feature_columns}")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Saved split files under: {X_TRAIN_PATH.parent}")


if __name__ == "__main__":
    main()
