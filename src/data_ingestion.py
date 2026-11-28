from pathlib import Path
import pandas as pd
import yaml

RAW_PATH = Path("data/raw/synthetic_disaster_events_2025.csv")
OUTPUT_PATH = Path("data/ingested/disaster.csv")
TARGET = "is_major_disaster"


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}. Put the disaster events CSV at this location."
        )

    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    required_columns = list(params["features"]) + [TARGET]

    data = pd.read_csv(RAW_PATH)

    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Keep only model-relevant columns. The raw CSV also has identifier, location,
    # coordinate, date and categorical columns that are not used by the model
    # (event_id is only an identifier).
    data = data[required_columns].copy()

    if data.empty:
        raise ValueError("The input dataset is empty.")

    # Basic data-quality checks before anything is saved.
    if data[required_columns].isna().any().any():
        raise ValueError("Missing values found in the required columns.")
    if not set(data[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"Target '{TARGET}' must contain only 0 and 1.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Major disasters: {data[TARGET].mean():.1%}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
