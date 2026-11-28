# Disaster Event Severity Prediction (MLOps Pipeline)

An end-to-end MLOps pipeline that predicts whether a disaster event will become a **major disaster** (`is_major_disaster`), featuring reproducible DVC stages, Optuna hyperparameter tuning across six classifiers, automated multi-criteria champion selection, MLflow experiment tracking, production data drift monitoring, Streamlit serving, Docker containerization, and GitHub Actions CI/CD.

## Project Structure

```text
├── .github/workflows/main.yaml   # CI/CD pipeline (DVC repro, pytest, quality gate, Docker)
├── data/
│   ├── raw/synthetic_disaster_events_2025.csv
│   ├── ingested/                 # DVC stage output (disaster.csv)
│   ├── processed/                # DVC stage outputs (train/test splits)
│   └── monitoring/               # Live inference logs (inference_logs.csv)
├── models/                       # Trained candidate pipelines & champion model.pkl
├── reports/                      # Model comparison, selection, metrics, and drift reports
├── src/
│   ├── data_ingestion.py         # Validates raw CSV & extracts configured columns
│   ├── data_preprocessing.py     # Deduplicates rows & performs stratified train/test split
│   ├── feature_engineering.py    # Separates features (X) and target (y)
│   ├── model_building.py         # Optuna + 5-fold CV + multi-criteria champion selection
│   ├── model_evaluation.py       # Evaluates champion on untouched test set
│   └── monitor_drift.py          # KS-test data drift detection, HTML/MD reports & webhook alerts
├── tests/
│   ├── test_data.py              # Raw data schema and split consistency tests
│   ├── test_model.py             # Model structure, inference, determinism & quality gate tests
│   └── test_monitoring.py        # Inference logging, KS drift detection & alert tests
├── app.py                        # Streamlit web app with inference logging
├── Dockerfile                    # Container image for the Streamlit app
├── dvc.yaml                      # 5-stage DVC pipeline definition
├── dvc.lock                      # Locked DVC stage hashes & outputs
├── params.yaml                   # Pipeline, feature, selection, and measurement parameters
└── requirements.txt              # Python dependencies
```

## Pipeline Stages (`dvc.yaml`)

1. **`data_ingestion`** (`src/data_ingestion.py`): Validates `data/raw/synthetic_disaster_events_2025.csv` (non-empty, no nulls, binary target) and extracts the configured features + `is_major_disaster`.
2. **`data_preprocessing`** (`src/data_preprocessing.py`): Removes exact duplicate rows and creates a stratified train/test split (`test_size: 0.2`, `random_state: 42`).
3. **`feature_engineering`** (`src/feature_engineering.py`): Splits `train.csv` and `test.csv` into `X_train`, `X_test`, `y_train`, `y_test`. Scaling (`StandardScaler` / `MinMaxScaler`) is kept inside each `sklearn.pipeline.Pipeline` to avoid CV/test leakage.
4. **`model_building`** (`src/model_building.py`): Tunes 6 classifiers (`KNN`, `DecisionTree`, `SVM`, `GaussianNB`, `RandomForest`, `GradientBoosting`) using Optuna and 5-fold `StratifiedKFold`, logs runs to MLflow (`Disaster_Pipeline`), and selects the champion using training/CV metrics only:
   - **Eligibility**: Train–validation accuracy gap strictly below `max_accuracy_gap_pct` (`3.0` pp).
   - **Finalists**: Within `accuracy_tolerance_pct` (`0.5` pp) of the best validation accuracy.
   - **Tie-breaker**: Weighted normalized cost of `model_size_mb` (0.4), `training_time_seconds` (0.3), and `prediction_time_ms` (0.3).
   - Saves the champion as `models/model.pkl` and writes `reports/model_selection.json`, `reports/model_comparison.csv`, and `reports/model_comparison.md`.
5. **`model_evaluation`** (`src/model_evaluation.py`): Evaluates the selected champion on `X_test`/`y_test` and writes `reports/metrics.json` and `reports/evaluation_details.json`.

> **Note on `params.yaml` features**: As noted in `params.yaml`, `severity_level >= 7` strongly determines `is_major_disaster` in the synthetic dataset. You can remove `severity_level` from `features` in `params.yaml` and re-run `dvc repro` to evaluate the harder "no severity" variant.

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the DVC Pipeline
```bash
dvc repro
dvc metrics show
```

### 3. Run the Test Suite
```bash
pytest -v
```

### 4. Launch the Streamlit Prediction App
```bash
streamlit run app.py
```
Predictions made in the UI are automatically appended to `data/monitoring/inference_logs.csv`.

### 5. Run Data Drift Monitoring
```bash
# Compare production logs against training baseline (auto-generates sample traffic if < 5 rows)
python src/monitor_drift.py

# Simulate drifted production traffic and fail if dataset drift is detected
python src/monitor_drift.py --simulate-drift --fail-on-drift
```
Outputs `reports/drift_report.json`, `reports/drift_report.html`, and `reports/drift_alert.md` (and optionally notifies `ALERT_WEBHOOK_URL` / `SLACK_WEBHOOK_URL`).

### 6. Build and Run with Docker
```bash
docker build -t disaster-streamlit-app .
docker run -d -p 8501:8501 --name disaster-container disaster-streamlit-app
```

## CI/CD (`.github/workflows/main.yaml`)

On pushes and pull requests to `main`:
1. **`train` job**: Installs dependencies from `requirements.txt`, runs `dvc repro`, runs `pytest -v`, publishes `reports/model_comparison.md`, enforces the accuracy (`>= 0.85`), overfitting gap (`< 3.0` pp), and fallback quality gates, and uploads `models/model.pkl` + `reports/`.
2. **`docker` job**: Downloads the trained champion artifact, builds the Docker image, and smoke-tests `http://localhost:8501/_stcore/health` (and pushes to Docker Hub on `main` pushes when `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` secrets are configured).
