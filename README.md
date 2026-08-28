# Industrial Flotation Soft Sensor — Approach 1

## Public Streamlit Community Cloud dashboard with local MLflow and Docker

## Live Dashboard

Public demonstration:

https://industrial-flotation-soft-sensor.streamlit.app


This repository implements an end-to-end portfolio project for predicting:

- `% Iron Concentrate`
- `% Silica Concentrate`

from 21 hourly flotation process measurements.

The project uses an LSTM with a six-hour lookback and a one-hour prediction
horizon. The held-out test rows are replayed in Streamlit as a simulated
real-time stream.

> **Simulated real-time replay of held-out industrial process data.**

## What Approach 1 uses

| Component | Role |
|---|---|
| Python | Data checks, sequence preparation, training, evaluation, inference |
| MLflow | Experiment runs, metrics, artifacts, model lineage, registry alias |
| Docker | Local MLflow server and local dashboard portability test |
| GitHub Actions | Syntax checks, tests, and dashboard-image build |
| Streamlit | Employer-facing actual-versus-predicted dashboard |
| Streamlit Community Cloud | Public `streamlit.app` address |
| Kubernetes | **Not used in Approach 1** |

## Architecture

```text
LOCAL COMPUTER

Hourly process CSV
        |
        v
Data validation
        |
        v
Chronological sequence preparation
        |
        v
LSTM training and evaluation ----------> MLflow in local Docker
        |                                 http://127.0.0.1:5000
        v
Champion-model promotion
        |
        v
artifacts/production/
        |
        v
GitHub repository

PUBLIC DEMONSTRATION

GitHub repository
        |
        v
Streamlit Community Cloud
        |
        v
Public employer-facing dashboard
```

The public app does not connect to `localhost:5000`. It reads the promoted
metadata, metrics, training profile, and held-out replay table directly from the
repository. Therefore, the public dashboard remains available when the local
MLflow container and laptop are off.

## Repository structure

```text
flotation-soft-sensor-approach1/
|
|-- app/
|   |-- streamlit_app.py
|   `-- requirements.txt
|
|-- src/
|   |-- project_utils.py
|   |-- validate_data.py
|   |-- prepare_sequences.py
|   |-- train_lstm.py
|   |-- evaluate_model.py
|   |-- inference.py
|   |-- inference_smoke_test.py
|   `-- promote_model.py
|
|-- data/
|   `-- MiningProcess_hourly_mean_paper_window_maindata.csv  (add locally)
|
|-- artifacts/
|   `-- production/          (created by promote_model.py)
|
|-- docker/
|   |-- Dockerfile.mlflow
|   `-- Dockerfile.streamlit
|
|-- tests/
|-- scripts/
|-- docs/
|-- .github/workflows/ci.yml
|-- compose.mlflow.yaml
|-- model_config.yaml
|-- requirements.txt
`-- README.md
```

## 1. Prerequisites

Install:

- Git
- Python 3.11
- Docker Desktop
- A code editor such as PyCharm

Kubernetes does not need to be enabled.

## 2. Add the dataset

Place your hourly CSV at:

```text
data/MiningProcess_hourly_mean_paper_window_maindata.csv
```

The repository intentionally does not include the original dataset. Do not
publish confidential or restricted industrial data.

## 3. Create the Python environment

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 4. Start MLflow in Docker

Start the local service:

```powershell
docker compose -f compose.mlflow.yaml up -d --build
```

Open:

```text
http://127.0.0.1:5000
```

The persistent local files are stored under:

```text
mlflow-local/
```

To stop MLflow:

```powershell
docker compose -f compose.mlflow.yaml down
```

## 5. Run the complete model pipeline

Run each step separately while learning:

```powershell
python src/validate_data.py
python src/prepare_sequences.py
python src/train_lstm.py
python src/evaluate_model.py
python src/inference_smoke_test.py
```

Or use the helper script:

```powershell
.\scripts\run_pipeline.ps1
```

### Pipeline outputs

The working `artifacts/` folder will contain files such as:

```text
prepared_sequences.npz
process_scaler.joblib
target_scaler.joblib
feature_schema.json
training_feature_profile.json
flotation_lstm.keras
training_history.csv
training_metadata.json
mlflow_run.json
metrics.json
test_predictions.csv
test_replay.csv
```

## 6. Review the MLflow run

In the MLflow browser interface, inspect:

- configured sequence length and model settings;
- training and validation losses;
- completed epochs and best validation loss;
- held-out iron and silica MAE, RMSE, R², and bias;
- plots, history, metadata, and model artifact;
- the run ID used by the production bundle.

Do not select a model only because its training loss is low. Check the
chronological validation and held-out test performance.

## 7. Promote the approved model

Normal promotion, including an MLflow Registry version and `champion` alias:

```powershell
python src/promote_model.py --version 1.0.0
```

Create the file bundle without contacting Model Registry:

```powershell
python src/promote_model.py --version 1.0.0 --skip-registry
```

The approved files are copied to:

```text
artifacts/production/
```

`model_metadata.json` connects the public display to the selected MLflow run.

## 8. Run the Streamlit dashboard locally

```powershell
streamlit run app/streamlit_app.py
```

Open:

```text
http://localhost:8501
```

The dashboard displays:

- replay start, pause, next, and reset controls;
- current actual and predicted iron values;
- current actual and predicted silica values;
- current errors;
- moving actual-versus-predicted charts;
- error chart;
- test MAE, RMSE, and R²;
- model version and MLflow run ID;
- simple replay-window model-health status;
- simple training-range input status;
- recent prediction rows.

The health and input-range indicators are portfolio demonstrations, not a
replacement for validated production monitoring thresholds.

## 9. Test the dashboard in Docker

Build the image:

```powershell
docker build `
  -f docker/Dockerfile.streamlit `
  -t flotation-soft-sensor-dashboard:1.0 `
  .
```

Run it:

```powershell
docker run --rm -p 127.0.0.1:8501:8501 flotation-soft-sensor-dashboard:1.0
```

Open `http://localhost:8501` again. This proves that the dashboard does not
depend on the PyCharm environment.

## 10. Run tests

```powershell
pytest
```

Tests that need the private CSV, generated arrays, TensorFlow model, or promoted
bundle skip until those items are available. After the complete pipeline is
run, those tests become active.

## 11. Push to GitHub

Before committing, verify that you are not publishing:

- confidential process data;
- passwords, tokens, or `.streamlit/secrets.toml`;
- local MLflow database files;
- unapproved plant identifiers.

Commit the source code, tests, Docker files, documentation, and approved public
bundle. The small LSTM model can also be committed when data/model permissions
allow it and the file is within GitHub limits.

## 12. Deploy to Streamlit Community Cloud

1. Push the tested repository to GitHub.
2. Sign in to Streamlit Community Cloud with GitHub.
3. Create a new app.
4. Select this repository and branch.
5. Set the entrypoint to `app/streamlit_app.py`.
6. Choose Python 3.11 in advanced settings.
7. Deploy the app.
8. Test the public URL in an incognito browser.

The app-specific dependency file is:

```text
app/requirements.txt
```

The public application requires no MLflow address, Docker daemon, Kubernetes
cluster, or local Windows path.

## 13. Model-update process

```text
Change model/data configuration
        ->
Train a new MLflow run
        ->
Evaluate on the held-out chronological test split
        ->
Compare with the current champion
        ->
Promote only when acceptance criteria pass
        ->
Run tests
        ->
Test Streamlit locally and in Docker
        ->
Commit the updated production bundle
        ->
Verify the Community Cloud dashboard
```

Use a new version number, such as `1.0.1` or `1.1.0`, for every approved update.

## 14. Employer-facing links

Provide:

1. Public Streamlit dashboard.
2. GitHub repository.
3. Short demonstration video showing MLflow and the public dashboard.

Suggested project description:

> Developed an LSTM-based flotation soft sensor for iron and silica concentrate
> estimation. The project includes chronological data preparation, MLflow
> experiment tracking and model lineage, Dockerized local services, automated
> tests, GitHub Actions, and a public Streamlit dashboard that replays held-out
> actual and predicted values as a simulated real-time stream.

## Documentation

- `docs/APPROACH_1_NOTEBOOK_PLAN.md`
- `docs/CORRECTIONS_FROM_UPLOADED_CODE.md`
- `docs/FILE_BY_FILE_GUIDE.md`
- `docs/STREAMLIT_CLOUD_DEPLOYMENT.md`
- `docs/TROUBLESHOOTING.md`
- `docs/VALIDATION_PERFORMED.md`
