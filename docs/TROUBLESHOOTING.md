# Troubleshooting

## `model_config.yaml was not found`

Run commands from the repository root, or use the scripts in `scripts/`.
The corrected Python code resolves the root automatically, but command paths are
still easiest to understand from the root folder.

## Dataset was not found

Copy the CSV to:

```text
data/MiningProcess_hourly_mean_paper_window_maindata.csv
```

Confirm that the filename and capitalization match `model_config.yaml`.

## TensorFlow cannot be imported

Use the recommended Python 3.11 environment and reinstall:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-training.txt
```

Do not mix packages from another global Python installation with the project
virtual environment.

## MLflow page does not open

Check Docker Desktop first, then run:

```powershell
docker compose -f compose.mlflow.yaml ps
docker compose -f compose.mlflow.yaml logs mlflow
```

Start or rebuild the service:

```powershell
.\scripts\start_mlflow.ps1
```

The expected address is:

```text
http://127.0.0.1:5000
```

## Port 5000 is already in use

Find and stop the other program, or change the left side of the Compose port:

```yaml
ports:
  - "127.0.0.1:5001:5000"
```

Then set:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"
```

## Port 8501 is already in use

For a direct Streamlit run:

```powershell
python -m streamlit run app/streamlit_app.py --server.port 8502
```

For Docker:

```powershell
docker run --rm -p 127.0.0.1:8502:8501 flotation-soft-sensor-dashboard:1.0.0
```

Open `http://localhost:8502`.

## `prepared_sequences.npz` is missing

Run:

```powershell
python src/validate_data.py
python src/prepare_sequences.py
```

## Model or scaler compatibility test fails

Do not mix artifacts from different training runs. Delete the working generated
files, then rerun the complete pipeline so the model, scalers, schema, and
prepared arrays come from the same configuration.

## `test_replay.csv` is missing

Run:

```powershell
python src/evaluate_model.py
```

The corrected evaluator creates the replay file after generating predictions.

## Public Streamlit app says the production bundle is incomplete

Run:

```powershell
python src/promote_model.py --version 1.0.0
```

Then commit the new `artifacts/production/` files and verify the GitHub branch
selected by Community Cloud.

## MLflow registry promotion fails but files are copied

The script intentionally preserves the local production bundle when Model
Registry is temporarily unavailable. Start MLflow and rerun promotion, or use:

```powershell
python src/promote_model.py --version 1.0.0 --skip-registry
```

The public replay dashboard can operate from the file bundle alone.

## Streamlit app sleeps or takes time to open

A managed public app may need to start its environment before displaying the
page. Keep the public artifact bundle and dependency file small, and verify the
app from an incognito browser after every deployment.
