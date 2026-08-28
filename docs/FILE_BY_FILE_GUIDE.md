# File-by-File Guide

## Root files

- `model_config.yaml`: one source of settings for data, sequences, model,
  training, artifacts, MLflow, and simple monitoring.
- `compose.mlflow.yaml`: starts the local MLflow Tracking Server.
- `requirements.txt`: complete local environment used by the user.
- `requirements-training.txt`: model-development dependencies.
- `requirements-mlflow.txt`: dependency used by the MLflow image.
- `requirements-ci.txt`: lightweight CI dependencies.
- `pytest.ini`: tells pytest to use the `tests/` folder.

## `src/`

- `project_utils.py`: shared paths, YAML/JSON helpers, and MLflow URI logic.
- `validate_data.py`: checks columns, timestamps, numeric values, and splits.
- `prepare_sequences.py`: creates chronological windows and fitted scalers.
- `train_lstm.py`: trains the LSTM and logs the experiment to MLflow.
- `evaluate_model.py`: creates held-out predictions, metrics, plots, and replay.
- `inference.py`: reusable model/scaler loading and raw-window prediction.
- `inference_smoke_test.py`: confirms that saved artifacts work together.
- `promote_model.py`: creates the approved public/production bundle.

## `app/`

- `streamlit_app.py`: employer-facing simulated replay dashboard.
- `requirements.txt`: small runtime environment used by Community Cloud.

## `docker/`

- `Dockerfile.mlflow`: packages the local MLflow server.
- `Dockerfile.streamlit`: packages the same lightweight public dashboard.

## `tests/`

- `test_config.py`: configuration and Approach 1 boundary tests.
- `test_data.py`: original dataset tests.
- `test_sequences.py`: prepared-array tests.
- `test_artifacts.py`: scalers, model, evaluation, and promotion tests.
- `test_inference.py`: optional real saved-model prediction test.
- `test_dashboard.py`: public bundle and dashboard tests.

## `scripts/`

PowerShell helpers start/stop MLflow, run the pipeline, run tests, start the
local dashboard, and test the dashboard container.

## `.github/workflows/`

- `ci.yml`: compiles Python, runs pytest, and builds the Streamlit image.
