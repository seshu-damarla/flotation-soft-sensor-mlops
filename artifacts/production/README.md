# Production bundle

`src/promote_model.py` copies the approved model bundle into this folder.

The public Streamlit dashboard requires at least:

- `test_replay.csv`
- `metrics.json`
- `model_metadata.json`
- `training_feature_profile.json`

The model, scalers, schema, predictions, and MLflow run file are also copied for
traceability and local reproducibility.
