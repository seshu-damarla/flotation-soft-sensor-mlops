# Working artifacts

The local pipeline writes generated files into this folder.

Typical files are:

```text
data_validation_report.json
prepared_sequences.npz
process_scaler.joblib
target_scaler.joblib
feature_schema.json
training_feature_profile.json
split_summary.json
flotation_lstm.keras
model_summary.txt
training_history.csv
training_metadata.json
mlflow_run.json
metrics.json
test_predictions.csv
test_replay.csv
iron_predictions.png
silica_predictions.png
residual_plots.png
training_history.png
```

These working files are ignored by Git. Run `src/promote_model.py` to copy the
approved files into `artifacts/production/` for the public dashboard.
