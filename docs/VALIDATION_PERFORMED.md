# Validation Performed on This Generated Repository

## Static validation

All Python files under `src/`, `app/`, and `tests/` were compiled successfully.
The YAML files were parsed successfully.

## Sequence-preparation validation

A temporary 240-row hourly dataset with the configured 21 process inputs and
two targets was used only for verification. It was not included in the final
repository.

The corrected scripts produced:

```text
X_train:       (164, 6, 23)
X_validation:  (35, 6, 23)
X_test:        (35, 6, 23)
```

This confirms the configured six-hour lookback and the final 23 features:

```text
21 process measurements + 2 previous target measurements
```

## End-to-end control-flow validation

Temporary TensorFlow and MLflow test doubles were used to execute the complete
repository control flow without claiming that a real neural network was
trained:

```text
validate data
prepare sequences
train script control flow
create evaluation outputs
run saved-artifact inference
promote model bundle
run all repository tests
```

The integration run completed with:

```text
29 tests passed
```

It also created and verified:

```text
metrics.json
test_predictions.csv
test_replay.csv
model_metadata.json
registered-model metadata
champion alias control flow
```

## Important limitation

A real TensorFlow LSTM was not trained in the file-generation environment
because the user's original CSV and local TensorFlow/MLflow services were not
available there. Run the repository on the user's computer with the real CSV,
Python 3.11, TensorFlow, and the Dockerized MLflow server before treating any
model metric or dashboard result as a real project result.
