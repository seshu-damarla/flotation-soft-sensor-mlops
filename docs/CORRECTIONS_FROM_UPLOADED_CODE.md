# Corrections Made to the Uploaded Code

The corrected repository keeps the original industrial problem, feature names,
targets, chronological split, six-hour lookback, one-hour prediction horizon,
and three-layer LSTM. The main changes improve correctness, structure, and
reproducibility.

## 1. Repository-root paths

The uploaded scripts treated their own folder as the complete project folder.
That stops working after the files are moved into `src/` and `tests/`.

The corrected version defines the repository root once in:

```text
src/project_utils.py
```

All scripts now resolve:

```text
model_config.yaml
/data
/artifacts
```

from the repository root.

## 2. Configuration naming

The old key:

```yaml
random seed: 42
```

was changed to the normal Python-friendly key:

```yaml
random_seed: 42
```

All scripts now use the same key.

## 3. Prepared timestamp arrays

The corrected sequence script stores timestamp arrays as normal Unicode strings.
They can therefore be loaded safely with:

```python
allow_pickle=False
```

## 4. MLflow architecture

The uploaded training and evaluation files opened a local SQLite database
directly. Approach 1 now uses this path:

```text
Training/evaluation script
        -> HTTP
http://127.0.0.1:5000
        ->
MLflow Docker container
        ->
mlflow-local/mlflow.db and artifacts/
```

The public Streamlit application never calls this local address.

## 5. Evaluation replay error

The uploaded evaluation file checked for `test_replay.csv` before it created the
file. That circular check was removed. The corrected order is:

```text
Generate predictions
Create evaluation table
Create test_replay.csv
Verify and log outputs
```

## 6. Target dimensions

The targets are two-dimensional:

```text
samples x two targets
```

The corrected messages no longer describe them as three-dimensional arrays.

## 7. Feature-schema names

The smoke test now reads the same schema keys that `prepare_sequences.py` saves:

```text
process_features
target_columns
model_input_features
lookback_hours
prediction_horizon_hours
use_previous_targets
```

## 8. Hardcoded sequence length

The uploaded smoke test selected the last six rows directly. The corrected test
reads `lookback_hours` from the schema/configuration, so a future configuration
change does not silently break inference.

## 9. NaN and infinity checks

The uploaded smoke test displayed the NaN and infinity counts under reversed
labels. The corrected implementation checks both conditions accurately.

## 10. Duplicate evaluation logic

Repeated inverse-scaling checks, training-history checks, and path checks were
combined into smaller functions. This makes the code easier to test and change.

## 11. Production promotion

A new `promote_model.py` creates a controlled `artifacts/production/` bundle and
records:

```text
MLflow run ID
public model version
best training epoch
test metrics
feature schema
promotion time
public deployment mode
```

## 12. Public-dashboard design

The Streamlit Community Cloud app replays the held-out prediction table. It does
not retrain the model or depend on a running MLflow server. This keeps the public
portfolio demonstration simple and reproducible.
