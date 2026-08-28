"""Create chronological LSTM sequences and save preprocessing artifacts."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Support direct file execution and module execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.project_utils import (  # noqa: E402
    artifacts_directory,
    load_config,
    print_section,
    project_path,
    save_json,
)


def create_raw_sequences(
    process_values: np.ndarray,
    target_values: np.ndarray,
    timestamps: pd.Series,
    lookback_hours: int,
    prediction_horizon_hours: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert ordered rows into input windows and future targets."""

    # These lists grow one supervised example at a time.
    process_windows: list[np.ndarray] = []
    previous_target_windows: list[np.ndarray] = []
    future_targets: list[np.ndarray] = []
    prediction_timestamps: list[pd.Timestamp] = []

    # The first target must have a full input window before it.
    first_target_index = (
        lookback_hours + prediction_horizon_hours - 1
    )

    # Walk forward in time without shuffling rows.
    for target_index in range(first_target_index, len(timestamps)):
        # The input window ends before the prediction horizon.
        window_end = target_index - prediction_horizon_hours + 1
        window_start = window_end - lookback_hours

        # Select the process measurements for this LSTM window.
        process_window = process_values[window_start:window_end]

        # Select previous measured target values when configured as inputs.
        previous_target_window = target_values[window_start:window_end]

        # The supervised target belongs to the future target_index row.
        future_target = target_values[target_index]

        # Save the timestamp associated with the future target.
        prediction_timestamp = timestamps.iloc[target_index]

        # Defensive checks make indexing mistakes easier to diagnose.
        if len(process_window) != lookback_hours:
            raise ValueError("A process window has the wrong length")

        if len(previous_target_window) != lookback_hours:
            raise ValueError("A previous-target window has the wrong length")

        process_windows.append(process_window)
        previous_target_windows.append(previous_target_window)
        future_targets.append(future_target)
        prediction_timestamps.append(prediction_timestamp)

    return (
        np.asarray(process_windows, dtype=np.float64),
        np.asarray(previous_target_windows, dtype=np.float64),
        np.asarray(future_targets, dtype=np.float64),
        np.asarray(prediction_timestamps, dtype="datetime64[ns]"),
    )


def scale_three_dimensional_array(
    scaler: MinMaxScaler,
    array: np.ndarray,
) -> np.ndarray:
    """Scale a 3D sequence array by temporarily flattening its rows."""

    # Remember the original shape: samples, time steps, features.
    original_shape = array.shape

    # MinMaxScaler expects a 2D table.
    flattened = array.reshape(-1, original_shape[2])

    # Apply the scaler that was fitted on training data only.
    scaled_flattened = scaler.transform(flattened)

    # Restore the LSTM input shape.
    return scaled_flattened.reshape(original_shape)


def build_training_feature_profile(
    process_features: list[str],
    raw_training_windows: np.ndarray,
) -> dict[str, Any]:
    """Create simple training ranges for dashboard monitoring."""

    # Flatten overlapping training windows into a normal table.
    flattened = raw_training_windows.reshape(
        -1,
        raw_training_windows.shape[2],
    )

    profile: dict[str, Any] = {
        "method": "training-window range profile",
        "features": {},
    }

    # Store readable statistics for each process input.
    for column_index, feature_name in enumerate(process_features):
        values = flattened[:, column_index]
        profile["features"][feature_name] = {
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "mean": float(np.mean(values)),
            "standard_deviation": float(np.std(values)),
        }

    return profile


def main() -> int:
    """Prepare and save all sequence, scaler, and schema artifacts."""

    print_section("SEQUENCE PREPARATION")

    config = load_config()

    # Read configuration values using clear names.
    data_path = project_path(config["data"]["file_path"])
    timestamp_column = config["data"]["timestamp_column"]
    process_features = config["data"]["process_features"]
    target_columns = config["data"]["target_columns"]
    lookback_hours = config["sequence"]["lookback_hours"]
    prediction_horizon_hours = config["sequence"][
        "prediction_horizon_hours"
    ]
    use_previous_targets = config["sequence"]["use_previous_targets"]

    # Confirm split fractions before using them.
    train_fraction = config["split"]["train_fraction"]
    validation_fraction = config["split"]["validation_fraction"]
    test_fraction = config["split"]["test_fraction"]
    total_fraction = train_fraction + validation_fraction + test_fraction

    if not math.isclose(total_fraction, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        print("ERROR: Split fractions must add to 1.0")
        return 1

    if not data_path.exists():
        print("ERROR: Dataset was not found:", data_path)
        print("Run validate_data.py after placing the CSV in data/.")
        return 1

    # Load and chronologically order the original data.
    try:
        data = pd.read_csv(data_path)
    except Exception as error:
        print("ERROR: The CSV file could not be opened")
        print("Actual error:", error)
        return 1

    required_columns = [timestamp_column] + process_features + target_columns
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        print("ERROR: Required columns are missing:", missing_columns)
        return 1

    data[timestamp_column] = pd.to_datetime(
        data[timestamp_column],
        errors="coerce",
    )

    if data[timestamp_column].isna().any():
        print("ERROR: The timestamp column contains invalid values")
        return 1

    data = data.sort_values(timestamp_column).reset_index(drop=True)

    # Convert model columns to numeric values.
    process_data = data[process_features].apply(
        pd.to_numeric,
        errors="coerce",
    )
    target_data = data[target_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    arrays_to_validate = {
        "process data": process_data.to_numpy(),
        "target data": target_data.to_numpy(),
    }

    for name, array in arrays_to_validate.items():
        if np.isnan(array).any():
            print(f"ERROR: {name} contains missing or nonnumeric values")
            return 1
        if np.isinf(array).any():
            print(f"ERROR: {name} contains infinite values")
            return 1

    # Build unscaled windows and future targets.
    try:
        (
            raw_process_windows,
            raw_previous_target_windows,
            raw_future_targets,
            prediction_timestamps,
        ) = create_raw_sequences(
            process_values=process_data.to_numpy(),
            target_values=target_data.to_numpy(),
            timestamps=data[timestamp_column],
            lookback_hours=lookback_hours,
            prediction_horizon_hours=prediction_horizon_hours,
        )
    except Exception as error:
        print("ERROR: Sequences could not be created")
        print("Actual error:", error)
        return 1

    total_sequence_count = len(raw_future_targets)

    # Split sequentially so the future never leaks into the past.
    train_count = round(total_sequence_count * train_fraction)
    validation_count = round(total_sequence_count * validation_fraction)
    test_count = total_sequence_count - train_count - validation_count

    if min(train_count, validation_count, test_count) <= 0:
        print("ERROR: One of the data splits is empty")
        return 1

    train_end = train_count
    validation_end = train_count + validation_count

    X_process_train = raw_process_windows[:train_end]
    X_process_validation = raw_process_windows[train_end:validation_end]
    X_process_test = raw_process_windows[validation_end:]

    X_previous_targets_train = raw_previous_target_windows[:train_end]
    X_previous_targets_validation = raw_previous_target_windows[
        train_end:validation_end
    ]
    X_previous_targets_test = raw_previous_target_windows[validation_end:]

    y_train_actual = raw_future_targets[:train_end]
    y_validation_actual = raw_future_targets[train_end:validation_end]
    y_test_actual = raw_future_targets[validation_end:]

    timestamps_train = prediction_timestamps[:train_end]
    timestamps_validation = prediction_timestamps[train_end:validation_end]
    timestamps_test = prediction_timestamps[validation_end:]

    # Fit the process scaler using training windows only.
    process_scaler = MinMaxScaler(
        feature_range=(
            config["scaling"]["minimum"],
            config["scaling"]["maximum"],
        )
    )
    process_scaler.fit(
        X_process_train.reshape(-1, len(process_features))
    )

    # Scale every split using the same fitted process scaler.
    X_process_train_scaled = scale_three_dimensional_array(
        process_scaler,
        X_process_train,
    )
    X_process_validation_scaled = scale_three_dimensional_array(
        process_scaler,
        X_process_validation,
    )
    X_process_test_scaled = scale_three_dimensional_array(
        process_scaler,
        X_process_test,
    )

    # Fit one target scaler using training information only.
    target_scaler = MinMaxScaler(
        feature_range=(
            config["scaling"]["minimum"],
            config["scaling"]["maximum"],
        )
    )

    if use_previous_targets:
        target_scaler_training_data = np.vstack(
            [
                X_previous_targets_train.reshape(-1, len(target_columns)),
                y_train_actual,
            ]
        )
    else:
        target_scaler_training_data = y_train_actual

    target_scaler.fit(target_scaler_training_data)

    # Scale the future supervised targets.
    y_train_scaled = target_scaler.transform(y_train_actual)
    y_validation_scaled = target_scaler.transform(y_validation_actual)
    y_test_scaled = target_scaler.transform(y_test_actual)

    if use_previous_targets:
        # Scale previous target measurements with the same target scaler.
        X_previous_targets_train_scaled = scale_three_dimensional_array(
            target_scaler,
            X_previous_targets_train,
        )
        X_previous_targets_validation_scaled = (
            scale_three_dimensional_array(
                target_scaler,
                X_previous_targets_validation,
            )
        )
        X_previous_targets_test_scaled = scale_three_dimensional_array(
            target_scaler,
            X_previous_targets_test,
        )

        # Join 21 process values and two previous targets on the feature axis.
        X_train = np.concatenate(
            [X_process_train_scaled, X_previous_targets_train_scaled],
            axis=2,
        )
        X_validation = np.concatenate(
            [
                X_process_validation_scaled,
                X_previous_targets_validation_scaled,
            ],
            axis=2,
        )
        X_test = np.concatenate(
            [X_process_test_scaled, X_previous_targets_test_scaled],
            axis=2,
        )
        model_input_features = process_features + target_columns
    else:
        X_train = X_process_train_scaled
        X_validation = X_process_validation_scaled
        X_test = X_process_test_scaled
        model_input_features = process_features

    # Convert model arrays to float32 to reduce memory use.
    X_train = X_train.astype(np.float32)
    X_validation = X_validation.astype(np.float32)
    X_test = X_test.astype(np.float32)
    y_train_scaled = y_train_scaled.astype(np.float32)
    y_validation_scaled = y_validation_scaled.astype(np.float32)
    y_test_scaled = y_test_scaled.astype(np.float32)

    # Confirm that no invalid values were introduced by scaling.
    prepared_arrays = {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "y_train_scaled": y_train_scaled,
        "y_validation_scaled": y_validation_scaled,
        "y_test_scaled": y_test_scaled,
    }

    for name, array in prepared_arrays.items():
        if np.isnan(array).any() or np.isinf(array).any():
            print(f"ERROR: {name} contains NaN or infinite values")
            return 1

    # Verify strict chronological separation.
    if not (
        timestamps_train[-1] < timestamps_validation[0]
        and timestamps_validation[-1] < timestamps_test[0]
    ):
        print("ERROR: Chronological splits overlap")
        return 1

    # Create output paths from the configuration.
    artifact_dir = artifacts_directory(config)
    artifact_config = config["artifacts"]
    prepared_data_path = artifact_dir / artifact_config[
        "prepared_data_file"
    ]
    process_scaler_path = artifact_dir / artifact_config[
        "process_scaler_file"
    ]
    target_scaler_path = artifact_dir / artifact_config[
        "target_scaler_file"
    ]
    feature_schema_path = artifact_dir / artifact_config[
        "feature_schema_file"
    ]
    split_summary_path = artifact_dir / artifact_config[
        "split_summary_file"
    ]
    profile_path = artifact_dir / artifact_config[
        "training_feature_profile_file"
    ]

    # Save timestamp strings as normal Unicode arrays.
    # This allows later loading with allow_pickle=False.
    np.savez_compressed(
        prepared_data_path,
        X_train=X_train,
        y_train_scaled=y_train_scaled,
        X_validation=X_validation,
        y_validation_scaled=y_validation_scaled,
        X_test=X_test,
        y_test_scaled=y_test_scaled,
        y_train_actual=y_train_actual.astype(np.float32),
        y_validation_actual=y_validation_actual.astype(np.float32),
        y_test_actual=y_test_actual.astype(np.float32),
        timestamps_train=np.asarray(timestamps_train.astype(str), dtype=str),
        timestamps_validation=np.asarray(
            timestamps_validation.astype(str),
            dtype=str,
        ),
        timestamps_test=np.asarray(timestamps_test.astype(str), dtype=str),
    )

    # Save the fitted preprocessing objects.
    joblib.dump(process_scaler, process_scaler_path)
    joblib.dump(target_scaler, target_scaler_path)

    # Save the exact feature order used by the model.
    feature_schema = {
        "timestamp_column": timestamp_column,
        "process_features": process_features,
        "target_columns": target_columns,
        "model_input_features": model_input_features,
        "lookback_hours": int(lookback_hours),
        "prediction_horizon_hours": int(prediction_horizon_hours),
        "use_previous_targets": bool(use_previous_targets),
        "number_of_input_features": int(len(model_input_features)),
    }
    save_json(feature_schema, feature_schema_path)

    # Save a readable description of the chronological split.
    split_summary = {
        "raw_rows": int(len(data)),
        "total_sequences": int(total_sequence_count),
        "training_sequences": int(len(X_train)),
        "validation_sequences": int(len(X_validation)),
        "test_sequences": int(len(X_test)),
        "first_training_timestamp": str(timestamps_train[0]),
        "last_training_timestamp": str(timestamps_train[-1]),
        "first_validation_timestamp": str(timestamps_validation[0]),
        "last_validation_timestamp": str(timestamps_validation[-1]),
        "first_test_timestamp": str(timestamps_test[0]),
        "last_test_timestamp": str(timestamps_test[-1]),
    }
    save_json(split_summary, split_summary_path)

    # Save simple input ranges for the public dashboard status check.
    training_profile = build_training_feature_profile(
        process_features,
        X_process_train,
    )
    save_json(training_profile, profile_path)

    print("Sequence preparation completed.")
    print("X_train shape:", X_train.shape)
    print("X_validation shape:", X_validation.shape)
    print("X_test shape:", X_test.shape)
    print("Saved:", prepared_data_path)
    print("Saved:", process_scaler_path)
    print("Saved:", target_scaler_path)
    print("Saved:", feature_schema_path)
    print("Saved:", split_summary_path)
    print("Saved:", profile_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
