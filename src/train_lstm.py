"""Build, train, save, and track the flotation LSTM soft sensor."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlflow
import mlflow.tensorflow
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

# Support direct execution from PyCharm and module execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.project_utils import (  # noqa: E402
    CONFIG_PATH,
    artifacts_directory,
    get_mlflow_tracking_uri,
    load_config,
    print_section,
    save_json,
)


def build_lstm_model(
    sequence_length: int,
    input_feature_count: int,
    lstm_units: list[int],
    dropout_rate: float,
    output_units: int,
    output_activation: str,
) -> Sequential:
    """Create the configured stacked LSTM model."""

    # Give the model a readable name in TensorFlow and MLflow.
    model = Sequential(name="flotation_lstm")

    # Define the expected three-dimensional LSTM input shape.
    model.add(
        Input(
            shape=(sequence_length, input_feature_count),
            name="process_sequence",
        )
    )

    # Add each configured LSTM layer in order.
    for layer_index, units in enumerate(lstm_units):
        is_last_lstm_layer = layer_index == len(lstm_units) - 1

        # All LSTM layers except the last return a full sequence.
        model.add(
            LSTM(
                units=units,
                return_sequences=not is_last_lstm_layer,
                name=f"lstm_{layer_index + 1}",
            )
        )

        # Add dropout only when the configured rate is greater than zero.
        if dropout_rate > 0:
            model.add(
                Dropout(
                    rate=dropout_rate,
                    name=f"dropout_{layer_index + 1}",
                )
            )

    # Produce the two soft-sensor quality estimates.
    model.add(
        Dense(
            units=output_units,
            activation=output_activation,
            name="quality_predictions",
        )
    )

    return model


def load_prepared_training_data(
    prepared_data_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load the training and validation arrays from the NPZ artifact."""

    if not prepared_data_path.exists():
        raise FileNotFoundError(
            f"Prepared sequences were not found: {prepared_data_path}\n"
            "Run prepare_sequences.py first."
        )

    # allow_pickle=False is safe because timestamps are stored as strings.
    with np.load(prepared_data_path, allow_pickle=False) as prepared_data:
        X_train = prepared_data["X_train"].astype(np.float32)
        y_train = prepared_data["y_train_scaled"].astype(np.float32)
        X_validation = prepared_data["X_validation"].astype(np.float32)
        y_validation = prepared_data[
            "y_validation_scaled"
        ].astype(np.float32)
        test_sample_count = int(len(prepared_data["X_test"]))

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        test_sample_count,
    )


def check_training_arrays(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    expected_lookback: int,
    expected_output_count: int,
) -> None:
    """Raise a clear error when prepared arrays are incompatible."""

    if X_train.ndim != 3 or X_validation.ndim != 3:
        raise ValueError("LSTM input arrays must have three dimensions")

    if y_train.ndim != 2 or y_validation.ndim != 2:
        raise ValueError("Target arrays must have two dimensions")

    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError("Training input and target counts do not match")

    if X_validation.shape[0] != y_validation.shape[0]:
        raise ValueError("Validation input and target counts do not match")

    if X_train.shape[1] != expected_lookback:
        raise ValueError("Prepared lookback length does not match config")

    if X_validation.shape[1:] != X_train.shape[1:]:
        raise ValueError("Training and validation input shapes differ")

    if y_train.shape[1] != expected_output_count:
        raise ValueError("Prepared target count does not match config")

    if y_validation.shape[1] != expected_output_count:
        raise ValueError("Validation target count does not match config")

    arrays = {
        "X_train": X_train,
        "y_train": y_train,
        "X_validation": X_validation,
        "y_validation": y_validation,
    }

    for name, array in arrays.items():
        if np.isnan(array).any() or np.isinf(array).any():
            raise ValueError(f"{name} contains NaN or infinite values")


def main() -> int:
    """Train the model and save local and MLflow artifacts."""

    print_section("LSTM MODEL TRAINING")

    config = load_config()
    artifact_dir = artifacts_directory(config)
    artifact_config = config["artifacts"]

    # Create all artifact paths in one place.
    prepared_data_path = artifact_dir / artifact_config[
        "prepared_data_file"
    ]
    model_path = artifact_dir / artifact_config["model_file"]
    history_path = artifact_dir / artifact_config[
        "training_history_file"
    ]
    metadata_path = artifact_dir / artifact_config[
        "training_metadata_file"
    ]
    mlflow_run_path = artifact_dir / artifact_config["mlflow_run_file"]
    feature_schema_path = artifact_dir / artifact_config[
        "feature_schema_file"
    ]
    process_scaler_path = artifact_dir / artifact_config[
        "process_scaler_file"
    ]
    target_scaler_path = artifact_dir / artifact_config[
        "target_scaler_file"
    ]
    validation_report_path = artifact_dir / artifact_config[
        "data_validation_report_file"
    ]
    split_summary_path = artifact_dir / artifact_config[
        "split_summary_file"
    ]
    profile_path = artifact_dir / artifact_config[
        "training_feature_profile_file"
    ]
    model_summary_path = artifact_dir / "model_summary.txt"

    # Read model and training settings.
    random_seed = int(config["project"]["random_seed"])
    lookback_hours = int(config["sequence"]["lookback_hours"])
    prediction_horizon_hours = int(
        config["sequence"]["prediction_horizon_hours"]
    )
    use_previous_targets = bool(
        config["sequence"]["use_previous_targets"]
    )
    lstm_units = list(config["model"]["lstm_units"])
    output_units = int(config["model"]["output_units"])
    output_activation = str(config["model"]["output_activation"])
    dropout_rate = float(config["model"]["dropout"])
    epochs = int(config["training"]["epochs"])
    batch_size = int(config["training"]["batch_size"])
    learning_rate = float(config["training"]["learning_rate"])
    loss_function = str(config["training"]["loss"])
    shuffle = bool(config["training"]["shuffle"])

    # Use fixed seeds to make repeated runs more reproducible.
    random.seed(random_seed)
    np.random.seed(random_seed)
    tf.random.set_seed(random_seed)

    # Load prepared arrays.
    try:
        (
            X_train,
            y_train,
            X_validation,
            y_validation,
            test_sample_count,
        ) = load_prepared_training_data(prepared_data_path)

        check_training_arrays(
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
            expected_lookback=lookback_hours,
            expected_output_count=output_units,
        )
    except Exception as error:
        print("ERROR: Prepared training data could not be used")
        print("Actual error:", error)
        return 1

    sequence_length = int(X_train.shape[1])
    input_feature_count = int(X_train.shape[2])

    # Validate a few model settings before TensorFlow starts training.
    if config["model"]["type"].upper() != "LSTM":
        print("ERROR: model.type must be LSTM")
        return 1

    if not lstm_units or any(units <= 0 for units in lstm_units):
        print("ERROR: lstm_units must contain positive integers")
        return 1

    if not 0 <= dropout_rate < 1:
        print("ERROR: dropout must be at least 0 and below 1")
        return 1

    # Build and compile the configured network.
    model = build_lstm_model(
        sequence_length=sequence_length,
        input_feature_count=input_feature_count,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate,
        output_units=output_units,
        output_activation=output_activation,
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=loss_function,
        metrics=["mae"],
    )

    # Save a readable text model summary.
    with model_summary_path.open("w", encoding="utf-8") as file:
        model.summary(print_fn=lambda line: file.write(line + "\n"))

    model.summary()

    # Create early stopping and best-model checkpoint callbacks.
    callbacks: list[Any] = []
    early_config = config["early_stopping"]
    monitor = str(early_config["monitor"])

    if early_config["enabled"]:
        callbacks.append(
            EarlyStopping(
                monitor=monitor,
                patience=int(early_config["patience"]),
                restore_best_weights=bool(
                    early_config["restore_best_weights"]
                ),
                mode="min",
                verbose=1,
            )
        )

    callbacks.append(
        ModelCheckpoint(
            filepath=model_path,
            monitor=monitor,
            save_best_only=True,
            save_weights_only=False,
            mode="min",
            verbose=1,
        )
    )

    # Configure MLflow to use the local Docker tracking server.
    mlflow_config = config.get("mlflow", {})
    mlflow_enabled = bool(mlflow_config.get("enabled", True))
    tracking_uri = get_mlflow_tracking_uri(config)
    experiment_name = mlflow_config.get(
        "experiment_name",
        "flotation-lstm-experiments",
    )
    log_model_to_mlflow = bool(mlflow_config.get("log_model", True))

    run_id: str | None = None
    run_started = False

    try:
        if mlflow_enabled:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)

            # Log epoch metrics automatically, but log the final model ourselves.
            mlflow.tensorflow.autolog(
                log_models=False,
                log_every_epoch=True,
                silent=True,
            )

            run = mlflow.start_run(run_name="flotation-lstm-training")
            run_id = run.info.run_id
            run_started = True

            # Record the settings that define this training run.
            mlflow.log_params(
                {
                    "project_name": config["project"]["name"],
                    "model_type": config["model"]["type"],
                    "lookback_hours": lookback_hours,
                    "prediction_horizon_hours": prediction_horizon_hours,
                    "use_previous_targets": str(use_previous_targets),
                    "lstm_units": str(lstm_units),
                    "dropout_rate": dropout_rate,
                    "learning_rate": learning_rate,
                    "loss_function": loss_function,
                    "batch_size": batch_size,
                    "maximum_epochs": epochs,
                    "shuffle": str(shuffle),
                    "random_seed": random_seed,
                    "input_feature_count": input_feature_count,
                    "output_count": output_units,
                    "training_samples": len(X_train),
                    "validation_samples": len(X_validation),
                    "test_samples": test_sample_count,
                }
            )

            mlflow.set_tag("training_status", "started")
            print("MLflow tracking URI:", tracking_uri)
            print("MLflow run ID:", run_id)

        # Start the actual TensorFlow training.
        training_start = time.perf_counter()

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_validation, y_validation),
            epochs=epochs,
            batch_size=batch_size,
            shuffle=shuffle,
            callbacks=callbacks,
            verbose=1,
        )

        training_duration = time.perf_counter() - training_start

        # Convert Keras history into a readable CSV file.
        history_dataframe = pd.DataFrame(history.history)
        history_dataframe.insert(
            0,
            "epoch",
            range(1, len(history_dataframe) + 1),
        )
        history_dataframe.to_csv(history_path, index=False)

        # The checkpoint file contains the best validation-loss model.
        best_model = tf.keras.models.load_model(model_path, compile=False)
        best_model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=loss_function,
            metrics=["mae"],
        )

        # Evaluate training and validation sets with the selected model.
        training_results = best_model.evaluate(
            X_train,
            y_train,
            verbose=0,
            return_dict=True,
        )
        validation_results = best_model.evaluate(
            X_validation,
            y_validation,
            verbose=0,
            return_dict=True,
        )

        best_row_index = int(history_dataframe["val_loss"].idxmin())
        best_epoch = int(history_dataframe.loc[best_row_index, "epoch"])
        best_validation_loss = float(
            history_dataframe.loc[best_row_index, "val_loss"]
        )

        # Save local training metadata for promotion and the dashboard.
        metadata = {
            "project_name": config["project"]["name"],
            "model_name": config["project"]["model_name"],
            "model_type": config["model"]["type"],
            "lstm_units": lstm_units,
            "sequence_length": sequence_length,
            "input_feature_count": input_feature_count,
            "output_count": output_units,
            "maximum_epochs": epochs,
            "completed_epochs": int(len(history_dataframe)),
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "training_loss": float(training_results["loss"]),
            "training_mae": float(training_results["mae"]),
            "validation_loss": float(validation_results["loss"]),
            "validation_mae": float(validation_results["mae"]),
            "training_duration_seconds": float(training_duration),
            "random_seed": random_seed,
            "mlflow_run_id": run_id,
        }
        save_json(metadata, metadata_path)

        if mlflow_enabled:
            # Add final summary metrics to the same MLflow run.
            mlflow.log_metrics(
                {
                    "training_duration_seconds": float(
                        training_duration
                    ),
                    "completed_epochs": float(len(history_dataframe)),
                    "best_epoch": float(best_epoch),
                    "best_validation_loss": best_validation_loss,
                    "final_training_loss": float(
                        training_results["loss"]
                    ),
                    "final_training_mae": float(
                        training_results["mae"]
                    ),
                    "final_validation_loss": float(
                        validation_results["loss"]
                    ),
                    "final_validation_mae": float(
                        validation_results["mae"]
                    ),
                }
            )

            # Log small supporting files under a clear artifact folder.
            support_files = [
                CONFIG_PATH,
                model_summary_path,
                history_path,
                metadata_path,
                feature_schema_path,
                process_scaler_path,
                target_scaler_path,
                validation_report_path,
                split_summary_path,
                profile_path,
            ]

            for path in support_files:
                if path.exists():
                    mlflow.log_artifact(
                        str(path),
                        artifact_path="training_support",
                    )

            # Log the Keras model at the stable MLflow path "model".
            if log_model_to_mlflow:
                mlflow.tensorflow.log_model(
                    best_model,
                    name="model",
                    input_example=X_validation[:1],
                )

            mlflow.set_tag("training_status", "completed")

        print("Training completed.")
        print("Best epoch:", best_epoch)
        print("Best validation loss:", best_validation_loss)
        print("Saved model:", model_path)
        print("Saved training history:", history_path)
        print("Next step: run evaluate_model.py")
        return 0

    except Exception as error:
        print("ERROR: LSTM training failed")
        print("Actual error type:", type(error).__name__)
        print("Actual error:", error)

        if mlflow_enabled and run_started:
            try:
                mlflow.set_tag("training_status", "failed")
                mlflow.set_tag("failure_message", str(error))
            except Exception:
                pass

        if mlflow_enabled and not run_started:
            print(
                "Check that the MLflow Docker service is running at "
                f"{tracking_uri}."
            )

        return 1

    finally:
        # Save the run ID locally so evaluation and promotion can reuse it.
        if run_id:
            run_information = {
                "run_id": run_id,
                "experiment_name": experiment_name,
                "tracking_uri": tracking_uri,
                "model_artifact_path": "model",
            }
            save_json(run_information, mlflow_run_path)

        if mlflow.active_run() is not None:
            mlflow.end_run()


if __name__ == "__main__":
    raise SystemExit(main())
