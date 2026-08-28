"""Evaluate the saved LSTM and create dashboard replay artifacts."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Support direct file execution and module execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.project_utils import (  # noqa: E402
    artifacts_directory,
    get_mlflow_tracking_uri,
    load_config,
    load_json,
    print_section,
    require_file,
    save_json,
)


def calculate_metrics(
    actual_values: np.ndarray,
    predicted_values: np.ndarray,
) -> dict[str, float]:
    """Calculate standard regression metrics for one target."""

    residuals = actual_values - predicted_values
    mse = mean_squared_error(actual_values, predicted_values)

    return {
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(math.sqrt(mse)),
        "r2": float(r2_score(actual_values, predicted_values)),
        "bias": float(np.mean(residuals)),
    }


def create_prediction_plot(
    timestamps: pd.DatetimeIndex,
    actual_values: np.ndarray,
    predicted_values: np.ndarray,
    target_name: str,
    output_path: Path,
) -> None:
    """Save one actual-versus-predicted time-series plot."""

    plt.figure(figsize=(12, 6))
    plt.plot(timestamps, actual_values, label="Actual")
    plt.plot(timestamps, predicted_values, label="Predicted")
    plt.title(f"Actual versus Predicted {target_name}")
    plt.xlabel("Time")
    plt.ylabel(target_name)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def create_residual_plot(
    predicted_iron: np.ndarray,
    iron_residuals: np.ndarray,
    predicted_silica: np.ndarray,
    silica_residuals: np.ndarray,
    output_path: Path,
) -> None:
    """Save side-by-side residual plots for both outputs."""

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(predicted_iron, iron_residuals, alpha=0.5)
    axes[0].axhline(0, linestyle="--")
    axes[0].set_title("Iron Prediction Residuals")
    axes[0].set_xlabel("Predicted Iron Concentrate")
    axes[0].set_ylabel("Actual - Predicted")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].scatter(predicted_silica, silica_residuals, alpha=0.5)
    axes[1].axhline(0, linestyle="--")
    axes[1].set_title("Silica Prediction Residuals")
    axes[1].set_xlabel("Predicted Silica Concentrate")
    axes[1].set_ylabel("Actual - Predicted")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def create_training_history_plot(
    history_path: Path,
    output_path: Path,
) -> bool:
    """Save the training and validation loss plot when history exists."""

    if not history_path.exists():
        return False

    history = pd.read_csv(history_path)
    required_columns = {"epoch", "loss", "val_loss"}

    if not required_columns.issubset(history.columns):
        return False

    plt.figure(figsize=(10, 6))
    plt.plot(history["epoch"], history["loss"], label="Training loss")
    plt.plot(
        history["epoch"],
        history["val_loss"],
        label="Validation loss",
    )
    plt.title("LSTM Training History")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    return True


def log_evaluation_to_mlflow(
    config: dict[str, Any],
    metrics: dict[str, Any],
    output_paths: list[Path],
    mlflow_run_path: Path,
) -> None:
    """Add test metrics and files to the training MLflow run."""

    mlflow_config = config.get("mlflow", {})
    if not mlflow_config.get("enabled", True):
        return

    tracking_uri = get_mlflow_tracking_uri(config)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(
        mlflow_config.get(
            "experiment_name",
            "flotation-lstm-experiments",
        )
    )

    run_id: str | None = None
    if mlflow_run_path.exists():
        run_id = load_json(mlflow_run_path).get("run_id")

    # Convert nested JSON metrics into flat MLflow metric names.
    flat_metrics = {
        "test_iron_mae": metrics["iron_concentrate"]["mae"],
        "test_iron_rmse": metrics["iron_concentrate"]["rmse"],
        "test_iron_r2": metrics["iron_concentrate"]["r2"],
        "test_iron_bias": metrics["iron_concentrate"]["bias"],
        "test_silica_mae": metrics["silica_concentrate"]["mae"],
        "test_silica_rmse": metrics["silica_concentrate"]["rmse"],
        "test_silica_r2": metrics["silica_concentrate"]["r2"],
        "test_silica_bias": metrics["silica_concentrate"]["bias"],
        "test_sample_count": float(metrics["test_samples"]),
        "test_prediction_duration_seconds": metrics[
            "prediction_duration_seconds"
        ],
    }

    persistence = metrics.get("persistence_baseline")
    if persistence:
        flat_metrics.update(
            {
                "persistence_iron_rmse": persistence[
                    "iron_concentrate"
                ]["rmse"],
                "persistence_iron_r2": persistence[
                    "iron_concentrate"
                ]["r2"],
                "persistence_silica_rmse": persistence[
                    "silica_concentrate"
                ]["rmse"],
                "persistence_silica_r2": persistence[
                    "silica_concentrate"
                ]["r2"],
            }
        )

    try:
        # Reopen the training run when its ID is available.
        if run_id:
            mlflow.start_run(run_id=run_id)
        else:
            mlflow.start_run(
                run_name="flotation-lstm-evaluation"
            )

        # Add the held-out test results to the active MLflow run.
        mlflow.log_metrics(flat_metrics)
        mlflow.set_tag("evaluation_status", "completed")
        mlflow.set_tag(
            "evaluation_dataset",
            "held-out chronological test split",
        )

        # Upload each generated evaluation file under one MLflow folder.
        for output_path in output_paths:
            if output_path.exists():
                mlflow.log_artifact(
                    str(output_path),
                    artifact_path="evaluation",
                )

        print("Evaluation metrics and artifacts were logged to MLflow.")

    except Exception as error:
        # Evaluation files remain useful even when the local server is stopped.
        print("WARNING: MLflow evaluation logging was skipped.")
        print("Actual MLflow error:", error)
        print("Expected MLflow URI:", tracking_uri)

    finally:
        # Always close the active run so later scripts start cleanly.
        if mlflow.active_run() is not None:
            mlflow.end_run()


def main() -> int:
    """Generate test predictions, metrics, figures, and replay data."""

    print_section("MODEL EVALUATION")

    config = load_config()
    artifact_dir = artifacts_directory(config)
    artifact_config = config["artifacts"]

    # Build all required input paths.
    prepared_data_path = artifact_dir / artifact_config[
        "prepared_data_file"
    ]
    model_path = artifact_dir / artifact_config["model_file"]
    process_scaler_path = artifact_dir / artifact_config[
        "process_scaler_file"
    ]
    target_scaler_path = artifact_dir / artifact_config[
        "target_scaler_file"
    ]
    history_path = artifact_dir / artifact_config[
        "training_history_file"
    ]
    mlflow_run_path = artifact_dir / artifact_config["mlflow_run_file"]

    # Build all output paths.
    metrics_path = artifact_dir / artifact_config["metrics_file"]
    predictions_path = artifact_dir / artifact_config[
        "predictions_file"
    ]
    replay_path = artifact_dir / artifact_config["replay_file"]
    iron_plot_path = artifact_dir / "iron_predictions.png"
    silica_plot_path = artifact_dir / "silica_predictions.png"
    residual_plot_path = artifact_dir / "residual_plots.png"
    history_plot_path = artifact_dir / "training_history.png"

    # Stop with clear instructions when a prior pipeline stage was skipped.
    try:
        require_file(
            prepared_data_path,
            "Run prepare_sequences.py first.",
        )
        require_file(model_path, "Run train_lstm.py first.")
        require_file(
            process_scaler_path,
            "Run prepare_sequences.py first.",
        )
        require_file(
            target_scaler_path,
            "Run prepare_sequences.py first.",
        )
    except FileNotFoundError as error:
        print("ERROR:", error)
        return 1

    # Load held-out test arrays.
    try:
        with np.load(prepared_data_path, allow_pickle=False) as prepared:
            X_test = prepared["X_test"].astype(np.float32)
            y_test_scaled = prepared["y_test_scaled"].astype(np.float32)
            y_test_actual = prepared["y_test_actual"].astype(np.float32)
            timestamp_strings = prepared["timestamps_test"]
    except Exception as error:
        print("ERROR: Prepared test arrays could not be loaded")
        print("Actual error:", error)
        return 1

    timestamps_test = pd.to_datetime(timestamp_strings, errors="coerce")

    if timestamps_test.isna().any():
        print("ERROR: Test timestamps contain invalid values")
        return 1

    if X_test.ndim != 3:
        print("ERROR: X_test must be a three-dimensional array")
        return 1

    if y_test_scaled.ndim != 2 or y_test_actual.ndim != 2:
        print("ERROR: Test target arrays must be two-dimensional")
        return 1

    if not (
        len(X_test) == len(y_test_scaled) == len(y_test_actual)
        == len(timestamps_test)
    ):
        print("ERROR: Test array and timestamp counts do not match")
        return 1

    # Load the fitted scalers and selected Keras model.
    try:
        process_scaler = joblib.load(process_scaler_path)
        target_scaler = joblib.load(target_scaler_path)
        model = tf.keras.models.load_model(model_path, compile=False)
    except Exception as error:
        print("ERROR: Model artifacts could not be loaded")
        print("Actual error:", error)
        return 1

    # Confirm that the model and saved test data agree.
    if model.input_shape[1] != X_test.shape[1]:
        print("ERROR: Model and test sequence lengths differ")
        return 1

    if model.input_shape[2] != X_test.shape[2]:
        print("ERROR: Model and test feature counts differ")
        return 1

    target_columns = config["data"]["target_columns"]
    process_features = config["data"]["process_features"]
    target_count = len(target_columns)
    process_feature_count = len(process_features)

    if model.output_shape[1] != target_count:
        print("ERROR: Model output count does not match target count")
        return 1

    # Generate scaled predictions and measure inference time.
    prediction_start = time.perf_counter()
    y_prediction_scaled = model.predict(
        X_test,
        batch_size=int(config["training"]["batch_size"]),
        verbose=0,
    )
    prediction_duration = time.perf_counter() - prediction_start

    if y_prediction_scaled.shape != y_test_scaled.shape:
        print("ERROR: Prediction and target shapes do not match")
        return 1

    if np.isnan(y_prediction_scaled).any() or np.isinf(
        y_prediction_scaled
    ).any():
        print("ERROR: Predictions contain NaN or infinite values")
        return 1

    # Convert scaled predictions back to physical percentages.
    y_prediction_actual = target_scaler.inverse_transform(
        y_prediction_scaled
    )
    y_test_reconstructed = target_scaler.inverse_transform(
        y_test_scaled
    )

    if not np.allclose(
        y_test_reconstructed,
        y_test_actual,
        rtol=1e-5,
        atol=1e-5,
    ):
        maximum_difference = float(
            np.max(np.abs(y_test_reconstructed - y_test_actual))
        )
        print("ERROR: Saved actual targets do not match inverse scaling")
        print("Maximum difference:", maximum_difference)
        return 1

    # The project has exactly two quality outputs in the configured order.
    actual_iron = y_test_actual[:, 0]
    predicted_iron = y_prediction_actual[:, 0]
    actual_silica = y_test_actual[:, 1]
    predicted_silica = y_prediction_actual[:, 1]

    iron_metrics = calculate_metrics(actual_iron, predicted_iron)
    silica_metrics = calculate_metrics(actual_silica, predicted_silica)

    # Reconstruct the most recent process inputs used by every prediction.
    last_process_inputs_scaled = X_test[
        :, -1, :process_feature_count
    ]
    last_process_inputs_actual = process_scaler.inverse_transform(
        last_process_inputs_scaled
    )

    # Create the main actual-versus-predicted table.
    evaluation_table = pd.DataFrame(
        {
            "Timestamp": timestamps_test,
            "Actual Iron Concentrate": actual_iron,
            "Predicted Iron Concentrate": predicted_iron,
            "Iron Residual": actual_iron - predicted_iron,
            "Iron Absolute Error": np.abs(actual_iron - predicted_iron),
            "Actual Silica Concentrate": actual_silica,
            "Predicted Silica Concentrate": predicted_silica,
            "Silica Residual": actual_silica - predicted_silica,
            "Silica Absolute Error": np.abs(
                actual_silica - predicted_silica
            ),
        }
    )

    # Add the latest raw process values used by each LSTM window.
    for column_index, feature_name in enumerate(process_features):
        evaluation_table[
            f"Input | {feature_name}"
        ] = last_process_inputs_actual[:, column_index]

    # Compare the LSTM with a simple previous-value persistence baseline.
    persistence_metrics: dict[str, Any] | None = None

    if config["sequence"]["use_previous_targets"]:
        previous_targets_scaled = X_test[:, -1, -target_count:]
        previous_targets_actual = target_scaler.inverse_transform(
            previous_targets_scaled
        )

        evaluation_table["Persistence Iron Concentrate"] = (
            previous_targets_actual[:, 0]
        )
        evaluation_table["Persistence Silica Concentrate"] = (
            previous_targets_actual[:, 1]
        )

        persistence_metrics = {
            "iron_concentrate": calculate_metrics(
                actual_iron,
                previous_targets_actual[:, 0],
            ),
            "silica_concentrate": calculate_metrics(
                actual_silica,
                previous_targets_actual[:, 1],
            ),
        }

    # Sort once before assigning replay-step numbers.
    evaluation_table = evaluation_table.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    # Save a complete evaluation table.
    evaluation_table.to_csv(predictions_path, index=False)

    # The dashboard replays this held-out table one row at a time.
    replay_table = evaluation_table.copy()
    replay_table.insert(
        0,
        "Replay Step",
        range(1, len(replay_table) + 1),
    )
    replay_table.to_csv(replay_path, index=False)

    # Save metrics in a simple JSON structure used by the dashboard.
    metrics: dict[str, Any] = {
        "iron_concentrate": iron_metrics,
        "silica_concentrate": silica_metrics,
        "test_samples": int(len(X_test)),
        "prediction_duration_seconds": float(prediction_duration),
        "model_filename": artifact_config["model_file"],
        "evaluation_mode": "held-out chronological test split",
    }

    if persistence_metrics:
        metrics["persistence_baseline"] = persistence_metrics

    save_json(metrics, metrics_path)

    # Save model-quality figures for the README and MLflow.
    create_prediction_plot(
        timestamps=timestamps_test,
        actual_values=actual_iron,
        predicted_values=predicted_iron,
        target_name=target_columns[0],
        output_path=iron_plot_path,
    )
    create_prediction_plot(
        timestamps=timestamps_test,
        actual_values=actual_silica,
        predicted_values=predicted_silica,
        target_name=target_columns[1],
        output_path=silica_plot_path,
    )
    create_residual_plot(
        predicted_iron=predicted_iron,
        iron_residuals=actual_iron - predicted_iron,
        predicted_silica=predicted_silica,
        silica_residuals=actual_silica - predicted_silica,
        output_path=residual_plot_path,
    )

    history_plot_created = create_training_history_plot(
        history_path,
        history_plot_path,
    )

    output_paths = [
        metrics_path,
        predictions_path,
        replay_path,
        iron_plot_path,
        silica_plot_path,
        residual_plot_path,
    ]

    if history_plot_created:
        output_paths.append(history_plot_path)

    # Add the evaluation results to the training MLflow run.
    log_evaluation_to_mlflow(
        config=config,
        metrics=metrics,
        output_paths=output_paths,
        mlflow_run_path=mlflow_run_path,
    )

    print("Evaluation completed.")
    print("Test samples:", len(X_test))
    print("Iron metrics:", iron_metrics)
    print("Silica metrics:", silica_metrics)
    print("Saved metrics:", metrics_path)
    print("Saved predictions:", predictions_path)
    print("Saved dashboard replay data:", replay_path)
    print("Next step: run inference_smoke_test.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
