"""Reusable artifact loading and one-window soft-sensor inference."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

# Support direct execution and imports from the project root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.project_utils import load_config, load_json, require_file  # noqa: E402


class SoftSensorPredictor:
    """Load the saved model bundle and predict from one raw time window."""

    def __init__(
        self,
        artifact_directory: Path,
        config: dict[str, Any] | None = None,
    ) -> None:
        """Load model, scalers, and feature schema from one directory."""

        self.config = config or load_config()
        self.artifact_directory = artifact_directory.resolve()
        artifact_config = self.config["artifacts"]

        # Create the expected artifact paths.
        self.model_path = self.artifact_directory / artifact_config[
            "model_file"
        ]
        self.process_scaler_path = (
            self.artifact_directory
            / artifact_config["process_scaler_file"]
        )
        self.target_scaler_path = (
            self.artifact_directory
            / artifact_config["target_scaler_file"]
        )
        self.feature_schema_path = (
            self.artifact_directory
            / artifact_config["feature_schema_file"]
        )

        # Check every required file before loading large objects.
        require_file(self.model_path)
        require_file(self.process_scaler_path)
        require_file(self.target_scaler_path)
        require_file(self.feature_schema_path)

        # Load the preprocessing objects and schema.
        self.process_scaler = joblib.load(self.process_scaler_path)
        self.target_scaler = joblib.load(self.target_scaler_path)
        self.feature_schema = load_json(self.feature_schema_path)

        # Load the Keras model without recompiling it for inference.
        self.model = tf.keras.models.load_model(
            self.model_path,
            compile=False,
        )

        # Keep frequently used settings as readable attributes.
        self.process_features = self.feature_schema["process_features"]
        self.target_columns = self.feature_schema["target_columns"]
        self.lookback_hours = int(
            self.feature_schema["lookback_hours"]
        )
        self.use_previous_targets = bool(
            self.feature_schema["use_previous_targets"]
        )

        self._check_artifact_compatibility()

    def _check_artifact_compatibility(self) -> None:
        """Confirm that model, scalers, and schema agree."""

        expected_input_features = len(self.process_features)

        if self.use_previous_targets:
            expected_input_features += len(self.target_columns)

        if self.process_scaler.n_features_in_ != len(
            self.process_features
        ):
            raise ValueError("Process scaler feature count is incorrect")

        if self.target_scaler.n_features_in_ != len(
            self.target_columns
        ):
            raise ValueError("Target scaler feature count is incorrect")

        if self.model.input_shape[1] != self.lookback_hours:
            raise ValueError("Model lookback length is incorrect")

        if self.model.input_shape[2] != expected_input_features:
            raise ValueError("Model input feature count is incorrect")

        if self.model.output_shape[1] != len(self.target_columns):
            raise ValueError("Model output count is incorrect")

    def prepare_window(self, raw_window: pd.DataFrame) -> np.ndarray:
        """Validate and scale one raw input window for the LSTM."""

        # A prediction needs exactly the configured number of rows.
        if len(raw_window) != self.lookback_hours:
            raise ValueError(
                f"Expected {self.lookback_hours} rows, "
                f"but received {len(raw_window)}"
            )

        required_columns = list(self.process_features)
        if self.use_previous_targets:
            required_columns += list(self.target_columns)

        missing_columns = [
            column
            for column in required_columns
            if column not in raw_window.columns
        ]
        if missing_columns:
            raise ValueError(f"Input columns are missing: {missing_columns}")

        # Convert process measurements to numeric values.
        process_values = raw_window[self.process_features].apply(
            pd.to_numeric,
            errors="coerce",
        )

        if process_values.isna().any().any():
            raise ValueError("Process inputs contain missing values")

        process_array = process_values.to_numpy(dtype=np.float64)
        if np.isinf(process_array).any():
            raise ValueError("Process inputs contain infinite values")

        process_scaled = self.process_scaler.transform(process_array)

        if self.use_previous_targets:
            previous_targets = raw_window[self.target_columns].apply(
                pd.to_numeric,
                errors="coerce",
            )

            if previous_targets.isna().any().any():
                raise ValueError("Previous targets contain missing values")

            previous_target_array = previous_targets.to_numpy(
                dtype=np.float64
            )
            if np.isinf(previous_target_array).any():
                raise ValueError("Previous targets contain infinite values")

            previous_targets_scaled = self.target_scaler.transform(
                previous_target_array
            )
            combined_input = np.hstack(
                [process_scaled, previous_targets_scaled]
            )
        else:
            combined_input = process_scaled

        # Add a batch dimension: (1, time steps, features).
        return combined_input[np.newaxis, ...].astype(np.float32)

    def predict_window(self, raw_window: pd.DataFrame) -> dict[str, float]:
        """Return actual-scale predictions for one raw input window."""

        model_input = self.prepare_window(raw_window)

        prediction_scaled = self.model.predict(
            model_input,
            verbose=0,
        )

        if np.isnan(prediction_scaled).any():
            raise ValueError("Prediction contains NaN values")

        if np.isinf(prediction_scaled).any():
            raise ValueError("Prediction contains infinite values")

        prediction_actual = self.target_scaler.inverse_transform(
            prediction_scaled
        )

        return {
            target_name: float(prediction_actual[0, index])
            for index, target_name in enumerate(self.target_columns)
        }
