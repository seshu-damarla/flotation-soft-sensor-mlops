"""Optional end-to-end inference test using a raw six-hour window."""

from __future__ import annotations

import pandas as pd
import pytest

from src.project_utils import artifacts_directory, project_path


def test_raw_window_can_generate_two_predictions(config: dict) -> None:
    """Use saved artifacts to predict iron and silica from recent rows."""

    # Skip this expensive test in environments without TensorFlow.
    pytest.importorskip("tensorflow")

    data_path = project_path(config["data"]["file_path"])
    if not data_path.exists():
        pytest.skip("The original CSV is not present.")

    # Import after the TensorFlow check because inference.py imports Keras.
    from src.inference import SoftSensorPredictor

    data = pd.read_csv(data_path)
    lookback = config["sequence"]["lookback_hours"]
    raw_window = data.tail(lookback)

    predictor = SoftSensorPredictor(
        artifact_directory=artifacts_directory(config),
        config=config,
    )
    prediction = predictor.predict_window(raw_window)

    assert set(prediction) == set(config["data"]["target_columns"])
