"""Check that the saved model, scalers, schema, and raw data work together."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Support direct file execution and module execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference import SoftSensorPredictor  # noqa: E402
from src.project_utils import (  # noqa: E402
    artifacts_directory,
    load_config,
    print_section,
    production_directory,
    project_path,
)


def main() -> int:
    """Load one recent window and produce one real model prediction."""

    parser = argparse.ArgumentParser(
        description="Run one saved-artifact inference test."
    )
    parser.add_argument(
        "--production",
        action="store_true",
        help="Use artifacts/production instead of the working artifacts folder.",
    )
    arguments = parser.parse_args()

    print_section("INFERENCE SMOKE TEST")

    config = load_config()

    # Select either working artifacts or promoted production artifacts.
    if arguments.production:
        artifact_dir = production_directory(config)
    else:
        artifact_dir = artifacts_directory(config)

    data_path = project_path(config["data"]["file_path"])

    if not data_path.exists():
        print("ERROR: Dataset was not found:", data_path)
        return 1

    try:
        predictor = SoftSensorPredictor(
            artifact_directory=artifact_dir,
            config=config,
        )
    except Exception as error:
        print("ERROR: Production artifacts could not be loaded")
        print("Actual error:", error)
        return 1

    try:
        data = pd.read_csv(data_path)
    except Exception as error:
        print("ERROR: Dataset could not be read")
        print("Actual error:", error)
        return 1

    # Sort by time so the last rows form a true chronological window.
    timestamp_column = config["data"]["timestamp_column"]
    data[timestamp_column] = pd.to_datetime(
        data[timestamp_column],
        errors="coerce",
    )
    data = data.sort_values(timestamp_column).reset_index(drop=True)

    # Select the configured number of latest rows; no hard-coded 6 is used.
    raw_window = data.tail(predictor.lookback_hours).copy()

    try:
        prediction = predictor.predict_window(raw_window)
    except Exception as error:
        print("ERROR: The saved artifacts could not make a prediction")
        print("Actual error:", error)
        return 1

    print("Artifact directory:", artifact_dir)
    print("Window rows:", len(raw_window))
    print("Model input shape:", predictor.model.input_shape)
    print("Model output shape:", predictor.model.output_shape)

    for target_name, value in prediction.items():
        print(f"Predicted {target_name}: {value:.4f}")

    print("Inference smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
