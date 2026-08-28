"""Validate the original flotation dataset before model development."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow both commands below:
#   python src/validate_data.py
#   python -m src.validate_data
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.project_utils import (  # noqa: E402
    artifacts_directory,
    load_config,
    print_section,
    project_path,
    save_json,
)


def validate_dataframe(
    data: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Run the project data checks and return errors, warnings, and a report."""

    # Store all messages so the user sees every problem in one run.
    errors: list[str] = []
    warnings: list[str] = []

    # Read column names and sequence settings from the configuration.
    timestamp_column = config["data"]["timestamp_column"]
    process_features = config["data"]["process_features"]
    target_columns = config["data"]["target_columns"]
    sampling_interval_hours = config["data"]["sampling_interval_hours"]
    lookback_hours = config["sequence"]["lookback_hours"]
    prediction_horizon_hours = config["sequence"][
        "prediction_horizon_hours"
    ]

    # A completely empty table cannot be used.
    if data.empty:
        errors.append("The dataset contains no rows")

    # Duplicate column names make feature selection ambiguous.
    duplicate_columns = data.columns[data.columns.duplicated()].tolist()
    if duplicate_columns:
        errors.append(f"Duplicate column names: {duplicate_columns}")

    # Confirm that every configured input and target is present.
    required_columns = [timestamp_column] + process_features + target_columns
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        errors.append(f"Required columns are missing: {missing_columns}")

        # Later checks need the required columns, so return now.
        report = {
            "status": "failed",
            "rows": int(len(data)),
            "columns": int(len(data.columns)),
            "errors": errors,
            "warnings": warnings,
        }
        return errors, warnings, report

    # Extra columns are allowed, but they are reported for transparency.
    unexpected_columns = [
        column for column in data.columns if column not in required_columns
    ]
    if unexpected_columns:
        warnings.append(f"Extra columns are present: {unexpected_columns}")

    # Parse timestamps. Unreadable values become NaT.
    timestamps = pd.to_datetime(data[timestamp_column], errors="coerce")
    invalid_timestamp_count = int(timestamps.isna().sum())

    if invalid_timestamp_count:
        errors.append(
            f"{invalid_timestamp_count} timestamps could not be parsed"
        )

    # Duplicate timestamps may create ambiguous chronological samples.
    duplicate_timestamp_count = int(timestamps.duplicated().sum())
    if duplicate_timestamp_count:
        errors.append(
            f"{duplicate_timestamp_count} duplicate timestamps were found"
        )

    # Training, validation, and testing must follow time order.
    if not timestamps.is_monotonic_increasing:
        errors.append("Rows are not ordered chronologically")

    # Confirm the expected one-hour sampling interval.
    time_differences = timestamps.diff().dropna()
    expected_interval = pd.Timedelta(hours=sampling_interval_hours)
    irregular_interval_count = int(
        (time_differences != expected_interval).sum()
    )

    if irregular_interval_count:
        errors.append(
            f"{irregular_interval_count} irregular sampling intervals "
            f"were found; expected {expected_interval}"
        )

    # Convert every model variable to numeric values.
    numeric_columns = process_features + target_columns
    numeric_data = data[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # NaN can represent a missing value or a nonnumeric text value.
    missing_numeric_count = int(numeric_data.isna().sum().sum())
    if missing_numeric_count:
        errors.append(
            f"Required numeric columns contain {missing_numeric_count} "
            "missing or nonnumeric values"
        )

    # Infinite values cannot be scaled safely.
    infinite_count = int(np.isinf(numeric_data.to_numpy()).sum())
    if infinite_count:
        errors.append(
            f"Required numeric columns contain {infinite_count} "
            "infinite values"
        )

    # A constant feature contains no changing information.
    constant_columns = [
        column
        for column in numeric_columns
        if numeric_data[column].nunique(dropna=True) <= 1
    ]
    if constant_columns:
        warnings.append(f"Constant columns were found: {constant_columns}")

    # Percentage variables normally lie between 0 and 100.
    percentage_columns = [
        "% Iron Feed",
        "% Silica Feed",
        "% Iron Concentrate",
        "% Silica Concentrate",
    ]
    for column in percentage_columns:
        if column not in numeric_data.columns:
            continue
        if numeric_data[column].min() < 0:
            warnings.append(f"{column} contains a value below 0")
        if numeric_data[column].max() > 100:
            warnings.append(f"{column} contains a value above 100")

    # pH is usually interpreted on the range 0 to 14.
    if "Ore Pulp pH" in numeric_data.columns:
        minimum_ph = numeric_data["Ore Pulp pH"].min()
        maximum_ph = numeric_data["Ore Pulp pH"].max()
        if minimum_ph < 0 or maximum_ph > 14:
            warnings.append("Ore Pulp pH contains a value outside [0, 14]")

    # Calculate how many supervised sequences can be created.
    possible_sequences = (
        len(data) - lookback_hours - prediction_horizon_hours + 1
    )

    if possible_sequences <= 0:
        errors.append(
            "The dataset does not contain enough rows to create one sequence"
        )

    # Confirm that the configured fractions form a complete split.
    train_fraction = config["split"]["train_fraction"]
    validation_fraction = config["split"]["validation_fraction"]
    test_fraction = config["split"]["test_fraction"]
    total_fraction = train_fraction + validation_fraction + test_fraction

    if not math.isclose(total_fraction, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        errors.append("Train, validation, and test fractions must add to 1.0")

    # Estimate the sequence count in each chronological split.
    train_count = round(possible_sequences * train_fraction)
    validation_count = round(possible_sequences * validation_fraction)
    test_count = possible_sequences - train_count - validation_count

    if min(train_count, validation_count, test_count) <= 0:
        errors.append("At least one data split would be empty")

    # Create a machine-readable validation report.
    report = {
        "status": "passed" if not errors else "failed",
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "process_feature_count": int(len(process_features)),
        "target_count": int(len(target_columns)),
        "possible_sequences": int(max(possible_sequences, 0)),
        "estimated_training_sequences": int(max(train_count, 0)),
        "estimated_validation_sequences": int(max(validation_count, 0)),
        "estimated_test_sequences": int(max(test_count, 0)),
        "errors": errors,
        "warnings": warnings,
    }

    return errors, warnings, report


def main() -> int:
    """Load the CSV, validate it, save a report, and return an exit code."""

    print_section("DATA VALIDATION")

    # Load all project settings from one YAML file.
    config = load_config()

    # Build the dataset path relative to the repository root.
    data_path = project_path(config["data"]["file_path"])

    if not data_path.exists():
        print(f"ERROR: Dataset was not found: {data_path}")
        print("Place the CSV file in the configured data/ location.")
        return 1

    # Read the original hourly process dataset.
    try:
        data = pd.read_csv(data_path)
    except Exception as error:
        print("ERROR: The CSV file could not be read")
        print("Actual error:", error)
        return 1

    print("Dataset:", data_path)
    print("Rows:", len(data))
    print("Columns:", len(data.columns))

    # Run all validation checks.
    errors, warnings, report = validate_dataframe(data, config)

    # Save the report even when validation fails.
    artifact_dir = artifacts_directory(config)
    report_path = artifact_dir / config["artifacts"][
        "data_validation_report_file"
    ]
    save_json(report, report_path)

    # Display warnings without stopping the pipeline.
    for warning in warnings:
        print("WARNING:", warning)

    # Display every error before returning a failure code.
    if errors:
        for error in errors:
            print("ERROR:", error)
        print("Validation failed. Correct the errors before continuing.")
        print("Report saved:", report_path)
        return 1

    print("Validation passed.")
    print("The dataset can proceed to sequence preparation.")
    print("Report saved:", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
