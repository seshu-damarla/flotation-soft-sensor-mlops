"""Tests for the original hourly flotation dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.project_utils import project_path


def load_dataset_or_skip(config: dict) -> pd.DataFrame:
    """Load the private/local CSV, or skip when it is not in the repository."""

    data_path = project_path(config["data"]["file_path"])

    # The public repository may intentionally exclude the original dataset.
    if not data_path.exists():
        pytest.skip(
            "Original dataset is not present. Copy it into data/ to run "
            "dataset tests."
        )

    return pd.read_csv(data_path)


def test_dataset_file_name_is_configured(config: dict) -> None:
    """The configuration should point to a CSV file inside data/."""

    configured_path = Path(config["data"]["file_path"])
    assert configured_path.suffix.lower() == ".csv"
    assert configured_path.parts[0] == "data"


def test_required_columns_exist(config: dict) -> None:
    """Every timestamp, process, and target column must be available."""

    data = load_dataset_or_skip(config)
    required_columns = (
        [config["data"]["timestamp_column"]]
        + config["data"]["process_features"]
        + config["data"]["target_columns"]
    )

    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    assert not missing_columns, f"Missing columns: {missing_columns}"


def test_required_values_are_numeric_and_finite(config: dict) -> None:
    """Model inputs and targets must not contain NaN or infinity."""

    data = load_dataset_or_skip(config)
    numeric_columns = (
        config["data"]["process_features"]
        + config["data"]["target_columns"]
    )
    numeric_data = data[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    values = numeric_data.to_numpy()

    assert not np.isnan(values).any()
    assert not np.isinf(values).any()


def test_timestamps_are_valid_unique_and_chronological(config: dict) -> None:
    """The hourly rows must have readable, unique, ordered timestamps."""

    data = load_dataset_or_skip(config)
    timestamp_column = config["data"]["timestamp_column"]
    timestamps = pd.to_datetime(
        data[timestamp_column],
        errors="coerce",
    )

    assert not timestamps.isna().any()
    assert not timestamps.duplicated().any()
    assert timestamps.is_monotonic_increasing


def test_sampling_interval_is_hourly(config: dict) -> None:
    """Consecutive source rows should match the configured interval."""

    data = load_dataset_or_skip(config)
    timestamp_column = config["data"]["timestamp_column"]
    timestamps = pd.to_datetime(data[timestamp_column], errors="coerce")
    differences = timestamps.diff().dropna()
    expected = pd.Timedelta(
        hours=config["data"]["sampling_interval_hours"]
    )

    assert (differences == expected).all()
