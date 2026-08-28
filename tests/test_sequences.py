"""Tests for prepared_sequences.npz produced by prepare_sequences.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.project_utils import artifacts_directory


def prepared_path_or_skip(config: dict) -> Path:
    """Return the prepared file, or skip before the pipeline is run."""

    path = artifacts_directory(config) / config["artifacts"][
        "prepared_data_file"
    ]

    if not path.exists():
        pytest.skip("Run src/prepare_sequences.py to create prepared data.")

    return path


def test_required_arrays_exist(config: dict) -> None:
    """The NPZ file must contain every train/validation/test array."""

    required_arrays = {
        "X_train",
        "y_train_scaled",
        "X_validation",
        "y_validation_scaled",
        "X_test",
        "y_test_scaled",
        "y_train_actual",
        "y_validation_actual",
        "y_test_actual",
        "timestamps_train",
        "timestamps_validation",
        "timestamps_test",
    }

    with np.load(prepared_path_or_skip(config), allow_pickle=False) as data:
        assert required_arrays.issubset(set(data.files))


def test_sequence_and_target_dimensions(config: dict) -> None:
    """LSTM inputs are 3D and supervised targets are 2D."""

    with np.load(prepared_path_or_skip(config), allow_pickle=False) as data:
        for input_name in ["X_train", "X_validation", "X_test"]:
            assert data[input_name].ndim == 3

        for target_name in [
            "y_train_scaled",
            "y_validation_scaled",
            "y_test_scaled",
        ]:
            assert data[target_name].ndim == 2


def test_sequence_shapes_match_configuration(config: dict) -> None:
    """Time-step, feature, and output counts must match the YAML settings."""

    expected_steps = config["sequence"]["lookback_hours"]
    process_count = len(config["data"]["process_features"])
    target_count = len(config["data"]["target_columns"])
    expected_features = process_count

    if config["sequence"]["use_previous_targets"]:
        expected_features += target_count

    with np.load(prepared_path_or_skip(config), allow_pickle=False) as data:
        for input_name in ["X_train", "X_validation", "X_test"]:
            assert data[input_name].shape[1] == expected_steps
            assert data[input_name].shape[2] == expected_features

        for target_name in [
            "y_train_scaled",
            "y_validation_scaled",
            "y_test_scaled",
        ]:
            assert data[target_name].shape[1] == target_count


def test_input_and_target_sample_counts_match(config: dict) -> None:
    """Every input window must have exactly one future target row."""

    with np.load(prepared_path_or_skip(config), allow_pickle=False) as data:
        assert len(data["X_train"]) == len(data["y_train_scaled"])
        assert len(data["X_validation"]) == len(
            data["y_validation_scaled"]
        )
        assert len(data["X_test"]) == len(data["y_test_scaled"])


def test_numeric_arrays_are_finite(config: dict) -> None:
    """Prepared arrays must contain ordinary finite numbers."""

    array_names = [
        "X_train",
        "y_train_scaled",
        "X_validation",
        "y_validation_scaled",
        "X_test",
        "y_test_scaled",
    ]

    with np.load(prepared_path_or_skip(config), allow_pickle=False) as data:
        for array_name in array_names:
            assert np.isfinite(data[array_name]).all(), array_name


def test_chronological_splits_do_not_overlap(config: dict) -> None:
    """Training must finish before validation, and validation before test."""

    with np.load(prepared_path_or_skip(config), allow_pickle=False) as data:
        training_times = pd.to_datetime(data["timestamps_train"])
        validation_times = pd.to_datetime(data["timestamps_validation"])
        test_times = pd.to_datetime(data["timestamps_test"])

    assert training_times[-1] < validation_times[0]
    assert validation_times[-1] < test_times[0]
