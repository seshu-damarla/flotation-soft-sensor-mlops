"""Tests for preprocessing, model, evaluation, and promotion artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.project_utils import artifacts_directory, production_directory


def working_artifact_or_skip(config: dict, config_key: str) -> Path:
    """Return one working artifact, or skip before that pipeline stage."""

    path = artifacts_directory(config) / config["artifacts"][config_key]

    if not path.exists():
        pytest.skip(f"Working artifact is not available yet: {path.name}")

    return path


def production_artifact_or_skip(config: dict, filename: str) -> Path:
    """Return one promoted artifact, or skip before model promotion."""

    path = production_directory(config) / filename

    if not path.exists():
        pytest.skip(f"Promoted artifact is not available yet: {filename}")

    return path


def test_scaler_feature_counts(config: dict) -> None:
    """Saved scalers must expect the configured input and target counts."""

    process_scaler = joblib.load(
        working_artifact_or_skip(config, "process_scaler_file")
    )
    target_scaler = joblib.load(
        working_artifact_or_skip(config, "target_scaler_file")
    )

    assert process_scaler.n_features_in_ == len(
        config["data"]["process_features"]
    )
    assert target_scaler.n_features_in_ == len(
        config["data"]["target_columns"]
    )


def test_feature_schema_matches_configuration(config: dict) -> None:
    """Saved feature order and sequence settings must remain unchanged."""

    schema_path = working_artifact_or_skip(
        config,
        "feature_schema_file",
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert schema["process_features"] == config["data"][
        "process_features"
    ]
    assert schema["target_columns"] == config["data"][
        "target_columns"
    ]
    assert schema["lookback_hours"] == config["sequence"][
        "lookback_hours"
    ]
    assert schema["use_previous_targets"] == config["sequence"][
        "use_previous_targets"
    ]


def test_saved_model_shape_and_prediction(config: dict) -> None:
    """Load the Keras model and make one finite scaled prediction."""

    # TensorFlow is optional in the lightweight CI environment.
    tensorflow = pytest.importorskip("tensorflow")

    model_path = working_artifact_or_skip(config, "model_file")
    prepared_path = working_artifact_or_skip(config, "prepared_data_file")

    model = tensorflow.keras.models.load_model(model_path, compile=False)

    with np.load(prepared_path, allow_pickle=False) as prepared:
        one_sequence = prepared["X_test"][0:1].astype(np.float32)

    prediction = model.predict(one_sequence, verbose=0)

    assert prediction.shape == (
        1,
        len(config["data"]["target_columns"]),
    )
    assert np.isfinite(prediction).all()


def test_prediction_can_be_inverse_transformed(config: dict) -> None:
    """The scaled model output must return two real concentrate values."""

    tensorflow = pytest.importorskip("tensorflow")

    model_path = working_artifact_or_skip(config, "model_file")
    prepared_path = working_artifact_or_skip(config, "prepared_data_file")
    scaler_path = working_artifact_or_skip(config, "target_scaler_file")

    model = tensorflow.keras.models.load_model(model_path, compile=False)
    target_scaler = joblib.load(scaler_path)

    with np.load(prepared_path, allow_pickle=False) as prepared:
        one_sequence = prepared["X_test"][0:1].astype(np.float32)

    prediction_scaled = model.predict(one_sequence, verbose=0)
    prediction_actual = target_scaler.inverse_transform(prediction_scaled)

    assert prediction_actual.shape == (1, 2)
    assert np.isfinite(prediction_actual).all()


def test_evaluation_metrics_and_replay(config: dict) -> None:
    """Evaluation must save numeric metrics and one replay row per test row."""

    metrics_path = working_artifact_or_skip(config, "metrics_file")
    replay_path = working_artifact_or_skip(config, "replay_file")
    prepared_path = working_artifact_or_skip(config, "prepared_data_file")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    replay = pd.read_csv(replay_path)

    assert "iron_concentrate" in metrics
    assert "silica_concentrate" in metrics

    for target_name in ["iron_concentrate", "silica_concentrate"]:
        for metric_name in ["mae", "rmse", "r2", "bias"]:
            assert metric_name in metrics[target_name]
            assert np.isfinite(metrics[target_name][metric_name])

    with np.load(prepared_path, allow_pickle=False) as prepared:
        assert len(replay) == len(prepared["X_test"])


def test_promoted_metadata_identifies_approach_one(config: dict) -> None:
    """The public bundle must state that Kubernetes is not used."""

    metadata_path = production_artifact_or_skip(
        config,
        "model_metadata.json",
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert metadata["mlflow_run_id"]
    assert metadata["promotion_status"] == "champion"
    assert metadata["public_host"] == "Streamlit Community Cloud"
    assert metadata["kubernetes_used"] is False
