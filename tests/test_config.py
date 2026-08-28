"""Tests for model_config.yaml and repository-level settings."""

from __future__ import annotations

import math
from pathlib import Path


def test_configuration_file_exists(project_root: Path) -> None:
    """The repository must contain one root configuration file."""

    assert (project_root / "model_config.yaml").exists()


def test_project_has_expected_inputs_and_outputs(config: dict) -> None:
    """The flotation model uses 21 process inputs and two targets."""

    assert len(config["data"]["process_features"]) == 21
    assert len(config["data"]["target_columns"]) == 2


def test_split_fractions_add_to_one(config: dict) -> None:
    """Training, validation, and test fractions must cover all sequences."""

    split = config["split"]
    total = (
        split["train_fraction"]
        + split["validation_fraction"]
        + split["test_fraction"]
    )

    assert math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_sequence_settings_are_positive(config: dict) -> None:
    """The lookback and prediction horizon must be positive integers."""

    assert config["sequence"]["lookback_hours"] > 0
    assert config["sequence"]["prediction_horizon_hours"] > 0


def test_model_output_count_matches_targets(config: dict) -> None:
    """The final Dense layer must produce one value for each target."""

    assert config["model"]["output_units"] == len(
        config["data"]["target_columns"]
    )


def test_approach_one_has_no_kubernetes_setting(config: dict) -> None:
    """Approach 1 uses Streamlit Cloud and local Docker, not Kubernetes."""

    # No Kubernetes section should be needed in model_config.yaml.
    assert "kubernetes" not in config


def test_public_app_has_its_own_requirements(project_root: Path) -> None:
    """Community Cloud should find requirements beside streamlit_app.py."""

    requirements_path = project_root / "app" / "requirements.txt"
    assert requirements_path.exists()

    requirements_text = requirements_path.read_text(encoding="utf-8").lower()

    # The public replay dashboard does not need the heavy training packages.
    assert "streamlit" in requirements_text
    assert "tensorflow" not in requirements_text
    assert "mlflow" not in requirements_text
