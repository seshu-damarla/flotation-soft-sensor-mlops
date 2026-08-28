"""Tests for the lightweight public Streamlit replay dashboard."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import pandas as pd
import pytest

from src.project_utils import production_directory


def test_streamlit_file_compiles(project_root: Path) -> None:
    """Catch Python syntax errors without starting a Streamlit server."""

    app_path = project_root / "app" / "streamlit_app.py"
    assert app_path.exists()

    # doraise=True turns a compile problem into a failed test.
    py_compile.compile(str(app_path), doraise=True)


def test_dockerfiles_and_compose_exist(project_root: Path) -> None:
    """Approach 1 must contain local MLflow and dashboard Docker files."""

    required_paths = [
        project_root / "docker" / "Dockerfile.mlflow",
        project_root / "docker" / "Dockerfile.streamlit",
        project_root / "compose.mlflow.yaml",
    ]

    for path in required_paths:
        assert path.exists(), path


def test_public_replay_columns(config: dict) -> None:
    """The promoted replay CSV must support all dashboard cards and charts."""

    replay_path = production_directory(config) / config["artifacts"][
        "replay_file"
    ]

    if not replay_path.exists():
        pytest.skip("Run src/promote_model.py to create the public bundle.")

    replay = pd.read_csv(replay_path)
    required_columns = {
        "Replay Step",
        "Timestamp",
        "Actual Iron Concentrate",
        "Predicted Iron Concentrate",
        "Iron Residual",
        "Iron Absolute Error",
        "Actual Silica Concentrate",
        "Predicted Silica Concentrate",
        "Silica Residual",
        "Silica Absolute Error",
    }

    assert required_columns.issubset(set(replay.columns))
    assert len(replay) > 0


def test_public_metadata_contains_lineage(config: dict) -> None:
    """The dashboard metadata must trace the display back to MLflow."""

    metadata_path = production_directory(config) / "model_metadata.json"

    if not metadata_path.exists():
        pytest.skip("Run src/promote_model.py to create model metadata.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert metadata["model_name"]
    assert metadata["model_version"]
    assert metadata["mlflow_run_id"]
    assert metadata["test_metrics"]
