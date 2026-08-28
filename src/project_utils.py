"""Small helper functions shared by the project scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

# project_utils.py is stored in PROJECT_ROOT/src/.
# parents[0] is src and parents[1] is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Keep one configuration file in the repository root.
CONFIG_PATH = PROJECT_ROOT / "model_config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load model_config.yaml and return it as a dictionary."""

    # Stop early when the configuration file is missing.
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file was not found: {config_path}"
        )

    # Read YAML using UTF-8 so special characters are handled correctly.
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # An empty YAML file produces None, which is not useful here.
    if not isinstance(config, dict):
        raise ValueError("model_config.yaml is empty or invalid")

    return config


def project_path(relative_path: str | Path) -> Path:
    """Convert a project-relative path into an absolute Path."""

    return (PROJECT_ROOT / Path(relative_path)).resolve()


def artifacts_directory(config: dict[str, Any]) -> Path:
    """Return the main artifacts directory and create it if needed."""

    path = project_path(config["artifacts"]["directory"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def production_directory(config: dict[str, Any]) -> Path:
    """Return the promoted production-artifact directory."""

    path = project_path(config["artifacts"]["production_directory"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_mlflow_tracking_uri(config: dict[str, Any]) -> str:
    """Read the MLflow URI from the environment or configuration."""

    # An environment variable is useful in Docker, CI, and other machines.
    environment_uri = os.getenv("MLFLOW_TRACKING_URI")

    # Use the environment value when one was supplied.
    if environment_uri:
        return environment_uri

    # Otherwise use the simple local-Docker default from model_config.yaml.
    return config.get("mlflow", {}).get(
        "tracking_uri",
        "http://127.0.0.1:5000",
    )


def save_json(data: Any, path: Path) -> None:
    """Save Python data to a readable JSON file."""

    # Create the parent directory before writing the file.
    path.parent.mkdir(parents=True, exist_ok=True)

    # indent=2 keeps the generated file easy to inspect.
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_json(path: Path) -> Any:
    """Read a JSON file."""

    if not path.exists():
        raise FileNotFoundError(f"JSON file was not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def require_file(path: Path, instruction: str = "") -> None:
    """Raise a clear error when a required file is missing."""

    if path.exists():
        return

    message = f"Required file was not found: {path}"

    if instruction:
        message = f"{message}\n{instruction}"

    raise FileNotFoundError(message)


def print_section(title: str) -> None:
    """Print a simple section heading in terminal output."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
