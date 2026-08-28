"""Promote the evaluated model into a versioned production artifact bundle."""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient

# Support direct file execution and module execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.project_utils import (  # noqa: E402
    artifacts_directory,
    get_mlflow_tracking_uri,
    load_config,
    load_json,
    print_section,
    production_directory,
    require_file,
    save_json,
)


def copy_required_artifacts(
    config: dict[str, Any],
    source_directory: Path,
    destination_directory: Path,
) -> list[Path]:
    """Copy the approved local artifacts into artifacts/production/."""

    artifact_config = config["artifacts"]

    # These files are required by inference, traceability, or the dashboard.
    required_file_keys = [
        "model_file",
        "process_scaler_file",
        "target_scaler_file",
        "feature_schema_file",
        "training_feature_profile_file",
        "training_metadata_file",
        "metrics_file",
        "predictions_file",
        "replay_file",
        "mlflow_run_file",
    ]

    copied_paths: list[Path] = []

    for config_key in required_file_keys:
        filename = artifact_config[config_key]
        source_path = source_directory / filename
        destination_path = destination_directory / filename

        require_file(
            source_path,
            "Run the full pipeline through evaluate_model.py first.",
        )

        shutil.copy2(source_path, destination_path)
        copied_paths.append(destination_path)

    return copied_paths


def register_champion_model(
    config: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    """Register the known MLflow model path and assign the champion alias."""

    mlflow_config = config["mlflow"]
    tracking_uri = get_mlflow_tracking_uri(config)
    registered_model_name = mlflow_config["registered_model_name"]
    champion_alias = mlflow_config["champion_alias"]

    mlflow.set_tracking_uri(tracking_uri)

    # train_lstm.py logs the model under the stable run path "model".
    model_uri = f"runs:/{run_id}/model"

    # Registering the same model name creates a new numbered version.
    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=registered_model_name,
    )

    client = MlflowClient(tracking_uri=tracking_uri)

    # Point the human-readable champion alias at this new version.
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=champion_alias,
        version=str(model_version.version),
    )

    # Add a small amount of deployment metadata to the model version.
    client.set_model_version_tag(
        name=registered_model_name,
        version=str(model_version.version),
        key="promotion_status",
        value="champion",
    )

    client.set_tag(
        run_id=run_id,
        key="deployment_status",
        value="champion",
    )

    return {
        "status": "registered",
        "tracking_uri": tracking_uri,
        "registered_model_name": registered_model_name,
        "registered_model_version": str(model_version.version),
        "champion_alias": champion_alias,
        "model_uri": model_uri,
    }


def main() -> int:
    """Copy the model bundle, register it, and create model_metadata.json."""

    parser = argparse.ArgumentParser(
        description="Promote the evaluated soft-sensor model."
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional MLflow run ID. The saved run ID is used by default.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Optional public model version, for example 1.0.1.",
    )
    parser.add_argument(
        "--skip-registry",
        action="store_true",
        help="Create the production bundle without contacting MLflow Registry.",
    )
    arguments = parser.parse_args()

    print_section("MODEL PROMOTION")

    config = load_config()
    source_dir = artifacts_directory(config)
    destination_dir = production_directory(config)
    artifact_config = config["artifacts"]

    # Read the run ID saved by train_lstm.py.
    run_file_path = source_dir / artifact_config["mlflow_run_file"]

    try:
        require_file(run_file_path, "Run train_lstm.py first.")
        run_information = load_json(run_file_path)
    except Exception as error:
        print("ERROR:", error)
        return 1

    run_id = arguments.run_id or run_information.get("run_id")

    if not run_id:
        print("ERROR: No MLflow run ID is available for promotion")
        return 1

    # Copy the evaluated model and dashboard files first.
    try:
        copied_paths = copy_required_artifacts(
            config=config,
            source_directory=source_dir,
            destination_directory=destination_dir,
        )
    except Exception as error:
        print("ERROR: The production bundle could not be created")
        print("Actual error:", error)
        return 1

    metrics = load_json(
        source_dir / artifact_config["metrics_file"]
    )
    training_metadata = load_json(
        source_dir / artifact_config["training_metadata_file"]
    )
    feature_schema = load_json(
        source_dir / artifact_config["feature_schema_file"]
    )

    # Registry use is helpful but the public bundle does not depend on it.
    registry_information: dict[str, Any] = {
        "status": "skipped",
        "reason": "--skip-registry was used",
    }

    if not arguments.skip_registry and config["mlflow"].get(
        "enabled",
        True,
    ):
        try:
            registry_information = register_champion_model(
                config=config,
                run_id=run_id,
            )
        except Exception as error:
            # Continue because copied production files are still valid.
            registry_information = {
                "status": "not_registered",
                "reason": str(error),
                "tracking_uri": get_mlflow_tracking_uri(config),
            }
            print("WARNING: MLflow Model Registry promotion failed.")
            print("The production file bundle was still created.")
            print("Actual registry error:", error)

    public_version = arguments.version or config["project"][
        "model_version"
    ]

    # Create one metadata file that connects MLflow, model, and dashboard.
    model_metadata = {
        "project_name": config["project"]["name"],
        "model_name": config["project"]["model_name"],
        "model_version": public_version,
        "promotion_time_utc": datetime.now(timezone.utc).isoformat(),
        "promotion_status": "champion",
        "mlflow_run_id": run_id,
        "mlflow": registry_information,
        "model_type": config["model"]["type"],
        "lstm_units": config["model"]["lstm_units"],
        "lookback_hours": feature_schema["lookback_hours"],
        "prediction_horizon_hours": feature_schema[
            "prediction_horizon_hours"
        ],
        "input_feature_count": feature_schema[
            "number_of_input_features"
        ],
        "target_columns": feature_schema["target_columns"],
        "training_best_epoch": training_metadata["best_epoch"],
        "training_best_validation_loss": training_metadata[
            "best_validation_loss"
        ],
        "test_metrics": {
            "iron_concentrate": metrics["iron_concentrate"],
            "silica_concentrate": metrics["silica_concentrate"],
        },
        "monitoring": config.get("monitoring", {}),
        "public_dashboard_mode": (
            "simulated real-time replay of held-out test predictions"
        ),
        "public_host": "Streamlit Community Cloud",
        "kubernetes_used": False,
    }

    metadata_path = destination_dir / "model_metadata.json"
    save_json(model_metadata, metadata_path)

    print("Promotion completed.")
    print("MLflow run ID:", run_id)
    print("Public model version:", public_version)
    print("Production directory:", destination_dir)
    print("Copied files:")
    for path in copied_paths:
        print("-", path.name)
    print("-", metadata_path.name)
    print("Next step: run the Streamlit dashboard.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
