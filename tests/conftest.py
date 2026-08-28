"""Shared pytest helpers for the soft-sensor repository."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# conftest.py is stored in PROJECT_ROOT/tests/.
# parents[0] is tests and parents[1] is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add the repository root so tests can import modules from src/.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.project_utils import load_config  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the repository root directory."""

    return PROJECT_ROOT


@pytest.fixture(scope="session")
def config() -> dict:
    """Load model_config.yaml once for the complete test session."""

    return load_config()
