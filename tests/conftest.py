"""Pytest hooks for this repository.

The test suite assumes a full ``requirements.txt`` install. In particular,
Stable-Baselines3 training hooks into TensorBoard when ``tensorboard_log`` is
set; without the ``tensorboard`` package those code paths (and parity with
local / CI runs) are broken, so we fail fast with an actionable message.
"""
from __future__ import annotations

import importlib

import pytest


def pytest_configure(config: pytest.Config) -> None:
    del config  # unused; required by pytest hook signature
    try:
        importlib.import_module("tensorboard")
    except ImportError:
        pytest.exit(
            "The `tensorboard` package is required to run tests (listed in "
            "requirements.txt). Install dependencies with:\n"
            "  pip install -r requirements.txt",
            returncode=2,
        )
