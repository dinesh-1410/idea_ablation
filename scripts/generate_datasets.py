"""Regenerate the deterministic dataset under ``data/generated/``.

Thin wrapper around :func:`src.data.generate_datasets.main` so the
project's standard ``python scripts/<name>.py [...]`` invocation also
works for dataset generation.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.generate_datasets import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
