"""Deprecated: the long cloud-final preset is now ``cloud_final_3m`` (3M timesteps).

Use instead::

    python scripts/train_ppo_cloud_3m.py

This module forwards to :mod:`scripts.train_ppo_cloud_3m` so old launch
commands keep working, but prefer the 3M script name going forward.
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any, Optional, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
_3M_SCRIPT = _SCRIPTS_DIR / "train_ppo_cloud_3m.py"


def _load_train_ppo_cloud_3m() -> Any:
    name = "scripts.train_ppo_cloud_3m"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _3M_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {name} from {_3M_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv: Optional[Sequence[str]] = None) -> int:
    warnings.warn(
        "train_ppo_cloud_5m.py is deprecated; use train_ppo_cloud_3m.py "
        "(run_mode=cloud_final_3m, 3_000_000 requested timesteps).",
        DeprecationWarning,
        stacklevel=1,
    )
    m = _load_train_ppo_cloud_3m()
    return int(m.main(argv))


if __name__ == "__main__":
    sys.exit(main())
