"""Diagnostic ~300k-step cloud-final run (checkpoint/validation boundary smoke test).

Uses the same pipeline as :mod:`scripts.train_ppo_cloud_1m` but stops after the
first 250k checkpoint/validation cycle. Intended for Colab smoke checks::

    python scripts/train_ppo_cloud_debug_300k.py --skip-test-eval

``run_mode`` remains ``cloud_final_1m`` (same validation and best-checkpoint
defaults as the 1M script; see :mod:`scripts.train_ppo_cloud_1m`). This script is
**not** part of pytest.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.rl.cloud_final_runner import (  # noqa: E402
    CloudFinalRunSpec,
    main_cloud_script,
)

CLOUD_DEBUG_300K_SPEC: CloudFinalRunSpec = CloudFinalRunSpec(
    script_name="train_ppo_cloud_debug_300k.py",
    run_mode="cloud_final_1m",
    requested_total_timesteps=300_000,
    best_checkpoint_updates_enabled=False,
    min_best_checkpoint_timestep=None,
    include_numerical_emergency_stop=False,
    default_experiment_name_prefix="cloud_final_debug_300k",
    auto_run_test_eval=False,
        test_eval_model_source="auto",
    test_eval_allow_fallback_to_final=False,
    test_eval_output_subdir="final_evaluation_debug_300k",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Post-training test evaluation is off by default; use ``--run-test-eval`` to enable."""
    return main_cloud_script(CLOUD_DEBUG_300K_SPEC, argv=argv, repo_root=_REPO_ROOT)


if __name__ == "__main__":
    sys.exit(main())
