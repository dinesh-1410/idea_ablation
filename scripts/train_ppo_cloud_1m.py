"""Step 14: cloud-final 1,000,000-timestep PPO training run.

Run as::

    python scripts/train_ppo_cloud_1m.py
    python -m scripts.train_ppo_cloud_1m --resume-latest
    python -m scripts.train_ppo_cloud_1m --n-envs 8

Why this script
---------------
This is a **full 1,000,000-timestep** cloud PPO run (same pipeline as the 5M run,
shorter budget).

- Validation runs every 250,000 timesteps and writes
  ``validation/validation_history.csv``,
  ``validation/validation_step_<NNN>.json`` / ``.csv`` as usual.
- Periodic, latest, and final checkpoints are saved every 250,000
  timesteps under ``checkpoints/``.
- ``best_validation_model.zip`` is **not** updated on the 1M run (metrics only).
- TensorBoard logging is enabled.
- :class:`src.rl.callbacks.NumericalEmergencyStopCallback` is **disabled**
  for this run.
- After training, the read-only test evaluation and PDF report load the
  **final** exported weights (``final_model.zip``), or ``latest_model.zip``
  if the final save path is missing.

Important: SubprocVecEnv pickles each worker thunk into a child
process, so this entrypoint must live behind ``if __name__ ==
"__main__":`` (or :func:`main` invoked from one). Do **not** launch the
final SubprocVecEnv training directly from arbitrary notebook cells.

This script is **not** part of pytest -- the 1M rollout takes hours.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

# Ensure the repo root is on sys.path when invoked as a plain script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.rl.cloud_final_runner import (  # noqa: E402  (import after sys.path mutation)
    CloudFinalRunSpec,
    main_cloud_script,
)

CLOUD_FINAL_1M_SPEC: CloudFinalRunSpec = CloudFinalRunSpec(
    script_name="train_ppo_cloud_1m.py",
    run_mode="cloud_final_1m",
    requested_total_timesteps=1_000_000,
    best_checkpoint_updates_enabled=False,
    min_best_checkpoint_timestep=None,
    include_numerical_emergency_stop=False,
    default_experiment_name_prefix="cloud_final_1m",
    auto_run_test_eval=True,
    test_eval_model_source="final",
    test_eval_allow_fallback_to_final=True,
    test_eval_output_subdir="final_evaluation_1m",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Delegates to :func:`main_cloud_script` so traceback files are always written."""
    return main_cloud_script(CLOUD_FINAL_1M_SPEC, argv=argv, repo_root=_REPO_ROOT)


if __name__ == "__main__":
    sys.exit(main())
