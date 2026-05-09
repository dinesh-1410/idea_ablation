"""Step 14: cloud-final 5M PPO training run.

Run as::

    python scripts/train_ppo_cloud_5m.py
    python -m scripts.train_ppo_cloud_5m --resume-latest
    python -m scripts.train_ppo_cloud_5m --n-envs 8

Why this script
---------------
This is the **final** 5,000,000-timestep cloud PPO run.

- Validation runs every 250,000 timesteps from the start, writing
  ``validation/validation_history.csv``,
  ``validation/validation_step_<NNN>.json`` / ``.csv``.
- Periodic, latest, and final checkpoints are saved every 250,000
  timesteps under ``checkpoints/``.
- TensorBoard logging is enabled.
- :class:`src.rl.callbacks.NumericalEmergencyStopCallback` is **enabled**
  with NaN/Inf detection only -- training is **never** stopped on
  validation metrics, TIR, TBR, TAR, failure rate, validation reward,
  or shield intervention rate.
- :attr:`PPOValidationConfig.best_checkpoint_updates_enabled` is
  ``True`` and ``min_best_checkpoint_timestep`` is set to
  ``2_000_000``. Validation passes before 2M timesteps still record
  metrics but **do not** overwrite
  ``checkpoints/best_validation_model.zip``. From 2M onward, the best
  validation checkpoint is updated whenever the composite
  ``validation_score`` improves.

Important: SubprocVecEnv pickles each worker thunk into a child
process, so this entrypoint must live behind ``if __name__ ==
"__main__":`` (or :func:`main` invoked from one). Do **not** launch the
final SubprocVecEnv training directly from arbitrary notebook cells.

This script is **not** part of pytest -- the 5M rollout takes hours.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.rl.cloud_final_runner import (  # noqa: E402  (import after sys.path mutation)
    CloudFinalRunSpec,
    run_cloud_final_training,
)
from src.rl.smoke_runner import ensure_tensorboard_for_sb3  # noqa: E402

CLOUD_FINAL_5M_MIN_BEST_CHECKPOINT_TIMESTEP: int = 2_000_000
"""Validation passes before this many timesteps never update
``best_validation_model.zip``."""

CLOUD_FINAL_5M_SPEC: CloudFinalRunSpec = CloudFinalRunSpec(
    script_name="train_ppo_cloud_5m.py",
    run_mode="cloud_final_5m",
    requested_total_timesteps=5_000_000,
    best_checkpoint_updates_enabled=True,
    min_best_checkpoint_timestep=CLOUD_FINAL_5M_MIN_BEST_CHECKPOINT_TIMESTEP,
    include_numerical_emergency_stop=True,
    default_experiment_name_prefix="cloud_final_5m",
    auto_run_test_eval=True,
    test_eval_model_source="best_validation",
    test_eval_allow_fallback_to_final=True,
    test_eval_output_subdir="final_evaluation_5m",
)

def main(argv: Optional[Sequence[str]] = None) -> int:
    ensure_tensorboard_for_sb3()
    return run_cloud_final_training(CLOUD_FINAL_5M_SPEC, argv=argv)


if __name__ == "__main__":
    sys.exit(main())
