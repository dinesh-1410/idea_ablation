"""Step 14: cloud-final 1M PPO training run (diagnostic).

Run as::

    python scripts/train_ppo_cloud_1m.py
    python -m scripts.train_ppo_cloud_1m --resume-latest
    python -m scripts.train_ppo_cloud_1m --n-envs 8

Why this script
---------------
This is a *diagnostic / training-only* 1,000,000-timestep cloud run.

- Validation runs every 250,000 timesteps and writes
  ``validation/validation_history.csv``,
  ``validation/validation_step_<NNN>.json`` / ``.csv`` as usual.
- Periodic and final / latest checkpoints are saved every 250,000
  timesteps under ``checkpoints/``.
- TensorBoard logging is enabled.
- :class:`src.rl.callbacks.NumericalEmergencyStopCallback` is **disabled**
  for this run -- the 1M run is intended to surface qualitative training
  signal even when intermediate metrics look bad.
- :attr:`PPOValidationConfig.best_checkpoint_updates_enabled` is forced
  to ``False`` so this run **never overwrites**
  ``checkpoints/best_validation_model.zip`` /
  ``checkpoints/best_validation_metadata.json``. A subsequent 5M run
  (:mod:`scripts.train_ppo_cloud_5m`) is the source of truth for the
  best validation checkpoint after the warm-up gate at 2,000,000 steps.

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
    run_cloud_final_training,
)
from src.rl.smoke_runner import ensure_tensorboard_for_sb3  # noqa: E402

CLOUD_FINAL_1M_SPEC: CloudFinalRunSpec = CloudFinalRunSpec(
    script_name="train_ppo_cloud_1m.py",
    run_mode="cloud_final_1m",
    requested_total_timesteps=1_000_000,
    best_checkpoint_updates_enabled=False,
    # ``None`` means "use the run-mode default"; for ``cloud_final_1m``
    # the default is set high enough that the eligibility gate always
    # evaluates False (see PPOConfig.effective_min_best_checkpoint_timestep).
    min_best_checkpoint_timestep=None,
    include_numerical_emergency_stop=False,
    default_experiment_name_prefix="cloud_final_1m",
    auto_run_test_eval=True,
    test_eval_model_source="final",
    test_eval_allow_fallback_to_final=False,
    test_eval_output_subdir="final_evaluation_1m",
)

def main(argv: Optional[Sequence[str]] = None) -> int:
    ensure_tensorboard_for_sb3()
    return run_cloud_final_training(CLOUD_FINAL_1M_SPEC, argv=argv)


if __name__ == "__main__":
    sys.exit(main())
