"""Step 14: cloud-final ~1.5M PPO training run (no best-checkpoint selection).

Run as::

    python scripts/train_ppo_cloud_1_5m.py
    python -m scripts.train_ppo_cloud_1_5m --resume-latest
    python -m scripts.train_ppo_cloud_1_5m --n-envs 8

This mirrors :mod:`scripts.train_ppo_cloud_3m` (same env, shield, reward,
vectorization, PPO hyperparameters, TensorBoard/CSV validation logging,
numerical emergency stop, SubprocVecEnv-only policy) except:

- **Total timesteps:** ``1_523_712`` (= 62 full rollouts at ``n_envs * n_steps``
  = ``24_576``, i.e. the nearest clean rollout multiple **above** 1.5M).
- **Best checkpoint:** ``best_validation_model.zip`` is **never** written or
  updated; validation is monitoring/reporting only.
- **Periodic checkpoints** are aligned to env-timestep **milestones**
  ``250k … 1.5M`` with stems like ``checkpoint_step_0250000.zip`` (7-digit
  labels). Training end saves ``final_model.zip`` plus
  ``final_model_step_1523712.zip``.
- **Post-training test eval** always loads **``final_model.zip``** (not best
  validation).
- **Diagnostic report** (HTML + CSVs + ``diag_*.png``) is generated under the
  test evaluation folder when the run completes successfully.

Expected on a typical Colab setup: ``n_envs = 8``, ``n_steps = 3072``,
rollout batch ``24_576``.

This script is **not** part of pytest -- full training takes hours.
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
    main_cloud_script,
)
from src.rl.ppo_config import ROLLOUT_TOTAL_BATCH_SIZE  # noqa: E402

# Nearest clean rollout multiple strictly above 1_500_000 (62 × 24_576).
CLOUD_FINAL_1_5M_TARGET_TIMESTEPS: int = 1_523_712

CLOUD_FINAL_1_5M_CHECKPOINT_MILESTONES: tuple[int, ...] = (
    250_000,
    500_000,
    750_000,
    1_000_000,
    1_250_000,
    1_500_000,
)

# Validation at the same crossings; final pass at the run endpoint (crossing
# 1.5M occurs on the same rollout as 1_523_712 for the default batch size).
CLOUD_FINAL_1_5M_VALIDATION_MILESTONES: tuple[int, ...] = (
    250_000,
    500_000,
    750_000,
    1_000_000,
    1_250_000,
    1_500_000,
    CLOUD_FINAL_1_5M_TARGET_TIMESTEPS,
)

CLOUD_FINAL_1_5M_SPEC: CloudFinalRunSpec = CloudFinalRunSpec(
    script_name="train_ppo_cloud_1_5m.py",
    run_mode="cloud_final_1_5m",
    requested_total_timesteps=CLOUD_FINAL_1_5M_TARGET_TIMESTEPS,
    best_checkpoint_updates_enabled=False,
    min_best_checkpoint_timestep=None,
    include_numerical_emergency_stop=True,
    default_experiment_name_prefix="cloud_final_1_5m",
    checkpoint_milestones=CLOUD_FINAL_1_5M_CHECKPOINT_MILESTONES,
    validation_milestones=CLOUD_FINAL_1_5M_VALIDATION_MILESTONES,
    final_model_step_basename="final_model_step_1523712.zip",
    generate_diagnostic_evaluation_report=True,
    auto_run_test_eval=True,
    test_eval_model_source="final",
    test_eval_allow_fallback_to_final=True,
    test_eval_output_subdir="final_evaluation_1_5m",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    n_roll = CLOUD_FINAL_1_5M_TARGET_TIMESTEPS // int(ROLLOUT_TOTAL_BATCH_SIZE)
    rem = CLOUD_FINAL_1_5M_TARGET_TIMESTEPS % int(ROLLOUT_TOTAL_BATCH_SIZE)
    if rem != 0:
        raise RuntimeError(
            "internal error: 1.5M target must divide rollout batch "
            f"(got remainder {rem})"
        )
    print(
        "\n[CLOUD 1.5M RUN — NO BEST CHECKPOINT UPDATES]\n"
        f"  target_total_timesteps = {CLOUD_FINAL_1_5M_TARGET_TIMESTEPS:,}\n"
        f"  rollout_total_batch_size = {int(ROLLOUT_TOTAL_BATCH_SIZE):,} "
        "(8 envs × 3072 steps when n_envs=8)\n"
        f"  expected full PPO rollouts = {n_roll}\n"
        "  test eval checkpoint preference: final_model.zip (never best_validation)\n"
        "  validation / periodic checkpoints: milestone-based (see runner)\n"
        "  if reports fail after training: scripts/recover_cloud_final_test_evaluation.py\n",
        flush=True,
    )
    return main_cloud_script(
        CLOUD_FINAL_1_5M_SPEC, argv=argv, repo_root=_REPO_ROOT
    )


if __name__ == "__main__":
    sys.exit(main())
