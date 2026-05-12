"""Ablation A5: 48-frame PPO cloud-final run (~1.5M timesteps) without meal observations.

Runs the same pipeline as :mod:`scripts.train_ppo_cloud_1_5m` via
:class:`CloudFinalRunSpec` and :func:`main_cloud_script`, except each stacked
policy frame keeps **12** of the canonical **14** features (drops explicit
meal carbs and time-since-last-meal) **before** 48-frame flattening::

    concat(obs[0:7], obs[9:14])  →  12 floats per step
    48 × 12 = 576  (same 4-hour history horizon as baseline).

Simulation still uses meal schedules and absorption dynamics; only the policy
observation hides meal-announcement signals.

Examples::

    python -m scripts.ablations.run_a5_no_meal_features_1p5m_cloud
    python -m scripts.ablations.run_a5_no_meal_features_1p5m_cloud --n-envs 8

Smoke::

    python -m scripts.ablations.run_a5_no_meal_features_1p5m_cloud ^
        --debug-total-timesteps 24576 --n-envs 2 --experiment-name a5_smoke ^
        --skip-test-eval
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Union

# Repo root is two levels above this file.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.rl.cloud_final_runner import CloudFinalRunSpec, main_cloud_script  # noqa: E402
from src.rl.ppo_config import PPOConfig, ROLLOUT_TOTAL_BATCH_SIZE  # noqa: E402

A5_FRAME_STACK: int = 48
"""History depth (hours of context at 5 min per env step unchanged)."""
A5_BASE_OBS_DIM: int = 12
A5_STACKED_OBS_DIM: int = int(A5_FRAME_STACK) * int(A5_BASE_OBS_DIM)
ABLATION_RUNS_SUBDIR = Path("runs") / "ablations" / "A5_no_meal_features_PPO_1p5M"

ORIG_BASE_OBS_DIM: int = 14

CLOUD_FINAL_1_5M_TARGET_TIMESTEPS: int = 1_523_712

CLOUD_FINAL_1_5M_CHECKPOINT_MILESTONES: tuple[int, ...] = (
    250_000,
    500_000,
    750_000,
    1_000_000,
    1_250_000,
    1_500_000,
)

CLOUD_FINAL_1_5M_VALIDATION_MILESTONES: tuple[int, ...] = (
    250_000,
    500_000,
    750_000,
    1_000_000,
    1_250_000,
    1_500_000,
    CLOUD_FINAL_1_5M_TARGET_TIMESTEPS,
)


def _ablation_resolve_cloud_final_config(
    spec: CloudFinalRunSpec,
    args: argparse.Namespace,
) -> PPOConfig:
    """Copied from cloud_final_runner.resolve_cloud_final_config with A5 deltas only."""
    from src.rl.cloud_final_runner import (
        _default_experiment_name,
        resolve_cloud_dataset_paths_absolute,
    )
    from src.rl.ppo_config import validate_ppo_config

    cfg = PPOConfig(run_mode=spec.run_mode)  # type: ignore[arg-type]
    cfg.experiment_name = (
        str(args.experiment_name)
        if getattr(args, "experiment_name", None)
        else _default_experiment_name(spec)
    )
    if getattr(args, "seed", None) is not None:
        cfg.seed_override = int(args.seed)
    if getattr(args, "device", None) is not None:
        cfg.training_device = str(args.device)

    requested_ts = int(spec.requested_total_timesteps)
    if getattr(args, "debug_total_timesteps", None) is not None:
        requested_ts = int(args.debug_total_timesteps)
    cfg.total_timesteps = requested_ts

    cfg.checkpoint.checkpoint_freq_steps = int(spec.checkpoint_freq_steps)
    cfg.validation.validation_freq_steps = int(spec.validation_freq_steps)

    cfg.validation.best_checkpoint_updates_enabled = bool(
        spec.best_checkpoint_updates_enabled
    )
    if spec.min_best_checkpoint_timestep is not None:
        cfg.validation.min_best_checkpoint_timestep = int(
            spec.min_best_checkpoint_timestep
        )

    cfg.emergency_stop.enabled = bool(spec.include_numerical_emergency_stop)

    if getattr(args, "validation_episodes", None) is not None:
        cfg.validation.n_episodes = int(args.validation_episodes)
    elif spec.run_mode == "cloud_final_1m":
        cfg.validation.n_episodes = 10

    if getattr(args, "n_envs", None) is not None:
        n_envs_override = int(args.n_envs)
        if n_envs_override <= 0:
            raise ValueError(
                f"--n-envs must be positive; got {n_envs_override}."
            )
        cfg.n_envs_override = n_envs_override
    if getattr(args, "subproc_start_method", None) is not None:
        cfg.cloud_vec_env.subproc_start_method = str(args.subproc_start_method)
    cfg.cloud_vec_env.allow_cloud_dummy_fallback = False

    if getattr(args, "resume_path", None) is not None:
        cfg.resume_checkpoint_path = Path(args.resume_path)
    if getattr(args, "resume_latest", False):
        cfg.resume.from_latest = True
    if getattr(args, "resume_best", False):
        cfg.resume.from_best = True

    if getattr(args, "no_action_logging", False):
        cfg.logging.log_actions = False
    if getattr(args, "show_glucose_range_warnings", False):
        cfg.logging.suppress_glucose_range_warnings = False

    cfg.paths.experiment_output_root = _REPO_ROOT / ABLATION_RUNS_SUBDIR

    cfg.__post_init__()
    cfg.observation.frame_stack_length = int(A5_FRAME_STACK)
    cfg.observation.base_obs_dim = int(A5_BASE_OBS_DIM)
    cfg.observation.stacked_obs_dim = int(A5_STACKED_OBS_DIM)
    cfg.observation.use_frame_stack = True

    if spec.run_mode in ("cloud_final_1m", "cloud_final_1_5m"):
        cfg.validation.best_checkpoint_updates_enabled = False
    if spec.run_mode == "cloud_final_1_5m":
        cfg.progress.long_run_min_interval = 100_000
    if spec.checkpoint_milestones is not None:
        cfg.checkpoint.milestone_checkpoint_steps = tuple(
            int(x) for x in spec.checkpoint_milestones
        )
    if spec.validation_milestones is not None:
        cfg.validation.milestone_validation_steps = tuple(
            int(x) for x in spec.validation_milestones
        )
    validate_ppo_config(cfg)
    resolve_cloud_dataset_paths_absolute(cfg)
    return cfg


_A5_ORIG_MAKE_ENV: Optional[Callable[..., Callable[[], Any]]] = None


def _install_runtime_patches() -> None:
    """Process-local: relax strict obs locks, inject A5 resolver, wrap make_env."""
    global _A5_ORIG_MAKE_ENV

    import src.rl.cloud_final_runner as cloud_final_runner
    import src.rl.env_factory as env_factory
    import src.rl.ppo_config as ppo_pkg
    import src.rl.vec_env as vec_env
    from src.envs.hovorka_env import DEFAULT_BODY_WEIGHT_KG
    from src.rl.frame_stack import wrap_with_frame_stack

    from scripts.ablations.a5_drop_meal_observation_wrapper import (
        A5DropMealFeaturesObservationWrapper,
    )

    ppo_pkg.LOCKED_FRAME_STACK_LENGTH = int(A5_FRAME_STACK)
    ppo_pkg.LOCKED_BASE_OBS_DIM = int(A5_BASE_OBS_DIM)
    ppo_pkg.LOCKED_STACKED_OBS_DIM = int(A5_STACKED_OBS_DIM)

    cloud_final_runner.resolve_cloud_final_config = (
        _ablation_resolve_cloud_final_config
    )

    if _A5_ORIG_MAKE_ENV is None:
        _A5_ORIG_MAKE_ENV = env_factory.make_env

    def _patched_make_env(
        config: PPOConfig,
        split: str,
        rank: int,
        n_envs: int,
        seed: Optional[int] = None,
        *,
        body_weight_kg: float = DEFAULT_BODY_WEIGHT_KG,
        use_frame_stack: Optional[bool] = None,
        use_action_logging: Optional[bool] = None,
        log_dir: Optional[Union[str, Path]] = None,
        pair_list_override: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Callable[[], Any]:
        assert _A5_ORIG_MAKE_ENV is not None
        inner_thunk = _A5_ORIG_MAKE_ENV(
            config,
            split,
            rank,
            n_envs,
            seed,
            body_weight_kg=body_weight_kg,
            use_frame_stack=False,
            use_action_logging=use_action_logging,
            log_dir=log_dir,
            pair_list_override=pair_list_override,
        )
        resolved_fs = (
            bool(config.observation.use_frame_stack)
            if use_frame_stack is None
            else bool(use_frame_stack)
        )

        def _composed() -> Any:
            env = inner_thunk()
            if not resolved_fs:
                return env
            env = A5DropMealFeaturesObservationWrapper(env)
            return wrap_with_frame_stack(env, config)

        return _composed

    env_factory.make_env = _patched_make_env
    vec_env.make_env = _patched_make_env
    cloud_final_runner.make_env = _patched_make_env
    rl_mod = sys.modules.get("src.rl")
    if rl_mod is not None and hasattr(rl_mod, "make_env"):
        setattr(rl_mod, "make_env", _patched_make_env)


ABLATION_CLOUD_FINAL_SPEC: CloudFinalRunSpec = CloudFinalRunSpec(
    script_name="run_a5_no_meal_features_1p5m_cloud.py",
    run_mode="cloud_final_1_5m",
    requested_total_timesteps=CLOUD_FINAL_1_5M_TARGET_TIMESTEPS,
    best_checkpoint_updates_enabled=False,
    min_best_checkpoint_timestep=None,
    include_numerical_emergency_stop=True,
    default_experiment_name_prefix="A5_no_meal_features_PPO",
    checkpoint_milestones=CLOUD_FINAL_1_5M_CHECKPOINT_MILESTONES,
    validation_milestones=CLOUD_FINAL_1_5M_VALIDATION_MILESTONES,
    final_model_step_basename="A5_no_meal_features_PPO_final_model_step_1523712.zip",
    generate_diagnostic_evaluation_report=True,
    auto_run_test_eval=True,
    test_eval_model_source="final",
    test_eval_allow_fallback_to_final=True,
    test_eval_output_subdir="final_evaluation_A5_no_meal_features_PPO_1p5m",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _install_runtime_patches()
    for stream in (getattr(sys, "stdout", None), getattr(sys, "stderr", None)):
        reconf = getattr(stream, "reconfigure", None) if stream is not None else None
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    n_roll = CLOUD_FINAL_1_5M_TARGET_TIMESTEPS // int(ROLLOUT_TOTAL_BATCH_SIZE)
    rem = CLOUD_FINAL_1_5M_TARGET_TIMESTEPS % int(ROLLOUT_TOTAL_BATCH_SIZE)
    if rem != 0:
        raise RuntimeError(
            "internal error: 1.5M target must divide rollout batch "
            f"(got remainder {rem})"
        )

    out_abs = (_REPO_ROOT / ABLATION_RUNS_SUBDIR).resolve()
    print(
        "\n[ABLATION A5 — NO MEAL FEATURES IN POLICY OBSERVATION]\n"
        "  Ablation: A5 No meal features\n"
        f"  frame_stack                 = {A5_FRAME_STACK}\n"
        f"  original_base_obs_dim       = {ORIG_BASE_OBS_DIM}\n"
        f"  ablated_base_obs_dim        = {A5_BASE_OBS_DIM}\n"
        "  removed features            = latest announced meal carbs (index 7), "
        "time since latest meal (index 8)\n"
        f"  final_stacked_obs_dim       = {A5_STACKED_OBS_DIM}\n"
        f"  total_timesteps target      = {CLOUD_FINAL_1_5M_TARGET_TIMESTEPS:,} "
        "(≥ 1.5M, rollout-rounded)\n"
        "  checkpoint interval         = 250,000\n"
        "  validation interval         = 250,000\n"
        "  best checkpoint updating    = DISABLED\n"
        f"  output directory            = {out_abs}\n"
        f"  rollout_total_batch_size    = {int(ROLLOUT_TOTAL_BATCH_SIZE):,}\n"
        f"  expected full PPO rollouts (1.5M run) = {n_roll}\n"
        "  meals / absorption unchanged in simulator; only policy obs hides "
        "meal-announcement signals\n",
        flush=True,
    )
    return int(
        main_cloud_script(
            ABLATION_CLOUD_FINAL_SPEC, argv=argv, repo_root=_REPO_ROOT
        )
    )


if __name__ == "__main__":
    sys.exit(main())
