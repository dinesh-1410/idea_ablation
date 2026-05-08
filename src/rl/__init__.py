"""Reinforcement-learning experiment utilities (PPO, etc.)."""

from src.rl.action_logging import (
    ActionSafetyLoggingWrapper,
    DEFAULT_ACTION_LOG_FIELDS,
    DEFAULT_EPISODE_SUMMARY_FIELDS,
    wrap_with_action_logging,
)
from src.rl.env_factory import (
    PatientDayAssigner,
    PatientDayHovorkaEnv,
    VALID_FACTORY_SPLITS,
    clear_env_factory_json_cache,
    load_patient_day_pairs,
    make_env,
)
from src.rl.frame_stack import (
    DEFAULT_FRAME_STACK_SIZE,
    FlatFrameStackWrapper,
    wrap_with_frame_stack,
)
from src.rl.ppo_config import (
    PPOConfig,
    PPOPathConfig,
    add_ppo_config_override_arguments,
    apply_parsed_overrides_to_ppo_config,
    compute_rollout_n_steps,
    coerce_n_envs_for_rollout_batch,
    create_experiment_layout,
    default_ppo_config,
    get_env_seed,
    nearest_valid_n_envs,
    resolve_run_mode_runtime,
    save_ppo_config_snapshot,
    select_training_device,
)

__all__ = [
    "ActionSafetyLoggingWrapper",
    "DEFAULT_ACTION_LOG_FIELDS",
    "DEFAULT_EPISODE_SUMMARY_FIELDS",
    "DEFAULT_FRAME_STACK_SIZE",
    "FlatFrameStackWrapper",
    "PPOConfig",
    "PPOPathConfig",
    "PatientDayAssigner",
    "PatientDayHovorkaEnv",
    "VALID_FACTORY_SPLITS",
    "add_ppo_config_override_arguments",
    "apply_parsed_overrides_to_ppo_config",
    "clear_env_factory_json_cache",
    "compute_rollout_n_steps",
    "coerce_n_envs_for_rollout_batch",
    "create_experiment_layout",
    "default_ppo_config",
    "get_env_seed",
    "load_patient_day_pairs",
    "make_env",
    "nearest_valid_n_envs",
    "resolve_run_mode_runtime",
    "save_ppo_config_snapshot",
    "select_training_device",
    "wrap_with_action_logging",
    "wrap_with_frame_stack",
]
