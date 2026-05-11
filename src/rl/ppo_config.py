"""Central configuration for Stable-Baselines3 PPO on the insulin RL environment.

This module is Step 0 scaffolding only: dataclasses, path layout, and helpers.
It does **not** create models, vectorized envs, frame stacking, or training loops.

Split naming follows dataset artifacts under ``data/generated/``: ``train``, ``val``,
and ``test``. The ``val`` split is the hold-out used for validation /
checkpoint selection (synonym: *validation* split).
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Tuple, Union, cast

# -----------------------------------------------------------------------------
# Rollout batch (must satisfy n_envs * n_steps == ROLLOUT_TOTAL_BATCH_SIZE)
# -----------------------------------------------------------------------------
ROLLOUT_TOTAL_BATCH_SIZE: int = 24576
"""Total transitions collected per PPO rollout batch (``n_envs * n_steps``)."""

# Locked Step-5 design invariants. These are the *final* values the PPO
# trainer is built around; ``validate_ppo_config(strict=True)`` enforces them
# so a runner cannot accidentally downsize the model or change the rollout
# shape between local debug and cloud runs.
LOCKED_POLICY_NET_ARCH: Tuple[int, ...] = (512, 512)
LOCKED_VALUE_NET_ARCH: Tuple[int, ...] = (512, 512)
LOCKED_BATCH_SIZE: int = 1024
"""Minibatch size forwarded to Stable-Baselines3 ``PPO`` (matches ``hyperparams.batch_size``)."""

# Repo-wide PPO *training hyperparameter targets* used by sanity checks /
# resumed runs. Stable-Baselines3's own ctor defaults differ (lr=3e-4,
# clip=0.2, …); ``load_ppo_model`` reapplies ``PPOHyperparameterConfig``
# immediately after ``PPO.load``.
LOCKED_EXPECTED_LEARNING_RATE: float = 1e-4
LOCKED_EXPECTED_CLIP_RANGE: float = 0.15
LOCKED_EXPECTED_N_EPOCHS: int = 5
LOCKED_EXPECTED_TARGET_KL: float = 0.05
LOCKED_EXPECTED_MAX_GRAD_NORM: float = 0.5
LOCKED_EXPECTED_ENT_COEF: float = 0.005
LOCKED_EXPECTED_VF_COEF: float = 0.5
LOCKED_EXPECTED_LOG_STD_INIT: float = -2.0

LOCKED_FRAME_STACK_LENGTH: int = 48
LOCKED_BASE_OBS_DIM: int = 14
LOCKED_STACKED_OBS_DIM: int = LOCKED_FRAME_STACK_LENGTH * LOCKED_BASE_OBS_DIM
LOCKED_ACTION_DIM: int = 2

RunMode = Literal[
    "local_debug",
    "cloud_smoke",
    "cloud_final",
    "cloud_final_1m",
    "cloud_final_3m",
    "cloud_final_1_5m",
]
VecEnvType = Literal["DummyVecEnv", "SubprocVecEnv"]
SplitName = Literal["train", "val", "test"]


def default_project_root() -> Path:
    """Repository root (``insulin-rl-controller``)."""
    return Path(__file__).resolve().parents[2]


def select_training_device() -> str:
    """Pick Torch device for SB3 / policy networks (not the Hovorka simulator)."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def get_env_seed(base_seed: int, rank: int, *, stride: int = 1) -> int:
    """Per-environment seed from a base seed and vector rank / worker index.

    ``stride`` defaults to 1 (i.e. ``base_seed + rank``). Use
    :attr:`PPOReproducibilityConfig.environment_seed_offset_per_rank` as
    ``stride`` when wider spacing between worker seeds is desired.
    """
    s = int(stride)
    if s <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    return int(base_seed) + int(rank) * s


def _divisors_sorted(n: int) -> list[int]:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    out: list[int] = []
    i = 1
    while i * i <= n:
        if n % i == 0:
            out.append(i)
            j = n // i
            if j != i:
                out.append(j)
        i += 1
    return sorted(out)


def compute_rollout_n_steps(
    n_envs: int,
    *,
    total_batch_size: int = ROLLOUT_TOTAL_BATCH_SIZE,
) -> int:
    """Return ``n_steps`` with ``n_envs * n_steps == total_batch_size``.

    Raises
    ------
    ValueError
        If ``n_envs`` does not divide ``total_batch_size``.

    Examples (``total_batch_size == 24576``):

    - ``n_envs = 4``  → ``n_steps = 6144``
    - ``n_envs = 8``  → ``n_steps = 3072``
    - ``n_envs = 12`` → ``n_steps = 2048``
    - ``n_envs = 16`` → ``n_steps = 1536``
    """
    if n_envs <= 0:
        raise ValueError(f"n_envs must be positive, got {n_envs}")
    if total_batch_size % n_envs != 0:
        valid = _divisors_sorted(total_batch_size)
        nearby = nearest_valid_n_envs(n_envs, total_batch_size=total_batch_size)
        raise ValueError(
            f"n_envs={n_envs} does not divide rollout total_batch_size="
            f"{total_batch_size} (require n_envs × n_steps = {total_batch_size}). "
            f"Nearest valid n_envs: {nearby}. "
            f"Some valid choices: {valid[:12]}{'...' if len(valid) > 12 else ''}"
        )
    return total_batch_size // n_envs


def ceil_timesteps_to_rollout_multiple(
    requested_timesteps: int, *, rollout_batch_size: int = ROLLOUT_TOTAL_BATCH_SIZE
) -> int:
    """Smallest multiple of ``rollout_batch_size`` that is >= ``requested_timesteps``.

    Stable-Baselines3 PPO stops after full on-policy rollouts, so
    ``model.num_timesteps`` ends on a multiple of ``n_envs * n_steps``.
    Using this value as SB3's ``total_timesteps`` is the shortest schedule
    that still meets the user's requested budget (exceeding by less than one
    rollout batch).
    """
    rt = int(requested_timesteps)
    bs = int(rollout_batch_size)
    if rt <= 0:
        raise ValueError(f"requested_timesteps must be positive, got {requested_timesteps}")
    if bs <= 0:
        raise ValueError(f"rollout_batch_size must be positive, got {rollout_batch_size}")
    return ((rt + bs - 1) // bs) * bs


def resolve_effective_total_timesteps(
    requested_total_timesteps: int,
    rollout_total_batch_size: int = ROLLOUT_TOTAL_BATCH_SIZE,
) -> int:
    """Cloud-final alias for :func:`ceil_timesteps_to_rollout_multiple`.

    The Step-14 cloud final scripts (``train_ppo_cloud_1m.py``,
    ``train_ppo_cloud_1_5m.py``, and ``train_ppo_cloud_3m.py``) use this name
    to make the rollout-rounding intent obvious in the runner code.

    Examples
    --------
    >>> resolve_effective_total_timesteps(1_000_000)
    1007616
    >>> resolve_effective_total_timesteps(3_000_000)
    3022848
    >>> resolve_effective_total_timesteps(5_000_000)
    5013504
    """
    return ceil_timesteps_to_rollout_multiple(
        int(requested_total_timesteps),
        rollout_batch_size=int(rollout_total_batch_size),
    )


def nearest_valid_n_envs(
    requested_n_envs: int,
    *,
    total_batch_size: int = ROLLOUT_TOTAL_BATCH_SIZE,
) -> int:
    """Pick a divisor of ``total_batch_size`` closest to ``requested_n_envs``."""
    if requested_n_envs <= 0:
        raise ValueError(f"requested_n_envs must be positive, got {requested_n_envs}")
    divs = _divisors_sorted(total_batch_size)
    return min(divs, key=lambda d: abs(d - requested_n_envs))


def coerce_n_envs_for_rollout_batch(
    requested_n_envs: int,
    *,
    total_batch_size: int = ROLLOUT_TOTAL_BATCH_SIZE,
) -> int:
    """Alias for :func:`nearest_valid_n_envs` (adaptive cloud ``n_envs`` helper)."""
    return nearest_valid_n_envs(requested_n_envs, total_batch_size=total_batch_size)


# -----------------------------------------------------------------------------
# Path layout (aligned with ``src.data.loaders`` and ``data/generated/``)
# -----------------------------------------------------------------------------


@dataclass
class PPOPathConfig:
    """Filesystem paths for datasets, schedules, and experiment outputs."""

    project_root: Path = field(default_factory=default_project_root)
    generated_dataset_root: Path | None = None

    train_patients_path: Path | None = None
    validation_patients_path: Path | None = None
    test_patients_path: Path | None = None

    train_meal_day_schedule_path: Path | None = None
    validation_meal_day_schedule_path: Path | None = None
    test_meal_day_schedule_path: Path | None = None

    train_patient_day_pairs_path: Path | None = None
    validation_patient_day_pairs_path: Path | None = None
    test_patient_day_pairs_path: Path | None = None

    experiment_output_root: Path | None = None

    def __post_init__(self) -> None:
        root = Path(self.project_root)
        data = (
            Path(self.generated_dataset_root)
            if self.generated_dataset_root is not None
            else root / "data" / "generated"
        )
        self.generated_dataset_root = data

        if self.train_patients_path is None:
            self.train_patients_path = data / "patients_train.json"
        if self.validation_patients_path is None:
            self.validation_patients_path = data / "patients_val.json"
        if self.test_patients_path is None:
            self.test_patients_path = data / "patients_test.json"

        if self.train_meal_day_schedule_path is None:
            self.train_meal_day_schedule_path = data / "meal_days_train.json"
        if self.validation_meal_day_schedule_path is None:
            self.validation_meal_day_schedule_path = data / "meal_days_val.json"
        if self.test_meal_day_schedule_path is None:
            self.test_meal_day_schedule_path = data / "meal_days_test.json"

        if self.train_patient_day_pairs_path is None:
            self.train_patient_day_pairs_path = data / "train_patient_day_pairs.json"
        if self.validation_patient_day_pairs_path is None:
            self.validation_patient_day_pairs_path = data / "val_patient_day_pairs.json"
        if self.test_patient_day_pairs_path is None:
            self.test_patient_day_pairs_path = data / "test_patient_day_pairs.json"

        if self.experiment_output_root is None:
            self.experiment_output_root = root / "outputs" / "ppo_experiments"


@dataclass
class ExperimentLayout:
    """Per-run directory layout under :attr:`PPOPathConfig.experiment_output_root`."""

    experiment_root: Path
    checkpoint_dir: Path
    tensorboard_log_dir: Path
    validation_output_dir: Path
    final_evaluation_output_dir: Path
    config_snapshots_dir: Path

    @property
    def default_config_snapshot_path(self) -> Path:
        """Default JSON path for :func:`save_ppo_config_snapshot`."""
        return self.config_snapshots_dir / "ppo_config_snapshot.json"


def create_experiment_layout(
    path_config: PPOPathConfig,
    experiment_name: Optional[str] = None,
    *,
    timestamp_format: str = "%Y%m%d_%H%M%S",
) -> ExperimentLayout:
    """Create timestamped (or named) experiment folders under the output root."""
    base = Path(path_config.experiment_output_root)
    name = experiment_name or datetime.now(timezone.utc).strftime(timestamp_format)
    root = (base / name).resolve()

    checkpoint_dir = root / "checkpoints"
    tensorboard_log_dir = root / "logs" / "tensorboard"
    validation_output_dir = root / "validation"
    final_evaluation_output_dir = root / "final_evaluation"
    config_snapshots_dir = root / "config_snapshots"

    for p in (
        root,
        checkpoint_dir,
        tensorboard_log_dir,
        validation_output_dir,
        final_evaluation_output_dir,
        config_snapshots_dir,
    ):
        p.mkdir(parents=True, exist_ok=True)

    return ExperimentLayout(
        experiment_root=root,
        checkpoint_dir=checkpoint_dir,
        tensorboard_log_dir=tensorboard_log_dir,
        validation_output_dir=validation_output_dir,
        final_evaluation_output_dir=final_evaluation_output_dir,
        config_snapshots_dir=config_snapshots_dir,
    )


# -----------------------------------------------------------------------------
# Environment / observation (Step 0: numbers only; stacking not implemented yet)
# -----------------------------------------------------------------------------


@dataclass
class PPOObservationConfig:
    """Observation and episode wiring shared across training and evaluation."""

    base_obs_dim: int = 14
    frame_stack_length: int = 48
    stacked_obs_dim: int = 672  # 48 * 14; PPO will see this flat vector after stacking.
    control_interval_minutes: int = 5
    episode_length_steps: int = 288

    # When True, the env factory wraps each base env with
    # :class:`src.rl.frame_stack.FlatFrameStackWrapper` so PPO sees the flat
    # 672-D stacked observation. When False, the base 14-D observation is
    # exposed (used by Step 1 base-env tests).
    use_frame_stack: bool = True

    split_train: SplitName = "train"
    split_validation: SplitName = "val"
    split_test: SplitName = "test"

    random_seed: int = 42
    deterministic_patient_day_ordering: bool = True

    def __post_init__(self) -> None:
        expected = self.frame_stack_length * self.base_obs_dim
        if self.stacked_obs_dim != expected:
            raise ValueError(
                f"stacked_obs_dim={self.stacked_obs_dim} should equal "
                f"frame_stack_length * base_obs_dim = {expected}. "
                "PPO receives the stacked flat vector; the base env still emits "
                f"{self.base_obs_dim}-D observations each step."
            )


# -----------------------------------------------------------------------------
# Action space
# -----------------------------------------------------------------------------


@dataclass
class PPOActionConfig:
    """Continuous insulin action (basal scale + micro-bolus per step)."""

    action_dim: int = 2
    basal_multiplier_low: float = 0.0
    basal_multiplier_high: float = 1.5
    micro_bolus_low: float = 0.0
    micro_bolus_high: float = 0.20

    # For initial policy behavior / previous-action observation defaults only;
    # training is not forced to keep these fixed across timesteps.
    initial_basal_multiplier: float = 0.8
    initial_micro_bolus: float = 0.0


# -----------------------------------------------------------------------------
# PPO architecture (keep [512, 512] for both local debug and cloud)
# -----------------------------------------------------------------------------


@dataclass
class PPOArchitectureConfig:
    algorithm: str = "PPO"
    library: str = "stable-baselines3"
    policy: str = "MlpPolicy"
    policy_net_arch: Tuple[int, ...] = (512, 512)
    value_net_arch: Tuple[int, ...] = (512, 512)


# -----------------------------------------------------------------------------
# PPO hyperparameters
# -----------------------------------------------------------------------------


@dataclass
class PPOHyperparameterConfig:
    learning_rate: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.15
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.05
    batch_size: int = 1024
    n_epochs: int = 5

    rollout_total_batch_size: int = ROLLOUT_TOTAL_BATCH_SIZE
    local_n_envs: int = 2
    local_n_steps: int = 12288  # local_n_envs * local_n_steps == rollout_total_batch_size

    def __post_init__(self) -> None:
        total = int(self.rollout_total_batch_size)
        if self.local_n_envs * self.local_n_steps != total:
            raise ValueError(
                f"local_n_envs ({self.local_n_envs}) × local_n_steps "
                f"({self.local_n_steps}) must equal rollout_total_batch_size ({total})"
            )


# -----------------------------------------------------------------------------
# Run mode (local vs cloud) — vector env implementation deferred
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RunModeRuntime:
    """Resolved runtime flags for a :class:`RunMode` choice."""

    run_mode: RunMode
    vec_env_type: VecEnvType
    fixed_n_envs: Optional[int]
    fixed_n_steps: Optional[int]
    smoke_total_timesteps: Optional[int]
    final_total_timesteps_default: Optional[int]


def resolve_run_mode_runtime(mode: RunMode) -> RunModeRuntime:
    """Return vec-env type and rollout defaults for ``mode`` (no env construction)."""
    if mode == "local_debug":
        return RunModeRuntime(
            run_mode=mode,
            vec_env_type="DummyVecEnv",
            fixed_n_envs=2,
            fixed_n_steps=12288,
            smoke_total_timesteps=45_000,
            final_total_timesteps_default=None,
        )
    if mode == "cloud_smoke":
        return RunModeRuntime(
            run_mode=mode,
            vec_env_type="SubprocVecEnv",
            fixed_n_envs=None,
            fixed_n_steps=None,
            smoke_total_timesteps=100_000,
            final_total_timesteps_default=None,
        )
    if mode == "cloud_final":
        return RunModeRuntime(
            run_mode=mode,
            vec_env_type="SubprocVecEnv",
            fixed_n_envs=None,
            fixed_n_steps=None,
            smoke_total_timesteps=None,
            final_total_timesteps_default=5_000_000,
        )
    if mode == "cloud_final_1m":
        return RunModeRuntime(
            run_mode=mode,
            vec_env_type="SubprocVecEnv",
            fixed_n_envs=None,
            fixed_n_steps=None,
            smoke_total_timesteps=None,
            final_total_timesteps_default=1_000_000,
        )
    if mode == "cloud_final_3m":
        return RunModeRuntime(
            run_mode=mode,
            vec_env_type="SubprocVecEnv",
            fixed_n_envs=None,
            fixed_n_steps=None,
            smoke_total_timesteps=None,
            final_total_timesteps_default=3_000_000,
        )
    if mode == "cloud_final_1_5m":
        return RunModeRuntime(
            run_mode=mode,
            vec_env_type="SubprocVecEnv",
            fixed_n_envs=None,
            fixed_n_steps=None,
            smoke_total_timesteps=None,
            final_total_timesteps_default=1_523_712,
        )
    raise ValueError(f"Unknown run mode: {mode!r}")


# -----------------------------------------------------------------------------
# Logging, emergency stop, reproducibility
# -----------------------------------------------------------------------------


@dataclass
class PPOLoggingConfig:
    log_actions: bool = True
    """Master switch for the action/safety logging wrapper (Step 3)."""

    suppress_glucose_range_warnings: bool = True
    """When True, do not log the soft 40–400 mg/dL glucose band each step.

    Catastrophic bounds, solver failures, and NaN/Inf handling are unchanged;
    only the noisy *finite* out-of-band soft warning in
    :func:`src.envs.safety.assess_step` is silenced. Counts are still tracked
    in :class:`src.envs.hovorka_env.HovorkaGymEnv` for run summaries.
    """

    log_early_actions: bool = True
    early_action_log_steps: int = 5000
    log_raw_action: bool = True
    log_safe_action: bool = True
    log_shield_intervention: bool = True
    log_glucose: bool = True
    log_iob: bool = True
    log_patient_day_timestep_ids: bool = True
    save_config_snapshot: bool = True

    action_log_format: str = "csv"
    """One of ``"csv"`` or ``"jsonl"``."""

    flush_every_n_rows: int = 250
    """Flush the action-log file at most every N appended rows."""

    log_episode_summaries: bool = True
    """Write one row per finished episode to a per-rank summary file."""

    action_log_subdir: str = "action_logs"
    """Subdirectory of the experiment ``log_dir`` for per-rank action/episode CSVs."""


@dataclass
class PPOEmergencyStopConfig:
    """Step 11: numerical (NaN / Inf) emergency-stop knobs.

    The numerical emergency callback (see
    :class:`src.rl.callbacks.NumericalEmergencyStopCallback`) trips only
    on non-finite (NaN / Inf) values in observations, actions, rewards,
    selected ``info`` fields (``glucose``, ``iob``), and -- optionally --
    PPO model parameters. **Validation metrics never trigger the stop**;
    bad TIR / TBR / failure rates are recorded for checkpoint selection
    but are not a training-abort condition.

    On trip, the callback (a) saves an emergency model checkpoint
    (``checkpoints/emergency_naninf_step_<NNN>.zip``) when
    :attr:`emergency_checkpoint_enabled`, (b) writes
    ``checkpoints/emergency_naninf_step_<NNN>.json`` metadata with the
    detected field, env rank, patient/day if known, and elapsed time,
    (c) appends a loud line to ``logs/progress.log``, and (d) returns
    ``False`` so SB3 stops the rollout.
    """

    enabled: bool = True
    stop_on_nan: bool = True
    stop_on_inf: bool = True
    emergency_checkpoint_enabled: bool = True
    emergency_check_model_params: bool = True
    emergency_model_param_check_freq_steps: int = 5_000
    emergency_filename_template: str = "emergency_naninf_step_{steps:09d}.zip"
    emergency_metadata_template: str = "emergency_naninf_step_{steps:09d}.json"


@dataclass
class PPOConservativePolicyInitConfig:
    """Step 6: bias the *initial* PPO actor toward a conservative action.

    Biasing happens **once** when a brand-new PPO model is created, and only
    affects the actor's initial mean and log-std. PPO is free to update both
    during learning. Resumed checkpoints are NOT re-biased -- their saved
    weights are preserved as-is.

    The conservative target is taken from
    :attr:`PPOActionConfig.initial_basal_multiplier` and
    :attr:`PPOActionConfig.initial_micro_bolus` (default ``[0.8, 0.0]`` in
    environment action units), so this dataclass only owns the toggle and the
    initial log-std.
    """

    use_conservative_policy_init: bool = True
    initial_log_std: float = -2.0


@dataclass
class PPOCheckpointConfig:
    """Step 9: periodic checkpointing + retention.

    The frequency is measured in PPO **environment timesteps**
    (``model.num_timesteps``) -- not callback calls or rollouts -- so the
    same ``checkpoint_freq_steps`` value behaves consistently across local
    DummyVecEnv (n_envs=2) and cloud SubprocVecEnv (n_envs=8/12/16/...).
    """

    enabled: bool = True
    checkpoint_freq_steps: int = 100_000
    save_latest_checkpoint: bool = True
    save_numbered_checkpoints: bool = True
    keep_last_n_checkpoints: int = 5
    """Retention for ``checkpoint_step_*.zip`` only.

    ``latest_model.zip`` and ``best_validation_model.zip`` are *never*
    deleted, regardless of this value.
    """

    milestone_checkpoint_steps: Optional[Tuple[int, ...]] = None
    """When set, numbered checkpoints run on these env-timestep crossings only.

    Filenames use :func:`format_checkpoint_milestone_filename` (milestone label
    in the stem), independent of the exact ``num_timesteps`` when the rollout
    lands. ``checkpoint_freq_steps`` is ignored for numbered saves; latest
    checkpoints still update each time.
    """

    latest_filename: str = "latest_model.zip"
    best_filename: str = "best_validation_model.zip"
    best_metadata_filename: str = "best_validation_metadata.json"
    resume_metadata_filename: str = "resume_metadata.json"
    checkpoint_log_filename: str = "checkpoint_log.csv"
    progress_log_filename: str = "progress.log"


@dataclass
class PPOValidationConfig:
    """Step 10: validation rollout / best-model selection knobs.

    Validation runs use the dataset split at :attr:`split` (``"validation"``
    by default; the on-disk artefact is ``val_*.json``) with deterministic
    patient-day strides, frame stacking enabled, and
    ``model.predict(deterministic=True)``. Validation metrics are *only*
    used for checkpoint selection and reporting -- never for emergency
    stopping. Numerical NaN/Inf emergency-stop is a separate later step.
    """

    enabled: bool = True
    validation_freq_steps: int = 100_000
    n_episodes: Optional[int] = None
    """``None`` (or ``"all"``/``"all_validation_pairs"``) means evaluate
    every patient-day in the split. Set an integer for faster smoke-runs."""
    training_validation_episodes: Optional[int] = None
    """Fixed episode cap for training-time validation when :attr:`n_episodes`
    does not impose a numeric cap (and no per-callback override is passed).

    For ``cloud_final_3m`` this defaults (see :meth:`PPOConfig.__post_init__`)
    to ``50`` so validation frequency stays predictable before and after
    ``min_best_checkpoint_timestep``; best-checkpoint eligibility only gates
    *writes*, never the rollout budget."""

    deterministic_policy: bool = True
    split: SplitName = "validation"
    action_logging: bool = False
    """Disabled by default: frequent validation should not flood action
    logs. Set ``True`` for ad-hoc debugging; logs go to validation-specific
    files, not training action logs."""

    # Composite validation_score weights (safety-first).  All TIR/TBR/TAR
    # inputs and ``failure_rate_percent`` are **percentage points** (0–100);
    # ``failure_rate`` in aggregates remains the episode fraction (0–1) for
    # reporting, but scoring uses ``failure_rate_percent = 100 * failure_rate``.
    #   score = mean_TIR_70_180
    #         - 2.0 * mean_TBR_70
    #         - 5.0 * mean_TBR_54
    #         - 0.5 * mean_TAR_250
    #         - 1.0 * failure_rate_percent
    score_tir_70_180_weight: float = 1.0
    score_tbr_70_weight: float = -2.0
    score_tbr_54_weight: float = -5.0
    score_tar_250_weight: float = -0.5
    score_failure_rate_weight: float = -1.0
    score_mode: str = "max"
    """``"max"`` -- a higher score is a better model."""

    history_filename: str = "validation_history.csv"
    per_run_json_template: str = "validation_step_{steps:09d}.json"
    per_run_csv_template: str = "validation_step_{steps:09d}.csv"

    min_best_checkpoint_timestep: Optional[int] = None
    """Minimum ``model.num_timesteps`` before a validation run may overwrite
    ``best_validation_model.zip``.  ``None`` selects a mode default in
    :meth:`PPOConfig.effective_min_best_checkpoint_timestep`.
    """

    best_checkpoint_updates_enabled: bool = True
    """Master switch for ``best_validation_model.zip`` updates (Step 14).

    When ``False`` the :class:`ValidationCallback` still runs every
    ``validation_freq_steps``, still appends to ``validation_history.csv``,
    and still writes ``validation_step_*.json`` / ``.csv`` artefacts, but
    it never updates ``best_validation_model.zip`` /
    ``best_validation_metadata.json``. Scripts may set this to ``False`` for
    ad-hoc runs where best-checkpoint files should stay untouched; the
    post-training test evaluator must then resolve ``final_model.zip`` or
    ``latest_model.zip`` instead of requiring a best checkpoint.
    """

    milestone_validation_steps: Optional[Tuple[int, ...]] = None
    """When set, validation runs when ``num_timesteps`` first crosses each value.

    If several milestones are crossed in the same rollout step, a single
    validation pass runs (at the current ``num_timesteps``). ``validation_freq_steps``
    is ignored in this mode.
    """


@dataclass
class PPOProgressConfig:
    """Step 9: console / file progress updates at user-meaningful milestones.

    Default cadence (resolved by :func:`progress_interval_steps_for_total`):

    - ``total_timesteps <= 200_000`` -> every ``25_000`` steps.
    - ``total_timesteps  > 200_000`` -> ``max(250_000, total // 20)``.
    """

    enabled: bool = True
    log_to_console: bool = True
    log_to_file: bool = True
    short_run_threshold: int = 200_000
    short_run_interval: int = 25_000
    long_run_min_interval: int = 250_000
    long_run_fraction_denominator: int = 20  # i.e. total_timesteps // 20
    hundred_k_progress_enabled: bool = True
    """Emit ``[PROGRESS] Completed <100k multiple> timesteps`` during training."""
    verbose_interval_progress: bool = False
    """When False, skip the legacy ``[TRAIN] … / … steps`` periodic lines.

    Start/end ``[TRAIN]`` messages remain. Prefer :attr:`hundred_k_progress_enabled`
    for readable long-run logs without duplicate milestone spam.
    """


@dataclass
class PPOResumeConfig:
    """Step 9: how the trainer resolves a checkpoint to load on startup.

    Resolution order (first match wins):

    1. ``explicit_path``   (also CLI ``--resume-checkpoint`` /
       :attr:`PPOConfig.resume_checkpoint_path`).
    2. ``from_best``  -> ``checkpoints/best_validation_model.zip``.
    3. ``from_latest`` -> ``checkpoints/latest_model.zip``.

    None of these are auto-applied unless the runner asks for them; the
    helpers in :mod:`src.rl.callbacks` do the resolution explicitly.
    """

    explicit_path: Optional[Path] = None
    from_latest: bool = False
    from_best: bool = False
    reset_num_timesteps_on_resume: bool = False


@dataclass
class PPOCloudVecEnvConfig:
    """Step 8: cloud SubprocVecEnv configuration knobs.

    Owned settings:

    - ``subproc_start_method``  -- multiprocessing start method
      (``"forkserver"`` by default, fall back to ``"spawn"`` on platforms
      without forkserver such as Windows).
    - ``allow_cloud_dummy_fallback`` -- when SubprocVecEnv construction
      fails, only ``cloud_smoke`` may degrade to ``DummyVecEnv`` and only
      when this flag is explicitly ``True``. ``cloud_final`` always raises.
    - ``reserve_cpus_for_main`` -- number of CPUs reserved for the main
      PPO process / coordination overhead (default ``1``).
    - ``cloud_n_env_candidates`` -- candidate ``n_envs`` choices in
      descending order; the largest one that satisfies
      ``candidate <= usable_workers`` and
      ``ROLLOUT_TOTAL_BATCH_SIZE % candidate == 0`` is picked.
    - ``allow_oversubscription`` -- when ``True``, a manual ``n_envs``
      override is allowed to exceed ``usable_workers`` (validated against
      the rollout invariant either way).
    """

    subproc_start_method: str = "forkserver"
    allow_cloud_dummy_fallback: bool = False
    reserve_cpus_for_main: int = 1
    cloud_n_env_candidates: Tuple[int, ...] = (16, 12, 8, 6, 4, 3, 2, 1)
    allow_oversubscription: bool = False

    def __post_init__(self) -> None:
        if int(self.reserve_cpus_for_main) < 0:
            raise ValueError(
                "reserve_cpus_for_main must be >= 0; got "
                f"{self.reserve_cpus_for_main}."
            )
        if not self.cloud_n_env_candidates:
            raise ValueError("cloud_n_env_candidates must be non-empty.")
        if any(int(c) <= 0 for c in self.cloud_n_env_candidates):
            raise ValueError(
                "cloud_n_env_candidates entries must be positive; got "
                f"{tuple(self.cloud_n_env_candidates)}."
            )
        if str(self.subproc_start_method) not in ("forkserver", "spawn", "fork"):
            raise ValueError(
                "subproc_start_method must be one of "
                f"('forkserver', 'spawn', 'fork'); got {self.subproc_start_method!r}."
            )


@dataclass
class PPOReproducibilityConfig:
    global_seed: int = 42
    numpy_seed: Optional[int] = None
    torch_seed: Optional[int] = None
    environment_seed_offset_per_rank: int = 1
    deterministic_patient_day_ordering: bool = True

    def __post_init__(self) -> None:
        if self.numpy_seed is None:
            self.numpy_seed = self.global_seed
        if self.torch_seed is None:
            self.torch_seed = self.global_seed


# -----------------------------------------------------------------------------
# Aggregate config + CLI-minded optional overrides
# -----------------------------------------------------------------------------


@dataclass
class PPOConfig:
    """Single object future training / eval scripts can import."""

    paths: PPOPathConfig = field(default_factory=PPOPathConfig)
    observation: PPOObservationConfig = field(default_factory=PPOObservationConfig)
    action: PPOActionConfig = field(default_factory=PPOActionConfig)
    architecture: PPOArchitectureConfig = field(default_factory=PPOArchitectureConfig)
    hyperparams: PPOHyperparameterConfig = field(default_factory=PPOHyperparameterConfig)
    logging: PPOLoggingConfig = field(default_factory=PPOLoggingConfig)
    emergency_stop: PPOEmergencyStopConfig = field(default_factory=PPOEmergencyStopConfig)
    initial_policy: PPOConservativePolicyInitConfig = field(
        default_factory=PPOConservativePolicyInitConfig
    )
    cloud_vec_env: PPOCloudVecEnvConfig = field(
        default_factory=PPOCloudVecEnvConfig
    )
    checkpoint: PPOCheckpointConfig = field(
        default_factory=PPOCheckpointConfig
    )
    validation: PPOValidationConfig = field(
        default_factory=PPOValidationConfig
    )
    progress: PPOProgressConfig = field(default_factory=PPOProgressConfig)
    resume: PPOResumeConfig = field(default_factory=PPOResumeConfig)
    reproducibility: PPOReproducibilityConfig = field(
        default_factory=PPOReproducibilityConfig
    )

    run_mode: RunMode = "local_debug"
    training_device: str = field(default_factory=select_training_device)

    experiment_name: Optional[str] = None
    total_timesteps: Optional[int] = None
    #: When set (e.g. cloud smoke after rollout rounding), SB3 ``learn`` and
    #: resume metadata use this cap; :attr:`total_timesteps` stays the
    #: user-requested budget.
    sb3_total_timesteps_target: Optional[int] = None
    n_envs_override: Optional[int] = None
    seed_override: Optional[int] = None
    resume_checkpoint_path: Optional[Path] = None

    def __post_init__(self) -> None:
        # Keep observation and reproducibility flags aligned unless diverged on purpose.
        self.observation.random_seed = self._effective_seed()
        self.observation.deterministic_patient_day_ordering = (
            self.reproducibility.deterministic_patient_day_ordering
        )
        # Mirror the legacy top-level ``resume_checkpoint_path`` onto the new
        # PPOResumeConfig so callers (and CLI overrides) only have to set one.
        if self.resume_checkpoint_path is not None and self.resume.explicit_path is None:
            self.resume.explicit_path = Path(self.resume_checkpoint_path)
        # 1M / 1.5M cloud-final runs: validation metrics are logged, but we never
        # overwrite best_validation_model.zip (full best selection is for 3M runs).
        if self.run_mode in ("cloud_final_1m", "cloud_final_1_5m"):
            self.validation.best_checkpoint_updates_enabled = False
        if self.run_mode in ("cloud_final_3m", "cloud_final_1_5m"):
            if self.validation.training_validation_episodes is None:
                self.validation.training_validation_episodes = 50

    def _effective_seed(self) -> int:
        if self.seed_override is not None:
            return int(self.seed_override)
        return int(self.reproducibility.global_seed)

    def resolved_run_mode(self) -> RunModeRuntime:
        return resolve_run_mode_runtime(self.run_mode)

    def effective_total_timesteps(self) -> Optional[int]:
        """Total timesteps when ``total_timesteps`` is set; else mode defaults only."""
        if self.total_timesteps is not None:
            return int(self.total_timesteps)
        r = self.resolved_run_mode()
        if r.run_mode in ("local_debug", "cloud_smoke"):
            return r.smoke_total_timesteps
        return r.final_total_timesteps_default

    def effective_n_envs(self) -> Optional[int]:
        """Resolved ``n_envs`` if known up-front (else ``None`` for cloud-adaptive).

        Resolution order:

        1. ``n_envs_override`` (CLI / runner choice).
        2. ``RunModeRuntime.fixed_n_envs`` (only ``local_debug`` pins this).
        3. ``None`` -- cloud modes choose adaptively from available vCPUs.
        """
        if self.n_envs_override is not None:
            return int(self.n_envs_override)
        runtime = self.resolved_run_mode()
        if runtime.fixed_n_envs is not None:
            return int(runtime.fixed_n_envs)
        return None

    def effective_n_steps(self) -> Optional[int]:
        """Resolved PPO ``n_steps`` consistent with :meth:`effective_n_envs`.

        Returns ``None`` for cloud modes where ``n_envs`` is not yet chosen.
        """
        runtime = self.resolved_run_mode()
        if runtime.fixed_n_steps is not None:
            return int(runtime.fixed_n_steps)
        n_envs = self.effective_n_envs()
        if n_envs is None:
            return None
        return compute_rollout_n_steps(
            int(n_envs),
            total_batch_size=int(self.hyperparams.rollout_total_batch_size),
        )

    def initial_action_mean(self) -> Tuple[float, float]:
        """Conservative initial action mean used by the Step-6 actor biasing.

        Defaults to ``(0.8, 0.0)`` -- ``basal_multiplier=0.8`` and
        ``micro_bolus=0.0`` U / 5-min step, in environment action units.
        Sourced from :class:`PPOActionConfig.initial_basal_multiplier` and
        :attr:`PPOActionConfig.initial_micro_bolus` so we do not duplicate
        the values in two places.
        """
        return (
            float(self.action.initial_basal_multiplier),
            float(self.action.initial_micro_bolus),
        )

    def resolve_progress_interval(self, total_timesteps: int) -> int:
        """Return the user-facing progress cadence (in env timesteps)."""
        return progress_interval_steps_for_total(
            int(total_timesteps),
            short_run_threshold=int(self.progress.short_run_threshold),
            short_run_interval=int(self.progress.short_run_interval),
            long_run_min_interval=int(self.progress.long_run_min_interval),
            long_run_fraction_denominator=int(
                self.progress.long_run_fraction_denominator
            ),
        )

    def effective_min_best_checkpoint_timestep(self) -> int:
        """Warm-up before ``best_validation_model`` selection may update.

        When ``validation.min_best_checkpoint_timestep`` is set, that value
        wins (after :func:`apply_min_best_checkpoint_warmup_guard` during
        validation if it was ``>=`` the run length). Mode defaults keep the
        warm-up *below* typical run lengths where applicable. For
        ``cloud_final_1m`` the default figure is informational only:
        :attr:`PPOValidationConfig.best_checkpoint_updates_enabled` is forced
        off so no best checkpoint file is written.
        """
        if self.validation.min_best_checkpoint_timestep is not None:
            return max(0, int(self.validation.min_best_checkpoint_timestep))
        rm = self.run_mode
        if rm == "local_debug":
            et = self.effective_total_timesteps()
            if et is not None and int(et) <= 200_000:
                return 100_000
            return 200_000
        if rm == "cloud_smoke":
            return 30_000
        if rm == "cloud_final":
            return 1_500_000
        if rm == "cloud_final_1m":
            return 500_000
        if rm == "cloud_final_3m":
            return 2_000_000
        if rm == "cloud_final_1_5m":
            return 9_999_999_999
        return 30_000


def default_ppo_config() -> PPOConfig:
    """Default PPO experiment configuration (paths point at repo datasets)."""
    return PPOConfig()


def progress_interval_steps_for_total(
    total_timesteps: int,
    *,
    short_run_threshold: int = 200_000,
    short_run_interval: int = 25_000,
    long_run_min_interval: int = 250_000,
    long_run_fraction_denominator: int = 20,
) -> int:
    """Return the progress-update cadence for a given total-timesteps target.

    Rules
    -----
    - ``total_timesteps <= short_run_threshold``  ->  ``short_run_interval``.
    - otherwise ``max(long_run_min_interval, total_timesteps // long_run_fraction_denominator)``.

    Examples (defaults):
        100_000 -> 25_000   (4 updates over 100k smoke run)
        200_000 -> 25_000
        3_000_000 -> 250_000
        5_000_000 -> 250_000
        10_000_000 -> 500_000
    """
    if total_timesteps <= 0:
        raise ValueError(
            f"total_timesteps must be positive, got {total_timesteps}."
        )
    if int(short_run_interval) <= 0:
        raise ValueError(
            f"short_run_interval must be positive, got {short_run_interval}."
        )
    if int(long_run_min_interval) <= 0:
        raise ValueError(
            f"long_run_min_interval must be positive, got {long_run_min_interval}."
        )
    if int(long_run_fraction_denominator) <= 0:
        raise ValueError(
            "long_run_fraction_denominator must be positive, got "
            f"{long_run_fraction_denominator}."
        )
    if int(total_timesteps) <= int(short_run_threshold):
        return int(short_run_interval)
    return max(
        int(long_run_min_interval),
        int(total_timesteps) // int(long_run_fraction_denominator),
    )


def compute_validation_score(
    metrics: Mapping[str, Any],
    *,
    weights: Optional[PPOValidationConfig] = None,
) -> float:
    """Composite, safety-first validation score (Step 10).

    score = w_TIR * mean_TIR_70_180
          + w_TBR70 * mean_TBR_70
          + w_TBR54 * mean_TBR_54
          + w_TAR250 * mean_TAR_250
          + w_fail * failure_rate_percent

    Clinical percentage terms (TIR/TBR/TAR) and ``failure_rate_percent`` are
    all on a **0–100** scale.  The aggregate dict includes ``failure_rate``
    in **0–1** as the fraction of failed episodes; scoring prefers
    ``failure_rate_percent`` when present, otherwise ``100 * failure_rate``.

    Default weights::

        validation_score
            = mean_TIR_70_180
              - 2.0 * mean_TBR_70
              - 5.0 * mean_TBR_54
              - 0.5 * mean_TAR_250
              - 1.0 * failure_rate_percent

    Missing or non-finite metrics contribute zero (never crash). The score
    is **only** used for best-checkpoint selection and reporting; the
    trainer never emergency-stops on it.
    """
    cfg = weights if weights is not None else PPOValidationConfig()
    fail_pct_raw = metrics.get("failure_rate_percent")
    if fail_pct_raw is None:
        fr = metrics.get("failure_rate")
        try:
            fail_pct = float(fr) * 100.0 if fr is not None else 0.0
        except (TypeError, ValueError):
            fail_pct = 0.0
    else:
        try:
            fail_pct = float(fail_pct_raw)
        except (TypeError, ValueError):
            fail_pct = 0.0
    if not _isfinite(fail_pct):
        fail_pct = 0.0

    terms = (
        ("mean_TIR_70_180", float(cfg.score_tir_70_180_weight)),
        ("mean_TBR_70", float(cfg.score_tbr_70_weight)),
        ("mean_TBR_54", float(cfg.score_tbr_54_weight)),
        ("mean_TAR_250", float(cfg.score_tar_250_weight)),
    )
    score = 0.0
    for key, weight in terms:
        raw = metrics.get(key)
        try:
            value = float(raw) if raw is not None else 0.0
        except (TypeError, ValueError):
            value = 0.0
        if not _isfinite(value):
            value = 0.0
        score += weight * value
    score += float(cfg.score_failure_rate_weight) * float(fail_pct)
    return float(score)


def _isfinite(value: float) -> bool:
    import math as _math

    return _math.isfinite(float(value))


# -----------------------------------------------------------------------------
# Step 5: locked-design validation
# -----------------------------------------------------------------------------


def apply_min_best_checkpoint_warmup_guard(config: PPOConfig) -> None:
    """If warm-up threshold meets or exceeds the run length, clamp it.

    When ``validation.best_checkpoint_updates_enabled`` is ``True`` and
    ``effective_min_best_checkpoint_timestep()`` is not strictly less than
    ``effective_total_timesteps()``, set ``validation.min_best_checkpoint_timestep``
    to ``max(1, total_timesteps // 2)`` and log a warning.

    When best checkpoint updates are disabled, the warm-up value is unused for
    writes; we still skip clamping to avoid surprising overrides on the stored
    field.
    """
    if not bool(config.validation.best_checkpoint_updates_enabled):
        return
    total = config.effective_total_timesteps()
    if total is None:
        return
    total_i = int(total)
    if total_i <= 0:
        return
    eff = int(config.effective_min_best_checkpoint_timestep())
    if eff < total_i:
        return
    new_warmup = max(1, total_i // 2)
    logging.getLogger(__name__).warning(
        "min_best_checkpoint_timestep (effective=%s) is >= total timesteps (%s); "
        "clamping min_best_checkpoint_timestep to %s (50%% of total) so the "
        "best-validation gate can still open during the run.",
        eff,
        total_i,
        new_warmup,
    )
    config.validation.min_best_checkpoint_timestep = int(new_warmup)


def validate_ppo_config(config: PPOConfig, *, strict: bool = True) -> None:
    """Validate the central PPO config and lock the final architecture.

    Step 5 fixes the PPO architecture and rollout shape so local debug, cloud
    smoke, and cloud final runs all use the same model. ``strict=True``
    (default) enforces the locked design and raises a :class:`ValueError` on
    the first deviation. Set ``strict=False`` to only check internal
    consistency invariants (useful for ad-hoc experiments later, but not for
    any committed runner).

    Checks (strict mode):

    - ``architecture.policy_net_arch == (512, 512)``
    - ``architecture.value_net_arch  == (512, 512)``
    - ``architecture.algorithm == 'PPO'``
    - ``architecture.library == 'stable-baselines3'``
    - ``architecture.policy == 'MlpPolicy'``
    - ``observation.base_obs_dim == 14``
    - ``observation.frame_stack_length == 48``
    - ``observation.stacked_obs_dim == 672 == 48 * 14``
    - ``action.action_dim == 2``
    - ``hyperparams.batch_size == 1024``
    - ``hyperparams.rollout_total_batch_size == 24576``

    Always-on consistency checks:

    - ``local_n_envs * local_n_steps == rollout_total_batch_size``
    - ``rollout_total_batch_size % batch_size == 0``
    - ``n_envs_override`` (if set) divides ``rollout_total_batch_size`` and is
      positive
    - run-mode ``fixed_n_envs * fixed_n_steps`` (if both set) equals
      ``rollout_total_batch_size``
    - ``learning_rate > 0``
    - ``0 < gamma <= 1`` and ``0 < gae_lambda <= 1``
    - ``clip_range > 0``, ``max_grad_norm > 0``
    - ``ent_coef >= 0``, ``vf_coef >= 0``
    - ``target_kl`` is strictly positive (KL early-stop limit always enabled)
    - ``n_epochs > 0``
    - action bounds are ``low <= high``
    """
    arch = config.architecture
    obs = config.observation
    act = config.action
    hp = config.hyperparams

    pi = tuple(int(x) for x in arch.policy_net_arch)
    vf = tuple(int(x) for x in arch.value_net_arch)

    if strict:
        if pi != LOCKED_POLICY_NET_ARCH:
            raise ValueError(
                "PPOArchitectureConfig.policy_net_arch is locked to "
                f"{list(LOCKED_POLICY_NET_ARCH)} for both local and cloud runs; "
                f"got {list(pi)}. Local debugging must NOT downsize the model."
            )
        if vf != LOCKED_VALUE_NET_ARCH:
            raise ValueError(
                "PPOArchitectureConfig.value_net_arch is locked to "
                f"{list(LOCKED_VALUE_NET_ARCH)} for both local and cloud runs; "
                f"got {list(vf)}."
            )
        if int(hp.batch_size) != LOCKED_BATCH_SIZE:
            raise ValueError(
                "PPOHyperparameterConfig.batch_size is locked to "
                f"{LOCKED_BATCH_SIZE}; got {int(hp.batch_size)}."
            )
        if int(hp.rollout_total_batch_size) != ROLLOUT_TOTAL_BATCH_SIZE:
            raise ValueError(
                "PPOHyperparameterConfig.rollout_total_batch_size is locked to "
                f"{ROLLOUT_TOTAL_BATCH_SIZE}; got {int(hp.rollout_total_batch_size)}."
            )
        if int(obs.base_obs_dim) != LOCKED_BASE_OBS_DIM:
            raise ValueError(
                "PPOObservationConfig.base_obs_dim is locked to "
                f"{LOCKED_BASE_OBS_DIM}; got {int(obs.base_obs_dim)}."
            )
        if int(obs.frame_stack_length) != LOCKED_FRAME_STACK_LENGTH:
            raise ValueError(
                "PPOObservationConfig.frame_stack_length is locked to "
                f"{LOCKED_FRAME_STACK_LENGTH}; got {int(obs.frame_stack_length)}."
            )
        if int(obs.stacked_obs_dim) != LOCKED_STACKED_OBS_DIM:
            raise ValueError(
                "PPOObservationConfig.stacked_obs_dim is locked to "
                f"{LOCKED_STACKED_OBS_DIM} (= {LOCKED_FRAME_STACK_LENGTH} × "
                f"{LOCKED_BASE_OBS_DIM}); got {int(obs.stacked_obs_dim)}."
            )
        if int(act.action_dim) != LOCKED_ACTION_DIM:
            raise ValueError(
                "PPOActionConfig.action_dim is locked to "
                f"{LOCKED_ACTION_DIM}; got {int(act.action_dim)}."
            )
    else:
        if not pi or any(x <= 0 for x in pi):
            raise ValueError(
                f"policy_net_arch must have >=1 positive hidden layer; got {list(pi)}."
            )
        if not vf or any(x <= 0 for x in vf):
            raise ValueError(
                f"value_net_arch must have >=1 positive hidden layer; got {list(vf)}."
            )
        if int(hp.batch_size) <= 0:
            raise ValueError(f"batch_size must be > 0; got {int(hp.batch_size)}.")
        if int(hp.rollout_total_batch_size) <= 0:
            raise ValueError(
                "rollout_total_batch_size must be > 0; "
                f"got {int(hp.rollout_total_batch_size)}."
            )
        if int(obs.base_obs_dim) <= 0 or int(obs.frame_stack_length) <= 0:
            raise ValueError(
                "base_obs_dim and frame_stack_length must be positive; got "
                f"base_obs_dim={int(obs.base_obs_dim)}, "
                f"frame_stack_length={int(obs.frame_stack_length)}."
            )
        if int(obs.stacked_obs_dim) != int(obs.frame_stack_length) * int(obs.base_obs_dim):
            raise ValueError(
                "stacked_obs_dim must equal frame_stack_length * base_obs_dim; "
                f"got {int(obs.stacked_obs_dim)} vs "
                f"{int(obs.frame_stack_length)} × {int(obs.base_obs_dim)}."
            )
        if int(act.action_dim) <= 0:
            raise ValueError(f"action_dim must be > 0; got {int(act.action_dim)}.")

    if str(arch.algorithm).upper() != "PPO":
        raise ValueError(
            f"PPOArchitectureConfig.algorithm must be 'PPO'; got {arch.algorithm!r}."
        )
    if str(arch.library) != "stable-baselines3":
        raise ValueError(
            "PPOArchitectureConfig.library must be 'stable-baselines3'; "
            f"got {arch.library!r}."
        )
    if str(arch.policy) != "MlpPolicy":
        raise ValueError(
            f"PPOArchitectureConfig.policy must be 'MlpPolicy'; got {arch.policy!r}."
        )

    if int(hp.local_n_envs) * int(hp.local_n_steps) != int(hp.rollout_total_batch_size):
        raise ValueError(
            "Rollout invariant violated: "
            f"local_n_envs ({hp.local_n_envs}) × local_n_steps "
            f"({hp.local_n_steps}) must equal rollout_total_batch_size "
            f"({hp.rollout_total_batch_size})."
        )
    if int(hp.rollout_total_batch_size) % int(hp.batch_size) != 0:
        raise ValueError(
            "rollout_total_batch_size must be divisible by batch_size for clean "
            f"PPO minibatching; got {int(hp.rollout_total_batch_size)} % "
            f"{int(hp.batch_size)} != 0."
        )

    runtime = config.resolved_run_mode()
    if runtime.fixed_n_envs is not None and runtime.fixed_n_steps is not None:
        if int(runtime.fixed_n_envs) * int(runtime.fixed_n_steps) != int(
            hp.rollout_total_batch_size
        ):
            raise ValueError(
                "Run-mode rollout invariant violated for "
                f"{runtime.run_mode!r}: fixed_n_envs ({runtime.fixed_n_envs}) × "
                f"fixed_n_steps ({runtime.fixed_n_steps}) must equal "
                f"rollout_total_batch_size ({hp.rollout_total_batch_size})."
            )

    if config.n_envs_override is not None:
        n_envs = int(config.n_envs_override)
        if n_envs <= 0:
            raise ValueError(
                f"n_envs_override must be positive; got {config.n_envs_override}."
            )
        if int(hp.rollout_total_batch_size) % n_envs != 0:
            raise ValueError(
                f"n_envs_override={n_envs} does not divide rollout_total_batch_size="
                f"{int(hp.rollout_total_batch_size)}; pick a divisor (use "
                "src.rl.ppo_config.nearest_valid_n_envs)."
            )

    if int(hp.n_epochs) <= 0:
        raise ValueError(f"n_epochs must be > 0; got {int(hp.n_epochs)}.")
    if float(hp.learning_rate) <= 0.0:
        raise ValueError(f"learning_rate must be > 0; got {hp.learning_rate}.")
    if not (0.0 < float(hp.gamma) <= 1.0):
        raise ValueError(f"gamma must satisfy 0 < gamma <= 1; got {hp.gamma}.")
    if not (0.0 < float(hp.gae_lambda) <= 1.0):
        raise ValueError(
            f"gae_lambda must satisfy 0 < gae_lambda <= 1; got {hp.gae_lambda}."
        )
    if float(hp.clip_range) <= 0.0:
        raise ValueError(f"clip_range must be > 0; got {hp.clip_range}.")
    if float(hp.max_grad_norm) <= 0.0:
        raise ValueError(f"max_grad_norm must be > 0; got {hp.max_grad_norm}.")
    if float(hp.ent_coef) < 0.0:
        raise ValueError(f"ent_coef must be >= 0; got {hp.ent_coef}.")
    if float(hp.vf_coef) < 0.0:
        raise ValueError(f"vf_coef must be >= 0; got {hp.vf_coef}.")
    if hp.target_kl is None:
        raise ValueError(
            "hyperparams.target_kl must be a positive float (SB3 KL limit); "
            "do not set target_kl=None."
        )
    if float(hp.target_kl) <= 0.0:
        raise ValueError(f"target_kl must be > 0; got {hp.target_kl}.")

    if float(act.basal_multiplier_low) > float(act.basal_multiplier_high):
        raise ValueError(
            "basal_multiplier_low must be <= basal_multiplier_high; got "
            f"low={act.basal_multiplier_low}, high={act.basal_multiplier_high}."
        )
    if float(act.micro_bolus_low) > float(act.micro_bolus_high):
        raise ValueError(
            "micro_bolus_low must be <= micro_bolus_high; got "
            f"low={act.micro_bolus_low}, high={act.micro_bolus_high}."
        )

    apply_min_best_checkpoint_warmup_guard(config)

    if int(config.effective_min_best_checkpoint_timestep()) < 0:
        raise ValueError(
            "effective_min_best_checkpoint_timestep must be >= 0; got "
            f"{config.effective_min_best_checkpoint_timestep()}."
        )


# -----------------------------------------------------------------------------
# Resolved PPO kwargs banner (matches SB3 constructor inputs)
# -----------------------------------------------------------------------------


def print_resolved_ppo_training_hyperparameters(config: PPOConfig) -> None:
    """Print PPO knobs that ``build_ppo_model`` forwards to Stable-Baselines3.

    Intended for training/smoke entrypoints **after** the config is fully
    resolved (CLI overrides applied) and :func:`validate_ppo_config` has been
    run. Mirrors :func:`src.rl.ppo_trainer.build_ppo_policy_kwargs` for
    ``policy_kwargs`` / ``log_std_init``.
    """
    from src.rl.ppo_trainer import build_ppo_policy_kwargs

    hp = config.hyperparams
    pk = build_ppo_policy_kwargs(config)
    log_std = float(
        pk.get("log_std_init", config.initial_policy.initial_log_std)
    )
    banner = (
        "=" * 72,
        "RESOLVED PPO TRAINING HYPERPARAMETERS (central config → SB3)",
        "=" * 72,
        f"learning_rate : {float(hp.learning_rate)}",
        f"clip_range    : {float(hp.clip_range)}",
        f"n_epochs      : {int(hp.n_epochs)}",
        f"batch_size    : {int(hp.batch_size)}",
        f"target_kl     : {float(hp.target_kl)}",
        f"max_grad_norm : {float(hp.max_grad_norm)}",
        f"ent_coef      : {float(hp.ent_coef)}",
        f"vf_coef       : {float(hp.vf_coef)}",
        f"log_std_init  : {log_std}",
        "policy_kwargs : " + json.dumps(pk, indent=2, sort_keys=False, default=str),
        "=" * 72,
    )
    print("\n".join(banner), flush=True)


# -----------------------------------------------------------------------------
# JSON snapshot
# -----------------------------------------------------------------------------


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, tuple):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, list):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def ppo_config_to_mapping(cfg: PPOConfig) -> dict[str, Any]:
    """Flatten nested dataclasses into a JSON-friendly dict (paths as strings)."""
    raw = asdict(cfg)
    safe = cast(dict[str, Any], _to_json_safe(raw))
    runtime = resolve_run_mode_runtime(cfg.run_mode)
    safe["resolved_run_mode"] = cast(dict[str, Any], _to_json_safe(asdict(runtime)))
    safe["effective_seed"] = cfg._effective_seed()
    safe["effective_total_timesteps"] = cfg.effective_total_timesteps()
    safe["effective_n_envs"] = cfg.effective_n_envs()
    safe["effective_n_steps"] = cfg.effective_n_steps()
    if cfg.n_envs_override is not None:
        try:
            safe["rollout_n_steps_for_override_n_envs"] = compute_rollout_n_steps(
                int(cfg.n_envs_override)
            )
        except ValueError as exc:
            safe["rollout_n_steps_for_override_n_envs_error"] = str(exc)
    # Step-5 reproducibility summary: a flat block listing the exact knobs that
    # define a run, so the snapshot remains useful even if dataclass layouts
    # are refactored later.
    safe["ppo_design_summary"] = {
        "algorithm": cfg.architecture.algorithm,
        "library": cfg.architecture.library,
        "policy": cfg.architecture.policy,
        "policy_net_arch": list(cfg.architecture.policy_net_arch),
        "value_net_arch": list(cfg.architecture.value_net_arch),
        "learning_rate": float(cfg.hyperparams.learning_rate),
        "gamma": float(cfg.hyperparams.gamma),
        "gae_lambda": float(cfg.hyperparams.gae_lambda),
        "clip_range": float(cfg.hyperparams.clip_range),
        "ent_coef": float(cfg.hyperparams.ent_coef),
        "vf_coef": float(cfg.hyperparams.vf_coef),
        "max_grad_norm": float(cfg.hyperparams.max_grad_norm),
        "target_kl": float(cfg.hyperparams.target_kl),
        "batch_size": int(cfg.hyperparams.batch_size),
        "n_epochs": int(cfg.hyperparams.n_epochs),
        "rollout_total_batch_size": int(cfg.hyperparams.rollout_total_batch_size),
        "n_envs": cfg.effective_n_envs(),
        "n_steps": cfg.effective_n_steps(),
        "run_mode": cfg.run_mode,
        "training_device": cfg.training_device,
        "effective_seed": cfg._effective_seed(),
        "base_obs_dim": int(cfg.observation.base_obs_dim),
        "frame_stack_length": int(cfg.observation.frame_stack_length),
        "stacked_obs_dim": int(cfg.observation.stacked_obs_dim),
        "action_dim": int(cfg.action.action_dim),
        "basal_multiplier_low": float(cfg.action.basal_multiplier_low),
        "basal_multiplier_high": float(cfg.action.basal_multiplier_high),
        "micro_bolus_low": float(cfg.action.micro_bolus_low),
        "micro_bolus_high": float(cfg.action.micro_bolus_high),
        "use_conservative_policy_init": bool(
            cfg.initial_policy.use_conservative_policy_init
        ),
        "initial_basal_multiplier": float(cfg.action.initial_basal_multiplier),
        "initial_micro_bolus": float(cfg.action.initial_micro_bolus),
        "initial_action_mean": list(cfg.initial_action_mean()),
        "initial_log_std": float(cfg.initial_policy.initial_log_std),
        "subproc_start_method": str(cfg.cloud_vec_env.subproc_start_method),
        "allow_cloud_dummy_fallback": bool(
            cfg.cloud_vec_env.allow_cloud_dummy_fallback
        ),
        "reserve_cpus_for_main": int(cfg.cloud_vec_env.reserve_cpus_for_main),
        "cloud_n_env_candidates": list(cfg.cloud_vec_env.cloud_n_env_candidates),
        "checkpoint_enabled": bool(cfg.checkpoint.enabled),
        "checkpoint_freq_steps": int(cfg.checkpoint.checkpoint_freq_steps),
        "keep_last_n_checkpoints": int(cfg.checkpoint.keep_last_n_checkpoints),
        "validation_enabled": bool(cfg.validation.enabled),
        "validation_freq_steps": int(cfg.validation.validation_freq_steps),
        "validation_split": str(cfg.validation.split),
        "validation_n_episodes": (
            None if cfg.validation.n_episodes is None
            else int(cfg.validation.n_episodes)
        ),
        "validation_training_validation_episodes": (
            None
            if cfg.validation.training_validation_episodes is None
            else int(cfg.validation.training_validation_episodes)
        ),
        "best_model_metric": "validation_score",
        "best_model_mode": str(cfg.validation.score_mode),
        "min_best_checkpoint_timestep": int(
            cfg.effective_min_best_checkpoint_timestep()
        ),
        "best_checkpoint_updates_enabled": bool(
            cfg.validation.best_checkpoint_updates_enabled
        ),
        "progress_enabled": bool(cfg.progress.enabled),
        "progress_short_run_interval": int(cfg.progress.short_run_interval),
        "progress_long_run_min_interval": int(cfg.progress.long_run_min_interval),
        "resume_from_latest": bool(cfg.resume.from_latest),
        "resume_from_best": bool(cfg.resume.from_best),
        "resume_explicit_path": (
            None if cfg.resume.explicit_path is None
            else str(cfg.resume.explicit_path)
        ),
        "reset_num_timesteps_on_resume": bool(
            cfg.resume.reset_num_timesteps_on_resume
        ),
        "emergency_stop_enabled": bool(cfg.emergency_stop.enabled),
        "emergency_stop_on_nan": bool(cfg.emergency_stop.stop_on_nan),
        "emergency_stop_on_inf": bool(cfg.emergency_stop.stop_on_inf),
        "emergency_checkpoint_enabled": bool(
            cfg.emergency_stop.emergency_checkpoint_enabled
        ),
        "emergency_check_model_params": bool(
            cfg.emergency_stop.emergency_check_model_params
        ),
        "emergency_model_param_check_freq_steps": int(
            cfg.emergency_stop.emergency_model_param_check_freq_steps
        ),
    }
    return safe


def save_ppo_config_snapshot(
    cfg: PPOConfig,
    dest: Union[Path, str],
    *,
    indent: int = 2,
) -> Path:
    """Write the current configuration to ``dest`` (parent dirs created)."""
    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = ppo_config_to_mapping(cfg)
    payload["saved_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, indent=indent), encoding="utf-8")
    return path


# -----------------------------------------------------------------------------
# CLI override foundation
# -----------------------------------------------------------------------------


def add_ppo_config_override_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach common PPO run arguments to an ``ArgumentParser``."""

    parser.add_argument(
        "--run-mode",
        choices=(
            "local_debug",
            "cloud_smoke",
            "cloud_final",
            "cloud_final_1m",
            "cloud_final_3m",
            "cloud_final_1_5m",
        ),
        default=None,
        help="Override PPOConfig.run_mode.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Override total training timesteps.",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=None,
        help="Override vectorized environment count (cloud rollouts; must divide %s)."
        % ROLLOUT_TOTAL_BATCH_SIZE,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override global/random seed on PPOConfig.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional experiment subdirectory name (else timestamp).",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Optional path to a checkpoint zip / folder for SB3 ``load``.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override PPO learning_rate (>0). Architecture knobs cannot be "
        "overridden via CLI -- they are locked to [512, 512].",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=None,
        help="Override PPO entropy coefficient (>=0).",
    )
    parser.add_argument(
        "--resume-from-latest",
        action="store_true",
        default=False,
        help="Resume from checkpoints/latest_model.zip in the experiment dir.",
    )
    parser.add_argument(
        "--resume-from-best",
        action="store_true",
        default=False,
        help="Resume from checkpoints/best_validation_model.zip.",
    )
    parser.add_argument(
        "--reset-num-timesteps-on-resume",
        action="store_true",
        default=False,
        help="When resuming, ask SB3 PPO to reset its internal num_timesteps "
        "(off by default).",
    )


def apply_parsed_overrides_to_ppo_config(
    cfg: PPOConfig, args: argparse.Namespace
) -> PPOConfig:
    """Apply :func:`add_ppo_config_override_arguments` results to ``cfg`` in place."""
    if args.run_mode is not None:
        cfg.run_mode = cast(RunMode, args.run_mode)
    if args.total_timesteps is not None:
        cfg.total_timesteps = int(args.total_timesteps)
    if args.n_envs is not None:
        cfg.n_envs_override = int(args.n_envs)
    if args.seed is not None:
        cfg.seed_override = int(args.seed)
    if args.experiment_name is not None:
        cfg.experiment_name = str(args.experiment_name)
    if args.resume_checkpoint is not None:
        cfg.resume_checkpoint_path = Path(args.resume_checkpoint)
    if getattr(args, "learning_rate", None) is not None:
        cfg.hyperparams.learning_rate = float(args.learning_rate)
    if getattr(args, "ent_coef", None) is not None:
        cfg.hyperparams.ent_coef = float(args.ent_coef)
    if getattr(args, "resume_from_latest", False):
        cfg.resume.from_latest = True
    if getattr(args, "resume_from_best", False):
        cfg.resume.from_best = True
    if getattr(args, "reset_num_timesteps_on_resume", False):
        cfg.resume.reset_num_timesteps_on_resume = True
    cfg.__post_init__()
    return cfg


def parse_ppo_config_overrides_from_argv(
    argv: Optional[list[str]] = None,
) -> Tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Construct a parser that only knows PPO overrides (for early wiring / tests)."""
    parser = argparse.ArgumentParser(description="PPO config override scaffold")
    add_ppo_config_override_arguments(parser)
    return parser, parser.parse_args(argv)
