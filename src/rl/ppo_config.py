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
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional, Tuple, Union, cast

# -----------------------------------------------------------------------------
# Rollout batch (must satisfy n_envs * n_steps == ROLLOUT_TOTAL_BATCH_SIZE)
# -----------------------------------------------------------------------------
ROLLOUT_TOTAL_BATCH_SIZE: int = 24576
"""Total transitions collected per PPO rollout batch (``n_envs * n_steps``)."""

RunMode = Literal["local_debug", "cloud_smoke", "cloud_final"]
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
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    batch_size: int = 256
    n_epochs: int = 10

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
            smoke_total_timesteps=100_000,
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
    raise ValueError(f"Unknown run mode: {mode!r}")


# -----------------------------------------------------------------------------
# Logging, emergency stop, reproducibility
# -----------------------------------------------------------------------------


@dataclass
class PPOLoggingConfig:
    log_actions: bool = True
    """Master switch for the action/safety logging wrapper (Step 3)."""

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
    """Numeric failure detection only (not validation metrics)."""

    stop_on_nan: bool = True
    stop_on_inf: bool = True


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
    reproducibility: PPOReproducibilityConfig = field(
        default_factory=PPOReproducibilityConfig
    )

    run_mode: RunMode = "local_debug"
    training_device: str = field(default_factory=select_training_device)

    experiment_name: Optional[str] = None
    total_timesteps: Optional[int] = None
    n_envs_override: Optional[int] = None
    seed_override: Optional[int] = None
    resume_checkpoint_path: Optional[Path] = None

    def __post_init__(self) -> None:
        # Keep observation and reproducibility flags aligned unless diverged on purpose.
        self.observation.random_seed = self._effective_seed()
        self.observation.deterministic_patient_day_ordering = (
            self.reproducibility.deterministic_patient_day_ordering
        )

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


def default_ppo_config() -> PPOConfig:
    """Default PPO experiment configuration (paths point at repo datasets)."""
    return PPOConfig()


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
    if cfg.n_envs_override is not None:
        try:
            safe["rollout_n_steps_for_override_n_envs"] = compute_rollout_n_steps(
                int(cfg.n_envs_override)
            )
        except ValueError as exc:
            safe["rollout_n_steps_for_override_n_envs_error"] = str(exc)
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
        choices=("local_debug", "cloud_smoke", "cloud_final"),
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
    cfg.__post_init__()
    return cfg


def parse_ppo_config_overrides_from_argv(
    argv: Optional[list[str]] = None,
) -> Tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Construct a parser that only knows PPO overrides (for early wiring / tests)."""
    parser = argparse.ArgumentParser(description="PPO config override scaffold")
    add_ppo_config_override_arguments(parser)
    return parser, parser.parse_args(argv)
