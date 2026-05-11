"""Steps 7 & 8: local + cloud vectorized environment construction.

Step 7 (local) builds the debug PPO rollout environment using SB3
``DummyVecEnv`` with two in-process envs.

Step 8 (cloud) builds the parallel PPO rollout environment using SB3
``SubprocVecEnv`` with **adaptive** ``n_envs`` chosen from the available
vCPUs. The rollout invariant ``n_envs * n_steps == 24576`` is enforced in
both cases.

Important: SubprocVecEnv must be launched from a proper Python script
guarded by ``if __name__ == "__main__":`` -- not from arbitrary notebook
cells -- because all child-process code must be importable. Future cloud
runners (Steps 9+) should look like::

    !python -m scripts.train_ppo_cloud_smoke

Local rollout invariants enforced here::

    run_mode = "local_debug"
    vec_env_type = "DummyVecEnv"
    n_envs = 2
    n_steps = 12288
    n_envs * n_steps = 24576

Cloud rollout invariants enforced here::

    run_mode in ("cloud_smoke", "cloud_final")
    vec_env_type = "SubprocVecEnv"
    n_envs in cloud_n_env_candidates and n_envs <= usable_workers
    n_steps = 24576 // n_envs
    n_envs * n_steps = 24576

Wrapper order inside each thunk (local + cloud)::

    HovorkaGymEnv
    -> PatientDayHovorkaEnv          (Step 1: deterministic patient/day strides)
    -> ActionSafetyLoggingWrapper    (Step 3: optional, per-rank CSV/JSONL)
    -> FlatFrameStackWrapper         (Step 2: 48 x 14 -> flat 672-D)
    -> Monitor                       (optional, per-rank CSV; SB3 episode stats)

Per-rank file naming (no shared writers)::

    monitor_<split>_rank<NNN>.monitor.csv  (SB3 Monitor convention)
    actions_<split>_rank<NNN>.csv
    episode_summary_<split>_rank<NNN>.csv

Stable-Baselines3 / PyTorch are **lazy-imported** so this module can still
be inspected from environments where they are not installed.
"""
from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

from src.rl.env_factory import make_env
from src.rl.ppo_config import (
    PPOConfig,
    ROLLOUT_TOTAL_BATCH_SIZE,
    validate_ppo_config,
)

__all__ = [
    "CloudVecEnvPlan",
    "LOCAL_DEBUG_N_ENVS",
    "LOCAL_DEBUG_N_STEPS",
    "build_cloud_subproc_vec_env",
    "build_local_dummy_vec_env",
    "choose_cloud_n_envs",
    "debug_check_cloud_subproc_vec_env",
    "debug_check_local_dummy_vec_env",
    "detect_available_cpus",
    "resolve_cloud_vectorization_plan",
]

logger = logging.getLogger(__name__)

LOCAL_DEBUG_N_ENVS: int = 2
"""Number of in-process envs for the local ``DummyVecEnv`` rollout."""

LOCAL_DEBUG_N_STEPS: int = 12288
"""PPO ``n_steps`` per env for ``local_debug`` (``n_envs * n_steps == 24576``)."""

if LOCAL_DEBUG_N_ENVS * LOCAL_DEBUG_N_STEPS != ROLLOUT_TOTAL_BATCH_SIZE:  # pragma: no cover - constant guard
    raise AssertionError(
        "Module constants violate the rollout invariant: "
        f"{LOCAL_DEBUG_N_ENVS} * {LOCAL_DEBUG_N_STEPS} != {ROLLOUT_TOTAL_BATCH_SIZE}"
    )


# -----------------------------------------------------------------------------
# Lazy SB3 imports
# -----------------------------------------------------------------------------


def _import_dummy_vec_env() -> Any:
    try:
        return import_module(
            "stable_baselines3.common.vec_env"
        ).DummyVecEnv
    except ImportError as exc:  # pragma: no cover - hit only without SB3 installed
        raise ImportError(
            "stable-baselines3 is required to build the local DummyVecEnv. "
            "Install with `pip install stable-baselines3` (already listed in "
            "requirements.txt)."
        ) from exc


def _import_subproc_vec_env() -> Any:
    try:
        return import_module(
            "stable_baselines3.common.vec_env"
        ).SubprocVecEnv
    except ImportError as exc:  # pragma: no cover - hit only without SB3 installed
        raise ImportError(
            "stable-baselines3 is required to build the cloud SubprocVecEnv. "
            "Install with `pip install stable-baselines3`."
        ) from exc


def _import_monitor() -> Any:
    try:
        return import_module(
            "stable_baselines3.common.monitor"
        ).Monitor
    except ImportError as exc:  # pragma: no cover - guarded
        raise ImportError(
            "stable-baselines3 is required for the SB3 Monitor wrapper. "
            "Install with `pip install stable-baselines3`."
        ) from exc


# -----------------------------------------------------------------------------
# Local DummyVecEnv builder
# -----------------------------------------------------------------------------


def _resolve_log_dir(log_dir: Optional[Union[str, Path]]) -> Optional[Path]:
    if log_dir is None:
        return None
    p = Path(log_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _enforce_local_debug_invariants(config: PPOConfig) -> None:
    """Refuse to build the local DummyVecEnv outside the locked local layout."""
    if config.run_mode != "local_debug":
        raise ValueError(
            "build_local_dummy_vec_env is only valid for run_mode='local_debug'; "
            f"got {config.run_mode!r}. Use the cloud builder (Step 8) for "
            "cloud_smoke / cloud_final."
        )
    runtime = config.resolved_run_mode()
    if runtime.vec_env_type != "DummyVecEnv":
        raise ValueError(
            "Local debug must use vec_env_type='DummyVecEnv'; got "
            f"{runtime.vec_env_type!r}."
        )
    if runtime.fixed_n_envs != LOCAL_DEBUG_N_ENVS:
        raise ValueError(
            f"Local debug requires n_envs={LOCAL_DEBUG_N_ENVS}; runtime "
            f"reports fixed_n_envs={runtime.fixed_n_envs}."
        )
    if runtime.fixed_n_steps != LOCAL_DEBUG_N_STEPS:
        raise ValueError(
            f"Local debug requires n_steps={LOCAL_DEBUG_N_STEPS}; runtime "
            f"reports fixed_n_steps={runtime.fixed_n_steps}."
        )
    if config.n_envs_override is not None and int(config.n_envs_override) != LOCAL_DEBUG_N_ENVS:
        raise ValueError(
            f"local_debug rejects n_envs_override={config.n_envs_override}; "
            f"local debug rollouts must use n_envs={LOCAL_DEBUG_N_ENVS} "
            f"(2 x 12288 = {ROLLOUT_TOTAL_BATCH_SIZE})."
        )
    if (
        int(config.hyperparams.local_n_envs) != LOCAL_DEBUG_N_ENVS
        or int(config.hyperparams.local_n_steps) != LOCAL_DEBUG_N_STEPS
    ):
        raise ValueError(
            "PPOHyperparameterConfig.local_n_envs/local_n_steps drifted from the "
            f"locked local-debug rollout shape "
            f"({LOCAL_DEBUG_N_ENVS} x {LOCAL_DEBUG_N_STEPS}); got "
            f"({config.hyperparams.local_n_envs} x "
            f"{config.hyperparams.local_n_steps})."
        )
    if (
        int(config.hyperparams.local_n_envs)
        * int(config.hyperparams.local_n_steps)
        != int(config.hyperparams.rollout_total_batch_size)
    ):
        raise ValueError(
            "Rollout invariant violated: local_n_envs * local_n_steps != "
            f"rollout_total_batch_size ({config.hyperparams.rollout_total_batch_size})."
        )


def _maybe_wrap_with_monitor(
    thunk: Callable[[], Any],
    *,
    split: str,
    rank: int,
    log_dir: Optional[Path],
    use_monitor: bool,
) -> Callable[[], Any]:
    """Optionally wrap ``thunk`` with SB3 ``Monitor`` writing a per-rank CSV.

    Monitor lives **inside** the thunk closure so each in-process env owns
    its own log file (no shared writers, even though DummyVecEnv runs in a
    single process). When ``log_dir`` is ``None`` the Monitor wrapper is
    still applied (with ``filename=None``) so that ``ep_rew_mean`` / 
    ``ep_len_mean`` are tracked in memory; pass ``use_monitor=False`` to
    skip the wrapper entirely.
    """
    if not use_monitor:
        return thunk

    Monitor = _import_monitor()
    if log_dir is not None:
        # SB3's ResultsWriter only keeps the filename verbatim when it ends
        # with ``Monitor.EXT == "monitor.csv"``; otherwise it appends the
        # suffix and we'd end up with ``...csv.monitor.csv``.
        monitor_filename = str(
            log_dir / f"monitor_{split}_rank{rank:03d}.monitor.csv"
        )
    else:
        monitor_filename = None

    def _monitored_thunk() -> Any:
        env = thunk()
        return Monitor(env, filename=monitor_filename)

    return _monitored_thunk


def build_local_dummy_vec_env(
    config: PPOConfig,
    split: str = "train",
    *,
    log_dir: Optional[Union[str, Path]] = None,
    use_monitor: bool = True,
    use_action_logging: Optional[bool] = None,
    use_frame_stack: Optional[bool] = None,
    env_fn_factory: Optional[Callable[..., Callable[[], Any]]] = None,
) -> Any:
    """Build a 2-env :class:`DummyVecEnv` for local PPO debugging.

    Parameters
    ----------
    config
        Validated :class:`PPOConfig`. Must be in ``run_mode='local_debug'``;
        the function calls :func:`validate_ppo_config` and then enforces the
        local rollout invariants (``n_envs=2``, ``n_steps=12288``).
    split
        One of ``"train" / "validation" / "test"``; forwarded to
        :func:`src.rl.env_factory.make_env`.
    log_dir
        Optional experiment log directory. Per-rank ``Monitor`` CSVs land
        here as ``monitor_<split>_rank<NNN>.csv``; per-rank action logs go
        under ``<log_dir>/<action_log_subdir>`` (Step 3).
    use_monitor
        When ``True`` (default), each in-process env is wrapped with SB3's
        ``Monitor`` so SB3's training loop sees ``rollout/ep_rew_mean`` /
        ``rollout/ep_len_mean``. The Monitor wrapper is applied inside each
        thunk (one CSV per rank).
    use_action_logging, use_frame_stack
        Optional overrides forwarded to
        :func:`src.rl.env_factory.make_env`. Default to the values on
        ``config.logging`` / ``config.observation``.
    env_fn_factory
        Optional injection point for tests so a dummy thunk factory can be
        used in place of :func:`make_env`. The callable must accept the
        same kwargs as :func:`make_env` and return a ``Callable[[], gym.Env]``.

    Returns
    -------
    DummyVecEnv
        An SB3 ``DummyVecEnv`` whose ``observation_space.shape == (672,)``
        and ``action_space.shape == (2,)``. ``vec_env.reset()`` yields a
        ``(2, 672)`` batched observation; ``step(actions)`` accepts a
        ``(2, 2)`` action batch.
    """
    validate_ppo_config(config)
    _enforce_local_debug_invariants(config)

    DummyVecEnv = _import_dummy_vec_env()
    factory = env_fn_factory if env_fn_factory is not None else make_env

    out_log_dir = _resolve_log_dir(log_dir)
    base_seed = int(config._effective_seed())

    thunks: List[Callable[[], Any]] = []
    for rank in range(LOCAL_DEBUG_N_ENVS):
        thunk = factory(
            config,
            split=split,
            rank=rank,
            n_envs=LOCAL_DEBUG_N_ENVS,
            seed=base_seed,
            use_frame_stack=use_frame_stack,
            use_action_logging=use_action_logging,
            log_dir=out_log_dir,
        )
        thunk = _maybe_wrap_with_monitor(
            thunk,
            split=split,
            rank=rank,
            log_dir=out_log_dir,
            use_monitor=use_monitor,
        )
        thunks.append(thunk)

    vec_env = DummyVecEnv(thunks)
    logger.info(
        "rl.vec_env: built local DummyVecEnv split=%s n_envs=%d n_steps=%d "
        "obs_shape=%s action_shape=%s log_dir=%s monitor=%s",
        split,
        LOCAL_DEBUG_N_ENVS,
        LOCAL_DEBUG_N_STEPS,
        tuple(vec_env.observation_space.shape or ()),
        tuple(vec_env.action_space.shape or ()),
        out_log_dir,
        use_monitor,
    )
    return vec_env


# -----------------------------------------------------------------------------
# Lightweight manual smoke-check (NOT a training entrypoint)
# -----------------------------------------------------------------------------


def debug_check_local_dummy_vec_env(
    config: PPOConfig,
    split: str = "train",
    *,
    env_fn_factory: Optional[Callable[..., Callable[[], Any]]] = None,
    use_monitor: bool = False,
    log_dir: Optional[Union[str, Path]] = None,
) -> dict:
    """One-shot reset/step/close smoke check for the local DummyVecEnv.

    Builds the vec env, calls ``reset`` once, takes a single ``step`` with
    actions sampled from the vec-env action space, and closes the env.
    Returns a small summary dict with the observed shapes and reward/dones.

    This helper performs **no training** and **no full episode rollouts**;
    it exists for manual sanity checks during development.
    """
    import numpy as np

    vec_env = build_local_dummy_vec_env(
        config,
        split=split,
        log_dir=log_dir,
        use_monitor=use_monitor,
        env_fn_factory=env_fn_factory,
    )
    try:
        obs = vec_env.reset()
        if hasattr(obs, "shape"):
            obs_shape = tuple(obs.shape)
        else:  # pragma: no cover - dict-obs envs not used here
            obs_shape = (None,)
        action_low = np.asarray(vec_env.action_space.low, dtype=np.float32)
        action_high = np.asarray(vec_env.action_space.high, dtype=np.float32)
        midpoint = 0.5 * (action_low + action_high)
        actions = np.tile(midpoint, (LOCAL_DEBUG_N_ENVS, 1))

        next_obs, rewards, dones, infos = vec_env.step(actions)

        return {
            "obs_shape": obs_shape,
            "next_obs_shape": tuple(next_obs.shape),
            "rewards_shape": tuple(np.asarray(rewards).shape),
            "dones_shape": tuple(np.asarray(dones).shape),
            "num_infos": len(infos),
            "n_envs": vec_env.num_envs,
            "obs_space_shape": tuple(vec_env.observation_space.shape or ()),
            "action_space_shape": tuple(vec_env.action_space.shape or ()),
        }
    finally:
        vec_env.close()


# -----------------------------------------------------------------------------
# Step 8: cloud SubprocVecEnv -- adaptive vCPU detection + n_envs picker
# -----------------------------------------------------------------------------


_CLOUD_RUN_MODES: Tuple[str, ...] = (
    "cloud_smoke",
    "cloud_final",
    "cloud_final_1m",
    "cloud_final_3m",
    "cloud_final_1_5m",
)


@dataclass(frozen=True)
class CloudVecEnvPlan:
    """Resolved cloud vectorization plan (no envs constructed yet).

    Returned by :func:`resolve_cloud_vectorization_plan` so callers (and
    tests) can inspect the chosen ``n_envs`` / ``n_steps`` without paying
    the SubprocVecEnv startup cost.
    """

    available_cpus: int
    usable_workers: int
    n_envs: int
    n_steps: int
    candidates: Tuple[int, ...]
    manual_override: bool
    rollout_total_batch_size: int
    subproc_start_method: str

    def as_dict(self) -> dict:
        return {
            "available_cpus": int(self.available_cpus),
            "usable_workers": int(self.usable_workers),
            "n_envs": int(self.n_envs),
            "n_steps": int(self.n_steps),
            "candidates": list(self.candidates),
            "manual_override": bool(self.manual_override),
            "rollout_total_batch_size": int(self.rollout_total_batch_size),
            "subproc_start_method": str(self.subproc_start_method),
        }


def detect_available_cpus() -> int:
    """Return CPUs available to *this* process.

    Prefers :func:`os.sched_getaffinity` (honours containers / cgroup
    pinning on Linux / Colab) and falls back to :func:`os.cpu_count`.
    Always returns at least ``1`` so downstream arithmetic is safe.
    """
    try:
        affinity = os.sched_getaffinity(0)  # type: ignore[attr-defined]
        count = len(affinity) if affinity else (os.cpu_count() or 1)
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    cpus = max(1, int(count))
    logger.info("rl.vec_env: detected available CPUs = %d", cpus)
    return cpus


def _largest_valid_n_envs(
    candidates: Sequence[int],
    *,
    usable_workers: int,
    total_batch_size: int,
) -> int:
    """Pick the largest candidate that fits the worker budget *and* divides the rollout."""
    valid = [
        int(c)
        for c in candidates
        if int(c) > 0
        and int(c) <= int(usable_workers)
        and int(total_batch_size) % int(c) == 0
    ]
    if not valid:
        raise ValueError(
            "No candidate n_envs in "
            f"{tuple(candidates)} satisfies n_envs<=usable_workers="
            f"{int(usable_workers)} and "
            f"{int(total_batch_size)} % n_envs == 0. Adjust "
            "PPOCloudVecEnvConfig.cloud_n_env_candidates or pass a manual "
            "n_envs override that divides the rollout total batch size."
        )
    return max(valid)


def choose_cloud_n_envs(
    config: PPOConfig,
    *,
    available_cpus: Optional[int] = None,
) -> CloudVecEnvPlan:
    """Resolve the cloud ``(n_envs, n_steps)`` rollout shape.

    Logic
    -----
    1. Detect ``available_cpus`` if not provided.
    2. ``usable_workers = max(1, available_cpus - reserve_cpus_for_main)``.
    3. If ``config.n_envs_override`` is set:
       - validate ``n_envs >= 1``.
       - validate ``n_envs <= usable_workers`` unless
         ``cloud_vec_env.allow_oversubscription`` is ``True``.
       - validate ``rollout_total_batch_size % n_envs == 0``.
    4. Else pick the largest entry of
       ``cloud_vec_env.cloud_n_env_candidates`` that satisfies
       ``candidate <= usable_workers`` and divides the rollout.
    5. Compute ``n_steps = rollout_total_batch_size // n_envs`` and check
       ``n_envs * n_steps == rollout_total_batch_size``.

    Returns
    -------
    CloudVecEnvPlan
        Captures the inputs and the final ``(n_envs, n_steps)`` choice.
    """
    if config.run_mode not in _CLOUD_RUN_MODES:
        raise ValueError(
            "choose_cloud_n_envs is only valid for cloud run modes "
            f"{_CLOUD_RUN_MODES}; got run_mode={config.run_mode!r}."
        )

    cv = config.cloud_vec_env
    total = int(config.hyperparams.rollout_total_batch_size)
    cpus = int(available_cpus) if available_cpus is not None else detect_available_cpus()
    if cpus <= 0:
        raise ValueError(f"available_cpus must be positive; got {cpus}.")

    reserve = int(cv.reserve_cpus_for_main)
    usable_workers = max(1, cpus - reserve)
    logger.info(
        "rl.vec_env: usable worker CPUs after reserving %d for main = %d",
        reserve,
        usable_workers,
    )

    manual_override = config.n_envs_override is not None
    if manual_override:
        n_envs = int(config.n_envs_override)
        if n_envs <= 0:
            raise ValueError(
                f"Manual n_envs override must be >= 1; got {n_envs}."
            )
        if total % n_envs != 0:
            raise ValueError(
                f"Manual n_envs override {n_envs} does not divide "
                f"rollout_total_batch_size={total}; choose a divisor (use "
                "src.rl.ppo_config.nearest_valid_n_envs)."
            )
        if n_envs > usable_workers and not cv.allow_oversubscription:
            raise ValueError(
                f"Manual n_envs override {n_envs} exceeds usable_workers="
                f"{usable_workers}; set "
                "PPOCloudVecEnvConfig.allow_oversubscription=True to permit "
                "oversubscribing the available vCPUs."
            )
        logger.info(
            "rl.vec_env: using manual cloud n_envs override = %d",
            n_envs,
        )
    else:
        n_envs = _largest_valid_n_envs(
            cv.cloud_n_env_candidates,
            usable_workers=usable_workers,
            total_batch_size=total,
        )
        logger.info(
            "rl.vec_env: chose cloud n_envs = %d from candidates %s "
            "(usable_workers=%d, rollout_total_batch_size=%d)",
            n_envs,
            tuple(cv.cloud_n_env_candidates),
            usable_workers,
            total,
        )

    n_steps = total // int(n_envs)
    if int(n_envs) * int(n_steps) != total:
        raise RuntimeError(
            "Rollout invariant violated after resolution: "
            f"n_envs={n_envs} * n_steps={n_steps} != rollout_total_batch_size="
            f"{total}."
        )
    if total % int(config.hyperparams.batch_size) != 0:
        raise RuntimeError(
            "rollout_total_batch_size must be divisible by batch_size; got "
            f"{total} % {int(config.hyperparams.batch_size)} != 0."
        )

    plan = CloudVecEnvPlan(
        available_cpus=int(cpus),
        usable_workers=int(usable_workers),
        n_envs=int(n_envs),
        n_steps=int(n_steps),
        candidates=tuple(cv.cloud_n_env_candidates),
        manual_override=bool(manual_override),
        rollout_total_batch_size=int(total),
        subproc_start_method=str(cv.subproc_start_method),
    )
    logger.info(
        "rl.vec_env: cloud rollout plan -> %s",
        plan.as_dict(),
    )
    return plan


def resolve_cloud_vectorization_plan(
    config: PPOConfig,
    *,
    available_cpus: Optional[int] = None,
) -> CloudVecEnvPlan:
    """Public alias of :func:`choose_cloud_n_envs` (used by future runners)."""
    return choose_cloud_n_envs(config, available_cpus=available_cpus)


# -----------------------------------------------------------------------------
# Step 8: cloud SubprocVecEnv builder
# -----------------------------------------------------------------------------


def _resolve_subproc_start_method(requested: str) -> str:
    """Pick a multiprocessing start method that's actually available here.

    On Windows ``forkserver`` and ``fork`` are unavailable; SB3 falls back
    to ``spawn``. We surface the substitution loudly so the user is never
    silently switched between methods.
    """
    try:
        import multiprocessing as mp

        available = set(mp.get_all_start_methods())
    except Exception:  # pragma: no cover - extremely defensive
        available = {"spawn"}
    if requested in available:
        return requested
    fallback = "spawn" if "spawn" in available else next(iter(available))
    warnings.warn(
        f"subproc_start_method={requested!r} is not available on this "
        f"platform (have {sorted(available)}); using {fallback!r} instead. "
        "Set PPOCloudVecEnvConfig.subproc_start_method explicitly to silence.",
        stacklevel=2,
    )
    logger.warning(
        "rl.vec_env: subproc_start_method=%r unavailable; using %r",
        requested,
        fallback,
    )
    return fallback


def _resolve_required_split_paths(config: PPOConfig, split: str) -> dict:
    """Return absolute dataset paths for ``split`` and raise if any are missing.

    Each subprocess calls ``make_env`` again, but resolving paths up-front
    in the parent process (a) catches FileNotFoundError early, before any
    subprocess is spawned, and (b) gives a single audit log line for the
    cloud run.
    """
    from src.rl.env_factory import _SPLIT_PATH_ATTRS  # type: ignore[attr-defined]

    if split not in _SPLIT_PATH_ATTRS:
        raise ValueError(
            f"split must be one of {tuple(_SPLIT_PATH_ATTRS)}; got {split!r}."
        )
    pair_attr, patients_attr, meal_days_attr = _SPLIT_PATH_ATTRS[split]
    out: dict = {}
    for label, attr in (
        ("pair", pair_attr),
        ("patients", patients_attr),
        ("meal_days", meal_days_attr),
    ):
        p = Path(getattr(config.paths, attr)).resolve()
        if not p.is_file():
            raise FileNotFoundError(
                f"Cloud SubprocVecEnv pre-flight: {label} file not found at "
                f"{p} (split={split!r}). Generate the dataset with "
                "`python -m src.data.generate_datasets --output-dir "
                f"{p.parent}` and retry."
            )
        out[label] = p
    project_root = Path(config.paths.project_root).resolve()
    out["project_root"] = project_root
    out["experiment_output_root"] = (
        Path(config.paths.experiment_output_root).resolve()
    )
    return out


def _safe_close_vec_env(vec_env: Any) -> None:
    """Best-effort close to release subprocess resources on error paths."""
    if vec_env is None:
        return
    try:
        vec_env.close()
    except Exception:  # pragma: no cover - defensive
        logger.warning(
            "rl.vec_env: error while closing partially-built vec env",
            exc_info=True,
        )


def build_cloud_subproc_vec_env(
    config: PPOConfig,
    split: str = "train",
    *,
    log_dir: Optional[Union[str, Path]] = None,
    use_monitor: bool = True,
    use_action_logging: Optional[bool] = None,
    use_frame_stack: Optional[bool] = None,
    available_cpus: Optional[int] = None,
    env_fn_factory: Optional[Callable[..., Callable[[], Any]]] = None,
    skip_dataset_preflight: bool = False,
) -> Tuple[Any, CloudVecEnvPlan]:
    """Build a cloud :class:`SubprocVecEnv` with adaptive ``n_envs``.

    Parameters
    ----------
    config
        PPO config in cloud run mode (``cloud_smoke`` or ``cloud_final``).
    split
        ``"train"``/``"validation"``/``"test"`` -- forwarded to
        :func:`src.rl.env_factory.make_env`.
    log_dir
        Optional experiment log directory. Per-rank ``Monitor`` /
        action-log CSVs land here.
    use_monitor
        Wrap each subprocess env with SB3 ``Monitor`` so ``rollout/ep_*``
        metrics are tracked. One CSV per rank (no shared writer).
    use_action_logging, use_frame_stack
        Forwarded to :func:`make_env`; defaults come from ``config``.
    available_cpus
        Optional injection point for tests. If ``None``, detected via
        :func:`detect_available_cpus`.
    env_fn_factory
        Optional injection point for tests. Must match :func:`make_env`'s
        signature; receives ``(config, split, rank, n_envs, seed, ...)``
        and returns a no-arg env thunk.
    skip_dataset_preflight
        When ``True``, do not check that the split's dataset files exist
        in the parent process. Tests that inject ``env_fn_factory`` use
        this to avoid requiring real generated artefacts.

    Returns
    -------
    (vec_env, plan)
        SB3 ``SubprocVecEnv`` plus the resolved :class:`CloudVecEnvPlan`.
        On ``cloud_smoke`` with
        ``cloud_vec_env.allow_cloud_dummy_fallback=True``, may return a
        :class:`DummyVecEnv` after a loud warning.
    """
    validate_ppo_config(config)
    if config.run_mode not in _CLOUD_RUN_MODES:
        raise ValueError(
            "build_cloud_subproc_vec_env only supports cloud run modes "
            f"{_CLOUD_RUN_MODES}; got run_mode={config.run_mode!r}. Use "
            "build_local_dummy_vec_env for local_debug."
        )

    plan = choose_cloud_n_envs(config, available_cpus=available_cpus)
    if not skip_dataset_preflight and env_fn_factory is None:
        paths = _resolve_required_split_paths(config, split)
        logger.info(
            "rl.vec_env: cloud SubprocVecEnv preflight paths = %s",
            {k: str(v) for k, v in paths.items()},
        )

    SubprocVecEnv = _import_subproc_vec_env()
    factory = env_fn_factory if env_fn_factory is not None else make_env
    out_log_dir = _resolve_log_dir(log_dir)
    base_seed = int(config._effective_seed())
    start_method = _resolve_subproc_start_method(plan.subproc_start_method)

    thunks: List[Callable[[], Any]] = []
    for rank in range(plan.n_envs):
        thunk = factory(
            config,
            split=split,
            rank=rank,
            n_envs=plan.n_envs,
            seed=base_seed,
            use_frame_stack=use_frame_stack,
            use_action_logging=use_action_logging,
            log_dir=out_log_dir,
        )
        thunk = _maybe_wrap_with_monitor(
            thunk,
            split=split,
            rank=rank,
            log_dir=out_log_dir,
            use_monitor=use_monitor,
        )
        thunks.append(thunk)

    try:
        vec_env = SubprocVecEnv(thunks, start_method=start_method)
    except Exception as exc:
        logger.error(
            "rl.vec_env: SubprocVecEnv construction failed (run_mode=%s, "
            "n_envs=%d, start_method=%s): %s",
            config.run_mode,
            plan.n_envs,
            start_method,
            exc,
        )
        if (
            config.run_mode == "cloud_smoke"
            and bool(config.cloud_vec_env.allow_cloud_dummy_fallback)
        ):
            warnings.warn(
                "WARNING: SubprocVecEnv failed. Falling back to DummyVecEnv. "
                "WARNING: This is not true parallel cloud training. "
                "WARNING: Do not treat this as the final cloud parallel run.",
                stacklevel=2,
            )
            logger.warning(
                "rl.vec_env: cloud_smoke fallback to DummyVecEnv enabled "
                "(allow_cloud_dummy_fallback=True). NOT real parallel cloud."
            )
            DummyVecEnv = _import_dummy_vec_env()
            vec_env = DummyVecEnv(thunks)
        else:
            raise RuntimeError(
                "Cloud SubprocVecEnv construction failed for run_mode="
                f"{config.run_mode!r}; refusing to silently fall back to "
                "DummyVecEnv. Inspect the subprocess error above; common "
                "causes: pickling errors (lambdas / notebook-defined "
                "objects), missing dataset files in child cwd, "
                "incompatible start_method on this platform."
            ) from exc

    logger.info(
        "rl.vec_env: built cloud %s split=%s n_envs=%d n_steps=%d "
        "obs_shape=%s action_shape=%s log_dir=%s monitor=%s start_method=%s",
        type(vec_env).__name__,
        split,
        plan.n_envs,
        plan.n_steps,
        tuple(vec_env.observation_space.shape or ()),
        tuple(vec_env.action_space.shape or ()),
        out_log_dir,
        use_monitor,
        start_method,
    )
    return vec_env, plan


# -----------------------------------------------------------------------------
# Step 8: cloud manual smoke check (NOT a training entrypoint)
# -----------------------------------------------------------------------------


def debug_check_cloud_subproc_vec_env(
    config: PPOConfig,
    split: str = "train",
    *,
    log_dir: Optional[Union[str, Path]] = None,
    use_monitor: bool = False,
    available_cpus: Optional[int] = None,
    env_fn_factory: Optional[Callable[..., Callable[[], Any]]] = None,
    skip_dataset_preflight: bool = False,
) -> dict:
    """One-shot reset/step/close check for the cloud SubprocVecEnv.

    Builds the cloud vec env, calls ``reset`` once, takes a single
    ``step`` with the action-space midpoint, closes the env, and returns
    a small summary dict including the resolved
    :class:`CloudVecEnvPlan`.

    No PPO training, no full episode rollouts.
    """
    import numpy as np

    vec_env, plan = build_cloud_subproc_vec_env(
        config,
        split=split,
        log_dir=log_dir,
        use_monitor=use_monitor,
        available_cpus=available_cpus,
        env_fn_factory=env_fn_factory,
        skip_dataset_preflight=skip_dataset_preflight,
    )
    try:
        obs = vec_env.reset()
        obs_arr = np.asarray(obs)
        action_low = np.asarray(vec_env.action_space.low, dtype=np.float32)
        action_high = np.asarray(vec_env.action_space.high, dtype=np.float32)
        midpoint = 0.5 * (action_low + action_high)
        actions = np.tile(midpoint, (plan.n_envs, 1))

        next_obs, rewards, dones, infos = vec_env.step(actions)

        return {
            "plan": plan.as_dict(),
            "obs_shape": tuple(obs_arr.shape),
            "next_obs_shape": tuple(np.asarray(next_obs).shape),
            "rewards_shape": tuple(np.asarray(rewards).shape),
            "dones_shape": tuple(np.asarray(dones).shape),
            "num_infos": len(infos),
            "n_envs": vec_env.num_envs,
            "obs_space_shape": tuple(vec_env.observation_space.shape or ()),
            "action_space_shape": tuple(vec_env.action_space.shape or ()),
            "vec_env_type": type(vec_env).__name__,
        }
    finally:
        _safe_close_vec_env(vec_env)
