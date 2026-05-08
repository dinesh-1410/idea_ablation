"""Step 7: local vectorized environment construction (SB3 ``DummyVecEnv``).

This module builds the **local debug** PPO rollout environment: two
in-process Gymnasium envs wrapped in
:class:`stable_baselines3.common.vec_env.DummyVecEnv`. It deliberately does
not implement the cloud ``SubprocVecEnv`` path or any training/eval
scaffolding -- those land in later steps.

Local rollout invariants enforced here::

    run_mode = "local_debug"
    vec_env_type = "DummyVecEnv"
    n_envs = 2
    n_steps = 12288
    n_envs * n_steps = 24576

Wrapper order inside each thunk::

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
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, List, Optional, Union

from src.rl.env_factory import make_env
from src.rl.ppo_config import (
    PPOConfig,
    ROLLOUT_TOTAL_BATCH_SIZE,
    validate_ppo_config,
)

__all__ = [
    "LOCAL_DEBUG_N_ENVS",
    "LOCAL_DEBUG_N_STEPS",
    "build_local_dummy_vec_env",
    "debug_check_local_dummy_vec_env",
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
