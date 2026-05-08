"""Step 2: flat frame-stacking wrapper for the PPO controller.

The base :class:`src.envs.hovorka_env.HovorkaGymEnv` emits a 14-D observation
each step. PPO is configured to see ``frame_stack_length × base_obs_dim`` past
frames (default ``48 × 14 = 672``) flattened into a single 1-D vector, so the
policy is history-aware without recurrence (``48 × 5 min = 4 h`` of context).

The wrapper here is intentionally simple and local to a *single* env: it wraps
each Gymnasium env *before* it is passed into SB3's ``DummyVecEnv`` /
``SubprocVecEnv``. We do **not** rely on ``stable_baselines3.common.vec_env.\
VecFrameStack`` -- doing it here keeps local debug, cloud, validation, and final
evaluation behaviour identical and easier to reason about.

This module does NOT implement:
    * PPO model creation,
    * action/safety logging wrappers,
    * vectorized env construction,
    * checkpointing / validation / final eval,
    * emergency-stop callbacks (numerical sanity checks here just raise loudly).
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - guarded so import errors are loud
    raise ImportError(
        "gymnasium is required by src.rl.frame_stack. "
        "Install via `pip install gymnasium`."
    ) from exc

from src.rl.ppo_config import PPOConfig

__all__ = [
    "DEFAULT_FRAME_STACK_SIZE",
    "FlatFrameStackWrapper",
    "wrap_with_frame_stack",
]

DEFAULT_FRAME_STACK_SIZE: int = 48
"""Default ``stack_size`` (matches :class:`src.rl.ppo_config.PPOObservationConfig`)."""

logger = logging.getLogger(__name__)


def _validate_base_obs_space(
    obs_space: spaces.Space, *, expected_base_dim: Optional[int] = None
) -> int:
    """Return ``base_obs_dim``; raise a clear ``ValueError`` if the space is wrong."""
    if not isinstance(obs_space, spaces.Box):
        raise ValueError(
            "FlatFrameStackWrapper requires a gym.spaces.Box base observation_space, "
            f"got {type(obs_space).__name__}."
        )
    shape = tuple(obs_space.shape or ())
    if len(shape) != 1:
        raise ValueError(
            "FlatFrameStackWrapper requires a 1-D base observation_space, "
            f"got shape {shape}."
        )
    base_dim = int(shape[0])
    if expected_base_dim is not None and base_dim != int(expected_base_dim):
        raise ValueError(
            f"FlatFrameStackWrapper: base observation_space shape {shape} "
            f"does not match expected base_obs_dim={expected_base_dim}."
        )
    return base_dim


def _check_finite_observation(arr: np.ndarray, *, label: str) -> None:
    if np.isnan(arr).any():
        raise ValueError(
            f"FlatFrameStackWrapper: {label} observation contains NaN; refusing "
            "to propagate. The PPO emergency-stop callback (Step >=8) will catch "
            "this in training; for now the failure is raised loudly."
        )
    if np.isinf(arr).any():
        raise ValueError(
            f"FlatFrameStackWrapper: {label} observation contains Inf; refusing "
            "to propagate."
        )


class FlatFrameStackWrapper(gym.Wrapper):
    """Stack the last ``stack_size`` 1-D observations into a single flat vector.

    Layout (oldest first, newest last) ::

        [frame_0, frame_1, ..., frame_{stack_size - 1}]

    where each ``frame_i`` is a ``base_obs_dim`` 1-D vector. The resulting
    observation is a ``np.float32`` array of shape
    ``(stack_size * base_obs_dim,)`` (default ``(672,)``).

    Reset behaviour
    ---------------
    The frame buffer is fully cleared on ``reset`` and then **filled with the
    initial 14-D observation repeated ``stack_size`` times**, so PPO never sees
    an artificial zero-prefix at the start of a patient-day. (This matches the
    project's stated convention; pass ``zero_initialised=True`` only if you
    want to override that for diagnostic comparisons.)

    Episode-boundary behaviour
    --------------------------
    Each ``reset`` clears the buffer; history *cannot* leak across patient-days.

    Reward, ``terminated``, ``truncated``, the action, the safety shield, and
    the underlying env's ``info`` dict are passed through unchanged.

    Numerical safety
    ----------------
    Both the base observation and the stacked observation are checked for NaN
    / Inf and a clear :class:`ValueError` is raised on failure. Heavier
    emergency-stop logic lives in a later step.
    """

    def __init__(
        self,
        env: gym.Env,
        stack_size: int = DEFAULT_FRAME_STACK_SIZE,
        *,
        expected_base_dim: Optional[int] = None,
        zero_initialised: bool = False,
        check_finite: bool = True,
    ) -> None:
        if int(stack_size) <= 0:
            raise ValueError(f"stack_size must be positive, got {stack_size}")

        base_dim = _validate_base_obs_space(
            env.observation_space, expected_base_dim=expected_base_dim
        )

        super().__init__(env)
        self._stack_size: int = int(stack_size)
        self._base_obs_dim: int = base_dim
        self._stacked_obs_dim: int = self._stack_size * self._base_obs_dim
        self._zero_initialised: bool = bool(zero_initialised)
        self._check_finite: bool = bool(check_finite)

        base_box = env.observation_space  # checked to be Box above
        base_low = np.asarray(base_box.low, dtype=np.float32).reshape(-1)
        base_high = np.asarray(base_box.high, dtype=np.float32).reshape(-1)
        stacked_low = np.tile(base_low, self._stack_size).astype(np.float32, copy=False)
        stacked_high = np.tile(base_high, self._stack_size).astype(np.float32, copy=False)
        self.observation_space = spaces.Box(
            low=stacked_low,
            high=stacked_high,
            shape=(self._stacked_obs_dim,),
            dtype=np.float32,
        )
        # ``action_space`` is intentionally inherited from the wrapped env via
        # :class:`gym.Wrapper`; PPO sees the same 2-D continuous action.

        self._frames: Deque[np.ndarray] = deque(maxlen=self._stack_size)

    # ---- properties --------------------------------------------------------

    @property
    def stack_size(self) -> int:
        return self._stack_size

    @property
    def base_obs_dim(self) -> int:
        return self._base_obs_dim

    @property
    def stacked_obs_dim(self) -> int:
        return self._stacked_obs_dim

    # ---- internal helpers --------------------------------------------------

    def _coerce_frame(self, obs: Any) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        if arr.shape != (self._base_obs_dim,):
            raise ValueError(
                "FlatFrameStackWrapper: base env returned observation of shape "
                f"{arr.shape}, expected ({self._base_obs_dim},)."
            )
        if self._check_finite:
            _check_finite_observation(arr, label="base")
        return arr

    def _flatten_buffer(self) -> np.ndarray:
        if len(self._frames) != self._stack_size:
            raise RuntimeError(
                "FlatFrameStackWrapper: internal frame buffer not full "
                f"({len(self._frames)}/{self._stack_size}); did you forget to call reset()?"
            )
        out = np.concatenate(list(self._frames), axis=0).astype(
            np.float32, copy=False
        )
        if out.shape != (self._stacked_obs_dim,):
            raise RuntimeError(
                "FlatFrameStackWrapper: stacked observation shape mismatch "
                f"(got {out.shape}, expected ({self._stacked_obs_dim},))."
            )
        if self._check_finite:
            _check_finite_observation(out, label="stacked")
        return out

    def _fill_initial_buffer(self, initial_frame: np.ndarray) -> None:
        self._frames.clear()
        if self._zero_initialised:
            zero = np.zeros((self._base_obs_dim,), dtype=np.float32)
            for _ in range(self._stack_size - 1):
                self._frames.append(zero.copy())
            self._frames.append(initial_frame.copy())
        else:
            for _ in range(self._stack_size):
                self._frames.append(initial_frame.copy())

    # ---- Gymnasium API -----------------------------------------------------

    def reset(  # type: ignore[override]
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        frame = self._coerce_frame(obs)
        self._fill_initial_buffer(frame)
        stacked = self._flatten_buffer()
        return stacked, info

    def step(  # type: ignore[override]
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        frame = self._coerce_frame(obs)
        # ``deque(maxlen=...)`` automatically discards the oldest frame so the
        # buffer holds exactly ``stack_size`` entries with the newest at the end.
        self._frames.append(frame)
        stacked = self._flatten_buffer()
        return stacked, reward, terminated, truncated, info


def wrap_with_frame_stack(env: gym.Env, config: PPOConfig) -> FlatFrameStackWrapper:
    """Apply :class:`FlatFrameStackWrapper` using values from ``config``.

    Reads:

    - ``config.observation.frame_stack_length`` (default 48),
    - ``config.observation.base_obs_dim`` (default 14),
    - ``config.observation.stacked_obs_dim`` (default 672, validated).
    """
    obs_cfg = config.observation
    expected_stacked = int(obs_cfg.frame_stack_length) * int(obs_cfg.base_obs_dim)
    if int(obs_cfg.stacked_obs_dim) != expected_stacked:
        raise ValueError(
            "PPOObservationConfig is internally inconsistent: "
            f"stacked_obs_dim={obs_cfg.stacked_obs_dim} != "
            f"frame_stack_length * base_obs_dim = {expected_stacked}."
        )
    return FlatFrameStackWrapper(
        env,
        stack_size=int(obs_cfg.frame_stack_length),
        expected_base_dim=int(obs_cfg.base_obs_dim),
    )
