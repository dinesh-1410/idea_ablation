"""Ablation A4 helper: truncate policy observation vector (drop trailing features).

Keeps indices ``obs[0:k]`` and rebuilds ``Box`` bounds from the wrapped space.
Designed to sit **after** rollout diagnostics/logging and **before**
:class:`FlatFrameStackWrapper` so stacking sees the shortened per-step vector.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "gymnasium is required by a4_observation_slice_wrapper.py"
    ) from exc


__all__ = ["A4TruncateFirstNDimObservationWrapper"]


class A4TruncateFirstNDimObservationWrapper(gym.Wrapper):
    """Keep only the first ``keep_dims`` floats of each 1-D observation."""

    def __init__(self, env: gym.Env, *, keep_dims: int) -> None:
        super().__init__(env)
        sp = env.observation_space
        if not isinstance(sp, spaces.Box):
            raise TypeError(
                "A4 observation wrapper expects a Box observation_space, "
                f"got {type(sp).__name__}."
            )
        shape = tuple(sp.shape or ())
        if len(shape) != 1:
            raise ValueError(
                f"A4 observation wrapper expects a 1-D Box; got shape {shape}."
            )
        nd = int(shape[0])
        k = int(keep_dims)
        if k <= 0 or k > nd:
            raise ValueError(
                "keep_dims must satisfy 1 <= keep_dims <= base_dim; "
                f"got keep_dims={k}, observation dim={nd}."
            )

        dtype = getattr(sp, "dtype", np.float32) or np.float32
        self._slice_len = k
        self.observation_space = spaces.Box(
            low=np.asarray(sp.low.flat[:k], dtype=dtype),
            high=np.asarray(sp.high.flat[:k], dtype=dtype),
            shape=(k,),
            dtype=dtype,
        )

    def _project(self, obs: Any) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        out = np.asarray(arr[: self._slice_len], dtype=np.float32)
        if out.shape != (self._slice_len,):
            raise ValueError(
                f"truncated observation shape {out.shape} != ({self._slice_len},)."
            )
        return out

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Dict[str, Any] | None = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        return self._project(obs), info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, rew, terminated, truncated, info = self.env.step(action)
        return self._project(obs), rew, terminated, truncated, info
