"""Ablation A7 helper: drop IOB (insulin-on-board) from the policy-facing observation.

The underlying environment still computes IOB internally for physiology, reward,
and shielding; this wrapper removes only the scalar IOB channel from what the PPO
policy sees — zero-based dimension **2** in the canonical **14-D** vector — so
policy observations become **13-D**::

    concat(obs[0:2], obs[3:14])

Sits after rollout diagnostics/logging and before :class:`FlatFrameStackWrapper`.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "gymnasium is required by a7_drop_iob_observation_wrapper.py"
    ) from exc


__all__ = ["A7DropIOBObservationWrapper"]

_EXPECTED_IN_DIM: int = 14
"""Canonical Hovorka env observation size before ablation."""
_OUT_DIM: int = 13


class A7DropIOBObservationWrapper(gym.Wrapper):
    """Map 14-D observations to 13-D by removing IOB index 2 from policy view."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        sp = env.observation_space
        if not isinstance(sp, spaces.Box):
            raise TypeError(
                "A7 observation wrapper expects a Box observation_space, "
                f"got {type(sp).__name__}."
            )
        shape = tuple(sp.shape or ())
        if len(shape) != 1 or int(shape[0]) != _EXPECTED_IN_DIM:
            raise ValueError(
                f"A7 expects a 1-D Box of dim {_EXPECTED_IN_DIM}; got shape {shape}."
            )

        low_flat = np.asarray(sp.low, dtype=np.float64).reshape(-1)
        high_flat = np.asarray(sp.high, dtype=np.float64).reshape(-1)
        if (
            low_flat.shape[0] != _EXPECTED_IN_DIM
            or high_flat.shape[0] != _EXPECTED_IN_DIM
        ):
            raise ValueError(
                "A7: expected bound vectors of length "
                f"{_EXPECTED_IN_DIM}; got low={low_flat.shape} high={high_flat.shape}."
            )

        low_out = np.asarray(
            np.concatenate([low_flat[:2], low_flat[3:14]]),
            dtype=np.float32,
        )
        high_out = np.asarray(
            np.concatenate([high_flat[:2], high_flat[3:14]]),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=low_out,
            high=high_out,
            shape=(_OUT_DIM,),
            dtype=np.float32,
        )

    def _project(self, obs: Any) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        if arr.shape[0] != _EXPECTED_IN_DIM:
            raise ValueError(
                f"A7: expected observation dim {_EXPECTED_IN_DIM}, got {arr.shape[0]}."
            )
        return np.concatenate([arr[:2], arr[3:14]], dtype=np.float32)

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
