"""Tests for the observation / deferred-CGM boundary.

CGM/noise modelling is intentionally deferred to future work. The active
stack uses :class:`IdentityObservationLayer` so observed glucose equals
true simulator glucose.
"""
from __future__ import annotations

import numpy as np

from src.envs.cgm_sensor import IdentityObservationLayer, ObservationLayer
from src.envs.hovorka_env import HovorkaGymEnv


def test_identity_observation_layer_maps_equal() -> None:
    layer = IdentityObservationLayer()
    for g in (72.0, 110.0, 180.0, float("nan")):
        out = layer.observe_glucose_mgdl(g, t_min=0.0)
        if np.isnan(g):
            assert np.isnan(out)
        else:
            assert out == g


def test_identity_layer_reset_is_noop() -> None:
    layer = IdentityObservationLayer()
    layer.reset(seed=42)  # should not raise


class _OffsetObservationLayer(ObservationLayer):
    """Non-identity stub (+constant mg/dL) for wiring tests only."""

    def __init__(self, delta: float) -> None:
        self._delta = delta

    def observe_glucose_mgdl(self, true_glucose_mgdl: float, *, t_min: float) -> float:
        _ = t_min
        if not np.isfinite(true_glucose_mgdl):
            return true_glucose_mgdl
        return true_glucose_mgdl + self._delta


def test_env_info_observed_matches_true_with_identity() -> None:
    env = HovorkaGymEnv(conservative_basal_u_per_h=0.4)
    obs, info = env.reset(seed=0)
    assert np.isfinite(info["glucose_mgdl"])
    assert info["observed_glucose_mgdl"] == info["glucose_mgdl"]
    obs, _, _, _, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
    assert info["observed_glucose_mgdl"] == info["glucose_mgdl"]


def test_env_observation_layer_offsets_policy_obs() -> None:
    delta = 5.0
    env_off = HovorkaGymEnv(
        conservative_basal_u_per_h=0.4,
        observation_layer=_OffsetObservationLayer(delta),
    )
    env_id = HovorkaGymEnv(conservative_basal_u_per_h=0.4)
    o_id, _ = env_id.reset(seed=0)
    o_off, info_off = env_off.reset(seed=0)
    assert info_off["observed_glucose_mgdl"] == info_off["glucose_mgdl"] + delta
    assert o_off[0] != o_id[0]
