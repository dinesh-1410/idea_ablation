"""Gymnasium env + vectorised env smoke tests (AC 7 & 8)."""
from __future__ import annotations

import numpy as np
import pytest

from src.envs.hovorka_env import HovorkaGymEnv
from src.envs.meals import MealEvent, MealSchedule
from src.utils.units import carbs_g_to_mmol
from src.envs.vector_env import (
    make_hovorka_env,
    make_vectorized_hovorka_env,
)


def test_gym_env_24h():
    """AC 7: env must support at least 288 steps (24 h at 5 min).

    Using a basal multiplier of ~1.0 -> ~0.38 U/h, near the fasting
    equilibrium for the nominal patient, keeps the basal-only
    trajectory inside the safety band for the full 24 h.
    """
    env = HovorkaGymEnv(
        conservative_basal_u_per_h=0.4,
        max_episode_steps=288,
    )
    obs, info = env.reset(seed=0)
    assert obs.shape == (14,)
    assert "observed_glucose_mgdl" in info
    assert info["observed_glucose_mgdl"] == info["glucose_mgdl"]

    n_completed = 0
    truncated = False
    terminated = False
    for _ in range(288):
        action = np.array([1.0, 0.0], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        n_completed += 1
        if terminated or truncated:
            break

    assert n_completed == 288, (
        f"Expected 288 steps, got {n_completed}, terminated={terminated}, "
        f"truncated={truncated}, info={info}"
    )
    assert truncated and not terminated, (
        f"Expected episode to truncate at 288 steps, "
        f"terminated={terminated}, truncated={truncated}"
    )
    trace = env.get_trace()
    assert trace["glucose_mgdl"].shape[0] >= 288


def test_gym_env_obs_finite():
    env = HovorkaGymEnv(
        conservative_basal_u_per_h=0.4,
    )
    obs, _ = env.reset(seed=42)
    assert np.all(np.isfinite(obs))
    for _ in range(20):
        obs, _, _, _, _ = env.step(np.array([1.0, 0.0], dtype=np.float32))
        assert np.all(np.isfinite(obs))


def test_gym_env_meal_through_options():
    meals = MealSchedule.from_iterable([
        MealEvent(time_min=60.0, DG_mmol_per_kg=carbs_g_to_mmol(60.0) / 70.0),
    ])
    env = HovorkaGymEnv(
        conservative_basal_u_per_h=0.4,
        meal_schedule=meals,
        max_episode_steps=96,
    )
    obs, info = env.reset(seed=0)
    g0 = info["glucose_mgdl"]
    g_peak = g0
    for _ in range(96):
        obs, _, terminated, truncated, info = env.step(
            np.array([1.0, 0.0], dtype=np.float32)
        )
        g_peak = max(g_peak, info["glucose_mgdl"])
        if terminated or truncated:
            break
    assert g_peak > g0 + 5.0, (
        f"Glucose did not rise after meal: peak={g_peak:.1f}, init={g0:.1f}"
    )


def test_make_hovorka_env_thunk_isolation():
    """Two thunks must produce independent envs (no shared state)."""
    thunk1 = make_hovorka_env(seed=1, conservative_basal_u_per_h=0.5)
    thunk2 = make_hovorka_env(seed=2, conservative_basal_u_per_h=0.5)
    env1 = thunk1()
    env2 = thunk2()
    assert env1 is not env2
    obs1, _ = env1.reset(seed=1)
    obs2, _ = env2.reset(seed=2)
    # Step env1 only and confirm env2 untouched.
    env1.step(np.array([1.5, 0.0], dtype=np.float32))
    trace1 = env1.get_trace()
    trace2 = env2.get_trace()
    assert len(trace1["glucose_mgdl"]) > len(trace2["glucose_mgdl"])
    env1.close()
    env2.close()


@pytest.mark.parametrize("async_env", [False, True])
def test_vectorized_env_runs(async_env: bool):
    """AC 8: vectorised env factory must support parallel envs.

    We use 4 envs (not 16) to keep CI cheap; the *factory* path is what
    matters, and it's identical whether num_envs is 4 or 16.
    """
    venv = make_vectorized_hovorka_env(
        num_envs=4,
        async_env=async_env,
        base_seed=0,
        conservative_basal_u_per_h=0.4,
        max_episode_steps=24,
    )
    try:
        obs, info = venv.reset(seed=0)
        assert obs.shape == (4, 14)
        for _ in range(8):
            actions = np.tile(
                np.array([1.0, 0.0], dtype=np.float32), (4, 1)
            )
            obs, rewards, terminated, truncated, info = venv.step(actions)
            assert obs.shape == (4, 14)
            assert rewards.shape == (4,)
            assert np.all(np.isfinite(obs))
    finally:
        venv.close()


def test_vectorized_env_factory_can_make_16():
    """Cheap check that we can *construct* 16 envs via SyncVectorEnv.

    We build 16 envs synchronously (no extra processes), reset once, and
    confirm no shared-state failure. Async/process-parallel path is
    covered by ``test_vectorized_env_runs`` with async_env=True.
    """
    venv = make_vectorized_hovorka_env(
        num_envs=16,
        async_env=False,
        base_seed=0,
        conservative_basal_u_per_h=0.4,
        max_episode_steps=2,
    )
    try:
        obs, _ = venv.reset(seed=0)
        assert obs.shape == (16, 14)
        actions = np.tile(
            np.array([1.0, 0.0], dtype=np.float32), (16, 1)
        )
        venv.step(actions)
    finally:
        venv.close()
