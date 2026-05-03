"""Factory functions for single and vectorised Hovorka envs.

Why this module exists
----------------------
The project plans 16-vCPU parallel rollouts. We need:

- a single-env factory ``make_hovorka_env(seed, ...)`` that returns a
  *zero-arg thunk* (Gymnasium's ``AsyncVectorEnv`` requires this), with
  no global mutable state captured by closure;
- a vectorised factory ``make_vectorized_hovorka_env(num_envs=16, ...)``
  that builds ``num_envs`` independent thunks with independently
  derived seeds and wraps them in ``AsyncVectorEnv`` (process-parallel)
  or ``SyncVectorEnv`` (in-process).

If ``patient_params`` / ``meal_schedule`` are passed as a single object,
all envs share that *immutable* spec but each owns its own
:class:`HovorkaGymEnv` instance. If passed as a list of length
``num_envs``, each env gets its own spec.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Union

import gymnasium as gym

from src.envs.hovorka_env import (
    DEFAULT_BASAL_JSON_PATH,
    DEFAULT_BODY_WEIGHT_KG,
    DEFAULT_DT_MIN,
    DEFAULT_FALLBACK_BASAL_U_PER_H,
    DEFAULT_MAX_EPISODE_STEPS,
    HovorkaGymEnv,
    RewardConfig,
)
from src.envs.cgm_sensor import ObservationLayer
from src.envs.meals import MealSchedule
from src.envs.parameters import HovorkaPatientParams
from src.utils.seeding import derive_independent_seeds


EnvThunk = Callable[[], gym.Env]


def make_hovorka_env(
    seed: Optional[int] = None,
    patient_params: Optional[HovorkaPatientParams] = None,
    meal_schedule: Optional[MealSchedule] = None,
    conservative_basal_u_per_h: Optional[float] = None,
    basal_json_path: str = DEFAULT_BASAL_JSON_PATH,
    body_weight_kg: float = DEFAULT_BODY_WEIGHT_KG,
    dt_min: float = DEFAULT_DT_MIN,
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS,
    reward_config: Optional[RewardConfig] = None,
    observation_layer: Optional[ObservationLayer] = None,
) -> EnvThunk:
    """Return a zero-arg thunk that constructs a ``HovorkaGymEnv``.

    The thunk is what ``gym.vector.AsyncVectorEnv`` expects. ``seed`` is
    used only for the env's *initial* reset (pre-reset on construction)
    so that even if the caller never calls ``reset(seed=...)`` the
    initial RNG state is reproducible. Subsequent
    ``vector_env.reset(seed=...)`` calls override the seeding.
    """
    captured_seed = seed
    captured_params = patient_params
    captured_meals = meal_schedule
    captured_basal = conservative_basal_u_per_h
    captured_basal_path = basal_json_path
    captured_body_weight = body_weight_kg
    captured_reward_config = reward_config
    captured_observation_layer = observation_layer

    def _thunk() -> gym.Env:
        env = HovorkaGymEnv(
            patient_params=captured_params,
            meal_schedule=captured_meals,
            conservative_basal_u_per_h=captured_basal,
            basal_json_path=captured_basal_path,
            body_weight_kg=captured_body_weight,
            dt_min=dt_min,
            max_episode_steps=max_episode_steps,
            reward_config=captured_reward_config,
            observation_layer=captured_observation_layer,
        )
        # Seed the env's RNG eagerly (cheap; no full episode rollout).
        # Gymnasium's vector wrappers will call reset(seed=...) again
        # before the first step, which is fine: reset is idempotent.
        if captured_seed is not None:
            env.reset(seed=captured_seed)
        return env

    return _thunk


def _expand_per_env(
    value: Union[None, object, Sequence[object]],
    num_envs: int,
    name: str,
) -> List[object]:
    """Broadcast ``value`` to a per-env list of length ``num_envs``.

    Accepts None (-> repeat None), a single object (-> repeat), or a
    sequence of length ``num_envs``.
    """
    if value is None or not isinstance(value, (list, tuple)):
        return [value] * num_envs
    if len(value) != num_envs:
        raise ValueError(
            f"`{name}` sequence length ({len(value)}) does not match "
            f"num_envs ({num_envs})"
        )
    return list(value)


def make_vectorized_hovorka_env(
    num_envs: int = 16,
    async_env: bool = True,
    base_seed: Optional[int] = 0,
    patient_params: Union[None, HovorkaPatientParams, Sequence[HovorkaPatientParams]] = None,
    meal_schedule: Union[None, MealSchedule, Sequence[MealSchedule]] = None,
    conservative_basal_u_per_h: Optional[float] = None,
    basal_json_path: str = DEFAULT_BASAL_JSON_PATH,
    body_weight_kg: float = DEFAULT_BODY_WEIGHT_KG,
    dt_min: float = DEFAULT_DT_MIN,
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS,
    reward_config: Optional[RewardConfig] = None,
    observation_layer: Optional[ObservationLayer] = None,
) -> gym.vector.VectorEnv:
    """Build a vectorised Hovorka environment.

    Parameters
    ----------
    num_envs
        Number of parallel envs (default 16, matching the planned
        16-vCPU compute layout).
    async_env
        If True, wrap with ``gym.vector.AsyncVectorEnv`` (process-parallel,
        recommended for 16 vCPUs). Otherwise use ``SyncVectorEnv``.
    base_seed
        Master seed; per-env seeds are derived deterministically via
        :func:`numpy.random.SeedSequence.spawn`.
    patient_params, meal_schedule
        Either ``None`` (all envs share the default), a single object
        (broadcast to all envs), or a sequence of length ``num_envs``.
    conservative_basal_u_per_h
        Same nominal basal across all envs (per project decision).
        ``None`` -> each env independently loads from the JSON artifact
        (or falls back to :data:`DEFAULT_FALLBACK_BASAL_U_PER_H`).
    """
    if num_envs <= 0:
        raise ValueError(f"num_envs must be positive, got {num_envs}")

    seeds = derive_independent_seeds(base_seed, num_envs)
    params_list = _expand_per_env(patient_params, num_envs, "patient_params")
    meals_list = _expand_per_env(meal_schedule, num_envs, "meal_schedule")

    thunks: List[EnvThunk] = []
    for i in range(num_envs):
        thunks.append(
            make_hovorka_env(
                seed=seeds[i],
                patient_params=params_list[i],  # type: ignore[arg-type]
                meal_schedule=meals_list[i],  # type: ignore[arg-type]
                conservative_basal_u_per_h=conservative_basal_u_per_h,
                basal_json_path=basal_json_path,
                body_weight_kg=body_weight_kg,
                dt_min=dt_min,
                max_episode_steps=max_episode_steps,
                reward_config=reward_config,
                observation_layer=observation_layer,
            )
        )

    if async_env:
        return gym.vector.AsyncVectorEnv(thunks)
    return gym.vector.SyncVectorEnv(thunks)


__all__ = [
    "DEFAULT_BASAL_JSON_PATH",
    "DEFAULT_BODY_WEIGHT_KG",
    "DEFAULT_FALLBACK_BASAL_U_PER_H",
    "EnvThunk",
    "make_hovorka_env",
    "make_vectorized_hovorka_env",
]
