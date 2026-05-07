"""Tests for the agreed Gymnasium-compatible action / observation spaces.

Spec reference: see ``src.envs.rl_spec``. The 11 numbered tests
correspond 1-to-1 to the user's acceptance criteria.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from src.controllers.safety_shield import IOBSafetyShield
from src.envs.hovorka_env import HovorkaGymEnv
from src.envs.meals import MealEvent, MealSchedule
from src.envs.rl_spec import (
    BASAL_MULTIPLIER_MAX,
    DAY_LENGTH_MIN,
    GLUCOSE_DELTA_SCALE_MGDL,
    GLUCOSE_NORM_CLIP,
    GLUCOSE_SCALE_MGDL,
    GLUCOSE_TARGET_MGDL,
    INITIAL_POLICY_BASAL_MULTIPLIER,
    INITIAL_POLICY_MICRO_BOLUS_U,
    MEAL_ACTIVE_WINDOW_MIN,
    MEAL_CARBS_SCALE_G,
    MICRO_BOLUS_MAX_U,
    OBSERVATION_DIM,
    OBSERVATION_FIELDS,
    SCHEDULED_BASAL_U_PER_HR,
)
from src.utils.units import carbs_g_to_mmol


def _make_env(**kwargs) -> HovorkaGymEnv:
    """Build a HovorkaGymEnv with a stable conservative basal."""
    defaults = {"conservative_basal_u_per_h": 0.4, "max_episode_steps": 96}
    defaults.update(kwargs)
    return HovorkaGymEnv(**defaults)


# ---------------------------------------------------------------------------
# Test 1: action space shape and bounds
# ---------------------------------------------------------------------------

def test_action_space_shape_and_bounds() -> None:
    env = _make_env()
    assert isinstance(env.action_space, gym.spaces.Box)
    assert env.action_space.shape == (2,)
    np.testing.assert_array_equal(
        env.action_space.low, np.array([0.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        env.action_space.high, np.array([1.5, 0.20], dtype=np.float32)
    )
    assert env.action_space.dtype == np.float32


# ---------------------------------------------------------------------------
# Test 2: observation space shape
# ---------------------------------------------------------------------------

def test_observation_space_shape() -> None:
    env = _make_env()
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert env.observation_space.shape == (OBSERVATION_DIM,) == (14,)
    assert env.observation_space.dtype == np.float32
    assert OBSERVATION_FIELDS[3] == "prev_basal_multiplier_norm"
    assert OBSERVATION_FIELDS[4] == "prev_micro_bolus_norm"


# ---------------------------------------------------------------------------
# Test 3: reset observation validity
# ---------------------------------------------------------------------------

def test_reset_observation_validity() -> None:
    env = _make_env()
    obs, info = env.reset(seed=0)
    assert obs.shape == (14,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    # Reset info reports initial patient/day-level diagnostics.
    assert info["previous_delivered_basal_multiplier"] == pytest.approx(
        INITIAL_POLICY_BASAL_MULTIPLIER
    )
    assert info["previous_delivered_micro_bolus_u"] == pytest.approx(
        INITIAL_POLICY_MICRO_BOLUS_U
    )
    assert info["iob_u"] == 0.0


# ---------------------------------------------------------------------------
# Test 4: reset initial previous-action normalization
# ---------------------------------------------------------------------------

def test_reset_initial_previous_action_normalization() -> None:
    env = _make_env()
    obs, _ = env.reset(seed=0)
    # obs[3] is normalized previous basal multiplier = 0.8 / 1.5.
    assert obs[3] == pytest.approx(0.8 / BASAL_MULTIPLIER_MAX, abs=1e-6)
    # obs[4] is normalized previous micro-bolus = 0.0.
    assert obs[4] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Test 5: reset does not force actual actions forever
# ---------------------------------------------------------------------------

def test_reset_does_not_force_actual_actions_forever() -> None:
    """A non-default action MUST flow through without env override.

    The env may NOT silently coerce the agent's action back to
    ``[0.8, 0.0]``. With no safety shield attached, the delivered
    action equals the (clipped) raw action, and obs[3,4] in the next
    observation must reflect that.
    """
    env = _make_env(safety_shield=None)
    env.reset(seed=0)
    obs, _, _, _, info = env.step(np.array([1.2, 0.1], dtype=np.float32))
    assert info["delivered_basal_multiplier"] == pytest.approx(1.2, abs=1e-4)
    assert info["delivered_micro_bolus_u"] == pytest.approx(0.1, abs=1e-6)
    assert obs[3] == pytest.approx(1.2 / BASAL_MULTIPLIER_MAX, abs=1e-4)
    assert obs[4] == pytest.approx(0.1 / MICRO_BOLUS_MAX_U, abs=1e-5)


# ---------------------------------------------------------------------------
# Test 6: glucose normalization sanity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "glucose_mgdl,expected",
    [(70.0, -0.40), (110.0, 0.0), (180.0, 0.70)],
)
def test_glucose_normalization_sanity(glucose_mgdl: float, expected: float) -> None:
    """obs[0] = (G - 110) / 100 clipped to [-1, 3]."""
    env = _make_env()
    obs, _ = env.reset(
        seed=0, options={"initial_glucose_mgdl": glucose_mgdl}
    )
    assert obs[0] == pytest.approx(expected, abs=2e-2)


def test_reset_glucose_norm_tracks_initial_glucose_option() -> None:
    """First observation must use actual reset plasma (from state), not
    assume 110 mg/dL: sampled ``initial_glucose_mgdl`` flows into obs[0].
    """
    env = _make_env()
    g0 = 125.0
    obs, info = env.reset(seed=0, options={"initial_glucose_mgdl": g0})
    assert info["glucose_mgdl"] == pytest.approx(g0, abs=1e-6)
    expected_norm = float(
        np.clip(
            (g0 - GLUCOSE_TARGET_MGDL) / GLUCOSE_SCALE_MGDL,
            GLUCOSE_NORM_CLIP[0],
            GLUCOSE_NORM_CLIP[1],
        )
    )
    assert obs[0] == pytest.approx(expected_norm, abs=1e-6)


def test_first_step_after_reset_uses_agent_action_not_placeholder() -> None:
    """The placeholder ``previous_delivered_*`` at reset must not imply the
    first ``step`` is forced to [0.8, 0.0].
    """
    env = _make_env(safety_shield=None)
    env.reset(seed=0)
    obs, _, _, _, info = env.step(np.array([0.3, 0.05], dtype=np.float32))
    assert info["delivered_basal_multiplier"] == pytest.approx(0.3, abs=1e-4)
    assert info["delivered_micro_bolus_u"] == pytest.approx(0.05, abs=1e-6)
# ---------------------------------------------------------------------------
# Test 7: glucose delta normalization sanity
# ---------------------------------------------------------------------------

def test_glucose_delta_reset_is_zero() -> None:
    env = _make_env()
    obs, _ = env.reset(seed=0)
    assert obs[1] == pytest.approx(0.0, abs=1e-9)


def test_glucose_delta_normalization_signs() -> None:
    """A +/- 10 mg/dL delta should map to +/- 0.20 (=10/50). We can't
    inject an exact glucose change via the simulator, so we drive the
    private hook directly with a known previous-glucose value.
    """
    env = _make_env()
    env.reset(seed=0)
    # +10 mg/dL.
    env._previous_glucose_mgdl = 100.0
    obs_pos = env._get_observation(110.0)
    assert obs_pos[1] == pytest.approx(10.0 / GLUCOSE_DELTA_SCALE_MGDL, abs=1e-9)
    # -10 mg/dL.
    env._previous_glucose_mgdl = 120.0
    obs_neg = env._get_observation(110.0)
    assert obs_neg[1] == pytest.approx(-10.0 / GLUCOSE_DELTA_SCALE_MGDL, abs=1e-9)


# ---------------------------------------------------------------------------
# Test 8: meal normalization
# ---------------------------------------------------------------------------

def _meals_60g_at(time_min: float) -> MealSchedule:
    """Helper: a single 60 g carb meal at ``time_min`` for a 70 kg patient."""
    return MealSchedule.from_iterable([
        MealEvent(time_min=time_min, DG_mmol_per_kg=carbs_g_to_mmol(60.0) / 70.0),
    ])


def test_meal_normalization_active_at_zero_minutes() -> None:
    """60 g meal that just occurred: obs[7] == 0.6, obs[8] ~ 0.0."""
    meals = _meals_60g_at(time_min=0.0)
    env = _make_env(meal_schedule=meals)
    obs, _ = env.reset(seed=0)
    assert obs[7] == pytest.approx(60.0 / MEAL_CARBS_SCALE_G, abs=1e-3)
    assert obs[8] == pytest.approx(0.0, abs=1e-9)


def test_meal_normalization_120_min_post() -> None:
    """120 minutes after the meal -> obs[8] == 0.5 and obs[7] still 0.6."""
    meals = _meals_60g_at(time_min=0.0)
    env = _make_env(meal_schedule=meals, max_episode_steps=288)
    env.reset(seed=0)
    for _ in range(24):  # 24 * 5 min = 120 min
        env.step(np.array([1.0, 0.0], dtype=np.float32))
    # Probe via the public observation builder using the current
    # (post-step) glucose so we don't conflate the step path.
    obs = env._get_observation(env._current_glucose_mgdl())
    assert obs[7] == pytest.approx(60.0 / MEAL_CARBS_SCALE_G, abs=2e-2)
    assert obs[8] == pytest.approx(120.0 / MEAL_ACTIVE_WINDOW_MIN, abs=1e-9)


def test_meal_normalization_no_active_meal() -> None:
    """No meal scheduled: obs[7] == 0.0 and obs[8] == 1.0."""
    env = _make_env(meal_schedule=None)
    obs, _ = env.reset(seed=0)
    assert obs[7] == pytest.approx(0.0, abs=1e-9)
    assert obs[8] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Test 9: no future meal leakage
# ---------------------------------------------------------------------------

def test_no_future_meal_leakage_before_breakfast() -> None:
    """At t=0 with breakfast at t=420 min, the obs MUST show no
    active meal (no peeking at the future). Lunch at 780 min lies in
    the dataset lunch window (750–870) used for generated meal-days."""
    meals = MealSchedule.from_iterable([
        MealEvent(time_min=420.0, DG_mmol_per_kg=carbs_g_to_mmol(60.0) / 70.0),
        MealEvent(time_min=780.0, DG_mmol_per_kg=carbs_g_to_mmol(80.0) / 70.0),
    ])
    env = _make_env(meal_schedule=meals)
    obs, info = env.reset(seed=0)
    assert obs[7] == pytest.approx(0.0, abs=1e-9)
    assert obs[8] == pytest.approx(1.0, abs=1e-9)
    assert info["latest_meal_carbs_g"] == 0.0
    assert info["time_since_latest_meal_min"] == pytest.approx(
        MEAL_ACTIVE_WINDOW_MIN
    )


# ---------------------------------------------------------------------------
# Test 10: delivered action, not raw action
# ---------------------------------------------------------------------------


class _ZeroBolusShield:
    """Minimal test double exposing the env-side shield API.

    Forces every micro-bolus to 0 U regardless of the agent's request,
    while leaving the basal untouched. Mimics the public surface used
    by ``HovorkaGymEnv.step``: ``clip_action(...)`` returning an
    object with the same fields as
    :class:`IOBShieldDecision`.
    """

    max_positive_net_iob_u: float = 6.0
    decisions: list

    def __init__(self) -> None:
        self.decisions = []

    def reset(self) -> None:
        self.decisions = []

    def clip_action(
        self,
        candidate_basal_u_per_h: float,
        candidate_micro_bolus_u: float,
        current_time_min: float,
        dt_min: float,
        events,
    ):
        from src.controllers.safety_shield import IOBShieldDecision

        decision = IOBShieldDecision(
            candidate_u_per_h=float(candidate_basal_u_per_h),
            clipped_u_per_h=float(candidate_basal_u_per_h),
            pre_action_iob=0.0,
            projected_iob=0.0,
            projected_iob_after_clip=0.0,
            cap_hit=True,
            reason="test_force_zero_bolus",
            candidate_micro_bolus_u=float(candidate_micro_bolus_u),
            clipped_micro_bolus_u=0.0,
        )
        self.decisions.append(decision)
        return decision


def test_observation_uses_delivered_action_not_raw() -> None:
    """If the shield zeroes the raw 0.20 U bolus, obs[4] must be 0.0
    (i.e. reflect *delivered*, not *raw*)."""
    shield = _ZeroBolusShield()
    env = _make_env(safety_shield=shield)
    env.reset(seed=0)
    obs, _, _, _, info = env.step(np.array([1.0, 0.20], dtype=np.float32))
    assert info["raw_micro_bolus_u"] == pytest.approx(0.20, abs=1e-6)
    assert info["delivered_micro_bolus_u"] == pytest.approx(0.0, abs=1e-9)
    assert obs[4] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Test 11: finite observations during a random rollout
# ---------------------------------------------------------------------------

def test_finite_observations_during_random_rollout() -> None:
    env = _make_env(max_episode_steps=120)
    obs, _ = env.reset(seed=123)
    assert obs.shape == (14,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))

    rng = np.random.default_rng(123)
    for _ in range(40):
        action = rng.uniform(
            env.action_space.low, env.action_space.high
        ).astype(np.float32)
        obs, _, terminated, truncated, _ = env.step(action)
        assert obs.shape == (14,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        if terminated or truncated:
            break


# ---------------------------------------------------------------------------
# Additional sanity checks tying spec to env wiring
# ---------------------------------------------------------------------------

def test_step_info_contains_required_keys() -> None:
    """The step info dictionary must include the spec-mandated keys."""
    env = _make_env()
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([1.0, 0.05], dtype=np.float32))
    required = {
        "raw_basal_multiplier",
        "raw_micro_bolus_u",
        "delivered_basal_multiplier",
        "delivered_micro_bolus_u",
        "basal_units_this_step",
        "total_insulin_u_this_step",
        "glucose_mgdl",
        "iob_u",
        "latest_meal_carbs_g",
        "time_since_latest_meal_min",
    }
    missing = required - set(info)
    assert not missing, f"Missing info keys: {missing}"


def test_total_insulin_units_use_scheduled_basal_constant() -> None:
    """basal_units_this_step matches the closed-form spec formula."""
    env = _make_env()
    env.reset(seed=0)
    a_basal = 1.2
    a_bolus = 0.05
    _, _, _, _, info = env.step(
        np.array([a_basal, a_bolus], dtype=np.float32)
    )
    # The env uses the calibrated equilibrium basal as the scheduled
    # reference (close to but not exactly SCHEDULED_BASAL_U_PER_HR).
    sched = info["scheduled_basal_u_per_h"]
    assert sched == pytest.approx(SCHEDULED_BASAL_U_PER_HR, abs=0.05)
    expected_basal_u = info["delivered_basal_multiplier"] * sched * (5.0 / 60.0)
    expected_total = expected_basal_u + info["delivered_micro_bolus_u"]
    assert info["basal_units_this_step"] == pytest.approx(expected_basal_u)
    assert info["total_insulin_u_this_step"] == pytest.approx(expected_total)


def test_action_clipping_to_box_bounds() -> None:
    """Out-of-box actions are clipped for delivery; info reports raw agent output."""
    env = _make_env()
    env.reset(seed=0)
    # 5x basal + 1 U bolus is way outside; delivered must be clipped.
    _, _, _, _, info = env.step(np.array([5.0, 1.0], dtype=np.float32))
    assert info["raw_basal_multiplier"] == pytest.approx(5.0, abs=1e-9)
    assert info["raw_micro_bolus_u"] == pytest.approx(1.0, abs=1e-9)
    assert info["delivered_basal_multiplier"] == pytest.approx(
        BASAL_MULTIPLIER_MAX
    )
    assert info["delivered_micro_bolus_u"] == pytest.approx(MICRO_BOLUS_MAX_U)


def test_action_shape_validation() -> None:
    env = _make_env()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(np.array([1.0], dtype=np.float32))


def test_time_of_day_encoding_roundtrips_at_reset() -> None:
    env = _make_env()
    obs, _ = env.reset(seed=0)
    assert obs[5] == pytest.approx(np.sin(0.0), abs=1e-6)
    assert obs[6] == pytest.approx(np.cos(0.0), abs=1e-6)
    # After 6 hours (72 steps) we should be 1/4 of the way around the
    # circle: sin -> 1, cos -> 0.
    for _ in range(72):
        env.step(np.array([1.0, 0.0], dtype=np.float32))
    obs = env._get_observation(env._current_glucose_mgdl())
    angle = 2.0 * np.pi * (env._t_min % DAY_LENGTH_MIN) / DAY_LENGTH_MIN
    assert obs[5] == pytest.approx(np.sin(angle), abs=1e-6)
    assert obs[6] == pytest.approx(np.cos(angle), abs=1e-6)


def test_iob_bolus_observation_reflects_positive_iob() -> None:
    """A delivered micro-bolus shows up in obs[2] as positive IOB."""
    env = _make_env()
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([1.0, 0.20], dtype=np.float32))
    # After 5 min the OpenAPS curve has decayed slightly; allow a small
    # tolerance below the nominal 0.20 U dose.
    assert info["iob_u"] >= 0.18
    obs = env._get_observation(env._current_glucose_mgdl())
    assert obs[2] > 0.0


def test_safety_shield_limits_obs_iob_to_clip_range() -> None:
    """Even with a tiny IOB cap, obs[2] stays inside [0, 1.5]."""
    shield = IOBSafetyShield(
        max_positive_net_iob_u=0.05,
        scheduled_basal_ref_u_per_h=SCHEDULED_BASAL_U_PER_HR,
    )
    env = _make_env(safety_shield=shield)
    env.reset(seed=0)
    for _ in range(20):
        env.step(np.array([1.5, 0.20], dtype=np.float32))
    obs = env._get_observation(env._current_glucose_mgdl())
    assert 0.0 <= obs[2] <= 1.5
