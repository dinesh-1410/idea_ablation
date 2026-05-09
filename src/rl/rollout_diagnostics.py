"""Per-rollout diagnostics for PPO training (aggregated raw/safe actions, shield).

Inserts :class:`RolloutActionDiagnosticWrapper` under :func:`src.rl.env_factory.make_env`
so every vectorized worker tracks moments of raw policy actions versus delivered
(safe) actions from ``info``, plus shield intervention counts. Metrics are flushed
once per SB3 ``PPO.train()`` via ``VecEnv.env_method("ppo_rollout_diag_flush")``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "gymnasium is required by src.rl.rollout_diagnostics."
    ) from exc

from src.rl.action_logging import (
    _SAFE_BASAL_KEYS,
    _SAFE_BOLUS_KEYS,
    _first_finite_from_keys,
    _resolve_shield_block,
    _resolve_shield_intervened,
)

__all__ = [
    "RolloutActionDiagnosticWrapper",
    "aggregate_vec_rollout_diag_flush",
]


def _finite_pair_from_action(action: Any) -> tuple[float, float] | None:
    try:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if a.size < 2:
        return None
    x, y = float(a[0]), float(a[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


class RolloutActionDiagnosticWrapper(gym.Wrapper):
    """Accumulates raw vs safe insulin actions and shield hits for one rollout batch."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._steps = 0
        self._shield_hits = 0
        self._raw_n = 0
        self._raw_sum = np.zeros(2, dtype=np.float64)
        self._raw_sumsq = np.zeros(2, dtype=np.float64)
        self._safe_n = 0
        self._safe_sum = np.zeros(2, dtype=np.float64)
        self._safe_sumsq = np.zeros(2, dtype=np.float64)

    def _reset_accumulators(self) -> None:
        self._steps = 0
        self._shield_hits = 0
        self._raw_n = 0
        self._raw_sum[:] = 0.0
        self._raw_sumsq[:] = 0.0
        self._safe_n = 0
        self._safe_sum[:] = 0.0
        self._safe_sumsq[:] = 0.0

    def reset(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, Dict[str, Any]]:
        return self.env.reset(*args, **kwargs)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        inf: Mapping[str, Any] = info if isinstance(info, Mapping) else {}

        self._steps += 1

        pair = _finite_pair_from_action(action)
        if pair is not None:
            self._raw_n += 1
            self._raw_sum[0] += pair[0]
            self._raw_sum[1] += pair[1]
            self._raw_sumsq[0] += pair[0] * pair[0]
            self._raw_sumsq[1] += pair[1] * pair[1]

        sb = _first_finite_from_keys(inf, _SAFE_BASAL_KEYS)
        sbol = _first_finite_from_keys(inf, _SAFE_BOLUS_KEYS)
        if sb is not None and sbol is not None:
            self._safe_n += 1
            b0, b1 = float(sb), float(sbol)
            self._safe_sum[0] += b0
            self._safe_sum[1] += b1
            self._safe_sumsq[0] += b0 * b0
            self._safe_sumsq[1] += b1 * b1

        block = _resolve_shield_block(inf)
        iv = _resolve_shield_intervened(inf, block)
        if iv is True:
            self._shield_hits += 1

        return obs, reward, terminated, truncated, info

    def ppo_rollout_diag_flush(self) -> Dict[str, Any]:
        """Return aggregated stats since the last flush and reset counters."""

        def _axis_moments(
            n: int, s: np.ndarray, sq: np.ndarray
        ) -> tuple[float, float, float, float]:
            if n <= 0:
                return 0.0, 0.0, 0.0, 0.0
            m0 = float(s[0] / n)
            m1 = float(s[1] / n)
            v0 = max(0.0, float(sq[0] / n) - m0 * m0)
            v1 = max(0.0, float(sq[1] / n) - m1 * m1)
            return m0, math.sqrt(v0), m1, math.sqrt(v1)

        r0m, r0s, r1m, r1s = _axis_moments(self._raw_n, self._raw_sum, self._raw_sumsq)
        s0m, s0s, s1m, s1s = _axis_moments(
            self._safe_n, self._safe_sum, self._safe_sumsq
        )

        steps = max(0, int(self._steps))
        shield_rate = (
            float(self._shield_hits) / float(steps) if steps > 0 else 0.0
        )

        out: Dict[str, Any] = {
            "steps": steps,
            "shield_hits": int(self._shield_hits),
            "shield_intervention_rate": float(shield_rate),
            "raw_n": int(self._raw_n),
            "raw_mean_basal": float(r0m),
            "raw_std_basal": float(r0s),
            "raw_mean_bolus": float(r1m),
            "raw_std_bolus": float(r1s),
            "safe_n": int(self._safe_n),
            "safe_mean_basal": float(s0m),
            "safe_std_basal": float(s0s),
            "safe_mean_bolus": float(s1m),
            "safe_std_bolus": float(s1s),
        }
        self._reset_accumulators()
        return out


def merge_rollout_diag_rows(rows: List[Mapping[str, Any]]) -> Dict[str, float]:
    """Pool per-env flush dicts into rollout-wide means/stds (two-pass via sums)."""
    if not rows:
        return {}

    total_steps = sum(int(r.get("steps", 0) or 0) for r in rows)
    shield_hits = sum(int(r.get("shield_hits", 0) or 0) for r in rows)
    shield_rate = float(shield_hits) / float(total_steps) if total_steps > 0 else 0.0

    raw_n_tot = sum(int(r.get("raw_n", 0) or 0) for r in rows)
    rs0 = rs1 = rss0 = rss1 = 0.0
    for r in rows:
        nloc = int(r.get("raw_n", 0) or 0)
        if nloc <= 0:
            continue
        mb0 = float(r.get("raw_mean_basal", 0.0) or 0.0)
        mb1 = float(r.get("raw_mean_bolus", 0.0) or 0.0)
        sb0 = float(r.get("raw_std_basal", 0.0) or 0.0)
        sb1 = float(r.get("raw_std_bolus", 0.0) or 0.0)
        rs0 += mb0 * nloc
        rs1 += mb1 * nloc
        rss0 += nloc * (sb0 * sb0 + mb0 * mb0)
        rss1 += nloc * (sb1 * sb1 + mb1 * mb1)

    safe_n_tot = sum(int(r.get("safe_n", 0) or 0) for r in rows)
    ss0 = ss1 = sss0 = sss1 = 0.0
    for r in rows:
        nloc = int(r.get("safe_n", 0) or 0)
        if nloc <= 0:
            continue
        mb0 = float(r.get("safe_mean_basal", 0.0) or 0.0)
        mb1 = float(r.get("safe_mean_bolus", 0.0) or 0.0)
        sb0 = float(r.get("safe_std_basal", 0.0) or 0.0)
        sb1 = float(r.get("safe_std_bolus", 0.0) or 0.0)
        ss0 += mb0 * nloc
        ss1 += mb1 * nloc
        sss0 += nloc * (sb0 * sb0 + mb0 * mb0)
        sss1 += nloc * (sb1 * sb1 + mb1 * mb1)

    if raw_n_tot > 0:
        rm0 = rs0 / raw_n_tot
        rm1 = rs1 / raw_n_tot
        rvar0 = max(0.0, rss0 / raw_n_tot - rm0 * rm0)
        rvar1 = max(0.0, rss1 / raw_n_tot - rm1 * rm1)
        rstd0 = math.sqrt(rvar0)
        rstd1 = math.sqrt(rvar1)
    else:
        rm0 = rm1 = rstd0 = rstd1 = 0.0

    if safe_n_tot > 0:
        sm0 = ss0 / safe_n_tot
        sm1 = ss1 / safe_n_tot
        svar0 = max(0.0, sss0 / safe_n_tot - sm0 * sm0)
        svar1 = max(0.0, sss1 / safe_n_tot - sm1 * sm1)
        sstd0 = math.sqrt(svar0)
        sstd1 = math.sqrt(svar1)
    else:
        sm0 = sm1 = sstd0 = sstd1 = 0.0

    return {
        "rollout_agg_steps": float(total_steps),
        "rollout_shield_intervention_rate": float(shield_rate),
        "rollout_raw_mean_basal": float(rm0),
        "rollout_raw_std_basal": float(rstd0),
        "rollout_raw_mean_bolus": float(rm1),
        "rollout_raw_std_bolus": float(rstd1),
        "rollout_safe_mean_basal": float(sm0),
        "rollout_safe_std_basal": float(sstd0),
        "rollout_safe_mean_bolus": float(sm1),
        "rollout_safe_std_bolus": float(sstd1),
    }


def aggregate_vec_rollout_diag_flush(vec_env: Any) -> Dict[str, float]:
    """Call ``ppo_rollout_diag_flush`` on every sub-env via SB3 VecEnv routing."""
    if vec_env is None or not hasattr(vec_env, "env_method"):
        return {}
    try:
        rows_any: List[Any] = vec_env.env_method("ppo_rollout_diag_flush")
    except Exception:
        return {}
    rows = [x for x in rows_any if isinstance(x, Mapping)]
    return merge_rollout_diag_rows(rows)
