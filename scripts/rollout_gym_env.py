"""Run a Hovorka Gym env episode and plot the trace.

Defaults: 24 hours at 5-min control interval (288 steps), action fixed
to a basal multiplier of 1.0 (i.e. plain conservative nominal basal),
with a single 60 g meal at t=60 min and a 70 g meal at t=12 h to make
the trace visually informative. Saves to ``artifacts/plots/gym_rollout.png``.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.envs.hovorka_env import HovorkaGymEnv  # noqa: E402
from src.envs.meals import MealEvent, MealSchedule  # noqa: E402
from src.utils.units import carbs_g_to_mmol  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rollout_gym_env")


def _plot(trace, out_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_h = trace["t_min"] / 60.0

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(t_h, trace["glucose_mgdl"], color="tab:blue")
    axes[0].axhspan(70, 180, color="tab:green", alpha=0.1, label="70-180 mg/dL")
    axes[0].set_ylabel("Glucose (mg/dL)")
    axes[0].set_title(title)
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_h, trace["insulin_u_per_h"], color="tab:orange")
    axes[1].set_ylabel("Insulin (U/h)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(t_h, trace["latest_meal_dg_mmol_per_kg"], color="tab:red")
    axes[2].set_ylabel("Latest meal DG (mmol/kg)")
    axes[2].set_xlabel("Time (h)")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("saved %s", out_path)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basal-json", default="artifacts/nominal_basal.json")
    parser.add_argument("--out", default=str(REPO_ROOT / "artifacts" / "plots" / "gym_rollout.png"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=288)
    parser.add_argument("--action", type=float, default=1.0,
                        help="Basal multiplier in [0, 1.5].")
    parser.add_argument("--micro-bolus", type=float, default=0.0,
                        help="Per-step micro-bolus dose in U (0..0.20).")
    parser.add_argument("--random-action", action="store_true",
                        help="Use uniform-random actions in [0, 1.5] x "
                             "[0, 0.20] instead of the fixed values.")
    args = parser.parse_args(argv)

    meals = MealSchedule.from_iterable([
        MealEvent(time_min=60.0, DG_mmol_per_kg=carbs_g_to_mmol(60.0) / 70.0),
        MealEvent(time_min=12 * 60, DG_mmol_per_kg=carbs_g_to_mmol(70.0) / 70.0),
    ])

    env = HovorkaGymEnv(
        meal_schedule=meals,
        basal_json_path=args.basal_json,
        max_episode_steps=args.steps,
    )

    rng = np.random.default_rng(args.seed)
    obs, info = env.reset(seed=args.seed)
    logger.info("env basal=%s U/h (source=%s)",
                info["conservative_basal_u_per_h"], info["basal_source"])

    total_reward = 0.0
    for k in range(args.steps):
        if args.random_action:
            a_basal = float(rng.uniform(0.0, 1.5))
            a_bolus = float(rng.uniform(0.0, 0.20))
        else:
            a_basal = float(np.clip(args.action, 0.0, 1.5))
            a_bolus = float(np.clip(args.micro_bolus, 0.0, 0.20))
        obs, reward, terminated, truncated, info = env.step(
            np.array([a_basal, a_bolus], dtype=np.float32)
        )
        total_reward += reward
        if terminated or truncated:
            logger.info(
                "episode ended at step %d (terminated=%s, truncated=%s)",
                k + 1, terminated, truncated,
            )
            break
    else:
        logger.info("rolled out %d steps with no termination", args.steps)

    logger.info("cumulative reward = %.3f", total_reward)
    trace = env.get_trace()
    title = (
        f"Gym rollout (basal_mult={args.action}, "
        f"bolus={args.micro_bolus} U, seed={args.seed})"
    )
    _plot(trace, Path(args.out), title)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
