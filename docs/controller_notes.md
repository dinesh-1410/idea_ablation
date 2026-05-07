# Controller Notes

Working notes on the three controllers compared in this project: the
rule-based baseline, the PID baseline, and the **Stable-Baselines3 PPO**
RL controller with **48-frame stacked observations** (feed-forward MLP
policy over a **672-dimensional** flattened history of the **14-D** base
observation—**4 hours** at 5-minute steps). Includes design choices,
observation / action spaces, safety shield post-processing of raw actions,
and any deviations from standard formulations.

_Placeholder; content will be added as controllers are implemented._
