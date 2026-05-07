"""DEPRECATED entry-point name — custom Recurrent SAC training (not primary).

The insulin RL project **pivoted** to **SB3-Contrib ``RecurrentPPO``** with
**``MlpLstmPolicy``** (LSTM). This script filename and docstring describe an
**abandoned** custom SAC trainer.

Do **not** treat this file as the primary training route. A future
``train_recurrent_ppo.py`` (or equivalent) should invoke ``sb3_contrib`` —
not ``stable_baselines3.PPO`` alone. See ``docs/rl_training_plan.md``.

Planned behaviour for the old SAC script (never implemented here): read RL
config, build env on CPU, run custom SAC on GPU, shield on raw actions,
checkpoint under ``outputs/``.
"""
