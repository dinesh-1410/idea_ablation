"""Top-level training orchestration for the primary RL controller.

This module will wire **SB3-Contrib ``RecurrentPPO``** with **``MlpLstmPolicy``**
against the Hovorka Gymnasium env on CPU: scenario resets from pre-generated
patient-day splits, on-policy rollout collection, masked LSTM state resets at
episode boundaries, periodic evaluation, and checkpointing.

Custom recurrent SAC + replay-buffer training was deprecated in favour of this
route; see ``docs/rl_training_plan.md``.
"""
