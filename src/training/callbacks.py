"""Training-time callbacks.

This module will define callback hooks invoked by the SB3-Contrib training loop:
periodic evaluation, checkpoint saving, learning-rate schedules, TensorBoard
logging (including PPO policy/value and entropy coefficient diagnostics),
and early stopping based on evaluation metrics.
"""
