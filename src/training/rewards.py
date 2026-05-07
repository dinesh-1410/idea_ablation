"""Reward shaping for RL training (algorithm-agnostic).

This module will define the reward function used during **RecurrentPPO** training
(and shared evaluation). It does not depend on whether the learner is on-policy
PPO or legacy SAC experiments.
"""
