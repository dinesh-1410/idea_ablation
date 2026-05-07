"""Trajectory data container.

This module will define the trajectory record used by rollout workers,
on-policy training logs, and evaluation: ordered arrays of observations,
actions, rewards, episode masks, true plasma glucose, and any per-step
diagnostic / safety-shield flags. No SAC replay-buffer coupling is required for
the primary RecurrentPPO route.
"""
