"""Trajectory data container.

This module will define the trajectory record used by rollout workers,
the replay buffer, and evaluation: ordered arrays of states, CGM
observations, actions, rewards, episode masks, true plasma glucose,
and any per-step diagnostic / safety-shield flags.
"""
