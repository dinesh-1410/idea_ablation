"""Trajectory data container.

This module will define the trajectory record used by rollout workers,
the replay buffer, and evaluation: ordered arrays of states,
controller observations (glucose channel; identity observation layer
until CGM modelling exists),
actions, rewards, episode masks, true plasma glucose,
and any per-step diagnostic / safety-shield flags.
"""
