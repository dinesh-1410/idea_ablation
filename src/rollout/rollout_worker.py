"""Single-process rollout worker.

This module will implement the per-worker rollout: reset the
environment, step a controller through one episode (or a fixed number
of steps), apply the safety shield, accumulate transitions into a
trajectory buffer, and return the trajectory. The same worker is used
for baseline evaluation and for **on-policy** RL rollout collection
(RecurrentPPO).
"""
