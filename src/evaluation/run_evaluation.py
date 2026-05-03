"""Evaluation runner.

This module will orchestrate the evaluation protocol: build the
environment with evaluation-time meal scenarios and reproducibility
seeds (CGM/noise modelling is intentionally deferred; the observation
layer is identity for now),
run any controller (rule-based, PID, or RL) for the configured number
of episodes per patient profile, collect trajectories, compute metrics,
and write results to disk.
"""
