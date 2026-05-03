"""Smoke test for the recurrent SAC controller.

This script will run a very short RL training run (few iterations,
tiny replay buffer) plus a single rollout to verify that data flow
between the CPU simulator, the CPU replay buffer, and the GPU
recurrent SAC learner is wired correctly end-to-end.
"""
