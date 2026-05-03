"""Reinforcement learning training components.

This subpackage contains the recurrent SAC algorithm, the sequence
replay buffer, the reward shaping module, the training loop, and
training-time callbacks. Only this subpackage is intended to use the
GPU; the simulator and data collection remain on CPU.
"""
