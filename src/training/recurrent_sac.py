"""Recurrent Soft Actor-Critic (SAC) algorithm.

This module will implement the recurrent SAC agent in PyTorch: actor
and twin critics with a recurrent encoder (GRU/LSTM), target networks,
entropy temperature (alpha) tuning, and the SAC loss functions adapted
to sequence-based mini-batches. Training runs on GPU; the simulator and
buffer storage stay on CPU.
"""
