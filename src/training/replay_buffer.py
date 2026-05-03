"""Sequence replay buffer for recurrent SAC.

This module will implement a CPU-resident replay buffer that stores
full or fixed-length trajectory segments suitable for training a
recurrent policy. Mini-batches will be sampled on CPU and only the
sampled batch will be converted to PyTorch tensors and moved to GPU
inside the training step.
"""
