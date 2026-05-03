"""Top-level training loop for the recurrent SAC controller.

This module will orchestrate the RL training run: build the environment
on CPU, build the recurrent SAC agent on GPU, collect episodes via the
rollout subpackage, push transitions into the replay buffer, sample
mini-batches, perform gradient updates, run periodic evaluation, and
checkpoint the policy.
"""
