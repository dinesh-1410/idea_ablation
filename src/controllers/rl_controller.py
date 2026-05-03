"""Recurrent SAC RL controller wrapper.

This module will wrap a trained recurrent SAC policy into the common
controller interface so that RL and baseline controllers can be run
through the exact same evaluation pipeline. It will handle hidden-state
management across an episode and the policy's deterministic-vs-stochastic
action mode.
"""
