"""Reward shaping for RL training.

This module will define the reward function used during recurrent SAC
training. Planned components include a shaped glucose-tracking term
(e.g. asymmetric Magni-style risk), penalties for hypoglycemia and
hyperglycemia excursions, an insulin-use regularizer, and a penalty
for safety-shield interventions.
"""
