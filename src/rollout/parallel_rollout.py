"""CPU-parallel rollout scaffolding.

This module will provide a multi-process / vectorized rollout layer on
top of `rollout_worker`, intended to run multiple Hovorka simulators
in parallel across CPU cores while a single recurrent SAC learner
remains on GPU. Implementation is deferred but the API stays stable.
"""
