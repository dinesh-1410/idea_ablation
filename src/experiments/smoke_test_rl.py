"""Smoke test for the RL stack (env + shield + rollout wiring).

Intended to run a minimal **RecurrentPPO-ready** path once implemented: env on
CPU, policy forward passes (with episode-boundary LSTM resets via masks),
optional short rollout. Historical drafts referenced a replay buffer feeding a
custom recurrent SAC learner—that architecture is **deprecated**.

See ``docs/rl_training_plan.md``.
"""
