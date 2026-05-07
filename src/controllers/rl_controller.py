"""RL controller wrapper for SB3-Contrib ``RecurrentPPO`` policies.

This module will wrap a trained ``RecurrentPPO`` policy (``MlpLstmPolicy``,
LSTM hidden state) into the common controller interface so that RL and
baseline controllers share the same evaluation pipeline. It must reset LSTM
state at episode boundaries and honour deterministic vs stochastic action modes.

Legacy naming referred to recurrent SAC; that algorithm path is deprecated—see
``docs/rl_training_plan.md``.
"""
