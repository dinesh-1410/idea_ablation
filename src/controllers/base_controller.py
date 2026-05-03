"""Abstract controller interface.

This module will define the common controller API used by all dosing
controllers (rule-based, PID, RL). It will specify the `reset` and
`act` methods, the controller's view of the environment observation,
and the contract for returning a commanded insulin dose to the
environment.
"""
