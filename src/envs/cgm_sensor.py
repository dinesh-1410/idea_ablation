"""Observation boundary between simulator glucose and the controller.

CGM/noise modelling is intentionally deferred to future work. This module
does **not** implement sensor lag, AR measurement error, bias drift,
dropout, pressure attenuation, or any other CGM artefact in the active
simulation loop.

The default :class:`IdentityObservationLayer` passes **true** simulator
plasma glucose (mg/dL) through unchanged, so the controller’s numeric
observation matches the Hovorka model for now. Subclasses may later map
``true_glucose_mgdl`` → ``observed_glucose_mgdl`` without changing the
rest of the environment contract.

Control flow (intended):

    Hovorka true glucose → observation layer → policy observations / metrics
    that should match what the controller “sees”.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class ObservationLayer(ABC):
    """Maps simulator plasma glucose to the value used in the policy observation.

    Subclasses may be stateful (hold AR noise state, lag buffers, etc.).
    Call :meth:`reset` at episode start. The default implementation of
    :meth:`reset` is a no-op.
    """

    def reset(self, *, seed: int | None = None) -> None:
        """Clear internal state at env ``reset`` (no-op for identity)."""
        return None

    @abstractmethod
    def observe_glucose_mgdl(
        self, true_glucose_mgdl: float, *, t_min: float
    ) -> float:
        """Return glucose (mg/dL) as seen by the controller after this layer.

        Parameters
        ----------
        true_glucose_mgdl
            Plasma glucose from the simulator (Q1/VG), mg/dL.
        t_min
            Simulation clock in minutes (for future lag / scheduled sampling).
        """


class IdentityObservationLayer(ObservationLayer):
    """Identity map: observed glucose equals true simulator glucose."""

    def observe_glucose_mgdl(
        self, true_glucose_mgdl: float, *, t_min: float
    ) -> float:
        _ = t_min  # reserved for time-based sensor models
        return true_glucose_mgdl


__all__ = ["IdentityObservationLayer", "ObservationLayer"]
