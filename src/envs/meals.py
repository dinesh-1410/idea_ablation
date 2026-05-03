"""Discrete meal-event schedule for the simplified Hovorka gut model.

Meals are represented as discrete events in per-kg carbohydrate mass:
``(time_min, DG_mmol_per_kg)``. The gut appearance term ``UG`` is then
computed in closed form in ``hovorka_model.py`` using only the *latest*
meal event and the fixed model constants ``AG`` and ``TmaxG``. This
matches the simplified controller-training assumption that meal events
are separated enough in time (>= 4 h) to ignore older tails.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class MealEvent:
    """A single discrete carbohydrate intake event.

    Attributes
    ----------
    time_min
        Start time of the meal in minutes (relative to whatever clock the
        caller uses; the env starts at t=0 each episode).
    DG_mmol_per_kg
        Digestible carbohydrate amount in mmol/kg. Must be non-negative.
    """

    time_min: float
    DG_mmol_per_kg: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.time_min):
            raise ValueError(
                f"MealEvent.time_min must be finite, got {self.time_min}"
            )
        if not math.isfinite(self.DG_mmol_per_kg):
            raise ValueError(
                f"MealEvent.DG_mmol_per_kg must be finite, got {self.DG_mmol_per_kg}"
            )
        if self.DG_mmol_per_kg < 0:
            raise ValueError(
                "MealEvent.DG_mmol_per_kg must be non-negative, "
                f"got {self.DG_mmol_per_kg}"
            )


@dataclass
class MealSchedule:
    """Container for a list of ``MealEvent``.

    The schedule is mutable (events can be appended, e.g. for stochastic
    meal generators), but each ``MealEvent`` is itself frozen.
    """

    events: List[MealEvent] = field(default_factory=list)

    @classmethod
    def from_iterable(cls, events: Iterable[MealEvent]) -> "MealSchedule":
        return cls(events=list(events))

    @classmethod
    def from_list_of_tuples(
        cls,
        events: Iterable[Tuple[float, float]],
    ) -> "MealSchedule":
        """Build from a list of ``(time_min, DG_mmol_per_kg)`` tuples."""
        return cls(events=[MealEvent(*e) for e in events])

    def add(self, event: MealEvent) -> None:
        self.events.append(event)

    def latest_event_at(self, t_min: float) -> Optional[MealEvent]:
        """Return latest meal with ``time_min <= t_min`` (or ``None``)."""
        latest: Optional[MealEvent] = None
        for event in self.events:
            if event.time_min <= t_min and (
                latest is None or event.time_min >= latest.time_min
            ):
                latest = event
        return latest

    def total_DG_mmol_per_kg(self) -> float:
        return sum(e.DG_mmol_per_kg for e in self.events)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.events)
