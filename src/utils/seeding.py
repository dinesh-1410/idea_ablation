"""Deterministic seeding helpers.

A single helper used by the vectorized env factory to derive
independent per-worker seeds from a master integer using
``numpy.random.SeedSequence``. This keeps each worker's
:class:`numpy.random.Generator` decorrelated even when seeded from a
small integer like 0.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np


def derive_independent_seeds(
    base_seed: Optional[int],
    num_seeds: int,
) -> List[int]:
    """Derive ``num_seeds`` independent integer seeds via ``SeedSequence.spawn``.

    Parameters
    ----------
    base_seed
        The master seed. If ``None``, a randomly initialised
        ``SeedSequence`` is used (different on every call).
    num_seeds
        Number of independent seeds to derive.
    """
    if num_seeds < 0:
        raise ValueError(f"num_seeds must be non-negative, got {num_seeds}")
    ss = np.random.SeedSequence(base_seed)
    children = ss.spawn(num_seeds)
    # Each child seed is an array; squash to a 64-bit Python int.
    return [int(c.generate_state(1, dtype=np.uint64)[0]) for c in children]
