"""Tiny internal numeric helpers shared across the ai_text package.

Not part of the public interface. Duplicates the small numerically-stable
sigmoid already present in ``stage6_ml_fusion.ml_engine`` rather than
importing it, so ``ai_text`` has zero dependency on ``stage6_ml_fusion``
(Stage 6 depends on ``ai_text``, never the reverse).
"""

from __future__ import annotations

import math


def clip(value: float, lower: float, upper: float) -> float:
    """Clamp ``value`` into ``[lower, upper]``."""

    return float(max(lower, min(upper, value)))


def stable_sigmoid(score: float) -> float:
    """Numerically-stable logistic sigmoid."""

    if score >= 0.0:
        z = math.exp(-min(score, 80.0))
        return float(1.0 / (1.0 + z))
    z = math.exp(max(score, -80.0))
    return float(z / (1.0 + z))


def mean_and_stdev(values: tuple[float, ...]) -> tuple[float, float]:
    """Return ``(mean, population stdev)``, both ``0.0`` for an empty input."""

    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(variance)
