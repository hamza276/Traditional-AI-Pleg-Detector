"""Serialization helpers for Stage 5 stylometry outputs."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import json
from typing import Any, Mapping

import numpy as np

from .models import StylometryResult


def to_json_safe(value: object) -> object:
    """Convert Stage 5 dataclasses and NumPy values into JSON-safe objects."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_json_safe(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): to_json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, tuple | list):
        return [to_json_safe(item) for item in value]
    return value


def stylometry_result_to_dict(result: StylometryResult) -> dict[str, Any]:
    """Return a deterministic JSON-safe dictionary for a ``StylometryResult``."""

    if not isinstance(result, StylometryResult):
        raise TypeError("result must be a StylometryResult.")
    converted = to_json_safe(result)
    if not isinstance(converted, dict):
        raise TypeError("internal conversion did not produce a dictionary.")
    return converted


def stylometry_result_to_json(result: StylometryResult, *, indent: int | None = None) -> str:
    """Serialize a ``StylometryResult`` to deterministic JSON text."""

    return json.dumps(
        stylometry_result_to_dict(result),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        indent=indent,
    )
