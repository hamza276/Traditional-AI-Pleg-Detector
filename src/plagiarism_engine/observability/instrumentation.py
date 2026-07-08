"""Small cross-layer instrumentation helpers built on metrics + tracing.

These wrap the two side-effecting concerns (record a metric, open a span) into
one context manager so call sites in the pipeline stay a single ``with`` line.
They are behavior-preserving: timing and span creation never alter, suppress, or
depend on what the wrapped code returns or raises.
"""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Iterator

from plagiarism_engine.observability import metrics as _metrics
from plagiarism_engine.observability import tracing as _tracing

__all__ = ["observe_stage"]


@contextmanager
def observe_stage(stage: str) -> Iterator[None]:
    """Time ``stage`` into the stage-latency histogram and open a trace span.

    Uses a ``try``/``finally`` so the latency is always recorded, and never
    swallows an exception raised by the wrapped block.
    """

    start = time.perf_counter()
    with _tracing.start_span(f"pipeline.{stage}"):
        try:
            yield
        finally:
            _metrics.observe_stage_latency(stage, time.perf_counter() - start)
