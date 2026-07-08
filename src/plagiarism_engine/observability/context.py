"""Correlation-id context shared across the web, pipeline, and batch layers.

The correlation id is stored in a :class:`contextvars.ContextVar`, so it is
naturally isolated per asyncio task and per thread that sets it. Worker-pool
tasks (batch) do NOT inherit a parent context, so they bind their own id
explicitly via :func:`bind_correlation_id` -- which is the correct behavior for
a per-document trace id anyway.

Nothing here logs, imports a heavy dependency, or performs I/O; it is safe to
import from any layer.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Iterator
import uuid

__all__ = [
    "bind_correlation_id",
    "clear_correlation_id",
    "get_correlation_id",
    "new_correlation_id",
    "set_correlation_id",
]

# The absence of a correlation id is represented by ``None`` so log formatters
# can render a stable placeholder ("-") without confusing it with a real id.
_correlation_id: ContextVar[str | None] = ContextVar(
    "plagiarism_engine_correlation_id", default=None
)


def new_correlation_id() -> str:
    """Return a fresh, unique correlation id (a hex UUID4)."""

    return uuid.uuid4().hex


def get_correlation_id() -> str | None:
    """Return the correlation id bound to the current context, if any."""

    return _correlation_id.get()


def set_correlation_id(value: str | None) -> Token[str | None]:
    """Bind ``value`` as the current correlation id and return the reset token."""

    return _correlation_id.set(value)


def clear_correlation_id(token: Token[str | None]) -> None:
    """Restore the correlation id captured by ``token`` from :func:`set_correlation_id`."""

    _correlation_id.reset(token)


@contextmanager
def bind_correlation_id(value: str | None = None) -> Iterator[str]:
    """Bind a correlation id for the duration of the ``with`` block.

    When ``value`` is ``None`` (or empty) a fresh id is generated. The bound id
    is yielded so callers can echo it (e.g. into a response header). The prior
    value is always restored on exit, even if the block raises.
    """

    resolved = value or new_correlation_id()
    token = _correlation_id.set(resolved)
    try:
        yield resolved
    finally:
        _correlation_id.reset(token)
