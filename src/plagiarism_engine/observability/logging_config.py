"""Shared structured-logging setup for every entrypoint.

The library never configures logging on import. An entrypoint (the CLI, the
batch runner via the CLI, or the ASGI server lifespan) calls
:func:`configure_logging` exactly once to install a single stream handler on the
root logger. The handler renders either newline-delimited JSON (production
default) or a compact human-readable line, and every record is annotated with
the current correlation id via :class:`CorrelationIdFilter`.

Leak-safety: this module only ever formats a record's own fields. It never
introspects request/document payloads, so wiring it up cannot cause suspicious
or source text to be logged -- callers remain responsible for never passing
text into a log message, which the pipeline/batch call sites uphold.
"""

from __future__ import annotations

import datetime as _datetime
import json
import logging
from typing import Any, Final

from plagiarism_engine.observability.context import get_correlation_id
from plagiarism_engine.settings import ObservabilitySettings, default_settings

__all__ = [
    "CorrelationIdFilter",
    "JsonLogFormatter",
    "configure_logging",
    "get_logger",
]

_CORRELATION_ATTR: Final[str] = "correlation_id"
_MISSING_CORRELATION: Final[str] = "-"

# Marker attribute stamped on every handler ``configure_logging`` installs so a
# ``force=True`` reconfigure can remove exactly the handlers this function added
# previously -- in both text and JSON modes -- without touching unrelated
# handlers a host application may have attached to the root logger.
_MANAGED_HANDLER_ATTR: Final[str] = "_plagengine_managed"

# Attributes present on every stdlib LogRecord; everything else a caller adds
# via ``extra=`` is treated as a structured field and included in JSON output.
_RESERVED_RECORD_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "taskName", "correlation_id", "message",
    }
)

# Set once configure_logging succeeds so repeated calls (e.g. CLI then a nested
# entrypoint) do not stack duplicate handlers on the root logger.
_CONFIGURED: bool = False


class CorrelationIdFilter(logging.Filter):
    """Annotate every record with the active correlation id.

    Installed on the shared handler by :func:`configure_logging`, but also
    usable standalone (e.g. a test can attach it to pytest's caplog handler) so
    that ``record.correlation_id`` is always populated.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, _CORRELATION_ATTR):
            record.correlation_id = get_correlation_id() or _MISSING_CORRELATION
        return True


class JsonLogFormatter(logging.Formatter):
    """Render a log record as a single-line JSON object.

    The output is deterministic (sorted keys) and always includes a UTC ISO-8601
    timestamp, level, logger name, message, and correlation id. Structured
    fields supplied via ``logging`` ``extra=`` are merged in; exception info is
    rendered into a ``"exception"`` string field when present.
    """

    def format(self, record: logging.LogRecord) -> str:
        timestamp = _datetime.datetime.fromtimestamp(
            record.created, tz=_datetime.timezone.utc
        ).isoformat()
        payload: dict[str, Any] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": getattr(record, _CORRELATION_ATTR, _MISSING_CORRELATION),
        }
        for key, value in record.__dict__.items():
            if key in _RESERVED_RECORD_ATTRS or key.startswith("_"):
                continue
            payload[key] = _coerce_jsonable(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        return json.dumps(payload, sort_keys=True, default=str)


def _coerce_jsonable(value: Any) -> Any:
    """Best-effort convert an ``extra=`` field to a JSON-serialisable value."""

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_coerce_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _coerce_jsonable(item) for key, item in value.items()}
    return str(value)


def _build_handler(observability: ObservabilitySettings) -> logging.Handler:
    handler = logging.StreamHandler()
    setattr(handler, _MANAGED_HANDLER_ATTR, True)
    handler.addFilter(CorrelationIdFilter())
    if observability.log_format.strip().casefold() == "text":
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s [%(correlation_id)s] %(message)s"
            )
        )
    else:
        handler.setFormatter(JsonLogFormatter())
    return handler


def configure_logging(
    observability: ObservabilitySettings | None = None,
    *,
    force: bool = False,
) -> None:
    """Install the shared structured-logging handler on the root logger.

    Idempotent by default: after the first successful call subsequent calls are
    ignored so entrypoints can each call it without stacking handlers. Pass
    ``force=True`` to reconfigure (used only by tests).

    Args:
        observability: Settings override. Defaults to the shared
            ``default_settings.observability`` group.
        force: Reconfigure even if logging was already configured.
    """

    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    resolved = observability or default_settings.observability
    level = logging.getLevelName(resolved.log_level.strip().upper())
    if not isinstance(level, int):
        level = logging.INFO

    root = logging.getLogger()
    if force:
        # Remove only the handlers a previous configure_logging call installed
        # (identified by the marker attribute), regardless of text/JSON
        # formatter, so a force reconfigure leaves exactly one managed handler.
        # Handlers a host application attached are left untouched.
        for existing in list(root.handlers):
            if getattr(existing, _MANAGED_HANDLER_ATTR, False):
                root.removeHandler(existing)

    root.addHandler(_build_handler(resolved))
    root.setLevel(level)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger. A thin wrapper kept for call-site symmetry."""

    return logging.getLogger(name)
