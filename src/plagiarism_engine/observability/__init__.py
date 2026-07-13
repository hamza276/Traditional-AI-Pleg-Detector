"""Observability: structured logging, Prometheus metrics, and optional tracing.

Additive and default-safe. Importing this package configures nothing and pulls
in no heavy dependency: structured logging is installed only when an entrypoint
calls :func:`configure_logging`; metrics recording is a no-op unless
``prometheus_client`` is installed; tracing is OFF unless explicitly enabled and
the OpenTelemetry SDK is present.
"""

from __future__ import annotations

from plagiarism_engine.observability.context import (
    bind_correlation_id,
    get_correlation_id,
    new_correlation_id,
    set_correlation_id,
)
from plagiarism_engine.observability.instrumentation import observe_stage
from plagiarism_engine.observability.logging_config import (
    CorrelationIdFilter,
    JsonLogFormatter,
    configure_logging,
    get_logger,
)
from plagiarism_engine.observability.tracing import configure_tracing

__all__ = [
    "CorrelationIdFilter",
    "JsonLogFormatter",
    "bind_correlation_id",
    "configure_logging",
    "configure_tracing",
    "get_correlation_id",
    "get_logger",
    "new_correlation_id",
    "observe_stage",
    "set_correlation_id",
]
