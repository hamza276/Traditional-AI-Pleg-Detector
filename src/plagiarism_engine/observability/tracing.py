"""Optional OpenTelemetry tracing -- default OFF, no-op unless explicitly enabled.

Tracing is a pure no-op in three cases, any of which is enough:

* ``observability.tracing_enabled`` is ``False`` (the default);
* the OpenTelemetry SDK is not installed;
* :func:`configure_tracing` was never called.

This guarantees CI never needs a collector and importing this module is free.
The OpenTelemetry packages are imported lazily inside :func:`configure_tracing`
so they remain an optional extra (``pip install plagiarism-engine[otel]``).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from plagiarism_engine.settings import ObservabilitySettings, default_settings

__all__ = ["configure_tracing", "start_span", "tracing_active"]

# Set to the OpenTelemetry tracer only after a successful configure_tracing().
_tracer: Any | None = None


def tracing_active() -> bool:
    """Return True only when tracing has been configured and is live."""

    return _tracer is not None


def configure_tracing(observability: ObservabilitySettings | None = None) -> bool:
    """Configure a tracer provider if tracing is enabled and the SDK is present.

    Returns ``True`` when tracing became active, ``False`` otherwise (disabled by
    settings, or the OpenTelemetry SDK is not importable). Never raises on a
    missing dependency -- it degrades to a no-op.
    """

    global _tracer
    resolved = observability or default_settings.observability
    if not resolved.tracing_enabled:
        return False

    try:  # OpenTelemetry is an optional extra; absence is a graceful no-op.
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor,
            ConsoleSpanExporter,
        )
        from opentelemetry.sdk.trace.sampling import (
            ParentBasedTraceIdRatio,
        )
    except ImportError:
        return False

    resource = Resource.create({"service.name": resolved.tracing_service_name})
    provider = TracerProvider(
        resource=resource,
        sampler=ParentBasedTraceIdRatio(max(0.0, min(1.0, resolved.tracing_sample_ratio))),
    )

    exporter = _build_exporter(resolved, ConsoleSpanExporter)
    if exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("plagiarism_engine")
    return True


def _build_exporter(observability: ObservabilitySettings, console_exporter: Any) -> Any | None:
    """Return a span exporter per settings, or ``None`` for the "none" exporter."""

    exporter_kind = observability.tracing_exporter.strip().casefold()
    if exporter_kind == "console":
        return console_exporter()
    if exporter_kind == "otlp":
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
        except ImportError:
            return None
        endpoint = observability.tracing_otlp_endpoint.strip()
        return OTLPSpanExporter(endpoint=endpoint) if endpoint else OTLPSpanExporter()
    # "none" (or anything unrecognised): a provider with no exporter -- spans are
    # created (useful for context propagation) but shipped nowhere.
    return None


@contextmanager
def start_span(name: str, **attributes: Any) -> Iterator[None]:
    """Open a span named ``name`` when tracing is active, else a no-op block."""

    if _tracer is None:
        yield
        return
    with _tracer.start_as_current_span(name) as span:  # pragma: no cover - needs SDK
        for key, value in attributes.items():
            span.set_attribute(key, value)
        yield


def _reset_for_tests() -> None:
    """Drop any configured tracer. Test-only helper; not part of the public API."""

    global _tracer
    _tracer = None
