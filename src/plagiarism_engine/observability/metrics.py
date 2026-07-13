"""Prometheus metrics -- import-safe and a total no-op when the dep is absent.

``prometheus_client`` is imported lazily inside a ``try``/``except`` so this
module (and everything that imports it: the web layer, the pipeline, the batch
runner, the embedding engine) stays importable even when the package is not
installed. When it is missing every recording function becomes a cheap no-op and
:func:`render_latest` returns a small plaintext notice, so CI never needs the
dependency and the ``/metrics`` endpoint still answers 200.

Metrics are module-level singletons registered against the default
``prometheus_client`` registry, so importing this module many times (or building
many app instances) never double-registers a series.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "CONTENT_TYPE_LATEST",
    "metrics_available",
    "observe_http_request",
    "observe_stage_latency",
    "record_batch_documents",
    "record_batch_throughput",
    "record_cache_lookup",
    "record_error",
    "record_verdict",
    "render_latest",
]

_PLAINTEXT: Final[str] = "text/plain; version=0.0.4; charset=utf-8"

try:  # pragma: no cover - exercised indirectly; both branches are covered in CI
    from prometheus_client import (
        CONTENT_TYPE_LATEST as _CONTENT_TYPE_LATEST,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )

    _AVAILABLE = True
except ImportError:  # pragma: no cover - only taken when the dep is uninstalled
    _AVAILABLE = False
    _CONTENT_TYPE_LATEST = _PLAINTEXT

CONTENT_TYPE_LATEST: Final[str] = _CONTENT_TYPE_LATEST


def metrics_available() -> bool:
    """Return True when ``prometheus_client`` is importable."""

    return _AVAILABLE


if _AVAILABLE:
    _HTTP_REQUESTS = Counter(
        "plagengine_http_requests_total",
        "Total HTTP requests handled, labelled by method, route, and status.",
        ("method", "route", "status"),
    )
    _HTTP_LATENCY = Histogram(
        "plagengine_http_request_duration_seconds",
        "HTTP request latency in seconds, labelled by method and route.",
        ("method", "route"),
    )
    _STAGE_LATENCY = Histogram(
        "plagengine_pipeline_stage_duration_seconds",
        "Per-stage plagiarism-pipeline latency in seconds.",
        ("stage",),
    )
    _VERDICTS = Counter(
        "plagengine_verdicts_total",
        "Plagiarism verdicts produced, labelled by verdict band.",
        ("verdict",),
    )
    _BATCH_DOCS = Counter(
        "plagengine_batch_documents_total",
        "Batch documents processed, labelled by outcome status.",
        ("status",),
    )
    _BATCH_THROUGHPUT = Gauge(
        "plagengine_batch_documents_per_second",
        "Documents-per-second throughput of the most recent batch run.",
    )
    _CACHE_LOOKUPS = Counter(
        "plagengine_embedding_cache_lookups_total",
        "Embedding-cache lookups, labelled by hit/miss result.",
        ("result",),
    )
    _ERRORS = Counter(
        "plagengine_errors_total",
        "Errors encountered, labelled by component and error type.",
        ("component", "type"),
    )


def observe_http_request(
    *, method: str, route: str, status: int, duration_seconds: float
) -> None:
    """Record one HTTP request's count and latency."""

    if not _AVAILABLE:
        return
    _HTTP_REQUESTS.labels(method=method, route=route, status=str(status)).inc()
    _HTTP_LATENCY.labels(method=method, route=route).observe(duration_seconds)


def observe_stage_latency(stage: str, duration_seconds: float) -> None:
    """Record the wall-clock latency of one pipeline stage."""

    if not _AVAILABLE:
        return
    _STAGE_LATENCY.labels(stage=stage).observe(duration_seconds)


def record_verdict(verdict: str) -> None:
    """Increment the verdict-band distribution counter."""

    if not _AVAILABLE:
        return
    _VERDICTS.labels(verdict=verdict).inc()


def record_batch_documents(*, succeeded: int, failed: int) -> None:
    """Record per-status batch document counts for one run."""

    if not _AVAILABLE:
        return
    if succeeded:
        _BATCH_DOCS.labels(status="succeeded").inc(succeeded)
    if failed:
        _BATCH_DOCS.labels(status="failed").inc(failed)


def record_batch_throughput(documents_per_second: float) -> None:
    """Publish the throughput gauge for the most recent batch run."""

    if not _AVAILABLE:
        return
    _BATCH_THROUGHPUT.set(documents_per_second)


def record_cache_lookup(*, hits: int, misses: int) -> None:
    """Record embedding-cache hit/miss counts."""

    if not _AVAILABLE:
        return
    if hits:
        _CACHE_LOOKUPS.labels(result="hit").inc(hits)
    if misses:
        _CACHE_LOOKUPS.labels(result="miss").inc(misses)


def record_error(*, component: str, error_type: str) -> None:
    """Increment the error counter for a component/error-type pair."""

    if not _AVAILABLE:
        return
    _ERRORS.labels(component=component, type=error_type).inc()


def render_latest() -> tuple[bytes, str]:
    """Return ``(body, content_type)`` for the ``/metrics`` endpoint.

    When ``prometheus_client`` is unavailable this returns a short plaintext
    notice with a 200-friendly content type so the endpoint still answers.
    """

    if not _AVAILABLE:
        return (
            b"# prometheus_client is not installed; metrics are disabled.\n",
            _PLAINTEXT,
        )
    return generate_latest(), CONTENT_TYPE_LATEST
