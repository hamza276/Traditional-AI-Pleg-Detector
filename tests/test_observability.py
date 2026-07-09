"""Tests for the observability layer: correlation ids, logging, metrics, tracing.

All offline. Metrics assertions check series presence and monotonic increments
(never absolute values) because the metric objects are process-global singletons
shared across the whole test session.
"""

from __future__ import annotations

import json
import logging

from plagiarism_engine.observability import (
    CorrelationIdFilter,
    JsonLogFormatter,
    bind_correlation_id,
    configure_logging,
    get_correlation_id,
    new_correlation_id,
    observe_stage,
    set_correlation_id,
)
from plagiarism_engine.observability import metrics as obs_metrics
from plagiarism_engine.observability import tracing as obs_tracing
from plagiarism_engine.settings import ObservabilitySettings


# ---------------------------------------------------------------------------
# Correlation context
# ---------------------------------------------------------------------------


def test_correlation_id_absent_by_default() -> None:
    assert get_correlation_id() is None


def test_bind_correlation_id_sets_and_restores() -> None:
    assert get_correlation_id() is None
    with bind_correlation_id("abc") as cid:
        assert cid == "abc"
        assert get_correlation_id() == "abc"
        with bind_correlation_id() as nested:
            assert nested != "abc"
            assert get_correlation_id() == nested
        assert get_correlation_id() == "abc"
    assert get_correlation_id() is None


def test_new_correlation_id_is_unique_hex() -> None:
    first, second = new_correlation_id(), new_correlation_id()
    assert first != second
    assert len(first) == 32 and all(c in "0123456789abcdef" for c in first)


def test_set_correlation_id_token_roundtrip() -> None:
    token = set_correlation_id("xyz")
    try:
        assert get_correlation_id() == "xyz"
    finally:
        from plagiarism_engine.observability.context import clear_correlation_id

        clear_correlation_id(token)
    assert get_correlation_id() is None


# ---------------------------------------------------------------------------
# Structured logging
# ---------------------------------------------------------------------------


def test_correlation_filter_annotates_record() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hi", None, None)
    with bind_correlation_id("cid-123"):
        assert CorrelationIdFilter().filter(record) is True
        assert record.correlation_id == "cid-123"


def test_correlation_filter_placeholder_when_absent() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hi", None, None)
    assert get_correlation_id() is None
    CorrelationIdFilter().filter(record)
    assert record.correlation_id == "-"


def test_json_formatter_emits_expected_fields() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord("mylogger", logging.WARNING, __file__, 10, "boom", None, None)
    record.correlation_id = "cid-42"
    record.event = "unit_test"
    record.count = 7
    line = formatter.format(record)
    payload = json.loads(line)
    assert payload["level"] == "WARNING"
    assert payload["logger"] == "mylogger"
    assert payload["message"] == "boom"
    assert payload["correlation_id"] == "cid-42"
    assert payload["event"] == "unit_test"
    assert payload["count"] == 7
    assert payload["timestamp"].endswith("+00:00")


def test_json_formatter_includes_exception() -> None:
    formatter = JsonLogFormatter()
    try:
        raise ValueError("inner")
    except ValueError:
        import sys

        record = logging.LogRecord(
            "t", logging.ERROR, __file__, 1, "failed", None, sys.exc_info()
        )
    payload = json.loads(formatter.format(record))
    assert "exception" in payload
    assert "ValueError" in payload["exception"]


def test_configure_logging_is_idempotent() -> None:
    root = logging.getLogger()
    configure_logging(ObservabilitySettings(log_level="INFO", log_format="json"), force=True)
    after_first = len(root.handlers)
    configure_logging(ObservabilitySettings(log_level="INFO", log_format="json"))
    assert len(root.handlers) == after_first  # second call is a no-op


def test_configure_logging_text_format(capsys) -> None:
    configure_logging(ObservabilitySettings(log_level="INFO", log_format="text"), force=True)
    logging.getLogger("plagiarism_engine.test").info("hello-text")
    err = capsys.readouterr().err
    assert "hello-text" in err
    # Reset back to JSON so later tests/log output stays in the default shape.
    configure_logging(ObservabilitySettings(log_format="json"), force=True)


# --- SEC-6: force reconfigure must not stack duplicate handlers -------------

_MANAGED_ATTR = "_plagengine_managed"


def _managed_handlers() -> list[logging.Handler]:
    return [h for h in logging.getLogger().handlers if getattr(h, _MANAGED_ATTR, False)]


def test_configure_logging_text_mode_force_twice_installs_single_handler() -> None:
    """SEC-6: two force reconfigures in text mode leave exactly one managed handler."""
    root = logging.getLogger()
    saved = list(root.handlers)
    try:
        root.handlers.clear()
        text = ObservabilitySettings(log_level="INFO", log_format="text")
        configure_logging(text, force=True)
        configure_logging(text, force=True)
        assert len(_managed_handlers()) == 1
    finally:
        root.handlers[:] = saved
        configure_logging(ObservabilitySettings(log_format="json"), force=True)


def test_configure_logging_text_mode_force_twice_does_not_double_emit(capsys) -> None:
    """SEC-6: a single log line is emitted once, not once per stacked handler."""
    root = logging.getLogger()
    saved = list(root.handlers)
    try:
        root.handlers.clear()
        text = ObservabilitySettings(log_level="INFO", log_format="text")
        configure_logging(text, force=True)
        configure_logging(text, force=True)
        logging.getLogger("plagiarism_engine.test").info("sec6-once")
        err = capsys.readouterr().err
        assert err.count("sec6-once") == 1
    finally:
        root.handlers[:] = saved
        configure_logging(ObservabilitySettings(log_format="json"), force=True)


def test_configure_logging_json_mode_force_twice_installs_single_handler() -> None:
    """SEC-6: idempotency also holds in JSON mode (the previously-covered path)."""
    root = logging.getLogger()
    saved = list(root.handlers)
    try:
        root.handlers.clear()
        js = ObservabilitySettings(log_level="INFO", log_format="json")
        configure_logging(js, force=True)
        configure_logging(js, force=True)
        assert len(_managed_handlers()) == 1
    finally:
        root.handlers[:] = saved
        configure_logging(ObservabilitySettings(log_format="json"), force=True)


def test_configure_logging_force_preserves_host_attached_handler() -> None:
    """SEC-6: a handler a host app attached is never removed by a force reconfigure."""
    root = logging.getLogger()
    saved = list(root.handlers)
    host_handler = logging.NullHandler()
    try:
        root.handlers.clear()
        root.addHandler(host_handler)
        configure_logging(ObservabilitySettings(log_format="text"), force=True)
        configure_logging(ObservabilitySettings(log_format="json"), force=True)
        assert host_handler in root.handlers
        assert len(_managed_handlers()) == 1
    finally:
        root.handlers[:] = saved
        configure_logging(ObservabilitySettings(log_format="json"), force=True)


# ---------------------------------------------------------------------------
# Metrics (prometheus_client is installed in the dev/test env)
# ---------------------------------------------------------------------------


def test_metrics_available_in_test_env() -> None:
    assert obs_metrics.metrics_available() is True


def test_metrics_render_contains_recorded_series() -> None:
    obs_metrics.observe_http_request(
        method="POST", route="/api/v1/scan", status=200, duration_seconds=0.01
    )
    obs_metrics.observe_stage_latency("stage1", 0.02)
    obs_metrics.record_verdict("high")
    obs_metrics.record_batch_documents(succeeded=3, failed=1)
    obs_metrics.record_batch_throughput(12.5)
    obs_metrics.record_cache_lookup(hits=4, misses=2)
    obs_metrics.record_error(component="unit", error_type="ValueError")

    body, content_type = obs_metrics.render_latest()
    text = body.decode("utf-8")
    assert "text/plain" in content_type
    for series in (
        "plagengine_http_requests_total",
        "plagengine_pipeline_stage_duration_seconds",
        "plagengine_verdicts_total",
        "plagengine_batch_documents_total",
        "plagengine_batch_documents_per_second",
        "plagengine_embedding_cache_lookups_total",
        "plagengine_errors_total",
    ):
        assert series in text, series


def test_metrics_counter_increments() -> None:
    from prometheus_client import REGISTRY

    def verdict_total(band: str) -> float:
        value = REGISTRY.get_sample_value(
            "plagengine_verdicts_total", {"verdict": band}
        )
        return value or 0.0

    before = verdict_total("critical")
    obs_metrics.record_verdict("critical")
    assert verdict_total("critical") == before + 1


def test_metrics_zero_counts_are_noops() -> None:
    # Should not raise and should not create spurious label series.
    obs_metrics.record_batch_documents(succeeded=0, failed=0)
    obs_metrics.record_cache_lookup(hits=0, misses=0)


def test_observe_stage_records_and_reraises() -> None:
    with observe_stage("stageX"):
        pass  # normal completion records latency

    import pytest

    with pytest.raises(RuntimeError):
        with observe_stage("stageY"):
            raise RuntimeError("boom")  # must propagate, not be swallowed


# ---------------------------------------------------------------------------
# Tracing (OpenTelemetry extra is intentionally NOT installed -> no-op path)
# ---------------------------------------------------------------------------


def test_tracing_disabled_by_default() -> None:
    assert obs_tracing.configure_tracing(ObservabilitySettings(tracing_enabled=False)) is False
    assert obs_tracing.tracing_active() is False


def test_tracing_enabled_without_sdk_is_noop() -> None:
    # otel is not in the dev extra, so configure_tracing must degrade gracefully.
    result = obs_tracing.configure_tracing(
        ObservabilitySettings(tracing_enabled=True, tracing_exporter="none")
    )
    assert result is False
    assert obs_tracing.tracing_active() is False


def test_start_span_noop_yields() -> None:
    with obs_tracing.start_span("noop-span", attr="value"):
        pass  # no exception, no tracer required
