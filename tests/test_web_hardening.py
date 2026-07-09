"""Integration tests for the hardened web app assembled by create_app().

Covers the /metrics endpoint, correlation-id propagation (including into the
pipeline worker thread), security headers on real responses, and confirms the
pre-existing size-limit + leak-safety guarantees still hold underneath the new
middleware stack. Auth/rate-limit/CORS unit behavior lives in their own files;
here we prove one end-to-end path each on the real /api/v1/scan route.
"""

from __future__ import annotations

import logging
import time

from fastapi.testclient import TestClient
import jwt

import plagiarism_engine.web as web
from plagiarism_engine.observability import CorrelationIdFilter
from plagiarism_engine.settings import (
    ObservabilitySettings,
    PlagEngineSettings,
    SecuritySettings,
)

_SECRET = "hardening-secret-key-0123456789-abcdefgh"
_SHORT = "alpha beta gamma delta epsilon"
_COPY = "the quick brown fox jumps over the lazy dog " * 10


def _settings(**groups) -> PlagEngineSettings:
    return PlagEngineSettings().model_copy(update=groups)


def _det_body(**extra) -> dict:
    body = {"suspicious_text": _SHORT, "source_texts": [_SHORT], "engine": "deterministic"}
    body.update(extra)
    return body


# ---------------------------------------------------------------------------
# /metrics
# ---------------------------------------------------------------------------


def test_metrics_endpoint_exposes_series_after_real_scan() -> None:
    client = TestClient(web.app)
    # A real-engine scan populates http + per-stage + verdict series.
    response = client.post(
        "/api/v1/scan", json={"suspicious_text": _COPY, "source_texts": [_COPY]}
    )
    assert response.status_code == 200

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    text = metrics.text
    assert "plagengine_http_requests_total" in text
    assert "plagengine_pipeline_stage_duration_seconds" in text
    assert "plagengine_verdicts_total" in text


def test_app_lifespan_configures_and_serves() -> None:
    # Entering the client as a context manager runs the ASGI lifespan startup
    # (configure_logging + configure_tracing), exercising that path and proving
    # the app still serves under the real startup/shutdown flow.
    app = web.create_app(
        settings=_settings(observability=ObservabilitySettings(log_format="text"))
    )
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200


def test_metrics_route_absent_when_disabled() -> None:
    app = web.create_app(
        settings=_settings(observability=ObservabilitySettings(metrics_enabled=False))
    )
    client = TestClient(app)
    assert client.get("/metrics").status_code == 404


def test_metrics_require_auth_guards_endpoint() -> None:
    app = web.create_app(
        settings=_settings(
            observability=ObservabilitySettings(metrics_require_auth=True),
            security=SecuritySettings(auth_enabled=True, api_keys="mk"),
        )
    )
    client = TestClient(app)
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "mk"}).status_code == 200


# ---------------------------------------------------------------------------
# Correlation id
# ---------------------------------------------------------------------------


def test_correlation_header_generated_and_echoed() -> None:
    client = TestClient(web.app)
    response = client.get("/api/v1/health")
    generated = response.headers.get("X-Correlation-ID")
    assert generated and len(generated) == 32

    supplied = "caller-supplied-correlation-id"
    echoed = client.get("/api/v1/health", headers={"X-Correlation-ID": supplied})
    assert echoed.headers.get("X-Correlation-ID") == supplied


def test_correlation_id_flows_into_pipeline_log(caplog) -> None:
    client = TestClient(web.app)
    supplied = "trace-into-pipeline-123"
    caplog.handler.addFilter(CorrelationIdFilter())
    try:
        with caplog.at_level(logging.INFO, logger="plagiarism_engine.orchestration"):
            response = client.post(
                "/api/v1/scan",
                json={"suspicious_text": _COPY, "source_texts": [_COPY]},
                headers={"X-Correlation-ID": supplied},
            )
        assert response.status_code == 200
        completion = [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "plagiarism_check"
        ]
        assert completion, "pipeline completion log not captured"
        assert completion[-1].correlation_id == supplied
    finally:
        caplog.handler.removeFilter(caplog.handler.filters[-1])


# ---------------------------------------------------------------------------
# Security headers on the real app
# ---------------------------------------------------------------------------


def test_real_app_sets_security_headers() -> None:
    client = TestClient(web.app)
    response = client.get("/api/v1/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


# ---------------------------------------------------------------------------
# Regression: size limit + leak-safety hold under the new stack
# ---------------------------------------------------------------------------


def test_size_limit_still_returns_413_with_correlation_header(monkeypatch) -> None:
    monkeypatch.setenv("PLAGIARISM_ENGINE_MAX_REQUEST_BYTES", "50")
    client = TestClient(web.app)
    response = client.post(
        "/api/v1/scan",
        json={"suspicious_text": _COPY, "source_texts": [_COPY]},
    )
    assert response.status_code == 413
    assert response.json() == {"detail": "Payload too large."}
    # Error responses remain traceable.
    assert response.headers.get("X-Correlation-ID")


def test_leak_safety_holds_with_new_stack(monkeypatch, caplog) -> None:
    client = TestClient(web.app, raise_server_exceptions=False)
    secret = "secret suspicious document body under hardened stack"

    def broken_runner(**_kwargs: object) -> object:
        raise RuntimeError(f"pipeline failed while processing {secret}")

    monkeypatch.setattr(web, "_run_real_pipeline", broken_runner)

    response = client.post(
        "/api/v1/scan",
        json={"suspicious_text": secret, "source_texts": ["source text"]},
    )
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert secret not in response.text
    assert secret not in caplog.text


# ---------------------------------------------------------------------------
# Regression (SEC-5): unhandled 500 responses keep the correlation id and stay
# leak-safe. Before the fix the bind_correlation_id context unwound before the
# outer ServerErrorMiddleware built the 500, dropping X-Correlation-ID exactly
# when tracing matters most.
# ---------------------------------------------------------------------------


def _install_broken_runner(monkeypatch, secret: str) -> None:
    def broken_runner(**_kwargs: object) -> object:
        raise RuntimeError(f"pipeline failed while processing {secret}")

    monkeypatch.setattr(web, "_run_real_pipeline", broken_runner)


def test_unhandled_500_generates_correlation_header(monkeypatch) -> None:
    _install_broken_runner(monkeypatch, "secret body for generated-id 500")
    client = TestClient(web.app, raise_server_exceptions=False)

    response = client.post(
        "/api/v1/scan",
        json={"suspicious_text": "secret body for generated-id 500", "source_texts": ["s"]},
    )
    assert response.status_code == 500
    # No incoming id supplied -> a fresh 32-char id is generated and still echoed.
    generated = response.headers.get("X-Correlation-ID")
    assert generated is not None and len(generated) == 32


def test_unhandled_500_echoes_incoming_correlation_header(monkeypatch) -> None:
    _install_broken_runner(monkeypatch, "secret body for echoed-id 500")
    client = TestClient(web.app, raise_server_exceptions=False)

    supplied = "caller-id-through-the-500-path"
    response = client.post(
        "/api/v1/scan",
        json={"suspicious_text": "secret body for echoed-id 500", "source_texts": ["s"]},
        headers={"X-Correlation-ID": supplied},
    )
    assert response.status_code == 500
    # Precedence preserved: the incoming id wins over any generated one.
    assert response.headers.get("X-Correlation-ID") == supplied


def test_unhandled_500_stays_leak_safe_with_correlation_header(monkeypatch, caplog) -> None:
    secret = "secret suspicious text that must never leak on a 500"
    _install_broken_runner(monkeypatch, secret)
    client = TestClient(web.app, raise_server_exceptions=False)

    supplied = "trace-500-leak-safe"
    response = client.post(
        "/api/v1/scan",
        json={"suspicious_text": secret, "source_texts": ["source text"]},
        headers={"X-Correlation-ID": supplied},
    )
    assert response.status_code == 500
    # Traceable...
    assert response.headers.get("X-Correlation-ID") == supplied
    # ...without weakening obfuscation: generic body, no input text, no stack trace.
    assert response.json() == {"detail": "Internal server error."}
    assert secret not in response.text
    assert "Traceback" not in response.text
    assert "RuntimeError" not in response.text


def test_success_response_still_carries_correlation_header() -> None:
    # Success path is unchanged: generated when absent, echoed when supplied.
    client = TestClient(web.app)
    response = client.post(
        "/api/v1/scan", json={"suspicious_text": _COPY, "source_texts": [_COPY]}
    )
    assert response.status_code == 200
    generated = response.headers.get("X-Correlation-ID")
    assert generated is not None and len(generated) == 32

    supplied = "success-path-correlation-id"
    echoed = client.post(
        "/api/v1/scan",
        json={"suspicious_text": _COPY, "source_texts": [_COPY]},
        headers={"X-Correlation-ID": supplied},
    )
    assert echoed.status_code == 200
    assert echoed.headers.get("X-Correlation-ID") == supplied


# ---------------------------------------------------------------------------
# One end-to-end auth + rate-limit path on the real /scan route
# ---------------------------------------------------------------------------


def test_scan_requires_auth_when_enabled() -> None:
    app = web.create_app(
        settings=_settings(
            security=SecuritySettings(auth_enabled=True, api_keys="scan-key", jwt_secret=_SECRET)
        )
    )
    client = TestClient(app)
    assert client.post("/api/v1/scan", json=_det_body()).status_code == 401

    ok_key = client.post("/api/v1/scan", json=_det_body(), headers={"X-API-Key": "scan-key"})
    assert ok_key.status_code == 200

    token = jwt.encode({"sub": "u", "exp": int(time.time()) + 60}, _SECRET, algorithm="HS256")
    ok_jwt = client.post(
        "/api/v1/scan", json=_det_body(), headers={"Authorization": f"Bearer {token}"}
    )
    assert ok_jwt.status_code == 200


def test_scan_rate_limited_when_enabled() -> None:
    app = web.create_app(
        settings=_settings(
            security=SecuritySettings(
                rate_limit_enabled=True, rate_limit_requests=1, rate_limit_window_seconds=60
            )
        )
    )
    client = TestClient(app)
    assert client.post("/api/v1/scan", json=_det_body()).status_code == 200
    assert client.post("/api/v1/scan", json=_det_body()).status_code == 429
