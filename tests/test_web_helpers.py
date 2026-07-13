"""Direct unit tests for web.py's synchronous/handler helpers.

These call the helpers directly (in the test's own thread) rather than through
the TestClient portal, so the branches are traced deterministically. They cover
the numeric-coercion, env-parsing, size-validation, and sanitised-error paths.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from fastapi import HTTPException, status
import numpy as np
import pytest

import plagiarism_engine.web as web


# ---------------------------------------------------------------------------
# _rounded_float
# ---------------------------------------------------------------------------


def test_rounded_float_numpy_integer() -> None:
    assert web._rounded_float(np.int64(5)) == 5.0


def test_rounded_float_numpy_floating() -> None:
    assert web._rounded_float(np.float32(1.5)) == 1.5


def test_rounded_float_plain_number() -> None:
    assert web._rounded_float(2) == 2.0
    assert web._rounded_float(3.14159265) == 3.141593  # rounded to 6 digits


def test_rounded_float_other_type_falls_back_to_float() -> None:
    # A non-numpy, non-(int|float) numeric-like value hits the final else branch.
    assert web._rounded_float("4.5") == 4.5


def test_rounded_float_rejects_non_finite() -> None:
    with pytest.raises(ValueError):
        web._rounded_float(float("inf"))
    with pytest.raises(ValueError):
        web._rounded_float(float("nan"))


# ---------------------------------------------------------------------------
# _route_label (bounded metric-label cardinality on unmatched routes) [SEC-2]
# ---------------------------------------------------------------------------


def _route_request(route_path: str | None, url_path: str) -> SimpleNamespace:
    scope: dict[str, object] = {}
    if route_path is not None:
        scope["route"] = SimpleNamespace(path=route_path)
    return SimpleNamespace(scope=scope, url=SimpleNamespace(path=url_path))


def test_route_label_matched_route_uses_templated_path() -> None:
    # A normal matched route keeps its templated path label, unchanged.
    request = _route_request("/api/v1/scan", "/api/v1/scan")
    assert web._route_label(request) == "/api/v1/scan"


def test_route_label_unmatched_route_uses_sentinel_not_raw_path() -> None:
    # A request that matched no route must not leak its raw path into the label.
    request = _route_request(None, "/does/not/exist/abc123")
    assert web._route_label(request) == "<unmatched>"


def test_route_label_distinct_unmatched_paths_collapse_to_one_series() -> None:
    # Many unique unknown paths all yield the single bounded sentinel series.
    labels = {
        web._route_label(_route_request(None, f"/attacker/path/{i}")) for i in range(1000)
    }
    assert labels == {"<unmatched>"}


# ---------------------------------------------------------------------------
# _positive_int_env
# ---------------------------------------------------------------------------


def test_positive_int_env_default_when_unset(monkeypatch) -> None:
    monkeypatch.delenv("PLAGENGINE_TEST_INT", raising=False)
    assert web._positive_int_env("PLAGENGINE_TEST_INT", 42) == 42


def test_positive_int_env_invalid_returns_default(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_TEST_INT", "not-an-int")
    assert web._positive_int_env("PLAGENGINE_TEST_INT", 7) == 7


def test_positive_int_env_non_positive_returns_default(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_TEST_INT", "-3")
    assert web._positive_int_env("PLAGENGINE_TEST_INT", 9) == 9


def test_positive_int_env_valid(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_TEST_INT", "123")
    assert web._positive_int_env("PLAGENGINE_TEST_INT", 9) == 123


# ---------------------------------------------------------------------------
# _validate_text_input_size
# ---------------------------------------------------------------------------


def test_validate_text_input_size_rejects_oversized() -> None:
    with pytest.raises(HTTPException) as excinfo:
        web._validate_text_input_size("x" * 100, max_bytes=10)
    assert excinfo.value.status_code == status.HTTP_413_REQUEST_ENTITY_TOO_LARGE


def test_validate_text_input_size_allows_within_limit() -> None:
    web._validate_text_input_size("short", max_bytes=1000)  # no raise


# ---------------------------------------------------------------------------
# Error handlers (async, but run in the test thread -> deterministic tracing)
# ---------------------------------------------------------------------------


def test_request_validation_handler_returns_sanitised_422() -> None:
    response = asyncio.run(web.request_validation_exception_handler(None, None))
    assert response.status_code == 422


def test_http_exception_handler_passes_through_headers() -> None:
    exc = HTTPException(status_code=401, detail="nope", headers={"WWW-Authenticate": "Bearer"})
    response = asyncio.run(web.http_exception_handler(None, exc))
    assert response.status_code == 401
    assert response.headers.get("WWW-Authenticate") == "Bearer"


def test_http_exception_handler_non_string_detail() -> None:
    exc = HTTPException(status_code=400, detail={"structured": "detail"})
    response = asyncio.run(web.http_exception_handler(None, exc))
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# enforce_total_request_size (invalid + oversized Content-Length branches)
# ---------------------------------------------------------------------------


def _fake_request(method: str, content_length: str | None) -> SimpleNamespace:
    headers: dict[str, str] = {}
    if content_length is not None:
        headers["content-length"] = content_length
    return SimpleNamespace(method=method, headers=headers)


def test_enforce_size_rejects_invalid_content_length() -> None:
    async def _call_next(_request):  # pragma: no cover - not reached on this path
        return "unused"

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            web.enforce_total_request_size(_fake_request("POST", "not-a-number"), _call_next)
        )
    assert excinfo.value.status_code == status.HTTP_400_BAD_REQUEST


def test_enforce_size_rejects_oversized_content_length(monkeypatch) -> None:
    monkeypatch.setenv("PLAGIARISM_ENGINE_MAX_REQUEST_BYTES", "10")

    async def _call_next(_request):  # pragma: no cover - not reached on this path
        return "unused"

    response = asyncio.run(
        web.enforce_total_request_size(_fake_request("POST", "1000000"), _call_next)
    )
    assert response.status_code == status.HTTP_413_REQUEST_ENTITY_TOO_LARGE


def test_enforce_size_passes_through_small_request() -> None:
    async def _call_next(_request):
        return "passed-through"

    result = asyncio.run(
        web.enforce_total_request_size(_fake_request("POST", "5"), _call_next)
    )
    assert result == "passed-through"


def test_enforce_size_ignores_get_requests() -> None:
    async def _call_next(_request):
        return "get-ok"

    result = asyncio.run(
        web.enforce_total_request_size(_fake_request("GET", None), _call_next)
    )
    assert result == "get-ok"


# ---------------------------------------------------------------------------
# Correlation id on unhandled 500 responses [SEC-5]
#
# The 500 handler runs in Starlette's outer ServerErrorMiddleware, after the
# observability middleware's bind_correlation_id context has unwound, so it
# recovers the id from request.state (stashed while the context was active).
# Traced deterministically here by calling the sync helpers in-thread.
# ---------------------------------------------------------------------------


def _state_request(correlation_id: str | None) -> SimpleNamespace:
    state = SimpleNamespace()
    if correlation_id is not None:
        state.correlation_id = correlation_id
    return SimpleNamespace(url=SimpleNamespace(path="/api/v1/scan"), state=state)


def test_correlation_id_from_request_prefers_request_state() -> None:
    request = _state_request("state-bound-id")
    assert web._correlation_id_from_request(request) == "state-bound-id"


def test_correlation_id_from_request_falls_back_to_context() -> None:
    # No id stashed on state and no active context -> None (no header emitted).
    assert web._correlation_id_from_request(_state_request(None)) is None
    # With an active bound context and no state id, the context value is used.
    with web.bind_correlation_id("ctx-fallback-id") as bound:
        assert web._correlation_id_from_request(_state_request(None)) == bound


def test_error_response_uses_explicit_correlation_id_without_active_context() -> None:
    # Mirrors the 500 path: context already gone, id supplied explicitly.
    response = web._error_response(
        status_code=500, detail="Internal server error.", correlation_id="explicit-id"
    )
    assert response.headers.get(web._DEFAULT_CORRELATION_HEADER) == "explicit-id"


def test_unhandled_exception_handler_echoes_state_correlation_id() -> None:
    request = _state_request("handler-state-id")
    response = asyncio.run(web.unhandled_exception_handler(request, RuntimeError("boom")))
    assert response.status_code == 500
    assert response.headers.get(web._DEFAULT_CORRELATION_HEADER) == "handler-state-id"
