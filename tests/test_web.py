"""FastAPI integration and security tests for the web adapter."""

from __future__ import annotations

import threading
from collections.abc import Callable

from fastapi.testclient import TestClient

import plagiarism_engine.web as web


def test_health_returns_schema_metadata() -> None:
    client = TestClient(web.app)

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "plagiarism-engine"
    assert payload["strictness_levels"] == ["lenient", "standard", "strict"]
    assert payload["feature_schema"]["feature_count"] == 29
    assert len(payload["feature_schema"]["feature_names"]) == 29


def test_json_scan_returns_stage6_shaped_response() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": "alpha beta gamma delta epsilon",
            "source_texts": ["alpha beta gamma delta epsilon"],
            "strictness": "standard",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["strictness"] == "standard"
    # Real Stage 1-3 pipeline runs by default (see test_web_real_engine.py for
    # the deterministic "engine": "deterministic" smoke opt-in).
    assert payload["diagnostics"]["runner_mode"] == "real_pipeline"
    assert payload["diagnostics"]["feature_count"] == 29
    assert len(payload["feature_vector"]) == 29
    assert 0.0 <= payload["probability"] <= 1.0


def test_scan_rejects_invalid_strictness_without_balanced_contract() -> None:
    client = TestClient(web.app)
    secret_text = "do not echo this raw document text"

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": secret_text,
            "source_texts": ["source text"],
            "strictness": "BALANCED",
        },
    )

    assert response.status_code == 422
    body = response.text
    assert "BALANCED" not in body
    assert secret_text not in body


def test_scan_rejects_invalid_json_structure() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": "valid text",
            "source_texts": "not-a-list",
            "strictness": "standard",
        },
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid request payload."}


def test_multipart_scan_uses_to_thread_for_pipeline(monkeypatch: object) -> None:
    client = TestClient(web.app)
    observed: dict[str, int | bool] = {"called": False}
    original_to_thread = web.asyncio.to_thread

    async def spy_to_thread(
        func: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        observed["called"] = True
        observed["caller_thread"] = threading.get_ident()

        def wrapped() -> object:
            observed["worker_thread"] = threading.get_ident()
            return func(*args, **kwargs)

        return await original_to_thread(wrapped)

    monkeypatch.setattr(web.asyncio, "to_thread", spy_to_thread)

    response = client.post(
        "/api/v1/scan",
        data={"strictness": "standard"},
        files=[
            (
                "suspicious_file",
                ("suspicious.txt", b"alpha beta gamma delta", "text/plain"),
            ),
            (
                "source_files",
                ("source.txt", b"alpha beta gamma delta", "text/plain"),
            ),
        ],
    )

    assert response.status_code == 200
    assert observed["called"] is True
    assert observed["worker_thread"] != observed["caller_thread"]


def test_json_payload_size_limit_returns_413() -> None:
    client = TestClient(web.app)
    oversized_text = "x" * (web.DEFAULT_MAX_INPUT_BYTES + 1)

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": oversized_text,
            "source_texts": ["short source"],
            "strictness": "standard",
        },
    )

    assert response.status_code == 413
    assert response.json() == {"detail": "Payload too large."}
    assert oversized_text[:100] not in response.text


def test_multipart_payload_size_limit_returns_413() -> None:
    client = TestClient(web.app)
    oversized_bytes = b"x" * (web.DEFAULT_MAX_INPUT_BYTES + 1)

    response = client.post(
        "/api/v1/scan",
        data={"strictness": "standard"},
        files=[
            (
                "suspicious_file",
                ("suspicious.txt", oversized_bytes, "text/plain"),
            ),
            (
                "source_files",
                ("source.txt", b"short source", "text/plain"),
            ),
        ],
    )

    assert response.status_code == 413
    assert response.json() == {"detail": "Payload too large."}


def test_runtime_exceptions_are_obfuscated(monkeypatch: object, caplog: object) -> None:
    """A raised exception on the default (real pipeline) path must still be
    obfuscated into a generic 500 without leaking document text or logs."""
    client = TestClient(web.app, raise_server_exceptions=False)
    secret_text = "secret suspicious document body"

    def broken_runner(**_kwargs: object) -> object:
        raise RuntimeError(f"pipeline failed while processing {secret_text}")

    # The real pipeline is the default path as of this request (no "engine"
    # field), so it -- not run_deterministic_pipeline -- is what must be
    # patched for this request to actually exercise the failure path.
    monkeypatch.setattr(web, "_run_real_pipeline", broken_runner)

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": secret_text,
            "source_texts": ["source text"],
            "strictness": "standard",
        },
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert secret_text not in response.text
    assert secret_text not in caplog.text
