"""Web error-path + CORS coverage on the hardened app.

These exercise the request-rejection branches (unsupported media type, malformed
JSON, bad multipart, oversized/undecodable uploads, invalid selectors) and the
CORS-enabled assembly path. They are fast: every case is rejected before the
detection pipeline runs.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

import plagiarism_engine.web as web
from plagiarism_engine.settings import PlagEngineSettings, SecuritySettings


def _client() -> TestClient:
    return TestClient(web.app)


# ---------------------------------------------------------------------------
# Content-type / JSON body errors
# ---------------------------------------------------------------------------


def test_unsupported_media_type_returns_415() -> None:
    response = _client().post(
        "/api/v1/scan", content=b"raw", headers={"content-type": "text/plain"}
    )
    assert response.status_code == 415


def test_malformed_json_returns_422() -> None:
    response = _client().post(
        "/api/v1/scan", content="{not valid json", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422


def test_non_mapping_json_returns_422() -> None:
    response = _client().post(
        "/api/v1/scan", json=[1, 2, 3]
    )
    assert response.status_code == 422


def test_missing_required_field_returns_422() -> None:
    response = _client().post("/api/v1/scan", json={"suspicious_text": "only this"})
    assert response.status_code == 422


def test_json_source_text_oversized_returns_413(monkeypatch) -> None:
    monkeypatch.setenv("PLAGIARISM_ENGINE_MAX_INPUT_BYTES", "20")
    response = _client().post(
        "/api/v1/scan",
        json={"suspicious_text": "ok", "source_texts": ["x" * 5000]},
    )
    assert response.status_code == 413


# ---------------------------------------------------------------------------
# Multipart errors
# ---------------------------------------------------------------------------


def test_multipart_missing_suspicious_file_returns_422() -> None:
    response = _client().post(
        "/api/v1/scan",
        files=[("source_files", ("s.txt", b"alpha beta", "text/plain"))],
    )
    assert response.status_code == 422


def test_multipart_missing_source_files_returns_422() -> None:
    response = _client().post(
        "/api/v1/scan",
        files=[("suspicious_file", ("s.txt", b"alpha beta", "text/plain"))],
    )
    assert response.status_code == 422


def test_multipart_empty_upload_returns_422() -> None:
    response = _client().post(
        "/api/v1/scan",
        files=[
            ("suspicious_file", ("s.txt", b"", "text/plain")),
            ("source_files", ("src.txt", b"alpha", "text/plain")),
        ],
    )
    assert response.status_code == 422


def test_multipart_non_utf8_upload_returns_422() -> None:
    response = _client().post(
        "/api/v1/scan",
        files=[
            ("suspicious_file", ("s.txt", b"\xff\xfe\x00bad", "application/octet-stream")),
            ("source_files", ("src.txt", b"alpha", "text/plain")),
        ],
    )
    assert response.status_code == 422


def test_multipart_oversized_upload_returns_413(monkeypatch) -> None:
    monkeypatch.setenv("PLAGIARISM_ENGINE_MAX_INPUT_BYTES", "16")
    response = _client().post(
        "/api/v1/scan",
        files=[
            ("suspicious_file", ("s.txt", b"x" * 5000, "text/plain")),
            ("source_files", ("src.txt", b"alpha", "text/plain")),
        ],
    )
    assert response.status_code == 413


def test_multipart_invalid_strictness_returns_422() -> None:
    response = _client().post(
        "/api/v1/scan",
        data={"strictness": "balanced", "engine": "deterministic"},
        files=[
            ("suspicious_file", ("s.txt", b"alpha beta", "text/plain")),
            ("source_files", ("src.txt", b"alpha beta", "text/plain")),
        ],
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# CORS assembled on the real app
# ---------------------------------------------------------------------------


def test_cors_enabled_on_real_app_preflight() -> None:
    app = web.create_app(
        settings=PlagEngineSettings().model_copy(
            update={
                "security": SecuritySettings(
                    cors_enabled=True, cors_allow_origins="https://ui.example.com"
                )
            }
        )
    )
    client = TestClient(app)
    response = client.options(
        "/api/v1/scan",
        headers={
            "Origin": "https://ui.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.headers.get("access-control-allow-origin") == "https://ui.example.com"
