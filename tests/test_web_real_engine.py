"""Tests for the web `engine` selector that opts into the real Stage 1-3 pipeline.

Separate from ``test_web.py`` so the pre-existing file is never touched; the
default ``engine`` behavior it exercises is unaffected by these additions.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

import plagiarism_engine.web as web


def test_json_scan_engine_real_produces_real_pipeline_runner_mode() -> None:
    client = TestClient(web.app)
    content = "the quick brown fox jumps over the lazy dog " * 10

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": content,
            "source_texts": [content],
            "strictness": "standard",
            "engine": "real",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["diagnostics"]["runner_mode"] == "real_pipeline"
    assert payload["verdict"] in {"clear", "low", "moderate", "high", "critical"}


def test_json_scan_default_engine_still_deterministic() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": "alpha beta gamma delta epsilon",
            "source_texts": ["alpha beta gamma delta epsilon"],
        },
    )

    assert response.status_code == 200
    assert response.json()["diagnostics"]["runner_mode"] == "deterministic_cli_smoke"


def test_json_scan_rejects_unknown_engine_value() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": "alpha beta gamma",
            "source_texts": ["alpha beta gamma"],
            "engine": "bogus",
        },
    )

    assert response.status_code == 422


def test_multipart_scan_engine_real_produces_real_pipeline_runner_mode() -> None:
    client = TestClient(web.app)
    content = ("the quick brown fox jumps over the lazy dog " * 10).encode()

    response = client.post(
        "/api/v1/scan",
        data={"strictness": "standard", "engine": "real"},
        files=[
            ("suspicious_file", ("s.txt", content, "text/plain")),
            ("source_files", ("src.txt", content, "text/plain")),
        ],
    )

    assert response.status_code == 200
    assert response.json()["diagnostics"]["runner_mode"] == "real_pipeline"


def test_multipart_scan_rejects_unknown_engine_value() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        data={"strictness": "standard", "engine": "bogus"},
        files=[
            ("suspicious_file", ("s.txt", b"alpha beta", "text/plain")),
            ("source_files", ("src.txt", b"alpha beta", "text/plain")),
        ],
    )

    assert response.status_code == 422
