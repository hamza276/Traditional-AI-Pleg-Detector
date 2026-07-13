"""Tests for the web `engine` selector that chooses the detection engine.

The real Stage 1-3 pipeline (retrieval, exact tiling, local alignment) is the
default as of the CLI/web default-flip change; ``"engine": "deterministic"``
opts into the deterministic token-Jaccard smoke path instead.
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


def test_json_scan_default_now_runs_real_pipeline_with_real_evidence() -> None:
    """No "engine" field: the real Stage 1-4 pipeline is now the default.

    An exact-copy suspicious-vs-source pair must produce a high verdict built
    from genuine Stage 2 exact-tiling, Stage 3 alignment, and Stage 4 semantic
    evidence -- never the Stage 5 keys, since Stage 5 stylometry is not wired
    into this path.
    """
    client = TestClient(web.app)
    content = "the quick brown fox jumps over the lazy dog " * 10

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": content,
            "source_texts": [content],
            "strictness": "standard",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["diagnostics"]["runner_mode"] == "real_pipeline"
    assert payload["verdict"] in {"high", "critical"}
    assert payload["probability"] > 0.9

    raw_features = payload["raw_features"]
    assert any(key.startswith("stage2_") for key in raw_features)
    assert any(key.startswith("stage3_") for key in raw_features)
    assert any(key.startswith("stage4_") for key in raw_features)
    assert not any(key.startswith("stage5_") for key in raw_features)


def test_json_scan_engine_deterministic_smoke_opt_in_still_works() -> None:
    """"engine": "deterministic" remains a working opt-in to the smoke path."""
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": "alpha beta gamma delta epsilon",
            "source_texts": ["alpha beta gamma delta epsilon"],
            "engine": "deterministic",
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
