"""Tests for the opt-in web ai_text field (hybrid plagiarism + ai-text scan).

Coverage
--------
1. Default JSON scan never includes an "ai_text" key.
2. "ai_text": true adds a well-shaped "ai_text" key.
3. The base payload is byte-for-byte identical with and without ai_text.
4. Multipart scan supports the ai_text opt-in form field.
5. Multipart scan without the ai_text field never includes the key.
6. A too-short suspicious_text abstains in the ai_text output.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

import plagiarism_engine.web as web

_SUSPICIOUS_TEXT = (
    "The quick brown fox jumps over the lazy dog while the sun sets slowly "
    "behind the distant mountains this evening, painting the sky in "
    "brilliant shades of orange and crimson as birds return to their nests."
)
_SOURCE_TEXT = (
    "An unrelated document about quarterly financial results and market "
    "trends in the technology sector during the past fiscal year."
)


def test_default_json_scan_never_includes_ai_text_key() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        json={"suspicious_text": _SUSPICIOUS_TEXT, "source_texts": [_SOURCE_TEXT]},
    )

    assert response.status_code == 200
    assert "ai_text" not in response.json()


def test_json_scan_with_ai_text_opt_in_adds_well_shaped_key() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": _SUSPICIOUS_TEXT,
            "source_texts": [_SOURCE_TEXT],
            "ai_text": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert "ai_text" in payload
    ai_text = payload["ai_text"]
    assert 0.0 <= ai_text["ai_generated_score"] <= 1.0
    assert ai_text["label"] in {
        "likely_human",
        "uncertain",
        "likely_ai",
        "very_likely_ai",
        None,
    }
    assert isinstance(ai_text["abstained"], bool)
    assert isinstance(ai_text["reasons"], list)
    assert isinstance(ai_text["raw_features"], dict)
    assert ai_text["model_id"] == "stage6.ai_text_ruleset_fusion.v1"


def test_base_payload_is_identical_with_and_without_ai_text_opt_in() -> None:
    client = TestClient(web.app)
    base_request = {
        "suspicious_text": _SUSPICIOUS_TEXT,
        "source_texts": [_SOURCE_TEXT],
    }

    default_response = client.post("/api/v1/scan", json=base_request)
    hybrid_response = client.post(
        "/api/v1/scan", json={**base_request, "ai_text": True}
    )

    assert default_response.status_code == 200
    assert hybrid_response.status_code == 200
    default_payload = default_response.json()
    hybrid_payload = hybrid_response.json()
    hybrid_payload.pop("ai_text")

    assert default_payload == hybrid_payload


def test_multipart_scan_supports_ai_text_opt_in_field() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        data={"strictness": "standard", "ai_text": "true"},
        files=[
            (
                "suspicious_file",
                ("suspicious.txt", _SUSPICIOUS_TEXT.encode("utf-8"), "text/plain"),
            ),
            (
                "source_files",
                ("source.txt", _SOURCE_TEXT.encode("utf-8"), "text/plain"),
            ),
        ],
    )

    assert response.status_code == 200
    assert "ai_text" in response.json()


def test_multipart_scan_without_ai_text_field_never_includes_key() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        data={"strictness": "standard"},
        files=[
            (
                "suspicious_file",
                ("suspicious.txt", _SUSPICIOUS_TEXT.encode("utf-8"), "text/plain"),
            ),
            (
                "source_files",
                ("source.txt", _SOURCE_TEXT.encode("utf-8"), "text/plain"),
            ),
        ],
    )

    assert response.status_code == 200
    assert "ai_text" not in response.json()


def test_ai_text_abstains_for_too_short_suspicious_text() -> None:
    client = TestClient(web.app)

    response = client.post(
        "/api/v1/scan",
        json={
            "suspicious_text": "hi there",
            "source_texts": ["some unrelated source text here"],
            "ai_text": True,
        },
    )

    assert response.status_code == 200
    ai_text = response.json()["ai_text"]
    assert ai_text["abstained"] is True
    assert ai_text["label"] is None
