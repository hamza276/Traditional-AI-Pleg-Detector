"""CORS config + security-headers middleware, tested on a minimal app."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from plagiarism_engine.security.headers import (
    SecurityHeadersMiddleware,
    build_cors_kwargs,
)
from plagiarism_engine.settings import SecuritySettings


def _headers_app(security: SecuritySettings) -> TestClient:
    app = FastAPI()
    app.add_middleware(SecurityHeadersMiddleware, security=security)

    @app.get("/ping")
    async def _ping() -> dict:
        return {"ok": True}

    return TestClient(app)


# ---------------------------------------------------------------------------
# Security headers
# ---------------------------------------------------------------------------


def test_security_headers_present_by_default() -> None:
    client = _headers_app(SecuritySettings())
    response = client.get("/ping")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "strict-transport-security" not in response.headers


def test_hsts_added_when_enabled() -> None:
    client = _headers_app(SecuritySettings(hsts_enabled=True, hsts_max_age_seconds=1234))
    response = client.get("/ping")
    assert "max-age=1234" in response.headers["strict-transport-security"]


# ---------------------------------------------------------------------------
# CORS kwargs
# ---------------------------------------------------------------------------


def test_build_cors_kwargs_none_when_disabled() -> None:
    assert build_cors_kwargs(SecuritySettings(cors_enabled=False)) is None


def test_build_cors_kwargs_explicit_origins() -> None:
    kwargs = build_cors_kwargs(
        SecuritySettings(
            cors_enabled=True,
            cors_allow_origins="https://a.example.com, https://b.example.com",
        )
    )
    assert kwargs is not None
    assert kwargs["allow_origins"] == ["https://a.example.com", "https://b.example.com"]


def test_build_cors_kwargs_drops_wildcard_with_credentials() -> None:
    kwargs = build_cors_kwargs(
        SecuritySettings(
            cors_enabled=True,
            cors_allow_origins="*",
            cors_allow_credentials=True,
        )
    )
    assert kwargs is not None
    assert "*" not in kwargs["allow_origins"]  # unsafe combination refused


def test_cors_preflight_allows_configured_origin() -> None:
    app = FastAPI()
    kwargs = build_cors_kwargs(
        SecuritySettings(cors_enabled=True, cors_allow_origins="https://app.example.com")
    )
    assert kwargs is not None
    app.add_middleware(CORSMiddleware, **kwargs)

    @app.get("/ping")
    async def _ping() -> dict:
        return {"ok": True}

    client = TestClient(app)
    response = client.options(
        "/ping",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://app.example.com"

    # An origin not in the allow-list is not echoed back.
    denied = client.options(
        "/ping",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert denied.headers.get("access-control-allow-origin") != "https://evil.example.com"
