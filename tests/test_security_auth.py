"""Auth tests: API-key + JWT, enabled and disabled, on a minimal guarded app.

These build a tiny FastAPI app that mounts only the auth dependency, so they run
fast and never import the heavy web/pipeline stack.
"""

from __future__ import annotations

import time

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
import jwt
import pytest

from plagiarism_engine.security.auth import (
    AuthContext,
    _api_key_matches,
    build_auth_dependency,
    parse_delimited,
    verify_jwt_token,
)
from plagiarism_engine.settings import SecuritySettings

# 40-char secret keeps PyJWT's short-key warning quiet and is realistic.
_SECRET = "unit-test-secret-key-0123456789-abcdefgh"


def _app(security: SecuritySettings) -> TestClient:
    app = FastAPI()
    dependency = build_auth_dependency(security)

    @app.get("/protected")
    async def _protected(auth: AuthContext = Depends(dependency)) -> dict:
        return {"scheme": auth.scheme, "subject": auth.subject}

    return TestClient(app)


def _jwt(claims: dict) -> str:
    return jwt.encode(claims, _SECRET, algorithm="HS256")


# ---------------------------------------------------------------------------
# parse_delimited helper
# ---------------------------------------------------------------------------


def test_parse_delimited_splits_commas_and_whitespace() -> None:
    assert parse_delimited("a, b,c  d") == ("a", "b", "c", "d")
    assert parse_delimited("") == ()
    assert parse_delimited(" , ,") == ()


# ---------------------------------------------------------------------------
# Disabled (default open)
# ---------------------------------------------------------------------------


def test_auth_disabled_allows_all() -> None:
    client = _app(SecuritySettings(auth_enabled=False))
    response = client.get("/protected")
    assert response.status_code == 200
    assert response.json() == {"scheme": None, "subject": None}


# ---------------------------------------------------------------------------
# Enabled: API key
# ---------------------------------------------------------------------------


def test_enabled_rejects_without_credentials() -> None:
    client = _app(SecuritySettings(auth_enabled=True, api_keys="k1,k2", jwt_secret=_SECRET))
    response = client.get("/protected")
    assert response.status_code == 401
    assert response.headers.get("WWW-Authenticate")
    assert response.json() == {"detail": "Authentication required."}


def test_enabled_accepts_valid_api_key() -> None:
    client = _app(SecuritySettings(auth_enabled=True, api_keys="k1, k2"))
    response = client.get("/protected", headers={"X-API-Key": "k2"})
    assert response.status_code == 200
    assert response.json()["scheme"] == "api_key"


def test_enabled_rejects_wrong_api_key() -> None:
    client = _app(SecuritySettings(auth_enabled=True, api_keys="k1"))
    response = client.get("/protected", headers={"X-API-Key": "nope"})
    assert response.status_code == 401


def test_custom_api_key_header() -> None:
    client = _app(
        SecuritySettings(auth_enabled=True, api_keys="k1", api_key_header="X-Custom-Key")
    )
    assert client.get("/protected", headers={"X-Custom-Key": "k1"}).status_code == 200
    assert client.get("/protected", headers={"X-API-Key": "k1"}).status_code == 401


# ---------------------------------------------------------------------------
# Enabled: JWT
# ---------------------------------------------------------------------------


def test_enabled_accepts_valid_jwt() -> None:
    client = _app(SecuritySettings(auth_enabled=True, jwt_secret=_SECRET))
    token = _jwt({"sub": "user-7", "exp": int(time.time()) + 3600})
    response = client.get("/protected", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    body = response.json()
    assert body["scheme"] == "jwt"
    assert body["subject"] == "user-7"


def test_enabled_rejects_expired_jwt() -> None:
    client = _app(SecuritySettings(auth_enabled=True, jwt_secret=_SECRET))
    token = _jwt({"sub": "u", "exp": int(time.time()) - 5})
    response = client.get("/protected", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_enabled_rejects_malformed_jwt() -> None:
    client = _app(SecuritySettings(auth_enabled=True, jwt_secret=_SECRET))
    response = client.get("/protected", headers={"Authorization": "Bearer not-a-jwt"})
    assert response.status_code == 401


def test_enabled_rejects_jwt_signed_with_wrong_secret() -> None:
    client = _app(SecuritySettings(auth_enabled=True, jwt_secret=_SECRET))
    token = jwt.encode(
        {"sub": "u", "exp": int(time.time()) + 60},
        "a-different-secret-key-0123456789-abcdef",
        algorithm="HS256",
    )
    response = client.get("/protected", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Scheme selection
# ---------------------------------------------------------------------------


def test_only_api_key_scheme_active_rejects_jwt() -> None:
    client = _app(
        SecuritySettings(
            auth_enabled=True, auth_schemes="api_key", api_keys="k1", jwt_secret=_SECRET
        )
    )
    token = _jwt({"sub": "u", "exp": int(time.time()) + 60})
    assert client.get("/protected", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    assert client.get("/protected", headers={"X-API-Key": "k1"}).status_code == 200


def test_only_jwt_scheme_active_rejects_api_key() -> None:
    client = _app(
        SecuritySettings(
            auth_enabled=True, auth_schemes="jwt", api_keys="k1", jwt_secret=_SECRET
        )
    )
    assert client.get("/protected", headers={"X-API-Key": "k1"}).status_code == 401
    token = _jwt({"sub": "u", "exp": int(time.time()) + 60})
    assert client.get("/protected", headers={"Authorization": f"Bearer {token}"}).status_code == 200


# ---------------------------------------------------------------------------
# verify_jwt_token direct behavior (audience / issuer / missing secret)
# ---------------------------------------------------------------------------


def test_verify_jwt_requires_secret() -> None:
    with pytest.raises(ValueError):
        verify_jwt_token("whatever", SecuritySettings(auth_enabled=True, jwt_secret=""))


def test_verify_jwt_audience_and_issuer() -> None:
    security = SecuritySettings(
        auth_enabled=True, jwt_secret=_SECRET, jwt_audience="my-aud", jwt_issuer="my-iss"
    )
    good = _jwt(
        {"sub": "u", "exp": int(time.time()) + 60, "aud": "my-aud", "iss": "my-iss"}
    )
    claims = verify_jwt_token(good, security)
    assert claims["sub"] == "u"

    wrong_aud = _jwt(
        {"sub": "u", "exp": int(time.time()) + 60, "aud": "other", "iss": "my-iss"}
    )
    with pytest.raises(ValueError):
        verify_jwt_token(wrong_aud, security)


# ---------------------------------------------------------------------------
# SEC-3: exp claim is required so tokens cannot authenticate forever
# ---------------------------------------------------------------------------


def test_enabled_rejects_jwt_without_exp() -> None:
    """A validly-signed token lacking ``exp`` is rejected (was accepted before)."""
    client = _app(SecuritySettings(auth_enabled=True, jwt_secret=_SECRET))
    token = _jwt({"sub": "no-expiry"})  # no exp claim
    response = client.get("/protected", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_verify_jwt_rejects_token_without_exp() -> None:
    security = SecuritySettings(auth_enabled=True, jwt_secret=_SECRET)
    with pytest.raises(ValueError):
        verify_jwt_token(_jwt({"sub": "u"}), security)


def test_verify_jwt_accepts_token_with_future_exp() -> None:
    security = SecuritySettings(auth_enabled=True, jwt_secret=_SECRET)
    claims = verify_jwt_token(_jwt({"sub": "u", "exp": int(time.time()) + 60}), security)
    assert claims["sub"] == "u"


def test_verify_jwt_required_claims_overridable() -> None:
    """The required-claims set is settings-driven; emptying it disables the check."""
    security = SecuritySettings(
        auth_enabled=True, jwt_secret=_SECRET, jwt_required_claims=""
    )
    claims = verify_jwt_token(_jwt({"sub": "u"}), security)
    assert claims["sub"] == "u"


# ---------------------------------------------------------------------------
# SEC-4: API-key comparison is constant-time (hmac.compare_digest), with the
# same keys accepted/rejected as before and the same 401 path on failure.
# ---------------------------------------------------------------------------


def test_sec4_configured_api_key_still_accepted() -> None:
    """A configured key authenticates through the constant-time path (200)."""
    client = _app(SecuritySettings(auth_enabled=True, api_keys="k1, k2"))
    assert client.get("/protected", headers={"X-API-Key": "k1"}).status_code == 200
    assert client.get("/protected", headers={"X-API-Key": "k2"}).status_code == 200


def test_sec4_wrong_api_key_still_rejected() -> None:
    """An unconfigured key hits the same generic 401 path."""
    client = _app(SecuritySettings(auth_enabled=True, api_keys="k1"))
    response = client.get("/protected", headers={"X-API-Key": "not-k1"})
    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required."}


def test_sec4_empty_api_key_still_rejected() -> None:
    """An empty presented key value is rejected, not matched."""
    client = _app(SecuritySettings(auth_enabled=True, api_keys="k1"))
    assert client.get("/protected", headers={"X-API-Key": ""}).status_code == 401


def test_sec4_missing_api_key_still_rejected() -> None:
    """A request with no key header is rejected."""
    client = _app(SecuritySettings(auth_enabled=True, api_keys="k1"))
    assert client.get("/protected").status_code == 401


def test_sec4_api_key_matches_helper_accepts_only_configured_keys() -> None:
    keys = frozenset({"k1", "k2"})
    assert _api_key_matches("k1", keys) is True
    assert _api_key_matches("k2", keys) is True
    assert _api_key_matches("k3", keys) is False
    assert _api_key_matches("", keys) is False


def test_sec4_api_key_matches_non_ascii_rejects_without_raising() -> None:
    """A non-ASCII presented value rejects cleanly (bytes compare, no TypeError)."""
    assert _api_key_matches("ké1", frozenset({"k1"})) is False


def test_sec4_api_key_matches_empty_keyset_never_matches() -> None:
    assert _api_key_matches("anything", frozenset()) is False
