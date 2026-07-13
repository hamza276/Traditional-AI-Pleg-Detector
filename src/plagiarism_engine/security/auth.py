"""API-key and JWT authentication for the FastAPI app.

Both schemes are supported and, when auth is enabled, either one satisfies the
dependency (the set of active schemes is configurable via
``security.auth_schemes``). Auth defaults to DISABLED: :func:`build_auth_dependency`
then returns a dependency that accepts every request, so existing behavior and
tests are unchanged until a deployment flips ``security.auth_enabled`` on.

Leak-safety: authentication failures raise :class:`fastapi.HTTPException` with a
fixed, generic ``detail`` string (never echoing the token or request body); the
app's existing sanitising exception handler renders it. A ``WWW-Authenticate``
header is attached so clients learn which scheme(s) to use.
"""

from __future__ import annotations

import hmac
from typing import Any, Awaitable, Callable, Final

from fastapi import HTTPException, Request, status

from plagiarism_engine.settings import SecuritySettings, default_settings

__all__ = [
    "AuthContext",
    "build_auth_dependency",
    "parse_delimited",
    "verify_jwt_token",
]

_API_KEY_SCHEME: Final[str] = "api_key"
_JWT_SCHEME: Final[str] = "jwt"
_BEARER_PREFIX: Final[str] = "bearer "


class AuthContext:
    """The outcome of a successful auth check, returned by the dependency.

    ``scheme`` is ``None`` when auth is disabled (open access), otherwise the
    scheme that authorised the request. ``subject`` carries the JWT ``sub``
    claim when available -- useful for per-principal logging/rate-limiting.
    """

    __slots__ = ("scheme", "subject")

    def __init__(self, *, scheme: str | None, subject: str | None = None) -> None:
        self.scheme = scheme
        self.subject = subject


def parse_delimited(raw: str) -> tuple[str, ...]:
    """Split a comma/whitespace-delimited setting into a tuple of tokens.

    Empty entries are dropped. Used for ``api_keys``, ``auth_schemes``, and the
    CORS list settings so operators can use friendly ``.env`` values.
    """

    if not raw:
        return ()
    parts = (segment.strip() for chunk in raw.split(",") for segment in chunk.split())
    return tuple(part for part in parts if part)


def _active_schemes(security: SecuritySettings) -> frozenset[str]:
    schemes = {scheme.casefold() for scheme in parse_delimited(security.auth_schemes)}
    return frozenset(schemes & {_API_KEY_SCHEME, _JWT_SCHEME})


def _api_key_matches(presented: str, valid_keys: frozenset[str]) -> bool:
    """Return whether ``presented`` equals any configured key, in constant time.

    Uses :func:`hmac.compare_digest` for every per-key comparison so a match is
    not distinguishable from a near-match by response timing (which plain ``==``
    / set membership would leak, letting an attacker recover key material byte by
    byte). Comparisons run over UTF-8 bytes so non-ASCII presented values reject
    cleanly instead of raising. The loop deliberately does *not* short-circuit on
    the first match, so the number of comparisons only depends on how many keys
    are configured, not on which one matched.
    """

    presented_bytes = presented.encode("utf-8")
    matched = False
    for key in valid_keys:
        if hmac.compare_digest(presented_bytes, key.encode("utf-8")):
            matched = True
    return matched


def _load_pyjwt() -> Any | None:
    """Import PyJWT lazily; return ``None`` when it is not installed."""

    try:
        import jwt
    except ImportError:
        return None
    return jwt


def verify_jwt_token(token: str, security: SecuritySettings) -> dict[str, Any]:
    """Decode and validate a JWT, returning its claims.

    Raises ``ValueError`` for any invalid/expired token or when JWT auth is not
    usable (missing secret or PyJWT not installed). Callers translate this into
    a generic 401 -- the message is never surfaced to the client.
    """

    jwt = _load_pyjwt()
    if jwt is None:
        raise ValueError("PyJWT is not installed; JWT authentication is unavailable.")
    if not security.jwt_secret:
        raise ValueError("jwt_secret is not configured; JWT authentication is disabled.")

    options: dict[str, Any] = {}
    decode_kwargs: dict[str, Any] = {
        "algorithms": [security.jwt_algorithm],
        "leeway": security.jwt_leeway_seconds,
    }
    if security.jwt_audience:
        decode_kwargs["audience"] = security.jwt_audience
    else:
        options["verify_aud"] = False
    if security.jwt_issuer:
        decode_kwargs["issuer"] = security.jwt_issuer
    # Require the configured claims (``exp`` by default). PyJWT only *checks*
    # expiry when ``exp`` is present, so without this a token minted without an
    # ``exp`` claim would authenticate indefinitely. ``require`` rejects any
    # token missing a required claim; ``verify_exp`` stays on so present
    # expiries are still enforced.
    required_claims = parse_delimited(security.jwt_required_claims)
    if required_claims:
        options["require"] = list(required_claims)
    if options:
        decode_kwargs["options"] = options

    try:
        claims = jwt.decode(token, security.jwt_secret, **decode_kwargs)
    except Exception as exc:  # noqa: BLE001 - PyJWT raises a family of errors.
        raise ValueError("invalid or expired token.") from exc
    if not isinstance(claims, dict):
        raise ValueError("unexpected token payload.")
    return claims


def _unauthorized(active: frozenset[str]) -> HTTPException:
    """Build a sanitised 401 with a scheme-appropriate WWW-Authenticate header."""

    challenges: list[str] = []
    if _JWT_SCHEME in active:
        challenges.append("Bearer")
    if _API_KEY_SCHEME in active:
        challenges.append("ApiKey")
    header = {"WWW-Authenticate": ", ".join(challenges)} if challenges else None
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
        headers=header,
    )


def build_auth_dependency(
    security: SecuritySettings | None = None,
) -> Callable[[Request], Awaitable[AuthContext]]:
    """Return a FastAPI dependency enforcing the configured auth policy.

    When ``security.auth_enabled`` is False the dependency is a pass-through that
    returns an open :class:`AuthContext`. When enabled it accepts a request that
    satisfies ANY active scheme (valid API key OR valid JWT) and otherwise
    raises a sanitised 401.
    """

    resolved = security or default_settings.security
    active = _active_schemes(resolved)
    valid_api_keys = frozenset(parse_delimited(resolved.api_keys))
    api_key_header = resolved.api_key_header

    async def _dependency(request: Request) -> AuthContext:
        if not resolved.auth_enabled:
            return AuthContext(scheme=None)

        # API-key scheme: constant-time membership over configured keys.
        if _API_KEY_SCHEME in active and valid_api_keys:
            presented = request.headers.get(api_key_header)
            if presented is not None and _api_key_matches(presented, valid_api_keys):
                return AuthContext(scheme=_API_KEY_SCHEME)

        # JWT scheme: Authorization: Bearer <token>.
        if _JWT_SCHEME in active:
            authorization = request.headers.get("Authorization", "")
            if authorization.casefold().startswith(_BEARER_PREFIX):
                token = authorization[len(_BEARER_PREFIX):].strip()
                try:
                    claims = verify_jwt_token(token, resolved)
                except ValueError:
                    claims = None
                if claims is not None:
                    subject = claims.get("sub")
                    return AuthContext(
                        scheme=_JWT_SCHEME,
                        subject=str(subject) if subject is not None else None,
                    )

        raise _unauthorized(active)

    return _dependency
