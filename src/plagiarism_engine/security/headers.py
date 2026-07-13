"""CORS configuration and security response headers.

Both are default-safe. CORS is OFF by default (``cors_enabled=False``) and, when
enabled, uses an explicit allow-list of exact origins -- never ``"*"`` with
credentials. Security headers are additive (they only add response headers) and
so are safe to leave ON by default.
"""

from __future__ import annotations

from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from plagiarism_engine.security.auth import parse_delimited
from plagiarism_engine.settings import SecuritySettings, default_settings

__all__ = ["SecurityHeadersMiddleware", "build_cors_kwargs"]


def build_cors_kwargs(security: SecuritySettings | None = None) -> dict[str, Any] | None:
    """Return kwargs for ``CORSMiddleware``, or ``None`` when CORS is disabled.

    The allow-list is the exact set of configured origins. When credentials are
    allowed we refuse to widen to a wildcard (that combination is invalid per the
    CORS spec and unsafe): a ``"*"`` origin is dropped if credentials are on.
    """

    resolved = security or default_settings.security
    if not resolved.cors_enabled:
        return None

    origins = list(parse_delimited(resolved.cors_allow_origins))
    if resolved.cors_allow_credentials:
        origins = [origin for origin in origins if origin != "*"]

    return {
        "allow_origins": origins,
        "allow_methods": list(parse_delimited(resolved.cors_allow_methods)),
        "allow_headers": list(parse_delimited(resolved.cors_allow_headers)),
        "allow_credentials": resolved.cors_allow_credentials,
        "max_age": resolved.cors_max_age_seconds,
    }


class SecurityHeadersMiddleware:
    """Pure-ASGI middleware that stamps hardening headers on every response.

    Adds ``X-Content-Type-Options``, ``X-Frame-Options``, and ``Referrer-Policy``
    unconditionally, and ``Strict-Transport-Security`` only when
    ``hsts_enabled`` is True (HSTS is meaningful only over HTTPS).
    """

    def __init__(self, app: ASGIApp, *, security: SecuritySettings | None = None) -> None:
        self._app = app
        resolved = security or default_settings.security
        headers: list[tuple[bytes, bytes]] = [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
        ]
        if resolved.hsts_enabled:
            value = f"max-age={resolved.hsts_max_age_seconds}; includeSubDomains"
            headers.append((b"strict-transport-security", value.encode("ascii")))
        self._headers = tuple(headers)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        async def _send(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw = message.setdefault("headers", [])
                existing = {name.lower() for name, _ in raw}
                for name, value in self._headers:
                    if name not in existing:
                        raw.append((name, value))
            await send(message)

        await self._app(scope, receive, _send)
