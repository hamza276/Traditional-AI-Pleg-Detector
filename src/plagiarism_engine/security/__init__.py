"""Security: API-key + JWT auth, rate limiting, CORS, and hardening headers.

Every feature here defaults to the pre-Phase-7 posture (auth open, rate limiting
off, CORS off) so importing or mounting this package changes nothing until a
deployment opts in via settings. No secret is hardcoded anywhere in this package.
"""

from __future__ import annotations

from plagiarism_engine.security.auth import (
    AuthContext,
    build_auth_dependency,
    parse_delimited,
    verify_jwt_token,
)
from plagiarism_engine.security.headers import (
    SecurityHeadersMiddleware,
    build_cors_kwargs,
)
from plagiarism_engine.security.rate_limit import (
    InMemoryRateLimiter,
    RateLimitDecision,
    RateLimiter,
    RedisRateLimiter,
    build_rate_limit_dependency,
    build_rate_limiter,
)

__all__ = [
    "AuthContext",
    "InMemoryRateLimiter",
    "RateLimitDecision",
    "RateLimiter",
    "RedisRateLimiter",
    "SecurityHeadersMiddleware",
    "build_auth_dependency",
    "build_cors_kwargs",
    "build_rate_limit_dependency",
    "build_rate_limiter",
    "parse_delimited",
    "verify_jwt_token",
]
