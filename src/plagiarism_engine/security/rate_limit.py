"""Per-client rate limiting with in-memory (default) and Redis backends.

Both backends implement a fixed-window counter: at most ``rate_limit_requests``
requests are allowed per ``rate_limit_window_seconds`` window per client. The
client key is the presented API key **only when it is a configured key**
(``security.api_keys``), else the peer IP -- so known clients get a per-key
budget while everyone else, including a caller presenting an unrecognised key,
is limited per IP. Keying on the raw, unvalidated header would let an anonymous
attacker mint a fresh bucket per request by rotating a random ``X-API-Key`` and
escape the limiter entirely, so only validated keys are trusted as bucket ids.

Default OFF: :func:`build_rate_limit_dependency` returns a pass-through when
``security.rate_limit_enabled`` is False, so existing behavior is unchanged. The
in-memory backend works within a single process; the Redis backend
(``rate_limit_backend="redis"``, ``fakeredis`` in tests) shares state across
workers. Redis is imported lazily so this module is import-safe without it.
"""

from __future__ import annotations

import threading
import time
from typing import Awaitable, Callable, Final, Protocol

from fastapi import HTTPException, Request, status

from plagiarism_engine.security.auth import parse_delimited
from plagiarism_engine.settings import (
    SecuritySettings,
    StorageSettings,
    default_settings,
)

__all__ = [
    "InMemoryRateLimiter",
    "RateLimitDecision",
    "RateLimiter",
    "RedisRateLimiter",
    "build_rate_limit_dependency",
    "build_rate_limiter",
]


class RateLimitDecision:
    """Result of a rate-limit check: whether it is allowed and the retry hint."""

    __slots__ = ("allowed", "retry_after_seconds")

    def __init__(self, *, allowed: bool, retry_after_seconds: int) -> None:
        self.allowed = allowed
        self.retry_after_seconds = retry_after_seconds


class RateLimiter(Protocol):
    """A fixed-window limiter keyed by an opaque client identifier."""

    def check(self, key: str) -> RateLimitDecision:
        """Register one request for ``key`` and report whether it is allowed."""


class InMemoryRateLimiter:
    """Process-local fixed-window limiter. Thread-safe for the batch/thread pool."""

    def __init__(self, *, max_requests: int, window_seconds: int) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be a positive integer.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be a positive integer.")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._lock = threading.Lock()
        # key -> (window_start_monotonic, count)
        self._counters: dict[str, tuple[float, int]] = {}

    def check(self, key: str) -> RateLimitDecision:
        now = time.monotonic()
        with self._lock:
            window_start, count = self._counters.get(key, (now, 0))
            elapsed = now - window_start
            if elapsed >= self._window_seconds:
                window_start, count = now, 0
                elapsed = 0.0
            count += 1
            self._counters[key] = (window_start, count)
            if count > self._max_requests:
                retry_after = max(1, int(self._window_seconds - elapsed) + 1)
                return RateLimitDecision(allowed=False, retry_after_seconds=retry_after)
        return RateLimitDecision(allowed=True, retry_after_seconds=0)


class RedisRateLimiter:
    """Shared fixed-window limiter backed by Redis.

    The first request in a window creates the counter and arms a TTL equal to
    the window in a single ``SET .. NX EX`` command, then INCRs it; subsequent
    requests only INCR the existing key. Arming the TTL as part of key
    *creation* means the counter can never be left without an expiry -- even if
    the process dies between the two commands -- so a stuck, never-expiring key
    can never permanently lock a client out. Once the count exceeds the limit
    the request is rejected until the key expires. Works across
    processes/workers.
    """

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: int,
        client: object | None = None,
        storage_settings: StorageSettings | None = None,
        key_prefix: str | None = None,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be a positive integer.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be a positive integer.")
        resolved_storage = storage_settings or default_settings.storage
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._prefix = key_prefix or f"{resolved_storage.redis_key_prefix}:ratelimit"
        if client is not None:
            self._client = client
        else:
            self._client = _build_redis_client(resolved_storage)

    def check(self, key: str) -> RateLimitDecision:
        redis_key = f"{self._prefix}:{key}"
        # Arm the window TTL atomically with key *creation*: ``SET .. NX EX``
        # only writes (and sets the expiry) when the key does not yet exist, so
        # the counter is created and given its TTL by one command and can never
        # be left TTL-less -- even if this process dies before the INCR below.
        # A pre-existing key is untouched (NX no-op), preserving its running
        # window; INCR then registers this request.
        self._client.set(redis_key, 0, nx=True, ex=self._window_seconds)
        count = int(self._client.incr(redis_key))
        if count > self._max_requests:
            ttl = self._client.ttl(redis_key)
            retry_after = ttl if isinstance(ttl, int) and ttl > 0 else self._window_seconds
            return RateLimitDecision(allowed=False, retry_after_seconds=int(retry_after))
        return RateLimitDecision(allowed=True, retry_after_seconds=0)


def _build_redis_client(storage: StorageSettings) -> object:
    """Lazily import redis and build a client from storage settings."""

    try:
        import redis
    except ImportError as exc:  # pragma: no cover - redis is a declared dependency
        raise RuntimeError(
            "the 'redis' package is required for rate_limit_backend='redis'. "
            "Install redis, inject a client, or use rate_limit_backend='memory'."
        ) from exc
    return redis.Redis.from_url(
        storage.redis_url,
        socket_timeout=storage.redis_socket_timeout_seconds,
        socket_connect_timeout=storage.redis_socket_timeout_seconds,
    )


def build_rate_limiter(
    security: SecuritySettings | None = None,
    *,
    storage_settings: StorageSettings | None = None,
    redis_client: object | None = None,
) -> RateLimiter:
    """Construct the limiter selected by ``security.rate_limit_backend``."""

    resolved = security or default_settings.security
    if resolved.rate_limit_backend.strip().casefold() == "redis":
        return RedisRateLimiter(
            max_requests=resolved.rate_limit_requests,
            window_seconds=resolved.rate_limit_window_seconds,
            client=redis_client,
            storage_settings=storage_settings,
        )
    return InMemoryRateLimiter(
        max_requests=resolved.rate_limit_requests,
        window_seconds=resolved.rate_limit_window_seconds,
    )


def _client_key(
    request: Request, api_key_header: str, valid_api_keys: frozenset[str]
) -> str:
    """Derive the rate-limit key: a *configured* API key if presented, else peer IP.

    Only keys that appear in ``security.api_keys`` are trusted as bucket ids; an
    unrecognised or absent key falls back to the peer IP. This prevents a caller
    from escaping the limiter by rotating a random, never-configured API key.
    """

    presented = request.headers.get(api_key_header)
    if presented and presented in valid_api_keys:
        return f"key:{presented}"
    client = request.client
    host = client.host if client is not None else "unknown"
    return f"ip:{host}"


def build_rate_limit_dependency(
    security: SecuritySettings | None = None,
    *,
    limiter: RateLimiter | None = None,
    storage_settings: StorageSettings | None = None,
    redis_client: object | None = None,
) -> Callable[[Request], Awaitable[None]]:
    """Return a FastAPI dependency enforcing the configured rate limit.

    Pass-through (never limits) when ``security.rate_limit_enabled`` is False. On
    breach it raises a sanitised 429 with a ``Retry-After`` header.
    """

    resolved = security or default_settings.security
    if not resolved.rate_limit_enabled:

        async def _noop(_request: Request) -> None:
            return None

        return _noop

    active_limiter = limiter or build_rate_limiter(
        resolved, storage_settings=storage_settings, redis_client=redis_client
    )
    api_key_header = resolved.api_key_header
    valid_api_keys = frozenset(parse_delimited(resolved.api_keys))

    async def _dependency(request: Request) -> None:
        decision = active_limiter.check(
            _client_key(request, api_key_header, valid_api_keys)
        )
        if not decision.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded.",
                headers={"Retry-After": str(decision.retry_after_seconds)},
            )

    return _dependency
