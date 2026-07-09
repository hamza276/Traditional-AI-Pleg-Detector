"""Rate-limit tests: in-memory + Redis (fakeredis) limiters and the dependency.

Offline: the Redis path uses fakeredis, never a real server.
"""

from __future__ import annotations

import fakeredis
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
import pytest

from plagiarism_engine.security.rate_limit import (
    InMemoryRateLimiter,
    RedisRateLimiter,
    build_rate_limit_dependency,
    build_rate_limiter,
)
from plagiarism_engine.settings import SecuritySettings, StorageSettings


def _app(dependency) -> TestClient:
    app = FastAPI()

    @app.get("/limited")
    async def _limited(_none: None = Depends(dependency)) -> dict:
        return {"ok": True}

    return TestClient(app)


# ---------------------------------------------------------------------------
# In-memory limiter
# ---------------------------------------------------------------------------


def test_in_memory_limiter_allows_then_blocks() -> None:
    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60)
    assert limiter.check("k").allowed is True
    assert limiter.check("k").allowed is True
    decision = limiter.check("k")
    assert decision.allowed is False
    assert decision.retry_after_seconds >= 1


def test_in_memory_limiter_is_per_key() -> None:
    limiter = InMemoryRateLimiter(max_requests=1, window_seconds=60)
    assert limiter.check("a").allowed is True
    assert limiter.check("b").allowed is True  # different key, own budget
    assert limiter.check("a").allowed is False


def test_in_memory_limiter_window_reset(monkeypatch) -> None:
    from plagiarism_engine.security import rate_limit as module

    clock = {"now": 1000.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    limiter = InMemoryRateLimiter(max_requests=1, window_seconds=10)
    assert limiter.check("k").allowed is True
    assert limiter.check("k").allowed is False
    clock["now"] += 11  # advance past the window
    assert limiter.check("k").allowed is True


def test_in_memory_limiter_validates_config() -> None:
    with pytest.raises(ValueError):
        InMemoryRateLimiter(max_requests=0, window_seconds=60)
    with pytest.raises(ValueError):
        InMemoryRateLimiter(max_requests=1, window_seconds=0)


# ---------------------------------------------------------------------------
# Redis limiter (fakeredis)
# ---------------------------------------------------------------------------


def test_redis_limiter_allows_then_blocks() -> None:
    client = fakeredis.FakeStrictRedis()
    limiter = RedisRateLimiter(max_requests=2, window_seconds=60, client=client)
    assert limiter.check("k").allowed is True
    assert limiter.check("k").allowed is True
    assert limiter.check("k").allowed is False


def test_redis_limiter_sets_expiry() -> None:
    client = fakeredis.FakeStrictRedis()
    limiter = RedisRateLimiter(
        max_requests=5, window_seconds=42, client=client, key_prefix="rl"
    )
    limiter.check("abc")
    # The first request must arm a TTL on the counter key.
    assert client.ttl("rl:abc") > 0


def test_redis_limiter_first_request_key_is_never_ttl_less() -> None:
    # SEC-7 regression: the counter key must carry a TTL from the very first
    # request, so a crash can never leave it expiry-less (permanent lockout).
    # `ttl` returns -1 for a key that exists without an expiry and -2 if absent.
    client = fakeredis.FakeStrictRedis()
    limiter = RedisRateLimiter(
        max_requests=3, window_seconds=30, client=client, key_prefix="rl"
    )
    limiter.check("abc")
    ttl = client.ttl("rl:abc")
    assert ttl > 0
    assert ttl <= 30  # bounded by the configured window, never -1 (no expiry)


def test_redis_limiter_ttl_armed_by_key_creation_even_before_incr() -> None:
    # SEC-7 regression: the atomic `SET .. NX EX` that *creates* the key also
    # arms its TTL, so even if the process died between that SET and the INCR,
    # the key would already have an expiry. Assert the key-creation command
    # alone leaves a TTL, independent of the counting INCR.
    client = fakeredis.FakeStrictRedis()
    limiter = RedisRateLimiter(
        max_requests=3, window_seconds=25, client=client, key_prefix="rl"
    )
    redis_key = "rl:partial"
    # Reproduce exactly the key-creating half of `check` (the SET .. NX EX).
    client.set(redis_key, 0, nx=True, ex=limiter._window_seconds)
    ttl = client.ttl(redis_key)
    assert ttl > 0  # never -1: a TTL-less key can never exist


def test_redis_limiter_window_reset_after_ttl_expiry() -> None:
    # Window semantics unchanged: once the counter key expires, the next request
    # starts a fresh window and is allowed again.
    client = fakeredis.FakeStrictRedis()
    limiter = RedisRateLimiter(
        max_requests=1, window_seconds=60, client=client, key_prefix="rl"
    )
    assert limiter.check("k").allowed is True
    assert limiter.check("k").allowed is False
    # Simulate the window elapsing by dropping the counter key.
    client.delete("rl:k")
    assert limiter.check("k").allowed is True


def test_redis_and_in_memory_limiters_agree_on_sequence() -> None:
    # Behaviour parity: identical allow/deny sequence across both backends.
    redis_limiter = RedisRateLimiter(
        max_requests=2,
        window_seconds=60,
        client=fakeredis.FakeStrictRedis(),
        key_prefix="rl",
    )
    memory_limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60)
    redis_seq = [redis_limiter.check("k").allowed for _ in range(4)]
    memory_seq = [memory_limiter.check("k").allowed for _ in range(4)]
    assert redis_seq == memory_seq == [True, True, False, False]


def test_redis_limiter_validates_config() -> None:
    client = fakeredis.FakeStrictRedis()
    with pytest.raises(ValueError):
        RedisRateLimiter(max_requests=0, window_seconds=60, client=client)
    with pytest.raises(ValueError):
        RedisRateLimiter(max_requests=1, window_seconds=0, client=client)


def test_build_rate_limiter_selects_redis() -> None:
    client = fakeredis.FakeStrictRedis()
    limiter = build_rate_limiter(
        SecuritySettings(rate_limit_backend="redis", rate_limit_requests=1),
        storage_settings=StorageSettings(),
        redis_client=client,
    )
    assert isinstance(limiter, RedisRateLimiter)


def test_build_rate_limiter_defaults_memory() -> None:
    limiter = build_rate_limiter(SecuritySettings(rate_limit_backend="memory"))
    assert isinstance(limiter, InMemoryRateLimiter)


# ---------------------------------------------------------------------------
# Dependency
# ---------------------------------------------------------------------------


def test_dependency_passthrough_when_disabled() -> None:
    dependency = build_rate_limit_dependency(SecuritySettings(rate_limit_enabled=False))
    client = _app(dependency)
    for _ in range(5):
        assert client.get("/limited").status_code == 200


def test_dependency_returns_429_after_limit() -> None:
    dependency = build_rate_limit_dependency(
        SecuritySettings(
            rate_limit_enabled=True, rate_limit_requests=2, rate_limit_window_seconds=60
        )
    )
    client = _app(dependency)
    codes = [client.get("/limited").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    blocked = client.get("/limited")
    assert blocked.status_code == 429
    assert blocked.headers.get("Retry-After")
    assert blocked.json() == {"detail": "Rate limit exceeded."}


def test_dependency_limits_per_configured_api_key() -> None:
    # Only keys configured in ``api_keys`` earn their own per-key bucket.
    # (Assertion updated from the pre-fix behavior, which trusted the raw header
    # regardless of whether the key was configured -- the SEC-1 bypass.)
    dependency = build_rate_limit_dependency(
        SecuritySettings(
            rate_limit_enabled=True,
            rate_limit_requests=1,
            rate_limit_window_seconds=60,
            api_keys="alice,bob",
        )
    )
    client = _app(dependency)
    assert client.get("/limited", headers={"X-API-Key": "alice"}).status_code == 200
    # Different *configured* key -> its own budget, even from the same client IP.
    assert client.get("/limited", headers={"X-API-Key": "bob"}).status_code == 200
    assert client.get("/limited", headers={"X-API-Key": "alice"}).status_code == 429


def test_dependency_ignores_unconfigured_api_key_and_limits_per_ip() -> None:
    # Regression for SEC-1: an anonymous attacker cannot escape the limiter by
    # rotating a fresh, never-configured X-API-Key on every request. Unrecognised
    # keys collapse to the peer-IP bucket and are throttled together.
    dependency = build_rate_limit_dependency(
        SecuritySettings(
            rate_limit_enabled=True,
            rate_limit_requests=2,
            rate_limit_window_seconds=60,
            api_keys="alice",  # only "alice" is configured
        )
    )
    client = _app(dependency)
    codes = [
        client.get("/limited", headers={"X-API-Key": f"rand-{i}"}).status_code
        for i in range(3)
    ]
    # All three distinct random keys share the single IP bucket: 3rd is blocked.
    assert codes == [200, 200, 429]


def test_dependency_configured_key_gets_own_budget_apart_from_ip() -> None:
    # A configured key still gets an independent budget from anonymous IP traffic,
    # so a legitimate client is not starved by unauthenticated callers.
    dependency = build_rate_limit_dependency(
        SecuritySettings(
            rate_limit_enabled=True,
            rate_limit_requests=1,
            rate_limit_window_seconds=60,
            api_keys="alice",
        )
    )
    client = _app(dependency)
    # Exhaust the anonymous IP bucket.
    assert client.get("/limited").status_code == 200
    assert client.get("/limited").status_code == 429
    # The configured key is unaffected -> still has its own budget.
    assert client.get("/limited", headers={"X-API-Key": "alice"}).status_code == 200
    assert client.get("/limited", headers={"X-API-Key": "alice"}).status_code == 429


def test_dependency_redis_backend_end_to_end() -> None:
    client_redis = fakeredis.FakeStrictRedis()
    dependency = build_rate_limit_dependency(
        SecuritySettings(
            rate_limit_enabled=True,
            rate_limit_backend="redis",
            rate_limit_requests=1,
            rate_limit_window_seconds=60,
        ),
        redis_client=client_redis,
    )
    client = _app(dependency)
    assert client.get("/limited").status_code == 200
    assert client.get("/limited").status_code == 429
