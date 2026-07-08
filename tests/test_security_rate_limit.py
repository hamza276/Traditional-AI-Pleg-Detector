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


def test_dependency_limits_per_api_key() -> None:
    dependency = build_rate_limit_dependency(
        SecuritySettings(
            rate_limit_enabled=True, rate_limit_requests=1, rate_limit_window_seconds=60
        )
    )
    client = _app(dependency)
    assert client.get("/limited", headers={"X-API-Key": "alice"}).status_code == 200
    # Different key -> its own budget, even from the same client IP.
    assert client.get("/limited", headers={"X-API-Key": "bob"}).status_code == 200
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
