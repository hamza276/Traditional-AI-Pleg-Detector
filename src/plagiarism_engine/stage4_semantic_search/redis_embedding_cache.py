"""Redis-backed ``EmbeddingCacheBackend`` with TTL and max-size/LRU eviction.

This module is import-safe when the ``redis`` package is not installed: the
``redis`` module is only imported inside :func:`_load_redis_client_module`,
and only when :class:`RedisEmbeddingCacheBackend` actually needs to build
its own client (never at package import time, and never when a caller
injects an already-constructed client). ``InMemoryEmbeddingCache`` remains
the runtime default; this backend is only selected when
``settings.storage.embedding_cache_backend == "redis"``.

Vectors are stored as raw float32 bytes (compact, no JSON/text overhead). A
companion Redis sorted set tracks access order (score = a monotonically
increasing counter, touched on both read and write) so the cache can evict
the least-recently-used entries once ``max_size`` is exceeded -- Redis's own
``maxmemory`` eviction policy is instance-wide and cannot bound just one
application's namespace.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from plagiarism_engine.settings import StorageSettings, default_settings

from .embedding_cache import Float32Vector

# Distinguishes "caller omitted ttl_seconds -> resolve from settings" from
# "caller explicitly passed ttl_seconds=None -> no expiry", since None is
# itself a meaningful, distinct value for this parameter.
_UNSET_TTL_SECONDS = object()


def _load_redis_client_module():
    """Import ``redis`` lazily, raising a precise, actionable error if absent."""

    try:
        import redis
    except ModuleNotFoundError as exc:
        missing_name = exc.name or "unknown"
        raise RuntimeError(
            "the 'redis' package is required to construct a default "
            "RedisEmbeddingCacheBackend client. Install redis in the active "
            f"environment (missing dependency: {missing_name!r}), inject an "
            "already-constructed client via the `client` argument, or select "
            "storage.embedding_cache_backend='memory' to use the in-memory cache."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "the 'redis' package could not be imported. Verify that redis "
            "and its runtime dependencies are installed in the active "
            "environment, or select storage.embedding_cache_backend='memory'."
        ) from exc
    return redis


class RedisEmbeddingCacheBackend:
    """Redis-backed embedding cache satisfying the ``EmbeddingCacheBackend`` protocol."""

    def __init__(
        self,
        *,
        client: object | None = None,
        max_size: int | None = None,
        ttl_seconds: int | None = _UNSET_TTL_SECONDS,
        storage_settings: StorageSettings | None = None,
    ) -> None:
        """Create a Redis-backed embedding cache.

        Args:
            client: An already-constructed redis client (e.g. a real
                ``redis.Redis`` instance or a ``fakeredis.FakeRedis`` for
                tests). When omitted, a client is lazily built from
                ``storage_settings`` (requires the ``redis`` package).
            max_size: Maximum number of cached vectors before
                least-recently-used eviction. Defaults to
                ``storage_settings.embedding_cache_max_size``.
            ttl_seconds: Expiry applied to each cached vector via Redis
                ``EX``. Omit to default to
                ``storage_settings.embedding_cache_ttl_seconds``; pass
                ``None`` explicitly to disable expiry regardless of
                settings.
            storage_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                storage group.
        """

        resolved_settings = storage_settings or default_settings.storage
        if max_size is None:
            max_size = resolved_settings.embedding_cache_max_size
        if ttl_seconds is _UNSET_TTL_SECONDS:
            ttl_seconds = resolved_settings.embedding_cache_ttl_seconds

        if not isinstance(max_size, int) or max_size <= 0:
            raise ValueError("max_size must be a positive integer.")
        if ttl_seconds is not None and (
            not isinstance(ttl_seconds, int) or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a positive integer or None.")
        if not isinstance(resolved_settings.redis_key_prefix, str) or not (
            resolved_settings.redis_key_prefix.strip()
        ):
            raise ValueError("redis_key_prefix must be a non-empty string.")

        if client is not None:
            self._client = client
        else:
            redis = _load_redis_client_module()
            self._client = redis.Redis.from_url(
                resolved_settings.redis_url,
                socket_timeout=resolved_settings.redis_socket_timeout_seconds,
                socket_connect_timeout=resolved_settings.redis_socket_timeout_seconds,
            )

        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        prefix = resolved_settings.redis_key_prefix
        self._value_prefix = f"{prefix}:embedding_cache:value:"
        self._lru_key = f"{prefix}:embedding_cache:lru"
        self._counter_key = f"{prefix}:embedding_cache:counter"

    def get_many(self, keys: Sequence[str]) -> Mapping[str, Float32Vector]:
        """Return cached vectors for any keys that exist, touching their LRU score."""

        if not isinstance(keys, Sequence) or isinstance(keys, (str, bytes)):
            raise TypeError("keys must be a sequence of strings.")
        found: dict[str, Float32Vector] = {}
        touched: list[str] = []
        missing: list[str] = []
        seen: set[str] = set()
        for key in keys:
            self._validate_key(key)
            if key in seen:
                continue
            seen.add(key)
            raw = self._client.get(self._value_prefix + key)
            if raw is None:
                # The value key is absent (never cached, or expired via TTL).
                # Prune any stale LRU member so an expired key does not linger
                # in the sorted set and inflate the eviction budget with a
                # ghost (zrem on a non-member is a harmless no-op).
                missing.append(key)
                continue
            found[key] = np.frombuffer(raw, dtype=np.float32).copy()
            touched.append(key)
        if missing:
            self._prune_lru_members(missing)
        if touched:
            self._touch(touched)
        return found

    def set_many(self, items: Mapping[str, Float32Vector]) -> None:
        """Persist cache vectors by key, then enforce the max-size/LRU bound."""

        if not isinstance(items, Mapping):
            raise TypeError("items must be a mapping.")
        written: list[str] = []
        for key in sorted(items):
            self._validate_key(key)
            vector = np.asarray(items[key], dtype=np.float32)
            if vector.ndim != 1:
                raise ValueError("cached embeddings must be 1-dimensional vectors.")
            payload = np.ascontiguousarray(vector, dtype=np.float32).tobytes()
            redis_key = self._value_prefix + key
            if self._ttl_seconds is not None:
                self._client.set(redis_key, payload, ex=self._ttl_seconds)
            else:
                self._client.set(redis_key, payload)
            written.append(key)
        if written:
            self._touch(written)
        self._evict_if_over_capacity()

    def _touch(self, keys: list[str]) -> None:
        """Bump each key's LRU score to a fresh monotonically increasing value."""

        for key in keys:
            score = self._client.incr(self._counter_key)
            self._client.zadd(self._lru_key, {key: score})

    def _evict_if_over_capacity(self) -> None:
        # Members whose underlying value key has expired via TTL are still in
        # the LRU sorted set. Prune those ghosts first so the eviction budget
        # reflects only live entries -- otherwise ``zcard`` counts expired keys
        # and would prematurely evict genuinely-live entries.
        members = self._client.zrange(self._lru_key, 0, -1)
        if not members:
            return
        live: list[object] = []
        dead: list[object] = []
        for member in members:
            key = member.decode("utf-8") if isinstance(member, bytes) else member
            if self._client.exists(self._value_prefix + key):
                live.append(member)
            else:
                dead.append(member)
        if dead:
            self._client.zrem(self._lru_key, *dead)

        overflow = len(live) - self._max_size
        if overflow <= 0:
            return
        # ``live`` preserves the ascending-score (oldest-first) order from
        # ``zrange``, so the first ``overflow`` live members are the true LRU
        # entries to evict.
        stale = live[:overflow]
        for member in stale:
            key = member.decode("utf-8") if isinstance(member, bytes) else member
            self._client.delete(self._value_prefix + key)
        self._client.zrem(self._lru_key, *stale)

    def _prune_lru_members(self, keys: Sequence[str]) -> None:
        """Drop LRU sorted-set members for keys with no live value entry."""

        if keys:
            self._client.zrem(self._lru_key, *keys)

    @staticmethod
    def _validate_key(key: object) -> None:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("cache keys must be non-empty strings.")


__all__ = ["RedisEmbeddingCacheBackend"]
