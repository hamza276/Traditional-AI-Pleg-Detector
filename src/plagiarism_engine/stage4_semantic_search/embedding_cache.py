"""Embedding cache interfaces and deterministic cache-key construction."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import time
from typing import Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from plagiarism_engine.settings import Stage4Settings, StorageSettings, default_settings


LOGGER = logging.getLogger(__name__)

Float32Vector = NDArray[np.float32]

# Distinguishes "caller omitted ttl_seconds -> resolve from settings" from
# "caller explicitly passed ttl_seconds=None -> no expiry", since None is
# itself a meaningful, distinct value for this parameter.
_UNSET_TTL_SECONDS = object()


class EmbeddingCacheKeyBuilder:
    """Build platform-independent embedding cache keys.

    The key uses an explicit cryptographic digest over UTF-8 bytes. It never
    uses Python's process-randomized ``hash()`` function, making cache keys
    stable across machines and interpreter launches.
    """

    def __init__(
        self,
        *,
        namespace: str | None = None,
        digest_algorithm: str | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> None:
        """Create a cache-key builder.

        Args:
            namespace: Prefix used for all generated cache keys. Defaults to
                ``stage4_settings.cache_namespace`` when omitted.
            digest_algorithm: Any algorithm accepted by ``hashlib.new``.
                Defaults to ``stage4_settings.cache_digest_algorithm`` when
                omitted.
            stage4_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 4 group.
        """

        resolved_settings = stage4_settings or default_settings.stage4
        if namespace is None:
            namespace = resolved_settings.cache_namespace
        if digest_algorithm is None:
            digest_algorithm = resolved_settings.cache_digest_algorithm

        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string.")
        if not isinstance(digest_algorithm, str) or not digest_algorithm.strip():
            raise ValueError("digest_algorithm must be a non-empty string.")
        try:
            hashlib.new(digest_algorithm)
        except ValueError as exc:
            raise ValueError(f"unsupported digest algorithm: {digest_algorithm!r}") from exc

        self._namespace = namespace.strip(":")
        self._digest_algorithm = digest_algorithm

    @property
    def namespace(self) -> str:
        """Return the cache-key namespace."""

        return self._namespace

    @property
    def digest_algorithm(self) -> str:
        """Return the configured hashlib digest algorithm."""

        return self._digest_algorithm

    def build_key(
        self,
        *,
        model_id: str,
        text: str,
        language_code: str | None = None,
    ) -> str:
        """Build one deterministic cache key for a model/text/language tuple."""

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if language_code is not None and (
            not isinstance(language_code, str) or not language_code.strip()
        ):
            raise ValueError("language_code must be a non-empty string or None.")

        digest = hashlib.new(self._digest_algorithm)
        digest.update(model_id.encode("utf-8"))
        digest.update(b"\x1f")
        digest.update((language_code or "").encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(text.encode("utf-8"))
        return f"{self._namespace}:{model_id}:{language_code or 'und'}:{digest.hexdigest()}"

    def build_keys(
        self,
        *,
        model_id: str,
        texts: Sequence[str],
        language_codes: Sequence[str | None],
    ) -> tuple[str, ...]:
        """Build cache keys for ordered text/language sequences."""

        if len(texts) != len(language_codes):
            raise ValueError("texts and language_codes must have equal length.")
        return tuple(
            self.build_key(model_id=model_id, text=text, language_code=language_code)
            for text, language_code in zip(texts, language_codes)
        )


@runtime_checkable
class EmbeddingCacheBackend(Protocol):
    """Storage boundary for embedding vectors.

    Redis implementations should store vectors under the supplied string key as
    an opaque float32 payload plus metadata for dimension/model validation.
    """

    def get_many(self, keys: Sequence[str]) -> Mapping[str, Float32Vector]:
        """Return cached vectors for any keys that exist."""

    def set_many(self, items: Mapping[str, Float32Vector]) -> None:
        """Persist cache vectors by key."""


@dataclass(frozen=True, slots=True)
class CacheLookupStats:
    """Summary of cache usage for one embedding call."""

    requested: int
    hits: int
    misses: int


class InMemoryEmbeddingCache:
    """Deterministic process-local embedding cache backend.

    Bounded by ``max_size`` (least-recently-used entries are evicted first)
    and optionally by ``ttl_seconds`` (entries older than this, per
    ``clock``, are treated as absent and evicted lazily on access). Both
    caps default to the shared storage settings so unbounded growth -- a
    real memory leak for a long-running process such as the batch runner or
    a web server -- cannot happen by accident. Production can also replace
    this backend with Redis or another durable store implementing
    :class:`EmbeddingCacheBackend`.
    """

    def __init__(
        self,
        *,
        max_size: int | None = None,
        ttl_seconds: int | None = _UNSET_TTL_SECONDS,
        clock: Callable[[], float] | None = None,
        storage_settings: StorageSettings | None = None,
    ) -> None:
        """Create an in-memory embedding cache.

        Args:
            max_size: Maximum number of cached vectors before
                least-recently-used eviction. Defaults to
                ``storage_settings.embedding_cache_max_size``.
            ttl_seconds: Age (seconds, per ``clock``) after which a cached
                vector is treated as expired. Omit to default to
                ``storage_settings.embedding_cache_ttl_seconds``; pass
                ``None`` explicitly to disable expiry regardless of
                settings (``None`` is a meaningful value here, distinct
                from "unset").
            clock: Monotonic time source used for TTL bookkeeping. Defaults
                to ``time.monotonic``; tests may inject a fake clock for
                deterministic expiry without real sleeps.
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

        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._clock = clock or time.monotonic
        self._vectors: OrderedDict[str, Float32Vector] = OrderedDict()
        self._inserted_at: dict[str, float] = {}

    def get_many(self, keys: Sequence[str]) -> Mapping[str, Float32Vector]:
        """Return copies of cached vectors for the requested ordered key list.

        A cache hit refreshes the key's least-recently-used position.
        Expired entries (per ``ttl_seconds``) are evicted lazily and treated
        as absent.
        """

        self._validate_keys(keys)
        found: dict[str, Float32Vector] = {}
        seen: set[str] = set()
        now = self._clock()
        for key in keys:
            if key in seen:
                continue
            seen.add(key)
            if self._is_expired(key, now):
                self._evict_key(key)
                continue
            vector = self._vectors.get(key)
            if vector is not None:
                self._vectors.move_to_end(key)
                found[key] = vector.copy()
        return found

    def set_many(self, items: Mapping[str, Float32Vector]) -> None:
        """Store float32 vectors by deterministic cache key.

        Enforces the max-size bound after every write so the cache never
        transiently exceeds it even within one large ``set_many`` call.
        """

        if not isinstance(items, Mapping):
            raise TypeError("items must be a mapping.")
        now = self._clock()
        for key in sorted(items):
            self._validate_key(key)
            vector = np.asarray(items[key], dtype=np.float32)
            if vector.ndim != 1:
                raise ValueError("cached embeddings must be 1-dimensional vectors.")
            if key in self._vectors:
                self._vectors.move_to_end(key)
            self._vectors[key] = np.ascontiguousarray(vector, dtype=np.float32)
            self._inserted_at[key] = now
            self._evict_if_over_capacity()

    def _is_expired(self, key: str, now: float) -> bool:
        if self._ttl_seconds is None:
            return False
        inserted = self._inserted_at.get(key)
        if inserted is None:
            return False
        return (now - inserted) > self._ttl_seconds

    def _evict_key(self, key: str) -> None:
        self._vectors.pop(key, None)
        self._inserted_at.pop(key, None)

    def _evict_if_over_capacity(self) -> None:
        while len(self._vectors) > self._max_size:
            oldest_key, _ = self._vectors.popitem(last=False)
            self._inserted_at.pop(oldest_key, None)

    @staticmethod
    def _validate_keys(keys: Sequence[str]) -> None:
        if not isinstance(keys, Sequence):
            raise TypeError("keys must be a sequence.")
        for key in keys:
            InMemoryEmbeddingCache._validate_key(key)

    @staticmethod
    def _validate_key(key: object) -> None:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("cache keys must be non-empty strings.")


def build_default_embedding_cache_backend(
    *,
    storage_settings: StorageSettings | None = None,
) -> EmbeddingCacheBackend:
    """Construct the ``EmbeddingCacheBackend`` selected by ``storage_settings``.

    Defaults to :class:`InMemoryEmbeddingCache` (``"memory"``). Selecting
    ``"redis"`` lazily imports and constructs
    :class:`~plagiarism_engine.stage4_semantic_search.redis_embedding_cache.RedisEmbeddingCacheBackend`
    so environments without the ``redis`` package never pay an import cost
    unless ``"redis"`` is actually selected. Note this factory is not wired
    as ``VectorEmbeddingEngine``'s own default (that stays ``None`` /
    disabled unless a caller injects a backend) -- it exists for callers
    such as the batch runner that explicitly want a bounded cache.

    Raises:
        ValueError: If ``storage_settings.embedding_cache_backend`` is not
            one of ``"memory"`` or ``"redis"``.
    """

    resolved_settings = storage_settings or default_settings.storage
    backend = resolved_settings.embedding_cache_backend
    if backend == "memory":
        LOGGER.debug(
            "embedding cache backend selected",
            extra={"event": "embedding_cache_backend_selected", "backend": "memory"},
        )
        return InMemoryEmbeddingCache(storage_settings=resolved_settings)
    if backend == "redis":
        from .redis_embedding_cache import RedisEmbeddingCacheBackend

        LOGGER.info(
            "embedding cache backend selected",
            extra={"event": "embedding_cache_backend_selected", "backend": "redis"},
        )
        return RedisEmbeddingCacheBackend(storage_settings=resolved_settings)
    raise ValueError(f"unsupported storage.embedding_cache_backend: {backend!r}.")
