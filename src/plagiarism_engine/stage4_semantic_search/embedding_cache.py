"""Embedding cache interfaces and deterministic cache-key construction."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from plagiarism_engine.settings import Stage4Settings, default_settings


Float32Vector = NDArray[np.float32]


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

    This backend is intended for local development and tests. Production can
    replace it with Redis or another durable store implementing
    :class:`EmbeddingCacheBackend`.
    """

    def __init__(self) -> None:
        self._vectors: dict[str, Float32Vector] = {}

    def get_many(self, keys: Sequence[str]) -> Mapping[str, Float32Vector]:
        """Return copies of cached vectors for the requested ordered key list."""

        self._validate_keys(keys)
        found: dict[str, Float32Vector] = {}
        seen: set[str] = set()
        for key in keys:
            if key in seen:
                continue
            seen.add(key)
            vector = self._vectors.get(key)
            if vector is not None:
                found[key] = vector.copy()
        return found

    def set_many(self, items: Mapping[str, Float32Vector]) -> None:
        """Store float32 vectors by deterministic cache key."""

        if not isinstance(items, Mapping):
            raise TypeError("items must be a mapping.")
        for key in sorted(items):
            self._validate_key(key)
            vector = np.asarray(items[key], dtype=np.float32)
            if vector.ndim != 1:
                raise ValueError("cached embeddings must be 1-dimensional vectors.")
            self._vectors[key] = np.ascontiguousarray(vector, dtype=np.float32)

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
