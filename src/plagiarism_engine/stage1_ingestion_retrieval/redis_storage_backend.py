"""Redis-backed ``StorageBackend`` implementation for ``MinHashLSHRetriever``.

This module is import-safe when the ``redis`` package is not installed: the
``redis`` module is only imported inside :func:`_load_redis_client_module`,
and only when :class:`RedisStorageBackend` actually needs to build its own
client (never at package import time, and never when a caller injects an
already-constructed client). ``InMemoryStorageBackend`` in
``minhash_lsh_retriever`` remains the runtime default; this backend is only
selected when ``settings.storage.retrieval_backend == "redis"``.

Bucket membership is stored as native Redis sets (``SADD``/``SREM``/
``SMEMBERS``), matching the mapping already documented on the
``StorageBackend`` protocol. Signatures, metadata, and bucket-key lists are
stored as single JSON-encoded string values (``SET``/``GET``) -- simple and
robust to round-trip, and not a hot path (the hot path is bucket membership
lookups, which stay native Redis sets).
"""

from __future__ import annotations

import json
import math
from typing import Mapping, Sequence

from plagiarism_engine.settings import StorageSettings, default_settings

from .minhash_lsh_retriever import ChunkMetadata, ChunkMinHashSignature, MetadataValue


def _load_redis_client_module():
    """Import ``redis`` lazily, raising a precise, actionable error if absent."""

    try:
        import redis
    except ModuleNotFoundError as exc:
        missing_name = exc.name or "unknown"
        raise RuntimeError(
            "the 'redis' package is required to construct a default "
            "RedisStorageBackend client. Install redis in the active "
            f"environment (missing dependency: {missing_name!r}), inject an "
            "already-constructed client via the `client` argument, or select "
            "storage.retrieval_backend='memory' to use the in-memory backend."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "the 'redis' package could not be imported. Verify that redis "
            "and its runtime dependencies are installed in the active "
            "environment, or select storage.retrieval_backend='memory'."
        ) from exc
    return redis


class RedisStorageBackend:
    """Redis-backed ``StorageBackend`` satisfying the existing protocol.

    Every key is namespaced under ``{redis_key_prefix}:`` so multiple
    applications can safely share one Redis instance/database.
    """

    def __init__(
        self,
        *,
        client: object | None = None,
        storage_settings: StorageSettings | None = None,
    ) -> None:
        """Create a Redis-backed storage backend.

        Args:
            client: An already-constructed redis client (e.g. a real
                ``redis.Redis`` instance or a ``fakeredis.FakeRedis`` for
                tests). When omitted, a client is lazily built from
                ``storage_settings`` (requires the ``redis`` package).
            storage_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                storage group.
        """

        resolved_settings = storage_settings or default_settings.storage
        if client is not None:
            self._client = client
        else:
            redis = _load_redis_client_module()
            self._client = redis.Redis.from_url(
                resolved_settings.redis_url,
                socket_timeout=resolved_settings.redis_socket_timeout_seconds,
                socket_connect_timeout=resolved_settings.redis_socket_timeout_seconds,
            )
        if not isinstance(resolved_settings.redis_key_prefix, str) or not (
            resolved_settings.redis_key_prefix.strip()
        ):
            raise ValueError("redis_key_prefix must be a non-empty string.")
        self._prefix = resolved_settings.redis_key_prefix
        self._ttl_seconds = resolved_settings.retrieval_ttl_seconds
        if self._ttl_seconds is not None and self._ttl_seconds <= 0:
            raise ValueError("retrieval_ttl_seconds must be a positive integer or None.")

    # -- StorageBackend protocol ---------------------------------------------

    def add_to_bucket(self, bucket_key: str, chunk_id: str) -> None:
        """Add ``chunk_id`` to an LSH bucket."""

        self._validate_key(bucket_key, "bucket_key")
        self._validate_key(chunk_id, "chunk_id")
        redis_key = self._bucket_key(bucket_key)
        self._client.sadd(redis_key, chunk_id)
        if self._ttl_seconds is not None:
            self._client.expire(redis_key, self._ttl_seconds)

    def get_bucket_members(self, bucket_key: str) -> frozenset[str]:
        """Return all chunk ids currently stored in an LSH bucket."""

        self._validate_key(bucket_key, "bucket_key")
        members = self._client.smembers(self._bucket_key(bucket_key))
        return frozenset(_decode_str(member) for member in members)

    def remove_from_bucket(self, bucket_key: str, chunk_id: str) -> None:
        """Remove ``chunk_id`` from an LSH bucket if present."""

        self._validate_key(bucket_key, "bucket_key")
        self._validate_key(chunk_id, "chunk_id")
        self._client.srem(self._bucket_key(bucket_key), chunk_id)

    def save_signature(self, signature: ChunkMinHashSignature) -> None:
        """Persist a chunk MinHash signature."""

        if not isinstance(signature, ChunkMinHashSignature):
            raise TypeError("signature must be a ChunkMinHashSignature.")
        payload = {
            "document_id": signature.document_id,
            "chunk_id": signature.chunk_id,
            "hashvalues": list(signature.hashvalues),
            "num_perm": signature.num_perm,
            "hash_seed": signature.hash_seed,
            "token_count": signature.token_count,
        }
        self._set_json(self._signature_key(signature.chunk_id), payload)

    def load_signature(self, chunk_id: str) -> ChunkMinHashSignature | None:
        """Load a chunk MinHash signature by chunk id."""

        self._validate_key(chunk_id, "chunk_id")
        payload = self._get_json(self._signature_key(chunk_id))
        if payload is None:
            return None
        return ChunkMinHashSignature(
            document_id=payload["document_id"],
            chunk_id=payload["chunk_id"],
            hashvalues=tuple(payload["hashvalues"]),
            num_perm=payload["num_perm"],
            hash_seed=payload["hash_seed"],
            token_count=payload["token_count"],
        )

    def delete_signature(self, chunk_id: str) -> None:
        """Delete a stored chunk signature if present."""

        self._validate_key(chunk_id, "chunk_id")
        self._client.delete(self._signature_key(chunk_id))

    def save_chunk_metadata(self, chunk_id: str, metadata: ChunkMetadata) -> None:
        """Persist chunk metadata for audit and retrieval diagnostics."""

        self._validate_key(chunk_id, "chunk_id")
        self._validate_metadata(metadata)
        self._set_json(self._metadata_key(chunk_id), dict(metadata))

    def load_chunk_metadata(self, chunk_id: str) -> dict[str, MetadataValue] | None:
        """Load chunk metadata by chunk id."""

        self._validate_key(chunk_id, "chunk_id")
        return self._get_json(self._metadata_key(chunk_id))

    def delete_chunk_metadata(self, chunk_id: str) -> None:
        """Delete stored chunk metadata if present."""

        self._validate_key(chunk_id, "chunk_id")
        self._client.delete(self._metadata_key(chunk_id))

    def save_chunk_bucket_keys(self, chunk_id: str, bucket_keys: Sequence[str]) -> None:
        """Persist bucket keys that contain ``chunk_id`` for later deletion."""

        self._validate_key(chunk_id, "chunk_id")
        if not isinstance(bucket_keys, Sequence) or isinstance(bucket_keys, (str, bytes)):
            raise TypeError("bucket_keys must be a sequence of strings.")
        normalized: list[str] = []
        for bucket_key in bucket_keys:
            self._validate_key(bucket_key, "bucket_key")
            normalized.append(bucket_key)
        self._set_json(self._bucket_keys_key(chunk_id), list(dict.fromkeys(normalized)))

    def load_chunk_bucket_keys(self, chunk_id: str) -> tuple[str, ...]:
        """Load bucket keys associated with ``chunk_id``."""

        self._validate_key(chunk_id, "chunk_id")
        payload = self._get_json(self._bucket_keys_key(chunk_id))
        return tuple(payload) if payload is not None else ()

    def delete_chunk_bucket_keys(self, chunk_id: str) -> None:
        """Delete stored bucket-key references for ``chunk_id``."""

        self._validate_key(chunk_id, "chunk_id")
        self._client.delete(self._bucket_keys_key(chunk_id))

    # -- key namespacing ------------------------------------------------------

    def _bucket_key(self, bucket_key: str) -> str:
        return f"{self._prefix}:bucket:{bucket_key}"

    def _signature_key(self, chunk_id: str) -> str:
        return f"{self._prefix}:signature:{chunk_id}"

    def _metadata_key(self, chunk_id: str) -> str:
        return f"{self._prefix}:metadata:{chunk_id}"

    def _bucket_keys_key(self, chunk_id: str) -> str:
        return f"{self._prefix}:bucket_keys:{chunk_id}"

    # -- JSON value helpers -----------------------------------------------------

    def _set_json(self, key: str, value: object) -> None:
        encoded = json.dumps(value).encode("utf-8")
        if self._ttl_seconds is not None:
            self._client.set(key, encoded, ex=self._ttl_seconds)
        else:
            self._client.set(key, encoded)

    def _get_json(self, key: str) -> object | None:
        raw = self._client.get(key)
        if raw is None:
            return None
        return json.loads(_decode_str(raw))

    @staticmethod
    def _validate_key(value: str, name: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string.")
        if not value.strip():
            raise ValueError(f"{name} must not be empty.")

    @staticmethod
    def _validate_metadata(metadata: ChunkMetadata) -> None:
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping.")
        for key, value in metadata.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("metadata keys must be non-empty strings.")
            if not isinstance(value, (str, int, float, bool)):
                raise TypeError(
                    "metadata values must be strings, integers, floats, or booleans."
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("metadata float values must be finite.")


def _decode_str(value: bytes | str) -> str:
    """Decode a redis-py response value to ``str`` regardless of client config."""

    return value.decode("utf-8") if isinstance(value, bytes) else value


__all__ = ["RedisStorageBackend"]
