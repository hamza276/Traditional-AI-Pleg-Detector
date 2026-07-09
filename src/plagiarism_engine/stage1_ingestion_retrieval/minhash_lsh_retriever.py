"""Chunk-level MinHash LSH retrieval with injectable storage."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import logging
import math
import threading
from typing import Iterable, Mapping, Protocol, Sequence, runtime_checkable

import mmh3

from plagiarism_engine.settings import Stage1Settings, StorageSettings, default_settings

from .tokenizer_chunker import TextChunk


LOGGER = logging.getLogger(__name__)


MetadataValue = str | int | float | bool
ChunkMetadata = Mapping[str, MetadataValue]


def _load_datasketch_minhash() -> type:
    """Load ``datasketch.MinHash`` only when signatures are built.

    Recent ``datasketch`` releases import their LSH modules from package
    ``__init__`` and therefore require SciPy even if this project only uses
    ``MinHash``. Keeping the import lazy prevents unrelated Stage 1 modules
    from failing at import time and gives operators a precise dependency error
    at the point where MinHash functionality is actually needed.
    """

    try:
        from datasketch import MinHash
    except ModuleNotFoundError as exc:
        missing_name = exc.name or "unknown"
        raise RuntimeError(
            "datasketch.MinHash is required to build chunk signatures. "
            "Install datasketch with its runtime dependencies in the active "
            f"environment; missing dependency: {missing_name!r}."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "datasketch.MinHash could not be imported. Verify that datasketch "
            "and its runtime dependencies are installed in the active environment."
        ) from exc

    return MinHash


@dataclass(frozen=True, slots=True)
class ChunkMinHashSignature:
    """Serializable MinHash signature for one text chunk.

    Attributes:
        document_id: Parent document identifier.
        chunk_id: Stable chunk identifier.
        hashvalues: MinHash permutation values as immutable integers.
        num_perm: Number of MinHash permutations used to build the signature.
        hash_seed: Seed used by ``datasketch.MinHash``.
        token_count: Number of input tokens or k-grams used for the signature.
    """

    document_id: str
    chunk_id: str
    hashvalues: tuple[int, ...]
    num_perm: int
    hash_seed: int
    token_count: int


@dataclass(frozen=True, slots=True)
class LSHChunkCandidate:
    """Chunk-level candidate returned by LSH retrieval."""

    document_id: str
    chunk_id: str
    estimated_jaccard: float
    matched_bands: int


@runtime_checkable
class StorageBackend(Protocol):
    """Storage protocol for Redis-ready LSH persistence.

    A Redis implementation can map these methods to the following structures:

    * bucket membership: ``SADD/SREM/SMEMBERS lsh:{namespace}:band:*``
    * signatures: ``HSET signature:{chunk_id}`` or binary payloads
    * metadata: ``HSET chunk:{chunk_id}:metadata``
    * chunk bucket keys: ``SADD chunk:{chunk_id}:bucket_keys``

    Implementations must return copies or immutable values so callers cannot
    mutate backend state accidentally.
    """

    def add_to_bucket(self, bucket_key: str, chunk_id: str) -> None:
        """Add ``chunk_id`` to an LSH bucket."""

    def get_bucket_members(self, bucket_key: str) -> frozenset[str]:
        """Return all chunk ids currently stored in an LSH bucket."""

    def remove_from_bucket(self, bucket_key: str, chunk_id: str) -> None:
        """Remove ``chunk_id`` from an LSH bucket if present."""

    def save_signature(self, signature: ChunkMinHashSignature) -> None:
        """Persist a chunk MinHash signature."""

    def load_signature(self, chunk_id: str) -> ChunkMinHashSignature | None:
        """Load a chunk MinHash signature by chunk id."""

    def delete_signature(self, chunk_id: str) -> None:
        """Delete a stored chunk signature if present."""

    def save_chunk_metadata(self, chunk_id: str, metadata: ChunkMetadata) -> None:
        """Persist chunk metadata for audit and retrieval diagnostics."""

    def load_chunk_metadata(self, chunk_id: str) -> dict[str, MetadataValue] | None:
        """Load chunk metadata by chunk id."""

    def delete_chunk_metadata(self, chunk_id: str) -> None:
        """Delete stored chunk metadata if present."""

    def save_chunk_bucket_keys(self, chunk_id: str, bucket_keys: Sequence[str]) -> None:
        """Persist bucket keys that contain ``chunk_id`` for later deletion."""

    def load_chunk_bucket_keys(self, chunk_id: str) -> tuple[str, ...]:
        """Load bucket keys associated with ``chunk_id``."""

    def delete_chunk_bucket_keys(self, chunk_id: str) -> None:
        """Delete stored bucket-key references for ``chunk_id``."""


class InMemoryStorageBackend:
    """Thread-safe in-memory ``StorageBackend`` implementation.

    This backend is intended for local development and unit tests. Production
    deployments should provide a Redis-backed implementation of
    :class:`StorageBackend`.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._buckets: dict[str, set[str]] = {}
        self._signatures: dict[str, ChunkMinHashSignature] = {}
        self._metadata: dict[str, dict[str, MetadataValue]] = {}
        self._chunk_bucket_keys: dict[str, tuple[str, ...]] = {}

    def add_to_bucket(self, bucket_key: str, chunk_id: str) -> None:
        self._validate_key(bucket_key, "bucket_key")
        self._validate_key(chunk_id, "chunk_id")
        with self._lock:
            self._buckets.setdefault(bucket_key, set()).add(chunk_id)

    def get_bucket_members(self, bucket_key: str) -> frozenset[str]:
        self._validate_key(bucket_key, "bucket_key")
        with self._lock:
            return frozenset(self._buckets.get(bucket_key, set()))

    def remove_from_bucket(self, bucket_key: str, chunk_id: str) -> None:
        self._validate_key(bucket_key, "bucket_key")
        self._validate_key(chunk_id, "chunk_id")
        with self._lock:
            members = self._buckets.get(bucket_key)
            if members is None:
                return
            members.discard(chunk_id)
            if not members:
                del self._buckets[bucket_key]

    def save_signature(self, signature: ChunkMinHashSignature) -> None:
        if not isinstance(signature, ChunkMinHashSignature):
            raise TypeError("signature must be a ChunkMinHashSignature.")
        with self._lock:
            self._signatures[signature.chunk_id] = signature

    def load_signature(self, chunk_id: str) -> ChunkMinHashSignature | None:
        self._validate_key(chunk_id, "chunk_id")
        with self._lock:
            return self._signatures.get(chunk_id)

    def delete_signature(self, chunk_id: str) -> None:
        self._validate_key(chunk_id, "chunk_id")
        with self._lock:
            self._signatures.pop(chunk_id, None)

    def save_chunk_metadata(self, chunk_id: str, metadata: ChunkMetadata) -> None:
        self._validate_key(chunk_id, "chunk_id")
        self._validate_metadata(metadata)
        with self._lock:
            self._metadata[chunk_id] = dict(metadata)

    def load_chunk_metadata(self, chunk_id: str) -> dict[str, MetadataValue] | None:
        self._validate_key(chunk_id, "chunk_id")
        with self._lock:
            metadata = self._metadata.get(chunk_id)
            return None if metadata is None else dict(metadata)

    def delete_chunk_metadata(self, chunk_id: str) -> None:
        self._validate_key(chunk_id, "chunk_id")
        with self._lock:
            self._metadata.pop(chunk_id, None)

    def save_chunk_bucket_keys(self, chunk_id: str, bucket_keys: Sequence[str]) -> None:
        self._validate_key(chunk_id, "chunk_id")
        if not isinstance(bucket_keys, Sequence):
            raise TypeError("bucket_keys must be a sequence of strings.")

        normalized_keys: list[str] = []
        for bucket_key in bucket_keys:
            self._validate_key(bucket_key, "bucket_key")
            normalized_keys.append(bucket_key)

        with self._lock:
            self._chunk_bucket_keys[chunk_id] = tuple(dict.fromkeys(normalized_keys))

    def load_chunk_bucket_keys(self, chunk_id: str) -> tuple[str, ...]:
        self._validate_key(chunk_id, "chunk_id")
        with self._lock:
            return self._chunk_bucket_keys.get(chunk_id, ())

    def delete_chunk_bucket_keys(self, chunk_id: str) -> None:
        self._validate_key(chunk_id, "chunk_id")
        with self._lock:
            self._chunk_bucket_keys.pop(chunk_id, None)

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


def build_default_storage_backend(
    *,
    storage_settings: StorageSettings | None = None,
) -> StorageBackend:
    """Construct the ``StorageBackend`` selected by ``storage_settings``.

    Defaults to :class:`InMemoryStorageBackend` (``"memory"``, the runtime
    default -- nothing changes for callers who never configure
    ``storage.retrieval_backend``). Selecting ``"redis"`` lazily imports and
    constructs
    :class:`~plagiarism_engine.stage1_ingestion_retrieval.redis_storage_backend.RedisStorageBackend`
    so environments without the ``redis`` package never pay an import cost
    unless ``"redis"`` is actually selected.

    Raises:
        ValueError: If ``storage_settings.retrieval_backend`` is not one of
            ``"memory"`` or ``"redis"``.
    """

    resolved_settings = storage_settings or default_settings.storage
    backend = resolved_settings.retrieval_backend
    if backend == "memory":
        LOGGER.debug(
            "retrieval storage backend selected",
            extra={"event": "storage_backend_selected", "backend": "memory"},
        )
        return InMemoryStorageBackend()
    if backend == "redis":
        from .redis_storage_backend import RedisStorageBackend

        LOGGER.info(
            "retrieval storage backend selected",
            extra={"event": "storage_backend_selected", "backend": "redis"},
        )
        return RedisStorageBackend(storage_settings=resolved_settings)
    raise ValueError(f"unsupported storage.retrieval_backend: {backend!r}.")


class MinHashLSHRetriever:
    """Chunk-level approximate retrieval using MinHash and explicit LSH bands.

    This retriever intentionally does not use ``datasketch.MinHashLSH`` because
    storage must be injected and production deployments need predictable
    Redis-compatible persistence primitives.
    """

    def __init__(
        self,
        *,
        storage_backend: StorageBackend,
        num_perm: int | None = None,
        threshold: float | None = None,
        num_bands: int | None = None,
        hash_seed: int | None = None,
        namespace: str | None = None,
        max_candidates_per_query: int | None = None,
        stage1_settings: Stage1Settings | None = None,
    ) -> None:
        """Create a chunk-level MinHash LSH retriever.

        Args:
            storage_backend: Injected persistence backend.
            num_perm: Number of MinHash permutations. Defaults to
                ``stage1_settings.num_perm`` when omitted.
            threshold: Minimum estimated Jaccard similarity returned by
                ``query``. Defaults to ``stage1_settings.threshold`` when
                omitted.
            num_bands: Number of LSH bands. ``num_perm`` must be divisible by
                this value. Defaults to ``stage1_settings.num_bands`` when
                omitted.
            hash_seed: Fixed seed for MinHash and bucket hashing. Defaults to
                ``stage1_settings.hash_seed`` when omitted.
            namespace: Logical namespace included in Redis-ready bucket keys.
                Defaults to ``stage1_settings.namespace`` when omitted.
            max_candidates_per_query: Hard cap on the number of bucket-matched
                candidates that are scored (signature loaded and Jaccard
                estimated) per ``query`` call. Candidates are ranked by
                descending matched-band count (then ascending chunk id) before
                the cap is applied, so the most-evidenced candidates are kept.
                This bounds per-query cost when a boilerplate/common chunk
                creates a "hot" LSH bucket shared by many chunks. Defaults to
                ``stage1_settings.max_candidates_per_query`` when omitted.
            stage1_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 1 group.

        Raises:
            TypeError: If parameters have invalid types.
            ValueError: If numeric parameters are outside accepted ranges.
        """

        resolved_settings = stage1_settings or default_settings.stage1
        if num_perm is None:
            num_perm = resolved_settings.num_perm
        if threshold is None:
            threshold = resolved_settings.threshold
        if num_bands is None:
            num_bands = resolved_settings.num_bands
        if hash_seed is None:
            hash_seed = resolved_settings.hash_seed
        if namespace is None:
            namespace = resolved_settings.namespace
        if max_candidates_per_query is None:
            max_candidates_per_query = resolved_settings.max_candidates_per_query

        if not isinstance(storage_backend, StorageBackend):
            raise TypeError("storage_backend must implement StorageBackend.")
        if not isinstance(num_perm, int):
            raise TypeError("num_perm must be an integer.")
        if not isinstance(num_bands, int):
            raise TypeError("num_bands must be an integer.")
        if not isinstance(hash_seed, int):
            raise TypeError("hash_seed must be an integer.")
        if not isinstance(threshold, (int, float)):
            raise TypeError("threshold must be numeric.")
        if not isinstance(namespace, str):
            raise TypeError("namespace must be a string.")
        if not isinstance(max_candidates_per_query, int):
            raise TypeError("max_candidates_per_query must be an integer.")

        threshold_float = float(threshold)
        if num_perm <= 0:
            raise ValueError("num_perm must be greater than zero.")
        if num_bands <= 0:
            raise ValueError("num_bands must be greater than zero.")
        if num_perm % num_bands != 0:
            raise ValueError("num_perm must be divisible by num_bands.")
        if threshold_float < 0.0 or threshold_float > 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        if not math.isfinite(threshold_float):
            raise ValueError("threshold must be finite.")
        if not namespace.strip():
            raise ValueError("namespace must not be empty.")
        if ":" in namespace:
            raise ValueError("namespace must not contain ':'.")
        if max_candidates_per_query <= 0:
            raise ValueError("max_candidates_per_query must be greater than zero.")

        self._storage = storage_backend
        self._num_perm = num_perm
        self._threshold = threshold_float
        self._num_bands = num_bands
        self._rows_per_band = num_perm // num_bands
        self._hash_seed = hash_seed
        self._namespace = namespace
        self._max_candidates_per_query = max_candidates_per_query

    @property
    def num_perm(self) -> int:
        """Return the configured MinHash permutation count."""

        return self._num_perm

    @property
    def threshold(self) -> float:
        """Return the query similarity threshold."""

        return self._threshold

    @property
    def num_bands(self) -> int:
        """Return the configured number of LSH bands."""

        return self._num_bands

    @property
    def rows_per_band(self) -> int:
        """Return the number of MinHash rows per LSH band."""

        return self._rows_per_band

    @property
    def max_candidates_per_query(self) -> int:
        """Return the per-query cap on candidates scored before truncation."""

        return self._max_candidates_per_query

    def build_signature(
        self,
        *,
        document_id: str,
        chunk_id: str,
        tokens_or_kgrams: Iterable[str],
    ) -> ChunkMinHashSignature:
        """Build a deterministic MinHash signature for one chunk.

        Args:
            document_id: Parent document identifier.
            chunk_id: Stable chunk identifier.
            tokens_or_kgrams: Iterable of token strings or k-gram strings.

        Returns:
            Serializable :class:`ChunkMinHashSignature`.

        Raises:
            TypeError: If inputs are not strings or iterable as required.
            ValueError: If identifiers are empty or no usable tokens are
                provided.
        """

        self._validate_identifier(document_id, "document_id")
        self._validate_identifier(chunk_id, "chunk_id")

        minhash_cls = _load_datasketch_minhash()
        minhash = minhash_cls(num_perm=self._num_perm, seed=self._hash_seed)
        token_count = 0

        try:
            iterator = iter(tokens_or_kgrams)
        except TypeError as exc:
            raise TypeError("tokens_or_kgrams must be an iterable of strings.") from exc

        for item in iterator:
            if not isinstance(item, str):
                raise TypeError("tokens_or_kgrams must contain only strings.")
            if item == "":
                continue
            minhash.update(item.encode("utf-8"))
            token_count += 1

        if token_count == 0:
            raise ValueError("cannot build a MinHash signature from empty input.")

        return ChunkMinHashSignature(
            document_id=document_id,
            chunk_id=chunk_id,
            hashvalues=tuple(int(value) for value in minhash.hashvalues),
            num_perm=self._num_perm,
            hash_seed=self._hash_seed,
            token_count=token_count,
        )

    def build_signature_for_chunk(self, chunk: TextChunk) -> ChunkMinHashSignature:
        """Build a MinHash signature from a ``TextChunk``."""

        if not isinstance(chunk, TextChunk):
            raise TypeError("chunk must be a TextChunk.")
        return self.build_signature(
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            tokens_or_kgrams=chunk.tokens,
        )

    def index_chunk(
        self,
        signature: ChunkMinHashSignature,
        *,
        metadata: ChunkMetadata | None = None,
    ) -> None:
        """Insert or update one chunk in the LSH index.

        Args:
            signature: Signature for the chunk being indexed.
            metadata: Optional Redis-compatible metadata values.

        Raises:
            TypeError: If the signature or metadata is invalid.
            ValueError: If the signature was built with incompatible settings.
        """

        self._validate_signature(signature)

        self.remove_chunk(signature.chunk_id)

        bucket_keys = self.bucket_keys_for_signature(signature)
        for bucket_key in bucket_keys:
            self._storage.add_to_bucket(bucket_key, signature.chunk_id)

        stored_metadata: dict[str, MetadataValue] = {
            "document_id": signature.document_id,
            "chunk_id": signature.chunk_id,
            "num_perm": signature.num_perm,
            "hash_seed": signature.hash_seed,
            "token_count": signature.token_count,
            "num_bands": self._num_bands,
            "rows_per_band": self._rows_per_band,
        }
        if metadata is not None:
            InMemoryStorageBackend._validate_metadata(metadata)
            stored_metadata.update(metadata)

        self._storage.save_signature(signature)
        self._storage.save_chunk_metadata(signature.chunk_id, stored_metadata)
        self._storage.save_chunk_bucket_keys(signature.chunk_id, bucket_keys)

    def index_text_chunk(
        self,
        chunk: TextChunk,
        *,
        metadata: ChunkMetadata | None = None,
    ) -> ChunkMinHashSignature:
        """Build and index a signature for one ``TextChunk``.

        Args:
            chunk: Chunk emitted by ``SlidingWindowChunker``.
            metadata: Optional metadata persisted with the chunk.

        Returns:
            The signature that was stored.
        """

        signature = self.build_signature_for_chunk(chunk)
        self.index_chunk(signature, metadata=metadata)
        return signature

    def query(
        self,
        signature: ChunkMinHashSignature,
        *,
        limit: int | None = None,
        include_self: bool = False,
    ) -> list[LSHChunkCandidate]:
        """Return likely similar chunks using LSH buckets.

        Args:
            signature: Query chunk signature.
            limit: Optional maximum number of returned candidates.
            include_self: If false, exclude candidates with the same chunk id
                as the query signature.

        Returns:
            Candidates sorted by descending estimated Jaccard similarity, then
            ascending document id, then ascending chunk id.
        """

        self._validate_signature(signature)
        if limit is not None:
            if not isinstance(limit, int):
                raise TypeError("limit must be an integer or None.")
            if limit <= 0:
                raise ValueError("limit must be greater than zero.")
        if not isinstance(include_self, bool):
            raise TypeError("include_self must be a boolean.")

        matched_counts: Counter[str] = Counter()
        for bucket_key in self.bucket_keys_for_signature(signature):
            matched_counts.update(self._storage.get_bucket_members(bucket_key))

        if not include_self:
            # Exclude the self-chunk *before* the hot-bucket cap below. The
            # self-chunk collides in every band, so it ranks at the top of the
            # count-ordered candidates; capping first and then dropping it in
            # the scoring loop would spend one capped slot on it and yield one
            # fewer genuine candidate than the cap intends (off-by-one).
            matched_counts.pop(signature.chunk_id, None)

        scoring_candidates: Iterable[tuple[str, int]] = matched_counts.items()
        if len(matched_counts) > self._max_candidates_per_query:
            # Guard the scoring loop itself (not just the final `limit`
            # truncation below): rank by descending matched-band count first
            # so a boilerplate/hot bucket cannot force unbounded per-candidate
            # signature loads and Jaccard estimation.
            scoring_candidates = sorted(
                matched_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )[: self._max_candidates_per_query]

        candidates: list[LSHChunkCandidate] = []
        for candidate_chunk_id, matched_bands in scoring_candidates:
            candidate_signature = self._storage.load_signature(candidate_chunk_id)
            if candidate_signature is None:
                continue

            self._validate_signature(candidate_signature)
            estimated_jaccard = self.estimate_jaccard(signature, candidate_signature)
            if estimated_jaccard < self._threshold:
                continue

            candidates.append(
                LSHChunkCandidate(
                    document_id=candidate_signature.document_id,
                    chunk_id=candidate_signature.chunk_id,
                    estimated_jaccard=estimated_jaccard,
                    matched_bands=matched_bands,
                )
            )

        candidates.sort(
            key=lambda candidate: (
                -candidate.estimated_jaccard,
                candidate.document_id,
                candidate.chunk_id,
            )
        )
        return candidates if limit is None else candidates[:limit]

    def query_text_chunk(
        self,
        chunk: TextChunk,
        *,
        limit: int | None = None,
        include_self: bool = False,
    ) -> list[LSHChunkCandidate]:
        """Build a query signature from a ``TextChunk`` and retrieve candidates."""

        signature = self.build_signature_for_chunk(chunk)
        return self.query(signature, limit=limit, include_self=include_self)

    def remove_chunk(self, chunk_id: str) -> None:
        """Remove a chunk from all buckets and stored payloads if present."""

        self._validate_identifier(chunk_id, "chunk_id")
        for bucket_key in self._storage.load_chunk_bucket_keys(chunk_id):
            self._storage.remove_from_bucket(bucket_key, chunk_id)
        self._storage.delete_chunk_bucket_keys(chunk_id)
        self._storage.delete_chunk_metadata(chunk_id)
        self._storage.delete_signature(chunk_id)

    def bucket_keys_for_signature(
        self,
        signature: ChunkMinHashSignature,
    ) -> tuple[str, ...]:
        """Return Redis-ready LSH bucket keys for a signature."""

        self._validate_signature(signature)

        keys: list[str] = []
        for band_index in range(self._num_bands):
            start = band_index * self._rows_per_band
            end = start + self._rows_per_band
            band_hashvalues = signature.hashvalues[start:end]
            bucket_hash = self._hash_band(band_hashvalues, band_index)
            keys.append(
                "lsh:"
                f"{self._namespace}:"
                f"band:{band_index}:"
                f"bucket:{bucket_hash}"
            )
        return tuple(keys)

    def estimate_jaccard(
        self,
        left: ChunkMinHashSignature,
        right: ChunkMinHashSignature,
    ) -> float:
        """Estimate Jaccard similarity between two MinHash signatures."""

        self._validate_signature(left)
        self._validate_signature(right)
        if left.num_perm != right.num_perm:
            raise ValueError("signatures must use the same num_perm.")
        if left.hash_seed != right.hash_seed:
            raise ValueError("signatures must use the same hash_seed.")

        matches = sum(
            1
            for left_value, right_value in zip(left.hashvalues, right.hashvalues)
            if left_value == right_value
        )
        return matches / left.num_perm

    def _hash_band(self, hashvalues: Sequence[int], band_index: int) -> str:
        if len(hashvalues) != self._rows_per_band:
            raise ValueError("band hashvalue count does not match rows_per_band.")

        payload = bytearray()
        payload.extend(band_index.to_bytes(4, byteorder="big", signed=False))
        for hashvalue in hashvalues:
            payload.extend(int(hashvalue).to_bytes(8, byteorder="big", signed=False))
        return f"{mmh3.hash128(bytes(payload), seed=self._hash_seed, signed=False):032x}"

    def _validate_signature(self, signature: ChunkMinHashSignature) -> None:
        if not isinstance(signature, ChunkMinHashSignature):
            raise TypeError("signature must be a ChunkMinHashSignature.")
        self._validate_identifier(signature.document_id, "document_id")
        self._validate_identifier(signature.chunk_id, "chunk_id")
        if signature.num_perm != self._num_perm:
            raise ValueError("signature num_perm is incompatible with retriever.")
        if signature.hash_seed != self._hash_seed:
            raise ValueError("signature hash_seed is incompatible with retriever.")
        if len(signature.hashvalues) != self._num_perm:
            raise ValueError("signature hashvalue count is incompatible.")
        if signature.token_count <= 0:
            raise ValueError("signature token_count must be greater than zero.")
        for hashvalue in signature.hashvalues:
            if not isinstance(hashvalue, int):
                raise TypeError("signature hashvalues must be integers.")
            if hashvalue < 0:
                raise ValueError("signature hashvalues must be unsigned integers.")

    @staticmethod
    def _validate_identifier(value: str, name: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string.")
        if not value.strip():
            raise ValueError(f"{name} must not be empty.")
