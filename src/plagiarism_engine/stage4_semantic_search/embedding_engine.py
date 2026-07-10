"""Vector embedding batching, cache integration, and deterministic fallback encoder."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import math
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from plagiarism_engine.observability.metrics import record_cache_lookup
from plagiarism_engine.settings import Stage4Settings, default_settings

from .embedding_cache import (
    CacheLookupStats,
    EmbeddingCacheBackend,
    EmbeddingCacheKeyBuilder,
    Float32Vector,
)


Float32Matrix = NDArray[np.float32]


@runtime_checkable
class VectorEncoder(Protocol):
    """Mockable vector encoder boundary for bi-encoder model adapters."""

    def encode(self, texts: Sequence[str]) -> Float32Matrix:
        """Return a ``float32`` matrix with one row per input text."""


@dataclass(frozen=True, slots=True)
class EmbeddingRequest:
    """One semantic segment requiring an embedding."""

    segment_id: str
    text: str
    tokens: tuple[str, ...]
    language_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.segment_id, str) or not self.segment_id.strip():
            raise ValueError("segment_id must be a non-empty string.")
        if not isinstance(self.text, str) or self.text == "":
            raise ValueError("text must be a non-empty string.")
        if not isinstance(self.tokens, tuple):
            raise TypeError("tokens must be a tuple of strings.")
        if any(not isinstance(token, str) or token == "" for token in self.tokens):
            raise ValueError("tokens must contain only non-empty strings.")
        if self.language_code is not None and (
            not isinstance(self.language_code, str) or not self.language_code.strip()
        ):
            raise ValueError("language_code must be a non-empty string or None.")

    @property
    def token_count(self) -> int:
        """Return token count, falling back to whitespace units if needed."""

        return len(self.tokens) if self.tokens else len(self.text.split())


@dataclass(frozen=True, slots=True)
class EmbeddingPayload:
    """A bounded tensor-frame payload sent to the vector encoder."""

    request_index: int
    frame_index: int
    text: str
    token_count: int
    char_count: int
    weight: float

    def __post_init__(self) -> None:
        if self.request_index < 0 or self.frame_index < 0:
            raise ValueError("request_index and frame_index must be non-negative.")
        if not self.text:
            raise ValueError("payload text must be non-empty.")
        if self.token_count < 0 or self.char_count <= 0:
            raise ValueError("payload token_count/char_count are invalid.")
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ValueError("payload weight must be a finite positive value.")


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    """A sequential encoder batch respecting item, char, and token budgets."""

    batch_index: int
    payloads: tuple[EmbeddingPayload, ...]
    total_chars: int
    total_tokens: int

    def __post_init__(self) -> None:
        if self.batch_index < 0:
            raise ValueError("batch_index must be non-negative.")
        if not self.payloads:
            raise ValueError("payloads must not be empty.")
        if self.total_chars <= 0 or self.total_tokens < 0:
            raise ValueError("batch totals are invalid.")


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Final embedding for one original segment request."""

    segment_id: str
    cache_key: str
    vector: Float32Vector
    from_cache: bool
    payload_count: int


@dataclass(frozen=True, slots=True)
class EmbeddingEngineResult:
    """Output of a vector embedding run."""

    embeddings: tuple[EmbeddingResult, ...]
    cache_stats: CacheLookupStats
    planned_batches: tuple[EmbeddingBatch, ...]


class DeterministicHashingEncoder:
    """Small deterministic encoder useful as a local mock.

    Production deployments should inject a real multilingual bi-encoder. This
    fallback intentionally uses ``hashlib`` instead of Python ``hash()`` so its
    vectors are stable across platforms.
    """

    def __init__(
        self,
        *,
        dimension: int | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> None:
        resolved_settings = stage4_settings or default_settings.stage4
        if dimension is None:
            dimension = resolved_settings.encoder_dimension
        if not isinstance(dimension, int):
            raise TypeError("dimension must be an integer.")
        if dimension <= 0:
            raise ValueError("dimension must be greater than zero.")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Return encoder output dimensionality."""

        return self._dimension

    def encode(self, texts: Sequence[str]) -> Float32Matrix:
        """Encode text into deterministic signed hashing vectors."""

        if not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence.")
        matrix = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row_index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError("texts must contain only strings.")
            units = text.casefold().split()
            if not units:
                units = [text.casefold()]
            for unit in units:
                digest = hashlib.sha256(unit.encode("utf-8")).digest()
                column = int.from_bytes(digest[:4], "big", signed=False) % self._dimension
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                matrix[row_index, column] += np.float32(sign)
        return matrix


class VectorEmbeddingEngine:
    """Batch, cache, encode, and aggregate Stage 4 semantic vectors."""

    def __init__(
        self,
        *,
        encoder: VectorEncoder | Callable[[Sequence[str]], Float32Matrix] | None = None,
        model_id: str | None = None,
        cache_backend: EmbeddingCacheBackend | None = None,
        key_builder: EmbeddingCacheKeyBuilder | None = None,
        use_cache: bool | None = None,
        embedding_dim: int | None = None,
        normalize_vectors: bool | None = None,
        max_items_per_batch: int | None = None,
        max_total_chars_per_batch: int | None = None,
        max_batch_tokens: int | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> None:
        """Create the vector embedding engine.

        Args:
            encoder: Real model adapter or callable. If omitted, a deterministic
                hashing encoder is used for local deterministic execution.
            model_id: Stable model identifier included in cache keys.
            cache_backend: Optional persistent cache implementation.
            key_builder: Digest-based cache-key builder.
            use_cache: Query/write cache when a backend is provided.
            embedding_dim: Required output dimensionality, or ``None`` to infer
                from the first encoder batch.
            normalize_vectors: L2-normalize final segment vectors.
            max_items_per_batch: Maximum tensor frames per encoder call.
            max_total_chars_per_batch: Maximum total characters per encoder call
                and maximum characters for a split oversized payload.
            max_batch_tokens: Maximum total tokens per encoder call and maximum
                tokens for a split oversized payload.
            stage4_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 4 group. Every argument above (except ``embedding_dim``,
                which is a true optional inference toggle) defaults to the
                matching attribute on this settings group when omitted.

        Note:
            When ``encoder`` is omitted, the concrete encoder is selected by
            ``stage4_settings.encoder_backend``: ``"hashing"`` (the default)
            uses :class:`DeterministicHashingEncoder`; ``"sentence_transformer"``
            uses :class:`~.sentence_transformer_encoder.SentenceTransformerEncoder`,
            a real (lazily-loaded) bi-encoder.
        """

        resolved_settings = stage4_settings or default_settings.stage4
        if model_id is None:
            if encoder is None and resolved_settings.encoder_backend == "sentence_transformer":
                model_id = resolved_settings.sentence_transformer_model_id
            else:
                model_id = resolved_settings.model_id
        if use_cache is None:
            use_cache = resolved_settings.use_cache
        if normalize_vectors is None:
            normalize_vectors = resolved_settings.normalize_vectors
        if max_items_per_batch is None:
            max_items_per_batch = resolved_settings.max_items_per_batch
        if max_total_chars_per_batch is None:
            max_total_chars_per_batch = resolved_settings.max_total_chars_per_batch
        if max_batch_tokens is None:
            max_batch_tokens = resolved_settings.max_batch_tokens

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if embedding_dim is not None:
            if not isinstance(embedding_dim, int):
                raise TypeError("embedding_dim must be an integer or None.")
            if embedding_dim <= 0:
                raise ValueError("embedding_dim must be greater than zero.")
        for name, value in {
            "max_items_per_batch": max_items_per_batch,
            "max_total_chars_per_batch": max_total_chars_per_batch,
            "max_batch_tokens": max_batch_tokens,
        }.items():
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if not isinstance(normalize_vectors, bool):
            raise TypeError("normalize_vectors must be a boolean.")
        if not isinstance(use_cache, bool):
            raise TypeError("use_cache must be a boolean.")
        if cache_backend is not None and not isinstance(cache_backend, EmbeddingCacheBackend):
            raise TypeError("cache_backend must implement EmbeddingCacheBackend.")

        if encoder is not None:
            selected_encoder = encoder
        elif resolved_settings.encoder_backend == "sentence_transformer":
            from .sentence_transformer_encoder import SentenceTransformerEncoder

            selected_encoder = SentenceTransformerEncoder(stage4_settings=resolved_settings)
        elif resolved_settings.encoder_backend == "hashing":
            selected_encoder = DeterministicHashingEncoder(
                dimension=embedding_dim or resolved_settings.encoder_dimension
            )
        else:
            raise ValueError(
                "unsupported stage4 encoder_backend: "
                f"{resolved_settings.encoder_backend!r}."
            )
        if not callable(selected_encoder) and not hasattr(selected_encoder, "encode"):
            raise TypeError("encoder must be callable or expose an encode() method.")

        self._encoder = selected_encoder
        self._model_id = model_id
        self._cache_backend = cache_backend
        self._key_builder = key_builder or EmbeddingCacheKeyBuilder()
        self._use_cache = use_cache
        self._embedding_dim = embedding_dim
        self._normalize_vectors = normalize_vectors
        self._max_items_per_batch = max_items_per_batch
        self._max_total_chars_per_batch = max_total_chars_per_batch
        self._max_batch_tokens = max_batch_tokens

    @property
    def model_id(self) -> str:
        """Return the cache-visible model identifier."""

        return self._model_id

    def plan_batches(self, requests: Sequence[EmbeddingRequest]) -> tuple[EmbeddingBatch, ...]:
        """Split oversized requests and pack them into bounded encoder batches."""

        self._validate_requests(requests)
        payloads: list[EmbeddingPayload] = []
        for request_index, request in enumerate(requests):
            payloads.extend(self._split_request(request_index, request))

        batches: list[EmbeddingBatch] = []
        current: list[EmbeddingPayload] = []
        current_chars = 0
        current_tokens = 0

        for payload in payloads:
            would_exceed = (
                len(current) >= self._max_items_per_batch
                or current_chars + payload.char_count > self._max_total_chars_per_batch
                or current_tokens + payload.token_count > self._max_batch_tokens
            )
            if current and would_exceed:
                batches.append(
                    EmbeddingBatch(
                        batch_index=len(batches),
                        payloads=tuple(current),
                        total_chars=current_chars,
                        total_tokens=current_tokens,
                    )
                )
                current = []
                current_chars = 0
                current_tokens = 0

            current.append(payload)
            current_chars += payload.char_count
            current_tokens += payload.token_count

        if current:
            batches.append(
                EmbeddingBatch(
                    batch_index=len(batches),
                    payloads=tuple(current),
                    total_chars=current_chars,
                    total_tokens=current_tokens,
                )
            )
        return tuple(batches)

    def embed(self, requests: Sequence[EmbeddingRequest]) -> EmbeddingEngineResult:
        """Return one final embedding per original ordered request."""

        self._validate_requests(requests)
        if not requests:
            return EmbeddingEngineResult(
                embeddings=(),
                cache_stats=CacheLookupStats(requested=0, hits=0, misses=0),
                planned_batches=(),
            )

        cache_keys = self._key_builder.build_keys(
            model_id=self._model_id,
            texts=tuple(request.text for request in requests),
            language_codes=tuple(request.language_code for request in requests),
        )
        cached_vectors = self._get_cached_vectors(cache_keys)
        result_slots: list[EmbeddingResult | None] = [None] * len(requests)
        missing_requests: list[EmbeddingRequest] = []
        missing_original_indexes: list[int] = []

        for index, (request, cache_key) in enumerate(zip(requests, cache_keys)):
            cached_vector = cached_vectors.get(cache_key)
            if cached_vector is None:
                missing_requests.append(request)
                missing_original_indexes.append(index)
                continue
            vector = self._validate_vector(cached_vector, context=f"cache key {cache_key!r}")
            result_slots[index] = EmbeddingResult(
                segment_id=request.segment_id,
                cache_key=cache_key,
                vector=vector,
                from_cache=True,
                payload_count=0,
            )

        planned_batches = self.plan_batches(missing_requests)
        frame_vectors: dict[int, list[tuple[Float32Vector, float]]] = defaultdict(list)

        for batch in planned_batches:
            texts = tuple(payload.text for payload in batch.payloads)
            matrix = self._encode_batch(texts)
            if matrix.shape[0] != len(batch.payloads):
                raise ValueError("encoder returned a row count that does not match the batch.")
            for row_index, payload in enumerate(batch.payloads):
                vector = self._validate_vector(
                    matrix[row_index],
                    context=f"batch {batch.batch_index} row {row_index}",
                )
                frame_vectors[payload.request_index].append((vector, payload.weight))

        cache_writes: dict[str, Float32Vector] = {}
        for miss_local_index, original_index in enumerate(missing_original_indexes):
            request = requests[original_index]
            frames = frame_vectors.get(miss_local_index)
            if not frames:
                raise ValueError(f"encoder produced no vectors for {request.segment_id!r}.")
            vector = self._aggregate_frames(frames)
            cache_key = cache_keys[original_index]
            result_slots[original_index] = EmbeddingResult(
                segment_id=request.segment_id,
                cache_key=cache_key,
                vector=vector,
                from_cache=False,
                payload_count=len(frames),
            )
            cache_writes[cache_key] = vector

        if self._use_cache and self._cache_backend is not None and cache_writes:
            self._cache_backend.set_many(cache_writes)

        results = tuple(self._require_result(slot) for slot in result_slots)
        hits = sum(1 for result in results if result.from_cache)
        misses = len(requests) - hits
        # Observability side-effect only: recording cache metrics never alters
        # the embeddings or stats returned below (and is a no-op when
        # prometheus_client is absent).
        record_cache_lookup(hits=hits, misses=misses)
        return EmbeddingEngineResult(
            embeddings=results,
            cache_stats=CacheLookupStats(
                requested=len(requests),
                hits=hits,
                misses=misses,
            ),
            planned_batches=planned_batches,
        )

    def _split_request(
        self,
        request_index: int,
        request: EmbeddingRequest,
    ) -> tuple[EmbeddingPayload, ...]:
        if request.tokens:
            return self._split_token_request(request_index, request)
        return self._split_text_request(request_index, request.text)

    def _split_token_request(
        self,
        request_index: int,
        request: EmbeddingRequest,
    ) -> tuple[EmbeddingPayload, ...]:
        payloads: list[EmbeddingPayload] = []
        cursor = 0
        tokens = request.tokens

        while cursor < len(tokens):
            end = min(cursor + self._max_batch_tokens, len(tokens))
            text = " ".join(tokens[cursor:end])
            while (
                len(text) > self._max_total_chars_per_batch
                and end > cursor + 1
            ):
                end -= 1
                text = " ".join(tokens[cursor:end])

            if len(text) > self._max_total_chars_per_batch:
                payloads.extend(self._split_text_request(request_index, tokens[cursor]))
                cursor += 1
                continue

            token_count = end - cursor
            payloads.append(
                EmbeddingPayload(
                    request_index=request_index,
                    frame_index=len(payloads),
                    text=text,
                    token_count=token_count,
                    char_count=len(text),
                    weight=float(max(token_count, 1)),
                )
            )
            cursor = end

        return tuple(payloads)

    def _split_text_request(
        self,
        request_index: int,
        text: str,
    ) -> tuple[EmbeddingPayload, ...]:
        if not text:
            raise ValueError("cannot split empty text.")
        payloads: list[EmbeddingPayload] = []
        cursor = 0
        while cursor < len(text):
            end = min(cursor + self._max_total_chars_per_batch, len(text))
            frame_text = text[cursor:end]
            # Record the frame's real (whitespace) token count and weight by it,
            # matching ``_split_token_request`` so every frame feeding
            # ``_aggregate_frames`` carries a token-unit weight. Weighting by
            # ``len(frame_text)`` (char units) here mixed units whenever this
            # char-splitter is invoked for an oversized token inside an
            # otherwise token-weighted request, letting a giant frame swamp its
            # siblings. Normal inputs yield a single frame, whose weighted
            # average is unit-independent, so their embeddings are unchanged.
            token_count = len(frame_text.split())
            payloads.append(
                EmbeddingPayload(
                    request_index=request_index,
                    frame_index=len(payloads),
                    text=frame_text,
                    token_count=token_count,
                    char_count=len(frame_text),
                    weight=float(max(token_count, 1)),
                )
            )
            cursor = end
        return tuple(payloads)

    def _get_cached_vectors(self, cache_keys: Sequence[str]) -> dict[str, Float32Vector]:
        if not self._use_cache or self._cache_backend is None:
            return {}
        cached = self._cache_backend.get_many(cache_keys)
        if not isinstance(cached, dict):
            cached = dict(cached)
        vectors: dict[str, Float32Vector] = {}
        for key in cache_keys:
            vector = cached.get(key)
            if vector is not None:
                vectors[key] = self._validate_vector(vector, context=f"cache key {key!r}")
        return vectors

    def _encode_batch(self, texts: Sequence[str]) -> Float32Matrix:
        if hasattr(self._encoder, "encode"):
            raw_matrix = self._encoder.encode(texts)  # type: ignore[union-attr]
        else:
            raw_matrix = self._encoder(texts)  # type: ignore[operator]
        matrix = np.asarray(raw_matrix, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("encoder must return a 2-dimensional matrix.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("encoder returned non-finite vector values.")
        if self._embedding_dim is None:
            self._embedding_dim = int(matrix.shape[1])
        if matrix.shape[1] != self._embedding_dim:
            raise ValueError(
                f"encoder dimension mismatch: expected {self._embedding_dim}, "
                f"got {matrix.shape[1]}."
            )
        return np.ascontiguousarray(matrix, dtype=np.float32)

    def _validate_vector(self, vector: object, *, context: str) -> Float32Vector:
        array = np.asarray(vector, dtype=np.float32)
        if array.ndim != 1:
            raise ValueError(f"{context} is not a 1-dimensional vector.")
        if self._embedding_dim is None:
            self._embedding_dim = int(array.shape[0])
        if array.shape[0] != self._embedding_dim:
            raise ValueError(
                f"{context} dimension mismatch: expected {self._embedding_dim}, "
                f"got {array.shape[0]}."
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{context} contains non-finite values.")
        normalized = self._normalize(array) if self._normalize_vectors else array
        return np.ascontiguousarray(normalized, dtype=np.float32)

    def _aggregate_frames(
        self,
        frames: Sequence[tuple[Float32Vector, float]],
    ) -> Float32Vector:
        if not frames:
            raise ValueError("frames must not be empty.")
        dimension = frames[0][0].shape[0]
        accumulator = np.zeros((dimension,), dtype=np.float64)
        total_weight = 0.0
        for vector, weight in frames:
            if vector.shape[0] != dimension:
                raise ValueError("all frame vectors must have the same dimension.")
            accumulator += vector.astype(np.float64, copy=False) * float(weight)
            total_weight += float(weight)
        if total_weight <= 0.0:
            raise ValueError("frame weights must sum to a positive value.")
        averaged = (accumulator / total_weight).astype(np.float32)
        return self._normalize(averaged) if self._normalize_vectors else averaged

    @staticmethod
    def _normalize(vector: Float32Vector) -> Float32Vector:
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            return np.ascontiguousarray(vector, dtype=np.float32)
        return np.ascontiguousarray(vector / np.float32(norm), dtype=np.float32)

    @staticmethod
    def _require_result(result: EmbeddingResult | None) -> EmbeddingResult:
        if result is None:
            raise ValueError("internal embedding result slot was not populated.")
        return result

    @staticmethod
    def _validate_requests(requests: Sequence[EmbeddingRequest]) -> None:
        if not isinstance(requests, Sequence):
            raise TypeError("requests must be a sequence.")
        seen_segment_ids: set[str] = set()
        for request in requests:
            if not isinstance(request, EmbeddingRequest):
                raise TypeError("requests must contain only EmbeddingRequest objects.")
            if request.segment_id in seen_segment_ids:
                raise ValueError(f"duplicate segment_id: {request.segment_id!r}.")
            seen_segment_ids.add(request.segment_id)
