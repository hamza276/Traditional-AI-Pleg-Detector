"""Stage 4 orchestration for semantic vector search and cross-lingual matching."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from plagiarism_engine.settings import Stage4Settings, default_settings

from .calibration import CalibratedVectorMatch, LanguagePairThresholdPolicy
from .embedding_engine import (
    EmbeddingEngineResult,
    EmbeddingRequest,
    VectorEmbeddingEngine,
)
from .local_vector_index import LocalVectorIndex, VectorSearchResult
from .segmentation import MultiGranularFrameSplitter, SemanticSegment, TextScope


Float32Matrix = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class SemanticSearchPair:
    """Suspicious/source scope pair consumed by Stage 4."""

    suspicious_scope: TextScope
    source_scope: TextScope

    def __post_init__(self) -> None:
        if not isinstance(self.suspicious_scope, TextScope):
            raise TypeError("suspicious_scope must be a TextScope.")
        if not isinstance(self.source_scope, TextScope):
            raise TypeError("source_scope must be a TextScope.")


@dataclass(frozen=True, slots=True)
class SemanticVectorMatch:
    """A calibrated semantic match between two Stage 4 segments."""

    suspicious_document_id: str
    source_document_id: str
    suspicious_segment_id: str
    source_segment_id: str
    suspicious_token_start: int
    suspicious_token_end: int
    source_token_start: int
    source_token_end: int
    suspicious_char_start: int
    suspicious_char_end: int
    source_char_start: int
    source_char_end: int
    raw_similarity: float
    calibrated_similarity: float
    suspicious_language: str
    source_language: str
    threshold: float

    def __post_init__(self) -> None:
        for name in (
            "suspicious_document_id",
            "source_document_id",
            "suspicious_segment_id",
            "source_segment_id",
            "suspicious_language",
            "source_language",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        for name in ("raw_similarity", "calibrated_similarity", "threshold"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")


@dataclass(frozen=True, slots=True)
class Stage4Features:
    """Aggregated semantic-search feature vector for Stage 6 fusion."""

    suspicious_segment_count: int
    source_segment_count: int
    raw_match_count: int
    calibrated_match_count: int
    suspicious_cache_hits: int
    suspicious_cache_misses: int
    source_cache_hits: int
    source_cache_misses: int
    encoder_batch_count: int
    max_raw_similarity: float
    mean_topk_calibrated_similarity: float
    semantic_coverage: float


@dataclass(frozen=True, slots=True)
class Stage4Result:
    """Final Stage 4 semantic-vector result for one scope pair."""

    suspicious_document_id: str
    source_document_id: str
    suspicious_scope_id: str
    source_scope_id: str
    suspicious_segments: tuple[SemanticSegment, ...]
    source_segments: tuple[SemanticSegment, ...]
    raw_matches: tuple[VectorSearchResult, ...]
    matches: tuple[SemanticVectorMatch, ...]
    features: Stage4Features
    warnings: tuple[str, ...]


class SemanticSearchOrchestrator:
    """Coordinate Stage 4 segmentation, embedding, vector search, and calibration."""

    def __init__(
        self,
        *,
        splitter: MultiGranularFrameSplitter | None = None,
        embedding_engine: VectorEmbeddingEngine | None = None,
        vector_index: LocalVectorIndex | None = None,
        threshold_policy: LanguagePairThresholdPolicy | None = None,
        top_k: int | None = None,
        raw_prefetch_multiplier: int | None = None,
        min_raw_similarity: float | None = None,
        max_segments_per_side: int | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> None:
        """Create the Stage 4 pipeline synthesizer.

        Args:
            splitter: Multi-granular semantic frame splitter.
            embedding_engine: Cache-aware bi-encoder batching engine.
            vector_index: Local vector search backend (numpy-exact or HNSW).
            threshold_policy: Language-pair calibration and threshold policy.
            top_k: Final calibrated matches retained per suspicious segment.
            raw_prefetch_multiplier: Raw vector neighbors fetched per segment
                before calibration to preserve calibrated top-k candidates.
            min_raw_similarity: Optional raw score prefilter passed to the exact
                vector sweep.
            max_segments_per_side: Safety cap after segmentation per scope.
            stage4_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 4 group. Also passed through to any of ``splitter``,
                ``embedding_engine``, ``vector_index``, and
                ``threshold_policy`` that are omitted, so injecting a custom
                settings group (e.g. to select the real sentence-transformer
                encoder or the HNSW index) takes effect for the whole
                orchestrator, not just its own ``top_k``-style fields.
        """

        resolved_settings = stage4_settings or default_settings.stage4
        if top_k is None:
            top_k = resolved_settings.top_k
        if raw_prefetch_multiplier is None:
            raw_prefetch_multiplier = resolved_settings.raw_prefetch_multiplier
        if min_raw_similarity is None:
            min_raw_similarity = resolved_settings.min_raw_similarity
        if max_segments_per_side is None:
            max_segments_per_side = resolved_settings.max_segments_per_side

        for name, value in {
            "top_k": top_k,
            "raw_prefetch_multiplier": raw_prefetch_multiplier,
            "max_segments_per_side": max_segments_per_side,
        }.items():
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if min_raw_similarity is not None:
            if not isinstance(min_raw_similarity, (int, float)):
                raise TypeError("min_raw_similarity must be numeric or None.")
            if not math.isfinite(float(min_raw_similarity)):
                raise ValueError("min_raw_similarity must be finite.")

        self._splitter = splitter or MultiGranularFrameSplitter(
            stage4_settings=resolved_settings,
        )
        self._embedding_engine = embedding_engine or VectorEmbeddingEngine(
            stage4_settings=resolved_settings,
        )
        self._vector_index = vector_index or LocalVectorIndex(
            stage4_settings=resolved_settings,
        )
        self._threshold_policy = threshold_policy or LanguagePairThresholdPolicy(
            stage4_settings=resolved_settings,
        )
        self._top_k = top_k
        self._raw_prefetch_multiplier = raw_prefetch_multiplier
        self._min_raw_similarity = (
            float(min_raw_similarity) if min_raw_similarity is not None else None
        )
        self._max_segments_per_side = max_segments_per_side

    def run(self, pairs: Iterable[SemanticSearchPair]) -> tuple[Stage4Result, ...]:
        """Process multiple semantic-search pairs deterministically."""

        results: list[Stage4Result] = []
        for pair in pairs:
            if not isinstance(pair, SemanticSearchPair):
                raise TypeError("pairs must contain SemanticSearchPair objects.")
            results.append(
                self.search_pair(
                    suspicious_scope=pair.suspicious_scope,
                    source_scope=pair.source_scope,
                )
            )
        results.sort(
            key=lambda item: (
                item.suspicious_document_id,
                item.source_document_id,
                item.suspicious_scope_id,
                item.source_scope_id,
            )
        )
        return tuple(results)

    def search_pair(
        self,
        *,
        suspicious_scope: TextScope,
        source_scope: TextScope,
    ) -> Stage4Result:
        """Run the complete Stage 4 flow for one suspicious/source scope pair."""

        if not isinstance(suspicious_scope, TextScope):
            raise TypeError("suspicious_scope must be a TextScope.")
        if not isinstance(source_scope, TextScope):
            raise TypeError("source_scope must be a TextScope.")

        warnings: list[str] = []
        suspicious_segments = self._bounded_segments(
            self._splitter.split(suspicious_scope),
            side="suspicious",
            warnings=warnings,
        )
        source_segments = self._bounded_segments(
            self._splitter.split(source_scope),
            side="source",
            warnings=warnings,
        )

        suspicious_embedding_result = self._embedding_engine.embed(
            self._requests_from_segments(suspicious_segments)
        )
        source_embedding_result = self._embedding_engine.embed(
            self._requests_from_segments(source_segments)
        )

        if not suspicious_segments or not source_segments:
            features = self._build_features(
                suspicious_segments=suspicious_segments,
                source_segments=source_segments,
                raw_matches=(),
                calibrated_matches=(),
                suspicious_embedding_result=suspicious_embedding_result,
                source_embedding_result=source_embedding_result,
            )
            return Stage4Result(
                suspicious_document_id=suspicious_scope.document_id,
                source_document_id=source_scope.document_id,
                suspicious_scope_id=suspicious_scope.scope_id,
                source_scope_id=source_scope.scope_id,
                suspicious_segments=suspicious_segments,
                source_segments=source_segments,
                raw_matches=(),
                matches=(),
                features=features,
                warnings=tuple(dict.fromkeys(warnings)),
            )

        suspicious_matrix = self._matrix_from_embeddings(suspicious_embedding_result)
        source_matrix = self._matrix_from_embeddings(source_embedding_result)
        raw_top_k = min(
            len(source_segments),
            max(self._top_k, self._top_k * self._raw_prefetch_multiplier),
        )
        raw_matches = self._vector_index.search(
            suspicious_matrix,
            source_matrix,
            top_k=raw_top_k,
            min_raw_similarity=self._min_raw_similarity,
        )

        calibrated_matches = self._threshold_policy.filter_matches(
            raw_matches,
            query_languages=tuple(segment.language_code for segment in suspicious_segments),
            candidate_languages=tuple(segment.language_code for segment in source_segments),
            top_k=self._top_k,
        )
        semantic_matches = self._semantic_matches(
            suspicious_segments=suspicious_segments,
            source_segments=source_segments,
            calibrated_matches=calibrated_matches,
        )
        features = self._build_features(
            suspicious_segments=suspicious_segments,
            source_segments=source_segments,
            raw_matches=raw_matches,
            calibrated_matches=semantic_matches,
            suspicious_embedding_result=suspicious_embedding_result,
            source_embedding_result=source_embedding_result,
        )
        return Stage4Result(
            suspicious_document_id=suspicious_scope.document_id,
            source_document_id=source_scope.document_id,
            suspicious_scope_id=suspicious_scope.scope_id,
            source_scope_id=source_scope.scope_id,
            suspicious_segments=suspicious_segments,
            source_segments=source_segments,
            raw_matches=raw_matches,
            matches=semantic_matches,
            features=features,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def _bounded_segments(
        self,
        segments: Sequence[SemanticSegment],
        *,
        side: str,
        warnings: list[str],
    ) -> tuple[SemanticSegment, ...]:
        if len(segments) <= self._max_segments_per_side:
            return tuple(segments)
        warnings.append(
            f"{side} segment cap reached: {len(segments)} > "
            f"{self._max_segments_per_side}; trailing segments skipped."
        )
        return tuple(segments[: self._max_segments_per_side])

    @staticmethod
    def _requests_from_segments(
        segments: Sequence[SemanticSegment],
    ) -> tuple[EmbeddingRequest, ...]:
        requests: list[EmbeddingRequest] = []
        for segment in segments:
            text = segment.text.strip() or " ".join(segment.tokens)
            requests.append(
                EmbeddingRequest(
                    segment_id=segment.segment_id,
                    text=text,
                    tokens=segment.tokens,
                    language_code=segment.language_code,
                )
            )
        return tuple(requests)

    @staticmethod
    def _matrix_from_embeddings(result: EmbeddingEngineResult) -> Float32Matrix:
        if not result.embeddings:
            return np.zeros((0, 1), dtype=np.float32)
        vectors = [embedding.vector for embedding in result.embeddings]
        matrix = np.vstack(vectors).astype(np.float32, copy=False)
        if matrix.ndim != 2 or matrix.shape[0] != len(result.embeddings):
            raise ValueError("embedding result matrix has invalid shape.")
        return np.ascontiguousarray(matrix, dtype=np.float32)

    @staticmethod
    def _semantic_matches(
        *,
        suspicious_segments: Sequence[SemanticSegment],
        source_segments: Sequence[SemanticSegment],
        calibrated_matches: Sequence[CalibratedVectorMatch],
    ) -> tuple[SemanticVectorMatch, ...]:
        matches: list[SemanticVectorMatch] = []
        for match in calibrated_matches:
            suspicious_segment = suspicious_segments[match.query_index]
            source_segment = source_segments[match.candidate_index]
            matches.append(
                SemanticVectorMatch(
                    suspicious_document_id=suspicious_segment.document_id,
                    source_document_id=source_segment.document_id,
                    suspicious_segment_id=suspicious_segment.segment_id,
                    source_segment_id=source_segment.segment_id,
                    suspicious_token_start=suspicious_segment.token_start,
                    suspicious_token_end=suspicious_segment.token_end,
                    source_token_start=source_segment.token_start,
                    source_token_end=source_segment.token_end,
                    suspicious_char_start=suspicious_segment.char_start,
                    suspicious_char_end=suspicious_segment.char_end,
                    source_char_start=source_segment.char_start,
                    source_char_end=source_segment.char_end,
                    raw_similarity=match.raw_similarity,
                    calibrated_similarity=match.calibrated_similarity,
                    suspicious_language=match.query_language,
                    source_language=match.candidate_language,
                    threshold=match.threshold,
                )
            )
        matches.sort(
            key=lambda item: (
                item.suspicious_token_start,
                -item.calibrated_similarity,
                -item.raw_similarity,
                item.source_token_start,
                item.source_segment_id,
            )
        )
        return tuple(matches)

    @staticmethod
    def _build_features(
        *,
        suspicious_segments: Sequence[SemanticSegment],
        source_segments: Sequence[SemanticSegment],
        raw_matches: Sequence[VectorSearchResult],
        calibrated_matches: Sequence[SemanticVectorMatch],
        suspicious_embedding_result: EmbeddingEngineResult,
        source_embedding_result: EmbeddingEngineResult,
    ) -> Stage4Features:
        raw_scores = [match.raw_similarity for match in raw_matches]
        calibrated_scores = [
            match.calibrated_similarity for match in calibrated_matches
        ]
        matched_suspicious_ids: set[str] = set()
        for match in calibrated_matches:
            matched_suspicious_ids.add(match.suspicious_segment_id)

        semantic_coverage = (
            0.0
            if not suspicious_segments
            else len(matched_suspicious_ids) / len(suspicious_segments)
        )
        return Stage4Features(
            suspicious_segment_count=len(suspicious_segments),
            source_segment_count=len(source_segments),
            raw_match_count=len(raw_matches),
            calibrated_match_count=len(calibrated_matches),
            suspicious_cache_hits=suspicious_embedding_result.cache_stats.hits,
            suspicious_cache_misses=suspicious_embedding_result.cache_stats.misses,
            source_cache_hits=source_embedding_result.cache_stats.hits,
            source_cache_misses=source_embedding_result.cache_stats.misses,
            encoder_batch_count=(
                len(suspicious_embedding_result.planned_batches)
                + len(source_embedding_result.planned_batches)
            ),
            max_raw_similarity=max(raw_scores, default=0.0),
            mean_topk_calibrated_similarity=(
                sum(calibrated_scores) / len(calibrated_scores)
                if calibrated_scores
                else 0.0
            ),
            semantic_coverage=semantic_coverage,
        )
