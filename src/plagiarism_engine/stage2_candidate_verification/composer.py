"""Stage 2 orchestration for candidate verification and exact matching."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Protocol, Sequence, runtime_checkable

from plagiarism_engine.settings import Stage2Settings, default_settings
from plagiarism_engine.stage1_ingestion_retrieval.tokenizer_chunker import TextChunk

from .chunk_stitcher import BoundaryAwareChunkStitcher, StitchedTokenWindow
from .idf_weighter import ExactTile, RarityLabel, StaticIDFWeighter
from .rkr_gst import EngineDiagnostics, RKRGSTEngine


@dataclass(frozen=True, slots=True)
class Stage1Candidate:
    """Raw chunk-pair candidate consumed by Stage 2.

    Stage 1 retrieval returns source chunks for a suspicious query chunk. Stage
    2 needs both sides, so the caller supplies the query chunk identifiers
    alongside the retrieved source identifiers.
    """

    suspicious_document_id: str
    suspicious_chunk_id: str
    source_document_id: str
    source_chunk_id: str
    estimated_similarity: float
    matched_bands: int


@runtime_checkable
class ChunkProvider(Protocol):
    """Lookup boundary used by Stage 2 to hydrate Stage 1 chunk ids."""

    def get_chunk(self, document_id: str, chunk_id: str) -> TextChunk | None:
        """Return a Stage 1 ``TextChunk`` or ``None`` if it is unavailable."""


@dataclass(frozen=True, slots=True)
class VerificationFeatures:
    """Aggregated exact-match feature vector for one document pair."""

    candidate_count: int
    suspicious_window_tokens: int
    source_window_tokens: int
    exact_tile_count: int
    exact_token_count: int
    weighted_exact_token_count: float
    max_tile_len: int
    mean_tile_len: float
    mean_tile_idf: float | None
    suspicious_window_coverage: float
    source_window_coverage: float
    max_stage1_similarity: float
    mean_stage1_similarity: float
    matched_band_total: int
    rare_tile_count: int
    mixed_tile_count: int
    common_tile_count: int
    unknown_tile_count: int


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Final Stage 2 verification result for one document pair."""

    suspicious_document_id: str
    source_document_id: str
    candidates: tuple[Stage1Candidate, ...]
    suspicious_windows: tuple[StitchedTokenWindow, ...]
    source_windows: tuple[StitchedTokenWindow, ...]
    exact_tiles: tuple[ExactTile, ...]
    features: VerificationFeatures
    engine_diagnostics: tuple[EngineDiagnostics, ...]
    warnings: tuple[str, ...]


class VerificationComposer:
    """Main Stage 2 orchestration pipeline.

    The composer groups Stage 1 chunk candidates by document pair, hydrates and
    stitches chunks into document-global windows, runs RKR-GST on bounded window
    pairs, annotates raw tiles with IDF statistics, and emits one
    ``VerificationResult`` per document pair.
    """

    def __init__(
        self,
        *,
        chunk_provider: ChunkProvider,
        stitcher: BoundaryAwareChunkStitcher | None = None,
        rkr_gst_engine: RKRGSTEngine | None = None,
        idf_weighter: StaticIDFWeighter | None = None,
        max_candidates_per_pair: int | None = None,
        max_window_pairs_per_pair: int | None = None,
        stage2_settings: Stage2Settings | None = None,
    ) -> None:
        """Create the composer.

        Args:
            chunk_provider: Dependency that loads ``TextChunk`` instances by id.
            stitcher: Optional custom chunk stitcher.
            rkr_gst_engine: Optional custom exact-match engine.
            idf_weighter: Optional custom IDF annotator.
            max_candidates_per_pair: Candidate cap per document pair.
            max_window_pairs_per_pair: RKR-GST comparison cap per document pair.
            stage2_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 2 group.
        """

        if not isinstance(chunk_provider, ChunkProvider):
            raise TypeError("chunk_provider must implement ChunkProvider.")
        resolved_settings = stage2_settings or default_settings.stage2
        if max_candidates_per_pair is None:
            max_candidates_per_pair = resolved_settings.max_candidates_per_pair
        if max_window_pairs_per_pair is None:
            max_window_pairs_per_pair = resolved_settings.max_window_pairs_per_pair
        for name, value in {
            "max_candidates_per_pair": max_candidates_per_pair,
            "max_window_pairs_per_pair": max_window_pairs_per_pair,
        }.items():
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")

        self._chunk_provider = chunk_provider
        self._stitcher = stitcher or BoundaryAwareChunkStitcher()
        self._engine = rkr_gst_engine or RKRGSTEngine()
        self._idf_weighter = idf_weighter or StaticIDFWeighter()
        self._max_candidates_per_pair = max_candidates_per_pair
        self._max_window_pairs_per_pair = max_window_pairs_per_pair

    def verify(
        self,
        candidates: Iterable[Stage1Candidate],
    ) -> tuple[VerificationResult, ...]:
        """Verify Stage 1 candidates and return exact-match features.

        Args:
            candidates: Iterable of chunk-pair candidates with both suspicious
                and source chunk identifiers.

        Returns:
            Deterministically sorted verification results, one per unique
            ``(suspicious_document_id, source_document_id)`` pair.
        """

        grouped = self._group_candidates(candidates)
        results: list[VerificationResult] = []

        for (suspicious_document_id, source_document_id), pair_candidates in sorted(
            grouped.items()
        ):
            warnings: list[str] = []
            if len(pair_candidates) > self._max_candidates_per_pair:
                warnings.append(
                    "candidate cap reached for document pair "
                    f"{suspicious_document_id!r}->{source_document_id!r}; "
                    f"using first {self._max_candidates_per_pair} candidates."
                )
                pair_candidates = pair_candidates[: self._max_candidates_per_pair]

            suspicious_chunks = self._load_unique_chunks(
                document_id=suspicious_document_id,
                chunk_ids=(candidate.suspicious_chunk_id for candidate in pair_candidates),
                warnings=warnings,
            )
            source_chunks = self._load_unique_chunks(
                document_id=source_document_id,
                chunk_ids=(candidate.source_chunk_id for candidate in pair_candidates),
                warnings=warnings,
            )

            suspicious_windows = self._stitch_or_empty(suspicious_chunks, warnings)
            source_windows = self._stitch_or_empty(source_chunks, warnings)

            raw_tiles = []
            diagnostics: list[EngineDiagnostics] = []
            window_pair_count = 0
            for suspicious_window in suspicious_windows:
                for source_window in source_windows:
                    window_pair_count += 1
                    if window_pair_count > self._max_window_pairs_per_pair:
                        warnings.append(
                            "window pair cap reached for document pair "
                            f"{suspicious_document_id!r}->{source_document_id!r}; "
                            "remaining window pairs skipped."
                        )
                        break
                    try:
                        result = self._engine.find_tiles(
                            suspicious_window=suspicious_window,
                            source_window=source_window,
                        )
                    except ValueError as exc:
                        # Safety net for an oversized stitched window (e.g. a
                        # misconfigured stitcher_max_window_tokens larger than
                        # the engine's max_sequence_tokens). Skip this window
                        # pair with a warning instead of aborting the whole
                        # document pair. Valid configs never reach here because
                        # Stage2Settings validates the cap relationship.
                        warnings.append(
                            "skipped oversized window pair for document pair "
                            f"{suspicious_document_id!r}->{source_document_id!r}: {exc}"
                        )
                        continue
                    raw_tiles.extend(result.tiles)
                    diagnostics.append(result.diagnostics)
                    warnings.extend(result.diagnostics.warnings)
                if window_pair_count > self._max_window_pairs_per_pair:
                    break

            exact_tiles = self._idf_weighter.annotate_tiles(raw_tiles)
            features = self._build_features(
                candidates=pair_candidates,
                suspicious_windows=suspicious_windows,
                source_windows=source_windows,
                exact_tiles=exact_tiles,
            )
            results.append(
                VerificationResult(
                    suspicious_document_id=suspicious_document_id,
                    source_document_id=source_document_id,
                    candidates=tuple(pair_candidates),
                    suspicious_windows=suspicious_windows,
                    source_windows=source_windows,
                    exact_tiles=exact_tiles,
                    features=features,
                    engine_diagnostics=tuple(diagnostics),
                    warnings=tuple(dict.fromkeys(warnings)),
                )
            )

        return tuple(results)

    def _group_candidates(
        self,
        candidates: Iterable[Stage1Candidate],
    ) -> dict[tuple[str, str], list[Stage1Candidate]]:
        grouped: dict[tuple[str, str], list[Stage1Candidate]] = defaultdict(list)
        for candidate in candidates:
            self._validate_candidate(candidate)
            grouped[
                (candidate.suspicious_document_id, candidate.source_document_id)
            ].append(candidate)

        for candidate_list in grouped.values():
            candidate_list.sort(
                key=lambda item: (
                    item.suspicious_chunk_id,
                    item.source_chunk_id,
                    -item.estimated_similarity,
                )
            )
        return dict(grouped)

    def _load_unique_chunks(
        self,
        *,
        document_id: str,
        chunk_ids: Iterable[str],
        warnings: list[str],
    ) -> tuple[TextChunk, ...]:
        chunks: list[TextChunk] = []
        seen: set[str] = set()
        for chunk_id in chunk_ids:
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            chunk = self._chunk_provider.get_chunk(document_id, chunk_id)
            if chunk is None:
                warnings.append(f"missing chunk document_id={document_id!r} chunk_id={chunk_id!r}.")
                continue
            if not isinstance(chunk, TextChunk):
                raise TypeError("chunk_provider returned a non-TextChunk object.")
            chunks.append(chunk)

        chunks.sort(key=lambda item: (item.token_start_index, item.chunk_index, item.chunk_id))
        return tuple(chunks)

    def _stitch_or_empty(
        self,
        chunks: Sequence[TextChunk],
        warnings: list[str],
    ) -> tuple[StitchedTokenWindow, ...]:
        if not chunks:
            return ()
        try:
            return self._stitcher.stitch_chunks(chunks)
        except ValueError as exc:
            warnings.append(f"stitching failed: {exc}")
            return ()

    @staticmethod
    def _build_features(
        *,
        candidates: Sequence[Stage1Candidate],
        suspicious_windows: Sequence[StitchedTokenWindow],
        source_windows: Sequence[StitchedTokenWindow],
        exact_tiles: Sequence[ExactTile],
    ) -> VerificationFeatures:
        candidate_count = len(candidates)
        similarities = [candidate.estimated_similarity for candidate in candidates]
        exact_lengths = [tile.length for tile in exact_tiles]
        known_idfs = [tile.mean_idf for tile in exact_tiles if tile.mean_idf is not None]

        suspicious_window_indexes = {
            index for window in suspicious_windows for index in window.global_token_indexes
        }
        source_window_indexes = {
            index for window in source_windows for index in window.global_token_indexes
        }
        suspicious_matched_indexes = {
            index
            for tile in exact_tiles
            for index in range(tile.suspicious_start, tile.suspicious_end)
        }
        source_matched_indexes = {
            index for tile in exact_tiles for index in range(tile.source_start, tile.source_end)
        }

        label_counts = {
            RarityLabel.RARE: 0,
            RarityLabel.MIXED: 0,
            RarityLabel.COMMON: 0,
            RarityLabel.UNKNOWN: 0,
        }
        for tile in exact_tiles:
            label_counts[tile.rarity_label] += 1

        return VerificationFeatures(
            candidate_count=candidate_count,
            suspicious_window_tokens=len(suspicious_window_indexes),
            source_window_tokens=len(source_window_indexes),
            exact_tile_count=len(exact_tiles),
            exact_token_count=sum(exact_lengths),
            weighted_exact_token_count=sum(
                tile.weighted_token_count for tile in exact_tiles
            ),
            max_tile_len=max(exact_lengths, default=0),
            mean_tile_len=(
                sum(exact_lengths) / len(exact_lengths) if exact_lengths else 0.0
            ),
            mean_tile_idf=(sum(known_idfs) / len(known_idfs) if known_idfs else None),
            suspicious_window_coverage=VerificationComposer._safe_ratio(
                len(suspicious_matched_indexes),
                len(suspicious_window_indexes),
            ),
            source_window_coverage=VerificationComposer._safe_ratio(
                len(source_matched_indexes),
                len(source_window_indexes),
            ),
            max_stage1_similarity=max(similarities, default=0.0),
            mean_stage1_similarity=(
                sum(similarities) / len(similarities) if similarities else 0.0
            ),
            matched_band_total=sum(candidate.matched_bands for candidate in candidates),
            rare_tile_count=label_counts[RarityLabel.RARE],
            mixed_tile_count=label_counts[RarityLabel.MIXED],
            common_tile_count=label_counts[RarityLabel.COMMON],
            unknown_tile_count=label_counts[RarityLabel.UNKNOWN],
        )

    @staticmethod
    def _safe_ratio(numerator: int, denominator: int) -> float:
        return 0.0 if denominator == 0 else numerator / denominator

    @staticmethod
    def _validate_candidate(candidate: Stage1Candidate) -> None:
        if not isinstance(candidate, Stage1Candidate):
            raise TypeError("candidates must contain only Stage1Candidate objects.")
        for name in (
            "suspicious_document_id",
            "suspicious_chunk_id",
            "source_document_id",
            "source_chunk_id",
        ):
            value = getattr(candidate, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if not isinstance(candidate.estimated_similarity, (int, float)):
            raise TypeError("estimated_similarity must be numeric.")
        if not math.isfinite(float(candidate.estimated_similarity)):
            raise ValueError("estimated_similarity must be finite.")
        if candidate.estimated_similarity < 0.0 or candidate.estimated_similarity > 1.0:
            raise ValueError("estimated_similarity must be between 0.0 and 1.0.")
        if not isinstance(candidate.matched_bands, int):
            raise TypeError("matched_bands must be an integer.")
        if candidate.matched_bands < 0:
            raise ValueError("matched_bands must be non-negative.")
