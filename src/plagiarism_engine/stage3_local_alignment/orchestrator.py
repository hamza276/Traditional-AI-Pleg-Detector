"""Stage 3 orchestration for local alignment and syntax features."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Protocol, Sequence, runtime_checkable

from plagiarism_engine.settings import Stage3Settings, default_settings

from .local_alignment import (
    AlignmentMode,
    LocalAlignmentEngine,
    LocalAlignmentResult,
    SkipReason,
)
from .syntactic_tree import (
    SyntacticTreeDistanceEngine,
    TreeComparisonMode,
    TreeNodeLike,
    TreeSimilarityResult,
)
from .window_builder import (
    AlignmentFrame,
    AlignmentWindowKind,
    AnchorDrivenWindowBuilder,
    ExactTileLike,
)


@dataclass(frozen=True, slots=True)
class DocumentSlice:
    """Token slice hydrated from persistent document storage.

    Coordinates are document-global token indexes and end-exclusive.
    ``syntax_tree`` is optional because not every slice or language adapter will
    have a parse tree available.
    """

    document_id: str
    token_start: int
    token_end: int
    tokens: tuple[str, ...]
    syntax_tree: TreeNodeLike | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        if not isinstance(self.token_start, int) or not isinstance(self.token_end, int):
            raise TypeError("token_start and token_end must be integers.")
        if self.token_start < 0:
            raise ValueError("token_start must be non-negative.")
        if self.token_end < self.token_start:
            raise ValueError("token_end must be >= token_start.")
        if not isinstance(self.tokens, tuple):
            raise TypeError("tokens must be a tuple of strings.")
        if len(self.tokens) != self.token_end - self.token_start:
            raise ValueError("token slice length must match token boundaries.")
        if any(not isinstance(token, str) or token == "" for token in self.tokens):
            raise ValueError("tokens must contain only non-empty strings.")


@runtime_checkable
class DocumentSliceStore(Protocol):
    """Storage boundary used by Stage 3 to hydrate token windows."""

    def get_token_count(self, document_id: str) -> int | None:
        """Return document token count, or ``None`` when unknown."""

    def get_slice(
        self,
        document_id: str,
        token_start: int,
        token_end: int,
    ) -> DocumentSlice | None:
        """Return a token slice for the requested document interval."""


class VerificationResultLike(Protocol):
    """Subset of Stage 2 ``VerificationResult`` consumed by Stage 3."""

    suspicious_document_id: str
    source_document_id: str
    exact_tiles: Sequence[ExactTileLike]


@dataclass(frozen=True, slots=True)
class WindowAlignmentResult:
    """Alignment and optional syntax result for one framed window."""

    frame: AlignmentFrame
    suspicious_slice: DocumentSlice | None
    source_slice: DocumentSlice | None
    alignment: LocalAlignmentResult
    syntax: TreeSimilarityResult | None
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Stage3Features:
    """Aggregated Stage 3 feature vector for downstream ML fusion."""

    window_count: int
    inter_tile_gap_window_count: int
    lone_anchor_window_count: int
    hydrated_window_count: int
    aligned_window_count: int
    skipped_alignment_count: int
    dp_budget_skip_count: int
    rolling_score_only_count: int
    traceback_available_count: int
    suspicious_tokens_compared: int
    source_tokens_compared: int
    total_alignment_score: float
    max_alignment_score: float
    mean_alignment_score: float
    min_alignment_similarity: float
    max_alignment_similarity: float
    mean_alignment_similarity: float
    exact_match_count: int
    soft_match_count: int
    substitution_count: int
    gap_token_count: int
    gap_open_count: int
    mean_gap_density: float
    mean_substitution_density: float
    syntax_triggered_count: int
    syntax_available_count: int
    exact_syntax_count: int
    fallback_syntax_count: int
    mean_syntax_similarity: float
    max_syntax_similarity: float
    min_syntax_similarity: float


@dataclass(frozen=True, slots=True)
class Stage3Result:
    """Final Stage 3 result for one suspicious/source document pair."""

    suspicious_document_id: str
    source_document_id: str
    windows: tuple[WindowAlignmentResult, ...]
    features: Stage3Features
    warnings: tuple[str, ...]


class AlignmentOrchestrator:
    """Coordinate Stage 3 windowing, alignment, and syntax comparison."""

    def __init__(
        self,
        *,
        slice_store: DocumentSliceStore,
        window_builder: AnchorDrivenWindowBuilder | None = None,
        alignment_engine: LocalAlignmentEngine | None = None,
        syntax_engine: SyntacticTreeDistanceEngine | None = None,
        trigger_syntax_min_alignment_similarity: float | None = None,
        band_width: int | None = None,
        max_windows_per_pair: int | None = None,
        stage3_settings: Stage3Settings | None = None,
    ) -> None:
        """Create the Stage 3 orchestrator.

        Args:
            slice_store: Persistent document-slice provider.
            window_builder: Anchor-driven framing dependency.
            alignment_engine: Smith-Waterman dependency.
            syntax_engine: Syntax-tree similarity dependency.
            trigger_syntax_min_alignment_similarity: Syntax comparison runs only
                when local alignment normalized similarity is at or above this
                threshold.
            band_width: Optional band width passed to the alignment engine.
                ``None`` lets the engine choose full vs rolling mode.
            max_windows_per_pair: Orchestrator-level cap after frame building.
            stage3_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 3 group.
        """

        resolved_settings = stage3_settings or default_settings.stage3
        if trigger_syntax_min_alignment_similarity is None:
            trigger_syntax_min_alignment_similarity = (
                resolved_settings.trigger_syntax_min_alignment_similarity
            )
        if band_width is None:
            band_width = resolved_settings.band_width
        if max_windows_per_pair is None:
            max_windows_per_pair = resolved_settings.max_windows_per_pair

        if not isinstance(slice_store, DocumentSliceStore):
            raise TypeError("slice_store must implement DocumentSliceStore.")
        if not isinstance(trigger_syntax_min_alignment_similarity, (int, float)):
            raise TypeError("trigger_syntax_min_alignment_similarity must be numeric.")
        threshold = float(trigger_syntax_min_alignment_similarity)
        if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
            raise ValueError(
                "trigger_syntax_min_alignment_similarity must be in [0.0, 1.0]."
            )
        if band_width is not None:
            if not isinstance(band_width, int):
                raise TypeError("band_width must be an integer or None.")
            if band_width < 0:
                raise ValueError("band_width must be non-negative.")
        if not isinstance(max_windows_per_pair, int):
            raise TypeError("max_windows_per_pair must be an integer.")
        if max_windows_per_pair <= 0:
            raise ValueError("max_windows_per_pair must be greater than zero.")

        self._slice_store = slice_store
        self._window_builder = window_builder or AnchorDrivenWindowBuilder()
        self._alignment_engine = alignment_engine or LocalAlignmentEngine()
        self._syntax_engine = syntax_engine or SyntacticTreeDistanceEngine()
        self._syntax_threshold = threshold
        self._band_width = band_width
        self._max_windows_per_pair = max_windows_per_pair

    def run(
        self,
        verification_results: Iterable[VerificationResultLike],
    ) -> tuple[Stage3Result, ...]:
        """Process Stage 2 verification results into Stage 3 features."""

        results: list[Stage3Result] = []
        for verification_result in verification_results:
            suspicious_document_id = self._required_str_attr(
                verification_result,
                "suspicious_document_id",
            )
            source_document_id = self._required_str_attr(
                verification_result,
                "source_document_id",
            )
            exact_tiles = getattr(verification_result, "exact_tiles", None)
            if not isinstance(exact_tiles, Sequence):
                raise TypeError("verification result exact_tiles must be a sequence.")
            results.append(
                self.align_pair(
                    suspicious_document_id=suspicious_document_id,
                    source_document_id=source_document_id,
                    anchors=exact_tiles,
                )
            )

        results.sort(
            key=lambda result: (
                result.suspicious_document_id,
                result.source_document_id,
            )
        )
        return tuple(results)

    def align_pair(
        self,
        *,
        suspicious_document_id: str,
        source_document_id: str,
        anchors: Sequence[ExactTileLike],
    ) -> Stage3Result:
        """Run Stage 3 for one suspicious/source document pair."""

        self._validate_document_id(suspicious_document_id, "suspicious_document_id")
        self._validate_document_id(source_document_id, "source_document_id")
        if not isinstance(anchors, Sequence):
            raise TypeError("anchors must be a sequence.")

        warnings: list[str] = []
        document_token_counts = self._document_token_counts(
            suspicious_document_id,
            source_document_id,
            warnings,
        )
        self._validate_anchor_pair(
            suspicious_document_id=suspicious_document_id,
            source_document_id=source_document_id,
            anchors=anchors,
        )

        frames = self._window_builder.build_windows(
            anchors,
            document_token_counts=document_token_counts,
        )
        if len(frames) > self._max_windows_per_pair:
            warnings.append(
                f"Stage 3 window cap reached: {len(frames)} > "
                f"{self._max_windows_per_pair}; trailing windows skipped."
            )
            frames = frames[: self._max_windows_per_pair]

        window_results: list[WindowAlignmentResult] = []
        for frame in frames:
            window_result = self._process_frame(frame)
            warnings.extend(window_result.warnings)
            window_results.append(window_result)

        features = self._build_features(window_results)
        return Stage3Result(
            suspicious_document_id=suspicious_document_id,
            source_document_id=source_document_id,
            windows=tuple(window_results),
            features=features,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def _process_frame(self, frame: AlignmentFrame) -> WindowAlignmentResult:
        warnings: list[str] = []
        suspicious_slice = self._slice_store.get_slice(
            frame.suspicious_document_id,
            frame.suspicious_start,
            frame.suspicious_end,
        )
        source_slice = self._slice_store.get_slice(
            frame.source_document_id,
            frame.source_start,
            frame.source_end,
        )

        if suspicious_slice is None or source_slice is None:
            warning = (
                "document slice hydration failed for frame "
                f"{frame.suspicious_document_id}:{frame.suspicious_start}-{frame.suspicious_end} "
                f"vs {frame.source_document_id}:{frame.source_start}-{frame.source_end}."
            )
            alignment = LocalAlignmentResult.skipped(
                mode=AlignmentMode.SKIPPED,
                reason=SkipReason.EMPTY_INPUT,
                warning=warning,
            )
            return WindowAlignmentResult(
                frame=frame,
                suspicious_slice=suspicious_slice,
                source_slice=source_slice,
                alignment=alignment,
                syntax=None,
                warnings=(warning,),
            )

        self._validate_slice_against_frame(suspicious_slice, frame, suspicious=True)
        self._validate_slice_against_frame(source_slice, frame, suspicious=False)

        alignment = self._alignment_engine.align(
            suspicious_slice.tokens,
            source_slice.tokens,
            band_width=self._band_width,
        )
        warnings.extend(alignment.warnings)

        syntax_result: TreeSimilarityResult | None = None
        if self._should_run_syntax(alignment, suspicious_slice, source_slice):
            try:
                syntax_result = self._syntax_engine.compare(
                    suspicious_slice.syntax_tree,
                    source_slice.syntax_tree,
                )
                warnings.extend(syntax_result.warnings)
            except (TypeError, ValueError) as exc:
                warnings.append(f"syntax comparison failed: {exc}")

        return WindowAlignmentResult(
            frame=frame,
            suspicious_slice=suspicious_slice,
            source_slice=source_slice,
            alignment=alignment,
            syntax=syntax_result,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def _should_run_syntax(
        self,
        alignment: LocalAlignmentResult,
        suspicious_slice: DocumentSlice,
        source_slice: DocumentSlice,
    ) -> bool:
        return (
            alignment.skip_reason == SkipReason.NONE
            and alignment.normalized_score >= self._syntax_threshold
            and suspicious_slice.syntax_tree is not None
            and source_slice.syntax_tree is not None
        )

    def _document_token_counts(
        self,
        suspicious_document_id: str,
        source_document_id: str,
        warnings: list[str],
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for document_id in (suspicious_document_id, source_document_id):
            token_count = self._slice_store.get_token_count(document_id)
            if token_count is None:
                warnings.append(
                    f"token count unavailable for document_id={document_id!r}; "
                    "window upper bounds will not be pre-clamped."
                )
                continue
            if not isinstance(token_count, int):
                raise TypeError("DocumentSliceStore.get_token_count must return int or None.")
            if token_count < 0:
                raise ValueError("DocumentSliceStore.get_token_count returned a negative value.")
            counts[document_id] = token_count
        return counts

    @staticmethod
    def _build_features(
        window_results: Sequence[WindowAlignmentResult],
    ) -> Stage3Features:
        alignments = [window.alignment for window in window_results]
        successful = [
            alignment for alignment in alignments if alignment.skip_reason == SkipReason.NONE
        ]
        similarities = [alignment.normalized_score for alignment in successful]
        scores = [alignment.score for alignment in successful]
        syntax_results = [
            window.syntax
            for window in window_results
            if window.syntax is not None
            and window.syntax.mode != TreeComparisonMode.UNAVAILABLE
        ]
        syntax_similarities = [syntax.similarity for syntax in syntax_results]

        aligned_token_total = sum(alignment.aligned_token_count for alignment in successful)
        gap_token_total = sum(alignment.gap_token_count for alignment in successful)
        substitution_total = sum(
            alignment.substitution_count + alignment.soft_match_count
            for alignment in successful
        )

        return Stage3Features(
            window_count=len(window_results),
            inter_tile_gap_window_count=sum(
                1
                for window in window_results
                if window.frame.kind == AlignmentWindowKind.INTER_TILE_GAP
            ),
            lone_anchor_window_count=sum(
                1
                for window in window_results
                if window.frame.kind == AlignmentWindowKind.LONE_ANCHOR_NEIGHBORHOOD
            ),
            hydrated_window_count=sum(
                1
                for window in window_results
                if window.suspicious_slice is not None and window.source_slice is not None
            ),
            aligned_window_count=len(successful),
            skipped_alignment_count=sum(
                1 for alignment in alignments if alignment.skip_reason != SkipReason.NONE
            ),
            dp_budget_skip_count=sum(
                1
                for alignment in alignments
                if alignment.skip_reason == SkipReason.DP_CELL_BUDGET_EXCEEDED
            ),
            rolling_score_only_count=sum(
                1
                for alignment in successful
                if alignment.mode == AlignmentMode.ROLLING_SCORE_ONLY
            ),
            traceback_available_count=sum(
                1 for alignment in successful if alignment.traceback_available
            ),
            suspicious_tokens_compared=sum(
                window.frame.suspicious_length for window in window_results
            ),
            source_tokens_compared=sum(window.frame.source_length for window in window_results),
            total_alignment_score=sum(scores),
            max_alignment_score=max(scores, default=0.0),
            mean_alignment_score=AlignmentOrchestrator._mean(scores),
            min_alignment_similarity=min(similarities, default=0.0),
            max_alignment_similarity=max(similarities, default=0.0),
            mean_alignment_similarity=AlignmentOrchestrator._mean(similarities),
            exact_match_count=sum(alignment.exact_match_count for alignment in successful),
            soft_match_count=sum(alignment.soft_match_count for alignment in successful),
            substitution_count=sum(alignment.substitution_count for alignment in successful),
            gap_token_count=gap_token_total,
            gap_open_count=sum(alignment.gap_open_count for alignment in successful),
            mean_gap_density=AlignmentOrchestrator._safe_ratio(
                gap_token_total,
                aligned_token_total,
            ),
            mean_substitution_density=AlignmentOrchestrator._safe_ratio(
                substitution_total,
                aligned_token_total,
            ),
            syntax_triggered_count=sum(1 for window in window_results if window.syntax is not None),
            syntax_available_count=len(syntax_results),
            exact_syntax_count=sum(
                1
                for syntax in syntax_results
                if syntax.mode == TreeComparisonMode.EXACT_STRUCTURAL
            ),
            fallback_syntax_count=sum(
                1
                for syntax in syntax_results
                if syntax.mode == TreeComparisonMode.MULTISET_JACCARD
            ),
            mean_syntax_similarity=AlignmentOrchestrator._mean(syntax_similarities),
            max_syntax_similarity=max(syntax_similarities, default=0.0),
            min_syntax_similarity=min(syntax_similarities, default=0.0),
        )

    @staticmethod
    def _validate_slice_against_frame(
        document_slice: DocumentSlice,
        frame: AlignmentFrame,
        *,
        suspicious: bool,
    ) -> None:
        expected_document_id = (
            frame.suspicious_document_id if suspicious else frame.source_document_id
        )
        expected_start = frame.suspicious_start if suspicious else frame.source_start
        expected_end = frame.suspicious_end if suspicious else frame.source_end
        if not isinstance(document_slice, DocumentSlice):
            raise TypeError("DocumentSliceStore.get_slice must return DocumentSlice or None.")
        if document_slice.document_id != expected_document_id:
            raise ValueError("DocumentSlice document_id does not match requested frame.")
        if (
            document_slice.token_start != expected_start
            or document_slice.token_end != expected_end
        ):
            raise ValueError("DocumentSlice boundaries do not match requested frame.")

    @staticmethod
    def _validate_anchor_pair(
        *,
        suspicious_document_id: str,
        source_document_id: str,
        anchors: Sequence[ExactTileLike],
    ) -> None:
        for anchor in anchors:
            for name in (
                "suspicious_document_id",
                "source_document_id",
                "suspicious_start",
                "suspicious_end",
                "source_start",
                "source_end",
                "length",
            ):
                if not hasattr(anchor, name):
                    raise TypeError(f"anchor is missing required attribute {name!r}.")
            if getattr(anchor, "suspicious_document_id") != suspicious_document_id:
                raise ValueError("anchor suspicious_document_id does not match pair.")
            if getattr(anchor, "source_document_id") != source_document_id:
                raise ValueError("anchor source_document_id does not match pair.")

    @staticmethod
    def _required_str_attr(instance: object, name: str) -> str:
        value = getattr(instance, name, None)
        AlignmentOrchestrator._validate_document_id(value, name)
        return value

    @staticmethod
    def _validate_document_id(value: object, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        return 0.0 if not values else sum(values) / len(values)

    @staticmethod
    def _safe_ratio(numerator: int, denominator: int) -> float:
        return 0.0 if denominator == 0 else numerator / denominator
