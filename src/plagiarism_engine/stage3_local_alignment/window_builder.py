"""Anchor-driven local-alignment window construction for Stage 3.

Stage 2 emits exact-match tiles. Stage 3 should not align entire documents;
it frames small suspicious/source token neighborhoods around reliable anchors.
This module builds those neighborhoods deterministically and rejects crossing
anchor relationships when constructing inter-tile gaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Iterable, Mapping, Protocol, runtime_checkable

from plagiarism_engine.settings import Stage3Settings, default_settings


@runtime_checkable
class ExactTileLike(Protocol):
    """Protocol consumed from Stage 2 exact-match anchors."""

    suspicious_document_id: str
    source_document_id: str
    suspicious_start: int
    suspicious_end: int
    source_start: int
    source_end: int
    length: int


class AlignmentWindowKind(StrEnum):
    """Type of local alignment frame."""

    INTER_TILE_GAP = "inter_tile_gap"
    LONE_ANCHOR_NEIGHBORHOOD = "lone_anchor_neighborhood"


@dataclass(frozen=True, slots=True)
class AnchorSpan:
    """Validated immutable representation of a Stage 2 exact tile.

    Coordinates are document-global token offsets and end-exclusive.
    """

    suspicious_document_id: str
    source_document_id: str
    suspicious_start: int
    suspicious_end: int
    source_start: int
    source_end: int
    length: int

    def __post_init__(self) -> None:
        for name in ("suspicious_document_id", "source_document_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        for name in (
            "suspicious_start",
            "suspicious_end",
            "source_start",
            "source_end",
            "length",
        ):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
        if self.suspicious_start < 0 or self.source_start < 0:
            raise ValueError("anchor starts must be non-negative.")
        if self.suspicious_end <= self.suspicious_start:
            raise ValueError("suspicious_end must exceed suspicious_start.")
        if self.source_end <= self.source_start:
            raise ValueError("source_end must exceed source_start.")
        suspicious_len = self.suspicious_end - self.suspicious_start
        source_len = self.source_end - self.source_start
        if suspicious_len != self.length or source_len != self.length:
            raise ValueError("anchor coordinate lengths must match length.")


@dataclass(frozen=True, slots=True)
class AlignmentFrame:
    """A paired suspicious/source token interval for Stage 3 alignment.

    Attributes:
        suspicious_document_id: Suspicious document identifier.
        source_document_id: Source document identifier.
        suspicious_start: Inclusive suspicious token offset.
        suspicious_end: Exclusive suspicious token offset.
        source_start: Inclusive source token offset.
        source_end: Exclusive source token offset.
        kind: Frame construction strategy.
        padding_tokens: Flank size used to build the frame.
        gap_length: Maximum suspicious/source gap length that drove padding.
        left_anchor: Left anchor for inter-tile gaps, if present.
        right_anchor: Right anchor for inter-tile gaps, if present.
        center_anchor: Anchor used for a lone-anchor neighborhood, if present.
    """

    suspicious_document_id: str
    source_document_id: str
    suspicious_start: int
    suspicious_end: int
    source_start: int
    source_end: int
    kind: AlignmentWindowKind
    padding_tokens: int
    gap_length: int
    left_anchor: AnchorSpan | None = None
    right_anchor: AnchorSpan | None = None
    center_anchor: AnchorSpan | None = None

    def __post_init__(self) -> None:
        if self.suspicious_end <= self.suspicious_start:
            raise ValueError("suspicious frame end must exceed start.")
        if self.source_end <= self.source_start:
            raise ValueError("source frame end must exceed start.")
        if self.padding_tokens < 0:
            raise ValueError("padding_tokens must be non-negative.")
        if self.gap_length < 0:
            raise ValueError("gap_length must be non-negative.")

    @property
    def suspicious_length(self) -> int:
        """Return suspicious-side frame length."""

        return self.suspicious_end - self.suspicious_start

    @property
    def source_length(self) -> int:
        """Return source-side frame length."""

        return self.source_end - self.source_start


class AnchorDrivenWindowBuilder:
    """Build deterministic local-alignment frames from exact-match anchors.

    Inter-tile windows are emitted only between anchors that form a monotonic
    non-overlapping chain in both suspicious and source coordinates:
    ``anchor_a.end <= anchor_b.start`` must hold on both axes. Crossing anchors
    are relegated to lone neighborhoods rather than being treated as a valid
    sequential gap.
    """

    def __init__(
        self,
        *,
        flank_ratio: float | None = None,
        min_flank_tokens: int | None = None,
        max_flank_tokens: int | None = None,
        max_anchors_per_pair: int | None = None,
        max_windows_per_pair: int | None = None,
        stage3_settings: Stage3Settings | None = None,
    ) -> None:
        """Create the window builder.

        Args:
            flank_ratio: Multiplier used exactly as
                ``int(gap_length * flank_ratio)`` before clamping.
            min_flank_tokens: Lower clamp for computed padding.
            max_flank_tokens: Upper clamp for computed padding.
            max_anchors_per_pair: Safety cap for anchors per document pair.
            max_windows_per_pair: Safety cap for emitted windows per pair.
            stage3_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 3 group. ``max_windows_per_pair`` defaults to
                ``stage3_settings.window_builder_max_windows_per_pair``; all
                other arguments above default to the matching attribute on
                this settings group when omitted.
        """

        resolved_settings = stage3_settings or default_settings.stage3
        if flank_ratio is None:
            flank_ratio = resolved_settings.flank_ratio
        if min_flank_tokens is None:
            min_flank_tokens = resolved_settings.min_flank_tokens
        if max_flank_tokens is None:
            max_flank_tokens = resolved_settings.max_flank_tokens
        if max_anchors_per_pair is None:
            max_anchors_per_pair = resolved_settings.max_anchors_per_pair
        if max_windows_per_pair is None:
            max_windows_per_pair = resolved_settings.window_builder_max_windows_per_pair

        if not isinstance(flank_ratio, (int, float)):
            raise TypeError("flank_ratio must be numeric.")
        if not math.isfinite(float(flank_ratio)) or flank_ratio < 0.0:
            raise ValueError("flank_ratio must be finite and non-negative.")
        for name, value in {
            "min_flank_tokens": min_flank_tokens,
            "max_flank_tokens": max_flank_tokens,
            "max_anchors_per_pair": max_anchors_per_pair,
            "max_windows_per_pair": max_windows_per_pair,
        }.items():
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if min_flank_tokens > max_flank_tokens:
            raise ValueError("min_flank_tokens must be <= max_flank_tokens.")

        self._flank_ratio = float(flank_ratio)
        self._min_flank_tokens = min_flank_tokens
        self._max_flank_tokens = max_flank_tokens
        self._max_anchors_per_pair = max_anchors_per_pair
        self._max_windows_per_pair = max_windows_per_pair

    def build_windows(
        self,
        anchors: Iterable[ExactTileLike],
        *,
        document_token_counts: Mapping[str, int] | None = None,
    ) -> tuple[AlignmentFrame, ...]:
        """Build alignment frames from Stage 2 exact-match anchors.

        Args:
            anchors: Stage 2 anchors. They may contain multiple document pairs.
            document_token_counts: Optional document-id to token-count mapping.
                When supplied, frame ends are clamped to valid document bounds.

        Returns:
            Deterministically sorted alignment frames.
        """

        counts = self._validate_token_counts(document_token_counts)
        grouped: dict[tuple[str, str], list[AnchorSpan]] = {}

        for anchor_like in anchors:
            anchor = self._anchor_from_like(anchor_like)
            grouped.setdefault(
                (anchor.suspicious_document_id, anchor.source_document_id),
                [],
            ).append(anchor)

        frames: list[AlignmentFrame] = []
        for pair, pair_anchors in sorted(grouped.items()):
            if len(pair_anchors) > self._max_anchors_per_pair:
                raise ValueError(
                    f"too many anchors for pair {pair!r}: "
                    f"{len(pair_anchors)} > {self._max_anchors_per_pair}."
                )
            sorted_anchors = tuple(sorted(pair_anchors, key=self._anchor_sort_key))
            frames.extend(self._build_pair_windows(sorted_anchors, counts))

        frames.sort(
            key=lambda frame: (
                frame.suspicious_document_id,
                frame.source_document_id,
                frame.suspicious_start,
                frame.source_start,
                frame.suspicious_end,
                frame.source_end,
                frame.kind.value,
            )
        )
        return tuple(frames)

    def _build_pair_windows(
        self,
        anchors: tuple[AnchorSpan, ...],
        document_token_counts: Mapping[str, int],
    ) -> tuple[AlignmentFrame, ...]:
        if not anchors:
            return ()

        chain_indexes = self._best_monotonic_chain_indexes(anchors)
        frames: list[AlignmentFrame] = []
        seen_keys: set[tuple[str, str, int, int, int, int, str]] = set()
        used_in_inter_gap: set[int] = set()

        for left_index, right_index in zip(chain_indexes, chain_indexes[1:]):
            left_anchor = anchors[left_index]
            right_anchor = anchors[right_index]
            if not self._is_monotonic_pair(left_anchor, right_anchor):
                continue

            suspicious_gap = right_anchor.suspicious_start - left_anchor.suspicious_end
            source_gap = right_anchor.source_start - left_anchor.source_end
            if suspicious_gap == 0 and source_gap == 0:
                continue

            gap_length = max(suspicious_gap, source_gap)
            padding = self._clamped_padding(gap_length)
            frame = self._make_frame(
                suspicious_document_id=left_anchor.suspicious_document_id,
                source_document_id=left_anchor.source_document_id,
                suspicious_start=left_anchor.suspicious_end - padding,
                suspicious_end=right_anchor.suspicious_start + padding,
                source_start=left_anchor.source_end - padding,
                source_end=right_anchor.source_start + padding,
                kind=AlignmentWindowKind.INTER_TILE_GAP,
                padding_tokens=padding,
                gap_length=gap_length,
                document_token_counts=document_token_counts,
                left_anchor=left_anchor,
                right_anchor=right_anchor,
            )
            if frame is not None and self._append_unique(frames, seen_keys, frame):
                used_in_inter_gap.add(left_index)
                used_in_inter_gap.add(right_index)

        for index, anchor in enumerate(anchors):
            if index in used_in_inter_gap:
                continue
            padding = self._clamped_padding(anchor.length)
            frame = self._make_frame(
                suspicious_document_id=anchor.suspicious_document_id,
                source_document_id=anchor.source_document_id,
                suspicious_start=anchor.suspicious_start - padding,
                suspicious_end=anchor.suspicious_end + padding,
                source_start=anchor.source_start - padding,
                source_end=anchor.source_end + padding,
                kind=AlignmentWindowKind.LONE_ANCHOR_NEIGHBORHOOD,
                padding_tokens=padding,
                gap_length=anchor.length,
                document_token_counts=document_token_counts,
                center_anchor=anchor,
            )
            if frame is not None:
                self._append_unique(frames, seen_keys, frame)

        if len(frames) > self._max_windows_per_pair:
            raise ValueError(
                "too many Stage 3 windows for document pair: "
                f"{len(frames)} > {self._max_windows_per_pair}."
            )

        frames.sort(
            key=lambda frame: (
                frame.suspicious_start,
                frame.source_start,
                frame.suspicious_end,
                frame.source_end,
                frame.kind.value,
            )
        )
        return tuple(frames)

    def _best_monotonic_chain_indexes(
        self,
        anchors: tuple[AnchorSpan, ...],
    ) -> tuple[int, ...]:
        """Return indexes for a deterministic highest-weight monotonic chain."""

        if not anchors:
            return ()

        scores = [anchor.length for anchor in anchors]
        counts = [1] * len(anchors)
        predecessors: list[int | None] = [None] * len(anchors)

        for right_index, right_anchor in enumerate(anchors):
            best_tuple = (
                scores[right_index],
                counts[right_index],
                -right_anchor.suspicious_start,
                -right_anchor.source_start,
                -right_index,
            )
            for left_index in range(right_index):
                left_anchor = anchors[left_index]
                if not self._is_monotonic_pair(left_anchor, right_anchor):
                    continue
                candidate_score = scores[left_index] + right_anchor.length
                candidate_count = counts[left_index] + 1
                candidate_tuple = (
                    candidate_score,
                    candidate_count,
                    -left_anchor.suspicious_start,
                    -left_anchor.source_start,
                    -left_index,
                )
                if candidate_tuple > best_tuple:
                    best_tuple = candidate_tuple
                    scores[right_index] = candidate_score
                    counts[right_index] = candidate_count
                    predecessors[right_index] = left_index

        best_end = 0
        best_tuple = (
            scores[0],
            counts[0],
            -anchors[0].suspicious_start,
            -anchors[0].source_start,
            0,
        )
        for index, anchor in enumerate(anchors[1:], start=1):
            candidate_tuple = (
                scores[index],
                counts[index],
                -anchor.suspicious_start,
                -anchor.source_start,
                -index,
            )
            if candidate_tuple > best_tuple:
                best_tuple = candidate_tuple
                best_end = index

        chain: list[int] = []
        current: int | None = best_end
        while current is not None:
            chain.append(current)
            current = predecessors[current]
        chain.reverse()
        return tuple(chain)

    def _make_frame(
        self,
        *,
        suspicious_document_id: str,
        source_document_id: str,
        suspicious_start: int,
        suspicious_end: int,
        source_start: int,
        source_end: int,
        kind: AlignmentWindowKind,
        padding_tokens: int,
        gap_length: int,
        document_token_counts: Mapping[str, int],
        left_anchor: AnchorSpan | None = None,
        right_anchor: AnchorSpan | None = None,
        center_anchor: AnchorSpan | None = None,
    ) -> AlignmentFrame | None:
        suspicious_start, suspicious_end = self._clamp_interval(
            suspicious_start,
            suspicious_end,
            document_token_counts.get(suspicious_document_id),
        )
        source_start, source_end = self._clamp_interval(
            source_start,
            source_end,
            document_token_counts.get(source_document_id),
        )
        if suspicious_end <= suspicious_start or source_end <= source_start:
            return None
        return AlignmentFrame(
            suspicious_document_id=suspicious_document_id,
            source_document_id=source_document_id,
            suspicious_start=suspicious_start,
            suspicious_end=suspicious_end,
            source_start=source_start,
            source_end=source_end,
            kind=kind,
            padding_tokens=padding_tokens,
            gap_length=gap_length,
            left_anchor=left_anchor,
            right_anchor=right_anchor,
            center_anchor=center_anchor,
        )

    @staticmethod
    def _append_unique(
        frames: list[AlignmentFrame],
        seen_keys: set[tuple[str, str, int, int, int, int, str]],
        frame: AlignmentFrame,
    ) -> bool:
        key = (
            frame.suspicious_document_id,
            frame.source_document_id,
            frame.suspicious_start,
            frame.suspicious_end,
            frame.source_start,
            frame.source_end,
            frame.kind.value,
        )
        if key in seen_keys:
            return False
        seen_keys.add(key)
        frames.append(frame)
        return True

    def _clamped_padding(self, gap_length: int) -> int:
        if gap_length < 0:
            raise ValueError("gap_length must be non-negative.")
        raw_padding = int(gap_length * self._flank_ratio)
        return min(
            self._max_flank_tokens,
            max(self._min_flank_tokens, raw_padding),
        )

    @staticmethod
    def _clamp_interval(
        start: int,
        end: int,
        token_count: int | None,
    ) -> tuple[int, int]:
        clamped_start = max(0, start)
        clamped_end = end
        if token_count is not None:
            clamped_end = min(token_count, clamped_end)
        return clamped_start, max(clamped_start, clamped_end)

    @staticmethod
    def _is_monotonic_pair(left: AnchorSpan, right: AnchorSpan) -> bool:
        return (
            left.suspicious_document_id == right.suspicious_document_id
            and left.source_document_id == right.source_document_id
            and left.suspicious_end <= right.suspicious_start
            and left.source_end <= right.source_start
        )

    @staticmethod
    def _anchor_sort_key(anchor: AnchorSpan) -> tuple[int, int, int, int, int]:
        return (
            anchor.suspicious_start,
            anchor.source_start,
            anchor.suspicious_end,
            anchor.source_end,
            -anchor.length,
        )

    @staticmethod
    def _anchor_from_like(anchor: ExactTileLike) -> AnchorSpan:
        required = (
            "suspicious_document_id",
            "source_document_id",
            "suspicious_start",
            "suspicious_end",
            "source_start",
            "source_end",
            "length",
        )
        for name in required:
            if not hasattr(anchor, name):
                raise TypeError(f"anchor is missing required attribute {name!r}.")
        return AnchorSpan(
            suspicious_document_id=getattr(anchor, "suspicious_document_id"),
            source_document_id=getattr(anchor, "source_document_id"),
            suspicious_start=getattr(anchor, "suspicious_start"),
            suspicious_end=getattr(anchor, "suspicious_end"),
            source_start=getattr(anchor, "source_start"),
            source_end=getattr(anchor, "source_end"),
            length=getattr(anchor, "length"),
        )

    @staticmethod
    def _validate_token_counts(
        document_token_counts: Mapping[str, int] | None,
    ) -> Mapping[str, int]:
        if document_token_counts is None:
            return {}
        if not isinstance(document_token_counts, Mapping):
            raise TypeError("document_token_counts must be a mapping if provided.")
        validated: dict[str, int] = {}
        for document_id, token_count in document_token_counts.items():
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("document_token_counts keys must be non-empty strings.")
            if not isinstance(token_count, int):
                raise TypeError("document token counts must be integers.")
            if token_count < 0:
                raise ValueError("document token counts must be non-negative.")
            validated[document_id] = token_count
        return validated
