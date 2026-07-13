"""Multi-granular semantic segmentation for Stage 4.

Stage 4 operates on bounded semantic frames rather than whole documents. This
module splits a document scope either by sentence boundaries or by overlapping
token windows while preserving document-global token and character coordinate
arrays for every emitted segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Sequence

import regex

from plagiarism_engine.settings import Stage4Settings, default_settings


class SegmentationMode(StrEnum):
    """Supported Stage 4 segmentation strategies."""

    SENTENCE = "sentence"
    SLIDING_WINDOW = "sliding_window"


@dataclass(frozen=True, slots=True)
class TextScope:
    """A document-local text span prepared for semantic segmentation.

    Character offsets are document-global and end-exclusive. ``text`` is
    expected to be the exact text slice for ``[char_start, char_end)`` after the
    upstream normalization layer. Token arrays must be aligned with ``tokens``.
    """

    document_id: str
    scope_id: str
    text: str
    tokens: tuple[str, ...]
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    token_char_starts: tuple[int, ...]
    token_char_ends: tuple[int, ...]
    language_code: str | None = None

    def __post_init__(self) -> None:
        self._validate_text_identity(self.document_id, "document_id")
        self._validate_text_identity(self.scope_id, "scope_id")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string.")
        if not isinstance(self.tokens, tuple):
            raise TypeError("tokens must be a tuple of strings.")
        for name in ("token_start", "token_end", "char_start", "char_end"):
            if not isinstance(getattr(self, name), int):
                raise TypeError(f"{name} must be an integer.")
        if self.token_start < 0 or self.char_start < 0:
            raise ValueError("token_start and char_start must be non-negative.")
        if self.token_end < self.token_start:
            raise ValueError("token_end must be >= token_start.")
        if self.char_end < self.char_start:
            raise ValueError("char_end must be >= char_start.")
        if len(self.tokens) != self.token_end - self.token_start:
            raise ValueError("token count must match token_start/token_end.")
        if len(self.text) != self.char_end - self.char_start:
            raise ValueError("text length must match char_start/char_end.")
        if any(not isinstance(token, str) or token == "" for token in self.tokens):
            raise ValueError("tokens must contain only non-empty strings.")
        self._validate_coordinate_array(self.token_char_starts, "token_char_starts")
        self._validate_coordinate_array(self.token_char_ends, "token_char_ends")
        if len(self.token_char_starts) != len(self.tokens):
            raise ValueError("token_char_starts length must match tokens.")
        if len(self.token_char_ends) != len(self.tokens):
            raise ValueError("token_char_ends length must match tokens.")
        previous_end = self.char_start
        for position, (start, end) in enumerate(
            zip(self.token_char_starts, self.token_char_ends)
        ):
            if start < self.char_start or end > self.char_end:
                raise ValueError("token character offsets must stay within the scope.")
            if end <= start:
                raise ValueError("token character offsets must be ordered.")
            if start < previous_end:
                raise ValueError("token character offsets must be non-overlapping.")
            token_text = self.text[start - self.char_start : end - self.char_start]
            if token_text == "":
                raise ValueError(f"empty token span at position {position}.")
            previous_end = end
        if self.language_code is not None:
            self._validate_text_identity(self.language_code, "language_code")

    @staticmethod
    def _validate_text_identity(value: object, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")

    @staticmethod
    def _validate_coordinate_array(value: object, name: str) -> None:
        if not isinstance(value, tuple):
            raise TypeError(f"{name} must be a tuple of integers.")
        if any(not isinstance(item, int) for item in value):
            raise TypeError(f"{name} must contain only integers.")


@dataclass(frozen=True, slots=True)
class SemanticSegment:
    """A bounded semantic embedding frame with global coordinates.

    ``token_indexes``, ``token_char_starts``, and ``token_char_ends`` are
    coordinate arrays mapping each segment token back to the parent document.
    """

    document_id: str
    scope_id: str
    segment_id: str
    segment_index: int
    text: str
    tokens: tuple[str, ...]
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    token_indexes: tuple[int, ...]
    token_char_starts: tuple[int, ...]
    token_char_ends: tuple[int, ...]
    language_code: str | None

    def __post_init__(self) -> None:
        for name in ("document_id", "scope_id", "segment_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if not isinstance(self.segment_index, int) or self.segment_index < 0:
            raise ValueError("segment_index must be a non-negative integer.")
        if self.token_end <= self.token_start:
            raise ValueError("segment token_end must exceed token_start.")
        if self.char_end <= self.char_start:
            raise ValueError("segment char_end must exceed char_start.")
        if len(self.tokens) != self.token_end - self.token_start:
            raise ValueError("segment token count must match token boundaries.")
        if len(self.token_indexes) != len(self.tokens):
            raise ValueError("token_indexes length must match tokens.")
        if len(self.token_char_starts) != len(self.tokens):
            raise ValueError("token_char_starts length must match tokens.")
        if len(self.token_char_ends) != len(self.tokens):
            raise ValueError("token_char_ends length must match tokens.")
        expected_indexes = tuple(range(self.token_start, self.token_end))
        if self.token_indexes != expected_indexes:
            raise ValueError("token_indexes must be contiguous document-global indexes.")

    @property
    def token_count(self) -> int:
        """Return the number of tokens in this semantic segment."""

        return len(self.tokens)


class MultiGranularFrameSplitter:
    """Split text scopes into deterministic semantic embedding frames."""

    _SENTENCE_TERMINAL_PATTERN = regex.compile(
        r"[\.\!\?؛;:۔؟]+(?:[\)\]\}\"'\u201d\u2019]+)?",
        flags=regex.VERSION1,
    )

    def __init__(
        self,
        *,
        mode: SegmentationMode | None = None,
        sliding_window_tokens: int | None = None,
        sliding_window_stride: int | None = None,
        min_segment_tokens: int | None = None,
        max_segments_per_scope: int | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> None:
        """Create a Stage 4 frame splitter.

        Args:
            mode: Sentence-boundary or sliding-window segmentation.
            sliding_window_tokens: Maximum tokens per sliding frame.
            sliding_window_stride: Token stride between adjacent sliding frames.
            min_segment_tokens: Small sentence fragments are merged forward until
                this token count is reached when sentence segmentation is used.
            max_segments_per_scope: Safety cap for emitted segments per scope.
            stage4_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 4 group.
        """

        resolved_settings = stage4_settings or default_settings.stage4
        if mode is None:
            mode = SegmentationMode(resolved_settings.segmentation_mode)
        if sliding_window_tokens is None:
            sliding_window_tokens = resolved_settings.sliding_window_tokens
        if sliding_window_stride is None:
            sliding_window_stride = resolved_settings.sliding_window_stride
        if min_segment_tokens is None:
            min_segment_tokens = resolved_settings.min_segment_tokens
        if max_segments_per_scope is None:
            max_segments_per_scope = resolved_settings.max_segments_per_scope

        if not isinstance(mode, SegmentationMode):
            mode = SegmentationMode(mode)
        for name, value in {
            "sliding_window_tokens": sliding_window_tokens,
            "sliding_window_stride": sliding_window_stride,
            "min_segment_tokens": min_segment_tokens,
            "max_segments_per_scope": max_segments_per_scope,
        }.items():
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if sliding_window_stride > sliding_window_tokens:
            raise ValueError("sliding_window_stride must be <= sliding_window_tokens.")

        self._mode = mode
        self._sliding_window_tokens = sliding_window_tokens
        self._sliding_window_stride = sliding_window_stride
        self._min_segment_tokens = min_segment_tokens
        self._max_segments_per_scope = max_segments_per_scope

    @property
    def mode(self) -> SegmentationMode:
        """Return the configured segmentation mode."""

        return self._mode

    def split(self, scope: TextScope) -> tuple[SemanticSegment, ...]:
        """Split a text scope into coordinate-preserving semantic segments."""

        if not isinstance(scope, TextScope):
            raise TypeError("scope must be a TextScope instance.")
        if not scope.tokens:
            return ()

        if self._mode == SegmentationMode.SLIDING_WINDOW:
            slices = self._sliding_slices(0, len(scope.tokens))
        else:
            slices = self._sentence_slices(scope)

        segments: list[SemanticSegment] = []
        for start, end in slices:
            if end <= start:
                continue
            segments.append(self._make_segment(scope, len(segments), start, end))
            if len(segments) > self._max_segments_per_scope:
                raise ValueError(
                    "too many semantic segments emitted for scope "
                    f"{scope.scope_id!r}: {len(segments)} > {self._max_segments_per_scope}."
                )
        return tuple(segments)

    def _sentence_slices(self, scope: TextScope) -> tuple[tuple[int, int], ...]:
        boundaries: list[int] = []
        token_count = len(scope.tokens)
        for index in range(token_count):
            end_offset = scope.token_char_ends[index] - scope.char_start
            next_start = (
                scope.token_char_starts[index + 1] - scope.char_start
                if index + 1 < token_count
                else len(scope.text)
            )
            boundary_text = scope.text[end_offset:next_start]
            if self._SENTENCE_TERMINAL_PATTERN.search(boundary_text):
                boundaries.append(index + 1)

        if not boundaries or boundaries[-1] != token_count:
            boundaries.append(token_count)

        raw_slices: list[tuple[int, int]] = []
        start = 0
        for boundary in boundaries:
            if boundary <= start:
                continue
            raw_slices.append((start, boundary))
            start = boundary

        merged = self._merge_short_slices(raw_slices)
        final_slices: list[tuple[int, int]] = []
        for start, end in merged:
            if end - start > self._sliding_window_tokens:
                final_slices.extend(self._sliding_slices(start, end))
            else:
                final_slices.append((start, end))
        return tuple(final_slices)

    def _merge_short_slices(
        self,
        raw_slices: Sequence[tuple[int, int]],
    ) -> tuple[tuple[int, int], ...]:
        if not raw_slices:
            return ()

        merged: list[tuple[int, int]] = []
        pending_start: int | None = None
        pending_end: int | None = None

        for start, end in raw_slices:
            if pending_start is None:
                pending_start = start
                pending_end = end
            else:
                pending_end = end

            if pending_end - pending_start >= self._min_segment_tokens:
                merged.append((pending_start, pending_end))
                pending_start = None
                pending_end = None

        if pending_start is not None and pending_end is not None:
            if merged:
                previous_start, _ = merged[-1]
                merged[-1] = (previous_start, pending_end)
            else:
                merged.append((pending_start, pending_end))

        return tuple(merged)

    def _sliding_slices(self, start: int, end: int) -> tuple[tuple[int, int], ...]:
        if end <= start:
            return ()
        slices: list[tuple[int, int]] = []
        cursor = start
        while cursor < end:
            frame_end = min(cursor + self._sliding_window_tokens, end)
            slices.append((cursor, frame_end))
            if frame_end == end:
                break
            cursor += self._sliding_window_stride
        return tuple(slices)

    @staticmethod
    def _make_segment(
        scope: TextScope,
        segment_index: int,
        local_start: int,
        local_end: int,
    ) -> SemanticSegment:
        token_char_starts = scope.token_char_starts[local_start:local_end]
        token_char_ends = scope.token_char_ends[local_start:local_end]
        char_start = token_char_starts[0]
        char_end = token_char_ends[-1]
        text_start = char_start - scope.char_start
        text_end = char_end - scope.char_start
        if text_start < 0 or text_end > len(scope.text):
            raise ValueError("segment character slice escapes parent scope text.")

        token_start = scope.token_start + local_start
        token_end = scope.token_start + local_end
        tokens = scope.tokens[local_start:local_end]
        return SemanticSegment(
            document_id=scope.document_id,
            scope_id=scope.scope_id,
            segment_id=f"{scope.scope_id}:segment:{segment_index:08d}",
            segment_index=segment_index,
            text=scope.text[text_start:text_end],
            tokens=tokens,
            token_start=token_start,
            token_end=token_end,
            char_start=char_start,
            char_end=char_end,
            token_indexes=tuple(range(token_start, token_end)),
            token_char_starts=token_char_starts,
            token_char_ends=token_char_ends,
            language_code=scope.language_code,
        )
