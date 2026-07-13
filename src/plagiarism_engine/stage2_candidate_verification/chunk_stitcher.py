"""Boundary-aware stitching of overlapping Stage 1 chunks.

Stage 1 retrieves chunk-level candidates. Stage 2 exact matching needs a
stable token sequence with document-global coordinates, so this module merges
overlapping chunks without shifting alignment offsets.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from plagiarism_engine.settings import Stage2Settings, default_settings
from plagiarism_engine.stage1_ingestion_retrieval.tokenizer_chunker import TextChunk


_CHUNK_ID_PATTERN = re.compile(
    r"^(?P<document_id>.+):chunk:(?P<chunk_index>[0-9]{8})$"
)


@dataclass(frozen=True, slots=True)
class ParsedChunkId:
    """Parsed representation of a deterministic Stage 1 chunk id."""

    document_id: str
    chunk_index: int


@dataclass(frozen=True, slots=True)
class StitchedTokenWindow:
    """A contiguous document-global token window.

    Attributes:
        document_id: Parent document identifier.
        chunk_ids: Chunk ids that contributed at least one token.
        chunk_indexes: Parsed chunk indexes in deterministic order.
        token_start: Inclusive document-global token index.
        token_end: Exclusive document-global token index.
        tokens: Tokens ordered by document-global token index.
        global_token_indexes: One global token index per local token.
    """

    document_id: str
    chunk_ids: tuple[str, ...]
    chunk_indexes: tuple[int, ...]
    token_start: int
    token_end: int
    tokens: tuple[str, ...]
    global_token_indexes: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.tokens) != len(self.global_token_indexes):
            raise ValueError("tokens and global_token_indexes must have equal length.")
        if not self.tokens:
            raise ValueError("stitched windows must contain at least one token.")
        if self.token_end <= self.token_start:
            raise ValueError("token_end must be greater than token_start.")
        expected_indexes = tuple(range(self.token_start, self.token_end))
        if self.global_token_indexes != expected_indexes:
            raise ValueError("StitchedTokenWindow must be globally contiguous.")

    @property
    def token_count(self) -> int:
        """Return the number of tokens in this stitched window."""

        return len(self.tokens)

    def local_to_global(self, local_index: int) -> int:
        """Map a local window token index to a document-global token index."""

        if not isinstance(local_index, int):
            raise TypeError("local_index must be an integer.")
        if local_index < 0 or local_index >= len(self.global_token_indexes):
            raise IndexError("local_index is outside the stitched window.")
        return self.global_token_indexes[local_index]

    def global_to_local(self, global_index: int) -> int:
        """Map a document-global token index to a local window token index."""

        if not isinstance(global_index, int):
            raise TypeError("global_index must be an integer.")
        if global_index < self.token_start or global_index >= self.token_end:
            raise IndexError("global_index is outside the stitched window.")
        return global_index - self.token_start


class BoundaryAwareChunkStitcher:
    """Merge overlapping Stage 1 chunks into contiguous exact-match windows.

    Overlap deduplication is keyed by document-global token index, not by local
    chunk offset. That prevents alignment drift when the same token is present
    in multiple overlapping chunks.
    """

    def __init__(
        self,
        *,
        max_chunks_per_stitch: int | None = None,
        max_window_tokens: int | None = None,
        stage2_settings: Stage2Settings | None = None,
    ) -> None:
        """Create a stitcher.

        Args:
            max_chunks_per_stitch: Hard cap on chunks accepted in one call.
                Defaults to ``stage2_settings.stitcher_max_chunks_per_stitch``
                when omitted.
            max_window_tokens: Hard cap on deduplicated tokens emitted across
                all contiguous windows from one call. Defaults to
                ``stage2_settings.stitcher_max_window_tokens`` when omitted.
            stage2_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 2 group.

        Raises:
            TypeError: If caps are not integers.
            ValueError: If caps are not positive.
        """

        resolved_settings = stage2_settings or default_settings.stage2
        if max_chunks_per_stitch is None:
            max_chunks_per_stitch = resolved_settings.stitcher_max_chunks_per_stitch
        if max_window_tokens is None:
            max_window_tokens = resolved_settings.stitcher_max_window_tokens

        if not isinstance(max_chunks_per_stitch, int):
            raise TypeError("max_chunks_per_stitch must be an integer.")
        if not isinstance(max_window_tokens, int):
            raise TypeError("max_window_tokens must be an integer.")
        if max_chunks_per_stitch <= 0:
            raise ValueError("max_chunks_per_stitch must be greater than zero.")
        if max_window_tokens <= 0:
            raise ValueError("max_window_tokens must be greater than zero.")

        self._max_chunks_per_stitch = max_chunks_per_stitch
        self._max_window_tokens = max_window_tokens

    @property
    def max_window_tokens(self) -> int:
        """Return the maximum deduplicated tokens emitted by one stitch call."""

        return self._max_window_tokens

    @staticmethod
    def parse_chunk_id(chunk_id: str) -> ParsedChunkId:
        """Parse ``"{document_id}:chunk:{chunk_index:08d}"`` chunk ids.

        Args:
            chunk_id: Stage 1 chunk identifier.

        Returns:
            Parsed document id and integer chunk index.

        Raises:
            TypeError: If ``chunk_id`` is not a string.
            ValueError: If the id does not exactly match the required format.
        """

        if not isinstance(chunk_id, str):
            raise TypeError("chunk_id must be a string.")
        match = _CHUNK_ID_PATTERN.fullmatch(chunk_id)
        if match is None:
            raise ValueError(
                "chunk_id must match '{document_id}:chunk:{chunk_index:08d}'."
            )
        document_id = match.group("document_id")
        if not document_id.strip():
            raise ValueError("chunk_id document_id component must not be empty.")
        return ParsedChunkId(
            document_id=document_id,
            chunk_index=int(match.group("chunk_index")),
        )

    def stitch_chunks(
        self,
        chunks: Sequence[TextChunk],
        *,
        token_start: int | None = None,
        token_end: int | None = None,
    ) -> tuple[StitchedTokenWindow, ...]:
        """Deduplicate overlapping chunks into contiguous token windows.

        Args:
            chunks: Stage 1 chunks from one document.
            token_start: Optional inclusive document-global lower boundary.
            token_end: Optional exclusive document-global upper boundary.

        Returns:
            One or more contiguous windows. Gaps between supplied chunks split
            the output into separate windows so exact matching never compares
            tokens that were not adjacent in the original document.

        Raises:
            TypeError: If inputs have invalid types.
            ValueError: If chunk metadata is inconsistent or safety caps would
                be exceeded.
        """

        if not isinstance(chunks, Sequence):
            raise TypeError("chunks must be a sequence of TextChunk objects.")
        if not chunks:
            return ()
        if len(chunks) > self._max_chunks_per_stitch:
            raise ValueError(
                f"too many chunks for one stitch operation: {len(chunks)} > "
                f"{self._max_chunks_per_stitch}."
            )

        lower_bound = self._validate_optional_boundary(token_start, "token_start")
        upper_bound = self._validate_optional_boundary(token_end, "token_end")
        if (
            lower_bound is not None
            and upper_bound is not None
            and lower_bound >= upper_bound
        ):
            raise ValueError("token_start must be smaller than token_end.")

        normalized_chunks = self._validate_and_sort_chunks(chunks)
        document_id = normalized_chunks[0].document_id

        token_by_global_index: dict[int, str] = {}
        chunk_ids_by_global_index: dict[int, set[str]] = {}
        parsed_indexes_by_chunk_id: dict[str, int] = {}

        for chunk in normalized_chunks:
            parsed = self.parse_chunk_id(chunk.chunk_id)
            parsed_indexes_by_chunk_id[chunk.chunk_id] = parsed.chunk_index

            for local_index, token in enumerate(chunk.tokens):
                global_index = chunk.token_start_index + local_index
                if lower_bound is not None and global_index < lower_bound:
                    continue
                if upper_bound is not None and global_index >= upper_bound:
                    continue

                existing = token_by_global_index.get(global_index)
                if existing is not None and existing != token:
                    raise ValueError(
                        "overlapping chunks disagree at global token "
                        f"{global_index}: {existing!r} != {token!r}."
                    )
                token_by_global_index[global_index] = token
                chunk_ids_by_global_index.setdefault(global_index, set()).add(
                    chunk.chunk_id
                )

        if not token_by_global_index:
            return ()
        if len(token_by_global_index) > self._max_window_tokens:
            raise ValueError(
                f"stitched token count exceeds cap: {len(token_by_global_index)} > "
                f"{self._max_window_tokens}."
            )

        return self._build_contiguous_windows(
            document_id=document_id,
            token_by_global_index=token_by_global_index,
            chunk_ids_by_global_index=chunk_ids_by_global_index,
            parsed_indexes_by_chunk_id=parsed_indexes_by_chunk_id,
        )

    def _validate_and_sort_chunks(
        self,
        chunks: Sequence[TextChunk],
    ) -> tuple[TextChunk, ...]:
        document_id: str | None = None
        seen_chunk_ids: set[str] = set()

        for chunk in chunks:
            if not isinstance(chunk, TextChunk):
                raise TypeError("chunks must contain only TextChunk objects.")
            parsed = self.parse_chunk_id(chunk.chunk_id)
            if parsed.document_id != chunk.document_id:
                raise ValueError(
                    "chunk_id document_id does not match TextChunk.document_id."
                )
            if parsed.chunk_index != chunk.chunk_index:
                raise ValueError("chunk_id index does not match TextChunk.chunk_index.")
            if document_id is None:
                document_id = chunk.document_id
            elif chunk.document_id != document_id:
                raise ValueError("all chunks in one stitch call must share a document.")
            if chunk.chunk_id in seen_chunk_ids:
                raise ValueError(f"duplicate chunk_id supplied: {chunk.chunk_id!r}.")
            seen_chunk_ids.add(chunk.chunk_id)
            if chunk.token_start_index < 0:
                raise ValueError("chunk token_start_index must be non-negative.")
            if chunk.token_end_index <= chunk.token_start_index:
                raise ValueError("chunk token_end_index must exceed token_start_index.")
            expected_len = chunk.token_end_index - chunk.token_start_index
            if expected_len != len(chunk.tokens):
                raise ValueError(
                    "chunk token boundary length does not match token tuple length."
                )
            if any(not isinstance(token, str) or token == "" for token in chunk.tokens):
                raise ValueError("chunk tokens must be non-empty strings.")

        return tuple(
            sorted(
                chunks,
                key=lambda item: (
                    item.token_start_index,
                    item.token_end_index,
                    item.chunk_index,
                    item.chunk_id,
                ),
            )
        )

    def _build_contiguous_windows(
        self,
        *,
        document_id: str,
        token_by_global_index: dict[int, str],
        chunk_ids_by_global_index: dict[int, set[str]],
        parsed_indexes_by_chunk_id: dict[str, int],
    ) -> tuple[StitchedTokenWindow, ...]:
        windows: list[StitchedTokenWindow] = []
        current_indexes: list[int] = []

        for global_index in sorted(token_by_global_index):
            if current_indexes and global_index != current_indexes[-1] + 1:
                windows.append(
                    self._window_from_indexes(
                        document_id=document_id,
                        indexes=current_indexes,
                        token_by_global_index=token_by_global_index,
                        chunk_ids_by_global_index=chunk_ids_by_global_index,
                        parsed_indexes_by_chunk_id=parsed_indexes_by_chunk_id,
                    )
                )
                current_indexes = []
            current_indexes.append(global_index)

        if current_indexes:
            windows.append(
                self._window_from_indexes(
                    document_id=document_id,
                    indexes=current_indexes,
                    token_by_global_index=token_by_global_index,
                    chunk_ids_by_global_index=chunk_ids_by_global_index,
                    parsed_indexes_by_chunk_id=parsed_indexes_by_chunk_id,
                )
            )

        return tuple(windows)

    @staticmethod
    def _window_from_indexes(
        *,
        document_id: str,
        indexes: Sequence[int],
        token_by_global_index: dict[int, str],
        chunk_ids_by_global_index: dict[int, set[str]],
        parsed_indexes_by_chunk_id: dict[str, int],
    ) -> StitchedTokenWindow:
        contributing_chunk_ids: set[str] = set()
        for index in indexes:
            contributing_chunk_ids.update(chunk_ids_by_global_index[index])

        chunk_ids = tuple(
            sorted(
                contributing_chunk_ids,
                key=lambda chunk_id: (parsed_indexes_by_chunk_id[chunk_id], chunk_id),
            )
        )
        chunk_indexes = tuple(parsed_indexes_by_chunk_id[chunk_id] for chunk_id in chunk_ids)

        return StitchedTokenWindow(
            document_id=document_id,
            chunk_ids=chunk_ids,
            chunk_indexes=chunk_indexes,
            token_start=indexes[0],
            token_end=indexes[-1] + 1,
            tokens=tuple(token_by_global_index[index] for index in indexes),
            global_token_indexes=tuple(indexes),
        )

    @staticmethod
    def _validate_optional_boundary(value: int | None, name: str) -> int | None:
        if value is None:
            return None
        if not isinstance(value, int):
            raise TypeError(f"{name} must be an integer or None.")
        if value < 0:
            raise ValueError(f"{name} must be non-negative.")
        return value
