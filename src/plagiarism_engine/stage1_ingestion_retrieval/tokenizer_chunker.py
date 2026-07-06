"""Unicode tokenization and sliding-window chunking for Stage 1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import regex

from plagiarism_engine.settings import Stage1Settings, default_settings


@dataclass(frozen=True, slots=True)
class TokenSpan:
    """A token and its character offsets in normalized text.

    Attributes:
        token: Token text emitted by the tokenizer.
        start_offset: Inclusive character start offset in normalized text.
        end_offset: Exclusive character end offset in normalized text.
        token_index: Zero-based token index in the document.
    """

    token: str
    start_offset: int
    end_offset: int
    token_index: int


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A deterministic overlapping token chunk.

    Attributes:
        document_id: Parent document identifier.
        chunk_id: Stable chunk identifier derived from document id and index.
        chunk_index: Zero-based chunk index in the document.
        token_start_index: Inclusive token index in the document.
        token_end_index: Exclusive token index in the document.
        char_start_offset: Inclusive character offset in normalized text.
        char_end_offset: Exclusive character offset in normalized text.
        tokens: Token strings contained in this chunk.
        text: Reconstructed chunk text using single-space token joins.
    """

    document_id: str
    chunk_id: str
    chunk_index: int
    token_start_index: int
    token_end_index: int
    char_start_offset: int
    char_end_offset: int
    tokens: tuple[str, ...]
    text: str


class UnicodeWordTokenizer:
    """Unicode-aware word tokenizer for normalized document text.

    The default pattern uses Unicode word boundaries and captures letters,
    combining marks, numbers, and underscore. Apostrophe-connected words are
    kept together to avoid splitting common contractions and possessives.
    """

    DEFAULT_PATTERN = r"\b[\p{L}\p{M}\p{N}_]+(?:['\u2019][\p{L}\p{M}\p{N}_]+)*\b"

    def __init__(
        self,
        pattern: str | None = None,
        *,
        casefold: bool | None = None,
        stage1_settings: Stage1Settings | None = None,
    ) -> None:
        """Create a tokenizer.

        Args:
            pattern: Optional regex pattern. If omitted, the default
                Unicode-aware word pattern is used.
            casefold: If true, apply Unicode case folding to emitted tokens.
                Defaults to ``stage1_settings.casefold`` when omitted.
            stage1_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 1 group.

        Raises:
            TypeError: If ``pattern`` is not a string.
            ValueError: If the pattern is empty or cannot be compiled.
        """

        resolved_settings = stage1_settings or default_settings.stage1
        if casefold is None:
            casefold = resolved_settings.casefold

        selected_pattern = pattern or self.DEFAULT_PATTERN
        if not isinstance(selected_pattern, str):
            raise TypeError("pattern must be a string.")
        if not selected_pattern.strip():
            raise ValueError("pattern must not be empty.")
        if not isinstance(casefold, bool):
            raise TypeError("casefold must be a boolean.")

        try:
            self._pattern = regex.compile(
                selected_pattern,
                flags=regex.VERSION1 | regex.WORD,
            )
        except regex.error as exc:
            raise ValueError(f"invalid tokenizer regex pattern: {exc}") from exc

        self._casefold = casefold

    def tokenize(self, normalized_text: str) -> tuple[TokenSpan, ...]:
        """Tokenize normalized text into ordered token spans.

        Args:
            normalized_text: Text emitted by ``TextIngestor``.

        Returns:
            Immutable tuple of :class:`TokenSpan` records.

        Raises:
            TypeError: If ``normalized_text`` is not a string.
        """

        if not isinstance(normalized_text, str):
            raise TypeError("normalized_text must be a string.")

        spans: list[TokenSpan] = []
        for token_index, match in enumerate(self._pattern.finditer(normalized_text)):
            token = match.group(0)
            if self._casefold:
                token = token.casefold()
            spans.append(
                TokenSpan(
                    token=token,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    token_index=token_index,
                )
            )
        return tuple(spans)


class SlidingWindowChunker:
    """Split token streams into deterministic overlapping chunks.

    Chunking happens before MinHash retrieval, so the LSH index operates on
    localized document chunks rather than whole documents.
    """

    def __init__(
        self,
        *,
        chunk_size: int | None = None,
        overlap: int | None = None,
        stage1_settings: Stage1Settings | None = None,
    ) -> None:
        """Create a sliding-window token chunker.

        Args:
            chunk_size: Maximum number of tokens per chunk. Defaults to
                ``stage1_settings.chunk_size`` when omitted.
            overlap: Number of tokens shared by adjacent chunks. Defaults to
                ``stage1_settings.overlap`` when omitted.
            stage1_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 1 group.

        Raises:
            TypeError: If parameters are not integers.
            ValueError: If ``chunk_size <= 0`` or
                ``overlap < 0`` or ``overlap >= chunk_size``.
        """

        resolved_settings = stage1_settings or default_settings.stage1
        if chunk_size is None:
            chunk_size = resolved_settings.chunk_size
        if overlap is None:
            overlap = resolved_settings.overlap

        if not isinstance(chunk_size, int):
            raise TypeError("chunk_size must be an integer.")
        if not isinstance(overlap, int):
            raise TypeError("overlap must be an integer.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")
        if overlap < 0:
            raise ValueError("overlap must be greater than or equal to zero.")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size.")

        self._chunk_size = chunk_size
        self._overlap = overlap
        self._stride = chunk_size - overlap

    @property
    def chunk_size(self) -> int:
        """Return the maximum number of tokens per chunk."""

        return self._chunk_size

    @property
    def overlap(self) -> int:
        """Return the configured token overlap between adjacent chunks."""

        return self._overlap

    @property
    def stride(self) -> int:
        """Return the token stride between chunk starts."""

        return self._stride

    def chunk(self, document_id: str, tokens: Sequence[TokenSpan]) -> tuple[TextChunk, ...]:
        """Create overlapping chunks from token spans.

        Args:
            document_id: Stable parent document identifier.
            tokens: Ordered token spans emitted by ``UnicodeWordTokenizer``.

        Returns:
            Immutable tuple of deterministic chunks. Empty token input returns
            an empty tuple.

        Raises:
            TypeError: If ``document_id`` is not a string or token items are
                not ``TokenSpan`` instances.
            ValueError: If ``document_id`` is empty or token offsets are
                internally inconsistent.
        """

        self._validate_document_id(document_id)
        if not isinstance(tokens, Sequence):
            raise TypeError("tokens must be a sequence of TokenSpan objects.")
        if not tokens:
            return ()

        self._validate_tokens(tokens)

        chunks: list[TextChunk] = []
        token_count = len(tokens)

        for chunk_index, start in enumerate(range(0, token_count, self._stride)):
            end = min(start + self._chunk_size, token_count)
            chunk_tokens = tokens[start:end]
            if not chunk_tokens:
                break

            token_values = tuple(token.token for token in chunk_tokens)
            chunks.append(
                TextChunk(
                    document_id=document_id,
                    chunk_id=self.build_chunk_id(document_id, chunk_index),
                    chunk_index=chunk_index,
                    token_start_index=chunk_tokens[0].token_index,
                    token_end_index=chunk_tokens[-1].token_index + 1,
                    char_start_offset=chunk_tokens[0].start_offset,
                    char_end_offset=chunk_tokens[-1].end_offset,
                    tokens=token_values,
                    text=" ".join(token_values),
                )
            )

            if end == token_count:
                break

        return tuple(chunks)

    @staticmethod
    def build_chunk_id(document_id: str, chunk_index: int) -> str:
        """Build a stable chunk identifier.

        Args:
            document_id: Parent document identifier.
            chunk_index: Zero-based chunk index.

        Returns:
            A deterministic chunk id of the form
            ``"{document_id}:chunk:{chunk_index:08d}"``.
        """

        SlidingWindowChunker._validate_document_id(document_id)
        if not isinstance(chunk_index, int):
            raise TypeError("chunk_index must be an integer.")
        if chunk_index < 0:
            raise ValueError("chunk_index must be non-negative.")
        return f"{document_id}:chunk:{chunk_index:08d}"

    @staticmethod
    def _validate_document_id(document_id: str) -> None:
        if not isinstance(document_id, str):
            raise TypeError("document_id must be a string.")
        if not document_id.strip():
            raise ValueError("document_id must not be empty.")

    @staticmethod
    def _validate_tokens(tokens: Sequence[TokenSpan]) -> None:
        previous_index = -1
        previous_end = -1

        for position, token in enumerate(tokens):
            if not isinstance(token, TokenSpan):
                raise TypeError("tokens must contain only TokenSpan objects.")
            if token.token_index <= previous_index:
                raise ValueError("token_index values must be strictly increasing.")
            if token.start_offset < 0 or token.end_offset <= token.start_offset:
                raise ValueError("token offsets must be non-negative and ordered.")
            if token.start_offset < previous_end:
                raise ValueError("token offsets must be non-overlapping.")
            if token.token_index != position:
                raise ValueError(
                    "token_index values must match token positions in the sequence."
                )
            if token.token == "":
                raise ValueError("token text must not be empty.")

            previous_index = token.token_index
            previous_end = token.end_offset
