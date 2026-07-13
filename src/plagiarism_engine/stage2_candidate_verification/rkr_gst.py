"""Running Karp-Rabin Greedy String Tiling exact-match engine."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Sequence

from plagiarism_engine.settings import Stage2Settings, default_settings

from .chunk_stitcher import StitchedTokenWindow


_UINT64_MASK = (1 << 64) - 1


@dataclass(frozen=True, slots=True)
class EngineDiagnostics:
    """Execution diagnostics emitted by ``RKRGSTEngine``."""

    passes: int
    source_tokens: int
    suspicious_tokens: int
    tiles_emitted: int
    candidate_matches_considered: int
    skipped_hash_buckets: int
    skipped_hash_instances: int
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RawTile:
    """Unweighted exact tile emitted by RKR-GST.

    Token coordinates are document-global and end-exclusive.
    """

    suspicious_document_id: str
    source_document_id: str
    suspicious_start: int
    suspicious_end: int
    source_start: int
    source_end: int
    suspicious_local_start: int
    source_local_start: int
    length: int
    tokens: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RKRResult:
    """Raw RKR-GST result and diagnostics."""

    tiles: tuple[RawTile, ...]
    diagnostics: EngineDiagnostics


@dataclass(frozen=True, slots=True)
class _CandidateMatch:
    suspicious_start: int
    source_start: int
    length: int


class RKRGSTEngine:
    """Running Karp-Rabin Greedy String Tiling with bounded hash buckets.

    The engine compares one suspicious stitched window against one source
    stitched window. It uses per-pass source hash tables over unmarked k-grams,
    verifies collisions by token equality, greedily marks non-overlapping tiles,
    and decreases the search size from ``max_window_tokens`` to
    ``min_match_len``.
    """

    def __init__(
        self,
        *,
        min_match_len: int | None = None,
        max_window_tokens: int | None = None,
        max_sequence_tokens: int | None = None,
        max_hash_bucket_size: int | None = None,
        max_match_candidates_per_pass: int | None = None,
        max_tiles: int | None = None,
        base: int | None = None,
        stage2_settings: Stage2Settings | None = None,
    ) -> None:
        """Create the exact-match engine.

        Args:
            min_match_len: Minimum tile length in tokens.
            max_window_tokens: Initial and maximum match size ``s`` for the
                decreasing RKR-GST pass loop.
            max_sequence_tokens: Hard cap for each input stitched window.
            max_hash_bucket_size: Source hash buckets larger than this are
                skipped for safety and diagnostic transparency.
            max_match_candidates_per_pass: Hard cap on candidate matches held
                during one pass.
            max_tiles: Hard cap on emitted non-overlapping tiles.
            base: Polynomial rolling hash base. The required default is 257.
            stage2_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 2 group. Every numeric argument above defaults to the
                matching attribute on this settings group when omitted.
        """

        resolved_settings = stage2_settings or default_settings.stage2
        if min_match_len is None:
            min_match_len = resolved_settings.min_match_len
        if max_window_tokens is None:
            max_window_tokens = resolved_settings.max_window_tokens
        if max_sequence_tokens is None:
            max_sequence_tokens = resolved_settings.max_sequence_tokens
        if max_hash_bucket_size is None:
            max_hash_bucket_size = resolved_settings.max_hash_bucket_size
        if max_match_candidates_per_pass is None:
            max_match_candidates_per_pass = resolved_settings.max_match_candidates_per_pass
        if max_tiles is None:
            max_tiles = resolved_settings.max_tiles
        if base is None:
            base = resolved_settings.base

        for name, value in {
            "min_match_len": min_match_len,
            "max_window_tokens": max_window_tokens,
            "max_sequence_tokens": max_sequence_tokens,
            "max_hash_bucket_size": max_hash_bucket_size,
            "max_match_candidates_per_pass": max_match_candidates_per_pass,
            "max_tiles": max_tiles,
            "base": base,
        }.items():
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")

        if max_window_tokens < min_match_len:
            raise ValueError("max_window_tokens must be >= min_match_len.")

        self._min_match_len = min_match_len
        self._max_window_tokens = max_window_tokens
        self._max_sequence_tokens = max_sequence_tokens
        self._max_hash_bucket_size = max_hash_bucket_size
        self._max_match_candidates_per_pass = max_match_candidates_per_pass
        self._max_tiles = max_tiles
        self._base = base & _UINT64_MASK

    def find_tiles(
        self,
        *,
        suspicious_window: StitchedTokenWindow,
        source_window: StitchedTokenWindow,
    ) -> RKRResult:
        """Find non-overlapping exact token tiles between two stitched windows.

        Args:
            suspicious_window: Candidate suspicious-document token window.
            source_window: Candidate source-document token window.

        Returns:
            Raw exact-match tiles plus diagnostics.

        Raises:
            TypeError: If windows are invalid types.
            ValueError: If safety caps are exceeded.
        """

        if not isinstance(suspicious_window, StitchedTokenWindow):
            raise TypeError("suspicious_window must be a StitchedTokenWindow.")
        if not isinstance(source_window, StitchedTokenWindow):
            raise TypeError("source_window must be a StitchedTokenWindow.")
        if suspicious_window.token_count > self._max_sequence_tokens:
            raise ValueError("suspicious_window exceeds max_sequence_tokens.")
        if source_window.token_count > self._max_sequence_tokens:
            raise ValueError("source_window exceeds max_sequence_tokens.")

        suspicious_tokens = suspicious_window.tokens
        source_tokens = source_window.tokens
        if (
            len(suspicious_tokens) < self._min_match_len
            or len(source_tokens) < self._min_match_len
        ):
            return RKRResult(
                tiles=(),
                diagnostics=EngineDiagnostics(
                    passes=0,
                    source_tokens=len(source_tokens),
                    suspicious_tokens=len(suspicious_tokens),
                    tiles_emitted=0,
                    candidate_matches_considered=0,
                    skipped_hash_buckets=0,
                    skipped_hash_instances=0,
                    warnings=(),
                ),
            )

        suspicious_values = tuple(self._token_value(token) for token in suspicious_tokens)
        source_values = tuple(self._token_value(token) for token in source_tokens)
        suspicious_marked = [False] * len(suspicious_tokens)
        source_marked = [False] * len(source_tokens)

        tiles: list[RawTile] = []
        warnings: list[str] = []
        passes = 0
        total_candidates_considered = 0
        total_skipped_buckets = 0
        total_skipped_instances = 0

        start_size = min(
            self._max_window_tokens,
            len(suspicious_tokens),
            len(source_tokens),
        )

        for search_size in range(start_size, self._min_match_len - 1, -1):
            passes += 1
            source_unmarked_prefix = self._marked_prefix(source_marked)
            suspicious_unmarked_prefix = self._marked_prefix(suspicious_marked)

            source_table, skipped_buckets, skipped_instances, pass_warnings = (
                self._build_source_hash_table(
                    source_values=source_values,
                    source_marked_prefix=source_unmarked_prefix,
                    search_size=search_size,
                )
            )
            total_skipped_buckets += skipped_buckets
            total_skipped_instances += skipped_instances
            warnings.extend(pass_warnings)
            if not source_table:
                continue

            candidate_matches = self._collect_candidate_matches(
                search_size=search_size,
                suspicious_tokens=suspicious_tokens,
                source_tokens=source_tokens,
                suspicious_values=suspicious_values,
                suspicious_marked=suspicious_marked,
                source_marked=source_marked,
                suspicious_marked_prefix=suspicious_unmarked_prefix,
                source_table=source_table,
                warnings=warnings,
            )
            total_candidates_considered += len(candidate_matches)
            if not candidate_matches:
                continue

            for match in sorted(
                candidate_matches,
                key=lambda item: (-item.length, item.suspicious_start, item.source_start),
            ):
                if len(tiles) >= self._max_tiles:
                    warnings.append(
                        f"tile cap reached at {self._max_tiles}; remaining matches skipped."
                    )
                    break
                if self._range_has_marked(
                    suspicious_marked,
                    match.suspicious_start,
                    match.suspicious_start + match.length,
                ):
                    continue
                if self._range_has_marked(
                    source_marked,
                    match.source_start,
                    match.source_start + match.length,
                ):
                    continue

                for offset in range(match.length):
                    suspicious_marked[match.suspicious_start + offset] = True
                    source_marked[match.source_start + offset] = True

                tiles.append(
                    RawTile(
                        suspicious_document_id=suspicious_window.document_id,
                        source_document_id=source_window.document_id,
                        suspicious_start=suspicious_window.local_to_global(
                            match.suspicious_start
                        ),
                        suspicious_end=suspicious_window.local_to_global(
                            match.suspicious_start + match.length - 1
                        )
                        + 1,
                        source_start=source_window.local_to_global(match.source_start),
                        source_end=source_window.local_to_global(
                            match.source_start + match.length - 1
                        )
                        + 1,
                        suspicious_local_start=match.suspicious_start,
                        source_local_start=match.source_start,
                        length=match.length,
                        tokens=tuple(
                            suspicious_tokens[
                                match.suspicious_start : match.suspicious_start
                                + match.length
                            ]
                        ),
                    )
                )

        tiles.sort(
            key=lambda tile: (
                tile.suspicious_start,
                tile.source_start,
                -tile.length,
            )
        )
        return RKRResult(
            tiles=tuple(tiles),
            diagnostics=EngineDiagnostics(
                passes=passes,
                source_tokens=len(source_tokens),
                suspicious_tokens=len(suspicious_tokens),
                tiles_emitted=len(tiles),
                candidate_matches_considered=total_candidates_considered,
                skipped_hash_buckets=total_skipped_buckets,
                skipped_hash_instances=total_skipped_instances,
                warnings=tuple(warnings),
            ),
        )

    def _build_source_hash_table(
        self,
        *,
        source_values: Sequence[int],
        source_marked_prefix: Sequence[int],
        search_size: int,
    ) -> tuple[dict[int, tuple[int, ...]], int, int, tuple[str, ...]]:
        hashes = self._rolling_hashes(source_values, search_size)
        buckets: dict[int, list[int]] = {}

        for start, hash_value in enumerate(hashes):
            if self._marked_count(source_marked_prefix, start, start + search_size) != 0:
                continue
            buckets.setdefault(hash_value, []).append(start)

        filtered: dict[int, tuple[int, ...]] = {}
        skipped_buckets = 0
        skipped_instances = 0
        warnings: list[str] = []
        for hash_value, starts in buckets.items():
            if len(starts) > self._max_hash_bucket_size:
                skipped_buckets += 1
                skipped_instances += len(starts)
                warnings.append(
                    "skipped source hash bucket "
                    f"hash={hash_value} pass_size={search_size} "
                    f"instances={len(starts)} max={self._max_hash_bucket_size}."
                )
                continue
            filtered[hash_value] = tuple(starts)

        return filtered, skipped_buckets, skipped_instances, tuple(warnings)

    def _collect_candidate_matches(
        self,
        *,
        search_size: int,
        suspicious_tokens: Sequence[str],
        source_tokens: Sequence[str],
        suspicious_values: Sequence[int],
        suspicious_marked: Sequence[bool],
        source_marked: Sequence[bool],
        suspicious_marked_prefix: Sequence[int],
        source_table: dict[int, tuple[int, ...]],
        warnings: list[str],
    ) -> list[_CandidateMatch]:
        candidate_matches: list[_CandidateMatch] = []
        suspicious_hashes = self._rolling_hashes(suspicious_values, search_size)

        for suspicious_start, hash_value in enumerate(suspicious_hashes):
            if (
                self._marked_count(
                    suspicious_marked_prefix,
                    suspicious_start,
                    suspicious_start + search_size,
                )
                != 0
            ):
                continue

            source_starts = source_table.get(hash_value)
            if source_starts is None:
                continue

            for source_start in source_starts:
                if not self._tokens_equal(
                    suspicious_tokens,
                    suspicious_start,
                    source_tokens,
                    source_start,
                    search_size,
                ):
                    continue

                length = self._extend_match_right(
                    suspicious_tokens=suspicious_tokens,
                    source_tokens=source_tokens,
                    suspicious_marked=suspicious_marked,
                    source_marked=source_marked,
                    suspicious_start=suspicious_start,
                    source_start=source_start,
                    initial_length=search_size,
                )
                candidate_matches.append(
                    _CandidateMatch(
                        suspicious_start=suspicious_start,
                        source_start=source_start,
                        length=length,
                    )
                )
                if len(candidate_matches) >= self._max_match_candidates_per_pass:
                    warnings.append(
                        "candidate match cap reached "
                        f"for pass_size={search_size}; remaining pass candidates skipped."
                    )
                    return candidate_matches

        return candidate_matches

    def _rolling_hashes(self, values: Sequence[int], window_size: int) -> tuple[int, ...]:
        if window_size > len(values):
            return ()

        highest_power = pow(self._base, window_size - 1, 1 << 64)
        hash_value = 0
        for value in values[:window_size]:
            hash_value = ((hash_value * self._base) + value) & _UINT64_MASK

        hashes = [hash_value]
        for start in range(1, len(values) - window_size + 1):
            outgoing = values[start - 1]
            incoming = values[start + window_size - 1]
            hash_value = (
                ((hash_value - ((outgoing * highest_power) & _UINT64_MASK)) * self._base)
                + incoming
            ) & _UINT64_MASK
            hashes.append(hash_value)

        return tuple(hashes)

    @staticmethod
    def _token_value(token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False)

    @staticmethod
    def _marked_prefix(marked: Sequence[bool]) -> tuple[int, ...]:
        prefix = [0]
        running = 0
        for value in marked:
            if value:
                running += 1
            prefix.append(running)
        return tuple(prefix)

    @staticmethod
    def _marked_count(prefix: Sequence[int], start: int, end: int) -> int:
        return prefix[end] - prefix[start]

    @staticmethod
    def _range_has_marked(marked: Sequence[bool], start: int, end: int) -> bool:
        return any(marked[start:end])

    @staticmethod
    def _tokens_equal(
        left_tokens: Sequence[str],
        left_start: int,
        right_tokens: Sequence[str],
        right_start: int,
        length: int,
    ) -> bool:
        return (
            left_tokens[left_start : left_start + length]
            == right_tokens[right_start : right_start + length]
        )

    @staticmethod
    def _extend_match_right(
        *,
        suspicious_tokens: Sequence[str],
        source_tokens: Sequence[str],
        suspicious_marked: Sequence[bool],
        source_marked: Sequence[bool],
        suspicious_start: int,
        source_start: int,
        initial_length: int,
    ) -> int:
        length = initial_length
        while (
            suspicious_start + length < len(suspicious_tokens)
            and source_start + length < len(source_tokens)
            and not suspicious_marked[suspicious_start + length]
            and not source_marked[source_start + length]
            and suspicious_tokens[suspicious_start + length]
            == source_tokens[source_start + length]
        ):
            length += 1
        return length
