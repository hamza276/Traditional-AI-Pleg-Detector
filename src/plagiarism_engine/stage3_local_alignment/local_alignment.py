"""Smith-Waterman local alignment engines for Stage 3."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Sequence

import numpy as np

from plagiarism_engine.settings import Stage3Settings, default_settings

from .substitution import SubstitutionDecision, SubstitutionMatrix


_STOP = np.uint8(0)
_DIAG = np.uint8(1)
_UP = np.uint8(2)
_LEFT = np.uint8(3)
_NEG_INF = -1.0e100
_EPSILON = 1.0e-9


class SkipReason(StrEnum):
    """Reason an alignment was skipped."""

    NONE = "none"
    EMPTY_INPUT = "empty_input"
    DP_CELL_BUDGET_EXCEEDED = "dp_cell_budget_exceeded"


class AlignmentMode(StrEnum):
    """Execution mode used for an alignment."""

    FULL = "full"
    BANDED = "banded"
    ROLLING_SCORE_ONLY = "rolling_score_only"
    SKIPPED = "skipped"


class AlignmentOperation(StrEnum):
    """Traceback operation type."""

    MATCH = "match"
    SOFT_MATCH = "soft_match"
    SUBSTITUTION = "substitution"
    GAP_IN_SOURCE = "gap_in_source"
    GAP_IN_SUSPICIOUS = "gap_in_suspicious"


@dataclass(frozen=True, slots=True)
class AlignmentTraceStep:
    """One traceback step from the local alignment."""

    suspicious_index: int | None
    source_index: int | None
    suspicious_token: str | None
    source_token: str | None
    operation: AlignmentOperation
    score: float


@dataclass(frozen=True, slots=True)
class LocalAlignmentResult:
    """Result emitted by ``LocalAlignmentEngine``.

    Token indexes are local to the compared slices and end-exclusive.
    ``traceback`` is empty when ``traceback_available`` is false.
    """

    mode: AlignmentMode
    skip_reason: SkipReason
    score: float
    normalized_score: float
    suspicious_start: int | None
    suspicious_end: int | None
    source_start: int | None
    source_end: int | None
    aligned_token_count: int
    exact_match_count: int
    soft_match_count: int
    substitution_count: int
    gap_token_count: int
    gap_open_count: int
    traceback_available: bool
    traceback: tuple[AlignmentTraceStep, ...]
    warnings: tuple[str, ...]

    @classmethod
    def skipped(
        cls,
        *,
        mode: AlignmentMode,
        reason: SkipReason,
        warning: str,
    ) -> LocalAlignmentResult:
        """Build a deterministic skipped result."""

        return cls(
            mode=mode,
            skip_reason=reason,
            score=0.0,
            normalized_score=0.0,
            suspicious_start=None,
            suspicious_end=None,
            source_start=None,
            source_end=None,
            aligned_token_count=0,
            exact_match_count=0,
            soft_match_count=0,
            substitution_count=0,
            gap_token_count=0,
            gap_open_count=0,
            traceback_available=False,
            traceback=(),
            warnings=(warning,),
        )


class LocalAlignmentEngine:
    """Affine-gap Smith-Waterman local alignment implementation.

    The full and banded modes keep traceback matrices. The rolling mode keeps
    only two rows and returns a score-only result for large windows.
    """

    def __init__(
        self,
        *,
        substitution_matrix: SubstitutionMatrix | None = None,
        gap_open: float | None = None,
        gap_extend: float | None = None,
        max_dp_cells: int | None = None,
        max_rolling_cells: int | None = None,
        default_band_width: int | None = None,
        stage3_settings: Stage3Settings | None = None,
    ) -> None:
        """Create the alignment engine.

        Args:
            substitution_matrix: Token substitution scorer.
            gap_open: Affine gap-open penalty. Must be finite and non-positive.
            gap_extend: Affine gap-extension penalty. Must be finite and
                non-positive.
            max_dp_cells: Maximum full/banded dynamic-programming cells allowed
                for traceback modes.
            max_rolling_cells: Maximum score-only cells allowed in rolling mode.
            default_band_width: Band radius used by ``smith_waterman_banded``
                when no band width is supplied.
            stage3_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 3 group. Every numeric argument above defaults to the
                matching attribute on this settings group when omitted.
        """

        resolved_settings = stage3_settings or default_settings.stage3
        if gap_open is None:
            gap_open = resolved_settings.gap_open
        if gap_extend is None:
            gap_extend = resolved_settings.gap_extend
        if max_dp_cells is None:
            max_dp_cells = resolved_settings.max_dp_cells
        if max_rolling_cells is None:
            max_rolling_cells = resolved_settings.max_rolling_cells
        if default_band_width is None:
            default_band_width = resolved_settings.default_band_width

        for name, value in {"gap_open": gap_open, "gap_extend": gap_extend}.items():
            if not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
            if value > 0.0:
                raise ValueError(f"{name} must be non-positive.")
        for name, value in {
            "max_dp_cells": max_dp_cells,
            "max_rolling_cells": max_rolling_cells,
            "default_band_width": default_band_width,
        }.items():
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")

        self._substitution_matrix = substitution_matrix or SubstitutionMatrix()
        self._gap_open = float(gap_open)
        self._gap_extend = float(gap_extend)
        self._max_dp_cells = max_dp_cells
        self._max_rolling_cells = max_rolling_cells
        self._default_band_width = default_band_width

    def align(
        self,
        suspicious_tokens: Sequence[str],
        source_tokens: Sequence[str],
        *,
        band_width: int | None = None,
    ) -> LocalAlignmentResult:
        """Align token slices using the safest available execution mode.

        If ``band_width`` is supplied, banded traceback is attempted. Otherwise
        full traceback is used while within ``max_dp_cells``; larger windows
        fall back to rolling score-only alignment.
        """

        suspicious = self._validate_tokens(suspicious_tokens, "suspicious_tokens")
        source = self._validate_tokens(source_tokens, "source_tokens")
        if not suspicious or not source:
            return LocalAlignmentResult.skipped(
                mode=AlignmentMode.SKIPPED,
                reason=SkipReason.EMPTY_INPUT,
                warning="alignment skipped because one or both token slices are empty.",
            )

        full_cells = self._full_cell_count(len(suspicious), len(source))
        if band_width is not None:
            return self.smith_waterman_banded(
                suspicious,
                source,
                band_width=band_width,
            )
        if full_cells <= self._max_dp_cells:
            return self.smith_waterman_full(suspicious, source)
        return self.rolling_score_only(suspicious, source)

    def smith_waterman_full(
        self,
        suspicious_tokens: Sequence[str],
        source_tokens: Sequence[str],
    ) -> LocalAlignmentResult:
        """Run full affine-gap Smith-Waterman with traceback matrices."""

        suspicious = self._validate_tokens(suspicious_tokens, "suspicious_tokens")
        source = self._validate_tokens(source_tokens, "source_tokens")
        if not suspicious or not source:
            return LocalAlignmentResult.skipped(
                mode=AlignmentMode.FULL,
                reason=SkipReason.EMPTY_INPUT,
                warning="full alignment skipped because one or both slices are empty.",
            )

        cells = self._full_cell_count(len(suspicious), len(source))
        if cells > self._max_dp_cells:
            return LocalAlignmentResult.skipped(
                mode=AlignmentMode.FULL,
                reason=SkipReason.DP_CELL_BUDGET_EXCEEDED,
                warning=f"full alignment cell budget exceeded: {cells} > {self._max_dp_cells}.",
            )

        rows = len(suspicious) + 1
        cols = len(source) + 1
        h_matrix = np.zeros((rows, cols), dtype=np.float64)
        e_matrix = np.full((rows, cols), _NEG_INF, dtype=np.float64)
        f_matrix = np.full((rows, cols), _NEG_INF, dtype=np.float64)
        trace_matrix = np.zeros((rows, cols), dtype=np.uint8)

        best_score = 0.0
        best_i = 0
        best_j = 0

        for i in range(1, rows):
            left_token = suspicious[i - 1]
            for j in range(1, cols):
                decision = self._substitution_matrix.decision(left_token, source[j - 1])
                diag_score = h_matrix[i - 1, j - 1] + decision.score
                e_score = max(
                    h_matrix[i - 1, j] + self._gap_open,
                    e_matrix[i - 1, j] + self._gap_extend,
                )
                f_score = max(
                    h_matrix[i, j - 1] + self._gap_open,
                    f_matrix[i, j - 1] + self._gap_extend,
                )
                e_matrix[i, j] = e_score
                f_matrix[i, j] = f_score

                score, trace = self._choose_cell_score(diag_score, e_score, f_score)
                h_matrix[i, j] = score
                trace_matrix[i, j] = trace
                if score > best_score:
                    best_score = float(score)
                    best_i = i
                    best_j = j

        return self._result_from_full_traceback(
            suspicious=suspicious,
            source=source,
            h_matrix=h_matrix,
            e_matrix=e_matrix,
            f_matrix=f_matrix,
            trace_matrix=trace_matrix,
            best_score=best_score,
            best_i=best_i,
            best_j=best_j,
            mode=AlignmentMode.FULL,
            warnings=(),
        )

    def smith_waterman_banded(
        self,
        suspicious_tokens: Sequence[str],
        source_tokens: Sequence[str],
        *,
        band_width: int | None = None,
    ) -> LocalAlignmentResult:
        """Run banded affine-gap Smith-Waterman with traceback matrices.

        The band is centered on the main diagonal and includes cells satisfying
        ``abs(i - j) <= band_width``.
        """

        suspicious = self._validate_tokens(suspicious_tokens, "suspicious_tokens")
        source = self._validate_tokens(source_tokens, "source_tokens")
        if not suspicious or not source:
            return LocalAlignmentResult.skipped(
                mode=AlignmentMode.BANDED,
                reason=SkipReason.EMPTY_INPUT,
                warning="banded alignment skipped because one or both slices are empty.",
            )

        width = self._validate_band_width(band_width)
        cells = self._band_cell_count(len(suspicious), len(source), width)
        if cells > self._max_dp_cells:
            return LocalAlignmentResult.skipped(
                mode=AlignmentMode.BANDED,
                reason=SkipReason.DP_CELL_BUDGET_EXCEEDED,
                warning=(
                    f"banded alignment cell budget exceeded: {cells} > "
                    f"{self._max_dp_cells}."
                ),
            )

        rows = len(suspicious) + 1
        band_cols = (2 * width) + 1
        h_matrix = np.zeros((rows, band_cols), dtype=np.float64)
        e_matrix = np.full((rows, band_cols), _NEG_INF, dtype=np.float64)
        f_matrix = np.full((rows, band_cols), _NEG_INF, dtype=np.float64)
        trace_matrix = np.zeros((rows, band_cols), dtype=np.uint8)

        best_score = 0.0
        best_i = 0
        best_j = 0

        for i in range(1, rows):
            j_min = max(1, i - width)
            j_max = min(len(source), i + width)
            for j in range(j_min, j_max + 1):
                col = self._band_col(i, j, width)
                if col is None:
                    continue

                decision = self._substitution_matrix.decision(
                    suspicious[i - 1],
                    source[j - 1],
                )
                diag_score = (
                    self._band_h_value(h_matrix, i - 1, j - 1, width) + decision.score
                )
                e_score = max(
                    self._band_h_value(h_matrix, i - 1, j, width) + self._gap_open,
                    self._band_matrix_value(e_matrix, i - 1, j, width)
                    + self._gap_extend,
                )
                f_score = max(
                    self._band_h_value(h_matrix, i, j - 1, width) + self._gap_open,
                    self._band_matrix_value(f_matrix, i, j - 1, width)
                    + self._gap_extend,
                )
                e_matrix[i, col] = e_score
                f_matrix[i, col] = f_score

                score, trace = self._choose_cell_score(diag_score, e_score, f_score)
                h_matrix[i, col] = score
                trace_matrix[i, col] = trace
                if score > best_score:
                    best_score = float(score)
                    best_i = i
                    best_j = j

        return self._result_from_banded_traceback(
            suspicious=suspicious,
            source=source,
            h_matrix=h_matrix,
            e_matrix=e_matrix,
            f_matrix=f_matrix,
            trace_matrix=trace_matrix,
            best_score=best_score,
            best_i=best_i,
            best_j=best_j,
            band_width=width,
            warnings=(),
        )

    def rolling_score_only(
        self,
        suspicious_tokens: Sequence[str],
        source_tokens: Sequence[str],
    ) -> LocalAlignmentResult:
        """Run score-only affine Smith-Waterman using two rows of storage."""

        suspicious = self._validate_tokens(suspicious_tokens, "suspicious_tokens")
        source = self._validate_tokens(source_tokens, "source_tokens")
        if not suspicious or not source:
            return LocalAlignmentResult.skipped(
                mode=AlignmentMode.ROLLING_SCORE_ONLY,
                reason=SkipReason.EMPTY_INPUT,
                warning="rolling alignment skipped because one or both slices are empty.",
            )

        cells = self._full_cell_count(len(suspicious), len(source))
        if cells > self._max_rolling_cells:
            return LocalAlignmentResult.skipped(
                mode=AlignmentMode.ROLLING_SCORE_ONLY,
                reason=SkipReason.DP_CELL_BUDGET_EXCEEDED,
                warning=(
                    f"rolling alignment cell budget exceeded: {cells} > "
                    f"{self._max_rolling_cells}."
                ),
            )

        previous_h = np.zeros(len(source) + 1, dtype=np.float64)
        previous_e = np.full(len(source) + 1, _NEG_INF, dtype=np.float64)
        best_score = 0.0
        best_i = 0
        best_j = 0

        for i, left_token in enumerate(suspicious, start=1):
            current_h = np.zeros(len(source) + 1, dtype=np.float64)
            current_e = np.full(len(source) + 1, _NEG_INF, dtype=np.float64)
            current_f = np.full(len(source) + 1, _NEG_INF, dtype=np.float64)
            for j, right_token in enumerate(source, start=1):
                substitution_score = self._substitution_matrix.score(left_token, right_token)
                diag_score = previous_h[j - 1] + substitution_score
                current_e[j] = max(
                    previous_h[j] + self._gap_open,
                    previous_e[j] + self._gap_extend,
                )
                current_f[j] = max(
                    current_h[j - 1] + self._gap_open,
                    current_f[j - 1] + self._gap_extend,
                )
                current_h[j] = max(0.0, diag_score, current_e[j], current_f[j])
                if current_h[j] > best_score:
                    best_score = float(current_h[j])
                    best_i = i
                    best_j = j
            previous_h = current_h
            previous_e = current_e

        return LocalAlignmentResult(
            mode=AlignmentMode.ROLLING_SCORE_ONLY,
            skip_reason=SkipReason.NONE,
            score=best_score,
            normalized_score=self._normalized_score(
                best_score,
                len(suspicious),
                len(source),
            ),
            suspicious_start=None,
            suspicious_end=best_i if best_score > 0.0 else None,
            source_start=None,
            source_end=best_j if best_score > 0.0 else None,
            aligned_token_count=0,
            exact_match_count=0,
            soft_match_count=0,
            substitution_count=0,
            gap_token_count=0,
            gap_open_count=0,
            traceback_available=False,
            traceback=(),
            warnings=("rolling score-only mode does not provide traceback features.",),
        )

    def _result_from_full_traceback(
        self,
        *,
        suspicious: tuple[str, ...],
        source: tuple[str, ...],
        h_matrix: np.ndarray,
        e_matrix: np.ndarray,
        f_matrix: np.ndarray,
        trace_matrix: np.ndarray,
        best_score: float,
        best_i: int,
        best_j: int,
        mode: AlignmentMode,
        warnings: tuple[str, ...],
    ) -> LocalAlignmentResult:
        if best_score <= 0.0:
            return self._empty_positive_result(mode=mode, warnings=warnings)

        steps: list[AlignmentTraceStep] = []
        i = best_i
        j = best_j
        state = trace_matrix[i, j]

        while i > 0 and j > 0 and h_matrix[i, j] > 0.0 and state != _STOP:
            if state == _DIAG:
                decision = self._substitution_matrix.decision(
                    suspicious[i - 1],
                    source[j - 1],
                )
                steps.append(self._diag_step(i - 1, j - 1, suspicious[i - 1], source[j - 1], decision))
                i -= 1
                j -= 1
                state = trace_matrix[i, j] if i > 0 and j > 0 else _STOP
                continue

            if state == _UP:
                extend_score = e_matrix[i - 1, j] + self._gap_extend
                is_extension = self._nearly_equal(e_matrix[i, j], extend_score)
                steps.append(
                    AlignmentTraceStep(
                        suspicious_index=i - 1,
                        source_index=None,
                        suspicious_token=suspicious[i - 1],
                        source_token=None,
                        operation=AlignmentOperation.GAP_IN_SOURCE,
                        score=self._gap_extend if is_extension else self._gap_open,
                    )
                )
                next_state = _UP if is_extension else trace_matrix[i - 1, j]
                i -= 1
                state = next_state if i > 0 and j > 0 and h_matrix[i, j] > 0.0 else _STOP
                continue

            if state == _LEFT:
                extend_score = f_matrix[i, j - 1] + self._gap_extend
                is_extension = self._nearly_equal(f_matrix[i, j], extend_score)
                steps.append(
                    AlignmentTraceStep(
                        suspicious_index=None,
                        source_index=j - 1,
                        suspicious_token=None,
                        source_token=source[j - 1],
                        operation=AlignmentOperation.GAP_IN_SUSPICIOUS,
                        score=self._gap_extend if is_extension else self._gap_open,
                    )
                )
                next_state = _LEFT if is_extension else trace_matrix[i, j - 1]
                j -= 1
                state = next_state if i > 0 and j > 0 and h_matrix[i, j] > 0.0 else _STOP
                continue

            break

        steps.reverse()
        return self._result_from_steps(
            mode=mode,
            score=best_score,
            suspicious_len=len(suspicious),
            source_len=len(source),
            steps=tuple(steps),
            warnings=warnings,
        )

    def _result_from_banded_traceback(
        self,
        *,
        suspicious: tuple[str, ...],
        source: tuple[str, ...],
        h_matrix: np.ndarray,
        e_matrix: np.ndarray,
        f_matrix: np.ndarray,
        trace_matrix: np.ndarray,
        best_score: float,
        best_i: int,
        best_j: int,
        band_width: int,
        warnings: tuple[str, ...],
    ) -> LocalAlignmentResult:
        if best_score <= 0.0:
            return self._empty_positive_result(mode=AlignmentMode.BANDED, warnings=warnings)

        steps: list[AlignmentTraceStep] = []
        i = best_i
        j = best_j
        state = self._band_trace_value(trace_matrix, i, j, band_width)

        while (
            i > 0
            and j > 0
            and self._band_h_value(h_matrix, i, j, band_width) > 0.0
            and state != _STOP
        ):
            if state == _DIAG:
                decision = self._substitution_matrix.decision(
                    suspicious[i - 1],
                    source[j - 1],
                )
                steps.append(self._diag_step(i - 1, j - 1, suspicious[i - 1], source[j - 1], decision))
                i -= 1
                j -= 1
                state = self._band_trace_value(trace_matrix, i, j, band_width)
                continue

            if state == _UP:
                current_e = self._band_matrix_value(e_matrix, i, j, band_width)
                extend_score = (
                    self._band_matrix_value(e_matrix, i - 1, j, band_width)
                    + self._gap_extend
                )
                is_extension = self._nearly_equal(current_e, extend_score)
                steps.append(
                    AlignmentTraceStep(
                        suspicious_index=i - 1,
                        source_index=None,
                        suspicious_token=suspicious[i - 1],
                        source_token=None,
                        operation=AlignmentOperation.GAP_IN_SOURCE,
                        score=self._gap_extend if is_extension else self._gap_open,
                    )
                )
                i -= 1
                state = (
                    _UP
                    if is_extension
                    else self._band_trace_value(trace_matrix, i, j, band_width)
                )
                continue

            if state == _LEFT:
                current_f = self._band_matrix_value(f_matrix, i, j, band_width)
                extend_score = (
                    self._band_matrix_value(f_matrix, i, j - 1, band_width)
                    + self._gap_extend
                )
                is_extension = self._nearly_equal(current_f, extend_score)
                steps.append(
                    AlignmentTraceStep(
                        suspicious_index=None,
                        source_index=j - 1,
                        suspicious_token=None,
                        source_token=source[j - 1],
                        operation=AlignmentOperation.GAP_IN_SUSPICIOUS,
                        score=self._gap_extend if is_extension else self._gap_open,
                    )
                )
                j -= 1
                state = (
                    _LEFT
                    if is_extension
                    else self._band_trace_value(trace_matrix, i, j, band_width)
                )
                continue

            break

        steps.reverse()
        return self._result_from_steps(
            mode=AlignmentMode.BANDED,
            score=best_score,
            suspicious_len=len(suspicious),
            source_len=len(source),
            steps=tuple(steps),
            warnings=warnings,
        )

    def _result_from_steps(
        self,
        *,
        mode: AlignmentMode,
        score: float,
        suspicious_len: int,
        source_len: int,
        steps: tuple[AlignmentTraceStep, ...],
        warnings: tuple[str, ...],
    ) -> LocalAlignmentResult:
        suspicious_indexes = [
            step.suspicious_index for step in steps if step.suspicious_index is not None
        ]
        source_indexes = [step.source_index for step in steps if step.source_index is not None]
        exact_count = sum(
            1 for step in steps if step.operation == AlignmentOperation.MATCH
        )
        soft_count = sum(
            1 for step in steps if step.operation == AlignmentOperation.SOFT_MATCH
        )
        substitution_count = sum(
            1 for step in steps if step.operation == AlignmentOperation.SUBSTITUTION
        )
        gap_count = sum(
            1
            for step in steps
            if step.operation
            in (AlignmentOperation.GAP_IN_SOURCE, AlignmentOperation.GAP_IN_SUSPICIOUS)
        )
        gap_open_count = self._count_gap_opens(steps)

        return LocalAlignmentResult(
            mode=mode,
            skip_reason=SkipReason.NONE,
            score=float(score),
            normalized_score=self._normalized_score(score, suspicious_len, source_len),
            suspicious_start=min(suspicious_indexes) if suspicious_indexes else None,
            suspicious_end=(max(suspicious_indexes) + 1) if suspicious_indexes else None,
            source_start=min(source_indexes) if source_indexes else None,
            source_end=(max(source_indexes) + 1) if source_indexes else None,
            aligned_token_count=len(steps),
            exact_match_count=exact_count,
            soft_match_count=soft_count,
            substitution_count=substitution_count,
            gap_token_count=gap_count,
            gap_open_count=gap_open_count,
            traceback_available=True,
            traceback=steps,
            warnings=warnings,
        )

    def _empty_positive_result(
        self,
        *,
        mode: AlignmentMode,
        warnings: tuple[str, ...],
    ) -> LocalAlignmentResult:
        return LocalAlignmentResult(
            mode=mode,
            skip_reason=SkipReason.NONE,
            score=0.0,
            normalized_score=0.0,
            suspicious_start=None,
            suspicious_end=None,
            source_start=None,
            source_end=None,
            aligned_token_count=0,
            exact_match_count=0,
            soft_match_count=0,
            substitution_count=0,
            gap_token_count=0,
            gap_open_count=0,
            traceback_available=True,
            traceback=(),
            warnings=warnings,
        )

    def _normalized_score(self, score: float, suspicious_len: int, source_len: int) -> float:
        denominator = min(suspicious_len, source_len) * self._substitution_matrix.max_match_score
        if denominator <= 0.0:
            return 0.0
        return min(1.0, max(0.0, float(score) / denominator))

    def _validate_band_width(self, band_width: int | None) -> int:
        selected = self._default_band_width if band_width is None else band_width
        if not isinstance(selected, int):
            raise TypeError("band_width must be an integer or None.")
        if selected < 0:
            raise ValueError("band_width must be non-negative.")
        return selected

    @staticmethod
    def _choose_cell_score(
        diag_score: float,
        e_score: float,
        f_score: float,
    ) -> tuple[float, np.uint8]:
        if diag_score > 0.0 and diag_score >= e_score and diag_score >= f_score:
            return float(diag_score), _DIAG
        if e_score > 0.0 and e_score >= f_score:
            return float(e_score), _UP
        if f_score > 0.0:
            return float(f_score), _LEFT
        return 0.0, _STOP

    @staticmethod
    def _diag_step(
        suspicious_index: int,
        source_index: int,
        suspicious_token: str,
        source_token: str,
        decision: SubstitutionDecision,
    ) -> AlignmentTraceStep:
        if decision.is_exact_match:
            operation = AlignmentOperation.MATCH
        elif decision.is_soft_match:
            operation = AlignmentOperation.SOFT_MATCH
        else:
            operation = AlignmentOperation.SUBSTITUTION
        return AlignmentTraceStep(
            suspicious_index=suspicious_index,
            source_index=source_index,
            suspicious_token=suspicious_token,
            source_token=source_token,
            operation=operation,
            score=decision.score,
        )

    @staticmethod
    def _count_gap_opens(steps: tuple[AlignmentTraceStep, ...]) -> int:
        gap_open_count = 0
        previous_operation: AlignmentOperation | None = None
        for step in steps:
            if step.operation in (
                AlignmentOperation.GAP_IN_SOURCE,
                AlignmentOperation.GAP_IN_SUSPICIOUS,
            ) and step.operation != previous_operation:
                gap_open_count += 1
            previous_operation = step.operation
        return gap_open_count

    @staticmethod
    def _validate_tokens(tokens: Sequence[str], name: str) -> tuple[str, ...]:
        if not isinstance(tokens, Sequence):
            raise TypeError(f"{name} must be a sequence of strings.")
        validated: list[str] = []
        for token in tokens:
            if not isinstance(token, str):
                raise TypeError(f"{name} must contain only strings.")
            if token == "":
                raise ValueError(f"{name} must not contain empty tokens.")
            validated.append(token)
        return tuple(validated)

    @staticmethod
    def _full_cell_count(suspicious_len: int, source_len: int) -> int:
        return (suspicious_len + 1) * (source_len + 1)

    @staticmethod
    def _band_cell_count(suspicious_len: int, source_len: int, band_width: int) -> int:
        total = 0
        for i in range(1, suspicious_len + 1):
            total += max(0, min(source_len, i + band_width) - max(1, i - band_width) + 1)
        return total

    @staticmethod
    def _band_col(i: int, j: int, band_width: int) -> int | None:
        col = j - i + band_width
        if col < 0 or col > (2 * band_width):
            return None
        return col

    @classmethod
    def _band_h_value(
        cls,
        matrix: np.ndarray,
        i: int,
        j: int,
        band_width: int,
    ) -> float:
        if i < 0 or j < 0 or i >= matrix.shape[0]:
            return 0.0
        if i == 0 or j == 0:
            return 0.0
        col = cls._band_col(i, j, band_width)
        if col is None or col >= matrix.shape[1]:
            return 0.0
        return float(matrix[i, col])

    @classmethod
    def _band_matrix_value(
        cls,
        matrix: np.ndarray,
        i: int,
        j: int,
        band_width: int,
    ) -> float:
        if i < 0 or j < 0 or i >= matrix.shape[0] or i == 0 or j == 0:
            return _NEG_INF
        col = cls._band_col(i, j, band_width)
        if col is None or col >= matrix.shape[1]:
            return _NEG_INF
        return float(matrix[i, col])

    @classmethod
    def _band_trace_value(
        cls,
        matrix: np.ndarray,
        i: int,
        j: int,
        band_width: int,
    ) -> np.uint8:
        if i <= 0 or j <= 0 or i >= matrix.shape[0]:
            return _STOP
        col = cls._band_col(i, j, band_width)
        if col is None or col >= matrix.shape[1]:
            return _STOP
        return np.uint8(matrix[i, col])

    @staticmethod
    def _nearly_equal(left: float, right: float) -> bool:
        return abs(float(left) - float(right)) <= _EPSILON
