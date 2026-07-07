"""Batch summary reporting: counts, verdict-band distribution, throughput."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from .worker import DocOutcome

__all__ = ["BatchSummary", "DocumentSummary", "build_summary"]


@dataclass(frozen=True, slots=True)
class DocumentSummary:
    """One line of the per-document status table in the final report.

    ``ai_text_label``/``ai_text_score`` are ``None`` unless the batch ran
    with ``hybrid=True`` -- they never affect ``verdict_label``.
    """

    entry_id: str
    status: str  # "succeeded" | "failed" | "skipped_resumed"
    attempts: int
    error: str | None
    verdict_label: str | None
    probability: float | None
    ai_text_label: str | None
    ai_text_score: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "status": self.status,
            "attempts": self.attempts,
            "error": self.error,
            "verdict_label": self.verdict_label,
            "probability": self.probability,
            "ai_text_label": self.ai_text_label,
            "ai_text_score": self.ai_text_score,
        }


@dataclass(frozen=True, slots=True)
class BatchSummary:
    """Final report for one batch run.

    ``succeeded``/``failed``/``verdict_band_counts`` cover every manifest
    entry regardless of whether it was freshly processed or skipped via
    resume, so an interrupted-and-resumed run reports identically to an
    uninterrupted one. ``skipped_resumed`` and each ``per_document`` entry's
    status additionally distinguish which entries were not reprocessed.
    """

    total: int
    succeeded: int
    failed: int
    skipped_resumed: int
    verdict_band_counts: dict[str, int]
    wall_time_seconds: float
    docs_per_second: float
    per_document: tuple[DocumentSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "skipped_resumed": self.skipped_resumed,
            "verdict_band_counts": dict(self.verdict_band_counts),
            "wall_time_seconds": self.wall_time_seconds,
            "docs_per_second": self.docs_per_second,
            "per_document": [doc.to_dict() for doc in self.per_document],
        }


def build_summary(
    outcomes: Sequence[DocOutcome],
    *,
    resumed_ids: Sequence[str],
    wall_time_seconds: float,
) -> BatchSummary:
    """Aggregate per-document outcomes (including resumed ones) into a report."""

    resumed = set(resumed_ids)
    succeeded = sum(1 for outcome in outcomes if outcome.status == "succeeded")
    failed = sum(1 for outcome in outcomes if outcome.status == "failed")
    verdict_counts: Counter[str] = Counter(
        outcome.verdict_label
        for outcome in outcomes
        if outcome.status == "succeeded" and outcome.verdict_label is not None
    )
    docs_per_second = (len(outcomes) / wall_time_seconds) if wall_time_seconds > 0 else 0.0

    per_document = tuple(
        DocumentSummary(
            entry_id=outcome.entry_id,
            status="skipped_resumed" if outcome.entry_id in resumed else outcome.status,
            attempts=outcome.attempts,
            error=outcome.error,
            verdict_label=outcome.verdict_label,
            probability=outcome.probability,
            ai_text_label=outcome.ai_text_label,
            ai_text_score=outcome.ai_text_score,
        )
        for outcome in outcomes
    )

    return BatchSummary(
        total=len(outcomes),
        succeeded=succeeded,
        failed=failed,
        skipped_resumed=len(resumed),
        verdict_band_counts=dict(verdict_counts),
        wall_time_seconds=wall_time_seconds,
        docs_per_second=docs_per_second,
        per_document=per_document,
    )
