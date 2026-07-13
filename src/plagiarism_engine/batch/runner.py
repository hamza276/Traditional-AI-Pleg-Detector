"""Batch orchestration: load manifest, dispatch to a worker pool, checkpoint, summarize."""

from __future__ import annotations

from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import logging
import time
from typing import Sequence

from plagiarism_engine.observability.context import bind_correlation_id, new_correlation_id
from plagiarism_engine.observability.metrics import (
    record_batch_documents,
    record_batch_throughput,
)
from plagiarism_engine.settings import BatchSettings, StorageSettings, default_settings
from plagiarism_engine.stage6_ml_fusion import StrictnessLevel

from .checkpoint import append_checkpoint_record, load_checkpoint
from .manifest import ManifestEntry, load_manifest
from .summary import BatchSummary, build_summary
from .worker import DocOutcome, WorkerConfig, process_entry

__all__ = ["run_batch"]

LOGGER = logging.getLogger(__name__)

_WORKER_BACKENDS: dict[str, type[Executor]] = {
    "thread": ThreadPoolExecutor,
    "process": ProcessPoolExecutor,
}


def run_batch(
    *,
    manifest_path: Path,
    base_dir: Path | None = None,
    default_source_paths: Sequence[str] = (),
    strictness: StrictnessLevel = StrictnessLevel.STANDARD,
    hybrid: bool = False,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    batch_settings: BatchSettings | None = None,
    storage_settings: StorageSettings | None = None,
) -> BatchSummary:
    """Run a batch of plagiarism checks described by a manifest file.

    Args:
        manifest_path: Path to a JSON or CSV manifest (see
            :mod:`plagiarism_engine.batch.manifest`).
        base_dir: Directory manifest-relative paths are resolved against.
            Defaults to ``manifest_path``'s parent directory.
        default_source_paths: Shared source corpus applied to any entry
            without its own ``source_paths``.
        strictness: Stage 6 threshold-calibration operating point.
        hybrid: Also run the additive ai-text head for every document
            (never affects the plagiarism verdict).
        checkpoint_path: Optional JSONL checkpoint file for resume/
            idempotency. When omitted, the batch runs once with no
            persisted progress.
        resume: Skip entries already recorded (successfully or not) in
            ``checkpoint_path`` instead of reprocessing them. Ignored when
            ``checkpoint_path`` is ``None``.
        batch_settings: Optional settings override. Defaults to the shared
            ``default_settings.batch`` group.
        storage_settings: Optional settings override for the storage/redis
            backends each worker uses. Defaults to
            ``default_settings.storage``.

    Returns:
        A :class:`~plagiarism_engine.batch.summary.BatchSummary` covering
        every manifest entry, whether freshly processed or skipped via
        resume.

    Raises:
        ValueError: If the manifest cannot be parsed, or
            ``batch_settings.worker_backend`` is not ``"thread"`` or
            ``"process"``.
    """

    resolved_batch_settings = batch_settings or default_settings.batch
    resolved_storage_settings = storage_settings or default_settings.storage
    resolved_base_dir = base_dir or manifest_path.parent

    executor_cls = _WORKER_BACKENDS.get(resolved_batch_settings.worker_backend)
    if executor_cls is None:
        raise ValueError(
            f"unsupported batch.worker_backend: {resolved_batch_settings.worker_backend!r}."
        )

    entries = load_manifest(manifest_path)

    completed: dict[str, dict] = {}
    if checkpoint_path is not None and resume:
        completed = load_checkpoint(checkpoint_path)

    # One correlation id per batch run; each worker derives a per-document trace
    # id from it (``{batch_id}:{entry_id}``) so every log line is traceable back
    # to its batch and document.
    batch_id = new_correlation_id()
    config = WorkerConfig(
        base_dir=str(resolved_base_dir),
        default_source_paths=tuple(default_source_paths),
        max_document_bytes=resolved_batch_settings.max_document_bytes,
        strictness=strictness.value,
        hybrid=hybrid,
        max_retries=resolved_batch_settings.max_retries,
        retry_backoff_seconds=resolved_batch_settings.retry_backoff_seconds,
        retry_backoff_multiplier=resolved_batch_settings.retry_backoff_multiplier,
        storage_settings=resolved_storage_settings,
        batch_id=batch_id,
    )

    pending: list[ManifestEntry] = []
    outcomes: list[DocOutcome] = []
    resumed_ids: list[str] = []
    for entry in entries:
        record = completed.get(entry.entry_id)
        if record is not None:
            outcomes.append(DocOutcome.from_dict(record))
            resumed_ids.append(entry.entry_id)
        else:
            pending.append(entry)

    flush_every = max(1, resolved_batch_settings.checkpoint_flush_every)
    with bind_correlation_id(batch_id):
        LOGGER.info(
            "batch run started",
            extra={
                "event": "batch_started",
                "batch_id": batch_id,
                "total_entries": len(entries),
                "pending": len(pending),
                "resumed": len(resumed_ids),
                "worker_backend": resolved_batch_settings.worker_backend,
                "worker_count": resolved_batch_settings.worker_count,
            },
        )
        start_time = time.perf_counter()
        fresh_outcomes: list[DocOutcome] = []
        if pending:
            checkpoint_buffer: list[dict] = []
            with executor_cls(max_workers=resolved_batch_settings.worker_count) as executor:
                futures = [executor.submit(process_entry, entry, config) for entry in pending]
                for future in as_completed(futures):
                    outcome = future.result()
                    outcomes.append(outcome)
                    fresh_outcomes.append(outcome)
                    if checkpoint_path is not None:
                        checkpoint_buffer.append(outcome.to_dict())
                        if len(checkpoint_buffer) >= flush_every:
                            for record in checkpoint_buffer:
                                append_checkpoint_record(checkpoint_path, record)
                            checkpoint_buffer.clear()
            if checkpoint_path is not None and checkpoint_buffer:
                for record in checkpoint_buffer:
                    append_checkpoint_record(checkpoint_path, record)
        wall_time_seconds = time.perf_counter() - start_time

        summary = build_summary(
            outcomes,
            resumed_ids=resumed_ids,
            wall_time_seconds=wall_time_seconds,
        )

        # Metrics reflect only work done in THIS run (resumed entries were not
        # reprocessed), and are recorded in the parent process so they are
        # captured regardless of the thread/process worker backend.
        succeeded_fresh = sum(1 for outcome in fresh_outcomes if outcome.status == "succeeded")
        failed_fresh = sum(1 for outcome in fresh_outcomes if outcome.status == "failed")
        record_batch_documents(succeeded=succeeded_fresh, failed=failed_fresh)
        record_batch_throughput(summary.docs_per_second)
        LOGGER.info(
            "batch run complete",
            extra={
                "event": "batch_complete",
                "batch_id": batch_id,
                "total": summary.total,
                "succeeded": summary.succeeded,
                "failed": summary.failed,
                "skipped_resumed": summary.skipped_resumed,
                "docs_per_second": round(summary.docs_per_second, 4),
            },
        )
        return summary
