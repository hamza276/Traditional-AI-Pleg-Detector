"""Fault-isolated batch processing: manifest -> worker pool -> summary report.

Additive to the single-document CLI/web pipelines: nothing here changes
their default behavior. See :func:`plagiarism_engine.batch.runner.run_batch`
for the main entry point.
"""

from __future__ import annotations

from .checkpoint import append_checkpoint_record, load_checkpoint
from .manifest import ManifestEntry, load_manifest
from .runner import run_batch
from .summary import BatchSummary, DocumentSummary
from .worker import DocOutcome, WorkerConfig, process_entry

__all__ = [
    "BatchSummary",
    "DocOutcome",
    "DocumentSummary",
    "ManifestEntry",
    "WorkerConfig",
    "append_checkpoint_record",
    "load_checkpoint",
    "load_manifest",
    "process_entry",
    "run_batch",
]
