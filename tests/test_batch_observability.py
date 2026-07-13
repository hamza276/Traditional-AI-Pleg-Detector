"""Observability wiring for the batch layer: correlation ids, metrics, leak-safety.

The load-error path is exercised without touching the pipeline (fast); one small
real batch run confirms metrics recording and that no document text leaks into
the logs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from prometheus_client import REGISTRY

from plagiarism_engine.batch.manifest import ManifestEntry
from plagiarism_engine.batch.runner import run_batch
from plagiarism_engine.batch.worker import WorkerConfig, process_entry
from plagiarism_engine.observability import CorrelationIdFilter
from plagiarism_engine.settings import StorageSettings

_SECRET_TEXT = "confidential thesis body that must never appear in any batch log line"


def _config(tmp_path: Path, *, batch_id: str = "") -> WorkerConfig:
    return WorkerConfig(
        base_dir=str(tmp_path),
        default_source_paths=(),
        max_document_bytes=10_000_000,
        strictness="standard",
        hybrid=False,
        max_retries=0,
        retry_backoff_seconds=0.01,
        retry_backoff_multiplier=2.0,
        storage_settings=StorageSettings(),
        batch_id=batch_id,
    )


def _counter(status: str) -> float:
    value = REGISTRY.get_sample_value(
        "plagengine_batch_documents_total", {"status": status}
    )
    return value or 0.0


# ---------------------------------------------------------------------------
# WorkerConfig field
# ---------------------------------------------------------------------------


def test_worker_config_batch_id_defaults_empty(tmp_path: Path) -> None:
    config = WorkerConfig(
        base_dir=str(tmp_path),
        default_source_paths=(),
        max_document_bytes=1,
        strictness="standard",
        hybrid=False,
        max_retries=0,
        retry_backoff_seconds=0.0,
        retry_backoff_multiplier=1.0,
        storage_settings=StorageSettings(),
    )
    assert config.batch_id == ""


# ---------------------------------------------------------------------------
# Correlation id + leak-safe logging on the fast load-error path
# ---------------------------------------------------------------------------


def test_process_entry_binds_per_document_correlation_id(tmp_path: Path, caplog) -> None:
    entry = ManifestEntry(
        entry_id="doc-7",
        suspicious_path=None,
        source_paths=None,
        load_error="row malformed",
    )
    caplog.handler.addFilter(CorrelationIdFilter())
    try:
        with caplog.at_level(logging.WARNING, logger="plagiarism_engine.batch.worker"):
            outcome = process_entry(entry, _config(tmp_path, batch_id="batch-XYZ"))
        assert outcome.status == "failed"
        records = [r for r in caplog.records if getattr(r, "event", None) == "batch_entry_failed"]
        assert records
        assert records[-1].correlation_id == "batch-XYZ:doc-7"
    finally:
        caplog.handler.removeFilter(caplog.handler.filters[-1])


# ---------------------------------------------------------------------------
# One real batch run: metrics recorded + logs leak-safe
# ---------------------------------------------------------------------------


def test_run_batch_records_metrics_and_logs_are_leak_safe(tmp_path: Path, caplog) -> None:
    (tmp_path / "source.txt").write_text(_SECRET_TEXT, encoding="utf-8")
    (tmp_path / "susp.txt").write_text(_SECRET_TEXT, encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"id": "doc-1", "suspicious_path": "susp.txt"}]), encoding="utf-8"
    )

    before = _counter("succeeded")
    with caplog.at_level(logging.INFO, logger="plagiarism_engine"):
        summary = run_batch(manifest_path=manifest, default_source_paths=("source.txt",))

    assert summary.total == 1
    assert summary.succeeded == 1
    # Batch success counter advanced for this run.
    assert _counter("succeeded") >= before + 1
    # A batch-complete log line was emitted.
    assert any(getattr(r, "event", None) == "batch_complete" for r in caplog.records)
    # Leak-safety: the document body never reaches the logs.
    assert _SECRET_TEXT not in caplog.text
