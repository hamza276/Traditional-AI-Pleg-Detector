"""End-to-end batch runner tests: isolation, resume/idempotency, summary counts.

Uses the real Stage 1-4 pipeline (small fixed texts) since that is what
``run_batch`` actually drives; only the retry/backoff mechanics are unit
tested in isolation in ``test_batch_worker.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from plagiarism_engine.batch import runner
from plagiarism_engine.batch.checkpoint import load_checkpoint
from plagiarism_engine.batch.runner import run_batch
from plagiarism_engine.settings import BatchSettings

_SOURCE_TEXT = (
    "The quick brown fox jumps over the lazy dog near the riverbank while "
    "researchers document unusual animal behavior patterns in detail."
)
_PARAPHRASE_TEXT = (
    "A quick brown fox jumped over a lazy dog by the riverbank as "
    "researchers documented unusual animal behavior patterns."
)
_UNRELATED_TEXT = "Completely unrelated text about quantum computing and superconducting qubits."


def _write_json_manifest(path: Path, entries: list[dict]) -> Path:
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def _seed_common_fixtures(tmp_path: Path) -> None:
    (tmp_path / "source.txt").write_text(_SOURCE_TEXT, encoding="utf-8")
    (tmp_path / "susp1.txt").write_text(_PARAPHRASE_TEXT, encoding="utf-8")
    (tmp_path / "susp2.txt").write_text(_UNRELATED_TEXT, encoding="utf-8")


# ---------------------------------------------------------------------------
# Fault isolation + summary correctness
# ---------------------------------------------------------------------------


def test_mixed_manifest_isolates_bad_doc_and_completes(tmp_path: Path) -> None:
    _seed_common_fixtures(tmp_path)
    manifest = _write_json_manifest(
        tmp_path / "manifest.json",
        [
            {"id": "doc-good", "suspicious_path": "susp1.txt"},
            {"id": "doc-unrelated", "suspicious_path": "susp2.txt"},
            {"id": "doc-missing", "suspicious_path": "does_not_exist.txt"},
        ],
    )

    summary = run_batch(
        manifest_path=manifest,
        default_source_paths=("source.txt",),
    )

    assert summary.total == 3
    assert summary.succeeded == 2
    assert summary.failed == 1
    assert summary.skipped_resumed == 0
    assert sum(summary.verdict_band_counts.values()) == 2

    statuses = {doc.entry_id: doc.status for doc in summary.per_document}
    assert statuses["doc-good"] == "succeeded"
    assert statuses["doc-unrelated"] == "succeeded"
    assert statuses["doc-missing"] == "failed"

    missing_doc = next(doc for doc in summary.per_document if doc.entry_id == "doc-missing")
    assert "not found" in missing_doc.error


def test_malformed_manifest_row_is_isolated_alongside_file_errors(tmp_path: Path) -> None:
    _seed_common_fixtures(tmp_path)
    manifest = _write_json_manifest(
        tmp_path / "manifest.json",
        [
            {"id": "doc-good", "suspicious_path": "susp1.txt"},
            {"id": "doc-malformed-row"},  # missing suspicious_path entirely
        ],
    )

    summary = run_batch(manifest_path=manifest, default_source_paths=("source.txt",))

    assert summary.total == 2
    assert summary.succeeded == 1
    assert summary.failed == 1
    malformed = next(doc for doc in summary.per_document if doc.entry_id == "doc-malformed-row")
    assert malformed.status == "failed"
    assert malformed.attempts == 0  # never touched the filesystem/pipeline


def test_hybrid_flag_populates_ai_text_fields_in_summary(tmp_path: Path) -> None:
    _seed_common_fixtures(tmp_path)
    manifest = _write_json_manifest(
        tmp_path / "manifest.json",
        [{"id": "doc-good", "suspicious_path": "susp1.txt"}],
    )

    summary = run_batch(manifest_path=manifest, default_source_paths=("source.txt",), hybrid=True)

    doc = summary.per_document[0]
    assert doc.status == "succeeded"
    assert doc.ai_text_score is not None
    assert 0.0 <= doc.ai_text_score <= 1.0


def test_non_hybrid_batch_leaves_ai_text_fields_none(tmp_path: Path) -> None:
    _seed_common_fixtures(tmp_path)
    manifest = _write_json_manifest(
        tmp_path / "manifest.json",
        [{"id": "doc-good", "suspicious_path": "susp1.txt"}],
    )

    summary = run_batch(manifest_path=manifest, default_source_paths=("source.txt",), hybrid=False)

    doc = summary.per_document[0]
    assert doc.ai_text_label is None
    assert doc.ai_text_score is None


def test_empty_manifest_produces_zero_summary(tmp_path: Path) -> None:
    manifest = _write_json_manifest(tmp_path / "manifest.json", [])
    summary = run_batch(manifest_path=manifest)
    assert summary.total == 0
    assert summary.succeeded == 0
    assert summary.failed == 0


def test_unsupported_worker_backend_raises(tmp_path: Path) -> None:
    _seed_common_fixtures(tmp_path)
    manifest = _write_json_manifest(
        tmp_path / "manifest.json",
        [{"id": "doc-good", "suspicious_path": "susp1.txt"}],
    )
    with pytest.raises(ValueError):
        run_batch(
            manifest_path=manifest,
            default_source_paths=("source.txt",),
            batch_settings=BatchSettings(worker_backend="not-a-real-backend"),
        )


# ---------------------------------------------------------------------------
# Resume / idempotency: the core Part A guarantee
# ---------------------------------------------------------------------------


def test_resume_skips_completed_entries_and_matches_uninterrupted_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate an interrupted batch, resume it, and prove equivalence.

    Completed entries (successes AND failures) from a first, partial run
    must not be reprocessed, and the final merged summary must be
    identical (aggregate-wise) to running the full manifest uninterrupted.
    """

    _seed_common_fixtures(tmp_path)
    full_entries = [
        {"id": "doc-1", "suspicious_path": "susp1.txt"},
        {"id": "doc-2", "suspicious_path": "susp2.txt"},
        {"id": "doc-3", "suspicious_path": "does_not_exist.txt"},
    ]
    manifest_full = _write_json_manifest(tmp_path / "manifest_full.json", full_entries)

    # Uninterrupted baseline run (its own, separate checkpoint).
    baseline_checkpoint = tmp_path / "baseline.jsonl"
    baseline_summary = run_batch(
        manifest_path=manifest_full,
        default_source_paths=("source.txt",),
        checkpoint_path=baseline_checkpoint,
    )

    # Simulate a batch killed after completing only the first two entries.
    manifest_partial = _write_json_manifest(tmp_path / "manifest_partial.json", full_entries[:2])
    interrupted_checkpoint = tmp_path / "interrupted.jsonl"
    run_batch(
        manifest_path=manifest_partial,
        default_source_paths=("source.txt",),
        checkpoint_path=interrupted_checkpoint,
    )
    assert set(load_checkpoint(interrupted_checkpoint)) == {"doc-1", "doc-2"}

    # Resume with the FULL manifest: doc-1/doc-2 must be skipped; only doc-3 processed.
    processed_entry_ids: list[str] = []
    original_process_entry = runner.process_entry

    def _spy(entry, config):
        processed_entry_ids.append(entry.entry_id)
        return original_process_entry(entry, config)

    monkeypatch.setattr(runner, "process_entry", _spy)

    resumed_summary = run_batch(
        manifest_path=manifest_full,
        default_source_paths=("source.txt",),
        checkpoint_path=interrupted_checkpoint,
        resume=True,
    )

    assert processed_entry_ids == ["doc-3"]  # doc-1/doc-2 were never reprocessed
    assert resumed_summary.skipped_resumed == 2

    assert resumed_summary.total == baseline_summary.total
    assert resumed_summary.succeeded == baseline_summary.succeeded
    assert resumed_summary.failed == baseline_summary.failed
    assert resumed_summary.verdict_band_counts == baseline_summary.verdict_band_counts

    baseline_by_id = {doc.entry_id: doc for doc in baseline_summary.per_document}
    for doc in resumed_summary.per_document:
        baseline_doc = baseline_by_id[doc.entry_id]
        assert doc.verdict_label == baseline_doc.verdict_label
        assert doc.probability == baseline_doc.probability
        assert doc.error == baseline_doc.error


def test_resume_without_checkpoint_path_processes_everything(tmp_path: Path) -> None:
    _seed_common_fixtures(tmp_path)
    manifest = _write_json_manifest(
        tmp_path / "manifest.json",
        [{"id": "doc-1", "suspicious_path": "susp1.txt"}],
    )
    # resume=True with no checkpoint_path must not error and must not skip anything.
    summary = run_batch(
        manifest_path=manifest,
        default_source_paths=("source.txt",),
        resume=True,
        checkpoint_path=None,
    )
    assert summary.total == 1
    assert summary.skipped_resumed == 0


def test_checkpoint_persists_every_record_regardless_of_flush_batching(tmp_path: Path) -> None:
    _seed_common_fixtures(tmp_path)
    manifest = _write_json_manifest(
        tmp_path / "manifest.json",
        [
            {"id": "doc-1", "suspicious_path": "susp1.txt"},
            {"id": "doc-2", "suspicious_path": "susp2.txt"},
            {"id": "doc-3", "suspicious_path": "does_not_exist.txt"},
        ],
    )
    checkpoint_path = tmp_path / "checkpoint.jsonl"

    summary = run_batch(
        manifest_path=manifest,
        default_source_paths=("source.txt",),
        checkpoint_path=checkpoint_path,
        batch_settings=BatchSettings(checkpoint_flush_every=100),  # larger than the manifest
    )

    records = load_checkpoint(checkpoint_path)
    assert set(records) == {"doc-1", "doc-2", "doc-3"}
    assert records["doc-3"]["status"] == "failed"
    assert summary.total == 3


# ---------------------------------------------------------------------------
# ProcessPoolExecutor backend smoke test
# ---------------------------------------------------------------------------


def test_process_worker_backend_runs_successfully(tmp_path: Path) -> None:
    _seed_common_fixtures(tmp_path)
    manifest = _write_json_manifest(
        tmp_path / "manifest.json",
        [{"id": "doc-1", "suspicious_path": "susp1.txt"}],
    )

    summary = run_batch(
        manifest_path=manifest,
        default_source_paths=("source.txt",),
        batch_settings=BatchSettings(worker_backend="process", worker_count=1),
    )

    assert summary.total == 1
    assert summary.succeeded == 1
