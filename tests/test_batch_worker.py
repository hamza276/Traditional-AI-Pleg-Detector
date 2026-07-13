"""Tests for per-document batch worker: isolation, retry/backoff, real execution."""

from __future__ import annotations

from pathlib import Path

import pytest

from plagiarism_engine.batch import worker
from plagiarism_engine.batch.manifest import ManifestEntry
from plagiarism_engine.batch.worker import DocOutcome, WorkerConfig, process_entry
from plagiarism_engine.settings import StorageSettings


def _config(
    tmp_path: Path,
    *,
    max_document_bytes: int = 10_000_000,
    hybrid: bool = False,
    max_retries: int = 2,
    default_source_paths: tuple[str, ...] = (),
) -> WorkerConfig:
    return WorkerConfig(
        base_dir=str(tmp_path),
        default_source_paths=default_source_paths,
        max_document_bytes=max_document_bytes,
        strictness="standard",
        hybrid=hybrid,
        max_retries=max_retries,
        retry_backoff_seconds=0.01,
        retry_backoff_multiplier=2.0,
        storage_settings=StorageSettings(),
    )


# ---------------------------------------------------------------------------
# DocOutcome round-trip
# ---------------------------------------------------------------------------


def test_doc_outcome_to_dict_from_dict_round_trip() -> None:
    outcome = DocOutcome(
        entry_id="doc-1",
        status="succeeded",
        attempts=1,
        error=None,
        document_id="doc-abc",
        source_document_id="src-abc",
        verdict_label="clear",
        probability=0.1,
        should_review=False,
        ai_text_label=None,
        ai_text_score=None,
    )
    restored = DocOutcome.from_dict(outcome.to_dict())
    assert restored == outcome


# ---------------------------------------------------------------------------
# Failure isolation -- never touches the pipeline
# ---------------------------------------------------------------------------


def test_manifest_load_error_is_isolated_with_zero_attempts(tmp_path: Path) -> None:
    entry = ManifestEntry(
        entry_id="bad-row",
        suspicious_path=None,
        source_paths=None,
        load_error="manifest entry is missing a non-empty 'suspicious_path'.",
    )
    outcome = process_entry(entry, _config(tmp_path))
    assert outcome.status == "failed"
    assert outcome.attempts == 0
    assert outcome.error == entry.load_error


def test_missing_suspicious_file_is_isolated(tmp_path: Path) -> None:
    (tmp_path / "source.txt").write_text("hello", encoding="utf-8")
    entry = ManifestEntry(
        entry_id="doc-1",
        suspicious_path="does_not_exist.txt",
        source_paths=("source.txt",),
    )
    outcome = process_entry(entry, _config(tmp_path))
    assert outcome.status == "failed"
    assert "not found" in outcome.error


def test_oversized_suspicious_file_is_isolated(tmp_path: Path) -> None:
    (tmp_path / "susp.txt").write_text("x" * 100, encoding="utf-8")
    (tmp_path / "source.txt").write_text("hello", encoding="utf-8")
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=("source.txt",))
    outcome = process_entry(entry, _config(tmp_path, max_document_bytes=10))
    assert outcome.status == "failed"
    assert "exceeding" in outcome.error


def test_bad_encoding_suspicious_file_is_isolated(tmp_path: Path) -> None:
    (tmp_path / "susp.txt").write_bytes(b"\xff\xfe\x00bad")
    (tmp_path / "source.txt").write_text("hello", encoding="utf-8")
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=("source.txt",))
    outcome = process_entry(entry, _config(tmp_path))
    assert outcome.status == "failed"
    assert "UTF-8" in outcome.error


def test_missing_source_file_is_isolated(tmp_path: Path) -> None:
    (tmp_path / "susp.txt").write_text("hello", encoding="utf-8")
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=("missing_source.txt",))
    outcome = process_entry(entry, _config(tmp_path))
    assert outcome.status == "failed"
    assert "not found" in outcome.error


def test_no_source_documents_configured_is_isolated(tmp_path: Path) -> None:
    (tmp_path / "susp.txt").write_text("hello", encoding="utf-8")
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=None)
    outcome = process_entry(entry, _config(tmp_path, default_source_paths=()))
    assert outcome.status == "failed"
    assert "no source documents" in outcome.error


def test_entry_source_paths_are_usable_with_no_default_corpus_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entry's own source_paths must be usable even with no default corpus."""

    (tmp_path / "susp.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "own_source.txt").write_text("hello world", encoding="utf-8")
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=("own_source.txt",))

    monkeypatch.setattr(worker, "_get_worker_pipeline", lambda config: object())
    monkeypatch.setattr(
        worker,
        "_run_pipeline_for_entry",
        lambda **kwargs: {
            "document_id": "doc-x",
            "source_document_id": "src-x",
            "verdict_label": "clear",
            "probability": 0.1,
            "should_review": False,
        },
    )

    # No default_source_paths configured -- must not matter since the entry has its own.
    outcome = process_entry(entry, _config(tmp_path, default_source_paths=()))

    assert outcome.status == "succeeded"


# ---------------------------------------------------------------------------
# Retry/backoff (pipeline execution stubbed out for speed and determinism)
# ---------------------------------------------------------------------------


def test_is_transient_error_classifies_connection_and_timeout_errors() -> None:
    assert worker._is_transient_error(ConnectionError("boom")) is True
    assert worker._is_transient_error(TimeoutError("boom")) is True
    assert worker._is_transient_error(ValueError("bad input")) is False
    assert worker._is_transient_error(FileNotFoundError("missing")) is False


def test_is_transient_error_classifies_redis_exceptions() -> None:
    import redis.exceptions as redis_exceptions

    assert worker._is_transient_error(redis_exceptions.ConnectionError("boom")) is True
    assert worker._is_transient_error(redis_exceptions.TimeoutError("boom")) is True
    assert worker._is_transient_error(redis_exceptions.ResponseError("bad command")) is False


def test_process_entry_retries_transient_errors_then_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "susp.txt").write_text("hello world", encoding="utf-8")
    (tmp_path / "source.txt").write_text("hello world", encoding="utf-8")
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=("source.txt",))

    calls = {"count": 0}

    def flaky_run_pipeline(**kwargs: object) -> dict[str, object]:
        calls["count"] += 1
        if calls["count"] < 3:
            raise ConnectionError("simulated transient hiccup")
        return {
            "document_id": "doc-x",
            "source_document_id": "src-x",
            "verdict_label": "clear",
            "probability": 0.1,
            "should_review": False,
        }

    sleeps: list[float] = []
    monkeypatch.setattr(worker, "_get_worker_pipeline", lambda config: object())
    monkeypatch.setattr(worker, "_run_pipeline_for_entry", lambda **kwargs: flaky_run_pipeline(**kwargs))
    monkeypatch.setattr(worker, "_SLEEP", lambda delay: sleeps.append(delay))

    outcome = process_entry(entry, _config(tmp_path, max_retries=3))

    assert outcome.status == "succeeded"
    assert outcome.attempts == 3
    assert outcome.verdict_label == "clear"
    assert sleeps == pytest.approx([0.01, 0.02])


def test_process_entry_gives_up_after_exhausting_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "susp.txt").write_text("hello world", encoding="utf-8")
    (tmp_path / "source.txt").write_text("hello world", encoding="utf-8")
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=("source.txt",))

    def always_transient(**kwargs: object) -> dict[str, object]:
        raise TimeoutError("simulated persistent transient failure")

    sleeps: list[float] = []
    monkeypatch.setattr(worker, "_get_worker_pipeline", lambda config: object())
    monkeypatch.setattr(worker, "_run_pipeline_for_entry", lambda **kwargs: always_transient(**kwargs))
    monkeypatch.setattr(worker, "_SLEEP", lambda delay: sleeps.append(delay))

    outcome = process_entry(entry, _config(tmp_path, max_retries=2))

    assert outcome.status == "failed"
    assert outcome.attempts == 3  # 1 initial try + 2 retries
    assert "TimeoutError" in outcome.error
    assert sleeps == pytest.approx([0.01, 0.02])


def test_process_entry_does_not_retry_non_transient_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "susp.txt").write_text("hello world", encoding="utf-8")
    (tmp_path / "source.txt").write_text("hello world", encoding="utf-8")
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=("source.txt",))

    calls = {"count": 0}

    def always_value_error(**kwargs: object) -> dict[str, object]:
        calls["count"] += 1
        raise ValueError("permanently malformed")

    sleeps: list[float] = []
    monkeypatch.setattr(worker, "_get_worker_pipeline", lambda config: object())
    monkeypatch.setattr(worker, "_run_pipeline_for_entry", lambda **kwargs: always_value_error(**kwargs))
    monkeypatch.setattr(worker, "_SLEEP", lambda delay: sleeps.append(delay))

    outcome = process_entry(entry, _config(tmp_path, max_retries=3))

    assert outcome.status == "failed"
    assert outcome.attempts == 1
    assert calls["count"] == 1
    assert sleeps == []


# ---------------------------------------------------------------------------
# Real end-to-end execution (pays the one-time heavy-dependency import cost)
# ---------------------------------------------------------------------------


def test_process_entry_succeeds_with_real_pipeline(tmp_path: Path) -> None:
    (tmp_path / "susp.txt").write_text(
        "A quick brown fox jumped over a lazy dog by the riverbank.",
        encoding="utf-8",
    )
    (tmp_path / "source.txt").write_text(
        "The quick brown fox jumps over the lazy dog near the riverbank.",
        encoding="utf-8",
    )
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=("source.txt",))

    outcome = process_entry(entry, _config(tmp_path))

    assert outcome.status == "succeeded"
    assert outcome.attempts == 1
    assert outcome.error is None
    assert outcome.verdict_label is not None
    assert outcome.probability is not None
    assert outcome.ai_text_label is None  # hybrid not requested


def test_process_entry_hybrid_populates_ai_text_fields(tmp_path: Path) -> None:
    (tmp_path / "susp.txt").write_text(
        "A quick brown fox jumped over a lazy dog by the riverbank.",
        encoding="utf-8",
    )
    (tmp_path / "source.txt").write_text(
        "The quick brown fox jumps over the lazy dog near the riverbank.",
        encoding="utf-8",
    )
    entry = ManifestEntry(entry_id="doc-1", suspicious_path="susp.txt", source_paths=("source.txt",))

    outcome = process_entry(entry, _config(tmp_path, hybrid=True))

    assert outcome.status == "succeeded"
    assert outcome.ai_text_score is not None
    assert 0.0 <= outcome.ai_text_score <= 1.0


def test_worker_pipeline_is_cached_per_thread_and_indexes_default_corpus_once(
    tmp_path: Path,
) -> None:
    """Two entries sharing a default corpus must not re-index it from scratch."""

    (tmp_path / "source.txt").write_text(
        "The quick brown fox jumps over the lazy dog near the riverbank.",
        encoding="utf-8",
    )
    (tmp_path / "susp1.txt").write_text("Completely unrelated text about astronomy.", encoding="utf-8")
    (tmp_path / "susp2.txt").write_text("Another unrelated text about cooking recipes.", encoding="utf-8")

    config = _config(tmp_path, default_source_paths=("source.txt",))
    # Reset any pipeline cached by an earlier test on this same worker thread.
    if hasattr(worker._thread_local, "pipeline"):
        del worker._thread_local.pipeline

    entry1 = ManifestEntry(entry_id="doc-1", suspicious_path="susp1.txt", source_paths=None)
    entry2 = ManifestEntry(entry_id="doc-2", suspicious_path="susp2.txt", source_paths=None)

    outcome1 = process_entry(entry1, config)
    pipeline_after_first = worker._thread_local.pipeline
    outcome2 = process_entry(entry2, config)
    pipeline_after_second = worker._thread_local.pipeline

    assert outcome1.status == "succeeded"
    assert outcome2.status == "succeeded"
    assert pipeline_after_first is pipeline_after_second  # same cached instance, not rebuilt

    del worker._thread_local.pipeline
