"""Tests for the append-only JSONL batch checkpoint."""

from __future__ import annotations

from pathlib import Path

import pytest

from plagiarism_engine.batch.checkpoint import append_checkpoint_record, load_checkpoint


def test_load_checkpoint_returns_empty_mapping_when_file_absent(tmp_path: Path) -> None:
    assert load_checkpoint(tmp_path / "missing.jsonl") == {}


def test_append_then_load_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    append_checkpoint_record(path, {"entry_id": "doc-1", "status": "succeeded"})
    append_checkpoint_record(path, {"entry_id": "doc-2", "status": "failed"})

    records = load_checkpoint(path)
    assert records == {
        "doc-1": {"entry_id": "doc-1", "status": "succeeded"},
        "doc-2": {"entry_id": "doc-2", "status": "failed"},
    }


def test_later_record_overwrites_earlier_one_for_same_id(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    append_checkpoint_record(path, {"entry_id": "doc-1", "status": "failed", "attempts": 1})
    append_checkpoint_record(path, {"entry_id": "doc-1", "status": "succeeded", "attempts": 2})

    records = load_checkpoint(path)
    assert records["doc-1"]["status"] == "succeeded"
    assert records["doc-1"]["attempts"] == 2


def test_truncated_last_line_is_tolerated(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    append_checkpoint_record(path, {"entry_id": "doc-1", "status": "succeeded"})
    # Simulate a process killed mid-write: append a partial, unterminated JSON line.
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"entry_id": "doc-2", "stat')

    records = load_checkpoint(path)
    assert records == {"doc-1": {"entry_id": "doc-1", "status": "succeeded"}}


def test_corrupt_non_trailing_line_raises(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    path.write_text(
        '{"entry_id": "doc-1", "status": "succeeded"}\n'
        "not valid json\n"
        '{"entry_id": "doc-2", "status": "succeeded"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_checkpoint(path)


def test_record_missing_entry_id_raises(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    path.write_text('{"status": "succeeded"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_checkpoint(path)


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    path.write_text(
        '{"entry_id": "doc-1", "status": "succeeded"}\n\n\n',
        encoding="utf-8",
    )
    assert load_checkpoint(path) == {"doc-1": {"entry_id": "doc-1", "status": "succeeded"}}


def test_append_creates_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "checkpoint.jsonl"
    append_checkpoint_record(path, {"entry_id": "doc-1", "status": "succeeded"})
    assert path.exists()
