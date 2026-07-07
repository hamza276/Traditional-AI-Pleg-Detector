"""Tests for batch manifest parsing (JSON and CSV)."""

from __future__ import annotations

from pathlib import Path

import pytest

from plagiarism_engine.batch.manifest import ManifestEntry, load_manifest


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# JSON manifests
# ---------------------------------------------------------------------------


def test_json_flat_list_manifest(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "manifest.json",
        """
        [
          {"id": "doc-1", "suspicious_path": "a.txt", "source_paths": ["s1.txt"]},
          {"id": "doc-2", "suspicious_path": "b.txt"}
        ]
        """,
    )
    entries = load_manifest(manifest)
    assert entries == (
        ManifestEntry(entry_id="doc-1", suspicious_path="a.txt", source_paths=("s1.txt",)),
        ManifestEntry(entry_id="doc-2", suspicious_path="b.txt", source_paths=None),
    )


def test_json_object_with_entries_key(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "manifest.json",
        """
        {"entries": [{"id": "doc-1", "suspicious_path": "a.txt"}]}
        """,
    )
    entries = load_manifest(manifest)
    assert len(entries) == 1
    assert entries[0].entry_id == "doc-1"


def test_json_missing_id_generates_stable_fallback(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "manifest.json",
        """
        [{"suspicious_path": "a.txt"}, {"suspicious_path": "b.txt"}]
        """,
    )
    entries = load_manifest(manifest)
    assert entries[0].entry_id == "entry-000000"
    assert entries[1].entry_id == "entry-000001"


def test_json_entry_missing_suspicious_path_is_isolated_not_fatal(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "manifest.json",
        """
        [
          {"id": "good", "suspicious_path": "a.txt"},
          {"id": "bad-row"}
        ]
        """,
    )
    entries = load_manifest(manifest)
    assert len(entries) == 2
    good, bad = entries
    assert good.load_error is None
    assert bad.entry_id == "bad-row"
    assert bad.load_error is not None
    assert "suspicious_path" in bad.load_error


def test_json_duplicate_id_is_isolated_not_fatal(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "manifest.json",
        """
        [
          {"id": "dup", "suspicious_path": "a.txt"},
          {"id": "dup", "suspicious_path": "b.txt"}
        ]
        """,
    )
    entries = load_manifest(manifest)
    assert len(entries) == 2
    first, second = entries
    assert first.load_error is None
    assert first.entry_id == "dup"
    assert second.load_error is not None
    assert "duplicate" in second.load_error
    assert second.entry_id != "dup"  # renamed so it doesn't collide in the checkpoint


def test_json_entry_not_an_object_is_isolated_not_fatal(tmp_path: Path) -> None:
    manifest = _write(tmp_path, "manifest.json", '["not-an-object"]')
    entries = load_manifest(manifest)
    assert len(entries) == 1
    assert entries[0].load_error is not None


def test_json_invalid_source_paths_is_isolated_not_fatal(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "manifest.json",
        """
        [{"id": "doc-1", "suspicious_path": "a.txt", "source_paths": "not-a-list"}]
        """,
    )
    entries = load_manifest(manifest)
    assert entries[0].load_error is not None
    assert entries[0].source_paths is None


@pytest.mark.parametrize(
    "content",
    [
        "not valid json {{{",
        "42",
        '{"no_entries_key": []}',
    ],
)
def test_json_structurally_invalid_manifest_raises(tmp_path: Path, content: str) -> None:
    manifest = _write(tmp_path, "manifest.json", content)
    with pytest.raises(ValueError):
        load_manifest(manifest)


# ---------------------------------------------------------------------------
# CSV manifests
# ---------------------------------------------------------------------------


def test_csv_manifest_basic(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "manifest.csv",
        "id,suspicious_path,source_paths\n"
        "doc-1,a.txt,s1.txt;s2.txt\n"
        "doc-2,b.txt,\n",
    )
    entries = load_manifest(manifest)
    assert entries == (
        ManifestEntry(entry_id="doc-1", suspicious_path="a.txt", source_paths=("s1.txt", "s2.txt")),
        ManifestEntry(entry_id="doc-2", suspicious_path="b.txt", source_paths=None),
    )


def test_csv_missing_suspicious_path_is_isolated_not_fatal(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "manifest.csv",
        "id,suspicious_path\ndoc-1,\n",
    )
    entries = load_manifest(manifest)
    assert len(entries) == 1
    assert entries[0].load_error is not None


def test_csv_missing_required_column_raises(tmp_path: Path) -> None:
    manifest = _write(tmp_path, "manifest.csv", "id,other_column\ndoc-1,x\n")
    with pytest.raises(ValueError):
        load_manifest(manifest)


def test_csv_duplicate_id_is_isolated_not_fatal(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path,
        "manifest.csv",
        "id,suspicious_path\ndup,a.txt\ndup,b.txt\n",
    )
    entries = load_manifest(manifest)
    assert entries[0].load_error is None
    assert entries[1].load_error is not None


# ---------------------------------------------------------------------------
# File-level errors
# ---------------------------------------------------------------------------


def test_missing_manifest_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_manifest(tmp_path / "does_not_exist.json")


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    manifest = _write(tmp_path, "manifest.txt", "[]")
    with pytest.raises(ValueError):
        load_manifest(manifest)
