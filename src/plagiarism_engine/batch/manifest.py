"""Batch manifest parsing (JSON or CSV).

A manifest lists suspicious documents to check, each optionally paired with
its own source documents. Entries lacking their own ``source_paths`` fall
back to the runner's shared ``default_source_paths`` (the "source corpus" to
check every such document against).

Loading is lenient at the per-entry level: a malformed *row* (missing
required field, duplicate id) is recorded on that entry as ``load_error``
rather than aborting the whole manifest, so a single bad row is isolated by
the batch runner exactly like a bad document -- the rest of the manifest
still loads and processes normally. Only a structurally invalid manifest
*file* (unparseable JSON/CSV, wrong top-level shape) raises, since there is
nothing usable to fall back to in that case.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

__all__ = ["ManifestEntry", "load_manifest"]


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """One manifest row: a suspicious document plus optional source override."""

    entry_id: str
    suspicious_path: str | None
    source_paths: tuple[str, ...] | None
    load_error: str | None = None


def load_manifest(path: Path) -> tuple[ManifestEntry, ...]:
    """Parse a batch manifest file (``.json`` or ``.csv``).

    Raises:
        ValueError: If the file extension is unsupported, the file cannot be
            read, or the top-level structure is invalid (not a list/object
            with an ``entries`` list for JSON; missing the required
            ``suspicious_path`` column for CSV).
    """

    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path.")
    if not path.exists() or not path.is_file():
        raise ValueError(f"manifest file not found: {path.name!r}.")

    suffix = path.suffix.casefold()
    if suffix == ".json":
        return _load_json_manifest(path)
    if suffix == ".csv":
        return _load_csv_manifest(path)
    raise ValueError(
        f"unsupported manifest extension {path.suffix!r}; use '.json' or '.csv'."
    )


def _load_json_manifest(path: Path) -> tuple[ManifestEntry, ...]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"could not read manifest file: {type(exc).__name__}.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"manifest file is not valid JSON: {exc.msg} (line {exc.lineno}).") from exc

    if isinstance(raw, list):
        entries_raw: Sequence[object] = raw
    elif isinstance(raw, Mapping):
        candidate = raw.get("entries")
        if not isinstance(candidate, list):
            raise ValueError("JSON manifest object must have an 'entries' list.")
        entries_raw = candidate
    else:
        raise ValueError("JSON manifest must be a list of entries or an object with an 'entries' list.")

    entries: list[ManifestEntry] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(entries_raw):
        if not isinstance(item, Mapping):
            entries.append(
                ManifestEntry(
                    entry_id=f"entry-{index:06d}",
                    suspicious_path=None,
                    source_paths=None,
                    load_error=f"manifest entry #{index} must be a JSON object.",
                )
            )
            continue

        raw_id = item.get("id")
        entry_id = str(raw_id).strip() if isinstance(raw_id, (str, int)) else ""
        if not entry_id:
            entry_id = f"entry-{index:06d}"

        suspicious_path = item.get("suspicious_path")
        load_error = None
        if not isinstance(suspicious_path, str) or not suspicious_path.strip():
            suspicious_path = None
            load_error = "manifest entry is missing a non-empty 'suspicious_path'."

        source_paths: tuple[str, ...] | None = None
        raw_sources = item.get("source_paths")
        if raw_sources is not None:
            if not isinstance(raw_sources, list) or not all(
                isinstance(p, str) and p.strip() for p in raw_sources
            ):
                load_error = load_error or "manifest entry has an invalid 'source_paths' list."
            else:
                source_paths = tuple(raw_sources)

        if entry_id in seen_ids:
            load_error = f"duplicate manifest entry id: {entry_id!r}."
            entry_id = f"{entry_id}#{index}"
        seen_ids.add(entry_id)

        entries.append(
            ManifestEntry(
                entry_id=entry_id,
                suspicious_path=suspicious_path,
                source_paths=source_paths,
                load_error=load_error,
            )
        )
    return tuple(entries)


def _load_csv_manifest(path: Path) -> tuple[ManifestEntry, ...]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "suspicious_path" not in reader.fieldnames:
                raise ValueError("CSV manifest must have a 'suspicious_path' column.")
            rows = list(reader)
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"could not read manifest file: {type(exc).__name__}.") from exc
    except csv.Error as exc:
        raise ValueError(f"manifest file is not valid CSV: {exc}.") from exc

    entries: list[ManifestEntry] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(rows):
        entry_id = (row.get("id") or "").strip() or f"entry-{index:06d}"
        suspicious_path = (row.get("suspicious_path") or "").strip() or None
        source_paths_cell = (row.get("source_paths") or "").strip()
        source_paths = (
            tuple(p.strip() for p in source_paths_cell.split(";") if p.strip())
            if source_paths_cell
            else None
        )

        load_error = None
        if suspicious_path is None:
            load_error = "manifest row is missing a non-empty 'suspicious_path'."
        if entry_id in seen_ids:
            load_error = f"duplicate manifest entry id: {entry_id!r}."
            entry_id = f"{entry_id}#{index}"
        seen_ids.add(entry_id)

        entries.append(
            ManifestEntry(
                entry_id=entry_id,
                suspicious_path=suspicious_path,
                source_paths=source_paths,
                load_error=load_error,
            )
        )
    return tuple(entries)
