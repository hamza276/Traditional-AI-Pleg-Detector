"""Append-only JSONL checkpoint for batch resume/idempotency.

One JSON line per completed manifest entry. Appends are flushed and
``fsync``'d immediately so a killed/interrupted process loses at most the
one record in flight, never previously-completed ones -- the trailing
partial line (if any) is simply dropped on the next load.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping

__all__ = ["append_checkpoint_record", "load_checkpoint"]


def load_checkpoint(path: Path) -> dict[str, dict]:
    """Load completed entry records from a checkpoint file.

    Tolerates a truncated final line (as if the process were killed
    mid-write): every fully-written JSON line is kept; an unparsable last
    line is silently dropped since it never represented a completed record.
    A later record for the same ``entry_id`` overwrites an earlier one (a
    resumed run's retry of a previously-failed entry is intentionally
    allowed to update its outcome). Returns an empty mapping if the file
    does not exist yet.

    Raises:
        ValueError: If a non-trailing line is present but not valid JSON, or
            a record is missing its ``entry_id`` -- this indicates real
            corruption rather than a merely-interrupted write.
    """

    if not path.exists():
        return {}

    records: dict[str, dict] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    last_index = len(lines) - 1
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == last_index:
                continue  # truncated last line from an interrupted write
            raise ValueError(f"checkpoint file is corrupt at line {index + 1}.") from exc
        if not isinstance(record, Mapping) or "entry_id" not in record:
            raise ValueError(f"checkpoint file has an invalid record at line {index + 1}.")
        records[str(record["entry_id"])] = dict(record)
    return records


def append_checkpoint_record(path: Path, record: Mapping[str, object]) -> None:
    """Append one JSON-encoded record as a new line, flushing to disk immediately."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), sort_keys=True))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
