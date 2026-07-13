"""Tests for the `plagiarism-engine batch` CLI subcommand.

Most tests call ``cli.main()`` directly (fast, in-process) since the
underlying ``run_batch`` behavior is already covered end-to-end in
``test_batch_runner.py``; one subprocess-based test proves the real
``python -m plagiarism_engine.cli batch`` entry point dispatches correctly,
matching the convention used for the single-document CLI.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from plagiarism_engine import cli

_SOURCE_TEXT = (
    "The quick brown fox jumps over the lazy dog near the riverbank while "
    "researchers document unusual animal behavior patterns in detail."
)
_PARAPHRASE_TEXT = (
    "A quick brown fox jumped over a lazy dog by the riverbank as "
    "researchers documented unusual animal behavior patterns."
)


def _seed_fixtures(tmp_path: Path) -> Path:
    (tmp_path / "source.txt").write_text(_SOURCE_TEXT, encoding="utf-8")
    (tmp_path / "susp1.txt").write_text(_PARAPHRASE_TEXT, encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"id": "doc-1", "suspicious_path": "susp1.txt"}]),
        encoding="utf-8",
    )
    return manifest


def test_resume_without_checkpoint_dies_with_clear_error(tmp_path: Path) -> None:
    manifest = _seed_fixtures(tmp_path)
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["batch", "--manifest", str(manifest), "--resume"])
    assert exc_info.value.code == 1


def test_missing_manifest_dies_with_clear_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["batch", "--manifest", str(tmp_path / "missing.json")])
    assert exc_info.value.code == 1


def test_batch_subcommand_writes_summary_to_out_file(tmp_path: Path) -> None:
    manifest = _seed_fixtures(tmp_path)
    out_path = tmp_path / "summary.json"

    cli.main(
        [
            "batch",
            "--manifest",
            str(manifest),
            "--sources",
            str(tmp_path / "source.txt"),
            "--out",
            str(out_path),
            "--pretty",
        ]
    )

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["total"] == 1
    assert payload["succeeded"] == 1
    assert payload["per_document"][0]["entry_id"] == "doc-1"


def test_batch_subcommand_refuses_to_overwrite_without_flag(tmp_path: Path) -> None:
    manifest = _seed_fixtures(tmp_path)
    out_path = tmp_path / "summary.json"
    out_path.write_text("existing", encoding="utf-8")

    with pytest.raises(SystemExit):
        cli.main(
            [
                "batch",
                "--manifest",
                str(manifest),
                "--sources",
                str(tmp_path / "source.txt"),
                "--out",
                str(out_path),
            ]
        )


def test_batch_subcommand_respects_workers_and_worker_backend_flags(tmp_path: Path) -> None:
    manifest = _seed_fixtures(tmp_path)
    out_path = tmp_path / "summary.json"

    cli.main(
        [
            "batch",
            "--manifest",
            str(manifest),
            "--sources",
            str(tmp_path / "source.txt"),
            "--workers",
            "1",
            "--worker-backend",
            "thread",
            "--out",
            str(out_path),
        ]
    )

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["succeeded"] == 1


def test_batch_subcommand_hybrid_flag_populates_ai_text_fields(tmp_path: Path) -> None:
    manifest = _seed_fixtures(tmp_path)
    out_path = tmp_path / "summary.json"

    cli.main(
        [
            "batch",
            "--manifest",
            str(manifest),
            "--sources",
            str(tmp_path / "source.txt"),
            "--hybrid",
            "--out",
            str(out_path),
        ]
    )

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    doc = payload["per_document"][0]
    assert doc["ai_text_score"] is not None


def test_batch_subcommand_checkpoint_and_resume_round_trip(tmp_path: Path) -> None:
    manifest = _seed_fixtures(tmp_path)
    checkpoint = tmp_path / "checkpoint.jsonl"
    out_path_1 = tmp_path / "summary1.json"
    out_path_2 = tmp_path / "summary2.json"

    cli.main(
        [
            "batch",
            "--manifest",
            str(manifest),
            "--sources",
            str(tmp_path / "source.txt"),
            "--checkpoint",
            str(checkpoint),
            "--out",
            str(out_path_1),
        ]
    )
    cli.main(
        [
            "batch",
            "--manifest",
            str(manifest),
            "--sources",
            str(tmp_path / "source.txt"),
            "--checkpoint",
            str(checkpoint),
            "--resume",
            "--out",
            str(out_path_2),
        ]
    )

    first = json.loads(out_path_1.read_text(encoding="utf-8"))
    second = json.loads(out_path_2.read_text(encoding="utf-8"))
    assert first["succeeded"] == second["succeeded"]
    assert second["skipped_resumed"] == 1


def test_batch_help_is_reachable_from_the_argv0_dispatch() -> None:
    """The batch dispatch must not interfere with argparse's own --help."""

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["batch", "--help"])
    assert exc_info.value.code == 0


def test_single_doc_argv_without_batch_token_is_unaffected(tmp_path: Path) -> None:
    """Regression guard: the batch dispatch must never fire for single-doc argv."""

    suspicious = tmp_path / "susp.txt"
    source = tmp_path / "source.txt"
    suspicious.write_text(_PARAPHRASE_TEXT, encoding="utf-8")
    source.write_text(_SOURCE_TEXT, encoding="utf-8")
    out_path = tmp_path / "out.json"

    cli.main(
        [
            "--suspicious",
            str(suspicious),
            "--sources",
            str(source),
            "--smoke",
            "--out",
            str(out_path),
        ]
    )
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["diagnostics"]["runner_mode"] == "deterministic_cli_smoke"


def test_batch_subcommand_via_real_subprocess_entry_point(tmp_path: Path) -> None:
    """End-to-end smoke test through the actual `python -m ...` entry point."""

    manifest = _seed_fixtures(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "plagiarism_engine.cli",
            "batch",
            "--manifest",
            str(manifest),
            "--sources",
            str(tmp_path / "source.txt"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["total"] == 1
    assert payload["succeeded"] == 1
