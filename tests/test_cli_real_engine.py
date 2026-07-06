"""Tests for the CLI --engine flag that selects the real Stage 1-3 pipeline.

These are separate from ``test_cli_runner.py`` so the pre-existing file (and
its fixed, enumerated coverage list) is never touched; the default
``--engine`` behavior it exercises is unaffected by these additions.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_PYTHON = sys.executable

_FIXTURES = Path(__file__).parent / "fixtures"
_SUSPICIOUS_FIXTURE = _FIXTURES / "suspicious.txt"
_SOURCE_FIXTURE = _FIXTURES / "source.txt"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_PYTHON, "-m", "plagiarism_engine.cli", *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _make_text_file(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_engine_real_produces_real_pipeline_runner_mode(tmp_path: Path) -> None:
    content = "the quick brown fox jumps over the lazy dog " * 10
    suspicious = _make_text_file(tmp_path / "s.txt", content)
    source = _make_text_file(tmp_path / "src.txt", content)

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--engine", "real",
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["diagnostics"]["runner_mode"] == "real_pipeline"
    assert payload["verdict"] in {"clear", "low", "moderate", "high", "critical"}


def test_engine_default_still_uses_deterministic_runner_mode(tmp_path: Path) -> None:
    suspicious = _make_text_file(
        tmp_path / "suspicious.txt",
        _SUSPICIOUS_FIXTURE.read_text(encoding="utf-8"),
    )
    source = _make_text_file(
        tmp_path / "source.txt",
        _SOURCE_FIXTURE.read_text(encoding="utf-8"),
    )

    result = _run_cli("--suspicious", str(suspicious), "--sources", str(source))

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["diagnostics"]["runner_mode"] == "deterministic_cli_smoke"


def test_engine_rejects_unknown_choice(tmp_path: Path) -> None:
    suspicious = _make_text_file(tmp_path / "s.txt", "some text")
    source = _make_text_file(tmp_path / "src.txt", "other text")

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--engine", "bogus",
    )

    assert result.returncode != 0
