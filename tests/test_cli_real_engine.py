"""Tests for the CLI --engine/--smoke flags that select the detection engine.

The real Stage 1-3 pipeline (retrieval, exact tiling, local alignment) is the
default as of the CLI/web default-flip change; ``--smoke`` (or
``--engine deterministic``) opts into the deterministic token-Jaccard smoke
runner used elsewhere by the test suite.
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


def test_default_invocation_now_runs_real_pipeline_with_real_evidence(tmp_path: Path) -> None:
    """No --engine/--smoke flag: the real Stage 1-4 pipeline is now the default.

    An exact-copy suspicious-vs-source pair must produce a high verdict built
    from genuine Stage 2 exact-tiling, Stage 3 alignment, and Stage 4 semantic
    evidence -- never the Stage 5 keys, since Stage 5 stylometry is not wired
    into this path.
    """
    content = "the quick brown fox jumps over the lazy dog " * 10
    suspicious = _make_text_file(tmp_path / "suspicious.txt", content)
    source = _make_text_file(tmp_path / "source.txt", content)

    result = _run_cli("--suspicious", str(suspicious), "--sources", str(source))

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["diagnostics"]["runner_mode"] == "real_pipeline"
    assert payload["verdict"] in {"high", "critical"}
    assert payload["probability"] > 0.9

    raw_features = payload["raw_features"]
    assert any(key.startswith("stage2_") for key in raw_features)
    assert any(key.startswith("stage3_") for key in raw_features)
    assert any(key.startswith("stage4_") for key in raw_features)
    assert not any(key.startswith("stage5_") for key in raw_features)


def test_smoke_flag_still_uses_deterministic_runner_mode(tmp_path: Path) -> None:
    """--smoke remains a backward-compatible opt-in to the deterministic path."""
    suspicious = _make_text_file(
        tmp_path / "suspicious.txt",
        _SUSPICIOUS_FIXTURE.read_text(encoding="utf-8"),
    )
    source = _make_text_file(
        tmp_path / "source.txt",
        _SOURCE_FIXTURE.read_text(encoding="utf-8"),
    )

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--smoke",
    )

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
