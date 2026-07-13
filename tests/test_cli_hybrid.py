"""Tests for the opt-in CLI --hybrid/--ai-text flag.

All tests are fully offline (default mock ai_text backends) and do not
require any network access or GPU hardware.

Coverage
--------
1. Default path (no --hybrid) never includes an "ai_text" key.
2. --hybrid adds a well-shaped "ai_text" key.
3. --ai-text is an alias for --hybrid.
4. The base payload is byte-for-byte identical with and without --hybrid.
5. --hybrid composes with --smoke (deterministic engine).
6. A too-short suspicious document abstains in the ai_text output.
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


def test_default_path_never_includes_ai_text_key() -> None:
    result = _run_cli(
        "--suspicious", str(_SUSPICIOUS_FIXTURE),
        "--sources", str(_SOURCE_FIXTURE),
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "ai_text" not in payload


def test_hybrid_flag_adds_well_shaped_ai_text_key() -> None:
    result = _run_cli(
        "--suspicious", str(_SUSPICIOUS_FIXTURE),
        "--sources", str(_SOURCE_FIXTURE),
        "--hybrid",
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "ai_text" in payload
    ai_text = payload["ai_text"]
    assert 0.0 <= ai_text["ai_generated_score"] <= 1.0
    assert ai_text["label"] in {
        "likely_human",
        "uncertain",
        "likely_ai",
        "very_likely_ai",
        None,
    }
    assert isinstance(ai_text["abstained"], bool)
    assert isinstance(ai_text["reasons"], list)
    assert isinstance(ai_text["raw_features"], dict)
    assert ai_text["model_id"] == "stage6.ai_text_ruleset_fusion.v1"


def test_ai_text_flag_is_an_alias_for_hybrid() -> None:
    result = _run_cli(
        "--suspicious", str(_SUSPICIOUS_FIXTURE),
        "--sources", str(_SOURCE_FIXTURE),
        "--ai-text",
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "ai_text" in payload


def test_base_payload_is_byte_for_byte_identical_with_and_without_hybrid() -> None:
    without_hybrid = _run_cli(
        "--suspicious", str(_SUSPICIOUS_FIXTURE),
        "--sources", str(_SOURCE_FIXTURE),
    )
    with_hybrid = _run_cli(
        "--suspicious", str(_SUSPICIOUS_FIXTURE),
        "--sources", str(_SOURCE_FIXTURE),
        "--hybrid",
    )

    assert without_hybrid.returncode == 0, without_hybrid.stderr
    assert with_hybrid.returncode == 0, with_hybrid.stderr

    base_payload = json.loads(without_hybrid.stdout)
    hybrid_payload = json.loads(with_hybrid.stdout)
    hybrid_payload.pop("ai_text")

    assert base_payload == hybrid_payload


def test_hybrid_composes_with_smoke_engine() -> None:
    result = _run_cli(
        "--suspicious", str(_SUSPICIOUS_FIXTURE),
        "--sources", str(_SOURCE_FIXTURE),
        "--smoke",
        "--hybrid",
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["diagnostics"]["runner_mode"] == "deterministic_cli_smoke"
    assert "ai_text" in payload


def test_hybrid_abstains_for_a_too_short_suspicious_document(tmp_path: Path) -> None:
    suspicious = _make_text_file(tmp_path / "short.txt", "hi there")
    source = _make_text_file(tmp_path / "source.txt", "some unrelated source text here")

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--hybrid",
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ai_text"]["abstained"] is True
    assert payload["ai_text"]["label"] is None
