"""Tests for the plagiarism engine CLI runner.

All tests are fully offline, use only tmp_path fixtures, and do not require
any production models, network access, or GPU hardware.

Coverage
--------
1. ``--version`` exits 0 and prints the package version.
2. Missing suspicious file produces a non-zero exit and stderr message.
3. Oversized file is rejected when ``--max-file-bytes`` is tiny.
4. Output JSON is written to a file when ``--out`` is supplied.
5. Stdout mode emits valid JSON when ``--out`` is omitted.
6. JSON payload contains the mandatory keys: verdict, probability,
   calibrated_probability, diagnostics, feature_vector.
7. Existing output file is NOT overwritten unless ``--overwrite`` is passed.
8. Diagnostics field contains ``runner_mode`` = ``real_pipeline`` by default
   (the real Stage 1-3 pipeline; ``--smoke`` opts into the deterministic
   heuristic runner instead -- see ``test_cli_real_engine.py``).
9. Pretty-print flag produces indented JSON.
10. Multiple source files are accepted.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PYTHON = sys.executable  # always the venv interpreter under pytest

_FIXTURES = Path(__file__).parent / "fixtures"
_SUSPICIOUS_FIXTURE = _FIXTURES / "suspicious.txt"
_SOURCE_FIXTURE = _FIXTURES / "source.txt"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the CLI as a subprocess and return the completed process."""
    return subprocess.run(
        [_PYTHON, "-m", "plagiarism_engine.cli", *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _make_text_file(path: Path, content: str = "") -> Path:
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. --version
# ---------------------------------------------------------------------------


def test_version_flag_exits_zero() -> None:
    result = _run_cli("--version")
    assert result.returncode == 0
    assert "plagiarism-engine" in result.stdout
    # version string must contain a dot-separated semver fragment
    assert "." in result.stdout


# ---------------------------------------------------------------------------
# 2. Missing suspicious file
# ---------------------------------------------------------------------------


def test_missing_suspicious_file_exits_nonzero(tmp_path: Path) -> None:
    nonexistent = tmp_path / "does_not_exist.txt"
    source = _make_text_file(tmp_path / "source.txt", "some source text")

    result = _run_cli(
        "--suspicious", str(nonexistent),
        "--sources", str(source),
    )
    assert result.returncode != 0
    assert "ERROR" in result.stderr or "error" in result.stderr.lower()
    # Must mention the file name — but NOT the full path content
    assert "does_not_exist.txt" in result.stderr


# ---------------------------------------------------------------------------
# 3. Oversized file rejection
# ---------------------------------------------------------------------------


def test_oversized_file_rejected(tmp_path: Path) -> None:
    suspicious = _make_text_file(tmp_path / "big.txt", "x" * 200)
    source = _make_text_file(tmp_path / "source.txt", "some source text here")

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--max-file-bytes", "50",  # 200 bytes > 50 limit
    )
    assert result.returncode != 0
    assert "ERROR" in result.stderr or "exceeds" in result.stderr.lower()


# ---------------------------------------------------------------------------
# 4. Output written to file
# ---------------------------------------------------------------------------


def test_output_written_to_file(tmp_path: Path) -> None:
    suspicious = _make_text_file(
        tmp_path / "suspicious.txt",
        _SUSPICIOUS_FIXTURE.read_text(encoding="utf-8"),
    )
    source = _make_text_file(
        tmp_path / "source.txt",
        _SOURCE_FIXTURE.read_text(encoding="utf-8"),
    )
    out_path = tmp_path / "verdict.json"

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--out", str(out_path),
    )
    assert result.returncode == 0, result.stderr
    assert out_path.exists()
    content = out_path.read_text(encoding="utf-8")
    payload = json.loads(content)
    assert isinstance(payload, dict)


# ---------------------------------------------------------------------------
# 5. Stdout mode emits valid JSON
# ---------------------------------------------------------------------------


def test_stdout_mode_emits_valid_json(tmp_path: Path) -> None:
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
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert isinstance(payload, dict)


# ---------------------------------------------------------------------------
# 6. Mandatory JSON keys present
# ---------------------------------------------------------------------------


def test_mandatory_keys_present(tmp_path: Path) -> None:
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
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)

    required_keys = {
        "verdict",
        "probability",
        "calibrated_probability",
        "diagnostics",
        "feature_vector",
    }
    missing = required_keys - payload.keys()
    assert not missing, f"Missing keys: {missing}"

    # Probability in valid range
    assert 0.0 <= payload["probability"] <= 1.0
    assert 0.0 <= payload["calibrated_probability"] <= 1.0

    # verdict must be a known label
    assert payload["verdict"] in {"clear", "low", "moderate", "high", "critical"}

    # diagnostics must have runner_mode -- real pipeline by default
    assert payload["diagnostics"]["runner_mode"] == "real_pipeline"

    # feature_vector must be a dict with numeric values
    fv = payload["feature_vector"]
    assert isinstance(fv, dict)
    assert len(fv) > 0
    for val in fv.values():
        assert isinstance(val, (int, float))


# ---------------------------------------------------------------------------
# 7. Overwrite protection
# ---------------------------------------------------------------------------


def test_no_overwrite_without_flag(tmp_path: Path) -> None:
    suspicious = _make_text_file(
        tmp_path / "suspicious.txt",
        _SUSPICIOUS_FIXTURE.read_text(encoding="utf-8"),
    )
    source = _make_text_file(
        tmp_path / "source.txt",
        _SOURCE_FIXTURE.read_text(encoding="utf-8"),
    )
    out_path = tmp_path / "verdict.json"
    # Pre-create the output file
    out_path.write_text('{"existing": true}', encoding="utf-8")

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--out", str(out_path),
    )
    # Should fail because --overwrite was not passed
    assert result.returncode != 0
    assert "overwrite" in result.stderr.lower() or "exists" in result.stderr.lower()

    # Original content must be preserved
    assert json.loads(out_path.read_text())["existing"] is True


def test_overwrite_flag_allows_replace(tmp_path: Path) -> None:
    suspicious = _make_text_file(
        tmp_path / "suspicious.txt",
        _SUSPICIOUS_FIXTURE.read_text(encoding="utf-8"),
    )
    source = _make_text_file(
        tmp_path / "source.txt",
        _SOURCE_FIXTURE.read_text(encoding="utf-8"),
    )
    out_path = tmp_path / "verdict.json"
    out_path.write_text('{"existing": true}', encoding="utf-8")

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--out", str(out_path),
        "--overwrite",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    # New content must replace old
    assert "verdict" in payload


# ---------------------------------------------------------------------------
# 8. diagnostics.runner_mode
# ---------------------------------------------------------------------------


def test_diagnostics_runner_mode(tmp_path: Path) -> None:
    """No --engine/--smoke flag means the real Stage 1-3 pipeline runs."""
    suspicious = _make_text_file(tmp_path / "s.txt", "the cat sat on the mat")
    source = _make_text_file(tmp_path / "src.txt", "the cat sat on the mat")

    result = _run_cli("--suspicious", str(suspicious), "--sources", str(source))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["diagnostics"]["runner_mode"] == "real_pipeline"


# ---------------------------------------------------------------------------
# 9. Pretty-print flag
# ---------------------------------------------------------------------------


def test_pretty_print_produces_indented_json(tmp_path: Path) -> None:
    suspicious = _make_text_file(tmp_path / "s.txt", "hello world foo bar baz")
    source = _make_text_file(tmp_path / "src.txt", "hello world qux quux")

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--pretty",
    )
    assert result.returncode == 0, result.stderr
    # Pretty JSON has newlines and leading spaces
    assert "\n" in result.stdout
    assert "  " in result.stdout
    # Still valid JSON
    payload = json.loads(result.stdout)
    assert "verdict" in payload


# ---------------------------------------------------------------------------
# 10. Multiple source files
# ---------------------------------------------------------------------------


def test_multiple_source_files_accepted(tmp_path: Path) -> None:
    suspicious = _make_text_file(
        tmp_path / "suspicious.txt",
        _SUSPICIOUS_FIXTURE.read_text(encoding="utf-8"),
    )
    source1 = _make_text_file(tmp_path / "src1.txt", "first source document text")
    source2 = _make_text_file(
        tmp_path / "src2.txt",
        _SOURCE_FIXTURE.read_text(encoding="utf-8"),
    )

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source1), str(source2),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "verdict" in payload
    assert payload["diagnostics"]["source_files"] == ["src1.txt", "src2.txt"]


# ---------------------------------------------------------------------------
# 11. Identical text produces high probability
# ---------------------------------------------------------------------------


def test_identical_text_produces_high_overlap(tmp_path: Path) -> None:
    content = "the quick brown fox jumps over the lazy dog " * 10
    suspicious = _make_text_file(tmp_path / "s.txt", content)
    source = _make_text_file(tmp_path / "src.txt", content)

    result = _run_cli("--suspicious", str(suspicious), "--sources", str(source))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    # Identical text must produce a Jaccard of 1.0 → high coverage features
    # which should push probability well above 0.3.
    assert payload["probability"] > 0.3


# ---------------------------------------------------------------------------
# 12. Completely different text produces lower probability than identical
# ---------------------------------------------------------------------------


def test_different_text_lower_probability_than_identical(tmp_path: Path) -> None:
    identical = "the cat sat on the mat " * 8
    different = "quantum entanglement electron photon orbital spin " * 8

    susp_identical = _make_text_file(tmp_path / "si.txt", identical)
    src_identical = _make_text_file(tmp_path / "srci.txt", identical)

    susp_diff = _make_text_file(tmp_path / "sd.txt", identical)
    src_diff = _make_text_file(tmp_path / "srcd.txt", different)

    res_identical = _run_cli(
        "--suspicious", str(susp_identical), "--sources", str(src_identical)
    )
    res_diff = _run_cli(
        "--suspicious", str(susp_diff), "--sources", str(src_diff)
    )
    assert res_identical.returncode == 0
    assert res_diff.returncode == 0

    prob_identical = json.loads(res_identical.stdout)["probability"]
    prob_diff = json.loads(res_diff.stdout)["probability"]
    assert prob_identical > prob_diff


# ---------------------------------------------------------------------------
# 13. Strictness choices all succeed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ["lenient", "standard", "strict"])
def test_strictness_choices(tmp_path: Path, level: str) -> None:
    suspicious = _make_text_file(tmp_path / "s.txt", "hello world test document")
    source = _make_text_file(tmp_path / "src.txt", "hello world reference text")

    result = _run_cli(
        "--suspicious", str(suspicious),
        "--sources", str(source),
        "--strictness", level,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["strictness"] == level
