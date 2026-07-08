r"""Command-line entrypoint for the plagiarism engine.

By default this runs the real Stage 1-3 pipeline (MinHash LSH retrieval,
RKR-GST exact tiling, Smith-Waterman local alignment) over the suspicious
document against the supplied source documents.  Pass ``--smoke`` to fall
back to the deterministic token-Jaccard smoke runner used by the test suite.

Usage
-----
Run as a module (primary interface)::

    .\.venv\Scripts\python.exe -m plagiarism_engine.cli \
        --suspicious path/to/suspicious.txt \
        --sources path/to/source1.txt path/to/source2.txt \
        --out verdict.json \
        --strictness standard \
        --pretty

Or (after pip install with [project.scripts])::

    plagiarism-engine --suspicious ... --sources ...

Security constraints
--------------------
* Files are opened read-only via ``pathlib.Path.read_text``.
* No shell commands are invoked.
* No network calls are made.
* File contents are never logged in exception messages.
* Output is never overwritten unless ``--overwrite`` is passed.
* Directories are rejected where files are expected.
* Oversized files are rejected before reading content.
* Unicode decode errors are caught and reported cleanly.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import json
import math
import os
import pathlib
import sys
from typing import Any, Mapping

import numpy as np

from plagiarism_engine import __version__
from plagiarism_engine.batch import run_batch
from plagiarism_engine.hybrid_pipeline import run_ai_text_head
from plagiarism_engine.observability import configure_logging
from plagiarism_engine.orchestration import PlagiarismPipeline, derive_document_id
from plagiarism_engine.pipeline_runner import run_deterministic_pipeline
from plagiarism_engine.settings import BatchSettings, default_settings
from plagiarism_engine.stage6_ml_fusion import StrictnessLevel
from plagiarism_engine.stage6_ml_fusion.ai_text_head import AiTextHeadResult

_REAL_ENGINE_RUNNER_MODE = "real_pipeline"
_DETERMINISTIC_ENGINE_RUNNER_MODE = "deterministic_cli_smoke"
_BATCH_SUBCOMMAND = "batch"

# ---------------------------------------------------------------------------
# JSON serialisation helper
# ---------------------------------------------------------------------------

def to_jsonable(value: object) -> object:
    """Recursively convert a value to a JSON-serialisable structure.

    Handles:
    * dataclasses: dict of fields
    * enums: ``.value``
    * pathlib.Path: str
    * numpy arrays: list (via ``.tolist()``)
    * numpy scalar types: native Python int/float/bool
    * tuple / list: list (recursed)
    * Mapping: dict (recursed)
    * primitive types: returned as-is
    * anything else: str(value) fallback
    """
    if value is None:
        return None

    # Enum (before dataclass, some enums are also dataclasses in theory)
    if isinstance(value, enum.Enum):
        return value.value

    # Dataclass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)  # type: ignore[arg-type]
        }

    # pathlib.Path
    if isinstance(value, pathlib.Path):
        return str(value)

    # numpy arrays
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())

    # numpy scalars
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        f = float(value)
        return f if math.isfinite(f) else str(f)
    if isinstance(value, np.bool_):
        return bool(value)

    # Mapping (dict-like)
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}

    # Tuple / list
    if isinstance(value, (tuple, list)):
        return [to_jsonable(item) for item in value]

    # Primitives
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)

    # Fallback
    return str(value)


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

_DEFAULT_MAX_FILE_BYTES = default_settings.cli.max_file_bytes


def _safe_read_text(
    path: pathlib.Path,
    *,
    max_bytes: int,
) -> str:
    """Read a text file with security checks.

    Raises
    ------
    SystemExit
        On any security or IO violation (message printed to stderr).
    """
    label = path.name  # Never include full path in user-facing errors.

    if not path.exists():
        _die(f"File not found: {label!r}")
    if path.is_dir():
        _die(f"Expected a file, got a directory: {label!r}")
    if not path.is_file():
        _die(f"Not a regular file: {label!r}")

    size = path.stat().st_size
    if size > max_bytes:
        _die(
            f"File {label!r} is {size:,} bytes, which exceeds the "
            f"--max-file-bytes limit of {max_bytes:,}."
        )

    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        _die(
            f"File {label!r} could not be decoded as UTF-8. "
            "Pass a UTF-8 encoded file or re-encode it first."
        )
    except OSError as exc:
        _die(f"Could not read file {label!r}: {exc.strerror}")


def _safe_write_output(
    data: str,
    *,
    out_path: pathlib.Path | None,
    overwrite: bool,
) -> None:
    """Write serialised JSON to *out_path* or stdout."""
    if out_path is None:
        sys.stdout.write(data)
        sys.stdout.write(os.linesep)
        return

    if out_path.exists() and out_path.is_dir():
        _die(f"Expected output file path, got a directory: {out_path.name!r}")
    if out_path.exists() and not overwrite:
        _die(
            f"Output file {out_path.name!r} already exists. "
            "Pass --overwrite to replace it."
        )
    parent = out_path.parent
    if parent != pathlib.Path(".") and not parent.exists():
        _die(f"Output directory does not exist: {parent.name!r}")
    if parent.exists() and not parent.is_dir():
        _die(f"Output parent is not a directory: {parent.name!r}")
    try:
        out_path.write_text(data, encoding="utf-8")
    except OSError as exc:
        _die(f"Could not write output {out_path.name!r}: {exc.strerror}")


def _die(message: str) -> None:
    """Print an error to stderr and exit with code 1."""
    print(f"[plagiarism-engine] ERROR: {message}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plagiarism-engine",
        description=(
            "CLI for the plagiarism detection engine.  Reads local text files\n"
            "and emits a JSON PlagiarismVerdict via Stage 6 fusion.  By default\n"
            "runs the real Stage 1-3 pipeline (retrieval, exact tiling, local\n"
            "alignment); pass --smoke for the deterministic heuristic runner.\n"
            "No network or GPU needed either way."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"plagiarism-engine {__version__}",
    )

    parser.add_argument(
        "--suspicious",
        required=True,
        metavar="PATH",
        help="Path to the suspicious text file (UTF-8).",
    )

    parser.add_argument(
        "--sources",
        required=True,
        nargs="+",
        metavar="PATH",
        help="One or more source text files (UTF-8).",
    )

    parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help=(
            "Write JSON verdict to this path.  "
            "If omitted, JSON is printed to stdout."
        ),
    )

    parser.add_argument(
        "--strictness",
        default="standard",
        choices=["lenient", "standard", "strict"],
        help="Threshold calibration operating point (default: standard).",
    )

    parser.add_argument(
        "--engine",
        default=None,
        choices=["deterministic", "real"],
        help=(
            "Detection engine to run. 'real' (default) executes the "
            "production Stage 1-3 pipeline (retrieval, exact tiling, local "
            "alignment). 'deterministic' runs the lexical heuristic smoke "
            "runner used by the test suite; equivalent to --smoke."
        ),
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        default=False,
        help=(
            "Shorthand for --engine deterministic: run the lexical "
            "heuristic smoke runner instead of the real pipeline."
        ),
    )

    parser.add_argument(
        "--pretty",
        action="store_true",
        default=False,
        help="Pretty-print JSON output with 2-space indentation.",
    )

    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=_DEFAULT_MAX_FILE_BYTES,
        metavar="N",
        help=(
            f"Reject files larger than N bytes "
            f"(default: {_DEFAULT_MAX_FILE_BYTES:,})."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Allow overwriting an existing --out file.",
    )

    parser.add_argument(
        "--hybrid",
        "--ai-text",
        dest="hybrid",
        action="store_true",
        default=False,
        help=(
            "Also run the additive, opt-in ai-text ('was this "
            "machine-generated') detection stage and include its result "
            "under an 'ai_text' key in the output. Uses an untrained "
            "heuristic (perplexity/burstiness/binoculars/stylometry "
            "signals) pending real training data; never changes the "
            "plagiarism verdict. Off by default."
        ),
    )

    return parser


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """Parse arguments, run the pipeline, and emit JSON output.

    Dispatches to the ``batch`` subcommand when it is the first argument;
    otherwise parses and runs the single-document path exactly as before
    the ``batch`` subcommand existed.
    """
    # Structured logging goes to stderr; JSON verdict output goes to stdout/file,
    # so the two never collide. Idempotent -- safe if called again downstream.
    configure_logging()

    effective_argv = sys.argv[1:] if argv is None else argv
    if effective_argv and effective_argv[0] == _BATCH_SUBCOMMAND:
        _main_batch(effective_argv[1:])
        return

    parser = _build_parser()
    args = parser.parse_args(argv)

    max_bytes: int = args.max_file_bytes
    if max_bytes <= 0:
        _die("--max-file-bytes must be a positive integer.")

    # --- resolve and validate all paths ------------------------------------
    suspicious_path = pathlib.Path(args.suspicious)
    source_paths = [pathlib.Path(p) for p in args.sources]
    out_path = pathlib.Path(args.out) if args.out else None

    # --- read files --------------------------------------------------------
    suspicious_text = _safe_read_text(suspicious_path, max_bytes=max_bytes)
    source_texts: list[str] = [
        _safe_read_text(p, max_bytes=max_bytes) for p in source_paths
    ]

    # --- resolve engine choice ----------------------------------------------
    # --engine, when explicitly passed, always wins. --smoke is shorthand for
    # --engine deterministic. With neither passed, the real pipeline runs.
    if args.engine is not None and args.smoke and args.engine != "deterministic":
        _die("--smoke conflicts with --engine real; pass only one.")
    if args.engine is not None:
        engine_choice = args.engine
    elif args.smoke:
        engine_choice = "deterministic"
    else:
        engine_choice = "real"

    # --- run pipeline ------------------------------------------------------
    strictness = StrictnessLevel(args.strictness)
    try:
        if engine_choice == "real":
            verdict = _run_real_pipeline(
                suspicious_text=suspicious_text,
                source_texts=source_texts,
                strictness=strictness,
            )
            runner_mode = _REAL_ENGINE_RUNNER_MODE
        else:
            verdict = run_deterministic_pipeline(
                suspicious_text=suspicious_text,
                source_texts=source_texts,
                strictness=strictness,
            )
            runner_mode = _DETERMINISTIC_ENGINE_RUNNER_MODE
    except Exception as exc:  # noqa: BLE001
        # Never let raw exception text leak file contents.
        _die(f"Pipeline error: {type(exc).__name__}.")

    # --- optional, opt-in ai-text stage (never runs unless --hybrid/--ai-text) --
    ai_text_head: AiTextHeadResult | None = None
    if args.hybrid:
        try:
            ai_text_head = run_ai_text_head(
                suspicious_text=suspicious_text,
                document_id=verdict.document_id,
            )
        except Exception as exc:  # noqa: BLE001
            _die(f"AI-text pipeline error: {type(exc).__name__}.")

    # --- build JSON payload ------------------------------------------------
    payload = _build_payload(
        verdict=verdict,
        suspicious_path=suspicious_path,
        source_paths=source_paths,
        strictness=args.strictness,
        runner_mode=runner_mode,
        ai_text_head=ai_text_head,
    )

    indent = 2 if args.pretty else None
    try:
        json_str = json.dumps(to_jsonable(payload), indent=indent, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        _die(f"JSON serialisation failed: {exc}")

    # --- write output -------------------------------------------------------
    _safe_write_output(json_str, out_path=out_path, overwrite=args.overwrite)


# ---------------------------------------------------------------------------
# Batch subcommand
# ---------------------------------------------------------------------------

def _build_batch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plagiarism-engine batch",
        description=(
            "Fault-isolated batch runner: checks every suspicious document "
            "listed in a JSON/CSV manifest against a source corpus. One "
            "malformed/oversized/erroring document is isolated as failed; "
            "it never aborts the rest of the batch. Emits a JSON summary "
            "report (counts, verdict-band distribution, throughput)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--manifest",
        required=True,
        metavar="PATH",
        help="Path to a JSON or CSV manifest listing suspicious documents.",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        metavar="PATH",
        help="Directory manifest-relative paths are resolved against (default: the manifest's own directory).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=(),
        metavar="PATH",
        help=(
            "Shared source corpus checked against any manifest entry that "
            "does not list its own source_paths."
        ),
    )
    parser.add_argument(
        "--strictness",
        default="standard",
        choices=["lenient", "standard", "strict"],
        help="Threshold calibration operating point (default: standard).",
    )
    parser.add_argument(
        "--hybrid",
        "--ai-text",
        dest="hybrid",
        action="store_true",
        default=False,
        help="Also run the additive, opt-in ai-text stage for every document.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        metavar="PATH",
        help="JSONL checkpoint file for resume/idempotency. Omit to run once with no persisted progress.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Skip entries already recorded in --checkpoint instead of reprocessing them.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        metavar="N",
        help=f"Worker pool size (default: {default_settings.batch.worker_count}).",
    )
    parser.add_argument(
        "--worker-backend",
        default=None,
        choices=["thread", "process"],
        help=f"concurrent.futures executor backend (default: {default_settings.batch.worker_backend!r}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        metavar="N",
        help=f"Retries for transient errors, with backoff (default: {default_settings.batch.max_retries}).",
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="Write the JSON summary to this path. If omitted, JSON is printed to stdout.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        default=False,
        help="Pretty-print JSON output with 2-space indentation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Allow overwriting an existing --out file.",
    )
    return parser


def _main_batch(argv: list[str]) -> None:
    """Parse batch-subcommand arguments, run the batch, and emit a JSON summary."""

    parser = _build_batch_parser()
    args = parser.parse_args(argv)

    if args.resume and not args.checkpoint:
        _die("--resume requires --checkpoint.")

    base_defaults = default_settings.batch
    batch_settings = BatchSettings(
        worker_count=args.workers if args.workers is not None else base_defaults.worker_count,
        worker_backend=args.worker_backend or base_defaults.worker_backend,
        max_document_bytes=base_defaults.max_document_bytes,
        max_retries=args.max_retries if args.max_retries is not None else base_defaults.max_retries,
        retry_backoff_seconds=base_defaults.retry_backoff_seconds,
        retry_backoff_multiplier=base_defaults.retry_backoff_multiplier,
        checkpoint_flush_every=base_defaults.checkpoint_flush_every,
    )

    try:
        summary = run_batch(
            manifest_path=pathlib.Path(args.manifest),
            base_dir=pathlib.Path(args.base_dir) if args.base_dir else None,
            default_source_paths=tuple(args.sources),
            strictness=StrictnessLevel(args.strictness),
            hybrid=args.hybrid,
            checkpoint_path=pathlib.Path(args.checkpoint) if args.checkpoint else None,
            resume=args.resume,
            batch_settings=batch_settings,
        )
    except ValueError as exc:
        _die(str(exc))
    except Exception as exc:  # noqa: BLE001
        _die(f"Batch runner error: {type(exc).__name__}.")

    indent = 2 if args.pretty else None
    json_str = json.dumps(summary.to_dict(), indent=indent, ensure_ascii=False)

    out_path = pathlib.Path(args.out) if args.out else None
    _safe_write_output(json_str, out_path=out_path, overwrite=args.overwrite)


def _run_real_pipeline(
    *,
    suspicious_text: str,
    source_texts: list[str],
    strictness: StrictnessLevel,
) -> Any:
    """Run the real Stage 1-3 pipeline over CLI-supplied file contents.

    Document ids are content-addressed (SHA-256 based) and namespaced by role
    so a suspicious file byte-identical to a source file never collides with
    it in the retrieval index.
    """

    source_documents = {
        f"cli-source:{derive_document_id(text)}": text for text in source_texts
    }
    pipeline = PlagiarismPipeline()
    return pipeline.check(
        suspicious_document_id=f"cli-suspicious:{derive_document_id(suspicious_text)}",
        suspicious_text=suspicious_text,
        source_documents=source_documents,
        strictness=strictness,
    )


def _build_payload(
    *,
    verdict: Any,
    suspicious_path: pathlib.Path,
    source_paths: list[pathlib.Path],
    strictness: str,
    runner_mode: str,
    ai_text_head: AiTextHeadResult | None = None,
) -> dict[str, Any]:
    """Convert a PlagiarismVerdict into a flat, JSON-serialisable dict.

    When ``ai_text_head`` is ``None`` (the default -- ``--hybrid``/
    ``--ai-text`` was not passed), the returned payload is identical to the
    pre-hybrid payload shape: no ``"ai_text"`` key is added.
    """

    # Core verdict fields
    calibrated_probability: float = verdict.decision.probability

    # Feature vector as named dict
    schema_names = verdict.feature_vector.schema.feature_names
    fv_values = verdict.feature_vector.values
    feature_vector_dict: dict[str, float] = {
        name: float(fv_values[i]) for i, name in enumerate(schema_names)
    }

    # Top attributions
    attributions = [
        {
            "feature": a.feature_name,
            "stage": a.stage.value,
            "raw_value": round(float(a.raw_value), 6),
            "weight": round(float(a.weight), 4),
            "contribution": round(float(a.contribution), 6),
            "direction": a.direction,
        }
        for a in verdict.prediction.attributions[:10]
    ]

    # Explanation reasons
    reasons = [
        {
            "feature": r.feature_name,
            "stage": r.stage.value,
            "message": r.message,
            "contribution": round(float(r.contribution), 6),
            "direction": r.direction,
        }
        for r in verdict.explanation.reasons
    ]

    payload: dict[str, Any] = {
        # Primary verdict
        "verdict": verdict.label.value,
        "probability": round(float(verdict.probability), 6),
        "calibrated_probability": round(calibrated_probability, 6),
        "should_review": verdict.should_review,
        "strictness": verdict.strictness.value,
        # IDs
        "document_id": verdict.document_id,
        "source_document_id": verdict.source_document_id,
        # Explanation
        "decision_text": verdict.decision.decision_text,
        "explanation_summary": verdict.explanation.summary,
        "review_note": verdict.explanation.review_note,
        "reasons": reasons,
        # Raw + schema feature vectors
        "raw_features": {k: round(float(v), 6) for k, v in verdict.raw_features.items()},
        "feature_vector": {k: round(v, 6) for k, v in feature_vector_dict.items()},
        # Model metadata
        "model_id": verdict.prediction.model_id,
        "raw_score": round(float(verdict.prediction.raw_score), 6),
        "top_attributions": attributions,
        # Diagnostics
        "diagnostics": {
            "runner_mode": runner_mode,
            "package_version": __version__,
            "strictness": strictness,
            "suspicious_file": suspicious_path.name,
            "source_files": [p.name for p in source_paths],
            "imputed_feature_count": int(verdict.feature_vector.imputed_mask.sum()),
            "missing_feature_count": int(verdict.feature_vector.missing_mask.sum()),
            "pipeline_warnings": list(verdict.warnings),
            "within_review_margin": verdict.decision.within_review_margin,
        },
        # Warnings
        "warnings": list(verdict.warnings),
    }
    if ai_text_head is not None:
        payload["ai_text"] = _build_ai_text_payload(ai_text_head)
    return payload


def _build_ai_text_payload(ai_text_head: AiTextHeadResult) -> dict[str, Any]:
    """Convert an AiTextHeadResult into a flat, JSON-serialisable dict.

    Untrained scaffolding: see ``stage6_ml_fusion.ai_text_head`` and the
    ``ai_text`` package docstrings -- never an accuracy claim.
    """

    return {
        "ai_generated_score": round(float(ai_text_head.ai_generated_score), 6),
        "label": ai_text_head.label.value if ai_text_head.label is not None else None,
        "decision_text": ai_text_head.decision_text,
        "abstained": ai_text_head.abstained,
        "explanation_summary": ai_text_head.explanation.summary,
        "reasons": [
            {
                "feature": r.feature_name,
                "stage": r.stage.value,
                "message": r.message,
                "contribution": round(float(r.contribution), 6),
                "direction": r.direction,
            }
            for r in ai_text_head.explanation.reasons
        ],
        "raw_features": {
            k: round(float(v), 6) for k, v in ai_text_head.raw_features.items()
        },
        "model_id": ai_text_head.prediction.model_id,
        "warnings": list(ai_text_head.warnings),
    }


if __name__ == "__main__":
    main()
