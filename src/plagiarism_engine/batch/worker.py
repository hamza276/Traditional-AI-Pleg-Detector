"""Per-document batch worker: bounded file reads, retry, and pipeline execution.

``process_entry`` is the unit of work dispatched to the worker pool. It is a
plain module-level function operating only on picklable arguments
(``ManifestEntry`` and ``WorkerConfig``), so it works unchanged under both
``ThreadPoolExecutor`` and ``ProcessPoolExecutor``.

Failure isolation: ``process_entry`` never raises. Any error -- a malformed
manifest row, a missing/oversized/undecodable file, or a pipeline exception
-- is caught and converted into a failed :class:`DocOutcome` so one bad
document never aborts the batch. Only errors classified as transient (see
``_is_transient_error``) are retried, with exponential backoff.

Each worker thread/process builds and reuses one :class:`PlagiarismPipeline`
(via ``threading.local``, so concurrent worker threads never share one
instance) instead of one per document, indexing the shared default source
corpus once instead of once per document -- the main hot-loop win for a
batch that checks many suspicious documents against the same corpus.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging
import threading
import time
from typing import Any, Callable, Mapping

from plagiarism_engine.hybrid_pipeline import run_ai_text_head
from plagiarism_engine.observability.context import bind_correlation_id
from plagiarism_engine.orchestration import PlagiarismPipeline, derive_document_id
from plagiarism_engine.settings import StorageSettings, default_settings
from plagiarism_engine.stage1_ingestion_retrieval import build_default_storage_backend
from plagiarism_engine.stage4_semantic_search import (
    SemanticSearchOrchestrator,
    VectorEmbeddingEngine,
    build_default_embedding_cache_backend,
)
from plagiarism_engine.stage6_ml_fusion import StrictnessLevel

from .manifest import ManifestEntry

__all__ = ["DocOutcome", "WorkerConfig", "process_entry"]

LOGGER = logging.getLogger(__name__)

# Module-level so tests can monkeypatch a no-op sleep for deterministic,
# fast retry/backoff tests without waiting on a real clock.
_SLEEP: Callable[[float], None] = time.sleep

_thread_local = threading.local()


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Plain-data, picklable configuration shared by every worker task."""

    base_dir: str
    default_source_paths: tuple[str, ...]
    max_document_bytes: int
    strictness: str
    hybrid: bool
    max_retries: int
    retry_backoff_seconds: float
    retry_backoff_multiplier: float
    storage_settings: StorageSettings
    # Batch-level correlation prefix; each worker binds
    # ``"{batch_id}:{entry_id}"`` as its per-document trace id. Defaulted so
    # standalone worker construction stays unchanged.
    batch_id: str = ""


@dataclass(frozen=True, slots=True)
class DocOutcome:
    """Result of processing one manifest entry."""

    entry_id: str
    status: str  # "succeeded" | "failed"
    attempts: int
    error: str | None
    document_id: str | None
    source_document_id: str | None
    verdict_label: str | None
    probability: float | None
    should_review: bool | None
    ai_text_label: str | None
    ai_text_score: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation for checkpoint/summary use."""

        return {
            "entry_id": self.entry_id,
            "status": self.status,
            "attempts": self.attempts,
            "error": self.error,
            "document_id": self.document_id,
            "source_document_id": self.source_document_id,
            "verdict_label": self.verdict_label,
            "probability": self.probability,
            "should_review": self.should_review,
            "ai_text_label": self.ai_text_label,
            "ai_text_score": self.ai_text_score,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DocOutcome":
        """Reconstruct a ``DocOutcome`` from a checkpoint record."""

        return cls(
            entry_id=str(data["entry_id"]),
            status=str(data["status"]),
            attempts=int(data["attempts"]),
            error=data.get("error"),
            document_id=data.get("document_id"),
            source_document_id=data.get("source_document_id"),
            verdict_label=data.get("verdict_label"),
            probability=data.get("probability"),
            should_review=data.get("should_review"),
            ai_text_label=data.get("ai_text_label"),
            ai_text_score=data.get("ai_text_score"),
        )


def _failed_outcome(entry_id: str, *, attempts: int, error: str) -> DocOutcome:
    return DocOutcome(
        entry_id=entry_id,
        status="failed",
        attempts=attempts,
        error=error,
        document_id=None,
        source_document_id=None,
        verdict_label=None,
        probability=None,
        should_review=None,
        ai_text_label=None,
        ai_text_score=None,
    )


def _read_bounded_text(path: Path, max_bytes: int) -> str:
    """Read a text file with the same safety checks as the single-doc CLI."""

    if not path.exists():
        raise FileNotFoundError(f"file not found: {path.name!r}.")
    if path.is_dir():
        raise IsADirectoryError(f"expected a file, got a directory: {path.name!r}.")
    if not path.is_file():
        raise ValueError(f"not a regular file: {path.name!r}.")

    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(
            f"file {path.name!r} is {size:,} bytes, exceeding the "
            f"batch.max_document_bytes limit of {max_bytes:,}."
        )
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"file {path.name!r} could not be decoded as UTF-8.") from exc


def _is_transient_error(exc: BaseException) -> bool:
    """Return True only for errors worth retrying (never for malformed input)."""

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    try:
        import redis.exceptions as redis_exceptions
    except ImportError:
        return False
    return isinstance(
        exc,
        (
            redis_exceptions.ConnectionError,
            redis_exceptions.TimeoutError,
            redis_exceptions.BusyLoadingError,
        ),
    )


def _run_with_retry(
    func: Callable[[], dict[str, Any]],
    *,
    max_retries: int,
    backoff_seconds: float,
    backoff_multiplier: float,
) -> tuple[dict[str, Any] | None, int, Exception | None]:
    """Run ``func``, retrying transient failures with exponential backoff.

    Returns ``(result, attempts, error)`` where exactly one of ``result`` /
    ``error`` is not ``None``. Non-transient errors fail immediately
    (attempts == 1); transient errors are retried up to ``max_retries``
    additional times.
    """

    delay = backoff_seconds
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 2):
        try:
            return func(), attempt, None
        except Exception as exc:  # noqa: BLE001 -- isolation boundary; classified below
            last_exc = exc
            if not _is_transient_error(exc) or attempt == max_retries + 1:
                return None, attempt, exc
            _SLEEP(delay)
            delay *= backoff_multiplier
    return None, max_retries + 1, last_exc  # pragma: no cover -- unreachable


def _build_pipeline(storage_settings: StorageSettings) -> PlagiarismPipeline:
    storage_backend = build_default_storage_backend(storage_settings=storage_settings)
    cache_backend = build_default_embedding_cache_backend(storage_settings=storage_settings)
    stage4_settings = default_settings.stage4
    embedding_engine = VectorEmbeddingEngine(
        cache_backend=cache_backend,
        stage4_settings=stage4_settings,
    )
    semantic_orchestrator = SemanticSearchOrchestrator(
        embedding_engine=embedding_engine,
        stage4_settings=stage4_settings,
    )
    return PlagiarismPipeline(
        storage_backend=storage_backend,
        semantic_orchestrator=semantic_orchestrator,
    )


def _get_worker_pipeline(config: WorkerConfig) -> PlagiarismPipeline:
    """Return this worker's cached pipeline, indexing the shared corpus once.

    ``threading.local`` correctly isolates both execution models: a
    ``ProcessPoolExecutor`` worker is a separate process running one task at
    a time (its own module state is naturally private), and a
    ``ThreadPoolExecutor`` worker thread gets its own cached instance so
    concurrent threads never share one pipeline.
    """

    pipeline = getattr(_thread_local, "pipeline", None)
    if pipeline is not None:
        return pipeline

    pipeline = _build_pipeline(config.storage_settings)
    if config.default_source_paths:
        base_dir = Path(config.base_dir)
        source_documents = {
            f"batch-source:{derive_document_id(text)}": text
            for text in (
                _read_bounded_text(base_dir / source_path, config.max_document_bytes)
                for source_path in config.default_source_paths
            )
        }
        pipeline.index_source_documents(source_documents)
    _thread_local.pipeline = pipeline
    return pipeline


def _run_pipeline_for_entry(
    *,
    suspicious_text: str,
    source_texts: Mapping[str, str],
    pipeline: PlagiarismPipeline,
    strictness: StrictnessLevel,
    hybrid: bool,
) -> dict[str, Any]:
    verdict = pipeline.check(
        suspicious_document_id=f"batch-suspicious:{derive_document_id(suspicious_text)}",
        suspicious_text=suspicious_text,
        source_documents=source_texts,
        strictness=strictness,
    )
    payload: dict[str, Any] = {
        "document_id": verdict.document_id,
        "source_document_id": verdict.source_document_id,
        "verdict_label": verdict.label.value,
        "probability": float(verdict.probability),
        "should_review": bool(verdict.should_review),
    }
    if hybrid:
        ai_text_head = run_ai_text_head(
            suspicious_text=suspicious_text,
            document_id=verdict.document_id,
        )
        payload["ai_text_label"] = (
            ai_text_head.label.value if ai_text_head.label is not None else None
        )
        payload["ai_text_score"] = float(ai_text_head.ai_generated_score)
    return payload


def process_entry(entry: ManifestEntry, config: WorkerConfig) -> DocOutcome:
    """Process one manifest entry to completion or isolated failure.

    Never raises: this is the batch's per-document failure-isolation
    boundary. A manifest row that failed to parse is reported as an
    immediate, zero-attempt failure without touching the filesystem.
    """

    correlation_id = f"{config.batch_id}:{entry.entry_id}" if config.batch_id else entry.entry_id
    with bind_correlation_id(correlation_id):
        return _process_entry_traced(entry, config)


def _process_entry_traced(entry: ManifestEntry, config: WorkerConfig) -> DocOutcome:
    """Process one entry within an already-bound correlation context."""

    if entry.load_error is not None:
        LOGGER.warning(
            "batch entry rejected before processing",
            extra={"event": "batch_entry_failed", "entry_id": entry.entry_id, "attempts": 0},
        )
        return _failed_outcome(entry.entry_id, attempts=0, error=entry.load_error)

    base_dir = Path(config.base_dir)
    strictness = StrictnessLevel(config.strictness)

    def _attempt() -> dict[str, Any]:
        suspicious_text = _read_bounded_text(
            base_dir / entry.suspicious_path,
            config.max_document_bytes,
        )
        source_paths = entry.source_paths or config.default_source_paths
        if not source_paths:
            raise ValueError("no source documents configured for this entry.")
        source_texts = {
            f"batch-source:{derive_document_id(text)}": text
            for text in (
                _read_bounded_text(base_dir / source_path, config.max_document_bytes)
                for source_path in source_paths
            )
        }
        pipeline = _get_worker_pipeline(config)
        return _run_pipeline_for_entry(
            suspicious_text=suspicious_text,
            source_texts=source_texts,
            pipeline=pipeline,
            strictness=strictness,
            hybrid=config.hybrid,
        )

    result, attempts, error = _run_with_retry(
        _attempt,
        max_retries=config.max_retries,
        backoff_seconds=config.retry_backoff_seconds,
        backoff_multiplier=config.retry_backoff_multiplier,
    )
    if error is not None:
        # Log the error TYPE only (never str(error)) to preserve leak-safety;
        # the type name cannot contain document text.
        LOGGER.warning(
            "batch document failed",
            extra={
                "event": "batch_document_failed",
                "entry_id": entry.entry_id,
                "attempts": attempts,
                "error_type": type(error).__name__,
            },
        )
        return _failed_outcome(
            entry.entry_id,
            attempts=attempts,
            error=f"{type(error).__name__}: {error}",
        )

    assert result is not None  # for type-checkers: error is None => result is set
    LOGGER.info(
        "batch document processed",
        extra={
            "event": "batch_document_succeeded",
            "entry_id": entry.entry_id,
            "attempts": attempts,
            "verdict": result.get("verdict_label"),
            "document_id": result.get("document_id"),
        },
    )
    return DocOutcome(
        entry_id=entry.entry_id,
        status="succeeded",
        attempts=attempts,
        error=None,
        document_id=result.get("document_id"),
        source_document_id=result.get("source_document_id"),
        verdict_label=result.get("verdict_label"),
        probability=result.get("probability"),
        should_review=result.get("should_review"),
        ai_text_label=result.get("ai_text_label"),
        ai_text_score=result.get("ai_text_score"),
    )
