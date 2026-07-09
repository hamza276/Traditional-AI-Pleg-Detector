"""Secure FastAPI wrapper for the plagiarism engine.

By default the scan endpoint runs the real Stage 1-3 pipeline
(``orchestration.PlagiarismPipeline``: MinHash LSH retrieval, RKR-GST exact
tiling, Smith-Waterman local alignment).  Passing ``"engine": "deterministic"``
(or the multipart ``engine`` field) opts into the deterministic token-Jaccard
smoke path (``pipeline_runner.run_deterministic_pipeline``) instead.  The web
layer remains a thin transport adapter either way: request validation, size
enforcement, safe file decoding, non-blocking execution, and sanitised
response shaping, without altering either pipeline's contract.

Production hardening (Phase 7) is layered on via :func:`create_app` and is
entirely default-safe: structured logging + a correlation id per request,
Prometheus metrics on a new ``/metrics`` route, optional OpenTelemetry tracing
(off by default), and opt-in API-key/JWT auth, rate limiting, CORS, and security
headers. With default settings the app behaves exactly as it did before Phase 7:
auth open, rate limiting off, CORS off. The module-level ``app`` is
``create_app()`` with those defaults.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Final, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.middleware.base import BaseHTTPMiddleware

from plagiarism_engine import __version__
from plagiarism_engine.hybrid_pipeline import run_ai_text_head
from plagiarism_engine.observability import (
    bind_correlation_id,
    configure_logging,
    configure_tracing,
    get_correlation_id,
)
from plagiarism_engine.observability import metrics as _metrics
from plagiarism_engine.orchestration import PlagiarismPipeline, derive_document_id
from plagiarism_engine.pipeline_runner import run_deterministic_pipeline
from plagiarism_engine.security import (
    SecurityHeadersMiddleware,
    build_auth_dependency,
    build_cors_kwargs,
    build_rate_limit_dependency,
)
from plagiarism_engine.settings import (
    ObservabilitySettings,
    PlagEngineSettings,
    default_settings,
)
from plagiarism_engine.stage6_ml_fusion import FeatureAggregator, StrictnessLevel
from plagiarism_engine.stage6_ml_fusion.ai_text_head import AiTextHeadResult


LOGGER = logging.getLogger(__name__)

SERVICE_NAME: Final[str] = "plagiarism-engine"
API_VERSION: Final[str] = "v1"
DEFAULT_MAX_INPUT_BYTES: Final[int] = default_settings.web.max_input_bytes
MAX_INPUT_BYTES_ENV: Final[str] = "PLAGIARISM_ENGINE_MAX_INPUT_BYTES"
MAX_REQUEST_BYTES_ENV: Final[str] = "PLAGIARISM_ENGINE_MAX_REQUEST_BYTES"
STRICTNESS_VALUES: Final[tuple[str, str, str]] = ("lenient", "standard", "strict")
ENGINE_VALUES: Final[tuple[str, str]] = ("deterministic", "real")
_REAL_ENGINE_RUNNER_MODE: Final[str] = "real_pipeline"
_DETERMINISTIC_ENGINE_RUNNER_MODE: Final[str] = "deterministic_cli_smoke"
# Header name used on error responses (the success path uses the per-app header
# from ObservabilitySettings; the two default to the same value).
_DEFAULT_CORRELATION_HEADER: Final[str] = default_settings.observability.correlation_header

StrictnessLiteral = Literal["lenient", "standard", "strict"]
EngineLiteral = Literal["deterministic", "real"]


class FeatureSchemaResponse(BaseModel):
    """Public description of the Stage 6 feature schema."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str
    version: str
    feature_count: int
    feature_names: tuple[str, ...]


class HealthResponse(BaseModel):
    """Health and static schema metadata returned by the API."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    service: str
    version: str
    api_version: str
    strictness_levels: tuple[StrictnessLiteral, ...]
    feature_schema: FeatureSchemaResponse
    max_input_bytes: int


class ScanJSONRequest(BaseModel):
    """JSON scan request body.

    Size limits are enforced by the endpoint before this schema is built so
    oversized string inputs can be returned as HTTP 413 instead of generic
    schema errors.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    suspicious_text: str = Field(min_length=1)
    source_texts: list[str] = Field(min_length=1)
    strictness: StrictnessLiteral = "standard"
    engine: EngineLiteral = "real"
    ai_text: bool = False


class AttributionResponse(BaseModel):
    """One model feature attribution in response-safe form."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    stage: str
    raw_value: float
    weight: float
    contribution: float
    direction: str


class ReasonResponse(BaseModel):
    """One human-readable reason derived from feature attribution."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    stage: str
    message: str
    contribution: float
    direction: str


class DiagnosticsResponse(BaseModel):
    """Operational metadata for one scan response."""

    model_config = ConfigDict(extra="forbid")

    runner_mode: str
    package_version: str
    strictness: StrictnessLiteral
    imputed_feature_count: int
    missing_feature_count: int
    feature_count: int
    pipeline_warnings: list[str]
    within_review_margin: bool


class AiTextResponse(BaseModel):
    """Opt-in ai-text ("was this machine-generated") verdict head.

    Untrained scaffolding pending real training data -- see
    ``stage6_ml_fusion.ai_text_head`` and the ``ai_text`` package
    docstrings. Never present in a response unless the request explicitly
    opted in (``ai_text: true``); its absence never changes any other field.
    """

    model_config = ConfigDict(extra="forbid")

    ai_generated_score: float
    label: str | None
    decision_text: str
    abstained: bool
    explanation_summary: str
    reasons: list[ReasonResponse]
    raw_features: dict[str, float]
    model_id: str
    warnings: list[str]


class ScanResponse(BaseModel):
    """Canonical web response for a plagiarism scan."""

    model_config = ConfigDict(extra="forbid")

    verdict: str
    probability: float
    calibrated_probability: float
    should_review: bool
    strictness: StrictnessLiteral
    document_id: str | None
    source_document_id: str | None
    decision_text: str
    explanation_summary: str
    review_note: str | None
    reasons: list[ReasonResponse]
    raw_features: dict[str, float]
    feature_vector: dict[str, float]
    model_id: str
    raw_score: float
    top_attributions: list[AttributionResponse]
    diagnostics: DiagnosticsResponse
    warnings: list[str]

    @model_validator(mode="after")
    def _validate_stage6_feature_vector(self) -> "ScanResponse":
        """Ensure the response carries the complete ordered Stage 6 vector."""

        expected_names = _stage6_feature_names()
        received_names = tuple(self.feature_vector.keys())
        if len(received_names) != len(expected_names):
            raise ValueError("feature_vector length does not match Stage 6 schema.")
        if set(received_names) != set(expected_names):
            raise ValueError("feature_vector keys do not match Stage 6 schema.")
        if self.diagnostics.feature_count != len(expected_names):
            raise ValueError("diagnostic feature_count does not match Stage 6 schema.")
        return self


def _build_lifespan(
    observability: ObservabilitySettings,
) -> Callable[[FastAPI], Any]:
    """Build an ASGI lifespan that configures logging/tracing on startup.

    Runs only when the app is actually served (uvicorn) or when a test enters
    the client as a context manager, so importing the module or constructing a
    ``TestClient`` without ``with`` never reconfigures a host's logging.
    """

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        configure_logging(observability)
        configure_tracing(observability)
        LOGGER.info("plagiarism-engine web app starting", extra={"event": "startup"})
        yield

    return _lifespan


def _build_observability_middleware(
    observability: ObservabilitySettings,
) -> Callable[[Request, Callable[[Request], Any]], Any]:
    """Build the correlation-id + request-metrics middleware dispatch."""

    correlation_header = observability.correlation_header

    async def _dispatch(request: Request, call_next: Callable[[Request], Any]) -> Response:
        incoming = request.headers.get(correlation_header)
        with bind_correlation_id(incoming) as correlation_id:
            # Stash the bound id on the request's (shared) scope state so the
            # unhandled-exception (500) handler can still echo the same
            # X-Correlation-ID. That handler runs in Starlette's OUTER
            # ServerErrorMiddleware, after this context has already unwound, so
            # get_correlation_id() would otherwise be None exactly on failures.
            request.state.correlation_id = correlation_id
            start = time.perf_counter()
            try:
                response = await call_next(request)
            except Exception as exc:  # noqa: BLE001 - metrics only; never logs text.
                _metrics.record_error(component="web", error_type=type(exc).__name__)
                _metrics.observe_http_request(
                    method=request.method,
                    route=_route_label(request),
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    duration_seconds=time.perf_counter() - start,
                )
                raise
            _metrics.observe_http_request(
                method=request.method,
                route=_route_label(request),
                status=response.status_code,
                duration_seconds=time.perf_counter() - start,
            )
            response.headers[correlation_header] = correlation_id
            return response

    return _dispatch


def _route_label(request: Request) -> str:
    """Return the templated route path for low-cardinality metric labels.

    Requests that match no route (e.g. 404s) carry no ``scope["route"]``; using
    the raw request path here would let an attacker mint an unbounded number of
    ``route`` label series on the HTTP metrics by hitting unique unknown paths.
    Collapse every unmatched request onto a single fixed sentinel instead.
    """

    route = request.scope.get("route")
    return getattr(route, "path", None) or "<unmatched>"


async def metrics_endpoint(_request: Request) -> Response:
    """Expose the Prometheus exposition format (no-op text if the dep is absent)."""

    body, content_type = _metrics.render_latest()
    return Response(content=body, media_type=content_type)


async def enforce_total_request_size(request: Request, call_next: Any) -> Any:
    """Reject obviously oversized HTTP bodies before endpoint processing.

    The default total request cap equals the per-input cap.  Deployments that
    intentionally accept multiple near-limit source files can raise
    ``PLAGIARISM_ENGINE_MAX_REQUEST_BYTES`` while the per-input checks remain
    fixed by ``PLAGIARISM_ENGINE_MAX_INPUT_BYTES``.
    """

    if request.method in {"POST", "PUT", "PATCH"}:
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                request_bytes = int(content_length)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid Content-Length header.",
                ) from exc
            if request_bytes > _max_request_bytes():
                return _error_response(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Payload too large.",
                )
    return await call_next(request)


async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    """Return sanitised HTTP errors without echoing user payloads."""

    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return _error_response(
        status_code=exc.status_code,
        detail=detail,
        headers=getattr(exc, "headers", None),
    )


async def request_validation_exception_handler(
    _request: Request,
    _exc: RequestValidationError,
) -> JSONResponse:
    """Return a generic 422 body without raw Pydantic input echoes."""

    return _error_response(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail="Invalid request payload.",
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Contain unexpected failures without exposing internals or document text."""

    LOGGER.error(
        "Unhandled web exception type=%s path=%s",
        type(exc).__name__,
        request.url.path,
    )
    return _error_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Internal server error.",
        correlation_id=_correlation_id_from_request(request),
    )


def _correlation_id_from_request(request: Request) -> str | None:
    """Recover the request's bound correlation id after its context has exited.

    On an unhandled 500 the observability middleware's ``bind_correlation_id``
    block has already unwound by the time Starlette's outer ``ServerErrorMiddleware``
    invokes this handler, so ``get_correlation_id()`` is ``None``. The middleware
    stashes the resolved id on ``request.state`` (shared scope state) precisely so
    it survives here, preserving the incoming-header-else-generated precedence.
    """

    return getattr(request.state, "correlation_id", None) or get_correlation_id()


async def health() -> HealthResponse:
    """Return service health plus deterministic Stage 6 schema metadata."""

    return HealthResponse(
        status="ok",
        service=SERVICE_NAME,
        version=__version__,
        api_version=API_VERSION,
        strictness_levels=STRICTNESS_VALUES,
        feature_schema=_feature_schema_response(),
        max_input_bytes=_max_input_bytes(),
    )


async def scan(request: Request) -> ScanResponse | JSONResponse:
    """Scan JSON text or multipart text files using the selected engine.

    When the request opts in with ``"ai_text": true`` (JSON) or an
    ``ai_text`` multipart field, the response also carries an ``ai_text``
    key (see :class:`AiTextResponse`) alongside the unchanged plagiarism
    fields, returned as a plain ``JSONResponse`` so ``response_model``
    validation/filtering (correctly scoped to :class:`ScanResponse`) does
    not reject the extra key. When not opted in (the default), the response
    is the exact same validated ``ScanResponse`` as before this field
    existed.
    """

    content_type = request.headers.get("content-type", "").casefold()
    if "multipart/form-data" in content_type:
        suspicious_text, source_texts, strictness, engine, ai_text = (
            await _parse_multipart_scan(request)
        )
    elif "application/json" in content_type or not content_type:
        suspicious_text, source_texts, strictness, engine, ai_text = (
            await _parse_json_scan(request)
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported media type.",
        )

    if engine == "real":
        verdict = await asyncio.to_thread(
            _run_real_pipeline,
            suspicious_text=suspicious_text,
            source_texts=tuple(source_texts),
            strictness=strictness,
        )
        runner_mode = _REAL_ENGINE_RUNNER_MODE
    else:
        verdict = await asyncio.to_thread(
            run_deterministic_pipeline,
            suspicious_text=suspicious_text,
            source_texts=tuple(source_texts),
            strictness=strictness,
        )
        runner_mode = _DETERMINISTIC_ENGINE_RUNNER_MODE
    response = _build_scan_response(verdict=verdict, runner_mode=runner_mode)
    if not ai_text:
        return response

    ai_text_head = await asyncio.to_thread(
        run_ai_text_head,
        suspicious_text=suspicious_text,
        document_id=verdict.document_id,
    )
    payload = response.model_dump()
    payload["ai_text"] = _build_ai_text_response(ai_text_head).model_dump()
    return JSONResponse(content=payload)


def create_app(*, settings: PlagEngineSettings | None = None) -> FastAPI:
    """Assemble the FastAPI application from settings.

    With default settings the returned app is behaviorally identical to the
    pre-Phase-7 app; every hardening feature is opt-in via its settings flag.

    Args:
        settings: Full settings override (used by tests to exercise auth,
            rate limiting, CORS, and metrics toggles). Defaults to the shared
            ``default_settings`` singleton.
    """

    resolved = settings or default_settings
    observability = resolved.observability
    security = resolved.security

    app = FastAPI(
        title="Plagiarism Detection Engine",
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=_build_lifespan(observability),
    )

    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, request_validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    auth_dependency = build_auth_dependency(security)
    rate_limit_dependency = build_rate_limit_dependency(
        security, storage_settings=resolved.storage
    )

    app.add_api_route(
        "/api/v1/health",
        health,
        methods=["GET"],
        response_model=HealthResponse,
    )
    app.add_api_route(
        "/api/v1/scan",
        scan,
        methods=["POST"],
        response_model=ScanResponse,
        dependencies=[Depends(auth_dependency), Depends(rate_limit_dependency)],
    )
    if observability.metrics_enabled:
        metrics_dependencies = (
            [Depends(auth_dependency)] if observability.metrics_require_auth else []
        )
        app.add_api_route(
            observability.metrics_path,
            metrics_endpoint,
            methods=["GET"],
            include_in_schema=False,
            dependencies=metrics_dependencies,
        )

    # Middleware is added inner-first so execution is (outer -> inner):
    # CORS -> observability(correlation+metrics) -> security-headers -> size-limit.
    app.add_middleware(BaseHTTPMiddleware, dispatch=enforce_total_request_size)
    if security.security_headers_enabled:
        app.add_middleware(SecurityHeadersMiddleware, security=security)
    app.add_middleware(
        BaseHTTPMiddleware, dispatch=_build_observability_middleware(observability)
    )
    cors_kwargs = build_cors_kwargs(security)
    if cors_kwargs is not None:
        app.add_middleware(CORSMiddleware, **cors_kwargs)

    return app


def _run_real_pipeline(
    *,
    suspicious_text: str,
    source_texts: tuple[str, ...],
    strictness: StrictnessLevel,
) -> Any:
    """Run the real Stage 1-3 pipeline for one web scan request.

    Document ids are content-addressed (SHA-256 based) and namespaced by role
    so a suspicious text byte-identical to a source text never collides with
    it in the retrieval index.
    """

    source_documents = {
        f"web-source:{derive_document_id(text)}": text for text in source_texts
    }
    pipeline = PlagiarismPipeline()
    return pipeline.check(
        suspicious_document_id=f"web-suspicious:{derive_document_id(suspicious_text)}",
        suspicious_text=suspicious_text,
        source_documents=source_documents,
        strictness=strictness,
    )


async def _parse_json_scan(
    request: Request,
) -> tuple[str, tuple[str, ...], StrictnessLevel, str, bool]:
    """Parse and validate a JSON scan request."""

    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid JSON payload.",
        ) from exc
    if not isinstance(payload, Mapping):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid request payload.",
        )
    _validate_json_payload_sizes(payload)
    try:
        parsed = ScanJSONRequest.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid request payload.",
        ) from exc

    return (
        parsed.suspicious_text,
        tuple(parsed.source_texts),
        _parse_strictness(parsed.strictness),
        parsed.engine,
        parsed.ai_text,
    )


async def _parse_multipart_scan(
    request: Request,
) -> tuple[str, tuple[str, ...], StrictnessLevel, str, bool]:
    """Parse and validate a multipart scan request."""

    try:
        form = await request.form()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid multipart payload.",
        ) from exc

    suspicious_upload = form.get("suspicious_file")
    source_uploads = form.getlist("source_files")
    strictness_value = form.get("strictness", "standard")
    engine_value = form.get("engine", "real")
    ai_text_value = form.get("ai_text", "false")

    if not isinstance(suspicious_upload, StarletteUploadFile):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="suspicious_file is required.",
        )
    if not source_uploads or any(
        not isinstance(upload, StarletteUploadFile) for upload in source_uploads
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one source_file is required.",
        )
    if not isinstance(strictness_value, str):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid strictness value.",
        )
    if not isinstance(engine_value, str):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid engine value.",
        )
    if not isinstance(ai_text_value, str):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid ai_text value.",
        )

    max_bytes = _max_input_bytes()
    suspicious_text = await _read_upload_text_limited(
        suspicious_upload,
        field_name="suspicious_file",
        max_bytes=max_bytes,
    )
    source_texts = [
        await _read_upload_text_limited(
            upload,
            field_name="source_files",
            max_bytes=max_bytes,
        )
        for upload in source_uploads
    ]
    return (
        suspicious_text,
        tuple(source_texts),
        _parse_strictness(strictness_value),
        _parse_engine(engine_value),
        _parse_bool_field(ai_text_value),
    )


async def _read_upload_text_limited(
    upload: StarletteUploadFile,
    *,
    field_name: str,
    max_bytes: int,
) -> str:
    """Read one UTF-8 upload with a hard byte limit."""

    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Payload too large.",
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"{field_name} must be UTF-8 text.",
        ) from exc
    if not text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"{field_name} must not be empty.",
        )
    return text


def _validate_json_payload_sizes(payload: Mapping[str, object]) -> None:
    """Reject oversized JSON string inputs with HTTP 413."""

    max_bytes = _max_input_bytes()
    suspicious = payload.get("suspicious_text")
    if isinstance(suspicious, str):
        _validate_text_input_size(suspicious, max_bytes=max_bytes)
    sources = payload.get("source_texts")
    if isinstance(sources, Sequence) and not isinstance(sources, (str, bytes, bytearray)):
        for source_text in sources:
            if isinstance(source_text, str):
                _validate_text_input_size(source_text, max_bytes=max_bytes)


def _validate_text_input_size(text: str, *, max_bytes: int) -> None:
    """Reject one text field if its UTF-8 byte length exceeds the limit."""

    if len(text.encode("utf-8")) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Payload too large.",
        )


def _parse_strictness(value: str) -> StrictnessLevel:
    """Parse strictness and reject non-contract values such as BALANCED."""

    try:
        return StrictnessLevel(value)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid strictness value.",
        ) from exc


def _parse_engine(value: str) -> str:
    """Parse and validate the engine selector for multipart requests."""

    if value not in ENGINE_VALUES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid engine value.",
        )
    return value


def _parse_bool_field(value: str) -> bool:
    """Parse a multipart string field ('true'/'1'/'yes', case-insensitive) as a bool."""

    return value.strip().casefold() in {"true", "1", "yes"}


def _build_scan_response(*, verdict: Any, runner_mode: str) -> ScanResponse:
    """Convert a Stage 6 verdict into a response-model-validated payload."""

    schema_names = tuple(str(name) for name in verdict.feature_vector.schema.feature_names)
    values = np.asarray(verdict.feature_vector.values, dtype=np.float32)
    feature_vector = {
        name: _rounded_float(values[index])
        for index, name in enumerate(schema_names)
    }

    reasons = [
        ReasonResponse(
            feature=str(reason.feature_name),
            stage=str(reason.stage.value),
            message=str(reason.message),
            contribution=_rounded_float(reason.contribution),
            direction=str(reason.direction),
        )
        for reason in verdict.explanation.reasons
    ]
    attributions = [
        AttributionResponse(
            feature=str(attribution.feature_name),
            stage=str(attribution.stage.value),
            raw_value=_rounded_float(attribution.raw_value),
            weight=_rounded_float(attribution.weight),
            contribution=_rounded_float(attribution.contribution),
            direction=str(attribution.direction),
        )
        for attribution in verdict.prediction.attributions[:10]
    ]
    raw_features = {
        str(key): _rounded_float(value)
        for key, value in sorted(verdict.raw_features.items(), key=lambda item: str(item[0]))
    }

    return ScanResponse(
        verdict=str(verdict.label.value),
        probability=_rounded_float(verdict.probability),
        calibrated_probability=_rounded_float(verdict.decision.probability),
        should_review=bool(verdict.should_review),
        strictness=verdict.strictness.value,
        document_id=verdict.document_id,
        source_document_id=verdict.source_document_id,
        decision_text=str(verdict.decision.decision_text),
        explanation_summary=str(verdict.explanation.summary),
        review_note=verdict.explanation.review_note,
        reasons=reasons,
        raw_features=raw_features,
        feature_vector=feature_vector,
        model_id=str(verdict.prediction.model_id),
        raw_score=_rounded_float(verdict.prediction.raw_score),
        top_attributions=attributions,
        diagnostics=DiagnosticsResponse(
            runner_mode=runner_mode,
            package_version=__version__,
            strictness=verdict.strictness.value,
            imputed_feature_count=int(verdict.feature_vector.imputed_mask.sum()),
            missing_feature_count=int(verdict.feature_vector.missing_mask.sum()),
            feature_count=len(schema_names),
            pipeline_warnings=[str(warning) for warning in verdict.warnings],
            within_review_margin=bool(verdict.decision.within_review_margin),
        ),
        warnings=[str(warning) for warning in verdict.warnings],
    )


def _build_ai_text_response(ai_text_head: AiTextHeadResult) -> AiTextResponse:
    """Convert an AiTextHeadResult into a response-model-validated payload.

    Untrained scaffolding: see ``stage6_ml_fusion.ai_text_head`` and the
    ``ai_text`` package docstrings -- never an accuracy claim.
    """

    reasons = [
        ReasonResponse(
            feature=str(reason.feature_name),
            stage=str(reason.stage.value),
            message=str(reason.message),
            contribution=_rounded_float(reason.contribution),
            direction=str(reason.direction),
        )
        for reason in ai_text_head.explanation.reasons
    ]
    raw_features = {
        str(key): _rounded_float(value)
        for key, value in sorted(
            ai_text_head.raw_features.items(), key=lambda item: str(item[0])
        )
    }
    return AiTextResponse(
        ai_generated_score=_rounded_float(ai_text_head.ai_generated_score),
        label=ai_text_head.label.value if ai_text_head.label is not None else None,
        decision_text=str(ai_text_head.decision_text),
        abstained=bool(ai_text_head.abstained),
        explanation_summary=str(ai_text_head.explanation.summary),
        reasons=reasons,
        raw_features=raw_features,
        model_id=str(ai_text_head.prediction.model_id),
        warnings=[str(warning) for warning in ai_text_head.warnings],
    )


def _feature_schema_response() -> FeatureSchemaResponse:
    """Return a response-safe Stage 6 schema descriptor."""

    schema = FeatureAggregator.default_schema()
    return FeatureSchemaResponse(
        schema_id=schema.schema_id,
        version=schema.version,
        feature_count=len(schema.features),
        feature_names=schema.feature_names,
    )


def _stage6_feature_names() -> tuple[str, ...]:
    """Return the stable ordered default Stage 6 feature names."""

    return FeatureAggregator.default_schema().feature_names


def _max_input_bytes() -> int:
    """Return the configured per-input byte limit."""

    return _positive_int_env(MAX_INPUT_BYTES_ENV, DEFAULT_MAX_INPUT_BYTES)


def _max_request_bytes() -> int:
    """Return the configured total HTTP request byte limit."""

    return _positive_int_env(MAX_REQUEST_BYTES_ENV, _max_input_bytes())


def _positive_int_env(name: str, default: int) -> int:
    """Parse a positive integer environment variable with a safe fallback."""

    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _rounded_float(value: object, *, digits: int = 6) -> float:
    """Coerce a finite numeric value to a rounded response float."""

    if isinstance(value, (np.integer,)):
        output = float(int(value))
    elif isinstance(value, (np.floating,)):
        output = float(value)
    elif isinstance(value, (int, float)):
        output = float(value)
    else:
        output = float(value)
    if not math.isfinite(output):
        raise ValueError("response contains a non-finite numeric value.")
    return round(output, digits)


def _error_response(
    *,
    status_code: int,
    detail: str,
    headers: Mapping[str, str] | None = None,
    correlation_id: str | None = None,
) -> JSONResponse:
    """Build a compact sanitised error response.

    Any headers attached to the originating ``HTTPException`` (e.g.
    ``WWW-Authenticate`` on a 401, ``Retry-After`` on a 429) are passed
    through, and the correlation id is echoed so error responses remain
    traceable. Callers whose correlation context is still active (413/422/4xx
    handlers) rely on the ``get_correlation_id()`` fallback; the 500 handler,
    which runs after that context has unwound, passes ``correlation_id``
    explicitly so the failure response carries the same id as success ones.
    """

    response_headers: dict[str, str] = dict(headers) if headers else {}
    resolved_correlation_id = correlation_id or get_correlation_id()
    if resolved_correlation_id is not None:
        response_headers.setdefault(_DEFAULT_CORRELATION_HEADER, resolved_correlation_id)
    return JSONResponse(
        status_code=status_code,
        content={"detail": detail},
        headers=response_headers or None,
    )


app = create_app()


__all__ = [
    "app",
    "create_app",
    "health",
    "scan",
    "metrics_endpoint",
    "AiTextResponse",
    "HealthResponse",
    "ScanJSONRequest",
    "ScanResponse",
]
