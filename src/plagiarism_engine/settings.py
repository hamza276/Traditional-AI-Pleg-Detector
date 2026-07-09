"""Centralized, env-overridable configuration for the plagiarism engine.

This module is a pure relocation of default values that were previously
hardcoded as constructor keyword defaults scattered across the six stage
packages. No default value here differs from its historical hardcoded
counterpart; only its storage location changed.

Every setting is overridable via an environment variable using the prefix
``PLAGENGINE_`` and the nested delimiter ``__``, e.g.::

    PLAGENGINE_STAGE2__MIN_MATCH_LEN=12

Stage classes source a parameter's default from a settings instance only
when the caller omits that argument (or passes it as ``None``); an explicit
non-``None`` argument always wins. Callers that need isolated overrides
(e.g. tests) should construct a fresh ``PlagEngineSettings()`` -- which
re-reads the environment -- and inject the relevant stage settings object
into the target constructor, rather than mutating the shared
``default_settings`` singleton in place.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Stage1Settings(BaseModel):
    """Defaults for stage1_ingestion_retrieval components."""

    # TextIngestor
    normalization_version: str = "stage1.v1"

    # UnicodeWordTokenizer
    casefold: bool = False

    # SlidingWindowChunker
    chunk_size: int = 500
    overlap: int = 100

    # WinnowingFingerprinter (hash_seed is namespaced to avoid colliding
    # with MinHashLSHRetriever.hash_seed below, which is an independent knob)
    winnowing_hash_seed: int = 13
    min_idf_weight: float = 0.0
    default_idf_weight: float = 1.0

    # WinnowingFingerprinter has no built-in settings fallback for k/window_size
    # (both are required constructor args); these defaults are sourced by
    # orchestration.plagiarism_pipeline when it constructs the fingerprinter.
    winnowing_k: int = 5
    winnowing_window_size: int = 4

    # MinHashLSHRetriever
    num_perm: int = 128
    threshold: float = 0.5
    num_bands: int = 32
    hash_seed: int = 13
    namespace: str = "default"
    # Hard cap on candidates scored (loaded + Jaccard-estimated) per query,
    # applied before the expensive per-candidate comparison loop so a
    # boilerplate/hot LSH bucket cannot trigger unbounded work.
    max_candidates_per_query: int = 1_000

    # orchestration.plagiarism_pipeline.PlagiarismPipeline
    retrieval_limit_per_chunk: int = 10


class Stage2Settings(BaseModel):
    """Defaults for stage2_candidate_verification components."""

    # RKRGSTEngine
    min_match_len: int = 8
    max_window_tokens: int = 128
    max_sequence_tokens: int = 50_000
    max_hash_bucket_size: int = 128
    max_match_candidates_per_pass: int = 200_000
    max_tiles: int = 50_000
    base: int = 257

    # BoundaryAwareChunkStitcher (max_window_tokens is namespaced to avoid
    # colliding with RKRGSTEngine.max_window_tokens above, a distinct knob)
    stitcher_max_chunks_per_stitch: int = 512
    stitcher_max_window_tokens: int = 50_000

    # StaticIDFWeighter
    common_idf_threshold: float = 1.0
    rare_idf_threshold: float = 3.0
    decisive_fraction: float = 0.70
    suppress_common_matches: bool = True
    rare_decay: float = 1.0
    mixed_decay: float = 0.985
    common_decay: float = 0.90
    unknown_decay: float = 0.95
    min_structural_weight: float = 0.05

    # VerificationComposer
    max_candidates_per_pair: int = 1_000
    max_window_pairs_per_pair: int = 256

    @model_validator(mode="after")
    def _validate_window_caps(self) -> "Stage2Settings":
        # A stitched window may contain up to ``stitcher_max_window_tokens``
        # tokens, but RKR-GST rejects any window whose token count exceeds
        # ``max_sequence_tokens``. Keeping the stitcher cap within the sequence
        # cap guarantees every window the stitcher can emit is verifiable, so an
        # invalid relationship is caught here at settings-load time rather than
        # surfacing as an uncaught error mid-verification. The defaults are
        # equal, which is valid.
        if self.stitcher_max_window_tokens > self.max_sequence_tokens:
            raise ValueError(
                "stitcher_max_window_tokens "
                f"({self.stitcher_max_window_tokens}) must not exceed "
                f"max_sequence_tokens ({self.max_sequence_tokens}); a stitched "
                "window larger than the RKR-GST sequence cap could never be "
                "verified."
            )
        return self


class Stage3Settings(BaseModel):
    """Defaults for stage3_local_alignment components."""

    # SubstitutionMatrix
    exact_match_score: float = 2.0
    mismatch_penalty: float = -1.0
    allow_subword_similarity: bool = True
    subword_jaccard_threshold: float = 0.45
    soft_match_score: float = 1.0
    symmetric: bool = True
    casefold_subword: bool = True
    # Bounds a per-instance LRU cache of decision() results keyed by
    # (left_token, right_token); decision() is a pure function of its
    # arguments given a fixed instance, so caching is behavior-preserving.
    # This is the dominant per-cell cost in the Smith-Waterman DP hot loop
    # (subword n-gram Jaccard for every mismatching pair), and real text
    # repeats common tokens heavily, so caching gives a large speedup.
    decision_cache_max_size: int = 100_000

    # LocalAlignmentEngine
    gap_open: float = -2.0
    gap_extend: float = -0.5
    max_dp_cells: int = 2_000_000
    max_rolling_cells: int = 50_000_000
    default_band_width: int = 64

    # AnchorDrivenWindowBuilder (max_windows_per_pair is namespaced to avoid
    # colliding with AlignmentOrchestrator.max_windows_per_pair below)
    flank_ratio: float = 0.50
    min_flank_tokens: int = 8
    max_flank_tokens: int = 128
    max_anchors_per_pair: int = 10_000
    window_builder_max_windows_per_pair: int = 2_000

    # SyntacticTreeDistanceEngine
    max_exact_ted_nodes: int = 256
    max_total_nodes: int = 100_000
    use_structural_hash_for_fallback: bool = True

    # AlignmentOrchestrator
    trigger_syntax_min_alignment_similarity: float = 0.65
    band_width: int | None = None
    max_windows_per_pair: int = 1_000


class Stage4Settings(BaseModel):
    """Defaults for stage4_semantic_search components."""

    # EmbeddingCacheKeyBuilder
    cache_namespace: str = "plagiarism_engine:stage4:embedding"
    cache_digest_algorithm: str = "sha256"

    # DeterministicHashingEncoder
    encoder_dimension: int = 384

    # VectorEmbeddingEngine
    model_id: str = "deterministic-hashing-encoder"
    use_cache: bool = True
    normalize_vectors: bool = True
    max_items_per_batch: int = 64
    max_total_chars_per_batch: int = 32_000
    max_batch_tokens: int = 4_096

    # LocalVectorIndex
    vector_index_normalize_input: bool = True
    max_matrix_cells: int = 50_000_000

    # LanguagePairThresholdPolicy
    calibration_default_scale: float = 1.0
    calibration_default_bias: float = 0.0
    calibration_default_threshold: float = 0.70
    calibration_unknown_language_code: str = "und"
    calibration_clamp_scores: bool = True

    # MultiGranularFrameSplitter
    segmentation_mode: str = "sentence"
    sliding_window_tokens: int = 96
    sliding_window_stride: int = 48
    min_segment_tokens: int = 3
    max_segments_per_scope: int = 10_000

    # SemanticSearchOrchestrator
    top_k: int = 5
    raw_prefetch_multiplier: int = 4
    min_raw_similarity: float | None = None
    max_segments_per_side: int = 20_000

    # VectorEmbeddingEngine default-encoder backend selection. "hashing" keeps
    # the deterministic offline mock; "sentence_transformer" selects the real
    # bi-encoder. Only consulted when a caller does not inject an encoder.
    encoder_backend: str = "hashing"
    sentence_transformer_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    sentence_transformer_device: str = "cpu"

    # LocalVectorIndex backend selection. "numpy_exact" keeps the deterministic
    # brute-force dot product; "hnsw" selects the approximate nearest-neighbor
    # HNSW index (faiss.IndexHNSWFlat) for the search() retrieval path.
    vector_index_backend: str = "numpy_exact"
    hnsw_space: str = "cosine"
    hnsw_ef_construction: int = 200
    hnsw_m: int = 16
    hnsw_ef_search: int = 50
    hnsw_max_elements: int = 200_000

    # PlagiarismPipeline Stage 4 wiring (orchestration.plagiarism_pipeline)
    max_source_documents_per_semantic_scan: int = 50


class Stage5Settings(BaseModel):
    """Defaults for stage5_stylometry ``StylometryConfig`` scalar fields."""

    target_window_tokens: int = 300
    window_stride_tokens: int = 150
    min_window_tokens: int = 120
    min_document_tokens: int = 500
    anomaly_threshold: float = 3.5
    high_anomaly_threshold: float = 5.0
    min_covariance_windows: int = 12
    covariance_regularization: float = 1e-3
    min_feature_confidence: float = 0.50
    author_match_threshold: float = 0.75


_RULESET_DEFAULT_FEATURE_WEIGHTS: dict[str, float] = {
    "stage1_max_lsh_similarity": 0.60,
    "stage1_mean_lsh_similarity": 0.35,
    "stage2_exact_tile_count": 0.45,
    "stage2_exact_token_count": 0.70,
    "stage2_weighted_exact_token_count": 0.80,
    "stage2_max_tile_len": 0.55,
    "stage2_suspicious_window_coverage": 1.35,
    "stage2_source_window_coverage": 1.05,
    "stage2_max_stage1_similarity": 0.60,
    "stage3_max_alignment_similarity": 1.25,
    "stage3_mean_alignment_similarity": 0.95,
    "stage3_exact_match_count": 0.35,
    "stage3_soft_match_count": 0.20,
    "stage3_mean_gap_density": -0.25,
    "stage3_mean_syntax_similarity": 0.45,
    "stage4_calibrated_match_count": 0.30,
    "stage4_max_raw_similarity": 0.75,
    "stage4_mean_topk_calibrated_similarity": 1.20,
    "stage4_semantic_coverage": 1.05,
    "stage5_max_anomaly_score": 0.55,
    "stage5_mean_anomaly_score": 0.35,
    "stage5_anomalous_window_count": 0.35,
    "stage5_author_match_confidence": -0.85,
    "stage5_stylometry_excluded_token_ratio": 0.10,
    "stage5_stylometry_feature_confidence_mean": -0.15,
}


_AI_TEXT_RULESET_DEFAULT_FEATURE_WEIGHTS: dict[str, float] = {
    # Part A's own combined heuristic estimate is the dominant input; the raw
    # constituent signals get smaller supporting weights so their
    # attributions still surface in explanations. All weights here are
    # untrained placeholders pending real labeled training data -- see
    # ``plagiarism_engine.stage6_ml_fusion.ai_text_head``.
    "ai_text_heuristic_probability": 3.0,
    "ai_text_perplexity_zscore": 0.5,
    "ai_text_burstiness_signal": 0.4,
    "ai_text_binoculars_signal": 0.8,
    "ai_text_stylometry_signal": 0.3,
    "ai_text_confidence": 0.0,
}


class Stage6Settings(BaseModel):
    """Defaults for stage6_ml_fusion components."""

    # ExplanationMapper
    max_reasons: int = 8

    # FeatureAggregator
    clip_out_of_range: bool = True

    # RulesetFusionEngine
    ruleset_bias: float = -2.20
    ruleset_model_id: str = "stage6.ruleset_fusion.v1"
    ruleset_default_feature_weight_fallback: float = 0.05
    ruleset_default_feature_weights: dict[str, float] = Field(
        default_factory=lambda: dict(_RULESET_DEFAULT_FEATURE_WEIGHTS)
    )

    # TreeEnsembleFusionEngine
    tree_ensemble_bias: float = -2.00
    tree_ensemble_model_id: str = "stage6.dummy_tree_ensemble.v1"

    # AiTextVerdictGenerator (additive ai-text verdict head; see
    # stage6_ml_fusion.ai_text_head). Entirely separate schema/fusion engine
    # from the plagiarism ruleset above -- never consulted by VerdictGenerator.
    ai_text_ruleset_bias: float = -1.5
    ai_text_ruleset_model_id: str = "stage6.ai_text_ruleset_fusion.v1"
    ai_text_ruleset_default_feature_weight_fallback: float = 0.0
    ai_text_ruleset_default_feature_weights: dict[str, float] = Field(
        default_factory=lambda: dict(_AI_TEXT_RULESET_DEFAULT_FEATURE_WEIGHTS)
    )


class LanguageDetectionSettings(BaseModel):
    """Defaults for cross-stage language detection performed at ingestion."""

    backend: str = "langid"
    unknown_language_code: str = "und"
    # Documents shorter than this many characters are tagged unknown_language_code
    # instead of trusting an unreliable detection on too little text.
    min_text_length: int = 20


_AI_TEXT_DEFAULT_HEURISTIC_FEATURE_WEIGHTS: dict[str, float] = {
    # All four signals are defined (see heuristic_fusion.py) so that a
    # HIGHER value means "more consistent with machine-generated text" under
    # this heuristic's stated assumptions -- so every weight here is
    # positive by construction, not independently tuned per-sign.
    "ai_text_perplexity_zscore": 0.35,
    "ai_text_burstiness_signal": 0.25,
    "ai_text_binoculars_signal": 0.90,
    "ai_text_stylometry_signal": 0.15,
}


class AiTextSettings(BaseModel):
    """Defaults for the ``ai_text`` machine-generated-text detection package.

    This entire group is additive scaffolding for a phase with NO GPU and NO
    labeled training data available yet. Every backend defaults to a
    deterministic, offline mock; every weight/bias below is an explicitly
    untrained heuristic placeholder, not a calibrated model parameter. See
    ``plagiarism_engine.ai_text`` package docstrings for the honesty
    disclaimers this settings group backs.
    """

    # Cross-cutting cost/reliability bounds.
    min_tokens_for_scoring: int = 20
    max_tokens_for_scoring: int = 256
    confidence_token_reference: int = 200

    # PerplexityScorer backend selection. "mock" (default) is a deterministic,
    # offline, no-weights stand-in; "causal_lm" selects the real, lazily
    # loaded Hugging Face causal LM (only imports transformers/torch when
    # actually used).
    perplexity_backend: str = "mock"
    causal_lm_model_id: str = "distilgpt2"
    causal_lm_device: str = "cpu"

    # ZeroShotDetector (Binoculars-style cross-perplexity) backend selection.
    zero_shot_backend: str = "mock"
    binoculars_observer_model_id: str = "distilgpt2"
    binoculars_performer_model_id: str = "distilgpt2"

    # Rough reference scales used only to normalize raw signals into a
    # roughly [-1, 1] range before weighting -- NOT calibrated thresholds.
    perplexity_reference: float = 40.0
    burstiness_reference: float = 1.5

    # Part A's own untrained heuristic fusion (ai_text.heuristic_fusion).
    heuristic_model_id: str = "ai_text.untrained_heuristic.v1"
    heuristic_bias: float = 0.0
    heuristic_default_feature_weight_fallback: float = 0.0
    heuristic_feature_weights: dict[str, float] = Field(
        default_factory=lambda: dict(_AI_TEXT_DEFAULT_HEURISTIC_FEATURE_WEIGHTS)
    )


class PipelineRunnerSettings(BaseModel):
    """Defaults for the deterministic CLI/web smoke pipeline (pipeline_runner.py)."""

    # Cap applied to each side before the longest-common-run DP so a large
    # file cannot force unbounded comparison cost. The DP itself is
    # numpy-vectorized (row-wise) rather than a pure-Python nested loop.
    max_longest_common_run_tokens: int = 2_000


class BatchSettings(BaseModel):
    """Defaults for the ``batch`` package (fault-isolated batch processing)."""

    # Worker pool (concurrent.futures). "thread" avoids multiprocessing
    # spawn/pickling overhead and is the safe default; "process" selects
    # ProcessPoolExecutor for CPU-bound fan-out on platforms where that
    # overhead is acceptable.
    worker_count: int = 4
    worker_backend: str = "thread"

    # Per-document safety bound. Oversized documents are isolated as failed
    # rather than read into memory.
    max_document_bytes: int = 5_000_000

    # Retry (with exponential backoff) applied only to transient errors
    # (e.g. a Redis connection hiccup), never to malformed-input errors.
    max_retries: int = 2
    retry_backoff_seconds: float = 0.5
    retry_backoff_multiplier: float = 2.0

    # Checkpoint/resume
    checkpoint_flush_every: int = 1


class StorageSettings(BaseModel):
    """Defaults for persistent storage backend selection.

    Both backend selectors default to ``"memory"`` (the existing in-memory
    implementations), so nothing changes for an installation that does not
    explicitly opt in. Redis client modules are imported lazily by the
    backends themselves only when a ``"redis"`` selection is actually
    constructed -- this settings group never imports ``redis``.
    """

    # Backend selection: "memory" | "redis"
    retrieval_backend: str = "memory"
    embedding_cache_backend: str = "memory"

    # Redis connection, consulted only when a backend above is "redis".
    redis_url: str = "redis://localhost:6379/0"
    redis_socket_timeout_seconds: float = 2.0
    redis_key_prefix: str = "plagiarism_engine"

    # Retrieval signature/metadata TTL. None preserves the in-memory
    # backend's implicit process-lifetime retention (no expiry).
    retrieval_ttl_seconds: int | None = None

    # Embedding cache bounds, applied to both the in-memory and Redis
    # embedding cache backends.
    embedding_cache_max_size: int = 10_000
    embedding_cache_ttl_seconds: int | None = 86_400


class CLISettings(BaseModel):
    """Defaults for the CLI entrypoint (cli.py)."""

    max_file_bytes: int = 1_000_000


class WebSettings(BaseModel):
    """Defaults for the FastAPI web layer (web.py)."""

    max_input_bytes: int = 1_000_000


class ObservabilitySettings(BaseModel):
    """Defaults for structured logging, Prometheus metrics, and OTel tracing.

    Every knob here is additive and default-safe. Structured logging is only
    installed when an entrypoint explicitly calls ``configure_logging`` (the
    library never reconfigures a host application's logging on import); the
    ``/metrics`` endpoint is a brand-new route that never alters any existing
    response; and tracing is OFF by default and a pure no-op unless it is both
    enabled here and the OpenTelemetry SDK happens to be installed (so CI never
    needs a collector).
    """

    # -- Structured logging ---------------------------------------------------
    log_level: str = "INFO"
    # "json" emits one JSON object per line (production default); "text" keeps
    # a human-friendly single-line format for local development.
    log_format: str = "json"
    # Inbound header carrying a caller-supplied correlation id; echoed back on
    # every response and threaded through the pipeline/batch logs.
    correlation_header: str = "X-Correlation-ID"

    # -- Prometheus metrics ---------------------------------------------------
    # Exposes the scrape endpoint. Recording is always cheap and import-safe;
    # this only gates whether the route is mounted. No-op if prometheus_client
    # is not installed.
    metrics_enabled: bool = True
    metrics_path: str = "/metrics"
    # When True the metrics route is placed behind the same auth dependency as
    # the scan route (only meaningful when security.auth_enabled is True).
    metrics_require_auth: bool = False

    # -- OpenTelemetry tracing (default OFF) ----------------------------------
    tracing_enabled: bool = False
    tracing_service_name: str = "plagiarism-engine"
    # "none" installs a provider with no exporter (spans are created but not
    # shipped anywhere -- safe for CI); "console" prints spans; "otlp" ships to
    # tracing_otlp_endpoint. Any value is a no-op when tracing is disabled or
    # the OpenTelemetry SDK is absent.
    tracing_exporter: str = "none"
    tracing_otlp_endpoint: str = ""
    tracing_sample_ratio: float = 1.0


class SecuritySettings(BaseModel):
    """Defaults for API authentication, rate limiting, CORS, and headers.

    The master switches (``auth_enabled``, ``rate_limit_enabled``,
    ``cors_enabled``) all default to the pre-Phase-7 behavior: OFF/open. Turning
    any one on is a single-setting change. No secret is ever hardcoded here --
    ``api_keys`` and ``jwt_secret`` are empty by default and are meant to be
    supplied via the environment (see ``.env.example``).
    """

    # -- Authentication (default DISABLED == fully open) ----------------------
    auth_enabled: bool = False
    # Comma-separated subset of {"api_key", "jwt"} accepted when auth is on.
    auth_schemes: str = "api_key,jwt"

    # API-key scheme
    api_key_header: str = "X-API-Key"
    # Comma/whitespace-separated accepted keys. EMPTY by default (no key is
    # valid) -- populate via env, never commit real keys.
    api_keys: str = ""

    # JWT (bearer) scheme -- HS256 shared-secret by default.
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    # Empty string means "do not verify this claim".
    jwt_audience: str = ""
    jwt_issuer: str = ""
    jwt_leeway_seconds: int = 0
    # Claims that MUST be present for a token to be accepted (comma/whitespace
    # separated). Defaults to requiring ``exp`` so a token minted without an
    # expiry is rejected rather than authenticating forever.
    jwt_required_claims: str = "exp"

    # -- Rate limiting (default DISABLED) -------------------------------------
    rate_limit_enabled: bool = False
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    # "memory" (per-process) | "redis" (shared across workers, uses
    # storage.redis_url). fakeredis stands in for real Redis in tests.
    rate_limit_backend: str = "memory"

    # -- CORS (default DISABLED) ----------------------------------------------
    cors_enabled: bool = False
    # Comma-separated exact origins. SECURE DEFAULT: empty (no cross-origin
    # access). Never combine "*" with cors_allow_credentials.
    cors_allow_origins: str = ""
    cors_allow_methods: str = "GET,POST,OPTIONS"
    cors_allow_headers: str = "Authorization,Content-Type,X-API-Key,X-Correlation-ID"
    cors_allow_credentials: bool = False
    cors_max_age_seconds: int = 600

    # -- Security response headers (default ENABLED, purely additive) ---------
    security_headers_enabled: bool = True
    # HSTS is only meaningful over HTTPS, so it stays OFF by default to avoid
    # pinning plain-HTTP dev clients.
    hsts_enabled: bool = False
    hsts_max_age_seconds: int = 31_536_000


class ServerSettings(BaseModel):
    """Defaults for the production ASGI server process (uvicorn/gunicorn).

    These are consumed by the container entrypoint and docker-compose via env
    overrides; they do not affect in-process ``TestClient`` usage.
    """

    host: str = "0.0.0.0"  # noqa: S104 -- containers bind all interfaces by design
    port: int = 8000
    workers: int = 1


class PlagEngineSettings(BaseSettings):
    """Root settings object aggregating every stage's configuration group.

    Env vars use the ``PLAGENGINE_`` prefix and ``__`` nested delimiter, e.g.
    ``PLAGENGINE_STAGE2__MIN_MATCH_LEN=12``.
    """

    model_config = SettingsConfigDict(
        env_prefix="PLAGENGINE_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    stage1: Stage1Settings = Field(default_factory=Stage1Settings)
    stage2: Stage2Settings = Field(default_factory=Stage2Settings)
    stage3: Stage3Settings = Field(default_factory=Stage3Settings)
    stage4: Stage4Settings = Field(default_factory=Stage4Settings)
    stage5: Stage5Settings = Field(default_factory=Stage5Settings)
    stage6: Stage6Settings = Field(default_factory=Stage6Settings)
    language: LanguageDetectionSettings = Field(default_factory=LanguageDetectionSettings)
    ai_text: AiTextSettings = Field(default_factory=AiTextSettings)
    pipeline_runner: PipelineRunnerSettings = Field(default_factory=PipelineRunnerSettings)
    batch: BatchSettings = Field(default_factory=BatchSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    cli: CLISettings = Field(default_factory=CLISettings)
    web: WebSettings = Field(default_factory=WebSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    server: ServerSettings = Field(default_factory=ServerSettings)


default_settings = PlagEngineSettings()
"""Process-wide default settings instance, built once at import time.

Do not mutate this instance's fields in place. Tests that need to observe an
environment-variable override should construct a fresh
``PlagEngineSettings()`` (which re-reads the environment) and inject the
relevant stage settings object directly into the constructor under test.
"""
