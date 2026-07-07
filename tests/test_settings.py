"""Contract tests for the centralized settings module.

These tests assert two things:

(a) Every centralized default in ``settings.py`` is byte-for-byte identical
    to the value that was previously hardcoded directly in each stage
    class's constructor.
(b) An environment-variable override actually changes the value produced by
    a fresh ``PlagEngineSettings()`` instance, and that override flows
    through to objects constructed with the overridden settings injected.
"""

from __future__ import annotations

from plagiarism_engine.settings import (
    AiTextSettings,
    BatchSettings,
    CLISettings,
    LanguageDetectionSettings,
    PipelineRunnerSettings,
    PlagEngineSettings,
    Stage1Settings,
    Stage2Settings,
    Stage3Settings,
    Stage4Settings,
    Stage5Settings,
    Stage6Settings,
    StorageSettings,
    WebSettings,
    default_settings,
)
from plagiarism_engine.stage1_ingestion_retrieval.minhash_lsh_retriever import (
    InMemoryStorageBackend,
    MinHashLSHRetriever,
)
from plagiarism_engine.stage2_candidate_verification.chunk_stitcher import (
    StitchedTokenWindow,
)
from plagiarism_engine.stage2_candidate_verification.rkr_gst import RKRGSTEngine
from plagiarism_engine.stage3_local_alignment.substitution import SubstitutionMatrix
from plagiarism_engine.stage4_semantic_search.embedding_engine import (
    VectorEmbeddingEngine,
)
from plagiarism_engine.stage5_stylometry.models import StylometryConfig
from plagiarism_engine.stage6_ml_fusion.ml_engine import RulesetFusionEngine


# ---------------------------------------------------------------------------
# (a) centralized defaults equal the previously-hardcoded values
# ---------------------------------------------------------------------------


def test_stage1_defaults_match_historical_hardcoded_values() -> None:
    stage1 = default_settings.stage1
    assert stage1.normalization_version == "stage1.v1"
    assert stage1.casefold is False
    assert stage1.chunk_size == 500
    assert stage1.overlap == 100
    assert stage1.winnowing_hash_seed == 13
    assert stage1.min_idf_weight == 0.0
    assert stage1.default_idf_weight == 1.0
    assert stage1.winnowing_k == 5
    assert stage1.winnowing_window_size == 4
    assert stage1.num_perm == 128
    assert stage1.threshold == 0.5
    assert stage1.num_bands == 32
    assert stage1.hash_seed == 13
    assert stage1.namespace == "default"
    assert stage1.max_candidates_per_query == 1_000
    assert stage1.retrieval_limit_per_chunk == 10


def test_stage2_defaults_match_historical_hardcoded_values() -> None:
    stage2 = default_settings.stage2
    assert stage2.min_match_len == 8
    assert stage2.max_window_tokens == 128
    assert stage2.max_sequence_tokens == 50_000
    assert stage2.max_hash_bucket_size == 128
    assert stage2.max_match_candidates_per_pass == 200_000
    assert stage2.max_tiles == 50_000
    assert stage2.base == 257
    assert stage2.stitcher_max_chunks_per_stitch == 512
    assert stage2.stitcher_max_window_tokens == 50_000
    assert stage2.common_idf_threshold == 1.0
    assert stage2.rare_idf_threshold == 3.0
    assert stage2.decisive_fraction == 0.70
    assert stage2.suppress_common_matches is True
    assert stage2.rare_decay == 1.0
    assert stage2.mixed_decay == 0.985
    assert stage2.common_decay == 0.90
    assert stage2.unknown_decay == 0.95
    assert stage2.min_structural_weight == 0.05
    assert stage2.max_candidates_per_pair == 1_000
    assert stage2.max_window_pairs_per_pair == 256


def test_stage3_defaults_match_historical_hardcoded_values() -> None:
    stage3 = default_settings.stage3
    assert stage3.exact_match_score == 2.0
    assert stage3.mismatch_penalty == -1.0
    assert stage3.allow_subword_similarity is True
    assert stage3.subword_jaccard_threshold == 0.45
    assert stage3.soft_match_score == 1.0
    assert stage3.symmetric is True
    assert stage3.casefold_subword is True
    assert stage3.decision_cache_max_size == 100_000
    assert stage3.gap_open == -2.0
    assert stage3.gap_extend == -0.5
    assert stage3.max_dp_cells == 2_000_000
    assert stage3.max_rolling_cells == 50_000_000
    assert stage3.default_band_width == 64
    assert stage3.flank_ratio == 0.50
    assert stage3.min_flank_tokens == 8
    assert stage3.max_flank_tokens == 128
    assert stage3.max_anchors_per_pair == 10_000
    assert stage3.window_builder_max_windows_per_pair == 2_000
    assert stage3.max_exact_ted_nodes == 256
    assert stage3.max_total_nodes == 100_000
    assert stage3.use_structural_hash_for_fallback is True
    assert stage3.trigger_syntax_min_alignment_similarity == 0.65
    assert stage3.band_width is None
    assert stage3.max_windows_per_pair == 1_000


def test_stage4_defaults_match_historical_hardcoded_values() -> None:
    stage4 = default_settings.stage4
    assert stage4.cache_namespace == "plagiarism_engine:stage4:embedding"
    assert stage4.cache_digest_algorithm == "sha256"
    assert stage4.encoder_dimension == 384
    assert stage4.model_id == "deterministic-hashing-encoder"
    assert stage4.use_cache is True
    assert stage4.normalize_vectors is True
    assert stage4.max_items_per_batch == 64
    assert stage4.max_total_chars_per_batch == 32_000
    assert stage4.max_batch_tokens == 4_096
    assert stage4.vector_index_normalize_input is True
    assert stage4.max_matrix_cells == 50_000_000
    assert stage4.calibration_default_scale == 1.0
    assert stage4.calibration_default_bias == 0.0
    assert stage4.calibration_default_threshold == 0.70
    assert stage4.calibration_unknown_language_code == "und"
    assert stage4.calibration_clamp_scores is True
    assert stage4.segmentation_mode == "sentence"
    assert stage4.sliding_window_tokens == 96
    assert stage4.sliding_window_stride == 48
    assert stage4.min_segment_tokens == 3
    assert stage4.max_segments_per_scope == 10_000
    assert stage4.top_k == 5
    assert stage4.raw_prefetch_multiplier == 4
    assert stage4.min_raw_similarity is None
    assert stage4.max_segments_per_side == 20_000
    assert stage4.encoder_backend == "hashing"
    assert stage4.sentence_transformer_model_id == "sentence-transformers/all-MiniLM-L6-v2"
    assert stage4.sentence_transformer_device == "cpu"
    assert stage4.vector_index_backend == "numpy_exact"
    assert stage4.hnsw_space == "cosine"
    assert stage4.hnsw_ef_construction == 200
    assert stage4.hnsw_m == 16
    assert stage4.hnsw_ef_search == 50
    assert stage4.hnsw_max_elements == 200_000
    assert stage4.max_source_documents_per_semantic_scan == 50


def test_language_detection_defaults() -> None:
    language = default_settings.language
    assert language.backend == "langid"
    assert language.unknown_language_code == "und"
    assert language.min_text_length == 20


def test_stage5_defaults_match_historical_hardcoded_values() -> None:
    stage5 = default_settings.stage5
    assert stage5.target_window_tokens == 300
    assert stage5.window_stride_tokens == 150
    assert stage5.min_window_tokens == 120
    assert stage5.min_document_tokens == 500
    assert stage5.anomaly_threshold == 3.5
    assert stage5.high_anomaly_threshold == 5.0
    assert stage5.min_covariance_windows == 12
    assert stage5.covariance_regularization == 1e-3
    assert stage5.min_feature_confidence == 0.50
    assert stage5.author_match_threshold == 0.75


def test_stage6_defaults_match_historical_hardcoded_values() -> None:
    stage6 = default_settings.stage6
    assert stage6.max_reasons == 8
    assert stage6.clip_out_of_range is True
    assert stage6.ruleset_bias == -2.20
    assert stage6.ruleset_model_id == "stage6.ruleset_fusion.v1"
    assert stage6.ruleset_default_feature_weight_fallback == 0.05
    assert stage6.ruleset_default_feature_weights == {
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
    assert stage6.tree_ensemble_bias == -2.00
    assert stage6.tree_ensemble_model_id == "stage6.dummy_tree_ensemble.v1"


def test_stage6_ai_text_head_defaults_are_untrained_placeholders() -> None:
    """Additive: the Stage 6 ai-text head's own schema/fusion defaults."""

    stage6 = default_settings.stage6
    assert stage6.ai_text_ruleset_bias == -1.5
    assert stage6.ai_text_ruleset_model_id == "stage6.ai_text_ruleset_fusion.v1"
    assert stage6.ai_text_ruleset_default_feature_weight_fallback == 0.0
    assert stage6.ai_text_ruleset_default_feature_weights == {
        "ai_text_heuristic_probability": 3.0,
        "ai_text_perplexity_zscore": 0.5,
        "ai_text_burstiness_signal": 0.4,
        "ai_text_binoculars_signal": 0.8,
        "ai_text_stylometry_signal": 0.3,
        "ai_text_confidence": 0.0,
    }


def test_ai_text_defaults_select_offline_mock_backends() -> None:
    """The ai_text group must default to fully offline, deterministic backends."""

    ai_text = default_settings.ai_text
    assert ai_text.perplexity_backend == "mock"
    assert ai_text.zero_shot_backend == "mock"
    assert ai_text.min_tokens_for_scoring == 20
    assert ai_text.max_tokens_for_scoring == 256
    assert ai_text.confidence_token_reference == 200
    assert ai_text.causal_lm_model_id == "distilgpt2"
    assert ai_text.causal_lm_device == "cpu"
    assert ai_text.binoculars_observer_model_id == "distilgpt2"
    assert ai_text.binoculars_performer_model_id == "distilgpt2"
    assert ai_text.heuristic_model_id == "ai_text.untrained_heuristic.v1"
    assert ai_text.heuristic_feature_weights == {
        "ai_text_perplexity_zscore": 0.35,
        "ai_text_burstiness_signal": 0.25,
        "ai_text_binoculars_signal": 0.90,
        "ai_text_stylometry_signal": 0.15,
    }


def test_ai_text_settings_group_has_expected_type() -> None:
    assert isinstance(default_settings.ai_text, AiTextSettings)


def test_ai_text_env_override_changes_perplexity_backend(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_AI_TEXT__PERPLEXITY_BACKEND", "causal_lm")
    fresh = PlagEngineSettings()
    assert fresh.ai_text.perplexity_backend == "causal_lm"

    unaffected = AiTextSettings()
    assert unaffected.perplexity_backend == "mock"


def test_cli_and_web_defaults_match_historical_hardcoded_values() -> None:
    assert default_settings.cli.max_file_bytes == 1_000_000
    assert default_settings.web.max_input_bytes == 1_000_000


def test_pipeline_runner_defaults() -> None:
    assert default_settings.pipeline_runner.max_longest_common_run_tokens == 2_000


def test_batch_defaults() -> None:
    batch = default_settings.batch
    assert batch.worker_count == 4
    assert batch.worker_backend == "thread"
    assert batch.max_document_bytes == 5_000_000
    assert batch.max_retries == 2
    assert batch.retry_backoff_seconds == 0.5
    assert batch.retry_backoff_multiplier == 2.0
    assert batch.checkpoint_flush_every == 1


def test_storage_defaults_are_in_memory_by_default() -> None:
    storage = default_settings.storage
    assert storage.retrieval_backend == "memory"
    assert storage.embedding_cache_backend == "memory"
    assert storage.redis_url == "redis://localhost:6379/0"
    assert storage.redis_socket_timeout_seconds == 2.0
    assert storage.redis_key_prefix == "plagiarism_engine"
    assert storage.retrieval_ttl_seconds is None
    assert storage.embedding_cache_max_size == 10_000
    assert storage.embedding_cache_ttl_seconds == 86_400


def test_batch_env_override_changes_worker_count(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_BATCH__WORKER_COUNT", "9")
    fresh = PlagEngineSettings()
    assert fresh.batch.worker_count == 9

    unaffected = BatchSettings()
    assert unaffected.worker_count == 4


def test_storage_env_override_changes_retrieval_backend(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STORAGE__RETRIEVAL_BACKEND", "redis")
    fresh = PlagEngineSettings()
    assert fresh.storage.retrieval_backend == "redis"

    unaffected = StorageSettings()
    assert unaffected.retrieval_backend == "memory"


def test_default_settings_groups_have_expected_types() -> None:
    assert isinstance(default_settings, PlagEngineSettings)
    assert isinstance(default_settings.stage1, Stage1Settings)
    assert isinstance(default_settings.stage2, Stage2Settings)
    assert isinstance(default_settings.stage3, Stage3Settings)
    assert isinstance(default_settings.stage4, Stage4Settings)
    assert isinstance(default_settings.stage5, Stage5Settings)
    assert isinstance(default_settings.stage6, Stage6Settings)
    assert isinstance(default_settings.language, LanguageDetectionSettings)
    assert isinstance(default_settings.pipeline_runner, PipelineRunnerSettings)
    assert isinstance(default_settings.batch, BatchSettings)
    assert isinstance(default_settings.storage, StorageSettings)
    assert isinstance(default_settings.cli, CLISettings)
    assert isinstance(default_settings.web, WebSettings)


# ---------------------------------------------------------------------------
# (b) env-var overrides actually change the constructed default
# ---------------------------------------------------------------------------


def test_stage1_env_override_changes_minhash_num_perm(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE1__NUM_PERM", "256")
    fresh = PlagEngineSettings()
    assert fresh.stage1.num_perm == 256

    retriever = MinHashLSHRetriever(
        storage_backend=InMemoryStorageBackend(),
        stage1_settings=fresh.stage1,
    )
    assert retriever.num_perm == 256

    # Omitting the override still yields the historical hardcoded default.
    unaffected = MinHashLSHRetriever(storage_backend=InMemoryStorageBackend())
    assert unaffected.num_perm == 128


def test_stage1_env_override_changes_max_candidates_per_query(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE1__MAX_CANDIDATES_PER_QUERY", "7")
    fresh = PlagEngineSettings()
    assert fresh.stage1.max_candidates_per_query == 7

    retriever = MinHashLSHRetriever(
        storage_backend=InMemoryStorageBackend(),
        stage1_settings=fresh.stage1,
    )
    assert retriever.max_candidates_per_query == 7

    unaffected = MinHashLSHRetriever(storage_backend=InMemoryStorageBackend())
    assert unaffected.max_candidates_per_query == 1_000


def test_stage2_env_override_changes_min_match_len(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE2__MIN_MATCH_LEN", "4")
    fresh = PlagEngineSettings()
    assert fresh.stage2.min_match_len == 4

    suspicious_window = StitchedTokenWindow(
        document_id="suspicious-doc",
        chunk_ids=("suspicious-doc:chunk:00000000",),
        chunk_indexes=(0,),
        token_start=0,
        token_end=5,
        tokens=("alpha", "beta", "gamma", "delta", "epsilon"),
        global_token_indexes=(0, 1, 2, 3, 4),
    )
    source_window = StitchedTokenWindow(
        document_id="source-doc",
        chunk_ids=("source-doc:chunk:00000000",),
        chunk_indexes=(0,),
        token_start=0,
        token_end=5,
        tokens=("alpha", "beta", "gamma", "delta", "epsilon"),
        global_token_indexes=(0, 1, 2, 3, 4),
    )

    # With the historical default (min_match_len=8), a 5-token exact match
    # is below the minimum tile length, so no tile is emitted.
    default_engine = RKRGSTEngine()
    default_result = default_engine.find_tiles(
        suspicious_window=suspicious_window,
        source_window=source_window,
    )
    assert default_result.tiles == ()

    # With the env-overridden default (min_match_len=4), the same 5-token
    # exact match now clears the threshold and a tile is emitted.
    overridden_engine = RKRGSTEngine(stage2_settings=fresh.stage2)
    overridden_result = overridden_engine.find_tiles(
        suspicious_window=suspicious_window,
        source_window=source_window,
    )
    assert len(overridden_result.tiles) == 1
    assert overridden_result.tiles[0].length == 5


def test_stage3_env_override_changes_mismatch_penalty(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE3__MISMATCH_PENALTY", "-3.5")
    fresh = PlagEngineSettings()
    assert fresh.stage3.mismatch_penalty == -3.5

    matrix = SubstitutionMatrix(
        allow_subword_similarity=False,
        stage3_settings=fresh.stage3,
    )
    assert matrix.mismatch_penalty == -3.5

    unaffected = SubstitutionMatrix(allow_subword_similarity=False)
    assert unaffected.mismatch_penalty == -1.0


def test_stage4_env_override_changes_model_id(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE4__MODEL_ID", "custom-encoder-v2")
    fresh = PlagEngineSettings()
    assert fresh.stage4.model_id == "custom-encoder-v2"

    engine = VectorEmbeddingEngine(stage4_settings=fresh.stage4)
    assert engine.model_id == "custom-encoder-v2"

    unaffected = VectorEmbeddingEngine()
    assert unaffected.model_id == "deterministic-hashing-encoder"


def test_stage4_env_override_changes_encoder_backend(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE4__ENCODER_BACKEND", "sentence_transformer")
    fresh = PlagEngineSettings()
    assert fresh.stage4.encoder_backend == "sentence_transformer"

    engine = VectorEmbeddingEngine(stage4_settings=fresh.stage4)
    assert engine.model_id == "sentence-transformers/all-MiniLM-L6-v2"

    unaffected = VectorEmbeddingEngine()
    assert unaffected.model_id == "deterministic-hashing-encoder"


def test_stage5_env_override_changes_min_document_tokens(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE5__MIN_DOCUMENT_TOKENS", "42")
    fresh = PlagEngineSettings()
    assert fresh.stage5.min_document_tokens == 42

    config = StylometryConfig(stage5_settings=fresh.stage5)
    assert config.min_document_tokens == 42

    unaffected = StylometryConfig()
    assert unaffected.min_document_tokens == 500


def test_stage6_env_override_changes_ruleset_model_id(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE6__RULESET_MODEL_ID", "custom-ruleset-v9")
    fresh = PlagEngineSettings()
    assert fresh.stage6.ruleset_model_id == "custom-ruleset-v9"

    engine = RulesetFusionEngine(stage6_settings=fresh.stage6)
    assert engine.model_id == "custom-ruleset-v9"

    unaffected = RulesetFusionEngine()
    assert unaffected.model_id == "stage6.ruleset_fusion.v1"


def test_cli_and_web_env_overrides_are_parsed_by_settings(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_CLI__MAX_FILE_BYTES", "2000000")
    monkeypatch.setenv("PLAGENGINE_WEB__MAX_INPUT_BYTES", "3000000")
    fresh = PlagEngineSettings()
    assert fresh.cli.max_file_bytes == 2_000_000
    assert fresh.web.max_input_bytes == 3_000_000


# ---------------------------------------------------------------------------
# (c) an explicit constructor kwarg still overrides the settings-sourced
#     default, even when a settings override is also injected
# ---------------------------------------------------------------------------


def test_stage2_explicit_kwarg_overrides_injected_settings(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE2__MIN_MATCH_LEN", "4")
    fresh = PlagEngineSettings()
    assert fresh.stage2.min_match_len == 4

    suspicious_window = StitchedTokenWindow(
        document_id="suspicious-doc",
        chunk_ids=("suspicious-doc:chunk:00000000",),
        chunk_indexes=(0,),
        token_start=0,
        token_end=5,
        tokens=("alpha", "beta", "gamma", "delta", "epsilon"),
        global_token_indexes=(0, 1, 2, 3, 4),
    )
    source_window = StitchedTokenWindow(
        document_id="source-doc",
        chunk_ids=("source-doc:chunk:00000000",),
        chunk_indexes=(0,),
        token_start=0,
        token_end=5,
        tokens=("alpha", "beta", "gamma", "delta", "epsilon"),
        global_token_indexes=(0, 1, 2, 3, 4),
    )

    # Even though the injected settings would allow a 5-token tile
    # (min_match_len=4), the explicit kwarg of 999 must win, so no tile
    # is emitted for this 5-token exact match.
    engine = RKRGSTEngine(
        min_match_len=999, max_window_tokens=1000, stage2_settings=fresh.stage2
    )
    result = engine.find_tiles(
        suspicious_window=suspicious_window,
        source_window=source_window,
    )
    assert result.tiles == ()


def test_stage3_explicit_kwarg_overrides_injected_settings(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE3__MISMATCH_PENALTY", "-3.5")
    fresh = PlagEngineSettings()
    assert fresh.stage3.mismatch_penalty == -3.5

    # The explicit kwarg must win over both the injected settings value
    # (-3.5) and the historical hardcoded default (-1.0).
    matrix = SubstitutionMatrix(
        allow_subword_similarity=False,
        mismatch_penalty=999.0,
        stage3_settings=fresh.stage3,
    )
    assert matrix.mismatch_penalty == 999.0
