"""Coverage for Stage 4 settings-fallback branches.

Each Stage 4 constructor below resolves one or more parameters from injected
(or default) settings whenever the caller omits the corresponding constructor
argument. Pre-existing Stage 4 tests always pass these arguments explicitly
(or only exercise one field per class), so most of these fallback branches
were never exercised at the value-assertion level. These tests construct the
objects with the arguments omitted so the fallback-to-settings code path
actually runs, and assert the effective value equals the settings default.
"""

from __future__ import annotations

from plagiarism_engine.settings import PlagEngineSettings, default_settings
from plagiarism_engine.stage4_semantic_search.calibration import (
    LanguagePairThresholdPolicy,
)
from plagiarism_engine.stage4_semantic_search.embedding_cache import (
    EmbeddingCacheKeyBuilder,
)
from plagiarism_engine.stage4_semantic_search.embedding_engine import (
    DeterministicHashingEncoder,
    VectorEmbeddingEngine,
)
from plagiarism_engine.stage4_semantic_search.local_vector_index import (
    LocalVectorIndex,
)
from plagiarism_engine.stage4_semantic_search.orchestrator import (
    SemanticSearchOrchestrator,
)
from plagiarism_engine.stage4_semantic_search.segmentation import (
    MultiGranularFrameSplitter,
    SegmentationMode,
)


def test_embedding_cache_key_builder_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage4.cache_namespace == "plagiarism_engine:stage4:embedding"
    assert default_settings.stage4.cache_digest_algorithm == "sha256"

    builder = EmbeddingCacheKeyBuilder()

    assert builder.namespace == "plagiarism_engine:stage4:embedding"
    assert builder.digest_algorithm == "sha256"


def test_embedding_cache_key_builder_digest_algorithm_env_override_flows_through_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE4__CACHE_DIGEST_ALGORITHM", "sha1")
    fresh = PlagEngineSettings()
    assert fresh.stage4.cache_digest_algorithm == "sha1"

    builder = EmbeddingCacheKeyBuilder(stage4_settings=fresh.stage4)
    assert builder.digest_algorithm == "sha1"

    # Omitting the injected settings still yields the historical default.
    unaffected = EmbeddingCacheKeyBuilder()
    assert unaffected.digest_algorithm == "sha256"


def test_deterministic_hashing_encoder_falls_back_to_settings_default() -> None:
    assert default_settings.stage4.encoder_dimension == 384

    encoder = DeterministicHashingEncoder()

    assert encoder.dimension == 384


def test_vector_embedding_engine_remaining_fields_fall_back_to_settings_defaults() -> None:
    assert default_settings.stage4.use_cache is True
    assert default_settings.stage4.normalize_vectors is True
    assert default_settings.stage4.max_items_per_batch == 64
    assert default_settings.stage4.max_total_chars_per_batch == 32_000
    assert default_settings.stage4.max_batch_tokens == 4_096

    engine = VectorEmbeddingEngine()

    assert engine._use_cache is True
    assert engine._normalize_vectors is True
    assert engine._max_items_per_batch == 64
    assert engine._max_total_chars_per_batch == 32_000
    assert engine._max_batch_tokens == 4_096


def test_local_vector_index_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage4.vector_index_normalize_input is True
    assert default_settings.stage4.max_matrix_cells == 50_000_000

    index = LocalVectorIndex()

    assert index._normalize_input is True
    assert index._max_matrix_cells == 50_000_000


def test_language_pair_threshold_policy_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage4.calibration_default_scale == 1.0
    assert default_settings.stage4.calibration_default_bias == 0.0
    assert default_settings.stage4.calibration_default_threshold == 0.70
    assert default_settings.stage4.calibration_unknown_language_code == "und"
    assert default_settings.stage4.calibration_clamp_scores is True

    policy = LanguagePairThresholdPolicy()

    assert policy._default.scale == 1.0
    assert policy._default.bias == 0.0
    assert policy._default.threshold == 0.70
    assert policy._unknown_language_code == "und"
    assert policy._clamp_scores is True


def test_multi_granular_frame_splitter_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage4.segmentation_mode == "sentence"
    assert default_settings.stage4.sliding_window_tokens == 96
    assert default_settings.stage4.sliding_window_stride == 48
    assert default_settings.stage4.min_segment_tokens == 3
    assert default_settings.stage4.max_segments_per_scope == 10_000

    splitter = MultiGranularFrameSplitter()

    assert splitter.mode == SegmentationMode.SENTENCE
    assert splitter._sliding_window_tokens == 96
    assert splitter._sliding_window_stride == 48
    assert splitter._min_segment_tokens == 3
    assert splitter._max_segments_per_scope == 10_000


def test_multi_granular_frame_splitter_sliding_window_tokens_env_override_flows_through_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE4__SLIDING_WINDOW_TOKENS", "55")
    fresh = PlagEngineSettings()
    assert fresh.stage4.sliding_window_tokens == 55

    splitter = MultiGranularFrameSplitter(stage4_settings=fresh.stage4)
    assert splitter._sliding_window_tokens == 55

    # Omitting the injected settings still yields the historical default.
    unaffected = MultiGranularFrameSplitter()
    assert unaffected._sliding_window_tokens == 96


def test_semantic_search_orchestrator_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage4.top_k == 5
    assert default_settings.stage4.raw_prefetch_multiplier == 4
    assert default_settings.stage4.min_raw_similarity is None
    assert default_settings.stage4.max_segments_per_side == 20_000

    orchestrator = SemanticSearchOrchestrator()

    assert orchestrator._top_k == 5
    assert orchestrator._raw_prefetch_multiplier == 4
    assert orchestrator._min_raw_similarity is None
    assert orchestrator._max_segments_per_side == 20_000
