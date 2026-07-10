"""Stage 4 semantic search contract tests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from plagiarism_engine.stage4_semantic_search.calibration import (
    LanguagePairThresholdPolicy,
)
from plagiarism_engine.stage4_semantic_search.embedding_engine import (
    EmbeddingRequest,
    VectorEmbeddingEngine,
)
from plagiarism_engine.stage4_semantic_search.local_vector_index import (
    LocalVectorIndex,
    VectorSearchResult,
)
from plagiarism_engine.stage4_semantic_search.orchestrator import (
    SemanticSearchOrchestrator,
)
from plagiarism_engine.stage4_semantic_search.segmentation import (
    MultiGranularFrameSplitter,
    SegmentationMode,
    TextScope,
)


def test_semantic_segment_preserves_document_global_coordinates(
    tiny_text_scope_factory: Callable[..., TextScope],
) -> None:
    scope = tiny_text_scope_factory(
        document_id="doc-1",
        scope_id="scope-1",
        text="alpha beta gamma delta",
        tokens=("alpha", "beta", "gamma", "delta"),
        token_start=10,
        char_start=100,
    )
    splitter = MultiGranularFrameSplitter(
        mode=SegmentationMode.SLIDING_WINDOW,
        sliding_window_tokens=3,
        sliding_window_stride=2,
        min_segment_tokens=1,
    )

    segments = splitter.split(scope)

    assert tuple((segment.token_start, segment.token_end) for segment in segments) == (
        (10, 13),
        (12, 14),
    )
    assert segments[0].token_indexes == (10, 11, 12)
    assert segments[0].char_start == 100
    assert segments[0].char_end == 116


def test_embedding_engine_is_deterministic_and_splits_payloads() -> None:
    request = EmbeddingRequest(
        segment_id="seg-1",
        text="alpha beta gamma delta",
        tokens=("alpha", "beta", "gamma", "delta"),
        language_code="en",
    )
    engine = VectorEmbeddingEngine(
        embedding_dim=16,
        use_cache=False,
        max_batch_tokens=2,
        max_items_per_batch=1,
    )

    first = engine.embed((request,))
    second = engine.embed((request,))

    assert first.embeddings[0].payload_count == 2
    assert len(first.planned_batches) == 2
    np.testing.assert_allclose(first.embeddings[0].vector, second.embeddings[0].vector)


def test_local_vector_index_topk_behavior() -> None:
    query = np.asarray([[1.0, 0.0]], dtype=np.float32)
    candidates = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    results = LocalVectorIndex().search(query, candidates, top_k=1)

    assert len(results) == 1
    assert results[0].candidate_index == 0
    assert results[0].raw_similarity == 1.0


def test_language_pair_threshold_calibration_filters_matches() -> None:
    policy = LanguagePairThresholdPolicy(language_matrix={("en", "ur"): (1.2, 0.1, 0.69)})

    matches = policy.filter_matches(
        (VectorSearchResult(query_index=0, candidate_index=0, raw_similarity=0.5),),
        query_languages=("en",),
        candidate_languages=("ur",),
        top_k=1,
    )

    assert len(matches) == 1
    assert matches[0].query_language == "en"
    assert matches[0].candidate_language == "ur"
    assert abs(matches[0].calibrated_similarity - 0.7) < 1e-6


def test_semantic_search_orchestrator_smoke_result_features(
    tiny_text_scope_factory: Callable[..., TextScope],
) -> None:
    suspicious_scope = tiny_text_scope_factory(
        document_id="suspicious-doc",
        scope_id="suspicious-scope",
        text="alpha beta gamma delta",
        tokens=("alpha", "beta", "gamma", "delta"),
    )
    source_scope = tiny_text_scope_factory(
        document_id="source-doc",
        scope_id="source-scope",
        text="alpha beta gamma delta",
        tokens=("alpha", "beta", "gamma", "delta"),
    )
    orchestrator = SemanticSearchOrchestrator(
        splitter=MultiGranularFrameSplitter(
            mode=SegmentationMode.SLIDING_WINDOW,
            sliding_window_tokens=2,
            sliding_window_stride=2,
            min_segment_tokens=1,
        ),
        embedding_engine=VectorEmbeddingEngine(embedding_dim=16, use_cache=False),
        threshold_policy=LanguagePairThresholdPolicy(default_threshold=0.0),
        top_k=1,
    )

    result = orchestrator.search_pair(
        suspicious_scope=suspicious_scope,
        source_scope=source_scope,
    )

    assert result.features.suspicious_segment_count == 2
    assert result.features.source_segment_count == 2
    assert result.features.calibrated_match_count >= 1
    assert result.features.semantic_coverage > 0.0


# --- S4-2: split-frame token_count + consistent aggregation units -----------


def test_split_text_frame_records_real_token_count_not_one() -> None:
    """A char-split frame records its real (whitespace) token count, not 1."""
    engine = VectorEmbeddingEngine(
        embedding_dim=16,
        use_cache=False,
        max_total_chars_per_batch=11,
    )

    # 22-char text splits into two 11-char frames, each holding two tokens.
    frames = engine._split_text_request(0, "alpha beta gamma delta")

    assert len(frames) == 2
    for frame in frames:
        # Real token count (2), not the old hardcoded ``min(1, len) == 1``.
        assert frame.token_count == 2
        # Weight is in token units and matches the token count, mirroring
        # ``_split_token_request`` (previously it was ``len(frame_text)`` chars).
        assert frame.weight == 2.0
        assert frame.weight != float(frame.char_count)


def test_split_frames_carry_consistent_token_unit_weights() -> None:
    """Oversized-token char frames share the token-unit weighting of siblings.

    A request whose tokens are all normal except one multi-thousand-char token
    forces ``_split_token_request`` to delegate that token to the char
    splitter. Before the fix those char frames carried char-scale weights
    (thousands) that swamped the single-digit token-frame weights. After the
    fix every frame weight is in token units.
    """
    giant_token = "x" * 4000
    request = EmbeddingRequest(
        segment_id="seg-mixed",
        text=f"alpha beta {giant_token}",
        tokens=("alpha", "beta", giant_token),
        language_code="en",
    )
    engine = VectorEmbeddingEngine(
        embedding_dim=16,
        use_cache=False,
        max_total_chars_per_batch=1000,
        max_batch_tokens=8,
    )

    payloads = engine._split_request(0, request)

    # The giant token must have been char-split into multiple frames.
    assert len(payloads) > 1
    # No frame carries a char-scale weight; every weight stays in token units.
    for payload in payloads:
        assert payload.weight == float(max(payload.token_count, 1))
        assert payload.weight <= float(engine._max_batch_tokens)


def test_aggregate_frames_weights_by_the_single_unit() -> None:
    """``_aggregate_frames`` combines frames by their (token-unit) weights."""
    engine = VectorEmbeddingEngine(
        embedding_dim=2,
        use_cache=False,
        normalize_vectors=False,
    )
    frame_a = (np.asarray([1.0, 0.0], dtype=np.float32), 1.0)
    frame_b = (np.asarray([0.0, 1.0], dtype=np.float32), 3.0)

    aggregated = engine._aggregate_frames((frame_a, frame_b))

    # (1*[1,0] + 3*[0,1]) / (1 + 3) == [0.25, 0.75]
    np.testing.assert_allclose(aggregated, np.asarray([0.25, 0.75], dtype=np.float32))


def test_single_frame_aggregation_is_weight_independent() -> None:
    """Normal single-frame requests are unaffected by the weight-unit change.

    A one-frame weighted average returns that frame's vector regardless of the
    weight value, which is why normal-input embeddings do not change.
    """
    engine = VectorEmbeddingEngine(
        embedding_dim=3,
        use_cache=False,
        normalize_vectors=False,
    )
    vector = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)

    low_weight = engine._aggregate_frames(((vector, 1.0),))
    high_weight = engine._aggregate_frames(((vector, 999.0),))

    np.testing.assert_allclose(low_weight, vector)
    np.testing.assert_allclose(low_weight, high_weight)


def test_normal_input_embedding_is_single_frame_and_deterministic() -> None:
    """A typical request stays a single frame, so its embedding is unchanged."""
    request = EmbeddingRequest(
        segment_id="seg-normal",
        text="alpha beta gamma delta",
        tokens=("alpha", "beta", "gamma", "delta"),
        language_code="en",
    )
    engine = VectorEmbeddingEngine(embedding_dim=16, use_cache=False)

    first = engine.embed((request,))
    second = engine.embed((request,))

    # One frame -> aggregation is weight-independent -> output unchanged.
    assert first.embeddings[0].payload_count == 1
    np.testing.assert_allclose(
        first.embeddings[0].vector, second.embeddings[0].vector
    )
