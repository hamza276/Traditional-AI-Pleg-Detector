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
