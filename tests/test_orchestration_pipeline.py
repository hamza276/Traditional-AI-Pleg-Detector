"""Integration tests for the real Stage 1->2->3->4 plagiarism pipeline.

These tests exercise ``orchestration.plagiarism_pipeline`` end-to-end: real
Stage 1 retrieval, real Stage 2 exact tiling, real Stage 3 local alignment,
and real Stage 4 semantic search feeding into Stage 6's ``VerdictGenerator``
-- no token-Jaccard heuristics from ``pipeline_runner.run_deterministic_pipeline``.

A small ``chunk_size``/``overlap`` override is used throughout so that a
short embedded shared passage lands in its own high-overlap chunk instead of
being diluted by surrounding unrelated text across one large default-sized
(500-token) chunk.
"""

from __future__ import annotations

import pytest

from plagiarism_engine.orchestration import PlagiarismCorpus, PlagiarismPipeline
from plagiarism_engine.settings import Stage1Settings
from plagiarism_engine.stage4_semantic_search.orchestrator import (
    SemanticVectorMatch,
    Stage4Features,
    Stage4Result,
)
from plagiarism_engine.stage4_semantic_search.segmentation import TextScope
from plagiarism_engine.stage6_ml_fusion import StrictnessLevel, VerdictLabel

_TEST_STAGE1_SETTINGS = Stage1Settings(chunk_size=15, overlap=5)

_SHARED_PASSAGE = (
    "the mitochondria is the powerhouse of the cell and it generates most "
    "of the cell's stored chemical energy in the form of atp molecules"
)

SUSPICIOUS_TEXT = (
    f"{_SHARED_PASSAGE} this closing sentence is completely original and "
    "discusses squirrels gathering acorns during the autumn season"
)

SOURCE_MATCH_TEXT = (
    "some unrelated opening remarks about gardening tips for spring flowers "
    f"{_SHARED_PASSAGE} some additional unrelated remarks about cooking pasta"
)

SOURCE_UNRELATED_1 = (
    "quantum entanglement electron photon orbital spin resonance frequency measurement device"
)
SOURCE_UNRELATED_2 = (
    "the stock market fluctuated wildly amid economic uncertainty this fiscal quarter"
)


def _make_pipeline() -> PlagiarismPipeline:
    return PlagiarismPipeline(stage1_settings=_TEST_STAGE1_SETTINGS)


def _stage4_keys(raw_features: dict) -> list[str]:
    return [key for key in raw_features if key.startswith("stage4_")]


def _stage5_keys(raw_features: dict) -> list[str]:
    return [key for key in raw_features if key.startswith("stage5_")]


def test_exact_copy_embedded_in_corpus_produces_high_verdict_from_real_evidence() -> None:
    pipeline = _make_pipeline()

    verdict = pipeline.check(
        suspicious_document_id="suspicious-doc",
        suspicious_text=SUSPICIOUS_TEXT,
        source_documents={
            "source-match": SOURCE_MATCH_TEXT,
            "source-unrelated-1": SOURCE_UNRELATED_1,
            "source-unrelated-2": SOURCE_UNRELATED_2,
        },
        strictness=StrictnessLevel.STANDARD,
    )

    assert verdict.document_id == "suspicious-doc"
    assert verdict.source_document_id == "source-match"
    assert verdict.label in (VerdictLabel.HIGH, VerdictLabel.CRITICAL)
    assert verdict.probability > 0.7

    # Real Stage 2 exact-tiling and Stage 3 alignment evidence, not the
    # token-Jaccard placeholders that run_deterministic_pipeline computes.
    assert verdict.raw_features["stage2_exact_tile_count"] >= 1
    assert verdict.raw_features["stage2_exact_token_count"] >= 15
    assert verdict.raw_features["stage2_suspicious_window_coverage"] > 0.0
    assert verdict.raw_features["stage3_aligned_window_count"] >= 1
    assert verdict.raw_features["stage3_max_alignment_similarity"] > 0.5
    assert verdict.raw_features["stage3_exact_match_count"] >= 1

    # Stage 4 now runs for real (semantic search over the whole documents)
    # and populates stage4_ keys; Stage 5 stylometry is still not wired in.
    assert _stage4_keys(verdict.raw_features) != []
    assert _stage5_keys(verdict.raw_features) == []


def test_no_overlap_produces_low_or_clear_verdict() -> None:
    pipeline = _make_pipeline()

    verdict = pipeline.check(
        suspicious_document_id="suspicious-doc",
        suspicious_text="an entirely original discussion of baking sourdough bread at home",
        source_documents={
            "source-unrelated-1": SOURCE_UNRELATED_1,
            "source-unrelated-2": SOURCE_UNRELATED_2,
        },
    )

    assert verdict.label in (VerdictLabel.CLEAR, VerdictLabel.LOW)
    assert verdict.probability < 0.5
    assert verdict.source_document_id is None
    assert _stage4_keys(verdict.raw_features) == []
    assert _stage5_keys(verdict.raw_features) == []


def test_retrieval_finds_correct_source_document_in_multi_doc_corpus() -> None:
    corpus = PlagiarismCorpus(stage1_settings=_TEST_STAGE1_SETTINGS)
    corpus.add_source_document(
        "doc-a", "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    )
    corpus.add_source_document("doc-b", SOURCE_MATCH_TEXT)
    corpus.add_source_document(
        "doc-c", "nu xi omicron pi rho sigma tau upsilon phi chi psi omega"
    )

    suspicious = corpus.ingest_document("suspicious-doc", SUSPICIOUS_TEXT)
    retriever = corpus.retriever

    retrieved_document_ids = {
        hit.document_id
        for chunk in suspicious.chunks
        for hit in retriever.query(retriever.build_signature_for_chunk(chunk))
    }

    assert "doc-b" in retrieved_document_ids


def test_real_path_populates_stage4_but_never_stage5_keys() -> None:
    pipeline = _make_pipeline()

    verdict = pipeline.check(
        suspicious_document_id="suspicious-doc",
        suspicious_text=SUSPICIOUS_TEXT,
        source_documents={"source-match": SOURCE_MATCH_TEXT},
    )

    assert _stage4_keys(verdict.raw_features) != []
    assert _stage5_keys(verdict.raw_features) == []
    assert any(key.startswith("stage1_") for key in verdict.raw_features)
    assert any(key.startswith("stage2_") for key in verdict.raw_features)
    assert any(key.startswith("stage3_") for key in verdict.raw_features)


def test_check_raises_without_any_indexed_source_documents() -> None:
    pipeline = PlagiarismPipeline()

    with pytest.raises(ValueError):
        pipeline.check(
            suspicious_document_id="suspicious-doc",
            suspicious_text="some text",
            source_documents={},
        )


def test_corpus_idf_weights_rank_rare_tokens_above_common_ones() -> None:
    corpus = PlagiarismCorpus()
    corpus.add_source_document("doc-1", "the common word appears in every document here")
    corpus.add_source_document("doc-2", "the common word appears in this document too")
    corpus.add_source_document("doc-3", "the common word appears alongside a rare zeolite")

    idf_weights = corpus.build_idf_weights()

    assert idf_weights["common"] < idf_weights["zeolite"]


def test_index_source_documents_then_check_reuses_indexed_corpus() -> None:
    pipeline = _make_pipeline()
    pipeline.index_source_documents({"source-match": SOURCE_MATCH_TEXT})

    verdict = pipeline.check(
        suspicious_document_id="suspicious-doc",
        suspicious_text=SUSPICIOUS_TEXT,
    )

    assert verdict.source_document_id == "source-match"
    assert verdict.label in (VerdictLabel.HIGH, VerdictLabel.CRITICAL)


class _StubSemanticOrchestrator:
    """Minimal stand-in exposing only the ``search_pair`` method the pipeline calls."""

    def __init__(self, result: Stage4Result) -> None:
        self._result = result

    def search_pair(self, *, suspicious_scope: TextScope, source_scope: TextScope) -> Stage4Result:
        return self._result


def _make_stub_stage4_result(
    *, suspicious_document_id: str, source_document_id: str
) -> Stage4Result:
    match = SemanticVectorMatch(
        suspicious_document_id=suspicious_document_id,
        source_document_id=source_document_id,
        suspicious_segment_id=f"{suspicious_document_id}:full:segment:00000000",
        source_segment_id=f"{source_document_id}:full:segment:00000000",
        suspicious_token_start=0,
        suspicious_token_end=5,
        source_token_start=0,
        source_token_end=5,
        suspicious_char_start=0,
        suspicious_char_end=20,
        source_char_start=0,
        source_char_end=20,
        raw_similarity=0.9,
        calibrated_similarity=0.9,
        suspicious_language="en",
        source_language="en",
        threshold=0.7,
    )
    features = Stage4Features(
        suspicious_segment_count=1,
        source_segment_count=1,
        raw_match_count=1,
        calibrated_match_count=1,
        suspicious_cache_hits=0,
        suspicious_cache_misses=1,
        source_cache_hits=0,
        source_cache_misses=1,
        encoder_batch_count=1,
        max_raw_similarity=0.9,
        mean_topk_calibrated_similarity=0.9,
        semantic_coverage=1.0,
    )
    return Stage4Result(
        suspicious_document_id=suspicious_document_id,
        source_document_id=source_document_id,
        suspicious_scope_id=f"{suspicious_document_id}:full",
        source_scope_id=f"{source_document_id}:full",
        suspicious_segments=(),
        source_segments=(),
        raw_matches=(),
        matches=(match,),
        features=features,
        warnings=(),
    )


def test_check_is_rescued_by_stage4_when_stage1_3_find_nothing() -> None:
    """Covers the ``_best_stage4_result`` fallback with an injected Stage 4 orchestrator.

    An empty-text source document alongside a substantive one exercises both
    the "no tokens to embed" skip and the real-match rescue path in the same
    call, deterministically -- without depending on any encoder's actual
    similarity math (see ``test_stage4_real_semantic.py`` for that).
    """

    stub_result = _make_stub_stage4_result(
        suspicious_document_id="suspicious-doc",
        source_document_id="source-substantive",
    )
    pipeline = PlagiarismPipeline(semantic_orchestrator=_StubSemanticOrchestrator(stub_result))
    pipeline.index_source_documents(
        {"source-empty": "", "source-substantive": "alpha beta gamma delta epsilon"}
    )

    verdict = pipeline.check(
        suspicious_document_id="suspicious-doc",
        suspicious_text="zzz completely disjoint vocabulary yyy unrelated xxx content",
    )

    assert verdict.source_document_id == "source-substantive"
    assert verdict.raw_features["stage4_calibrated_match_count"] >= 1


def test_check_with_empty_suspicious_text_finds_no_stage4_rescue() -> None:
    pipeline = _make_pipeline()
    pipeline.index_source_documents({"source-match": SOURCE_MATCH_TEXT})

    verdict = pipeline.check(
        suspicious_document_id="suspicious-doc",
        suspicious_text="",
    )

    assert verdict.source_document_id is None
    assert _stage4_keys(verdict.raw_features) == []
