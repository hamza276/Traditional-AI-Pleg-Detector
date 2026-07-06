"""Integration tests for the real Stage 1->2->3 plagiarism pipeline.

These tests exercise ``orchestration.plagiarism_pipeline`` end-to-end: real
Stage 1 retrieval, real Stage 2 exact tiling, and real Stage 3 local
alignment feeding into Stage 6's ``VerdictGenerator`` -- no token-Jaccard
heuristics from ``pipeline_runner.run_deterministic_pipeline``.

A small ``chunk_size``/``overlap`` override is used throughout so that a
short embedded shared passage lands in its own high-overlap chunk instead of
being diluted by surrounding unrelated text across one large default-sized
(500-token) chunk.
"""

from __future__ import annotations

import pytest

from plagiarism_engine.orchestration import PlagiarismCorpus, PlagiarismPipeline
from plagiarism_engine.settings import Stage1Settings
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


def _stage45_keys(raw_features: dict) -> list[str]:
    return [key for key in raw_features if key.startswith(("stage4_", "stage5_"))]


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

    # The real path never emits Stage 4/5 keys.
    assert _stage45_keys(verdict.raw_features) == []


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
    assert _stage45_keys(verdict.raw_features) == []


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


def test_real_path_never_populates_stage4_or_stage5_keys() -> None:
    pipeline = _make_pipeline()

    verdict = pipeline.check(
        suspicious_document_id="suspicious-doc",
        suspicious_text=SUSPICIOUS_TEXT,
        source_documents={"source-match": SOURCE_MATCH_TEXT},
    )

    assert _stage45_keys(verdict.raw_features) == []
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
