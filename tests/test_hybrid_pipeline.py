"""Tests for the hybrid_pipeline module (plagiarism verdict + ai-text head)."""

from __future__ import annotations

import pytest

from plagiarism_engine.hybrid_pipeline import HybridVerdict, build_hybrid_verdict, run_ai_text_head
from plagiarism_engine.stage6_ml_fusion import (
    AiTextHeadResult,
    StrictnessLevel,
    VerdictGenerator,
)

_AI_LIKE_TEXT = "The system processes the data. The system processes the data. " * 12


def test_run_ai_text_head_returns_valid_result() -> None:
    head = run_ai_text_head(suspicious_text=_AI_LIKE_TEXT, document_id="doc-1")

    assert isinstance(head, AiTextHeadResult)
    assert head.document_id == "doc-1"
    assert 0.0 <= head.ai_generated_score <= 1.0


def test_run_ai_text_head_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        run_ai_text_head(suspicious_text=12345)  # type: ignore[arg-type]


def test_build_hybrid_verdict_pairs_plagiarism_and_ai_text_results() -> None:
    plagiarism_verdict = VerdictGenerator().generate(
        raw_features={"stage2_suspicious_window_coverage": 0.1},
        strictness=StrictnessLevel.STANDARD,
        document_id="doc-1",
        source_document_id="source-1",
    )

    hybrid = build_hybrid_verdict(
        plagiarism_verdict=plagiarism_verdict,
        suspicious_text=_AI_LIKE_TEXT,
    )

    assert isinstance(hybrid, HybridVerdict)
    assert hybrid.plagiarism_verdict is plagiarism_verdict
    assert isinstance(hybrid.ai_text, AiTextHeadResult)
    # document_id defaults to the plagiarism verdict's document_id.
    assert hybrid.ai_text.document_id == "doc-1"


def test_build_hybrid_verdict_rejects_wrong_verdict_type() -> None:
    with pytest.raises(TypeError):
        build_hybrid_verdict(
            plagiarism_verdict=object(),  # type: ignore[arg-type]
            suspicious_text=_AI_LIKE_TEXT,
        )


def test_hybrid_verdict_rejects_wrong_field_types() -> None:
    plagiarism_verdict = VerdictGenerator().generate(
        raw_features={},
        document_id="doc-1",
    )
    ai_text_head = run_ai_text_head(suspicious_text=_AI_LIKE_TEXT, document_id="doc-1")

    with pytest.raises(TypeError):
        HybridVerdict(plagiarism_verdict=object(), ai_text=ai_text_head)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        HybridVerdict(plagiarism_verdict=plagiarism_verdict, ai_text=object())  # type: ignore[arg-type]
