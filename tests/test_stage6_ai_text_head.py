"""Tests for the additive Stage 6 ai-text verdict head.

Covers the required contract: the ai-text head returns a valid banded
verdict from ai_* features, and running it never disturbs the plagiarism
verdict computed on the same input (they are entirely separate schemas,
aggregators, and fusion engines).
"""

from __future__ import annotations

import pytest

from plagiarism_engine.ai_text import AiTextOrchestrator
from plagiarism_engine.stage6_ml_fusion import (
    AiTextBand,
    AiTextHeadResult,
    AiTextLabel,
    AiTextVerdictGenerator,
    FeatureAggregator,
    StrictnessLevel,
    VerdictGenerator,
    default_ai_text_feature_schema,
)

_AI_LIKE_TEXT = "The system processes the data. The system processes the data. " * 12
_PLAGIARISM_RAW_FEATURES = {
    "stage1_candidate_count": 3,
    "stage1_max_lsh_similarity": 0.8,
    "stage2_exact_tile_count": 2,
    "stage2_exact_token_count": 64,
    "stage2_suspicious_window_coverage": 0.7,
    "stage3_max_alignment_similarity": 0.82,
    "stage4_mean_topk_calibrated_similarity": 0.74,
    "stage4_semantic_coverage": 0.5,
    "stage5_max_anomaly_score": 2.0,
    "stage5_author_match_confidence": 0.2,
}


def test_plagiarism_schema_is_untouched_by_the_ai_text_head() -> None:
    """Guard: the plagiarism schema must stay at its historical 29 features."""

    schema = FeatureAggregator.default_schema()

    assert len(schema.features) == 29
    ai_text_names = set(default_ai_text_feature_schema().feature_names)
    assert ai_text_names.isdisjoint(schema.feature_names)


def test_ai_text_head_returns_valid_banded_verdict() -> None:
    orchestrator = AiTextOrchestrator()
    ai_text_result = orchestrator.analyze(_AI_LIKE_TEXT, document_id="doc-1")
    generator = AiTextVerdictGenerator()

    head = generator.generate(ai_text_result=ai_text_result, document_id="doc-1")

    assert isinstance(head, AiTextHeadResult)
    assert 0.0 <= head.ai_generated_score <= 1.0
    assert isinstance(head.label, AiTextLabel)
    assert head.abstained is False
    assert head.document_id == "doc-1"
    assert head.explanation.reasons
    assert all(
        reason.feature_name.startswith("ai_text_") for reason in head.explanation.reasons
    )


def test_ai_text_head_abstains_without_guessing_a_band() -> None:
    orchestrator = AiTextOrchestrator()
    ai_text_result = orchestrator.analyze("hi", document_id="doc-short")
    generator = AiTextVerdictGenerator()

    head = generator.generate(ai_text_result=ai_text_result, document_id="doc-short")

    assert head.abstained is True
    assert head.label is None
    assert "Abstained" in head.decision_text


def test_ai_text_head_never_disturbs_the_plagiarism_verdict_on_the_same_input() -> None:
    """Computing the ai-text head must not change the plagiarism verdict at all."""

    baseline_verdict = VerdictGenerator().generate(
        raw_features=dict(_PLAGIARISM_RAW_FEATURES),
        strictness=StrictnessLevel.STANDARD,
        document_id="suspicious-doc",
        source_document_id="source-doc",
    )

    # Now also run the ai-text head on unrelated text for the same document.
    orchestrator = AiTextOrchestrator()
    ai_text_result = orchestrator.analyze(_AI_LIKE_TEXT, document_id="suspicious-doc")
    AiTextVerdictGenerator().generate(ai_text_result=ai_text_result, document_id="suspicious-doc")

    # Recompute the plagiarism verdict with identical inputs -- must be identical.
    verdict_after = VerdictGenerator().generate(
        raw_features=dict(_PLAGIARISM_RAW_FEATURES),
        strictness=StrictnessLevel.STANDARD,
        document_id="suspicious-doc",
        source_document_id="source-doc",
    )

    assert verdict_after.probability == baseline_verdict.probability
    assert verdict_after.label == baseline_verdict.label
    assert verdict_after.raw_features == baseline_verdict.raw_features
    assert tuple(verdict_after.feature_vector.values) == tuple(
        baseline_verdict.feature_vector.values
    )
    assert verdict_after.feature_vector.schema == baseline_verdict.feature_vector.schema


def test_ai_text_head_rejects_wrong_result_type() -> None:
    generator = AiTextVerdictGenerator()

    with pytest.raises(TypeError):
        generator.generate(ai_text_result=object())  # type: ignore[arg-type]


def test_ai_text_band_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError):
        AiTextBand(AiTextLabel.UNCERTAIN, 0.5, 0.5, "invalid: equal bounds")
    with pytest.raises(ValueError):
        AiTextBand(AiTextLabel.UNCERTAIN, -0.1, 0.5, "invalid: negative lower bound")


def test_default_ai_text_feature_schema_is_stable() -> None:
    schema = default_ai_text_feature_schema()

    assert schema.schema_id == "stage6.ai_text_default_schema"
    assert len(schema.features) == 6
    assert "ai_text_heuristic_probability" in schema.feature_names
