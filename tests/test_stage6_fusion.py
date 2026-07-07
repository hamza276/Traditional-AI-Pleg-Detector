"""Stage 6 ML fusion and verdict contract tests."""

from __future__ import annotations

import numpy as np
import pytest

from plagiarism_engine.stage6_ml_fusion.calibration import (
    StrictnessLevel,
    ThresholdCalibrator,
    VerdictLabel,
)
from plagiarism_engine.stage6_ml_fusion.feature_aggregation import FeatureAggregator
from plagiarism_engine.stage6_ml_fusion.ml_engine import RulesetFusionEngine
from plagiarism_engine.stage6_ml_fusion.verdict_generator import (
    PlagiarismVerdict,
    VerdictGenerator,
)


def test_feature_aggregator_ordered_float32_and_missing_imputation() -> None:
    aggregator = FeatureAggregator()

    vector = aggregator.aggregate(
        raw_features={
            "stage2_exact_token_count": 42,
            "stage3_max_alignment_similarity": 0.8,
            "stage4_max_raw_similarity": "0.7",
        }
    )

    assert vector.values.dtype == np.float32
    assert np.all(np.isfinite(vector.values))
    assert bool(np.any(vector.missing_mask))
    assert bool(np.any(vector.imputed_mask))
    assert vector.schema.feature_names[0] == "stage1_candidate_count"


def test_ruleset_fusion_engine_probability_is_bounded() -> None:
    aggregator = FeatureAggregator()
    vector = aggregator.aggregate(
        raw_features={
            "stage2_suspicious_window_coverage": 0.9,
            "stage3_max_alignment_similarity": 0.8,
            "stage4_mean_topk_calibrated_similarity": 0.75,
        }
    )

    prediction = RulesetFusionEngine(schema=aggregator.schema).predict(features=vector)

    assert 0.0 <= prediction.probability <= 1.0
    assert np.isfinite(prediction.raw_score)
    assert prediction.attributions


def test_ruleset_fusion_engine_default_direction_scheme_is_unchanged() -> None:
    """Regression guard for the additive ai_text direction_scheme parameter."""

    aggregator = FeatureAggregator()
    vector = aggregator.aggregate(
        raw_features={"stage3_max_alignment_similarity": 0.9},
    )

    prediction = RulesetFusionEngine(schema=aggregator.schema).predict(features=vector)

    positive = next(a for a in prediction.attributions if a.contribution > 0.0)
    assert positive.direction == "supports_plagiarism"


def test_ruleset_fusion_engine_ai_text_direction_scheme() -> None:
    aggregator = FeatureAggregator()
    vector = aggregator.aggregate(
        raw_features={"stage3_max_alignment_similarity": 0.9},
    )

    prediction = RulesetFusionEngine(
        schema=aggregator.schema,
        direction_scheme="ai_text",
    ).predict(features=vector)

    positive = next(a for a in prediction.attributions if a.contribution > 0.0)
    assert positive.direction == "supports_ai_generated"


def test_ruleset_fusion_engine_rejects_unsupported_direction_scheme() -> None:
    with pytest.raises(ValueError, match="direction_scheme"):
        RulesetFusionEngine(direction_scheme="not-a-real-scheme")


def test_threshold_calibrator_boundary_cases_use_existing_standard_enum() -> None:
    assert StrictnessLevel.STANDARD.value == "standard"
    calibrator = ThresholdCalibrator()

    low = calibrator.decide(probability=0.25, strictness=StrictnessLevel.STANDARD)
    critical = calibrator.decide(probability=1.0, strictness=StrictnessLevel.STANDARD)
    review = calibrator.decide(probability=0.24, strictness=StrictnessLevel.STANDARD)

    assert low.label == VerdictLabel.LOW
    assert critical.label == VerdictLabel.CRITICAL
    assert review.within_review_margin


def test_verdict_generator_end_to_end_smoke_and_explanations() -> None:
    verdict = VerdictGenerator().generate(
        raw_features={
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
        },
        strictness=StrictnessLevel.STANDARD,
        document_id="suspicious-doc",
        source_document_id="source-doc",
    )

    assert isinstance(verdict, PlagiarismVerdict)
    assert 0.0 <= verdict.probability <= 1.0
    assert verdict.document_id == "suspicious-doc"
    assert verdict.explanation.reasons
    assert verdict.feature_vector.values.dtype == np.float32
