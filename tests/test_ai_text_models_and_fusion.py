"""Validation and direct-unit tests for ai_text models and heuristic_fusion."""

from __future__ import annotations

import math

import pytest

from plagiarism_engine.ai_text import feature_names as fn
from plagiarism_engine.ai_text.heuristic_fusion import combine_signals
from plagiarism_engine.ai_text.models import (
    AiTextResult,
    FeatureContribution,
    PerplexityFeatures,
    ZeroShotScore,
)
from plagiarism_engine.settings import AiTextSettings

# ---------------------------------------------------------------------------
# FeatureContribution
# ---------------------------------------------------------------------------


def test_feature_contribution_rejects_unknown_direction() -> None:
    with pytest.raises(ValueError):
        FeatureContribution(
            feature_name="x",
            raw_value=1.0,
            weight=1.0,
            contribution=1.0,
            direction="not_a_real_direction",
        )


def test_feature_contribution_rejects_empty_name() -> None:
    with pytest.raises(ValueError):
        FeatureContribution(
            feature_name="  ",
            raw_value=1.0,
            weight=1.0,
            contribution=1.0,
            direction="neutral",
        )


def test_feature_contribution_rejects_non_finite_value() -> None:
    with pytest.raises(ValueError):
        FeatureContribution(
            feature_name="x",
            raw_value=math.inf,
            weight=1.0,
            contribution=1.0,
            direction="neutral",
        )


# ---------------------------------------------------------------------------
# PerplexityFeatures / ZeroShotScore
# ---------------------------------------------------------------------------


def test_perplexity_features_rejects_non_positive_perplexity() -> None:
    with pytest.raises(ValueError):
        PerplexityFeatures(
            token_count=5,
            mean_log_prob=-1.0,
            document_perplexity=0.0,
            burstiness=0.5,
            min_log_prob=-2.0,
            max_log_prob=-0.5,
            model_id="test",
        )


def test_zero_shot_score_rejects_non_positive_binoculars_score() -> None:
    with pytest.raises(ValueError):
        ZeroShotScore(
            binoculars_score=0.0,
            observer_perplexity=1.0,
            cross_perplexity=1.0,
            token_count=5,
            observer_model_id="a",
            performer_model_id="b",
        )


# ---------------------------------------------------------------------------
# AiTextResult
# ---------------------------------------------------------------------------


def _valid_result_kwargs() -> dict:
    return dict(
        document_id="doc-1",
        ai_probability=0.5,
        confidence=0.5,
        per_feature_attributions=(),
        abstained=False,
        token_count=10,
        model_id="ai_text.untrained_heuristic.v1",
    )


def test_ai_text_result_rejects_out_of_range_probability() -> None:
    kwargs = _valid_result_kwargs()
    kwargs["ai_probability"] = 1.5
    with pytest.raises(ValueError):
        AiTextResult(**kwargs)


def test_ai_text_result_rejects_negative_token_count() -> None:
    kwargs = _valid_result_kwargs()
    kwargs["token_count"] = -1
    with pytest.raises(ValueError):
        AiTextResult(**kwargs)


def test_ai_text_result_accepts_none_document_id() -> None:
    kwargs = _valid_result_kwargs()
    kwargs["document_id"] = None
    result = AiTextResult(**kwargs)
    assert result.document_id is None


# ---------------------------------------------------------------------------
# heuristic_fusion.combine_signals
# ---------------------------------------------------------------------------


def test_combine_signals_diagnostic_attributions_never_contribute() -> None:
    perplexity = PerplexityFeatures(
        token_count=100,
        mean_log_prob=-2.0,
        document_perplexity=7.39,
        burstiness=1.0,
        min_log_prob=-5.0,
        max_log_prob=-0.5,
        model_id="mock",
    )
    zero_shot = ZeroShotScore(
        binoculars_score=0.8,
        observer_perplexity=7.39,
        cross_perplexity=9.24,
        token_count=100,
        observer_model_id="mock-observer",
        performer_model_id="mock-performer",
    )

    _, _, attributions, _ = combine_signals(
        perplexity=perplexity,
        zero_shot=zero_shot,
        text="the cat sat on the mat " * 20,
    )

    diagnostic_names = {
        fn.DOCUMENT_PERPLEXITY,
        fn.MEAN_LOG_PROB,
        fn.RAW_BURSTINESS,
        fn.RAW_BINOCULARS_SCORE,
        fn.TOKEN_COUNT,
    }
    diagnostics = [a for a in attributions if a.feature_name in diagnostic_names]
    assert len(diagnostics) == len(diagnostic_names)
    assert all(item.weight == 0.0 for item in diagnostics)
    assert all(item.contribution == 0.0 for item in diagnostics)
    assert all(item.direction == "neutral" for item in diagnostics)


def test_combine_signals_probability_is_bounded() -> None:
    perplexity = PerplexityFeatures(
        token_count=50,
        mean_log_prob=-1.0,
        document_perplexity=2.72,
        burstiness=0.2,
        min_log_prob=-3.0,
        max_log_prob=-0.1,
        model_id="mock",
    )
    zero_shot = ZeroShotScore(
        binoculars_score=0.3,
        observer_perplexity=2.72,
        cross_perplexity=9.0,
        token_count=50,
        observer_model_id="mock-observer",
        performer_model_id="mock-performer",
    )

    probability, confidence, attributions, warnings = combine_signals(
        perplexity=perplexity,
        zero_shot=zero_shot,
        text="short text with few tokens",
    )

    assert 0.0 <= probability <= 1.0
    assert 0.0 <= confidence <= 1.0
    assert attributions
    assert isinstance(warnings, tuple)


def test_combine_signals_respects_custom_settings_weights() -> None:
    perplexity = PerplexityFeatures(
        token_count=100,
        mean_log_prob=-1.0,
        document_perplexity=2.72,
        burstiness=0.2,
        min_log_prob=-3.0,
        max_log_prob=-0.1,
        model_id="mock",
    )
    zero_shot = ZeroShotScore(
        binoculars_score=1.0,
        observer_perplexity=2.72,
        cross_perplexity=2.72,
        token_count=100,
        observer_model_id="mock-observer",
        performer_model_id="mock-performer",
    )
    settings = AiTextSettings(
        heuristic_bias=0.0,
        heuristic_feature_weights={fn.PERPLEXITY_ZSCORE: 10.0},
        heuristic_default_feature_weight_fallback=0.0,
    )

    probability, _, attributions, _ = combine_signals(
        perplexity=perplexity,
        zero_shot=zero_shot,
        text="the cat sat on the mat " * 20,
        ai_text_settings=settings,
    )

    perplexity_zscore_attr = next(
        a for a in attributions if a.feature_name == fn.PERPLEXITY_ZSCORE
    )
    assert perplexity_zscore_attr.weight == 10.0
    # A large positive weight on a positive signal should push probability high.
    assert probability > 0.9
