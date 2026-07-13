"""Coverage for Stage 6 settings-fallback branches.

Each Stage 6 constructor below resolves one or more parameters from injected
(or default) settings whenever the caller omits the corresponding constructor
argument. Pre-existing Stage 6 tests always pass these arguments explicitly
(or only exercise one field per class), so most of these fallback branches
were never exercised at the value-assertion level. These tests construct the
objects with the arguments omitted so the fallback-to-settings code path
actually runs, and assert the effective value equals the settings default.
"""

from __future__ import annotations

from plagiarism_engine.settings import PlagEngineSettings, default_settings
from plagiarism_engine.stage6_ml_fusion.explanations import ExplanationMapper
from plagiarism_engine.stage6_ml_fusion.feature_aggregation import FeatureAggregator
from plagiarism_engine.stage6_ml_fusion.ml_engine import (
    RulesetFusionEngine,
    TreeEnsembleFusionEngine,
)


def test_feature_aggregator_falls_back_to_settings_default() -> None:
    assert default_settings.stage6.clip_out_of_range is True

    aggregator = FeatureAggregator()

    assert aggregator._clip_out_of_range is True


def test_feature_aggregator_clip_out_of_range_env_override_flows_through_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE6__CLIP_OUT_OF_RANGE", "false")
    fresh = PlagEngineSettings()
    assert fresh.stage6.clip_out_of_range is False

    aggregator = FeatureAggregator(stage6_settings=fresh.stage6)
    assert aggregator._clip_out_of_range is False

    # Omitting the injected settings still yields the historical default.
    unaffected = FeatureAggregator()
    assert unaffected._clip_out_of_range is True


def test_explanation_mapper_falls_back_to_settings_default() -> None:
    assert default_settings.stage6.max_reasons == 8

    mapper = ExplanationMapper()

    assert mapper._max_reasons == 8


def test_ruleset_fusion_engine_bias_falls_back_to_settings_default() -> None:
    assert default_settings.stage6.ruleset_bias == -2.20

    engine = RulesetFusionEngine()

    assert engine._bias == -2.20


def test_tree_ensemble_fusion_engine_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage6.tree_ensemble_bias == -2.00
    assert default_settings.stage6.tree_ensemble_model_id == "stage6.dummy_tree_ensemble.v1"

    engine = TreeEnsembleFusionEngine()

    assert engine._bias == -2.00
    assert engine.model_id == "stage6.dummy_tree_ensemble.v1"


def test_tree_ensemble_fusion_engine_model_id_env_override_flows_through_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE6__TREE_ENSEMBLE_MODEL_ID", "custom-tree-v9")
    fresh = PlagEngineSettings()
    assert fresh.stage6.tree_ensemble_model_id == "custom-tree-v9"

    engine = TreeEnsembleFusionEngine(stage6_settings=fresh.stage6)
    assert engine.model_id == "custom-tree-v9"

    # Omitting the injected settings still yields the historical default.
    unaffected = TreeEnsembleFusionEngine()
    assert unaffected.model_id == "stage6.dummy_tree_ensemble.v1"
