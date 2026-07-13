"""Inference wrappers for Stage 6 ML evidence fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Protocol, runtime_checkable

import numpy as np

from plagiarism_engine.settings import Stage6Settings, default_settings

from .feature_aggregation import (
    AggregatedFeatureVector,
    FeatureStage,
    FusionFeatureSchema,
)

# Named direction vocabularies a RulesetFusionEngine instance can emit,
# selected via its ``direction_scheme`` constructor argument. "plagiarism" is
# the historical default (unchanged for every existing caller); "ai_text" is
# additive, used only by stage6_ml_fusion.ai_text_head's own engine instance
# so its attributions/explanations never claim to be about plagiarism.
DIRECTION_SCHEMES: dict[str, tuple[str, str]] = {
    "plagiarism": ("supports_plagiarism", "supports_originality"),
    "ai_text": ("supports_ai_generated", "supports_human_written"),
}

VALID_ATTRIBUTION_DIRECTIONS: frozenset[str] = frozenset(
    {"neutral"}.union(*DIRECTION_SCHEMES.values())
)


@dataclass(frozen=True, slots=True)
class FeatureAttribution:
    """One feature-level contribution to a fusion prediction."""

    feature_name: str
    stage: FeatureStage
    raw_value: float
    normalized_value: float
    weight: float
    contribution: float
    direction: str

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ValueError("feature_name must be a non-empty string.")
        if not isinstance(self.stage, FeatureStage):
            object.__setattr__(self, "stage", FeatureStage(self.stage))
        for name in ("raw_value", "normalized_value", "weight", "contribution"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        if self.direction not in VALID_ATTRIBUTION_DIRECTIONS:
            raise ValueError("direction must be a known attribution direction.")


@dataclass(frozen=True, slots=True)
class ModelPrediction:
    """Output of a Stage 6 fusion model."""

    probability: float
    raw_score: float
    model_id: str
    attributions: tuple[FeatureAttribution, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.probability, (int, float)) or not math.isfinite(
            float(self.probability)
        ):
            raise ValueError("probability must be finite.")
        if self.probability < 0.0 or self.probability > 1.0:
            raise ValueError("probability must be in [0.0, 1.0].")
        if not isinstance(self.raw_score, (int, float)) or not math.isfinite(
            float(self.raw_score)
        ):
            raise ValueError("raw_score must be finite.")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not isinstance(self.attributions, tuple):
            raise TypeError("attributions must be a tuple.")
        if any(not isinstance(item, FeatureAttribution) for item in self.attributions):
            raise TypeError("attributions must contain FeatureAttribution objects.")
        if not isinstance(self.warnings, tuple):
            raise TypeError("warnings must be a tuple.")


@runtime_checkable
class MLFusionEngine(Protocol):
    """Inference boundary for Stage 6 fusion models."""

    def predict(self, *, features: AggregatedFeatureVector) -> ModelPrediction:
        """Return a plagiarism probability and feature attributions."""


class RulesetFusionEngine:
    """Deterministic fallback fusion engine used before a trained model exists."""

    def __init__(
        self,
        *,
        schema: FusionFeatureSchema | None = None,
        feature_weights: Mapping[str, float] | None = None,
        bias: float | None = None,
        model_id: str | None = None,
        direction_scheme: str = "plagiarism",
        stage6_settings: Stage6Settings | None = None,
    ) -> None:
        """Create a deterministic weighted-sum fusion engine.

        Args:
            schema: Ordered Stage 6 schema, or ``None`` to accept any schema.
            feature_weights: Optional explicit per-feature weight overrides.
                Feature names absent here fall back to
                ``stage6_settings.ruleset_default_feature_weights``, and
                names absent from that mapping fall back to
                ``stage6_settings.ruleset_default_feature_weight_fallback``.
            bias: Fixed additive bias applied before the sigmoid. Defaults to
                ``stage6_settings.ruleset_bias`` when omitted.
            model_id: Stable model identifier. Defaults to
                ``stage6_settings.ruleset_model_id`` when omitted.
            direction_scheme: Which named vocabulary (see
                ``DIRECTION_SCHEMES``) ``predict()`` uses to label positive
                vs. negative contributions. Defaults to ``"plagiarism"`` (the
                historical ``"supports_plagiarism"``/``"supports_originality"``
                strings), preserving every existing caller's behavior
                exactly; ``stage6_ml_fusion.ai_text_head`` is the only
                caller that passes ``"ai_text"``.
            stage6_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 6 group.
        """

        resolved_settings = stage6_settings or default_settings.stage6
        if bias is None:
            bias = resolved_settings.ruleset_bias
        if model_id is None:
            model_id = resolved_settings.ruleset_model_id

        if schema is not None and not isinstance(schema, FusionFeatureSchema):
            raise TypeError("schema must be FusionFeatureSchema or None.")
        if feature_weights is not None and not isinstance(feature_weights, Mapping):
            raise TypeError("feature_weights must be a mapping or None.")
        if not isinstance(bias, (int, float)) or not math.isfinite(float(bias)):
            raise ValueError("bias must be finite.")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if direction_scheme not in DIRECTION_SCHEMES:
            raise ValueError(f"unsupported direction_scheme: {direction_scheme!r}.")
        self._schema = schema
        self._feature_weights = dict(feature_weights or {})
        self._bias = float(bias)
        self._model_id = model_id
        self._positive_direction, self._negative_direction = DIRECTION_SCHEMES[
            direction_scheme
        ]
        self._default_feature_weights = resolved_settings.ruleset_default_feature_weights
        self._default_feature_weight_fallback = (
            resolved_settings.ruleset_default_feature_weight_fallback
        )

    @property
    def model_id(self) -> str:
        """Return the deterministic fallback model id."""

        return self._model_id

    def predict(self, *, features: AggregatedFeatureVector) -> ModelPrediction:
        """Return a deterministic probability from an ordered feature vector."""

        if not isinstance(features, AggregatedFeatureVector):
            raise TypeError("features must be an AggregatedFeatureVector.")
        if self._schema is not None and features.schema != self._schema:
            raise ValueError("feature vector schema does not match engine schema.")

        raw_score = self._bias
        attributions: list[FeatureAttribution] = []
        for index, spec in enumerate(features.schema.features):
            raw_value = float(features.values[index])
            normalized = self._normalize_feature(spec.name, raw_value)
            weight = self._weight_for_feature(spec.name)
            contribution = float(weight * normalized)
            raw_score += contribution
            if contribution > 0.0:
                direction = self._positive_direction
            elif contribution < 0.0:
                direction = self._negative_direction
            else:
                direction = "neutral"
            attributions.append(
                FeatureAttribution(
                    feature_name=spec.name,
                    stage=spec.stage,
                    raw_value=raw_value,
                    normalized_value=normalized,
                    weight=weight,
                    contribution=contribution,
                    direction=direction,
                )
            )

        probability = self._sigmoid(raw_score)
        attributions.sort(
            key=lambda item: (
                -abs(item.contribution),
                item.feature_name,
            )
        )
        warnings = list(features.warnings)
        if bool(np.any(features.imputed_mask)):
            warnings.append("one or more Stage 6 model features were imputed.")
        return ModelPrediction(
            probability=probability,
            raw_score=float(raw_score),
            model_id=self._model_id,
            attributions=tuple(attributions),
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def _weight_for_feature(self, feature_name: str) -> float:
        if feature_name in self._feature_weights:
            weight = float(self._feature_weights[feature_name])
            if not math.isfinite(weight):
                raise ValueError(f"feature weight for {feature_name!r} is non-finite.")
            return weight
        return self._default_feature_weights.get(
            feature_name,
            self._default_feature_weight_fallback,
        )

    @staticmethod
    def _normalize_feature(feature_name: str, value: float) -> float:
        if not math.isfinite(value):
            return 0.0
        if "similarity" in feature_name or "coverage" in feature_name or "ratio" in feature_name:
            return float(max(0.0, min(1.0, value)))
        if "confidence" in feature_name:
            return float(max(0.0, min(1.0, value)))
        if "anomaly_score" in feature_name:
            return float(max(0.0, min(1.0, value / 8.0)))
        if "count" in feature_name or "token" in feature_name or "len" in feature_name:
            return float(max(0.0, min(1.0, math.log1p(max(0.0, value)) / math.log1p(1000.0))))
        return float(max(-1.0, min(1.0, value)))

    @staticmethod
    def _sigmoid(score: float) -> float:
        if score >= 0.0:
            z = math.exp(-min(score, 80.0))
            return float(1.0 / (1.0 + z))
        z = math.exp(max(score, -80.0))
        return float(z / (1.0 + z))


class TreeEnsembleFusionEngine(RulesetFusionEngine):
    """Dummy tree-ensemble-compatible wrapper for smoke testing.

    This class intentionally delegates to the deterministic ruleset while the
    real trained artifact is unavailable. It preserves the expected inference
    shape for later replacement by XGBoost/LightGBM/CatBoost adapters.
    """

    def __init__(
        self,
        *,
        schema: FusionFeatureSchema | None = None,
        stage6_settings: Stage6Settings | None = None,
    ) -> None:
        resolved_settings = stage6_settings or default_settings.stage6
        super().__init__(
            schema=schema,
            bias=resolved_settings.tree_ensemble_bias,
            model_id=resolved_settings.tree_ensemble_model_id,
            stage6_settings=stage6_settings,
        )
