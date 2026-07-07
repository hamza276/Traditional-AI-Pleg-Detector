"""Additive Stage 6 "ai-text" verdict head.

Wraps the untrained ``ai_text`` heuristic signals (see the ``ai_text``
package) through the SAME Stage 6 architecture used for the plagiarism
verdict -- ``FeatureAggregator`` -> ``RulesetFusionEngine`` -> calibration ->
explanation -- but using its OWN schema, weights, and bands, entirely
separate from ``FeatureAggregator.default_schema()`` / ``VerdictGenerator``.
Nothing in this module is imported by, or changes the behavior of, the
existing plagiarism verdict path (``VerdictGenerator``/``PlagiarismVerdict``
are untouched).

Everything here is explicitly-labeled untrained scaffolding: the feature
weights in ``Stage6Settings.ai_text_ruleset_default_feature_weights`` have
no statistical grounding yet and are placeholders pending real labeled
training data. Treat ``AiTextHeadResult.ai_generated_score`` as illustrative
plumbing, not a calibrated probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Mapping

from plagiarism_engine.ai_text import AiTextResult
from plagiarism_engine.ai_text import feature_names as ai_text_feature_names
from plagiarism_engine.settings import Stage6Settings, default_settings

from .explanations import ExplanationMapper, VerdictExplanation
from .feature_aggregation import (
    AggregatedFeatureVector,
    FeatureAggregator,
    FeatureSpec,
    FeatureStage,
    FusionFeatureSchema,
)
from .ml_engine import ModelPrediction, RulesetFusionEngine


class AiTextLabel(str, Enum):
    """Categorical ai-text verdict band (separate from plagiarism ``VerdictLabel``)."""

    LIKELY_HUMAN = "likely_human"
    UNCERTAIN = "uncertain"
    LIKELY_AI = "likely_ai"
    VERY_LIKELY_AI = "very_likely_ai"


@dataclass(frozen=True, slots=True)
class AiTextBand:
    """One calibrated ai-text probability band."""

    label: AiTextLabel
    lower_inclusive: float
    upper_exclusive: float
    decision_text: str

    def __post_init__(self) -> None:
        if not isinstance(self.label, AiTextLabel):
            object.__setattr__(self, "label", AiTextLabel(self.label))
        for name in ("lower_inclusive", "upper_exclusive"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
            if value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be in [0.0, 1.0].")
        if self.upper_exclusive <= self.lower_inclusive:
            raise ValueError("upper_exclusive must exceed lower_inclusive.")
        if not isinstance(self.decision_text, str) or not self.decision_text.strip():
            raise ValueError("decision_text must be a non-empty string.")


_DEFAULT_AI_TEXT_BANDS: tuple[AiTextBand, ...] = (
    AiTextBand(
        AiTextLabel.LIKELY_HUMAN,
        0.00,
        0.35,
        "Untrained heuristic does not indicate likely machine generation.",
    ),
    AiTextBand(
        AiTextLabel.UNCERTAIN,
        0.35,
        0.60,
        "Untrained heuristic is uncertain about machine generation.",
    ),
    AiTextBand(
        AiTextLabel.LIKELY_AI,
        0.60,
        0.80,
        "Untrained heuristic suggests possible machine generation.",
    ),
    AiTextBand(
        AiTextLabel.VERY_LIKELY_AI,
        0.80,
        1.00,
        "Untrained heuristic suggests likely machine generation.",
    ),
)


@dataclass(frozen=True, slots=True)
class AiTextCalibrationDecision:
    """Calibrated ai-text probability decision (``band``/``label`` are ``None`` iff abstained)."""

    probability: float
    label: AiTextLabel | None
    band: AiTextBand | None
    decision_text: str

    def __post_init__(self) -> None:
        if not isinstance(self.probability, (int, float)) or not math.isfinite(
            float(self.probability)
        ):
            raise ValueError("probability must be finite.")
        if self.probability < 0.0 or self.probability > 1.0:
            raise ValueError("probability must be in [0.0, 1.0].")
        if self.label is not None and not isinstance(self.label, AiTextLabel):
            object.__setattr__(self, "label", AiTextLabel(self.label))
        if self.band is not None and not isinstance(self.band, AiTextBand):
            raise TypeError("band must be an AiTextBand or None.")
        if (self.label is None) != (self.band is None):
            raise ValueError("label and band must both be set, or both be None.")
        if not isinstance(self.decision_text, str) or not self.decision_text.strip():
            raise ValueError("decision_text must be a non-empty string.")


@dataclass(frozen=True, slots=True)
class AiTextHeadResult:
    """Stage 6 ai-text verdict head: additive, alongside the plagiarism verdict."""

    document_id: str | None
    ai_generated_score: float
    label: AiTextLabel | None
    decision_text: str
    abstained: bool
    prediction: ModelPrediction
    feature_vector: AggregatedFeatureVector
    explanation: VerdictExplanation
    raw_features: Mapping[str, float]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.document_id is not None and (
            not isinstance(self.document_id, str) or not self.document_id.strip()
        ):
            raise ValueError("document_id must be a non-empty string or None.")
        if not isinstance(self.ai_generated_score, (int, float)) or not math.isfinite(
            float(self.ai_generated_score)
        ):
            raise ValueError("ai_generated_score must be finite.")
        if not 0.0 <= float(self.ai_generated_score) <= 1.0:
            raise ValueError("ai_generated_score must be in [0.0, 1.0].")
        if self.label is not None and not isinstance(self.label, AiTextLabel):
            object.__setattr__(self, "label", AiTextLabel(self.label))
        if not isinstance(self.decision_text, str) or not self.decision_text.strip():
            raise ValueError("decision_text must be a non-empty string.")
        if not isinstance(self.abstained, bool):
            raise TypeError("abstained must be a boolean.")
        if not isinstance(self.prediction, ModelPrediction):
            raise TypeError("prediction must be a ModelPrediction.")
        if not isinstance(self.feature_vector, AggregatedFeatureVector):
            raise TypeError("feature_vector must be an AggregatedFeatureVector.")
        if not isinstance(self.explanation, VerdictExplanation):
            raise TypeError("explanation must be a VerdictExplanation.")
        if not isinstance(self.raw_features, Mapping):
            raise TypeError("raw_features must be a mapping.")
        if not isinstance(self.warnings, tuple):
            raise TypeError("warnings must be a tuple.")


def default_ai_text_feature_schema() -> FusionFeatureSchema:
    """Return the deterministic default ai-text Stage 6 feature schema.

    Entirely separate from ``FeatureAggregator.default_schema()`` (the
    plagiarism schema) -- adding features here never changes the plagiarism
    verdict's feature count, values, or path.
    """

    specs: tuple[FeatureSpec, ...] = (
        FeatureSpec(
            ai_text_feature_names.HEURISTIC_PROBABILITY,
            FeatureStage.AI_TEXT_SIGNAL,
            0.0,
            1.0,
        ),
        FeatureSpec(
            ai_text_feature_names.PERPLEXITY_ZSCORE,
            FeatureStage.AI_TEXT_SIGNAL,
            -1.0,
            1.0,
        ),
        FeatureSpec(
            ai_text_feature_names.BURSTINESS_SIGNAL,
            FeatureStage.AI_TEXT_SIGNAL,
            -1.0,
            1.0,
        ),
        FeatureSpec(
            ai_text_feature_names.BINOCULARS_SIGNAL,
            FeatureStage.AI_TEXT_SIGNAL,
            -1.0,
            1.0,
        ),
        FeatureSpec(
            ai_text_feature_names.STYLOMETRY_SIGNAL,
            FeatureStage.AI_TEXT_SIGNAL,
            -1.0,
            1.0,
        ),
        FeatureSpec(
            ai_text_feature_names.CONFIDENCE,
            FeatureStage.AI_TEXT_SIGNAL,
            0.0,
            1.0,
        ),
    )
    return FusionFeatureSchema(
        schema_id="stage6.ai_text_default_schema",
        version="1.0.0",
        features=specs,
    )


class AiTextVerdictGenerator:
    """Turn an ``AiTextResult`` into a banded, explained Stage 6 verdict head."""

    def __init__(
        self,
        *,
        feature_aggregator: FeatureAggregator | None = None,
        fusion_engine: RulesetFusionEngine | None = None,
        explanation_mapper: ExplanationMapper | None = None,
        bands: tuple[AiTextBand, ...] | None = None,
        stage6_settings: Stage6Settings | None = None,
    ) -> None:
        """Create the ai-text verdict head generator."""

        resolved_settings = stage6_settings or default_settings.stage6
        if feature_aggregator is not None and not isinstance(
            feature_aggregator, FeatureAggregator
        ):
            raise TypeError("feature_aggregator must be FeatureAggregator or None.")
        if fusion_engine is not None and not isinstance(fusion_engine, RulesetFusionEngine):
            raise TypeError("fusion_engine must be a RulesetFusionEngine or None.")
        if explanation_mapper is not None and not isinstance(
            explanation_mapper, ExplanationMapper
        ):
            raise TypeError("explanation_mapper must be ExplanationMapper or None.")

        schema = default_ai_text_feature_schema()
        self._feature_aggregator = feature_aggregator or FeatureAggregator(
            schema=schema,
            stage6_settings=resolved_settings,
        )
        self._fusion_engine = fusion_engine or RulesetFusionEngine(
            schema=self._feature_aggregator.schema,
            feature_weights=resolved_settings.ai_text_ruleset_default_feature_weights,
            bias=resolved_settings.ai_text_ruleset_bias,
            model_id=resolved_settings.ai_text_ruleset_model_id,
            direction_scheme="ai_text",
            stage6_settings=resolved_settings,
        )
        self._explanation_mapper = explanation_mapper or ExplanationMapper(
            stage6_settings=resolved_settings,
        )
        self._bands = bands or _DEFAULT_AI_TEXT_BANDS

    def generate(
        self,
        *,
        ai_text_result: AiTextResult,
        document_id: str | None = None,
    ) -> AiTextHeadResult:
        """Generate the ai-text verdict head from one ``AiTextResult``."""

        if not isinstance(ai_text_result, AiTextResult):
            raise TypeError("ai_text_result must be an AiTextResult.")

        raw_features: dict[str, float] = {
            contribution.feature_name: contribution.raw_value
            for contribution in ai_text_result.per_feature_attributions
        }
        raw_features.setdefault(
            ai_text_feature_names.HEURISTIC_PROBABILITY,
            ai_text_result.ai_probability,
        )
        raw_features.setdefault(ai_text_feature_names.CONFIDENCE, ai_text_result.confidence)

        aggregated = self._feature_aggregator.aggregate(raw_features=raw_features)
        prediction = self._fusion_engine.predict(features=aggregated)
        warnings = tuple(
            dict.fromkeys(
                tuple(ai_text_result.warnings)
                + tuple(aggregated.warnings)
                + tuple(prediction.warnings)
            )
        )

        if ai_text_result.abstained:
            decision = AiTextCalibrationDecision(
                probability=prediction.probability,
                label=None,
                band=None,
                decision_text=(
                    "Abstained: insufficient token evidence to assess "
                    "machine-generation likelihood."
                ),
            )
        else:
            decision = self._decide(prediction.probability)

        reasons = self._explanation_mapper.build_reasons(attributions=prediction.attributions)
        explanation = VerdictExplanation(
            summary=self._summary(decision, abstained=ai_text_result.abstained),
            reasons=reasons,
            review_note=None,
            warnings=tuple(str(warning) for warning in warnings if str(warning)),
        )
        return AiTextHeadResult(
            document_id=document_id or ai_text_result.document_id,
            ai_generated_score=prediction.probability,
            label=decision.label,
            decision_text=decision.decision_text,
            abstained=ai_text_result.abstained,
            prediction=prediction,
            feature_vector=aggregated,
            explanation=explanation,
            raw_features=raw_features,
            warnings=warnings,
        )

    def _decide(self, probability: float) -> AiTextCalibrationDecision:
        for band in self._bands:
            if band.lower_inclusive <= probability < band.upper_exclusive:
                return AiTextCalibrationDecision(
                    probability=probability,
                    label=band.label,
                    band=band,
                    decision_text=band.decision_text,
                )
        band = self._bands[-1]
        return AiTextCalibrationDecision(
            probability=probability,
            label=band.label,
            band=band,
            decision_text=band.decision_text,
        )

    @staticmethod
    def _summary(decision: AiTextCalibrationDecision, *, abstained: bool) -> str:
        if abstained:
            return (
                "Abstained: not enough text to assess machine-generation "
                "likelihood reliably."
            )
        label_text = {
            AiTextLabel.LIKELY_HUMAN: (
                "The untrained ai-text heuristic does not indicate likely "
                "machine generation."
            ),
            AiTextLabel.UNCERTAIN: (
                "The untrained ai-text heuristic is uncertain about machine "
                "generation."
            ),
            AiTextLabel.LIKELY_AI: (
                "The untrained ai-text heuristic suggests possible machine "
                "generation."
            ),
            AiTextLabel.VERY_LIKELY_AI: (
                "The untrained ai-text heuristic suggests likely machine "
                "generation."
            ),
        }[decision.label]
        return (
            f"{label_text} Score={decision.probability:.4f}. This head is "
            "untrained scaffolding pending real training data."
        )
