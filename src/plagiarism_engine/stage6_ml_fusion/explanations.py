"""Human-readable explanation mapping for Stage 6 fusion decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

from plagiarism_engine.settings import Stage6Settings, default_settings

from .calibration import CalibrationDecision, VerdictLabel
from .feature_aggregation import FeatureStage
from .ml_engine import VALID_ATTRIBUTION_DIRECTIONS, FeatureAttribution


@dataclass(frozen=True, slots=True)
class ExplanationReason:
    """One human-readable reason attached to a verdict."""

    feature_name: str
    stage: FeatureStage
    message: str
    contribution: float
    direction: str

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ValueError("feature_name must be a non-empty string.")
        if not isinstance(self.stage, FeatureStage):
            object.__setattr__(self, "stage", FeatureStage(self.stage))
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("message must be a non-empty string.")
        if not isinstance(self.contribution, (int, float)) or not math.isfinite(
            float(self.contribution)
        ):
            raise ValueError("contribution must be finite.")
        if self.direction not in VALID_ATTRIBUTION_DIRECTIONS:
            raise ValueError("direction must be a known attribution direction.")


@dataclass(frozen=True, slots=True)
class VerdictExplanation:
    """Explainable summary for a Stage 6 verdict."""

    summary: str
    reasons: tuple[ExplanationReason, ...]
    review_note: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise ValueError("summary must be a non-empty string.")
        if not isinstance(self.reasons, tuple):
            raise TypeError("reasons must be a tuple.")
        if any(not isinstance(reason, ExplanationReason) for reason in self.reasons):
            raise TypeError("reasons must contain ExplanationReason objects.")
        if self.review_note is not None and not isinstance(self.review_note, str):
            raise TypeError("review_note must be a string or None.")
        if not isinstance(self.warnings, tuple):
            raise TypeError("warnings must be a tuple.")


class ExplanationMapper:
    """Map model attributions into user-facing explanation reasons."""

    def __init__(
        self,
        *,
        max_reasons: int | None = None,
        stage6_settings: Stage6Settings | None = None,
    ) -> None:
        """Create an explanation mapper.

        Args:
            max_reasons: Maximum number of reasons returned by
                ``build_reasons``. Defaults to ``stage6_settings.max_reasons``
                when omitted.
            stage6_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 6 group.
        """

        resolved_settings = stage6_settings or default_settings.stage6
        if max_reasons is None:
            max_reasons = resolved_settings.max_reasons

        if not isinstance(max_reasons, int):
            raise TypeError("max_reasons must be an integer.")
        if max_reasons <= 0:
            raise ValueError("max_reasons must be greater than zero.")
        self._max_reasons = max_reasons

    def build_reasons(
        self,
        *,
        attributions: Sequence[FeatureAttribution],
        max_reasons: int | None = None,
    ) -> tuple[ExplanationReason, ...]:
        """Map top feature attributions to human-readable evidence strings."""

        if not isinstance(attributions, Sequence):
            raise TypeError("attributions must be a sequence.")
        limit = self._max_reasons if max_reasons is None else max_reasons
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("max_reasons must be a positive integer.")

        ordered = sorted(
            attributions,
            key=lambda item: (
                -abs(item.contribution),
                item.feature_name,
            ),
        )
        reasons: list[ExplanationReason] = []
        for attribution in ordered:
            if not isinstance(attribution, FeatureAttribution):
                raise TypeError("attributions must contain FeatureAttribution objects.")
            if attribution.direction == "neutral" or abs(attribution.contribution) <= 1e-12:
                continue
            reasons.append(
                ExplanationReason(
                    feature_name=attribution.feature_name,
                    stage=attribution.stage,
                    message=self._message_for_attribution(attribution),
                    contribution=attribution.contribution,
                    direction=attribution.direction,
                )
            )
            if len(reasons) >= limit:
                break
        return tuple(reasons)

    def build_explanation(
        self,
        *,
        decision: CalibrationDecision,
        attributions: Sequence[FeatureAttribution],
        warnings: Sequence[str] = (),
    ) -> VerdictExplanation:
        """Build the final explanation bundle for a verdict."""

        if not isinstance(decision, CalibrationDecision):
            raise TypeError("decision must be a CalibrationDecision.")
        if not isinstance(warnings, Sequence):
            raise TypeError("warnings must be a sequence.")
        reasons = self.build_reasons(attributions=attributions)
        review_note = (
            "The score is close to a threshold boundary and should be reviewed."
            if decision.within_review_margin
            else None
        )
        return VerdictExplanation(
            summary=self._summary_for_decision(decision),
            reasons=reasons,
            review_note=review_note,
            warnings=tuple(str(warning) for warning in warnings if str(warning)),
        )

    @staticmethod
    def _summary_for_decision(decision: CalibrationDecision) -> str:
        label_text = {
            VerdictLabel.CLEAR: "The fused evidence does not indicate likely plagiarism.",
            VerdictLabel.LOW: "The fused evidence indicates a weak plagiarism signal.",
            VerdictLabel.MODERATE: "The fused evidence indicates a moderate plagiarism signal.",
            VerdictLabel.HIGH: "The fused evidence indicates a strong plagiarism signal.",
            VerdictLabel.CRITICAL: "The fused evidence indicates a critical plagiarism signal.",
        }[decision.label]
        return f"{label_text} Probability={decision.probability:.4f}."

    def _message_for_attribution(self, attribution: FeatureAttribution) -> str:
        feature = attribution.feature_name
        value = attribution.raw_value
        # Based on the contribution's sign directly (not a direction-string
        # comparison) so this reads correctly under any direction_scheme --
        # for the default "plagiarism" scheme this is exactly equivalent to
        # the previous ``direction == "supports_plagiarism"`` check, since
        # RulesetFusionEngine.predict() only ever assigns that string when
        # contribution > 0.0.
        direction = "increases" if attribution.contribution > 0.0 else "decreases"

        if attribution.stage == FeatureStage.STAGE1_RETRIEVAL:
            return (
                f"Stage 1 retrieval feature {feature}={value:.4g} {direction} the fused score "
                "because candidate retrieval found similar source material."
            )
        if attribution.stage == FeatureStage.STAGE2_EXACT:
            return (
                f"Stage 2 exact-match feature {feature}={value:.4g} {direction} the fused score "
                "based on exact token overlap and coverage evidence."
            )
        if attribution.stage == FeatureStage.STAGE3_ALIGNMENT:
            return (
                f"Stage 3 local-alignment feature {feature}={value:.4g} {direction} the fused score "
                "through alignment, gap, or syntax similarity evidence."
            )
        if attribution.stage == FeatureStage.STAGE4_SEMANTIC:
            return (
                f"Stage 4 semantic feature {feature}={value:.4g} {direction} the fused score "
                "using vector similarity and cross-lingual coverage evidence."
            )
        if attribution.stage == FeatureStage.STAGE5_STYLOMETRY:
            return (
                f"Stage 5 stylometry feature {feature}={value:.4g} {direction} the fused score "
                "from author-style consistency or author-profile evidence."
            )
        if attribution.stage == FeatureStage.AI_TEXT_SIGNAL:
            return (
                f"ai_text feature {feature}={value:.4g} {direction} the fused score "
                "from an untrained perplexity/burstiness/binoculars/stylometry "
                "heuristic pending real training data."
            )
        return (
            f"Cross-stage feature {feature}={value:.4g} {direction} the fused score."
        )
