"""Core data models for the ai_text (machine-generated-text detection) package.

Everything in this package is additive scaffolding for a phase with no GPU
and no labeled training data available. ``AiTextResult.ai_probability`` is
produced by an explicitly untrained heuristic (see ``heuristic_fusion.py``),
not a trained classifier -- treat it as illustrative plumbing pending real
training data, never as a calibrated accuracy claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass(frozen=True, slots=True)
class FeatureContribution:
    """One named signal's raw value and its contribution to the Part-A heuristic.

    Mirrors the shape of Stage 6's ``FeatureAttribution`` but is intentionally
    independent (no import of ``stage6_ml_fusion``): ``ai_text`` must stay
    free of any dependency on Stage 6, since Stage 6 depends on ``ai_text``
    (never the reverse) to avoid a circular import.
    """

    feature_name: str
    raw_value: float
    weight: float
    contribution: float
    direction: str

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ValueError("feature_name must be a non-empty string.")
        for name in ("raw_value", "weight", "contribution"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        if self.direction not in {
            "supports_ai_generated",
            "supports_human_written",
            "neutral",
        }:
            raise ValueError("direction must be a known attribution direction.")


@dataclass(frozen=True, slots=True)
class PerplexityFeatures:
    """Per-token-log-prob-derived perplexity and burstiness for one document."""

    token_count: int
    mean_log_prob: float
    document_perplexity: float
    burstiness: float
    min_log_prob: float
    max_log_prob: float
    model_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.token_count, int) or self.token_count < 0:
            raise ValueError("token_count must be a non-negative integer.")
        for name in (
            "mean_log_prob",
            "document_perplexity",
            "burstiness",
            "min_log_prob",
            "max_log_prob",
        ):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        if self.document_perplexity <= 0.0:
            raise ValueError("document_perplexity must be positive.")
        if self.burstiness < 0.0:
            raise ValueError("burstiness must be non-negative.")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")


@dataclass(frozen=True, slots=True)
class ZeroShotScore:
    """Binoculars-style cross-perplexity score between two related LMs."""

    binoculars_score: float
    observer_perplexity: float
    cross_perplexity: float
    token_count: int
    observer_model_id: str
    performer_model_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.token_count, int) or self.token_count < 0:
            raise ValueError("token_count must be a non-negative integer.")
        for name in ("binoculars_score", "observer_perplexity", "cross_perplexity"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        if self.observer_perplexity <= 0.0 or self.cross_perplexity <= 0.0:
            raise ValueError("perplexity values must be positive.")
        if self.binoculars_score <= 0.0:
            raise ValueError("binoculars_score must be positive.")
        for name in ("observer_model_id", "performer_model_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")


@dataclass(frozen=True, slots=True)
class AiTextResult:
    """Canonical Part-A output: an untrained-heuristic machine-generation estimate.

    ``ai_probability`` and ``confidence`` come from ``heuristic_fusion``, an
    explicitly-labeled placeholder combiner (see its module docstring) --
    not a trained classifier. When ``abstained`` is ``True`` there was not
    enough token evidence to responsibly produce a directional estimate, so
    ``ai_probability`` is a neutral 0.5 and ``confidence`` is 0.0.
    """

    document_id: str | None
    ai_probability: float
    confidence: float
    per_feature_attributions: tuple[FeatureContribution, ...]
    abstained: bool
    token_count: int
    model_id: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.document_id is not None and (
            not isinstance(self.document_id, str) or not self.document_id.strip()
        ):
            raise ValueError("document_id must be a non-empty string or None.")
        for name in ("ai_probability", "confidence"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0.0, 1.0].")
        if not isinstance(self.per_feature_attributions, tuple):
            raise TypeError("per_feature_attributions must be a tuple.")
        if any(
            not isinstance(item, FeatureContribution)
            for item in self.per_feature_attributions
        ):
            raise TypeError(
                "per_feature_attributions must contain FeatureContribution objects."
            )
        if not isinstance(self.abstained, bool):
            raise TypeError("abstained must be a boolean.")
        if not isinstance(self.token_count, int) or self.token_count < 0:
            raise ValueError("token_count must be a non-negative integer.")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not isinstance(self.warnings, tuple):
            raise TypeError("warnings must be a tuple.")
        if any(not isinstance(warning, str) or not warning for warning in self.warnings):
            raise ValueError("warnings must contain non-empty strings.")
