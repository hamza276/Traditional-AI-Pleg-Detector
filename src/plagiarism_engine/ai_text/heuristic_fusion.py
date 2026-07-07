"""Part A's own untrained heuristic combiner.

Combines the perplexity/burstiness, Binoculars-style, and stylometry
supporting signals into ONE ``ai_probability`` estimate via a fixed,
plainly-documented weighted sum + sigmoid -- structurally the same
"deterministic ruleset fusion" shape already used by
``stage6_ml_fusion.ml_engine.RulesetFusionEngine`` for the plagiarism
verdict, reimplemented independently here (not imported) so that ``ai_text``
has zero dependency on ``stage6_ml_fusion`` (Stage 6 depends on ``ai_text``,
never the reverse).

THIS IS EXPLICITLY UNTRAINED SCAFFOLDING. The weights in
``AiTextSettings.heuristic_feature_weights`` have no statistical grounding:
there is no labeled machine-generated-text dataset and no GPU available in
this phase, so nothing here has been fit or validated against real data.
Treat ``ai_probability`` as illustrative plumbing pending real training
data, never as an accuracy claim.

Every signal below is defined so that a HIGHER value means "more consistent
with machine-generated text" under this heuristic's stated assumptions
(lower/more-uniform perplexity, burstiness, and lexical diversity; a lower
Binoculars-style ratio) -- see each signal's own module for the literature
basis of that direction.
"""

from __future__ import annotations

from plagiarism_engine.settings import AiTextSettings, default_settings

from . import feature_names as fn
from ._math_utils import clip, stable_sigmoid
from .models import FeatureContribution, PerplexityFeatures, ZeroShotScore
from .stylometry_bridge import stylometry_uniformity_signal


def combine_signals(
    *,
    perplexity: PerplexityFeatures,
    zero_shot: ZeroShotScore,
    text: str,
    document_id: str | None = None,
    ai_text_settings: AiTextSettings | None = None,
) -> tuple[float, float, tuple[FeatureContribution, ...], tuple[str, ...]]:
    """Combine raw ai_text signals into one heuristic estimate.

    Returns ``(ai_probability, confidence, attributions, warnings)``.
    Neither value is abstention-adjusted here -- the caller
    (:class:`~.orchestrator.AiTextOrchestrator`) applies the token-floor
    abstention policy afterward.
    """

    settings = ai_text_settings or default_settings.ai_text
    warnings: list[str] = []

    perplexity_zscore = clip(
        (settings.perplexity_reference - perplexity.document_perplexity)
        / settings.perplexity_reference,
        -1.0,
        1.0,
    )
    burstiness_signal = clip(
        (settings.burstiness_reference - perplexity.burstiness)
        / settings.burstiness_reference,
        -1.0,
        1.0,
    )
    binoculars_signal = clip(1.0 - zero_shot.binoculars_score, -1.0, 1.0)
    stylometry_signal, stylometry_valid, stylometry_note = stylometry_uniformity_signal(
        text, document_id=document_id
    )
    if not stylometry_valid:
        if stylometry_note:
            warnings.append(stylometry_note)
        stylometry_signal = 0.0

    weighted_contributions = (
        _contribution(fn.PERPLEXITY_ZSCORE, perplexity_zscore, settings),
        _contribution(fn.BURSTINESS_SIGNAL, burstiness_signal, settings),
        _contribution(fn.BINOCULARS_SIGNAL, binoculars_signal, settings),
        _contribution(
            fn.STYLOMETRY_SIGNAL,
            stylometry_signal,
            settings,
            weight_override=0.0 if not stylometry_valid else None,
        ),
    )
    raw_score = settings.heuristic_bias + sum(
        contribution.contribution for contribution in weighted_contributions
    )
    ai_probability = stable_sigmoid(raw_score)
    confidence = (
        0.0
        if settings.confidence_token_reference <= 0
        else min(1.0, perplexity.token_count / settings.confidence_token_reference)
    )

    diagnostic_attributions = (
        _diagnostic(fn.DOCUMENT_PERPLEXITY, perplexity.document_perplexity),
        _diagnostic(fn.MEAN_LOG_PROB, perplexity.mean_log_prob),
        _diagnostic(fn.RAW_BURSTINESS, perplexity.burstiness),
        _diagnostic(fn.RAW_BINOCULARS_SCORE, zero_shot.binoculars_score),
        _diagnostic(fn.TOKEN_COUNT, float(perplexity.token_count)),
    )
    return (
        ai_probability,
        confidence,
        weighted_contributions + diagnostic_attributions,
        tuple(warnings),
    )


def _contribution(
    name: str,
    raw_value: float,
    settings: AiTextSettings,
    *,
    weight_override: float | None = None,
) -> FeatureContribution:
    weight = (
        weight_override
        if weight_override is not None
        else settings.heuristic_feature_weights.get(
            name, settings.heuristic_default_feature_weight_fallback
        )
    )
    contribution = float(weight * raw_value)
    if contribution > 1e-12:
        direction = "supports_ai_generated"
    elif contribution < -1e-12:
        direction = "supports_human_written"
    else:
        direction = "neutral"
    return FeatureContribution(
        feature_name=name,
        raw_value=raw_value,
        weight=float(weight),
        contribution=contribution,
        direction=direction,
    )


def _diagnostic(name: str, raw_value: float) -> FeatureContribution:
    """Wrap an informational (never-weighted) raw signal for transparency."""

    return FeatureContribution(
        feature_name=name,
        raw_value=raw_value,
        weight=0.0,
        contribution=0.0,
        direction="neutral",
    )
