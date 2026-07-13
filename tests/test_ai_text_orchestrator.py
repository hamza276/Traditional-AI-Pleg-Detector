"""Tests for the top-level ai_text orchestration and models.

Covers the required mock-scorer contract: known-"AI-like" (repetitive,
templated) vs known-"human-like" (lexically varied) tiny fixtures produce a
separated ``ai_probability`` via the deterministic mock (stable offline, no
network/GPU), and abstention fires below the configurable token floor.
"""

from __future__ import annotations

import pytest

from plagiarism_engine.ai_text import AiTextOrchestrator, AiTextResult
from plagiarism_engine.ai_text.zero_shot_detector import ZeroShotDetector
from plagiarism_engine.settings import AiTextSettings

# "AI-like": short, mechanically repeated template -- low burstiness, low
# perplexity, low binoculars score, and low lexical diversity under the
# heuristic's stated assumptions.
_AI_LIKE_TEXT = "The system processes the data. The system processes the data. " * 12

# "Human-like": lexically varied, non-repetitive prose of comparable length.
_HUMAN_LIKE_TEXT = (
    "Quantum bicycles orbit velvet nostalgia while paradox blossoms sing "
    "archaic riddles through obscure marmalade forests of geometry, "
    "whispering fragmented sonnets beneath crystalline avalanches of "
    "forgotten arithmetic, until dawn unravels labyrinthine echoes across "
    "the shimmering causeways of a distant, half-remembered continent of "
    "glass and iron, where clockmakers whisper to comets about the price "
    "of gravity in a marketplace built entirely from unanswered questions. "
)


def test_default_orchestrator_uses_mock_backends_offline() -> None:
    """The default settings select mock backends -- no network/GPU needed."""

    orchestrator = AiTextOrchestrator()

    result = orchestrator.analyze(_AI_LIKE_TEXT, document_id="doc-1")

    assert isinstance(result, AiTextResult)
    assert result.model_id == "ai_text.untrained_heuristic.v1"


def test_mock_pipeline_separates_ai_like_from_human_like_fixtures() -> None:
    orchestrator = AiTextOrchestrator()

    ai_like = orchestrator.analyze(_AI_LIKE_TEXT, document_id="doc-ai-like")
    human_like = orchestrator.analyze(_HUMAN_LIKE_TEXT, document_id="doc-human-like")

    assert ai_like.abstained is False
    assert human_like.abstained is False
    assert ai_like.ai_probability > human_like.ai_probability
    # A meaningful separation, not just a coin-flip-sized difference.
    assert ai_like.ai_probability - human_like.ai_probability > 0.05


def test_mock_pipeline_is_deterministic_across_runs() -> None:
    orchestrator = AiTextOrchestrator()

    first = orchestrator.analyze(_AI_LIKE_TEXT, document_id="doc-1")
    second = orchestrator.analyze(_AI_LIKE_TEXT, document_id="doc-1")

    assert first.ai_probability == second.ai_probability
    assert first.confidence == second.confidence


def test_abstention_fires_below_token_floor() -> None:
    settings = AiTextSettings(min_tokens_for_scoring=50)
    orchestrator = AiTextOrchestrator(ai_text_settings=settings)

    result = orchestrator.analyze("hi there, short text.", document_id="doc-short")

    assert result.abstained is True
    assert result.ai_probability == 0.5
    assert result.confidence == 0.0
    assert any("abstaining" in warning for warning in result.warnings)


def test_no_abstention_above_token_floor() -> None:
    settings = AiTextSettings(min_tokens_for_scoring=5)
    orchestrator = AiTextOrchestrator(ai_text_settings=settings)

    result = orchestrator.analyze(_AI_LIKE_TEXT, document_id="doc-long-enough")

    assert result.abstained is False


def test_orchestrator_rejects_non_string() -> None:
    orchestrator = AiTextOrchestrator()

    with pytest.raises(TypeError):
        orchestrator.analyze(12345, document_id="doc-1")  # type: ignore[arg-type]


def test_orchestrator_selects_mock_backends_via_settings_by_default() -> None:
    from plagiarism_engine.ai_text.perplexity_scorer import MockPerplexityScorer
    from plagiarism_engine.ai_text.zero_shot_detector import MockZeroShotDetector

    orchestrator = AiTextOrchestrator()

    assert isinstance(orchestrator._perplexity_scorer, MockPerplexityScorer)
    assert isinstance(orchestrator._zero_shot_detector, MockZeroShotDetector)


def test_orchestrator_selects_causal_lm_backend_without_loading_weights() -> None:
    """Selecting the real backend must not touch the network at construction time."""

    from plagiarism_engine.ai_text.perplexity_scorer import CausalLMPerplexityScorer

    settings = AiTextSettings(perplexity_backend="causal_lm")
    orchestrator = AiTextOrchestrator(ai_text_settings=settings)

    assert isinstance(orchestrator._perplexity_scorer, CausalLMPerplexityScorer)
    assert orchestrator._perplexity_scorer.is_loaded is False


def test_orchestrator_rejects_unsupported_perplexity_backend() -> None:
    settings = AiTextSettings(perplexity_backend="not-a-real-backend")

    with pytest.raises(ValueError, match="perplexity_backend"):
        AiTextOrchestrator(ai_text_settings=settings)


def test_orchestrator_rejects_unsupported_zero_shot_backend() -> None:
    settings = AiTextSettings(zero_shot_backend="not-a-real-backend")

    with pytest.raises(ValueError, match="zero_shot_backend"):
        AiTextOrchestrator(ai_text_settings=settings)


def test_orchestrator_accepts_injected_scorer_and_detector() -> None:
    class _StubDetector:
        def score(self, text: str):
            from plagiarism_engine.ai_text.models import ZeroShotScore

            return ZeroShotScore(
                binoculars_score=1.0,
                observer_perplexity=1.0,
                cross_perplexity=1.0,
                token_count=len(text.split()),
                observer_model_id="stub-observer",
                performer_model_id="stub-performer",
            )

    assert isinstance(_StubDetector(), ZeroShotDetector)
    orchestrator = AiTextOrchestrator(zero_shot_detector=_StubDetector())

    result = orchestrator.analyze(_AI_LIKE_TEXT, document_id="doc-1")

    assert isinstance(result, AiTextResult)


def test_orchestrator_rejects_invalid_injected_components() -> None:
    with pytest.raises(TypeError):
        AiTextOrchestrator(perplexity_scorer=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        AiTextOrchestrator(zero_shot_detector=object())  # type: ignore[arg-type]
