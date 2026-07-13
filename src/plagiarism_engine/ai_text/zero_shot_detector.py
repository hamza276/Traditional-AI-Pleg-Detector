"""Binoculars-style zero-shot cross-perplexity detection.

Provides a ``ZeroShotDetector`` protocol -- a clean, swappable interface so a
different zero-shot method (e.g. Fast-DetectGPT) can replace the Binoculars
approach later without touching callers -- with two implementations:

* :class:`MockZeroShotDetector` -- deterministic, offline, no weights.
  Default in tests and CI.
* :class:`BinocularsZeroShotDetector` -- real, lazily-loaded pair of causal
  LMs (an "observer" and a "performer"). Optional: only used when explicitly
  selected via settings.

Binoculars (Hans et al., 2024) computes a ratio between how "surprised" an
observer model is by the actual text and how much the observer and performer
models agree on next-token distributions across the text -- a lower ratio
has been reported to correlate with machine-generated text. This module
implements a SIMPLIFIED version of that idea (a real cross-entropy-of
-distributions term, but no dataset-calibrated threshold) and must not be
read as a faithful reproduction of the paper's exact metric or reported
accuracy. It is untrained scaffolding pending real evaluation data.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from plagiarism_engine.settings import AiTextSettings, default_settings

from . import _mock_signals
from ._math_utils import mean_and_stdev
from .models import ZeroShotScore

_MOCK_OBSERVER_MODEL_ID = "ai_text.mock_zero_shot_observer.v1"
_MOCK_PERFORMER_MODEL_ID = "ai_text.mock_zero_shot_performer.v1"
# Arbitrary, stable constants for the synthetic mock formula below (not
# calibrated parameters -- there is nothing to calibrate against yet).
# ``_MOCK_REFERENCE_VARIANCE`` is the per-token surprisal variance treated as
# the "pivot" between the two regions: documents less uniform (bursty) than
# this land above binoculars_score == 1.0, documents more uniform
# (repetitive/templated) land below it.
_MOCK_VARIANCE_SCALE = 0.3
_MOCK_REFERENCE_VARIANCE = 2.25


@runtime_checkable
class ZeroShotDetector(Protocol):
    """Mockable zero-shot cross-perplexity scoring boundary."""

    def score(self, text: str) -> ZeroShotScore:
        """Return a cross-perplexity-style score for ``text``."""


class MockZeroShotDetector:
    """Deterministic, offline, no-weights stand-in for a real Binoculars pair.

    Derives its score from the same deterministic pseudo-surprisal values as
    :class:`~.perplexity_scorer.MockPerplexityScorer` (see
    ``ai_text._mock_signals``), so a document that looks "AI-like" to one
    mock looks "AI-like" to the other. This is a crude, fully-documented
    proxy, not a trained model.
    """

    def __init__(
        self,
        *,
        observer_model_id: str = _MOCK_OBSERVER_MODEL_ID,
        performer_model_id: str = _MOCK_PERFORMER_MODEL_ID,
    ) -> None:
        for name, value in {
            "observer_model_id": observer_model_id,
            "performer_model_id": performer_model_id,
        }.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        self._observer_model_id = observer_model_id
        self._performer_model_id = performer_model_id

    def score(self, text: str) -> ZeroShotScore:
        """Return a deterministic pseudo-Binoculars score for ``text``."""

        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        tokens = _mock_signals.tokenize(text)
        if not tokens:
            return ZeroShotScore(
                binoculars_score=1.0,
                observer_perplexity=1.0,
                cross_perplexity=1.0,
                token_count=0,
                observer_model_id=self._observer_model_id,
                performer_model_id=self._performer_model_id,
            )
        surprisals = _mock_signals.deterministic_token_surprisals(tokens)
        mean_surprisal, _ = mean_and_stdev(surprisals)
        variance = sum((value - mean_surprisal) ** 2 for value in surprisals) / len(
            surprisals
        )
        observer_perplexity = math.exp(mean_surprisal)
        # Deterministic stand-in for cross-model (dis)agreement: per-token
        # surprisal variance below the reference (uniform/templated text)
        # pushes the score below 1.0; variance above the reference (bursty,
        # lexically varied text) pushes it above 1.0 -- the qualitative
        # "lower score => more machine-like" direction the real Binoculars
        # metric reports, without any claim to reproduce its exact magnitude.
        cross_perplexity = observer_perplexity * math.exp(
            _MOCK_VARIANCE_SCALE * (_MOCK_REFERENCE_VARIANCE - variance)
        )
        binoculars_score = observer_perplexity / cross_perplexity
        return ZeroShotScore(
            binoculars_score=float(binoculars_score),
            observer_perplexity=float(observer_perplexity),
            cross_perplexity=float(cross_perplexity),
            token_count=len(tokens),
            observer_model_id=self._observer_model_id,
            performer_model_id=self._performer_model_id,
        )


class BinocularsZeroShotDetector:
    """Real, lazily-loaded Binoculars-style cross-perplexity detector.

    Importing this module and instantiating this class loads no weights and
    touches no network; both models are only loaded on the first call to
    :meth:`score`. The observer and performer must share a vocabulary (a
    known Binoculars requirement) -- :meth:`score` raises ``ValueError`` if
    their tokenizations of the same text disagree.
    """

    def __init__(
        self,
        *,
        observer_model_id: str | None = None,
        performer_model_id: str | None = None,
        device: str | None = None,
        max_tokens: int | None = None,
        ai_text_settings: AiTextSettings | None = None,
    ) -> None:
        resolved_settings = ai_text_settings or default_settings.ai_text
        if observer_model_id is None:
            observer_model_id = resolved_settings.binoculars_observer_model_id
        if performer_model_id is None:
            performer_model_id = resolved_settings.binoculars_performer_model_id
        if device is None:
            device = resolved_settings.causal_lm_device
        if max_tokens is None:
            max_tokens = resolved_settings.max_tokens_for_scoring
        if not isinstance(max_tokens, int) or max_tokens <= 1:
            raise ValueError("max_tokens must be an integer greater than one.")

        from ._causal_lm import CausalLMHandle

        self._observer = CausalLMHandle(model_id=observer_model_id, device=device)
        self._performer = CausalLMHandle(model_id=performer_model_id, device=device)
        self._max_tokens = max_tokens

    @property
    def observer_model_id(self) -> str:
        """Return the configured observer model id."""

        return self._observer.model_id

    @property
    def performer_model_id(self) -> str:
        """Return the configured performer model id."""

        return self._performer.model_id

    def score(self, text: str) -> ZeroShotScore:
        """Return a real Binoculars-style cross-perplexity score for ``text``."""

        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        observer_ids, observer_log_softmax = self._observer.next_token_log_softmax(
            text, max_tokens=self._max_tokens
        )
        performer_ids, performer_log_softmax = self._performer.next_token_log_softmax(
            text, max_tokens=self._max_tokens
        )
        if observer_log_softmax is None or performer_log_softmax is None:
            return ZeroShotScore(
                binoculars_score=1.0,
                observer_perplexity=1.0,
                cross_perplexity=1.0,
                token_count=0,
                observer_model_id=self._observer.model_id,
                performer_model_id=self._performer.model_id,
            )

        import torch

        if observer_ids.shape != performer_ids.shape or not torch.equal(
            observer_ids, performer_ids
        ):
            raise ValueError(
                "observer and performer tokenizations disagree; a "
                "Binoculars-style comparison requires both models to share "
                "a vocabulary."
            )

        observer_token_log_probs = observer_log_softmax.gather(
            -1, observer_ids.unsqueeze(-1)
        ).squeeze(-1)
        observer_mean_nll = float(-observer_token_log_probs.mean().item())
        observer_perplexity = math.exp(observer_mean_nll)

        performer_probs = performer_log_softmax.exp()
        cross_terms = -(performer_probs * observer_log_softmax).sum(dim=-1)
        mean_cross_entropy = float(cross_terms.mean().item())
        cross_perplexity = math.exp(mean_cross_entropy)

        binoculars_score = (
            observer_perplexity / cross_perplexity if cross_perplexity > 0.0 else 1.0
        )
        return ZeroShotScore(
            binoculars_score=float(binoculars_score),
            observer_perplexity=float(observer_perplexity),
            cross_perplexity=float(cross_perplexity),
            token_count=int(observer_ids.shape[0]),
            observer_model_id=self._observer.model_id,
            performer_model_id=self._performer.model_id,
        )
