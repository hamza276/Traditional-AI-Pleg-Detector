"""Per-token-log-prob-derived perplexity and burstiness scoring.

Provides a ``PerplexityScorer`` protocol with two implementations:

* :class:`MockPerplexityScorer` -- deterministic, offline, no weights.
  Default in tests and CI.
* :class:`CausalLMPerplexityScorer` -- real, lazily-loaded small causal LM
  (default ``distilgpt2``, config-driven via ``AiTextSettings``). Computes
  document perplexity and burstiness from real per-token log-probabilities.
  Optional: only used when explicitly selected via settings.

Neither implementation is a trained AI-text detector. Perplexity/burstiness
are classic, well-known *signals* correlated with machine-generated text in
the literature (lower, more uniform per-token predictability tends to
correlate with machine generation) -- they are not, by themselves, a
calibrated classifier. See ``heuristic_fusion`` for how these signals are
combined, and its docstring for the "untrained placeholder" disclaimer.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from plagiarism_engine.settings import AiTextSettings, default_settings

from . import _mock_signals
from ._math_utils import mean_and_stdev
from .models import PerplexityFeatures

# Well-defined degenerate PerplexityFeatures values for empty/too-short input:
# perplexity 1.0 (i.e. exp(-mean_log_prob) with mean_log_prob 0.0) and zero
# burstiness, rather than raising, so callers can uniformly branch on
# token_count == 0 instead of catching exceptions.
_EMPTY_DOCUMENT_PERPLEXITY = 1.0
_EMPTY_MEAN_LOG_PROB = 0.0
_EMPTY_BURSTINESS = 0.0


@runtime_checkable
class PerplexityScorer(Protocol):
    """Mockable perplexity/burstiness scoring boundary."""

    def score(self, text: str) -> PerplexityFeatures:
        """Return perplexity/burstiness features for ``text``."""


class MockPerplexityScorer:
    """Deterministic, offline, no-weights stand-in for a real causal LM.

    See ``ai_text._mock_signals`` for exactly how the pseudo-log-probs are
    derived; this is a crude, fully-documented proxy, not a trained model.
    """

    def __init__(self, *, model_id: str = "ai_text.mock_perplexity.v1") -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        """Return the mock's stable identifier."""

        return self._model_id

    def score(self, text: str) -> PerplexityFeatures:
        """Return deterministic pseudo-perplexity/burstiness features for ``text``."""

        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        tokens = _mock_signals.tokenize(text)
        if not tokens:
            return PerplexityFeatures(
                token_count=0,
                mean_log_prob=_EMPTY_MEAN_LOG_PROB,
                document_perplexity=_EMPTY_DOCUMENT_PERPLEXITY,
                burstiness=_EMPTY_BURSTINESS,
                min_log_prob=0.0,
                max_log_prob=0.0,
                model_id=self._model_id,
            )
        surprisals = _mock_signals.deterministic_token_surprisals(tokens)
        log_probs = tuple(-value for value in surprisals)
        mean_log_prob, burstiness = mean_and_stdev(log_probs)
        return PerplexityFeatures(
            token_count=len(tokens),
            mean_log_prob=mean_log_prob,
            document_perplexity=math.exp(-mean_log_prob),
            burstiness=burstiness,
            min_log_prob=min(log_probs),
            max_log_prob=max(log_probs),
            model_id=self._model_id,
        )


class CausalLMPerplexityScorer:
    """Real, lazily-loaded causal-LM perplexity/burstiness scorer.

    Importing this module and instantiating this class loads no weights and
    touches no network; the model is only loaded on the first call to
    :meth:`score` (or the shared handle's explicit ``load()``).
    """

    def __init__(
        self,
        *,
        model_id: str | None = None,
        device: str | None = None,
        max_tokens: int | None = None,
        ai_text_settings: AiTextSettings | None = None,
    ) -> None:
        resolved_settings = ai_text_settings or default_settings.ai_text
        if model_id is None:
            model_id = resolved_settings.causal_lm_model_id
        if device is None:
            device = resolved_settings.causal_lm_device
        if max_tokens is None:
            max_tokens = resolved_settings.max_tokens_for_scoring

        if not isinstance(max_tokens, int) or max_tokens <= 1:
            raise ValueError("max_tokens must be an integer greater than one.")

        from ._causal_lm import CausalLMHandle

        self._handle = CausalLMHandle(model_id=model_id, device=device)
        self._max_tokens = max_tokens

    @property
    def model_id(self) -> str:
        """Return the configured causal LM's model id."""

        return self._handle.model_id

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying model has been loaded yet."""

        return self._handle.is_loaded

    def load(self) -> None:
        """Eagerly load the underlying causal LM."""

        self._handle.load()

    def score(self, text: str) -> PerplexityFeatures:
        """Return real perplexity/burstiness features computed from ``text``."""

        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        target_ids, log_softmax = self._handle.next_token_log_softmax(
            text, max_tokens=self._max_tokens
        )
        if log_softmax is None:
            return PerplexityFeatures(
                token_count=0,
                mean_log_prob=_EMPTY_MEAN_LOG_PROB,
                document_perplexity=_EMPTY_DOCUMENT_PERPLEXITY,
                burstiness=_EMPTY_BURSTINESS,
                min_log_prob=0.0,
                max_log_prob=0.0,
                model_id=self._handle.model_id,
            )
        token_log_probs = (
            log_softmax.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).tolist()
        )
        mean_log_prob, burstiness = mean_and_stdev(tuple(token_log_probs))
        return PerplexityFeatures(
            token_count=len(token_log_probs),
            mean_log_prob=float(mean_log_prob),
            document_perplexity=float(math.exp(-mean_log_prob)),
            burstiness=float(burstiness),
            min_log_prob=float(min(token_log_probs)),
            max_log_prob=float(max(token_log_probs)),
            model_id=self._handle.model_id,
        )
