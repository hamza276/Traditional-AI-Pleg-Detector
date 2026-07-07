"""Tests for the ai_text perplexity/burstiness scorer.

The real ``CausalLMPerplexityScorer`` is exercised with a fake
``transformers`` module inserted into ``sys.modules`` (mirroring
``test_sentence_transformer_encoder.py``), so these tests need neither
network access nor the real dependency's model-download/import overhead.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from plagiarism_engine.ai_text.models import PerplexityFeatures
from plagiarism_engine.ai_text.perplexity_scorer import (
    CausalLMPerplexityScorer,
    MockPerplexityScorer,
)

_VOCAB_SIZE = 16


class _FakeTokenizer:
    """Stands in for a Hugging Face tokenizer: fixed-length, deterministic ids."""

    def __init__(self, *, length: int = 8) -> None:
        self._length = length

    def __call__(self, text, *, return_tensors, truncation, max_length):
        assert return_tensors == "pt"
        assert truncation is True
        length = min(self._length, max_length)
        input_ids = torch.arange(length, dtype=torch.long).unsqueeze(0) % _VOCAB_SIZE
        return {"input_ids": input_ids}

    @classmethod
    def from_pretrained(cls, model_id: str) -> "_FakeTokenizer":
        return cls()


class _SingleTokenTokenizer(_FakeTokenizer):
    """Tokenizes everything to exactly one token (nothing to predict)."""

    def __call__(self, text, *, return_tensors, truncation, max_length):
        return {"input_ids": torch.zeros((1, 1), dtype=torch.long)}


class _FakeCausalLMOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _FakeCausalLM:
    """Stands in for a Hugging Face causal LM: fixed, deterministic logits."""

    def __init__(self) -> None:
        pass

    def to(self, device: str) -> "_FakeCausalLM":
        return self

    def eval(self) -> "_FakeCausalLM":
        return self

    def __call__(self, input_ids: torch.Tensor) -> _FakeCausalLMOutput:
        batch, seq_len = input_ids.shape
        logits = torch.zeros((batch, seq_len, _VOCAB_SIZE))
        logits[..., 0] = 5.0  # a strong, deterministic peak at vocab index 0
        return _FakeCausalLMOutput(logits)

    @classmethod
    def from_pretrained(cls, model_id: str) -> "_FakeCausalLM":
        return cls()


class _BrokenCausalLM:
    def __init__(self, *args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    @classmethod
    def from_pretrained(cls, model_id: str) -> "_BrokenCausalLM":
        return cls()


@pytest.fixture
def fake_transformers_module(monkeypatch):
    """Insert a fake ``transformers`` module exposing fake tokenizer/model classes."""

    fake_module = types.ModuleType("transformers")
    fake_module.AutoTokenizer = _FakeTokenizer
    fake_module.AutoModelForCausalLM = _FakeCausalLM
    monkeypatch.setitem(sys.modules, "transformers", fake_module)
    return fake_module


# ---------------------------------------------------------------------------
# MockPerplexityScorer
# ---------------------------------------------------------------------------

_REPETITIVE_TEXT = "the cat sat on the mat and the cat ran away quickly " * 15
_VARIED_TEXT = (
    "Quantum bicycles orbit velvet nostalgia while paradox blossoms sing "
    "archaic riddles through obscure marmalade forests of geometry, "
    "whispering fragmented sonnets beneath crystalline avalanches of "
    "forgotten arithmetic, until dawn unravels labyrinthine echoes across "
    "the shimmering causeways of a distant, half-remembered continent of "
    "glass and iron. "
) * 4


def test_mock_scorer_separates_repetitive_from_varied_text() -> None:
    scorer = MockPerplexityScorer()

    repetitive = scorer.score(_REPETITIVE_TEXT)
    varied = scorer.score(_VARIED_TEXT)

    assert isinstance(repetitive, PerplexityFeatures)
    assert repetitive.document_perplexity < varied.document_perplexity
    assert repetitive.burstiness < varied.burstiness


def test_mock_scorer_is_deterministic_across_calls() -> None:
    scorer = MockPerplexityScorer()

    first = scorer.score(_REPETITIVE_TEXT)
    second = scorer.score(_REPETITIVE_TEXT)

    assert first == second


def test_mock_scorer_handles_empty_text() -> None:
    scorer = MockPerplexityScorer()

    result = scorer.score("")

    assert result.token_count == 0
    assert result.document_perplexity == 1.0
    assert result.burstiness == 0.0


def test_mock_scorer_rejects_non_string() -> None:
    scorer = MockPerplexityScorer()

    with pytest.raises(TypeError):
        scorer.score(12345)  # type: ignore[arg-type]


def test_mock_scorer_rejects_empty_model_id() -> None:
    with pytest.raises(ValueError):
        MockPerplexityScorer(model_id="  ")


# ---------------------------------------------------------------------------
# CausalLMPerplexityScorer (real, lazy-loaded, fake-module injection)
# ---------------------------------------------------------------------------


def test_causal_lm_scorer_exposes_model_id_before_loading() -> None:
    scorer = CausalLMPerplexityScorer(model_id="fake/causal-lm", max_tokens=8)

    assert scorer.model_id == "fake/causal-lm"
    assert scorer.is_loaded is False


def test_causal_lm_scorer_rejects_invalid_max_tokens() -> None:
    with pytest.raises(ValueError):
        CausalLMPerplexityScorer(model_id="fake/causal-lm", max_tokens=1)


def test_causal_lm_scorer_computes_features_with_injected_model(
    fake_transformers_module,
) -> None:
    scorer = CausalLMPerplexityScorer(model_id="fake/causal-lm", max_tokens=8)

    result = scorer.score("hello there general kenobi you are a bold one")

    assert scorer.is_loaded is True
    assert result.token_count == 7  # 8 tokens => 7 next-token predictions
    assert result.document_perplexity > 0.0
    assert result.burstiness >= 0.0
    assert result.model_id == "fake/causal-lm"


def test_causal_lm_scorer_handles_single_token_input(fake_transformers_module) -> None:
    fake_transformers_module.AutoTokenizer = _SingleTokenTokenizer
    scorer = CausalLMPerplexityScorer(model_id="fake/causal-lm")

    result = scorer.score("hi")

    assert result.token_count == 0
    assert result.document_perplexity == 1.0
    assert result.burstiness == 0.0


def test_causal_lm_scorer_rejects_non_string(fake_transformers_module) -> None:
    scorer = CausalLMPerplexityScorer(model_id="fake/causal-lm")

    with pytest.raises(TypeError):
        scorer.score(12345)  # type: ignore[arg-type]


def test_causal_lm_scorer_load_wraps_construction_errors(fake_transformers_module) -> None:
    fake_transformers_module.AutoModelForCausalLM = _BrokenCausalLM
    scorer = CausalLMPerplexityScorer(model_id="fake/causal-lm")

    with pytest.raises(RuntimeError, match="failed to load"):
        scorer.load()


def test_causal_lm_scorer_raises_runtime_error_when_dependency_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    scorer = CausalLMPerplexityScorer(model_id="fake/causal-lm")

    with pytest.raises(RuntimeError, match="transformers is required"):
        scorer.score("hello world this is a test of the scorer")
