"""Tests for the ai_text Binoculars-style zero-shot cross-perplexity detector.

The real ``BinocularsZeroShotDetector`` is exercised with a fake
``transformers`` module inserted into ``sys.modules`` (mirroring
``test_sentence_transformer_encoder.py``), so these tests need neither
network access nor the real dependency's model-download/import overhead.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from plagiarism_engine.ai_text.models import ZeroShotScore
from plagiarism_engine.ai_text.zero_shot_detector import (
    BinocularsZeroShotDetector,
    MockZeroShotDetector,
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


class _MismatchedTokenizer(_FakeTokenizer):
    """Tokenizes to a different length/id sequence than ``_FakeTokenizer``."""

    def __call__(self, text, *, return_tensors, truncation, max_length):
        length = min(6, max_length)
        input_ids = (torch.arange(length, dtype=torch.long) + 1).unsqueeze(0) % _VOCAB_SIZE
        return {"input_ids": input_ids}


class _SingleTokenTokenizer(_FakeTokenizer):
    def __call__(self, text, *, return_tensors, truncation, max_length):
        return {"input_ids": torch.zeros((1, 1), dtype=torch.long)}


class _FakeCausalLMOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _FakeCausalLM:
    """Stands in for a Hugging Face causal LM: fixed, deterministic logits."""

    def to(self, device: str) -> "_FakeCausalLM":
        return self

    def eval(self) -> "_FakeCausalLM":
        return self

    def __call__(self, input_ids: torch.Tensor) -> _FakeCausalLMOutput:
        batch, seq_len = input_ids.shape
        logits = torch.zeros((batch, seq_len, _VOCAB_SIZE))
        logits[..., 0] = 5.0
        return _FakeCausalLMOutput(logits)

    @classmethod
    def from_pretrained(cls, model_id: str) -> "_FakeCausalLM":
        return cls()


@pytest.fixture
def fake_transformers_module(monkeypatch):
    """Insert a fake ``transformers`` module shared by observer and performer."""

    fake_module = types.ModuleType("transformers")
    fake_module.AutoTokenizer = _FakeTokenizer
    fake_module.AutoModelForCausalLM = _FakeCausalLM
    monkeypatch.setitem(sys.modules, "transformers", fake_module)
    return fake_module


# ---------------------------------------------------------------------------
# MockZeroShotDetector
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


def test_mock_detector_gives_repetitive_text_a_lower_score_than_varied_text() -> None:
    detector = MockZeroShotDetector()

    repetitive = detector.score(_REPETITIVE_TEXT)
    varied = detector.score(_VARIED_TEXT)

    assert isinstance(repetitive, ZeroShotScore)
    assert repetitive.binoculars_score < varied.binoculars_score


def test_mock_detector_is_deterministic_across_calls() -> None:
    detector = MockZeroShotDetector()

    first = detector.score(_REPETITIVE_TEXT)
    second = detector.score(_REPETITIVE_TEXT)

    assert first == second


def test_mock_detector_handles_empty_text() -> None:
    detector = MockZeroShotDetector()

    result = detector.score("")

    assert result.token_count == 0
    assert result.binoculars_score == 1.0


def test_mock_detector_rejects_non_string() -> None:
    detector = MockZeroShotDetector()

    with pytest.raises(TypeError):
        detector.score(12345)  # type: ignore[arg-type]


def test_mock_detector_rejects_empty_model_id() -> None:
    with pytest.raises(ValueError):
        MockZeroShotDetector(observer_model_id="")


# ---------------------------------------------------------------------------
# BinocularsZeroShotDetector (real, lazy-loaded, fake-module injection)
# ---------------------------------------------------------------------------


def test_binoculars_detector_exposes_model_ids_before_loading() -> None:
    detector = BinocularsZeroShotDetector(
        observer_model_id="fake/observer",
        performer_model_id="fake/performer",
        max_tokens=8,
    )

    assert detector.observer_model_id == "fake/observer"
    assert detector.performer_model_id == "fake/performer"


def test_binoculars_detector_computes_score_with_injected_models(
    fake_transformers_module,
) -> None:
    detector = BinocularsZeroShotDetector(
        observer_model_id="fake/observer",
        performer_model_id="fake/performer",
        max_tokens=8,
    )

    result = detector.score("hello there general kenobi you are a bold one")

    assert result.token_count == 7
    assert result.binoculars_score > 0.0
    assert result.observer_perplexity > 0.0
    assert result.cross_perplexity > 0.0
    assert result.observer_model_id == "fake/observer"
    assert result.performer_model_id == "fake/performer"


def test_binoculars_detector_handles_single_token_input(fake_transformers_module) -> None:
    fake_transformers_module.AutoTokenizer = _SingleTokenTokenizer
    detector = BinocularsZeroShotDetector(
        observer_model_id="fake/observer",
        performer_model_id="fake/performer",
    )

    result = detector.score("hi")

    assert result.token_count == 0
    assert result.binoculars_score == 1.0


def test_binoculars_detector_rejects_mismatched_tokenizations(monkeypatch) -> None:
    """Observer and performer must share a vocabulary/tokenization."""

    fake_module = types.ModuleType("transformers")

    class _SwitchingTokenizer:
        _calls = 0

        def __call__(self, text, *, return_tensors, truncation, max_length):
            _SwitchingTokenizer._calls += 1
            if _SwitchingTokenizer._calls % 2 == 1:
                return _FakeTokenizer()(
                    text,
                    return_tensors=return_tensors,
                    truncation=truncation,
                    max_length=max_length,
                )
            return _MismatchedTokenizer()(
                text,
                return_tensors=return_tensors,
                truncation=truncation,
                max_length=max_length,
            )

        @classmethod
        def from_pretrained(cls, model_id: str):
            return cls()

    fake_module.AutoTokenizer = _SwitchingTokenizer
    fake_module.AutoModelForCausalLM = _FakeCausalLM
    monkeypatch.setitem(sys.modules, "transformers", fake_module)

    detector = BinocularsZeroShotDetector(
        observer_model_id="fake/observer",
        performer_model_id="fake/performer",
    )

    with pytest.raises(ValueError, match="tokenizations disagree"):
        detector.score("hello there general kenobi you are a bold one")


def test_binoculars_detector_raises_runtime_error_when_dependency_missing(
    monkeypatch,
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    detector = BinocularsZeroShotDetector(
        observer_model_id="fake/observer",
        performer_model_id="fake/performer",
    )

    with pytest.raises(RuntimeError, match="transformers is required"):
        detector.score("hello world this is a test of the detector")
