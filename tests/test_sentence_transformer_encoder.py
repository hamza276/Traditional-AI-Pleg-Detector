"""Tests for the sentence-transformers encoder adapter, with an injected fake model.

A fake ``sentence_transformers`` module is inserted into ``sys.modules``
instead of importing the real (torch-backed) package, so these tests need
neither network access nor the real dependency's import overhead -- they
test only this adapter's own lazy-loading and error-handling logic. See
``test_stage4_real_semantic.py`` for the real-model, opt-in, network-using
test that proves the actual encoder works.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from plagiarism_engine.stage4_semantic_search.sentence_transformer_encoder import (
    SentenceTransformerEncoder,
)


class _FakeModel:
    """Stands in for ``sentence_transformers.SentenceTransformer``."""

    def __init__(self, model_id: str, *, device: str) -> None:
        self.model_id = model_id
        self.device = device

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 4), dtype=np.float32)

    def get_sentence_embedding_dimension(self) -> int:
        return 4


@pytest.fixture
def fake_sentence_transformers_module(monkeypatch):
    """Insert a fake ``sentence_transformers`` module exposing ``_FakeModel``."""

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = _FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    return fake_module


def test_encoder_rejects_empty_model_id() -> None:
    with pytest.raises(ValueError):
        SentenceTransformerEncoder(model_id="   ")


def test_encoder_rejects_empty_device() -> None:
    with pytest.raises(ValueError):
        SentenceTransformerEncoder(device="")


def test_encoder_exposes_model_id_and_device_before_loading() -> None:
    encoder = SentenceTransformerEncoder(model_id="fake/model", device="cpu")

    assert encoder.model_id == "fake/model"
    assert encoder.device == "cpu"
    assert encoder.is_loaded is False


def test_encoder_encode_loads_and_uses_the_injected_model(
    fake_sentence_transformers_module,
) -> None:
    encoder = SentenceTransformerEncoder(model_id="fake/model")

    matrix = encoder.encode(["hello", "world"])

    assert encoder.is_loaded is True
    assert matrix.shape == (2, 4)
    assert matrix.dtype == np.float32


def test_encoder_dimension_loads_model_and_returns_value(
    fake_sentence_transformers_module,
) -> None:
    encoder = SentenceTransformerEncoder(model_id="fake/model")

    assert encoder.dimension == 4


def test_encoder_encode_rejects_non_sequence_texts(
    fake_sentence_transformers_module,
) -> None:
    encoder = SentenceTransformerEncoder(model_id="fake/model")

    with pytest.raises(TypeError):
        encoder.encode(12345)  # type: ignore[arg-type]


def test_encoder_load_wraps_underlying_construction_errors(
    fake_sentence_transformers_module,
) -> None:
    class _BrokenModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("boom")

    fake_sentence_transformers_module.SentenceTransformer = _BrokenModel
    encoder = SentenceTransformerEncoder(model_id="fake/model")

    with pytest.raises(RuntimeError, match="failed to load"):
        encoder.load()


def test_encoder_load_is_idempotent(fake_sentence_transformers_module) -> None:
    calls: list[int] = []

    class _CountingModel(_FakeModel):
        def __init__(self, model_id: str, *, device: str) -> None:
            calls.append(1)
            super().__init__(model_id, device=device)

    fake_sentence_transformers_module.SentenceTransformer = _CountingModel
    encoder = SentenceTransformerEncoder(model_id="fake/model")

    encoder.load()
    encoder.load()

    assert len(calls) == 1


def test_encoder_load_raises_runtime_error_when_dependency_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    encoder = SentenceTransformerEncoder(model_id="fake/model")

    with pytest.raises(RuntimeError, match="sentence-transformers is required"):
        encoder.load()
