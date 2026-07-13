"""Tests for the ai_text Stage 5 stylometry supporting-feature bridge.

Calls the real (unmodified) Stage 5 ``StylometricFeatureExtractor`` -- these
tests confirm the bridge wires it in correctly and degrades gracefully,
not that stylometry itself was rebuilt (it wasn't).
"""

from __future__ import annotations

import pytest

from plagiarism_engine.ai_text.stylometry_bridge import stylometry_uniformity_signal

_LONG_REPETITIVE_TEXT = "the cat sat on the mat and the cat ran away quickly " * 15
_LONG_VARIED_TEXT = (
    "Quantum bicycles orbit velvet nostalgia while paradox blossoms sing "
    "archaic riddles through obscure marmalade forests of geometry, "
    "whispering fragmented sonnets beneath crystalline avalanches of "
    "forgotten arithmetic, until dawn unravels labyrinthine echoes across "
    "the shimmering causeways of a distant, half-remembered continent of "
    "glass and iron. "
) * 4


def test_stylometry_signal_is_higher_for_repetitive_than_varied_text() -> None:
    repetitive_signal, repetitive_valid, _ = stylometry_uniformity_signal(
        _LONG_REPETITIVE_TEXT
    )
    varied_signal, varied_valid, _ = stylometry_uniformity_signal(_LONG_VARIED_TEXT)

    assert repetitive_valid is True
    assert varied_valid is True
    assert repetitive_signal > varied_signal
    assert -1.0 <= repetitive_signal <= 1.0
    assert -1.0 <= varied_signal <= 1.0


def test_stylometry_signal_is_invalid_for_short_documents() -> None:
    signal, is_valid, note = stylometry_uniformity_signal("the cat sat on the mat")

    assert is_valid is False
    assert signal == 0.0
    assert note is not None
    assert "too short" in note


def test_stylometry_signal_handles_empty_text() -> None:
    signal, is_valid, note = stylometry_uniformity_signal("")

    assert is_valid is False
    assert signal == 0.0
    assert note is not None


def test_stylometry_signal_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        stylometry_uniformity_signal(12345)  # type: ignore[arg-type]


def test_stylometry_signal_accepts_document_id() -> None:
    signal, is_valid, _ = stylometry_uniformity_signal(
        _LONG_REPETITIVE_TEXT, document_id="doc-123"
    )

    assert is_valid is True
    assert isinstance(signal, float)
