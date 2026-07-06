"""Coverage for the Stage 1 tokenizer/chunker settings-fallback branches.

``UnicodeWordTokenizer`` and ``SlidingWindowChunker`` resolve ``casefold``,
``chunk_size``, and ``overlap`` from injected (or default) settings whenever
the caller omits the corresponding constructor argument. Every pre-existing
Stage 1 test passes those arguments explicitly, so the fallback branches
themselves were never exercised. These tests construct the objects with the
arguments omitted so the fallback-to-settings code path actually runs.
"""

from __future__ import annotations

from plagiarism_engine.settings import PlagEngineSettings, default_settings
from plagiarism_engine.stage1_ingestion_retrieval.tokenizer_chunker import (
    SlidingWindowChunker,
    UnicodeWordTokenizer,
)


def test_tokenizer_casefold_falls_back_to_settings_default() -> None:
    assert default_settings.stage1.casefold is False

    tokenizer = UnicodeWordTokenizer()
    spans = tokenizer.tokenize("Alpha Beta")

    # casefold=False (the settings default) leaves token case untouched.
    assert tuple(span.token for span in spans) == ("Alpha", "Beta")


def test_chunker_chunk_size_and_overlap_fall_back_to_settings_defaults() -> None:
    assert default_settings.stage1.chunk_size == 500
    assert default_settings.stage1.overlap == 100

    chunker = SlidingWindowChunker()

    assert chunker.chunk_size == 500
    assert chunker.overlap == 100
    assert chunker.stride == 400


def test_chunker_chunk_size_env_override_flows_through_fallback(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE1__CHUNK_SIZE", "600")
    fresh = PlagEngineSettings()
    assert fresh.stage1.chunk_size == 600

    chunker = SlidingWindowChunker(stage1_settings=fresh.stage1)
    assert chunker.chunk_size == 600
    assert chunker.overlap == 100
    assert chunker.stride == 500

    # Omitting the injected settings still yields the historical default.
    unaffected = SlidingWindowChunker()
    assert unaffected.chunk_size == 500
