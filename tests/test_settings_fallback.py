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
from plagiarism_engine.stage1_ingestion_retrieval.minhash_lsh_retriever import (
    InMemoryStorageBackend,
    MinHashLSHRetriever,
)
from plagiarism_engine.stage1_ingestion_retrieval.text_ingestor import TextIngestor
from plagiarism_engine.stage1_ingestion_retrieval.tokenizer_chunker import (
    SlidingWindowChunker,
    UnicodeWordTokenizer,
)
from plagiarism_engine.stage1_ingestion_retrieval.winnowing_fingerprinter import (
    WinnowingFingerprinter,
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


def test_text_ingestor_normalization_version_falls_back_to_settings_default() -> None:
    assert default_settings.stage1.normalization_version == "stage1.v1"

    ingestor = TextIngestor()

    assert ingestor.normalization_version == "stage1.v1"


def test_winnowing_fingerprinter_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage1.winnowing_hash_seed == 13
    assert default_settings.stage1.min_idf_weight == 0.0
    assert default_settings.stage1.default_idf_weight == 1.0

    fingerprinter = WinnowingFingerprinter(k=2, window_size=2)

    assert fingerprinter._hash_seed == 13
    assert fingerprinter._min_idf_weight == 0.0
    assert fingerprinter._default_idf_weight == 1.0


def test_winnowing_fingerprinter_hash_seed_env_override_flows_through_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE1__WINNOWING_HASH_SEED", "99")
    fresh = PlagEngineSettings()
    assert fresh.stage1.winnowing_hash_seed == 99

    fingerprinter = WinnowingFingerprinter(k=2, window_size=2, stage1_settings=fresh.stage1)
    assert fingerprinter._hash_seed == 99

    # Omitting the injected settings still yields the historical default.
    unaffected = WinnowingFingerprinter(k=2, window_size=2)
    assert unaffected._hash_seed == 13


def test_minhash_lsh_retriever_remaining_fields_fall_back_to_settings_defaults() -> None:
    assert default_settings.stage1.threshold == 0.5
    assert default_settings.stage1.num_bands == 32
    assert default_settings.stage1.hash_seed == 13
    assert default_settings.stage1.namespace == "default"

    retriever = MinHashLSHRetriever(storage_backend=InMemoryStorageBackend())

    assert retriever.threshold == 0.5
    assert retriever.num_bands == 32
    assert retriever._hash_seed == 13
    assert retriever._namespace == "default"
