"""Stage 1 ingestion, tokenization, chunking, and fingerprint contract tests."""

from __future__ import annotations

import plagiarism_engine
from plagiarism_engine.stage1_ingestion_retrieval.text_ingestor import TextIngestor
from plagiarism_engine.stage1_ingestion_retrieval.tokenizer_chunker import (
    SlidingWindowChunker,
    UnicodeWordTokenizer,
)
from plagiarism_engine.stage1_ingestion_retrieval.winnowing_fingerprinter import (
    WinnowingFingerprinter,
)


def test_package_importability() -> None:
    assert plagiarism_engine.__version__ == "0.1.0"
    assert plagiarism_engine.stage1_ingestion_retrieval is not None


def test_text_ingestor_nfkc_and_homoglyph_determinism() -> None:
    ingestor = TextIngestor(homoglyph_map={"\u0430": "a", "\u0391": "A"})

    first = ingestor.ingest("doc-1", "\uff21lph\u0430 \u0391")
    second = ingestor.ingest("doc-1", "\uff21lph\u0430 \u0391")

    assert first == second
    assert first.normalized_text == "Alpha A"
    assert first.normalization_version == "stage1.v1"
    assert first.substitutions == ((4, "\u0430", "a"), (6, "\u0391", "A"))


def test_tokenizer_and_chunker_contract_basics(sample_tokens: tuple[str, ...]) -> None:
    tokenizer = UnicodeWordTokenizer(casefold=True)
    spans = tokenizer.tokenize("Alpha beta_2 caf\u00e9")

    assert tuple(span.token for span in spans) == ("alpha", "beta_2", "caf\u00e9")
    assert tokenizer.tokenize("") == ()

    text = " ".join(sample_tokens)
    chunk_tokens = tokenizer.tokenize(text)
    chunks = SlidingWindowChunker(chunk_size=4, overlap=1).chunk("doc-1", chunk_tokens)

    assert tuple((chunk.token_start_index, chunk.token_end_index) for chunk in chunks) == (
        (0, 4),
        (3, 6),
    )
    assert chunks[1].chunk_id == "doc-1:chunk:00000001"


def test_winnowing_fingerprints_are_stable(sample_tokens: tuple[str, ...]) -> None:
    text = " ".join(sample_tokens)
    tokens = UnicodeWordTokenizer(casefold=True).tokenize(text)
    fingerprinter = WinnowingFingerprinter(k=2, window_size=2, hash_seed=99)

    first = fingerprinter.fingerprint("doc-1", tokens, granularity="paragraph")
    second = fingerprinter.fingerprint("doc-1", tokens, granularity="paragraph")

    assert first == second
    assert first
    assert all(fingerprint.hash_value >= 0 for fingerprint in first)
