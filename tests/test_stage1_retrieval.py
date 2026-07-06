"""MinHash LSH retrieval contract tests, including hot-bucket safety."""

from __future__ import annotations

import pytest

from plagiarism_engine.stage1_ingestion_retrieval.minhash_lsh_retriever import (
    InMemoryStorageBackend,
    MinHashLSHRetriever,
)


def test_index_and_query_round_trip_finds_similar_chunk() -> None:
    retriever = MinHashLSHRetriever(
        storage_backend=InMemoryStorageBackend(),
        num_perm=32,
        num_bands=8,
        threshold=0.5,
    )
    source_signature = retriever.build_signature(
        document_id="source-doc",
        chunk_id="source-doc:chunk:00000000",
        tokens_or_kgrams=("alpha", "beta", "gamma", "delta"),
    )
    retriever.index_chunk(source_signature)

    query_signature = retriever.build_signature(
        document_id="suspicious-doc",
        chunk_id="suspicious-doc:chunk:00000000",
        tokens_or_kgrams=("alpha", "beta", "gamma", "delta"),
    )
    results = retriever.query(query_signature)

    assert len(results) == 1
    assert results[0].document_id == "source-doc"
    assert results[0].estimated_jaccard == 1.0


def test_remove_chunk_clears_bucket_membership() -> None:
    retriever = MinHashLSHRetriever(
        storage_backend=InMemoryStorageBackend(),
        num_perm=32,
        num_bands=8,
        threshold=0.5,
    )
    source_signature = retriever.build_signature(
        document_id="source-doc",
        chunk_id="source-doc:chunk:00000000",
        tokens_or_kgrams=("alpha", "beta", "gamma", "delta"),
    )
    retriever.index_chunk(source_signature)
    retriever.remove_chunk("source-doc:chunk:00000000")

    query_signature = retriever.build_signature(
        document_id="suspicious-doc",
        chunk_id="suspicious-doc:chunk:00000000",
        tokens_or_kgrams=("alpha", "beta", "gamma", "delta"),
    )
    assert retriever.query(query_signature) == []


def test_query_caps_candidates_scored_in_a_hot_bucket() -> None:
    """A boilerplate phrase shared by many chunks must not force unbounded work.

    All indexed chunks are built from identical tokens so they collide in
    every LSH band (a synthetic "hot bucket"). ``max_candidates_per_query``
    must bound how many of them are ever loaded and Jaccard-scored, not just
    truncate the final sorted list.
    """

    retriever = MinHashLSHRetriever(
        storage_backend=InMemoryStorageBackend(),
        num_perm=16,
        num_bands=4,
        threshold=0.0,
        max_candidates_per_query=3,
    )
    boilerplate_tokens = ("the", "and", "of", "a")
    for index in range(20):
        signature = retriever.build_signature(
            document_id="source-doc",
            chunk_id=f"source-doc:chunk:{index:08d}",
            tokens_or_kgrams=boilerplate_tokens,
        )
        retriever.index_chunk(signature)

    query_signature = retriever.build_signature(
        document_id="query-doc",
        chunk_id="query-doc:chunk:00000000",
        tokens_or_kgrams=boilerplate_tokens,
    )
    results = retriever.query(query_signature)

    assert len(results) <= 3
    assert len(results) > 0


def test_max_candidates_per_query_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        MinHashLSHRetriever(
            storage_backend=InMemoryStorageBackend(),
            max_candidates_per_query=0,
        )
