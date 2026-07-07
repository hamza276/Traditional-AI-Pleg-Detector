"""MinHash LSH retrieval contract tests, including hot-bucket safety."""

from __future__ import annotations

import time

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


class _LoadCountingStorageBackend:
    """Delegates to an in-memory backend while counting ``load_signature`` calls.

    Used to prove ``max_candidates_per_query`` bounds the number of
    signatures actually loaded and Jaccard-scored during ``query()``, not
    just the length of the final (already-cheap) result list.
    """

    def __init__(self) -> None:
        self._inner = InMemoryStorageBackend()
        self.load_signature_calls = 0

    def add_to_bucket(self, bucket_key, chunk_id) -> None:
        self._inner.add_to_bucket(bucket_key, chunk_id)

    def get_bucket_members(self, bucket_key):
        return self._inner.get_bucket_members(bucket_key)

    def remove_from_bucket(self, bucket_key, chunk_id) -> None:
        self._inner.remove_from_bucket(bucket_key, chunk_id)

    def save_signature(self, signature) -> None:
        self._inner.save_signature(signature)

    def load_signature(self, chunk_id):
        self.load_signature_calls += 1
        return self._inner.load_signature(chunk_id)

    def delete_signature(self, chunk_id) -> None:
        self._inner.delete_signature(chunk_id)

    def save_chunk_metadata(self, chunk_id, metadata) -> None:
        self._inner.save_chunk_metadata(chunk_id, metadata)

    def load_chunk_metadata(self, chunk_id):
        return self._inner.load_chunk_metadata(chunk_id)

    def delete_chunk_metadata(self, chunk_id) -> None:
        self._inner.delete_chunk_metadata(chunk_id)

    def save_chunk_bucket_keys(self, chunk_id, bucket_keys) -> None:
        self._inner.save_chunk_bucket_keys(chunk_id, bucket_keys)

    def load_chunk_bucket_keys(self, chunk_id):
        return self._inner.load_chunk_bucket_keys(chunk_id)

    def delete_chunk_bucket_keys(self, chunk_id) -> None:
        self._inner.delete_chunk_bucket_keys(chunk_id)


def test_query_bounded_cost_on_a_large_hot_bucket() -> None:
    """A large-scale hot bucket must not blow up query cost.

    Indexes thousands of chunks built from identical tokens (the worst case:
    every chunk collides in every LSH band), then proves ``query()`` (a)
    loads at most ``max_candidates_per_query`` signatures rather than
    scanning every colliding candidate, and (b) completes within a sane
    wall-clock cap despite the large hot bucket.
    """

    max_candidates = 25
    storage = _LoadCountingStorageBackend()
    retriever = MinHashLSHRetriever(
        storage_backend=storage,
        num_perm=16,
        num_bands=4,
        threshold=0.0,
        max_candidates_per_query=max_candidates,
    )
    boilerplate_tokens = ("the", "and", "of", "a", "to")
    for index in range(5_000):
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
    storage.load_signature_calls = 0
    start = time.perf_counter()
    results = retriever.query(query_signature)
    elapsed = time.perf_counter() - start

    assert storage.load_signature_calls <= max_candidates
    assert len(results) <= max_candidates
    assert len(results) > 0
    assert elapsed < 5.0, f"hot-bucket query took too long: {elapsed:.2f}s"
