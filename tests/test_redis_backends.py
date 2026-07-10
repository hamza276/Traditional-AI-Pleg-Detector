"""Redis-backed storage/cache tests, exercised entirely via ``fakeredis``.

No real Redis server is used or required anywhere in this file. Covers:

* ``RedisStorageBackend`` round-trips identically to ``InMemoryStorageBackend``.
* ``RedisEmbeddingCacheBackend`` TTL expiry and max-size/LRU eviction.
* Behavior parity between the in-memory and fake-Redis embedding caches.
* Import-safety: the redis backends raise a precise error (not an unguarded
  ImportError) when the ``redis`` package cannot be imported.
"""

from __future__ import annotations

import sys

import fakeredis
import numpy as np
import pytest

from plagiarism_engine.settings import StorageSettings
from plagiarism_engine.stage1_ingestion_retrieval.minhash_lsh_retriever import (
    InMemoryStorageBackend,
    MinHashLSHRetriever,
    build_default_storage_backend,
)
from plagiarism_engine.stage1_ingestion_retrieval.redis_storage_backend import (
    RedisStorageBackend,
)
from plagiarism_engine.stage4_semantic_search.embedding_cache import (
    InMemoryEmbeddingCache,
    build_default_embedding_cache_backend,
)
from plagiarism_engine.stage4_semantic_search.redis_embedding_cache import (
    RedisEmbeddingCacheBackend,
)


def _vector(seed: float) -> np.ndarray:
    return np.array([seed, seed + 1.0, seed + 2.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# build_default_storage_backend / build_default_embedding_cache_backend
# ---------------------------------------------------------------------------


def test_build_default_storage_backend_defaults_to_in_memory() -> None:
    backend = build_default_storage_backend()
    assert isinstance(backend, InMemoryStorageBackend)


def test_build_default_storage_backend_selects_redis_via_settings() -> None:
    settings = StorageSettings(retrieval_backend="redis")
    backend = build_default_storage_backend(storage_settings=settings)
    assert isinstance(backend, RedisStorageBackend)


def test_build_default_storage_backend_rejects_unsupported_value() -> None:
    settings = StorageSettings(retrieval_backend="not-a-real-backend")
    with pytest.raises(ValueError):
        build_default_storage_backend(storage_settings=settings)


def test_build_default_embedding_cache_backend_defaults_to_in_memory() -> None:
    backend = build_default_embedding_cache_backend()
    assert isinstance(backend, InMemoryEmbeddingCache)


def test_build_default_embedding_cache_backend_selects_redis_via_settings() -> None:
    settings = StorageSettings(embedding_cache_backend="redis")
    backend = build_default_embedding_cache_backend(storage_settings=settings)
    assert isinstance(backend, RedisEmbeddingCacheBackend)


def test_build_default_embedding_cache_backend_rejects_unsupported_value() -> None:
    settings = StorageSettings(embedding_cache_backend="not-a-real-backend")
    with pytest.raises(ValueError):
        build_default_embedding_cache_backend(storage_settings=settings)


# ---------------------------------------------------------------------------
# RedisStorageBackend <-> InMemoryStorageBackend parity
# ---------------------------------------------------------------------------


def _index_sample_chunks(retriever: MinHashLSHRetriever) -> None:
    documents = {
        "source-doc-1": ("alpha", "beta", "gamma", "delta"),
        "source-doc-2": ("the", "quick", "brown", "fox"),
        "source-doc-3": ("alpha", "beta", "gamma", "delta"),  # near-duplicate of doc-1
    }
    for document_id, tokens in documents.items():
        signature = retriever.build_signature(
            document_id=document_id,
            chunk_id=f"{document_id}:chunk:00000000",
            tokens_or_kgrams=tokens,
        )
        retriever.index_chunk(signature)


def test_redis_storage_backend_round_trips_like_in_memory() -> None:
    memory_retriever = MinHashLSHRetriever(
        storage_backend=InMemoryStorageBackend(),
        num_perm=32,
        num_bands=8,
        threshold=0.0,
    )
    redis_retriever = MinHashLSHRetriever(
        storage_backend=RedisStorageBackend(client=fakeredis.FakeRedis()),
        num_perm=32,
        num_bands=8,
        threshold=0.0,
    )
    _index_sample_chunks(memory_retriever)
    _index_sample_chunks(redis_retriever)

    query_signature = memory_retriever.build_signature(
        document_id="query-doc",
        chunk_id="query-doc:chunk:00000000",
        tokens_or_kgrams=("alpha", "beta", "gamma", "delta"),
    )

    memory_results = memory_retriever.query(query_signature)
    redis_results = redis_retriever.query(query_signature)

    def _as_comparable(results):
        return [
            (r.document_id, r.chunk_id, round(r.estimated_jaccard, 6), r.matched_bands)
            for r in results
        ]

    assert _as_comparable(memory_results) == _as_comparable(redis_results)
    assert len(redis_results) > 0


def test_redis_storage_backend_remove_chunk_clears_bucket_membership() -> None:
    retriever = MinHashLSHRetriever(
        storage_backend=RedisStorageBackend(client=fakeredis.FakeRedis()),
        num_perm=32,
        num_bands=8,
        threshold=0.5,
    )
    signature = retriever.build_signature(
        document_id="source-doc",
        chunk_id="source-doc:chunk:00000000",
        tokens_or_kgrams=("alpha", "beta", "gamma", "delta"),
    )
    retriever.index_chunk(signature)
    retriever.remove_chunk("source-doc:chunk:00000000")

    query_signature = retriever.build_signature(
        document_id="suspicious-doc",
        chunk_id="suspicious-doc:chunk:00000000",
        tokens_or_kgrams=("alpha", "beta", "gamma", "delta"),
    )
    assert retriever.query(query_signature) == []


def test_redis_storage_backend_metadata_round_trip_preserves_types() -> None:
    backend = RedisStorageBackend(client=fakeredis.FakeRedis())
    metadata = {"document_id": "doc-1", "num_perm": 128, "score": 0.5, "flag": True}
    backend.save_chunk_metadata("chunk-1", metadata)

    loaded = backend.load_chunk_metadata("chunk-1")
    assert loaded == metadata
    assert isinstance(loaded["num_perm"], int)
    assert isinstance(loaded["score"], float)
    assert isinstance(loaded["flag"], bool)

    backend.delete_chunk_metadata("chunk-1")
    assert backend.load_chunk_metadata("chunk-1") is None


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "-inf"],
)
def test_redis_storage_backend_rejects_non_finite_float_metadata(bad_value: float) -> None:
    """Redis backend rejects NaN/+-inf metadata floats, mirroring in-memory (S1-3)."""

    backend = RedisStorageBackend(client=fakeredis.FakeRedis())
    with pytest.raises(ValueError, match="metadata float values must be finite"):
        backend.save_chunk_metadata("chunk-1", {"score": bad_value})
    # Nothing was persisted for the rejected write.
    assert backend.load_chunk_metadata("chunk-1") is None


def test_redis_storage_backend_accepts_finite_float_metadata_unchanged() -> None:
    """Valid finite-float metadata is still accepted and round-trips unchanged."""

    backend = RedisStorageBackend(client=fakeredis.FakeRedis())
    metadata = {"low": -1.5, "zero": 0.0, "high": 12345.678}
    backend.save_chunk_metadata("chunk-1", metadata)
    assert backend.load_chunk_metadata("chunk-1") == metadata


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "-inf"],
)
def test_backends_agree_on_non_finite_float_metadata_rejection(bad_value: float) -> None:
    """Both backends reject the same non-finite float identically (parity, S1-3)."""

    redis_backend = RedisStorageBackend(client=fakeredis.FakeRedis())
    memory_backend = InMemoryStorageBackend()

    with pytest.raises(ValueError) as redis_exc:
        redis_backend.save_chunk_metadata("chunk-1", {"score": bad_value})
    with pytest.raises(ValueError) as memory_exc:
        memory_backend.save_chunk_metadata("chunk-1", {"score": bad_value})

    assert str(redis_exc.value) == str(memory_exc.value)


def test_redis_storage_backend_namespaces_keys_with_prefix() -> None:
    client = fakeredis.FakeRedis()
    settings = StorageSettings(redis_key_prefix="myapp")
    backend = RedisStorageBackend(client=client, storage_settings=settings)

    backend.add_to_bucket("band:0:bucket:abc", "chunk-1")

    assert client.exists("myapp:bucket:band:0:bucket:abc")


# ---------------------------------------------------------------------------
# RedisEmbeddingCacheBackend: TTL + max-size/LRU eviction
# ---------------------------------------------------------------------------


def test_redis_embedding_cache_round_trip() -> None:
    cache = RedisEmbeddingCacheBackend(client=fakeredis.FakeRedis(), max_size=10)
    cache.set_many({"a": _vector(1.0), "b": _vector(2.0)})

    found = cache.get_many(["a", "b", "missing"])
    assert set(found) == {"a", "b"}
    np.testing.assert_array_equal(found["a"], _vector(1.0))
    np.testing.assert_array_equal(found["b"], _vector(2.0))


def test_redis_embedding_cache_applies_configured_ttl() -> None:
    client = fakeredis.FakeRedis()
    cache = RedisEmbeddingCacheBackend(client=client, max_size=10, ttl_seconds=120)
    cache.set_many({"a": _vector(1.0)})

    ttl = client.ttl(f"plagiarism_engine:embedding_cache:value:a")
    assert 0 < ttl <= 120


def test_redis_embedding_cache_ttl_none_disables_expiry() -> None:
    client = fakeredis.FakeRedis()
    cache = RedisEmbeddingCacheBackend(client=client, max_size=10, ttl_seconds=None)
    cache.set_many({"a": _vector(1.0)})

    assert client.ttl("plagiarism_engine:embedding_cache:value:a") == -1  # no expiry


def test_redis_embedding_cache_lru_eviction_keeps_most_recently_used() -> None:
    cache = RedisEmbeddingCacheBackend(
        client=fakeredis.FakeRedis(), max_size=3, ttl_seconds=None
    )
    cache.set_many({"k1": _vector(1.0)})
    cache.set_many({"k2": _vector(2.0)})
    cache.set_many({"k3": _vector(3.0)})

    # Touch k1 so it is no longer the least-recently-used entry (k2 is).
    cache.get_many(["k1"])

    cache.set_many({"k4": _vector(4.0)})
    found = cache.get_many(["k1", "k2", "k3", "k4"])
    assert set(found) == {"k1", "k3", "k4"}


def test_redis_embedding_cache_rejects_non_positive_max_size() -> None:
    with pytest.raises(ValueError):
        RedisEmbeddingCacheBackend(client=fakeredis.FakeRedis(), max_size=0)


def test_redis_embedding_cache_rejects_non_positive_ttl() -> None:
    with pytest.raises(ValueError):
        RedisEmbeddingCacheBackend(client=fakeredis.FakeRedis(), max_size=10, ttl_seconds=0)


# ---------------------------------------------------------------------------
# Behavior parity: in-memory vs. fake-Redis embedding cache
# ---------------------------------------------------------------------------


def test_in_memory_and_redis_embedding_caches_behave_identically() -> None:
    memory_cache = InMemoryEmbeddingCache(max_size=3, ttl_seconds=None)
    redis_cache = RedisEmbeddingCacheBackend(
        client=fakeredis.FakeRedis(), max_size=3, ttl_seconds=None
    )

    operations = [
        {"k1": _vector(1.0)},
        {"k2": _vector(2.0)},
        {"k3": _vector(3.0)},
    ]
    for items in operations:
        memory_cache.set_many(items)
        redis_cache.set_many(items)

    memory_cache.get_many(["k1"])
    redis_cache.get_many(["k1"])

    memory_cache.set_many({"k4": _vector(4.0)})
    redis_cache.set_many({"k4": _vector(4.0)})

    keys_to_check = ["k1", "k2", "k3", "k4"]
    memory_found = memory_cache.get_many(keys_to_check)
    redis_found = redis_cache.get_many(keys_to_check)

    assert set(memory_found) == set(redis_found)
    for key in memory_found:
        np.testing.assert_array_equal(memory_found[key], redis_found[key])


# ---------------------------------------------------------------------------
# Import-safety: redis backends must not require redis at package-import time
# ---------------------------------------------------------------------------


def test_redis_storage_backend_raises_clear_error_when_redis_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "redis", None)
    with pytest.raises(RuntimeError, match="redis"):
        RedisStorageBackend()


def test_redis_embedding_cache_raises_clear_error_when_redis_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "redis", None)
    with pytest.raises(RuntimeError, match="redis"):
        RedisEmbeddingCacheBackend()


def test_stage1_and_stage4_packages_import_without_redis_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing the packages must never require redis -- only constructing
    a Redis-selected backend does."""

    monkeypatch.setitem(sys.modules, "redis", None)
    for module_name in (
        "plagiarism_engine.stage1_ingestion_retrieval",
        "plagiarism_engine.stage1_ingestion_retrieval.redis_storage_backend",
        "plagiarism_engine.stage4_semantic_search",
        "plagiarism_engine.stage4_semantic_search.redis_embedding_cache",
    ):
        monkeypatch.delitem(sys.modules, module_name, raising=False)

    import importlib

    importlib.import_module("plagiarism_engine.stage1_ingestion_retrieval")
    importlib.import_module("plagiarism_engine.stage4_semantic_search")
