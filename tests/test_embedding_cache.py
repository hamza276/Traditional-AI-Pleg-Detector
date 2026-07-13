"""Direct unit tests for the bounded ``InMemoryEmbeddingCache``.

Covers the max-size/LRU eviction and TTL expiry added on top of the
previously-unbounded cache, plus its existing round-trip contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from plagiarism_engine.settings import StorageSettings
from plagiarism_engine.stage4_semantic_search.embedding_cache import InMemoryEmbeddingCache


def _vector(seed: float) -> np.ndarray:
    return np.array([seed, seed + 1.0, seed + 2.0], dtype=np.float32)


def test_round_trip_returns_stored_vectors() -> None:
    cache = InMemoryEmbeddingCache(max_size=10)
    cache.set_many({"a": _vector(1.0), "b": _vector(2.0)})

    found = cache.get_many(["a", "b", "missing"])

    assert set(found) == {"a", "b"}
    np.testing.assert_array_equal(found["a"], _vector(1.0))
    np.testing.assert_array_equal(found["b"], _vector(2.0))


def test_get_many_returns_copies_not_internal_references() -> None:
    cache = InMemoryEmbeddingCache(max_size=10)
    cache.set_many({"a": _vector(1.0)})

    found = cache.get_many(["a"])
    found["a"][0] = 999.0

    second_lookup = cache.get_many(["a"])
    assert second_lookup["a"][0] == 1.0


def test_default_construction_uses_storage_settings_bounds() -> None:
    settings = StorageSettings(embedding_cache_max_size=2, embedding_cache_ttl_seconds=None)
    cache = InMemoryEmbeddingCache(storage_settings=settings)

    cache.set_many({"a": _vector(1.0), "b": _vector(2.0), "c": _vector(3.0)})

    found = cache.get_many(["a", "b", "c"])
    assert len(found) == 2  # bounded by embedding_cache_max_size=2


def test_lru_eviction_keeps_most_recently_used() -> None:
    cache = InMemoryEmbeddingCache(max_size=3, ttl_seconds=None)
    cache.set_many({"k1": _vector(1.0)})
    cache.set_many({"k2": _vector(2.0)})
    cache.set_many({"k3": _vector(3.0)})

    # Touch k2 so it is no longer the least-recently-used entry (k1 is).
    cache.get_many(["k2"])

    # Inserting a 4th key evicts the true least-recently-used (k1).
    cache.set_many({"k4": _vector(4.0)})

    # Inserting a 5th key evicts the next least-recently-used (k3, since k2
    # was refreshed above and k4 is newest). Check membership only once, at
    # the very end, so the verification read itself does not perturb the
    # LRU order being tested.
    cache.set_many({"k5": _vector(5.0)})
    found = cache.get_many(["k1", "k2", "k3", "k4", "k5"])
    assert set(found) == {"k2", "k4", "k5"}


def test_set_many_never_transiently_exceeds_max_size() -> None:
    cache = InMemoryEmbeddingCache(max_size=2, ttl_seconds=None)
    cache.set_many({"a": _vector(1.0), "b": _vector(2.0), "c": _vector(3.0), "d": _vector(4.0)})

    found = cache.get_many(["a", "b", "c", "d"])
    assert len(found) == 2


def test_ttl_expiry_via_injected_clock() -> None:
    now = [0.0]
    cache = InMemoryEmbeddingCache(max_size=10, ttl_seconds=10, clock=lambda: now[0])

    cache.set_many({"a": _vector(1.0)})
    assert "a" in cache.get_many(["a"])

    now[0] = 5.0
    assert "a" in cache.get_many(["a"])  # not yet expired

    now[0] = 11.0
    assert cache.get_many(["a"]) == {}  # expired and lazily evicted


def test_ttl_none_means_no_expiry() -> None:
    now = [0.0]
    cache = InMemoryEmbeddingCache(max_size=10, ttl_seconds=None, clock=lambda: now[0])
    cache.set_many({"a": _vector(1.0)})

    now[0] = 10_000_000.0
    assert "a" in cache.get_many(["a"])


@pytest.mark.parametrize("max_size", [0, -1])
def test_rejects_non_positive_max_size(max_size: int) -> None:
    with pytest.raises(ValueError):
        InMemoryEmbeddingCache(max_size=max_size)


@pytest.mark.parametrize("ttl_seconds", [0, -1])
def test_rejects_non_positive_ttl_seconds(ttl_seconds: int) -> None:
    with pytest.raises(ValueError):
        InMemoryEmbeddingCache(max_size=10, ttl_seconds=ttl_seconds)


def test_set_many_rejects_non_1d_vectors() -> None:
    cache = InMemoryEmbeddingCache(max_size=10)
    with pytest.raises(ValueError):
        cache.set_many({"a": np.zeros((2, 2), dtype=np.float32)})


def test_get_many_rejects_empty_key() -> None:
    cache = InMemoryEmbeddingCache(max_size=10)
    with pytest.raises(ValueError):
        cache.get_many([""])
