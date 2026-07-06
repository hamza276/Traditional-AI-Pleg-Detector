"""Tests for the FAISS-backed HNSW approximate nearest-neighbor index."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plagiarism_engine.stage4_semantic_search.ann_index import HnswVectorIndex
from plagiarism_engine.stage4_semantic_search.local_vector_index import (
    LocalVectorIndex,
    VectorIndexType,
)


def _clustered_vectors(dimension: int = 8, num_clusters: int = 6) -> np.ndarray:
    rng = np.random.default_rng(1234)
    base = np.eye(num_clusters, dimension, dtype=np.float32) * 5.0
    noise = rng.normal(scale=0.01, size=base.shape).astype(np.float32)
    return base + noise


def test_hnsw_vector_index_returns_correct_nearest_neighbor() -> None:
    vectors = _clustered_vectors()
    index = HnswVectorIndex(dimension=vectors.shape[1], max_elements=100)

    index.add_items(vectors)
    query = vectors[3:4]
    results = index.query(query, top_k=3)

    assert index.count == vectors.shape[0]
    assert len(results) == 1
    assert results[0][0].candidate_index == 3
    assert results[0][0].raw_similarity > 0.99


def test_hnsw_vector_index_save_load_roundtrips_on_disk(tmp_path: Path) -> None:
    vectors = _clustered_vectors()
    index = HnswVectorIndex(dimension=vectors.shape[1], max_elements=100)
    index.add_items(vectors)
    query = vectors[[1, 4]]
    before = index.query(query, top_k=2)

    index_path = tmp_path / "nested" / "index.faiss"
    index.save(index_path)
    assert index_path.exists()

    loaded = HnswVectorIndex.load(index_path)
    after = loaded.query(query, top_k=2)

    assert loaded.count == index.count
    assert loaded.dimension == index.dimension
    assert after == before


def test_hnsw_vector_index_add_items_with_explicit_ids() -> None:
    vectors = _clustered_vectors()
    index = HnswVectorIndex(dimension=vectors.shape[1], max_elements=100)

    index.add_items(vectors, ids=[100, 101, 102, 103, 104, 105])
    results = index.query(vectors[2:3], top_k=1)

    assert results[0][0].candidate_index == 102


def test_hnsw_vector_index_rejects_insert_beyond_max_elements() -> None:
    vectors = _clustered_vectors()
    index = HnswVectorIndex(dimension=vectors.shape[1], max_elements=3)

    with pytest.raises(ValueError):
        index.add_items(vectors)


def test_local_vector_index_hnsw_backend_matches_numpy_exact_top1() -> None:
    query = np.asarray([[1.0, 0.0]], dtype=np.float32)
    candidates = np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)

    exact = LocalVectorIndex(index_type=VectorIndexType.NUMPY_EXACT).search(
        query, candidates, top_k=1
    )
    hnsw = LocalVectorIndex(index_type=VectorIndexType.HNSW).search(
        query, candidates, top_k=1
    )

    assert exact[0].candidate_index == hnsw[0].candidate_index == 0


def test_local_vector_index_hnsw_backend_applies_min_raw_similarity() -> None:
    query = np.asarray([[1.0, 0.0]], dtype=np.float32)
    candidates = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    results = LocalVectorIndex(index_type=VectorIndexType.HNSW).search(
        query, candidates, top_k=2, min_raw_similarity=0.5
    )

    assert len(results) == 1
    assert results[0].candidate_index == 0
