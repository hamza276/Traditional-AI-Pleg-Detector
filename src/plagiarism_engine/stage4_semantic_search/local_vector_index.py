"""Local NumPy vector search index for Stage 4 semantic matching."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math

import numpy as np
from numpy.typing import NDArray

from plagiarism_engine.settings import Stage4Settings, default_settings


Float32Matrix = NDArray[np.float32]


class VectorIndexType(StrEnum):
    """Supported local vector index implementations."""

    NUMPY_EXACT = "numpy_exact"
    HNSW = "hnsw"


@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """One sparse nearest-neighbor result from the exact vector sweep."""

    query_index: int
    candidate_index: int
    raw_similarity: float

    def __post_init__(self) -> None:
        if self.query_index < 0 or self.candidate_index < 0:
            raise ValueError("query_index and candidate_index must be non-negative.")
        if not math.isfinite(self.raw_similarity):
            raise ValueError("raw_similarity must be finite.")


class LocalVectorIndex:
    """Perform deterministic local vector search with NumPy matrix products."""

    def __init__(
        self,
        *,
        index_type: VectorIndexType | str | None = None,
        normalize_input: bool | None = None,
        max_matrix_cells: int | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> None:
        """Create a local vector index.

        Args:
            index_type: ``NUMPY_EXACT`` (the default) performs a deterministic
                brute-force dot product; ``HNSW`` delegates ``search()`` to an
                ephemeral :class:`~.ann_index.HnswVectorIndex` built from the
                supplied candidate vectors on every call. Defaults to
                ``stage4_settings.vector_index_backend``.
            normalize_input: L2-normalize vectors before dot products.
            max_matrix_cells: Safety cap for query_count * candidate_count.
            stage4_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 4 group.
        """

        resolved_settings = stage4_settings or default_settings.stage4
        if index_type is None:
            index_type = resolved_settings.vector_index_backend
        if normalize_input is None:
            normalize_input = resolved_settings.vector_index_normalize_input
        if max_matrix_cells is None:
            max_matrix_cells = resolved_settings.max_matrix_cells

        if not isinstance(index_type, VectorIndexType):
            index_type = VectorIndexType(index_type)
        if not isinstance(normalize_input, bool):
            raise TypeError("normalize_input must be a boolean.")
        if not isinstance(max_matrix_cells, int):
            raise TypeError("max_matrix_cells must be an integer.")
        if max_matrix_cells <= 0:
            raise ValueError("max_matrix_cells must be greater than zero.")

        self._index_type = index_type
        self._normalize_input = normalize_input
        self._max_matrix_cells = max_matrix_cells
        self._stage4_settings = resolved_settings

    @property
    def index_type(self) -> VectorIndexType:
        """Return the configured vector index type."""

        return self._index_type

    def compute_similarity_matrix(
        self,
        query_vectors: Float32Matrix,
        candidate_vectors: Float32Matrix,
    ) -> Float32Matrix:
        """Compute a dense dot-product similarity matrix with NumPy."""

        queries = self._validate_matrix(query_vectors, "query_vectors")
        candidates = self._validate_matrix(candidate_vectors, "candidate_vectors")
        if queries.shape[1] != candidates.shape[1]:
            raise ValueError("query and candidate vectors must have the same dimension.")

        cell_count = int(queries.shape[0]) * int(candidates.shape[0])
        if cell_count > self._max_matrix_cells:
            raise ValueError(
                f"similarity matrix cell budget exceeded: "
                f"{cell_count} > {self._max_matrix_cells}."
            )
        if queries.shape[0] == 0 or candidates.shape[0] == 0:
            return np.zeros((queries.shape[0], candidates.shape[0]), dtype=np.float32)

        if self._normalize_input:
            queries = self._normalize_rows(queries)
            candidates = self._normalize_rows(candidates)
        return np.ascontiguousarray(queries @ candidates.T, dtype=np.float32)

    def search(
        self,
        query_vectors: Float32Matrix,
        candidate_vectors: Float32Matrix,
        *,
        top_k: int,
        min_raw_similarity: float | None = None,
    ) -> tuple[VectorSearchResult, ...]:
        """Return sparse top-k raw similarity matches for each query vector."""

        if not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if min_raw_similarity is not None:
            if not isinstance(min_raw_similarity, (int, float)):
                raise TypeError("min_raw_similarity must be numeric or None.")
            if not math.isfinite(float(min_raw_similarity)):
                raise ValueError("min_raw_similarity must be finite.")

        if self._index_type == VectorIndexType.HNSW:
            return self._search_hnsw(
                query_vectors,
                candidate_vectors,
                top_k=top_k,
                min_raw_similarity=min_raw_similarity,
            )

        matrix = self.compute_similarity_matrix(query_vectors, candidate_vectors)
        if matrix.shape[0] == 0 or matrix.shape[1] == 0:
            return ()

        candidate_count = int(matrix.shape[1])
        row_top_k = min(top_k, candidate_count)
        threshold = float(min_raw_similarity) if min_raw_similarity is not None else None
        results: list[VectorSearchResult] = []

        for query_index in range(int(matrix.shape[0])):
            row = matrix[query_index]
            if row_top_k == candidate_count:
                top_indexes = np.arange(candidate_count, dtype=np.int64)
            else:
                unsorted = np.argpartition(row, -row_top_k)[-row_top_k:]
                top_indexes = np.asarray(unsorted, dtype=np.int64)

            ordered = sorted(
                (int(candidate_index) for candidate_index in top_indexes),
                key=lambda candidate_index: (
                    -float(row[candidate_index]),
                    candidate_index,
                ),
            )
            for candidate_index in ordered:
                score = float(row[candidate_index])
                if threshold is not None and score < threshold:
                    continue
                results.append(
                    VectorSearchResult(
                        query_index=query_index,
                        candidate_index=candidate_index,
                        raw_similarity=score,
                    )
                )
        return tuple(results)

    def _search_hnsw(
        self,
        query_vectors: Float32Matrix,
        candidate_vectors: Float32Matrix,
        *,
        top_k: int,
        min_raw_similarity: float | None,
    ) -> tuple[VectorSearchResult, ...]:
        """Delegate retrieval to an ephemeral :class:`~.ann_index.HnswVectorIndex`.

        Builds a fresh ANN index from ``candidate_vectors`` on every call (the
        Stage 4 orchestrator invokes ``search()`` once per suspicious/source
        scope pair with a small, already-bounded candidate set, so rebuilding
        is cheap relative to re-embedding). Callers that want a persistent,
        corpus-scale ANN index reused across many queries should build and
        query a :class:`~.ann_index.HnswVectorIndex` directly instead.
        """

        from .ann_index import HnswVectorIndex

        queries = self._validate_matrix(query_vectors, "query_vectors")
        candidates = self._validate_matrix(candidate_vectors, "candidate_vectors")
        if queries.shape[1] != candidates.shape[1]:
            raise ValueError("query and candidate vectors must have the same dimension.")
        if queries.shape[0] == 0 or candidates.shape[0] == 0:
            return ()

        index = HnswVectorIndex(
            dimension=candidates.shape[1],
            stage4_settings=self._stage4_settings,
        )
        index.add_items(candidates)
        threshold = float(min_raw_similarity) if min_raw_similarity is not None else None

        results: list[VectorSearchResult] = []
        for row in index.query(queries, top_k=top_k):
            for match in row:
                if threshold is not None and match.raw_similarity < threshold:
                    continue
                results.append(match)
        return tuple(results)

    @staticmethod
    def _validate_matrix(matrix: object, name: str) -> Float32Matrix:
        array = np.asarray(matrix, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"{name} must be a 2-dimensional matrix.")
        if array.shape[1] <= 0:
            raise ValueError(f"{name} must have at least one vector dimension.")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values.")
        return np.ascontiguousarray(array, dtype=np.float32)

    @staticmethod
    def _normalize_rows(matrix: Float32Matrix) -> Float32Matrix:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True).astype(np.float32)
        safe_norms = np.where(norms == 0.0, np.float32(1.0), norms)
        return np.ascontiguousarray(matrix / safe_norms, dtype=np.float32)
