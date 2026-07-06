"""Persistent approximate nearest-neighbor (HNSW) index for Stage 4.

Backed by ``faiss``'s ``IndexHNSWFlat`` (faiss-cpu ships genuine prebuilt
wheels on Windows/Linux/macOS, unlike the standalone ``hnswlib`` package,
which only publishes a source distribution and therefore requires a C++
toolchain to install). This module is intentionally independent of
:class:`~.local_vector_index.LocalVectorIndex`; that class delegates to it
internally when ``vector_index_backend`` selects the ``"hnsw"`` backend, but
it is also usable directly wherever a persistent corpus-scale ANN index is
wanted (build once, save, reload, query without re-embedding).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from plagiarism_engine.settings import Stage4Settings, default_settings

from .local_vector_index import VectorSearchResult


Float32Matrix = NDArray[np.float32]


class HnswVectorIndex:
    """Build, query, save, and reload a FAISS HNSW approximate NN index.

    Vectors are L2-normalized on insertion and query when ``space="cosine"``
    (the default), so the FAISS inner-product metric is equivalent to cosine
    similarity -- matching the ``raw_similarity`` convention already used by
    :class:`~.local_vector_index.LocalVectorIndex` (higher is more similar).
    """

    def __init__(
        self,
        *,
        dimension: int,
        space: str | None = None,
        ef_construction: int | None = None,
        m: int | None = None,
        ef_search: int | None = None,
        max_elements: int | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> None:
        """Create an empty HNSW index.

        Args:
            dimension: Vector dimensionality. Fixed for the life of the index.
            space: ``"cosine"`` (default; vectors are L2-normalized and
                compared by inner product) or ``"l2"`` (raw Euclidean
                distance, no normalization). Defaults to
                ``stage4_settings.hnsw_space``.
            ef_construction: HNSW build-time candidate list size. Defaults to
                ``stage4_settings.hnsw_ef_construction``.
            m: HNSW graph node degree. Defaults to ``stage4_settings.hnsw_m``.
            ef_search: HNSW query-time candidate list size. Defaults to
                ``stage4_settings.hnsw_ef_search``.
            max_elements: Safety cap on the number of vectors this index will
                accept via :meth:`add_items`. Defaults to
                ``stage4_settings.hnsw_max_elements``.
            stage4_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 4 group.

        Raises:
            TypeError: If any argument has the wrong type.
            ValueError: If any argument is out of its valid range.
        """

        resolved_settings = stage4_settings or default_settings.stage4
        if space is None:
            space = resolved_settings.hnsw_space
        if ef_construction is None:
            ef_construction = resolved_settings.hnsw_ef_construction
        if m is None:
            m = resolved_settings.hnsw_m
        if ef_search is None:
            ef_search = resolved_settings.hnsw_ef_search
        if max_elements is None:
            max_elements = resolved_settings.hnsw_max_elements

        if not isinstance(dimension, int):
            raise TypeError("dimension must be an integer.")
        if dimension <= 0:
            raise ValueError("dimension must be greater than zero.")
        if space not in ("cosine", "l2"):
            raise ValueError(f"space must be 'cosine' or 'l2', got {space!r}.")
        for name, value in {
            "ef_construction": ef_construction,
            "m": m,
            "ef_search": ef_search,
            "max_elements": max_elements,
        }.items():
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")

        self._dimension = dimension
        self._space = space
        self._ef_construction = ef_construction
        self._m = m
        self._ef_search = ef_search
        self._max_elements = max_elements
        self._index = self._build_empty_index()

    @property
    def dimension(self) -> int:
        """Return the fixed vector dimensionality of this index."""

        return self._dimension

    @property
    def space(self) -> str:
        """Return the configured similarity space (``"cosine"`` or ``"l2"``)."""

        return self._space

    @property
    def count(self) -> int:
        """Return the number of vectors currently stored in the index."""

        return int(self._index.ntotal)

    def add_items(
        self,
        vectors: Float32Matrix,
        ids: Sequence[int] | None = None,
    ) -> None:
        """Insert vectors into the index under integer ids.

        Args:
            vectors: A ``(n, dimension)`` float32 matrix.
            ids: Optional integer id per row. Defaults to sequential ids
                continuing from the current :attr:`count`.

        Raises:
            ValueError: If ``vectors`` has the wrong shape, ``ids`` length
                mismatches, or the insert would exceed ``max_elements``.
        """

        array = self._validate_matrix(vectors)
        if array.shape[0] == 0:
            return
        if self.count + array.shape[0] > self._max_elements:
            raise ValueError(
                f"adding {array.shape[0]} vectors would exceed "
                f"max_elements={self._max_elements}."
            )

        if ids is None:
            resolved_ids = np.arange(self.count, self.count + array.shape[0], dtype=np.int64)
        else:
            if len(ids) != array.shape[0]:
                raise ValueError("ids length must match the number of vector rows.")
            resolved_ids = np.asarray(list(ids), dtype=np.int64)

        prepared = self._prepare(array)
        self._index.add_with_ids(prepared, resolved_ids)

    def query(
        self,
        vectors: Float32Matrix,
        *,
        top_k: int,
    ) -> tuple[tuple[VectorSearchResult, ...], ...]:
        """Return up to ``top_k`` nearest neighbors per query row.

        Returns:
            One tuple of :class:`~.local_vector_index.VectorSearchResult` per
            query row (``query_index`` is the row's position in ``vectors``;
            ``candidate_index`` is the id supplied to :meth:`add_items`).
        """

        if not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        array = self._validate_matrix(vectors)
        if array.shape[0] == 0 or self.count == 0:
            return tuple(() for _ in range(array.shape[0]))

        prepared = self._prepare(array)
        k = min(top_k, self.count)
        scores, ids = self._index.search(prepared, k)

        results: list[tuple[VectorSearchResult, ...]] = []
        for query_index in range(array.shape[0]):
            row: list[VectorSearchResult] = []
            for score, candidate_id in zip(scores[query_index], ids[query_index]):
                if candidate_id < 0:
                    continue
                row.append(
                    VectorSearchResult(
                        query_index=query_index,
                        candidate_index=int(candidate_id),
                        raw_similarity=float(score),
                    )
                )
            results.append(tuple(row))
        return tuple(results)

    def save(self, path: str | Path) -> None:
        """Persist the full index (graph, vectors, and ids) to ``path``."""

        import faiss

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(target))

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        space: str | None = None,
        max_elements: int | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> "HnswVectorIndex":
        """Reload a previously saved index.

        The HNSW graph, stored vectors, ids, ``M``, and ``efSearch`` are all
        recovered from the persisted FAISS index itself. ``space`` and
        ``max_elements`` are not stored by FAISS, so they are re-resolved from
        settings (or the explicit argument) exactly like the constructor.
        """

        import faiss

        resolved_settings = stage4_settings or default_settings.stage4
        if space is None:
            space = resolved_settings.hnsw_space
        if max_elements is None:
            max_elements = resolved_settings.hnsw_max_elements
        if space not in ("cosine", "l2"):
            raise ValueError(f"space must be 'cosine' or 'l2', got {space!r}.")

        loaded = faiss.read_index(str(path))
        instance = cls.__new__(cls)
        instance._dimension = int(loaded.d)
        instance._space = space
        instance._ef_construction = None
        instance._m = None
        instance._ef_search = None
        instance._max_elements = max_elements
        instance._index = loaded
        return instance

    def _build_empty_index(self):
        import faiss

        metric = faiss.METRIC_INNER_PRODUCT if self._space == "cosine" else faiss.METRIC_L2
        hnsw = faiss.IndexHNSWFlat(self._dimension, self._m, metric)
        hnsw.hnsw.efConstruction = self._ef_construction
        hnsw.hnsw.efSearch = self._ef_search
        return faiss.IndexIDMap(hnsw)

    def _prepare(self, array: Float32Matrix) -> Float32Matrix:
        return self._normalize_rows(array) if self._space == "cosine" else array

    def _validate_matrix(self, matrix: object) -> Float32Matrix:
        array = np.asarray(matrix, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError("vectors must be a 2-dimensional matrix.")
        if array.shape[1] != self._dimension:
            raise ValueError(
                f"vectors must have dimension {self._dimension}, got {array.shape[1]}."
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("vectors contain non-finite values.")
        return np.ascontiguousarray(array, dtype=np.float32)

    @staticmethod
    def _normalize_rows(matrix: Float32Matrix) -> Float32Matrix:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True).astype(np.float32)
        safe_norms = np.where(norms == 0.0, np.float32(1.0), norms)
        return np.ascontiguousarray(matrix / safe_norms, dtype=np.float32)
