"""Real bi-encoder adapter backed by the ``sentence-transformers`` library."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from plagiarism_engine.settings import Stage4Settings, default_settings


Float32Matrix = NDArray[np.float32]


class SentenceTransformerEncoder:
    """Real sentence-transformer bi-encoder adapter for Stage 4.

    Implements the same ``encode(texts) -> Float32Matrix`` contract as
    :class:`~.embedding_engine.VectorEncoder` (and
    :class:`~.embedding_engine.DeterministicHashingEncoder`), so it can be
    injected into :class:`~.embedding_engine.VectorEmbeddingEngine` in place of
    the deterministic hashing mock.

    The underlying model is constructed lazily: importing this module and
    instantiating this class does not load any weights or touch the network.
    The model is only loaded on the first call to :meth:`encode` (or an
    explicit :meth:`load`), so selecting this encoder via settings has no cost
    for code paths that never actually embed text.
    """

    def __init__(
        self,
        *,
        model_id: str | None = None,
        device: str | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> None:
        """Create a lazy sentence-transformers encoder adapter.

        Args:
            model_id: Hugging Face / sentence-transformers model identifier.
                Defaults to ``stage4_settings.sentence_transformer_model_id``.
            device: Torch device string (e.g. ``"cpu"``, ``"cuda"``). Defaults
                to ``stage4_settings.sentence_transformer_device``.
            stage4_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 4 group.
        """

        resolved_settings = stage4_settings or default_settings.stage4
        if model_id is None:
            model_id = resolved_settings.sentence_transformer_model_id
        if device is None:
            device = resolved_settings.sentence_transformer_device

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string.")

        self._model_id = model_id
        self._device = device
        self._model: Any | None = None

    @property
    def model_id(self) -> str:
        """Return the configured sentence-transformers model identifier."""

        return self._model_id

    @property
    def device(self) -> str:
        """Return the configured torch device string."""

        return self._device

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying model has been loaded yet."""

        return self._model is not None

    def load(self) -> None:
        """Load the underlying sentence-transformers model if not already loaded.

        Raises:
            RuntimeError: If ``sentence-transformers`` is not installed, or if
                loading the model fails (e.g. no network access and the model
                is not already cached locally).
        """

        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "sentence-transformers is required for SentenceTransformerEncoder. "
                "Install it in the active environment."
            ) from exc

        try:
            self._model = SentenceTransformer(self._model_id, device=self._device)
        except Exception as exc:  # noqa: BLE001 - surface a single actionable error
            raise RuntimeError(
                f"failed to load sentence-transformers model {self._model_id!r}: {exc}"
            ) from exc

    def encode(self, texts: Sequence[str]) -> Float32Matrix:
        """Encode texts into real sentence-transformer embedding vectors."""

        if not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence.")
        self.load()
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("sentence-transformers encoder must return a 2D matrix.")
        return np.ascontiguousarray(matrix, dtype=np.float32)

    @property
    def dimension(self) -> int:
        """Return the encoder's output embedding dimension.

        Loads the model if it has not been loaded yet.
        """

        self.load()
        return int(self._model.get_sentence_embedding_dimension())
