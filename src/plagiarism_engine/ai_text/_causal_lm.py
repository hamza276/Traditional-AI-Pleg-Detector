"""Internal lazy-loaded Hugging Face causal-LM handle.

Shared by the real ``CausalLMPerplexityScorer`` and the real
``BinocularsZeroShotDetector`` so both real adapters share one loading and
next-token-distribution implementation instead of duplicating it. Not part
of the public ``ai_text`` interface -- callers should depend on the
``PerplexityScorer`` / ``ZeroShotDetector`` protocols instead.

Mirrors the lazy-load contract already used by
``stage4_semantic_search.sentence_transformer_encoder.SentenceTransformerEncoder``:
importing/constructing this class never loads weights or touches the
network; only the first call to :meth:`load` (or
:meth:`next_token_log_softmax`) does, and it is idempotent.
"""

from __future__ import annotations

from typing import Any


class CausalLMHandle:
    """Lazily-loaded (tokenizer, model) pair for one Hugging Face causal LM id."""

    def __init__(self, *, model_id: str, device: str) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string.")
        self._model_id = model_id
        self._device = device
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    @property
    def model_id(self) -> str:
        """Return the configured Hugging Face model identifier."""

        return self._model_id

    @property
    def device(self) -> str:
        """Return the configured torch device string."""

        return self._device

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying tokenizer/model has been loaded yet."""

        return self._model is not None

    def load(self) -> None:
        """Load the tokenizer and model if not already loaded.

        Raises:
            RuntimeError: If ``transformers`` is not installed, or loading
                fails (e.g. no network access and the model is not already
                cached locally).
        """

        if self._model is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "transformers is required for real ai_text causal-LM scoring. "
                "Install it in the active environment."
            ) from exc

        try:
            tokenizer = AutoTokenizer.from_pretrained(self._model_id)
            model = AutoModelForCausalLM.from_pretrained(self._model_id)
            model.to(self._device)
            model.eval()
        except Exception as exc:  # noqa: BLE001 - surface a single actionable error
            raise RuntimeError(
                f"failed to load causal LM {self._model_id!r}: {exc}"
            ) from exc
        self._tokenizer = tokenizer
        self._model = model

    def next_token_log_softmax(
        self,
        text: str,
        *,
        max_tokens: int,
    ) -> tuple[Any, Any]:
        """Return ``(target_ids, log_softmax)`` for predicting each next token.

        ``target_ids`` is a 1D tensor of the actual next-token ids (length
        ``seq_len - 1``); ``log_softmax`` is a ``[seq_len - 1, vocab_size]``
        tensor of the model's log-probabilities for predicting each of those
        positions. Both are ``None`` when the input tokenizes to fewer than
        two tokens (nothing to predict). Truncates to at most ``max_tokens``
        tokens before scoring, bounding CPU cost for arbitrarily long input.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not isinstance(max_tokens, int) or max_tokens <= 1:
            raise ValueError("max_tokens must be an integer greater than one.")
        self.load()
        import torch

        encoding = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_tokens,
        )
        input_ids = encoding["input_ids"].to(self._device)
        if input_ids.shape[1] < 2:
            return None, None
        with torch.no_grad():
            logits = self._model(input_ids).logits
        log_softmax = torch.log_softmax(logits[:, :-1, :], dim=-1)[0]
        target_ids = input_ids[0, 1:]
        return target_ids, log_softmax
