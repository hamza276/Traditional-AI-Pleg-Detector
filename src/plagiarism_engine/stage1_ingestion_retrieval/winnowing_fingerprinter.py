"""Localized Winnowing fingerprints for Stage 1."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping, Sequence

import mmh3

from plagiarism_engine.settings import Stage1Settings, default_settings

from .tokenizer_chunker import TokenSpan


@dataclass(frozen=True, slots=True)
class KGramFingerprint:
    """Localized Winnowing fingerprint.

    Attributes:
        document_id: Parent document identifier.
        hash_value: Deterministic unsigned hash of the selected k-gram.
        start_offset: Inclusive character start offset in normalized text.
        end_offset: Exclusive character end offset in normalized text.
        gram: Token k-gram represented as a single space joined string.
        idf_weight: IDF-style weight associated with the k-gram.
        token_start_index: Inclusive token index of the k-gram.
        token_end_index: Exclusive token index of the k-gram.
        granularity: Caller-supplied logical segmentation label.
    """

    document_id: str
    hash_value: int
    start_offset: int
    end_offset: int
    gram: str
    idf_weight: float
    token_start_index: int
    token_end_index: int
    granularity: str


@dataclass(frozen=True, slots=True)
class _KGram:
    gram: str
    start_offset: int
    end_offset: int
    token_start_index: int
    token_end_index: int
    idf_weight: float
    hash_value: int


class WinnowingFingerprinter:
    """Generate sparse localized fingerprints with the Winnowing algorithm.

    The fingerprinter consumes token spans emitted by ``UnicodeWordTokenizer``.
    It does not perform its own text normalization or tokenization.
    """

    def __init__(
        self,
        *,
        k: int,
        window_size: int,
        hash_seed: int | None = None,
        min_idf_weight: float | None = None,
        stop_kgrams: frozenset[str] = frozenset(),
        idf_weights: Mapping[str, float] | None = None,
        default_idf_weight: float | None = None,
        stage1_settings: Stage1Settings | None = None,
    ) -> None:
        """Create a Winnowing fingerprinter.

        Args:
            k: Number of tokens per k-gram.
            window_size: Number of k-gram hashes per Winnowing window.
            hash_seed: Fixed seed for deterministic k-gram hashing. Defaults
                to ``stage1_settings.winnowing_hash_seed`` when omitted.
            min_idf_weight: Suppress k-grams whose known IDF weight is below
                this threshold. Defaults to ``stage1_settings.min_idf_weight``
                when omitted.
            stop_kgrams: Explicit boilerplate k-grams to suppress.
            idf_weights: Optional corpus-level IDF weights.
            default_idf_weight: Weight assigned to k-grams absent from
                ``idf_weights``. Defaults to
                ``stage1_settings.default_idf_weight`` when omitted.
            stage1_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 1 group.

        Raises:
            TypeError: If parameters have invalid types.
            ValueError: If numeric parameters are invalid.
        """

        resolved_settings = stage1_settings or default_settings.stage1
        if hash_seed is None:
            hash_seed = resolved_settings.winnowing_hash_seed
        if min_idf_weight is None:
            min_idf_weight = resolved_settings.min_idf_weight
        if default_idf_weight is None:
            default_idf_weight = resolved_settings.default_idf_weight

        if not isinstance(k, int):
            raise TypeError("k must be an integer.")
        if not isinstance(window_size, int):
            raise TypeError("window_size must be an integer.")
        if not isinstance(hash_seed, int):
            raise TypeError("hash_seed must be an integer.")
        if not isinstance(min_idf_weight, (int, float)):
            raise TypeError("min_idf_weight must be numeric.")
        if not isinstance(default_idf_weight, (int, float)):
            raise TypeError("default_idf_weight must be numeric.")
        if not isinstance(stop_kgrams, frozenset):
            raise TypeError("stop_kgrams must be a frozenset of strings.")

        if k <= 0:
            raise ValueError("k must be greater than zero.")
        if window_size <= 0:
            raise ValueError("window_size must be greater than zero.")

        min_weight = float(min_idf_weight)
        default_weight = float(default_idf_weight)
        if not math.isfinite(min_weight):
            raise ValueError("min_idf_weight must be finite.")
        if not math.isfinite(default_weight):
            raise ValueError("default_idf_weight must be finite.")

        for gram in stop_kgrams:
            if not isinstance(gram, str):
                raise TypeError("stop_kgrams must contain only strings.")
            if gram == "":
                raise ValueError("stop_kgrams must not contain empty strings.")

        source_weights = idf_weights or {}
        if not isinstance(source_weights, Mapping):
            raise TypeError("idf_weights must be a mapping if provided.")

        weights: dict[str, float] = {}
        for gram, weight in source_weights.items():
            if not isinstance(gram, str) or gram == "":
                raise ValueError("idf_weights keys must be non-empty strings.")
            if not isinstance(weight, (int, float)):
                raise TypeError("idf_weights values must be numeric.")
            weight_float = float(weight)
            if not math.isfinite(weight_float):
                raise ValueError("idf_weights values must be finite.")
            weights[gram] = weight_float

        self._k = k
        self._window_size = window_size
        self._hash_seed = hash_seed
        self._min_idf_weight = min_weight
        self._default_idf_weight = default_weight
        self._stop_kgrams = stop_kgrams
        self._idf_weights: Mapping[str, float] = MappingProxyType(weights)

    @property
    def k(self) -> int:
        """Return the configured token k-gram length."""

        return self._k

    @property
    def window_size(self) -> int:
        """Return the configured Winnowing window size."""

        return self._window_size

    def generate_kgrams(self, tokens: Sequence[TokenSpan]) -> tuple[tuple[str, int, int], ...]:
        """Generate ordered token k-grams from token spans.

        Args:
            tokens: Ordered token spans from ``UnicodeWordTokenizer``.

        Returns:
            Tuples of ``(kgram, start_offset, end_offset)`` in source order.

        Raises:
            TypeError: If ``tokens`` is not a sequence of ``TokenSpan``.
            ValueError: If token ordering or offsets are invalid.
        """

        validated_tokens = self._validate_tokens(tokens)
        if len(validated_tokens) < self._k:
            return ()

        grams: list[tuple[str, int, int]] = []
        for start in range(0, len(validated_tokens) - self._k + 1):
            end = start + self._k
            window_tokens = validated_tokens[start:end]
            grams.append(
                (
                    " ".join(token.token for token in window_tokens),
                    window_tokens[0].start_offset,
                    window_tokens[-1].end_offset,
                )
            )
        return tuple(grams)

    def hash_kgram(self, kgram: str) -> int:
        """Return a deterministic unsigned 64-bit hash for a k-gram."""

        if not isinstance(kgram, str):
            raise TypeError("kgram must be a string.")
        if kgram == "":
            raise ValueError("kgram must not be empty.")
        return int(mmh3.hash64(kgram, seed=self._hash_seed, signed=False)[0])

    def idf_weight_for(self, kgram: str) -> float:
        """Return the configured IDF-style weight for a k-gram."""

        if not isinstance(kgram, str):
            raise TypeError("kgram must be a string.")
        if kgram == "":
            raise ValueError("kgram must not be empty.")
        return self._idf_weights.get(kgram, self._default_idf_weight)

    def should_suppress(self, kgram: str) -> bool:
        """Return true if a k-gram should be excluded before Winnowing."""

        if not isinstance(kgram, str):
            raise TypeError("kgram must be a string.")
        if kgram == "":
            raise ValueError("kgram must not be empty.")
        if kgram in self._stop_kgrams:
            return True
        if kgram in self._idf_weights and self._idf_weights[kgram] < self._min_idf_weight:
            return True
        return False

    def fingerprint(
        self,
        document_id: str,
        tokens: Sequence[TokenSpan],
        *,
        granularity: str = "paragraph",
    ) -> list[KGramFingerprint]:
        """Generate Winnowing fingerprints for tokenized normalized text.

        Args:
            document_id: Stable document identifier.
            tokens: Ordered token spans emitted by ``UnicodeWordTokenizer``.
            granularity: Logical segmentation label, such as ``sentence``,
                ``paragraph``, or ``document``. This method records the label
                but does not segment the token stream.

        Returns:
            Deterministically ordered fingerprints selected by Winnowing.

        Raises:
            TypeError: If inputs are invalid types.
            ValueError: If identifiers, granularity, token order, or offsets
                are invalid.
        """

        self._validate_document_id(document_id)
        if not isinstance(granularity, str):
            raise TypeError("granularity must be a string.")
        if not granularity.strip():
            raise ValueError("granularity must not be empty.")

        kgrams = self._build_kgram_records(tokens)
        if not kgrams:
            return []

        selected_indices = self._select_winnowing_indices(kgrams)
        fingerprints = [
            KGramFingerprint(
                document_id=document_id,
                hash_value=kgrams[index].hash_value,
                start_offset=kgrams[index].start_offset,
                end_offset=kgrams[index].end_offset,
                gram=kgrams[index].gram,
                idf_weight=kgrams[index].idf_weight,
                token_start_index=kgrams[index].token_start_index,
                token_end_index=kgrams[index].token_end_index,
                granularity=granularity,
            )
            for index in selected_indices
        ]
        fingerprints.sort(
            key=lambda item: (
                item.start_offset,
                item.end_offset,
                item.hash_value,
                item.gram,
            )
        )
        return fingerprints

    def _build_kgram_records(self, tokens: Sequence[TokenSpan]) -> tuple[_KGram, ...]:
        validated_tokens = self._validate_tokens(tokens)
        if len(validated_tokens) < self._k:
            return ()

        records: list[_KGram] = []
        for start in range(0, len(validated_tokens) - self._k + 1):
            end = start + self._k
            window_tokens = validated_tokens[start:end]
            gram = " ".join(token.token for token in window_tokens)
            if self.should_suppress(gram):
                continue
            records.append(
                _KGram(
                    gram=gram,
                    start_offset=window_tokens[0].start_offset,
                    end_offset=window_tokens[-1].end_offset,
                    token_start_index=window_tokens[0].token_index,
                    token_end_index=window_tokens[-1].token_index + 1,
                    idf_weight=self.idf_weight_for(gram),
                    hash_value=self.hash_kgram(gram),
                )
            )
        return tuple(records)

    def _select_winnowing_indices(self, kgrams: Sequence[_KGram]) -> tuple[int, ...]:
        if not kgrams:
            return ()

        selected: list[int] = []
        last_selected: int | None = None
        window_count = max(1, len(kgrams) - self._window_size + 1)

        for window_start in range(window_count):
            window_end = min(window_start + self._window_size, len(kgrams))
            window = kgrams[window_start:window_end]
            minimum_hash = min(item.hash_value for item in window)

            selected_index = window_start
            for relative_index, item in enumerate(window):
                if item.hash_value == minimum_hash:
                    selected_index = window_start + relative_index

            if selected_index != last_selected:
                selected.append(selected_index)
                last_selected = selected_index

        return tuple(selected)

    def _validate_tokens(self, tokens: Sequence[TokenSpan]) -> tuple[TokenSpan, ...]:
        if not isinstance(tokens, Sequence):
            raise TypeError("tokens must be a sequence of TokenSpan objects.")

        validated = tuple(tokens)
        previous_index = -1
        previous_end = -1

        for position, token in enumerate(validated):
            if not isinstance(token, TokenSpan):
                raise TypeError("tokens must contain only TokenSpan objects.")
            if token.token == "":
                raise ValueError("token text must not be empty.")
            if token.token_index != position:
                raise ValueError(
                    "token_index values must match token positions in the sequence."
                )
            if token.token_index <= previous_index:
                raise ValueError("token_index values must be strictly increasing.")
            if token.start_offset < 0 or token.end_offset <= token.start_offset:
                raise ValueError("token offsets must be non-negative and ordered.")
            if token.start_offset < previous_end:
                raise ValueError("token offsets must be non-overlapping.")
            previous_index = token.token_index
            previous_end = token.end_offset

        return validated

    @staticmethod
    def _validate_document_id(document_id: str) -> None:
        if not isinstance(document_id, str):
            raise TypeError("document_id must be a string.")
        if not document_id.strip():
            raise ValueError("document_id must not be empty.")
