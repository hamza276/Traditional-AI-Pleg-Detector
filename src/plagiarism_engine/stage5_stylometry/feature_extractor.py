"""Deterministic stylometric feature extraction for Stage 5."""

from __future__ import annotations

from collections import Counter
import math
from typing import Mapping, Sequence

import numpy as np
import regex

from .exceptions import FeatureExtractionError
from .models import (
    FeatureGroup,
    FeatureSchema,
    LengthNormalizationMode,
    StyleDomain,
    StyleWindow,
    StylometricVector,
    StylometryConfig,
)
from .protocols import POSTagProvider


class StylometricFeatureExtractor:
    """Compute schema-stable stylometric vectors from style windows."""

    _SENTENCE_BOUNDARY_PATTERN = r"[,\.!?]+"
    _PUNCTUATION_CHARS = ",;:?!()[]{}\"'“”‘’"
    _EN_FUNCTION_WORDS = frozenset(
        {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "been",
            "but",
            "by",
            "for",
            "from",
            "had",
            "has",
            "have",
            "he",
            "her",
            "his",
            "i",
            "if",
            "in",
            "is",
            "it",
            "its",
            "not",
            "of",
            "on",
            "or",
            "our",
            "she",
            "that",
            "the",
            "their",
            "this",
            "to",
            "was",
            "we",
            "were",
            "which",
            "with",
            "you",
        }
    )
    _UR_FUNCTION_WORDS = frozenset(
        {
            "اور",
            "کا",
            "کی",
            "کے",
            "ہے",
            "ہیں",
            "تھا",
            "تھی",
            "میں",
            "سے",
            "کو",
            "پر",
            "یہ",
            "وہ",
            "نہیں",
        }
    )

    def __init__(
        self,
        *,
        config: StylometryConfig,
        feature_schema: FeatureSchema | None = None,
        pos_tag_provider: POSTagProvider | None = None,
    ) -> None:
        """Create the feature extractor."""

        if not isinstance(config, StylometryConfig):
            raise TypeError("config must be a StylometryConfig.")
        if feature_schema is not None and not isinstance(feature_schema, FeatureSchema):
            raise TypeError("feature_schema must be a FeatureSchema or None.")
        if pos_tag_provider is not None and not isinstance(pos_tag_provider, POSTagProvider):
            raise TypeError("pos_tag_provider must implement POSTagProvider.")
        self._config = config
        self._feature_schema = feature_schema or self.default_feature_schema(config=config)
        self._pos_tag_provider = pos_tag_provider

    @property
    def config(self) -> StylometryConfig:
        """Return immutable extractor configuration."""

        return self._config

    @property
    def feature_schema(self) -> FeatureSchema:
        """Return the stable feature schema used by this extractor."""

        return self._feature_schema

    @classmethod
    def default_feature_schema(cls, *, config: StylometryConfig | None = None) -> FeatureSchema:
        """Build the default deterministic Stage 5 feature schema."""

        enabled = (
            config.enabled_feature_groups
            if config is not None
            else (
                FeatureGroup.LEXICAL,
                FeatureGroup.STRUCTURAL,
                FeatureGroup.PUNCTUATION,
                FeatureGroup.FUNCTION_WORD,
                FeatureGroup.POS_NGRAM,
            )
        )
        features_by_group: tuple[tuple[FeatureGroup, tuple[str, ...]], ...] = (
            (
                FeatureGroup.LEXICAL,
                (
                    "raw_ttr",
                    "root_ttr",
                    "corrected_ttr",
                    "herdan_c",
                    "hapax_ratio",
                    "dis_legomena_ratio",
                    "mean_word_length",
                    "word_length_std",
                    "mattr",
                    "msttr",
                ),
            ),
            (
                FeatureGroup.STRUCTURAL,
                (
                    "average_sentence_length",
                    "sentence_length_std",
                    "paragraph_length_mean",
                    "stopword_ratio",
                    "numeric_token_ratio",
                    "uppercase_token_ratio",
                ),
            ),
            (
                FeatureGroup.PUNCTUATION,
                (
                    "comma_rate",
                    "semicolon_rate",
                    "colon_rate",
                    "question_mark_rate",
                    "exclamation_mark_rate",
                    "parenthesis_rate",
                    "quote_rate",
                    "punctuation_entropy",
                ),
            ),
            (
                FeatureGroup.FUNCTION_WORD,
                (
                    "function_word_rate",
                    "function_word_the_rate",
                    "function_word_of_rate",
                    "function_word_and_rate",
                    "function_word_to_rate",
                    "function_word_in_rate",
                    "function_word_that_rate",
                    "function_word_is_rate",
                    "function_word_was_rate",
                    "function_word_for_rate",
                ),
            ),
            (
                FeatureGroup.POS_NGRAM,
                (
                    "pos_bigram_entropy",
                    "pos_trigram_entropy",
                    "pos_unique_bigram_ratio",
                    "pos_unique_trigram_ratio",
                ),
            ),
        )

        names: list[str] = []
        groups: list[FeatureGroup] = []
        for group, feature_names in features_by_group:
            if group not in enabled:
                continue
            for feature_name in feature_names:
                names.append(feature_name)
                groups.append(group)
        return FeatureSchema(
            schema_id="stage5.default_stylometry.v1",
            feature_names=tuple(names),
            feature_groups=tuple(groups),
            version="1.0.0",
        )

    def extract_window_vector(self, *, window: StyleWindow) -> StylometricVector:
        """Extract a stylometric vector from one ``StyleWindow``."""

        if not isinstance(window, StyleWindow):
            raise TypeError("window must be a StyleWindow.")
        try:
            feature_map: dict[str, float] = {}
            valid_names: set[str] = set()

            if FeatureGroup.LEXICAL in self._config.enabled_feature_groups:
                lexical = self.lexical_features(
                    tokens=window.tokens,
                    normalization_mode=self._config.length_normalization_mode,
                )
                feature_map.update(lexical)
                valid_names.update(self._valid_feature_names_for_window(lexical, window))

            if FeatureGroup.STRUCTURAL in self._config.enabled_feature_groups:
                structural = self.structural_features(text=window.text, tokens=window.tokens)
                feature_map.update(structural)
                valid_names.update(self._valid_feature_names_for_window(structural, window))

            if FeatureGroup.PUNCTUATION in self._config.enabled_feature_groups:
                punctuation = self.punctuation_features(text=window.text, tokens=window.tokens)
                feature_map.update(punctuation)
                valid_names.update(punctuation)

            if FeatureGroup.FUNCTION_WORD in self._config.enabled_feature_groups:
                function_words = self.function_word_features(
                    tokens=window.tokens,
                    language=window.language,
                )
                feature_map.update(function_words)
                if self._function_words_for_language(window.language):
                    valid_names.update(function_words)

            if FeatureGroup.POS_NGRAM in self._config.enabled_feature_groups:
                pos_tags = self._pos_tags_for_window(window)
                pos_features = self.pos_ngram_features(
                    window=StyleWindow(
                        window_id=window.window_id,
                        document_id=window.document_id,
                        token_start=window.token_start,
                        token_end=window.token_end,
                        char_start=window.char_start,
                        char_end=window.char_end,
                        tokens=window.tokens,
                        text=window.text,
                        domain=window.domain,
                        language=window.language,
                        pos_tags=pos_tags,
                        metadata=window.metadata,
                    ),
                )
                feature_map.update(pos_features)
                if pos_tags is not None:
                    valid_names.update(pos_features)

            sentence_count = self._sentence_count(window.text)
            confidence = self.feature_confidence(
                window=window,
                feature_values=feature_map,
                valid_feature_count=len(
                    [name for name in valid_names if name in self._feature_schema.feature_names]
                ),
            )
            return self.build_vector_from_feature_map(
                vector_id=window.window_id.replace(":style_window:", ":style_vector:"),
                document_id=window.document_id,
                feature_map=feature_map,
                valid_feature_names=tuple(sorted(valid_names)),
                token_count=len(window.tokens),
                sentence_count=sentence_count,
                character_count=len(window.text),
                domain=window.domain,
                language=window.language,
                feature_confidence=confidence,
            )
        except Exception as exc:
            if isinstance(exc, (TypeError, ValueError, FeatureExtractionError)):
                raise
            raise FeatureExtractionError(
                f"feature extraction failed for window {window.window_id!r}: {exc}"
            ) from exc

    def extract_window_vectors(
        self,
        *,
        windows: Sequence[StyleWindow],
    ) -> tuple[StylometricVector, ...]:
        """Extract stylometric vectors for multiple windows preserving order."""

        if not isinstance(windows, Sequence):
            raise TypeError("windows must be a sequence.")
        return tuple(self.extract_window_vector(window=window) for window in windows)

    def lexical_features(
        self,
        *,
        tokens: Sequence[str],
        normalization_mode: LengthNormalizationMode,
    ) -> Mapping[str, float]:
        """Compute lexical richness features."""

        self._validate_tokens(tokens)
        if not isinstance(normalization_mode, LengthNormalizationMode):
            normalization_mode = LengthNormalizationMode(normalization_mode)
        count = len(tokens)
        if count == 0:
            return self._zero_features(
                (
                    "raw_ttr",
                    "root_ttr",
                    "corrected_ttr",
                    "herdan_c",
                    "hapax_ratio",
                    "dis_legomena_ratio",
                    "mean_word_length",
                    "word_length_std",
                    "mattr",
                    "msttr",
                )
            )

        normalized_tokens = tuple(token.casefold() for token in tokens)
        frequencies = Counter(normalized_tokens)
        unique = len(frequencies)
        lengths = np.asarray([len(token) for token in tokens], dtype=np.float32)
        raw_ttr = unique / count
        herdan_c = 0.0 if count <= 1 or unique <= 1 else math.log(unique) / math.log(count)
        return {
            "raw_ttr": float(raw_ttr),
            "root_ttr": float(unique / math.sqrt(count)),
            "corrected_ttr": float(unique / math.sqrt(2.0 * count)),
            "herdan_c": float(herdan_c),
            "hapax_ratio": float(sum(1 for value in frequencies.values() if value == 1) / count),
            "dis_legomena_ratio": float(
                sum(1 for value in frequencies.values() if value == 2) / count
            ),
            "mean_word_length": float(np.mean(lengths)),
            "word_length_std": float(np.std(lengths)),
            "mattr": self._mattr(normalized_tokens),
            "msttr": self._msttr(normalized_tokens),
        }

    def structural_features(
        self,
        *,
        text: str,
        tokens: Sequence[str],
    ) -> Mapping[str, float]:
        """Compute structural prose features."""

        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        self._validate_tokens(tokens)
        count = len(tokens)
        sentence_lengths = self._sentence_lengths(text, tokens)
        paragraph_lengths = self._paragraph_lengths(text)
        stopwords = self._function_words_for_language("en")
        lowered = [token.casefold() for token in tokens]
        lengths = np.asarray([len(token) for token in tokens], dtype=np.float32)
        return {
            "mean_word_length": float(np.mean(lengths)) if count else 0.0,
            "average_sentence_length": float(np.mean(sentence_lengths)) if sentence_lengths else 0.0,
            "sentence_length_std": float(np.std(sentence_lengths)) if sentence_lengths else 0.0,
            "paragraph_length_mean": float(np.mean(paragraph_lengths)) if paragraph_lengths else 0.0,
            "stopword_ratio": self._safe_ratio(
                sum(1 for token in lowered if token in stopwords),
                count,
            ),
            "numeric_token_ratio": self._safe_ratio(
                sum(1 for token in tokens if token.replace(".", "", 1).isdigit()),
                count,
            ),
            "uppercase_token_ratio": self._safe_ratio(
                sum(1 for token in tokens if token.isupper() and any(ch.isalpha() for ch in token)),
                count,
            ),
        }

    def punctuation_features(
        self,
        *,
        text: str,
        tokens: Sequence[str],
    ) -> Mapping[str, float]:
        """Compute punctuation frequency and distribution features."""

        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        self._validate_tokens(tokens)
        denominator = max(1, len(tokens))
        punctuation_counts = Counter(ch for ch in text if ch in self._PUNCTUATION_CHARS)
        total_punctuation = sum(punctuation_counts.values())
        return {
            "comma_rate": text.count(",") / denominator,
            "semicolon_rate": text.count(";") / denominator,
            "colon_rate": text.count(":") / denominator,
            "question_mark_rate": (text.count("?") + text.count("؟")) / denominator,
            "exclamation_mark_rate": text.count("!") / denominator,
            "parenthesis_rate": sum(text.count(ch) for ch in "()[]{}") / denominator,
            "quote_rate": sum(text.count(ch) for ch in "\"'“”‘’") / denominator,
            "punctuation_entropy": self._entropy(tuple(punctuation_counts.values()))
            if total_punctuation
            else 0.0,
        }

    def function_word_features(
        self,
        *,
        tokens: Sequence[str],
        language: str | None,
    ) -> Mapping[str, float]:
        """Compute language-aware function-word frequency features."""

        self._validate_tokens(tokens)
        count = len(tokens)
        lowered = tuple(token.casefold() for token in tokens)
        function_words = self._function_words_for_language(language)
        feature = {
            "function_word_rate": self._safe_ratio(
                sum(1 for token in lowered if token in function_words),
                count,
            )
            if function_words
            else 0.0
        }
        for word in ("the", "of", "and", "to", "in", "that", "is", "was", "for"):
            feature[f"function_word_{word}_rate"] = self._safe_ratio(
                sum(1 for token in lowered if token == word),
                count,
            )
        return feature

    def pos_ngram_features(
        self,
        *,
        window: StyleWindow,
        n_values: Sequence[int] = (2, 3),
    ) -> Mapping[str, float]:
        """Compute POS-tag n-gram aggregate features."""

        if not isinstance(window, StyleWindow):
            raise TypeError("window must be a StyleWindow.")
        if not isinstance(n_values, Sequence):
            raise TypeError("n_values must be a sequence.")
        pos_tags = window.pos_tags
        if pos_tags is None:
            return {
                "pos_bigram_entropy": 0.0,
                "pos_trigram_entropy": 0.0,
                "pos_unique_bigram_ratio": 0.0,
                "pos_unique_trigram_ratio": 0.0,
            }

        result: dict[str, float] = {}
        for n in n_values:
            if not isinstance(n, int) or n <= 0:
                raise ValueError("n_values must contain positive integers.")
            ngrams = tuple(zip(*(pos_tags[i:] for i in range(n)))) if len(pos_tags) >= n else ()
            counts = Counter(ngrams)
            key = "bigram" if n == 2 else "trigram" if n == 3 else f"{n}gram"
            result[f"pos_{key}_entropy"] = self._entropy(tuple(counts.values()))
            result[f"pos_unique_{key}_ratio"] = self._safe_ratio(len(counts), len(ngrams))
        return result

    def feature_confidence(
        self,
        *,
        window: StyleWindow,
        feature_values: Mapping[str, float],
        valid_feature_count: int,
    ) -> float:
        """Estimate confidence in the extracted vector."""

        if not isinstance(window, StyleWindow):
            raise TypeError("window must be a StyleWindow.")
        if not isinstance(feature_values, Mapping):
            raise TypeError("feature_values must be a mapping.")
        if not isinstance(valid_feature_count, int) or valid_feature_count < 0:
            raise ValueError("valid_feature_count must be a non-negative integer.")
        schema_count = len(self._feature_schema)
        valid_ratio = self._safe_ratio(valid_feature_count, schema_count)
        length_ratio = min(1.0, len(window.tokens) / self._config.target_window_tokens)
        domain_factor = 1.0 if window.domain in self._config.include_domains else 0.25
        confidence = valid_ratio * (0.35 + 0.65 * length_ratio) * domain_factor
        return float(min(1.0, max(0.0, confidence)))

    def build_vector_from_feature_map(
        self,
        *,
        vector_id: str,
        document_id: str,
        feature_map: Mapping[str, float],
        valid_feature_names: Sequence[str],
        token_count: int,
        sentence_count: int,
        character_count: int,
        domain: StyleDomain,
        language: str | None,
        feature_confidence: float,
    ) -> StylometricVector:
        """Convert named feature values into a schema-ordered vector."""

        if not isinstance(feature_map, Mapping):
            raise TypeError("feature_map must be a mapping.")
        valid_set = set(valid_feature_names)
        values = np.zeros((len(self._feature_schema),), dtype=np.float32)
        valid_mask = np.zeros((len(self._feature_schema),), dtype=np.bool_)
        for index, name in enumerate(self._feature_schema.feature_names):
            if name not in feature_map:
                continue
            value = float(feature_map[name])
            if not math.isfinite(value):
                continue
            values[index] = np.float32(value)
            valid_mask[index] = name in valid_set
        return StylometricVector(
            vector_id=vector_id,
            document_id=document_id,
            schema=self._feature_schema,
            values=values,
            valid_mask=valid_mask,
            token_count=token_count,
            sentence_count=sentence_count,
            character_count=character_count,
            domain=domain,
            language=language,
            feature_confidence=feature_confidence,
            length_normalization_mode=self._config.length_normalization_mode,
            metadata={"valid_feature_count": int(np.sum(valid_mask))},
        )

    def _valid_feature_names_for_window(
        self,
        feature_values: Mapping[str, float],
        window: StyleWindow,
    ) -> set[str]:
        """Return valid feature names after short-window masking."""

        length_sensitive = {
            "raw_ttr",
            "root_ttr",
            "corrected_ttr",
            "herdan_c",
            "hapax_ratio",
            "dis_legomena_ratio",
            "mattr",
            "msttr",
            "average_sentence_length",
            "sentence_length_std",
            "paragraph_length_mean",
        }
        if len(window.tokens) >= self._config.min_window_tokens:
            return set(feature_values)
        return {
            name
            for name in feature_values
            if name not in length_sensitive
        }

    def _pos_tags_for_window(self, window: StyleWindow) -> tuple[str, ...] | None:
        if window.pos_tags is not None:
            return window.pos_tags
        if self._pos_tag_provider is None:
            return None
        tags = self._pos_tag_provider.get_pos_tags(window=window)
        if tags is None:
            return None
        if len(tags) != len(window.tokens):
            return None
        return tuple(tags)

    def _function_words_for_language(self, language: str | None) -> frozenset[str]:
        normalized = (language or "en").casefold()
        if normalized.startswith("en"):
            return self._EN_FUNCTION_WORDS
        if normalized.startswith("ur"):
            return self._UR_FUNCTION_WORDS
        return frozenset()

    def _mattr(self, tokens: Sequence[str], subwindow_size: int = 50) -> float:
        if not tokens:
            return 0.0
        if len(tokens) < subwindow_size:
            return len(set(tokens)) / len(tokens)
        scores = []
        for start in range(0, len(tokens) - subwindow_size + 1):
            segment = tokens[start : start + subwindow_size]
            scores.append(len(set(segment)) / subwindow_size)
        return float(sum(scores) / len(scores)) if scores else 0.0

    def _msttr(self, tokens: Sequence[str], segment_size: int = 50) -> float:
        if not tokens:
            return 0.0
        scores = []
        for start in range(0, len(tokens), segment_size):
            segment = tokens[start : start + segment_size]
            if len(segment) < segment_size:
                continue
            scores.append(len(set(segment)) / segment_size)
        return float(sum(scores) / len(scores)) if scores else 0.0

    @classmethod
    def _sentence_lengths(cls, text: str, tokens: Sequence[str]) -> tuple[int, ...]:
        if not tokens:
            return ()
        parts = [part for part in regex.split(cls._SENTENCE_BOUNDARY_PATTERN, text) if part.strip()]
        if not parts:
            return (len(tokens),)
        approx = max(1, round(len(tokens) / len(parts)))
        lengths = [approx] * len(parts)
        delta = len(tokens) - sum(lengths)
        for index in range(abs(delta)):
            target = index % len(lengths)
            lengths[target] += 1 if delta > 0 else -1
        return tuple(max(1, length) for length in lengths if length > 0)

    @staticmethod
    def _paragraph_lengths(text: str) -> tuple[int, ...]:
        paragraphs = [paragraph for paragraph in text.split("\n\n") if paragraph.strip()]
        return tuple(len(paragraph.split()) for paragraph in paragraphs)

    @classmethod
    def _sentence_count(cls, text: str) -> int:
        if not text.strip():
            return 0
        return max(
            1,
            len(
                [
                    part
                    for part in regex.split(
                        cls._SENTENCE_BOUNDARY_PATTERN,
                        text,
                    )
                    if part.strip()
                ]
            ),
        )

    @staticmethod
    def _entropy(counts: Sequence[int]) -> float:
        total = sum(counts)
        if total <= 0:
            return 0.0
        entropy = 0.0
        for count in counts:
            if count <= 0:
                continue
            probability = count / total
            entropy -= probability * math.log2(probability)
        return float(entropy)

    @staticmethod
    def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
        return 0.0 if denominator == 0 else float(numerator) / float(denominator)

    @staticmethod
    def _zero_features(names: Sequence[str]) -> Mapping[str, float]:
        return {name: 0.0 for name in names}

    @staticmethod
    def _validate_tokens(tokens: Sequence[str]) -> None:
        if not isinstance(tokens, Sequence):
            raise TypeError("tokens must be a sequence.")
        if any(not isinstance(token, str) or token == "" for token in tokens):
            raise ValueError("tokens must contain only non-empty strings.")
