"""Language-pair calibration and thresholding for semantic vector matches."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from plagiarism_engine.settings import Stage4Settings, default_settings

from .local_vector_index import VectorSearchResult


CalibrationSpec = Mapping[str, float] | tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class LanguagePairCalibration:
    """Calibration parameters for a directed language pair.

    The calibrated score is computed exactly as:
    ``(raw_similarity * scale) + bias``.
    """

    query_language: str
    candidate_language: str
    scale: float = 1.0
    bias: float = 0.0
    threshold: float = 0.70

    def __post_init__(self) -> None:
        for name in ("query_language", "candidate_language"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        for name in ("scale", "bias", "threshold"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        if self.scale < 0.0:
            raise ValueError("scale must be non-negative.")


@dataclass(frozen=True, slots=True)
class CalibratedVectorMatch:
    """A raw vector match after language-pair score calibration."""

    query_index: int
    candidate_index: int
    raw_similarity: float
    calibrated_similarity: float
    query_language: str
    candidate_language: str
    threshold: float

    def __post_init__(self) -> None:
        if self.query_index < 0 or self.candidate_index < 0:
            raise ValueError("query_index and candidate_index must be non-negative.")
        for name in ("raw_similarity", "calibrated_similarity", "threshold"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")


class LanguagePairThresholdPolicy:
    """Apply directed language-pair calibration and thresholds."""

    def __init__(
        self,
        *,
        language_matrix: Mapping[
            tuple[str, str],
            LanguagePairCalibration | CalibrationSpec,
        ]
        | None = None,
        default_scale: float | None = None,
        default_bias: float | None = None,
        default_threshold: float | None = None,
        unknown_language_code: str | None = None,
        clamp_scores: bool | None = None,
        stage4_settings: Stage4Settings | None = None,
    ) -> None:
        """Create a language-pair threshold policy.

        Args:
            language_matrix: Mapping keyed by ``(query_language,
                candidate_language)``. Values may be
                :class:`LanguagePairCalibration`, a mapping with ``scale``,
                ``bias``, and ``threshold``, or a 3-tuple
                ``(scale, bias, threshold)``.
            default_scale: Scale used for missing language pairs.
            default_bias: Bias used for missing language pairs.
            default_threshold: Threshold used for missing language pairs.
            unknown_language_code: Replacement for ``None`` language values.
            clamp_scores: Clamp calibrated scores into ``[0.0, 1.0]``.
            stage4_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 4 group. Every argument above (except
                ``language_matrix``) defaults to the matching
                ``calibration_*`` attribute on this settings group when
                omitted.
        """

        resolved_settings = stage4_settings or default_settings.stage4
        if default_scale is None:
            default_scale = resolved_settings.calibration_default_scale
        if default_bias is None:
            default_bias = resolved_settings.calibration_default_bias
        if default_threshold is None:
            default_threshold = resolved_settings.calibration_default_threshold
        if unknown_language_code is None:
            unknown_language_code = resolved_settings.calibration_unknown_language_code
        if clamp_scores is None:
            clamp_scores = resolved_settings.calibration_clamp_scores

        for name, value in {
            "default_scale": default_scale,
            "default_bias": default_bias,
            "default_threshold": default_threshold,
        }.items():
            if not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        if not isinstance(unknown_language_code, str) or not unknown_language_code.strip():
            raise ValueError("unknown_language_code must be a non-empty string.")
        if not isinstance(clamp_scores, bool):
            raise TypeError("clamp_scores must be a boolean.")

        self._default = LanguagePairCalibration(
            query_language=unknown_language_code,
            candidate_language=unknown_language_code,
            scale=float(default_scale),
            bias=float(default_bias),
            threshold=float(default_threshold),
        )
        self._unknown_language_code = unknown_language_code
        self._clamp_scores = clamp_scores
        self._matrix = self._parse_matrix(language_matrix or {})

    def calibrate(
        self,
        raw_similarity: float,
        *,
        query_language: str | None,
        candidate_language: str | None,
    ) -> tuple[float, float, str, str]:
        """Return calibrated score, threshold, and normalized language pair."""

        if not isinstance(raw_similarity, (int, float)):
            raise TypeError("raw_similarity must be numeric.")
        raw = float(raw_similarity)
        if not math.isfinite(raw):
            raise ValueError("raw_similarity must be finite.")

        query = self._normalize_language(query_language)
        candidate = self._normalize_language(candidate_language)
        calibration = self._matrix.get((query, candidate), self._default)
        calibrated = (raw * calibration.scale) + calibration.bias
        if self._clamp_scores:
            calibrated = min(1.0, max(0.0, calibrated))
        return calibrated, calibration.threshold, query, candidate

    def filter_matches(
        self,
        raw_matches: Sequence[VectorSearchResult],
        *,
        query_languages: Sequence[str | None],
        candidate_languages: Sequence[str | None],
        top_k: int,
    ) -> tuple[CalibratedVectorMatch, ...]:
        """Apply calibration, thresholding, and deterministic per-query top-k."""

        if not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not isinstance(raw_matches, Sequence):
            raise TypeError("raw_matches must be a sequence.")

        grouped: list[list[CalibratedVectorMatch]] = [
            [] for _ in range(len(query_languages))
        ]
        for match in raw_matches:
            if not isinstance(match, VectorSearchResult):
                raise TypeError("raw_matches must contain VectorSearchResult objects.")
            if match.query_index >= len(query_languages):
                raise ValueError("match query_index exceeds query_languages length.")
            if match.candidate_index >= len(candidate_languages):
                raise ValueError("match candidate_index exceeds candidate_languages length.")
            calibrated, threshold, query_lang, candidate_lang = self.calibrate(
                match.raw_similarity,
                query_language=query_languages[match.query_index],
                candidate_language=candidate_languages[match.candidate_index],
            )
            if calibrated < threshold:
                continue
            grouped[match.query_index].append(
                CalibratedVectorMatch(
                    query_index=match.query_index,
                    candidate_index=match.candidate_index,
                    raw_similarity=match.raw_similarity,
                    calibrated_similarity=calibrated,
                    query_language=query_lang,
                    candidate_language=candidate_lang,
                    threshold=threshold,
                )
            )

        results: list[CalibratedVectorMatch] = []
        for query_index, matches in enumerate(grouped):
            ordered = sorted(
                matches,
                key=lambda item: (
                    -item.calibrated_similarity,
                    -item.raw_similarity,
                    item.candidate_index,
                    query_index,
                ),
            )
            results.extend(ordered[:top_k])
        return tuple(results)

    def _parse_matrix(
        self,
        language_matrix: Mapping[
            tuple[str, str],
            LanguagePairCalibration | CalibrationSpec,
        ],
    ) -> dict[tuple[str, str], LanguagePairCalibration]:
        if not isinstance(language_matrix, Mapping):
            raise TypeError("language_matrix must be a mapping.")

        parsed_entries: list[
            tuple[tuple[str, str], LanguagePairCalibration | CalibrationSpec]
        ] = []
        for pair, spec in language_matrix.items():
            normalized_pair = self._parse_pair(pair)
            parsed_entries.append((normalized_pair, spec))

        matrix: dict[tuple[str, str], LanguagePairCalibration] = {}
        for (query, candidate), spec in sorted(parsed_entries, key=lambda item: item[0]):
            matrix[(query, candidate)] = self._parse_spec(query, candidate, spec)
        return matrix

    def _parse_pair(self, pair: object) -> tuple[str, str]:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("language_matrix keys must be (query_language, candidate_language).")
        return (
            self._normalize_language(pair[0]),
            self._normalize_language(pair[1]),
        )

    def _parse_spec(
        self,
        query: str,
        candidate: str,
        spec: LanguagePairCalibration | CalibrationSpec,
    ) -> LanguagePairCalibration:
        if isinstance(spec, LanguagePairCalibration):
            return LanguagePairCalibration(
                query_language=query,
                candidate_language=candidate,
                scale=float(spec.scale),
                bias=float(spec.bias),
                threshold=float(spec.threshold),
            )
        if isinstance(spec, Mapping):
            scale = float(spec.get("scale", self._default.scale))
            bias = float(spec.get("bias", self._default.bias))
            threshold = float(spec.get("threshold", self._default.threshold))
            return LanguagePairCalibration(
                query_language=query,
                candidate_language=candidate,
                scale=scale,
                bias=bias,
                threshold=threshold,
            )
        if isinstance(spec, tuple) and len(spec) == 3:
            scale, bias, threshold = spec
            return LanguagePairCalibration(
                query_language=query,
                candidate_language=candidate,
                scale=float(scale),
                bias=float(bias),
                threshold=float(threshold),
            )
        raise TypeError(
            "language_matrix values must be LanguagePairCalibration, mapping, "
            "or (scale, bias, threshold) tuple."
        )

    def _normalize_language(self, language_code: object) -> str:
        if language_code is None:
            return self._unknown_language_code
        if not isinstance(language_code, str) or not language_code.strip():
            raise ValueError("language codes must be non-empty strings or None.")
        return language_code.strip().casefold()
