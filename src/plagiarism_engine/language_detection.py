"""Cross-stage language detection performed once at document ingestion.

This is intentionally its own top-level module rather than living inside a
single stage package: the detected language is attached to a document at
ingestion time (see ``orchestration.plagiarism_pipeline.PlagiarismCorpus``)
and then consumed by Stage 4 (semantic search language-pair calibration) and,
in a future phase, Stage 5 (stylometry). It does not belong to, and does not
alter, any Stage 1-3 detection algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, runtime_checkable

from plagiarism_engine.settings import LanguageDetectionSettings, default_settings


@dataclass(frozen=True, slots=True)
class LanguageDetectionResult:
    """Detected language for one document or text span.

    Attributes:
        language_code: Detected ISO 639-1-style language code (or the
            configured unknown-language fallback code).
        confidence: Raw backend confidence score. Higher means more
            confident, but the scale is backend-specific and not guaranteed
            to be bounded to ``[0, 1]``.
    """

    language_code: str
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.language_code, str) or not self.language_code.strip():
            raise ValueError("language_code must be a non-empty string.")
        if not isinstance(self.confidence, (int, float)) or not math.isfinite(
            float(self.confidence)
        ):
            raise ValueError("confidence must be finite.")


@runtime_checkable
class LanguageDetector(Protocol):
    """Mockable language-detection boundary."""

    def detect(self, text: str) -> LanguageDetectionResult:
        """Return the detected language for ``text``."""


class LangidLanguageDetector:
    """Offline language detector backed by ``langid.py``.

    ``langid`` bundles its trained classifier model inside the package itself
    (no weights are downloaded at runtime), so this detector works fully
    offline and needs no network access, including in CI.
    """

    def __init__(
        self,
        *,
        unknown_language_code: str | None = None,
        min_text_length: int | None = None,
        language_settings: LanguageDetectionSettings | None = None,
    ) -> None:
        """Create a langid-backed language detector.

        Args:
            unknown_language_code: Code returned when the input is too short
                to reliably classify. Defaults to
                ``language_settings.unknown_language_code``.
            min_text_length: Inputs whose stripped length is below this
                threshold are tagged ``unknown_language_code`` instead of
                trusting an unreliable detection on too little text. Defaults
                to ``language_settings.min_text_length``.
            language_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                language-detection group.
        """

        resolved_settings = language_settings or default_settings.language
        if unknown_language_code is None:
            unknown_language_code = resolved_settings.unknown_language_code
        if min_text_length is None:
            min_text_length = resolved_settings.min_text_length

        if not isinstance(unknown_language_code, str) or not unknown_language_code.strip():
            raise ValueError("unknown_language_code must be a non-empty string.")
        if not isinstance(min_text_length, int):
            raise TypeError("min_text_length must be an integer.")
        if min_text_length < 0:
            raise ValueError("min_text_length must be non-negative.")

        self._unknown_language_code = unknown_language_code
        self._min_text_length = min_text_length

    @property
    def unknown_language_code(self) -> str:
        """Return the fallback code used for too-short input."""

        return self._unknown_language_code

    def detect(self, text: str) -> LanguageDetectionResult:
        """Detect the dominant language of ``text``.

        Raises:
            TypeError: If ``text`` is not a string.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if len(text.strip()) < self._min_text_length:
            return LanguageDetectionResult(
                language_code=self._unknown_language_code,
                confidence=0.0,
            )

        import langid as _langid

        language_code, score = _langid.classify(text)
        return LanguageDetectionResult(
            language_code=str(language_code),
            confidence=float(score),
        )
