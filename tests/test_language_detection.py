"""Tests for cross-stage language detection at ingestion."""

from __future__ import annotations

from plagiarism_engine.language_detection import (
    LangidLanguageDetector,
    LanguageDetectionResult,
)
from plagiarism_engine.orchestration import PlagiarismCorpus


_ENGLISH_TEXT = (
    "The quick brown fox jumps over the lazy dog while the sun sets slowly "
    "behind the distant mountains this evening."
)
_SPANISH_TEXT = (
    "El zorro marron salta rapidamente sobre el perro perezoso mientras el sol "
    "se pone lentamente detras de las montanas distantes esta noche."
)


def test_langid_detects_english_text() -> None:
    detector = LangidLanguageDetector()

    result = detector.detect(_ENGLISH_TEXT)

    assert isinstance(result, LanguageDetectionResult)
    assert result.language_code == "en"


def test_langid_detects_non_english_text() -> None:
    detector = LangidLanguageDetector()

    result = detector.detect(_SPANISH_TEXT)

    assert result.language_code == "es"


def test_langid_tags_too_short_text_as_unknown() -> None:
    detector = LangidLanguageDetector(min_text_length=20)

    result = detector.detect("hi")

    assert result.language_code == "und"
    assert result.confidence == 0.0


def test_langid_unknown_language_code_is_configurable() -> None:
    detector = LangidLanguageDetector(unknown_language_code="xx", min_text_length=20)

    result = detector.detect("hi")

    assert result.language_code == "xx"


def test_plagiarism_corpus_attaches_detected_language_at_ingestion() -> None:
    corpus = PlagiarismCorpus()

    english_doc = corpus.ingest_document("doc-en", _ENGLISH_TEXT)
    spanish_doc = corpus.ingest_document("doc-es", _SPANISH_TEXT)

    assert english_doc.language_code == "en"
    assert spanish_doc.language_code == "es"


def test_plagiarism_corpus_language_detector_is_injectable() -> None:
    class _StubDetector:
        def detect(self, text: str) -> LanguageDetectionResult:
            return LanguageDetectionResult(language_code="zz", confidence=1.0)

    corpus = PlagiarismCorpus(language_detector=_StubDetector())

    document = corpus.ingest_document("doc-1", _ENGLISH_TEXT)

    assert document.language_code == "zz"
