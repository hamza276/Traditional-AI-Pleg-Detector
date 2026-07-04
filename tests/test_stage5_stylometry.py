"""Stage 5 stylometry contract tests."""

from __future__ import annotations

from plagiarism_engine.stage5_stylometry.anomaly_detector import StyleAnomalyDetector
from plagiarism_engine.stage5_stylometry.domain_filter import StyleDomainFilter
from plagiarism_engine.stage5_stylometry.feature_extractor import StylometricFeatureExtractor
from plagiarism_engine.stage5_stylometry.models import (
    AnomalySeverity,
    StyleDomain,
    StyleSpan,
    StyleWindow,
    StylometryConfig,
)
from plagiarism_engine.stage5_stylometry.orchestrator import StylometryOrchestrator


def test_feature_schema_stability_contains_core_features() -> None:
    schema = StylometricFeatureExtractor.default_feature_schema(config=StylometryConfig())

    assert schema.schema_id == "stage5.default_stylometry.v1"
    assert "raw_ttr" in schema.feature_names
    assert "hapax_ratio" in schema.feature_names
    assert "average_sentence_length" in schema.feature_names
    assert "comma_rate" in schema.feature_names
    assert len(set(schema.feature_names)) == len(schema.feature_names)


def test_short_window_masks_length_sensitive_features() -> None:
    config = StylometryConfig(target_window_tokens=10, window_stride_tokens=10, min_window_tokens=8)
    extractor = StylometricFeatureExtractor(config=config)
    window = StyleWindow(
        window_id="doc-1:style_window:00000000",
        document_id="doc-1",
        token_start=0,
        token_end=3,
        char_start=0,
        char_end=16,
        tokens=("alpha", "beta", "gamma"),
        text="alpha beta gamma",
        domain=StyleDomain.PROSE,
        language="en",
    )

    vector = extractor.extract_window_vector(window=window)
    raw_ttr_index = vector.schema.feature_names.index("raw_ttr")

    assert not bool(vector.valid_mask[raw_ttr_index])
    assert vector.feature_confidence < 0.8


def test_domain_filter_excludes_code_equation_and_citation_spans() -> None:
    config = StylometryConfig(target_window_tokens=3, window_stride_tokens=3, min_window_tokens=2)
    domain_filter = StyleDomainFilter(config=config)
    text = "alpha beta gamma def return x equals y"
    tokens = tuple(text.split())
    spans = (
        StyleSpan("doc-1", 0, 3, 0, 16, StyleDomain.PROSE, 0.9),
        StyleSpan("doc-1", 3, 5, 17, 27, StyleDomain.CODE, 0.9),
        StyleSpan("doc-1", 5, 8, 28, len(text), StyleDomain.EQUATION, 0.9),
    )

    windows = domain_filter.build_style_windows(
        document_id="doc-1",
        text=text,
        tokens=tokens,
        spans=spans,
        language="en",
    )

    assert len(windows) == 1
    assert windows[0].domain == StyleDomain.PROSE
    assert domain_filter.excluded_token_count(spans=spans) == 5


def test_anomaly_severity_thresholds() -> None:
    detector = StyleAnomalyDetector(config=StylometryConfig())

    assert detector.classify_severity(normalized_score=0.0) == AnomalySeverity.NONE
    assert detector.classify_severity(normalized_score=2.0) == AnomalySeverity.MODERATE
    assert detector.classify_severity(normalized_score=4.0) == AnomalySeverity.HIGH
    assert detector.classify_severity(normalized_score=6.0) == AnomalySeverity.EXTREME


def test_stylometry_orchestrator_smoke_result_features() -> None:
    text = "alpha beta gamma delta. alpha beta gamma delta."
    tokens = tuple(token.strip(".") for token in text.split())
    config = StylometryConfig(
        target_window_tokens=4,
        window_stride_tokens=4,
        min_window_tokens=4,
        min_document_tokens=4,
        min_feature_confidence=0.0,
    )
    orchestrator = StylometryOrchestrator(
        config=config,
        document_provider=_DocumentProvider(text=text, tokens=tokens),
    )

    result = orchestrator.analyze_document(document_id="doc-1")

    assert result.diagnostics.style_windows_analyzed == 2
    assert "max_anomaly_score" in result.feature_vector
    assert "author_match_confidence" in result.feature_vector
    assert result.stage5_config_digest.startswith("sha256:")


class _DocumentProvider:
    def __init__(self, *, text: str, tokens: tuple[str, ...]) -> None:
        self._text = text
        self._tokens = tokens

    def get_document_text(self, *, document_id: str) -> str:
        return self._text

    def get_document_tokens(self, *, document_id: str) -> tuple[str, ...]:
        return self._tokens

    def get_document_metadata(self, *, document_id: str) -> dict[str, str]:
        return {"language": "en"}
