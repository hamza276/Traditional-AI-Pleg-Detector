"""Core data models for Stage 5 stylometry."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from enum import Enum
import math
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from plagiarism_engine.settings import Stage5Settings, default_settings


FloatVector = NDArray[np.float32]
FloatMatrix = NDArray[np.float32]
MetadataValue = str | int | float | bool
Metadata = Mapping[str, MetadataValue]


class StyleDomain(str, Enum):
    """Domain classification for stylometric analysis."""

    PROSE = "prose"
    CODE = "code"
    EQUATION = "equation"
    TABLE = "table"
    CITATION = "citation"
    BIBLIOGRAPHY = "bibliography"
    QUOTE = "quote"
    METADATA = "metadata"
    UNKNOWN = "unknown"


class FeatureGroup(str, Enum):
    """Logical group for stylometric features."""

    LEXICAL = "lexical"
    STRUCTURAL = "structural"
    PUNCTUATION = "punctuation"
    FUNCTION_WORD = "function_word"
    POS_NGRAM = "pos_ngram"
    CHARACTER = "character"
    READABILITY = "readability"


class LengthNormalizationMode(str, Enum):
    """Length-normalization strategy for length-sensitive stylometric features."""

    NONE = "none"
    FIXED_WINDOW = "fixed_window"
    ROOT_NORMALIZED = "root_normalized"
    LOG_NORMALIZED = "log_normalized"
    MATTR = "mattr"
    MSTTR = "msttr"


class DistanceMetric(str, Enum):
    """Distance metric used for local-vs-global style comparison."""

    ROBUST_Z_SCORE = "robust_z_score"
    COSINE_DISTANCE = "cosine_distance"
    MAHALANOBIS = "mahalanobis"
    REGULARIZED_MAHALANOBIS = "regularized_mahalanobis"
    HYBRID_WEIGHTED = "hybrid_weighted"


class AnomalySeverity(str, Enum):
    """Categorical interpretation of a chunk-level style anomaly score."""

    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    EXTREME = "extreme"


@dataclass(frozen=True, slots=True)
class StylometryConfig:
    """Top-level Stage 5 configuration."""

    target_window_tokens: int | None = None
    window_stride_tokens: int | None = None
    min_window_tokens: int | None = None
    min_document_tokens: int | None = None
    include_domains: tuple[StyleDomain, ...] = (StyleDomain.PROSE,)
    exclude_domains: tuple[StyleDomain, ...] = (
        StyleDomain.CODE,
        StyleDomain.EQUATION,
        StyleDomain.TABLE,
        StyleDomain.CITATION,
        StyleDomain.BIBLIOGRAPHY,
        StyleDomain.QUOTE,
        StyleDomain.METADATA,
    )
    length_normalization_mode: LengthNormalizationMode = (
        LengthNormalizationMode.FIXED_WINDOW
    )
    enabled_feature_groups: tuple[FeatureGroup, ...] = (
        FeatureGroup.LEXICAL,
        FeatureGroup.STRUCTURAL,
        FeatureGroup.PUNCTUATION,
        FeatureGroup.FUNCTION_WORD,
        FeatureGroup.POS_NGRAM,
    )
    distance_metric: DistanceMetric = DistanceMetric.HYBRID_WEIGHTED
    anomaly_threshold: float | None = None
    high_anomaly_threshold: float | None = None
    min_covariance_windows: int | None = None
    covariance_regularization: float | None = None
    min_feature_confidence: float | None = None
    author_match_threshold: float | None = None
    stage5_settings: InitVar[Stage5Settings | None] = None

    def __post_init__(self, stage5_settings: Stage5Settings | None = None) -> None:
        resolved_settings = stage5_settings or default_settings.stage5
        for name in (
            "target_window_tokens",
            "window_stride_tokens",
            "min_window_tokens",
            "min_document_tokens",
            "anomaly_threshold",
            "high_anomaly_threshold",
            "min_covariance_windows",
            "covariance_regularization",
            "min_feature_confidence",
            "author_match_threshold",
        ):
            if getattr(self, name) is None:
                object.__setattr__(self, name, getattr(resolved_settings, name))

        for name in (
            "target_window_tokens",
            "window_stride_tokens",
            "min_window_tokens",
            "min_document_tokens",
            "min_covariance_windows",
        ):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if self.window_stride_tokens > self.target_window_tokens:
            raise ValueError("window_stride_tokens must be <= target_window_tokens.")
        if self.min_window_tokens > self.target_window_tokens:
            raise ValueError("min_window_tokens must be <= target_window_tokens.")
        for name in (
            "anomaly_threshold",
            "high_anomaly_threshold",
            "covariance_regularization",
            "min_feature_confidence",
            "author_match_threshold",
        ):
            _validate_finite(getattr(self, name), name)
        if self.covariance_regularization < 0.0:
            raise ValueError("covariance_regularization must be non-negative.")
        if not 0.0 <= self.min_feature_confidence <= 1.0:
            raise ValueError("min_feature_confidence must be in [0.0, 1.0].")
        if not 0.0 <= self.author_match_threshold <= 1.0:
            raise ValueError("author_match_threshold must be in [0.0, 1.0].")
        _validate_enum_tuple(self.include_domains, StyleDomain, "include_domains")
        _validate_enum_tuple(self.exclude_domains, StyleDomain, "exclude_domains")
        _validate_enum_tuple(
            self.enabled_feature_groups,
            FeatureGroup,
            "enabled_feature_groups",
        )
        if not isinstance(self.length_normalization_mode, LengthNormalizationMode):
            object.__setattr__(
                self,
                "length_normalization_mode",
                LengthNormalizationMode(self.length_normalization_mode),
            )
        if not isinstance(self.distance_metric, DistanceMetric):
            object.__setattr__(
                self,
                "distance_metric",
                DistanceMetric(self.distance_metric),
            )


@dataclass(frozen=True, slots=True)
class StyleSpan:
    """Document-global span annotated with a stylometric domain."""

    document_id: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    domain: StyleDomain
    confidence: float
    reason: str | None = None
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_document_id(self.document_id)
        _validate_interval(self.token_start, self.token_end, "token")
        _validate_interval(self.char_start, self.char_end, "char")
        _validate_confidence(self.confidence, "confidence")
        if not isinstance(self.domain, StyleDomain):
            object.__setattr__(self, "domain", StyleDomain(self.domain))
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("reason must be a string or None.")
        _validate_metadata(self.metadata, "metadata")


@dataclass(frozen=True, slots=True)
class StyleWindow:
    """Fixed or bounded stylometric window used for feature extraction."""

    window_id: str
    document_id: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    tokens: tuple[str, ...]
    text: str
    domain: StyleDomain
    language: str | None = None
    pos_tags: tuple[str, ...] | None = None
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_identity(self.window_id, "window_id")
        _validate_document_id(self.document_id)
        _validate_interval(self.token_start, self.token_end, "token")
        _validate_interval(self.char_start, self.char_end, "char")
        if not isinstance(self.tokens, tuple):
            raise TypeError("tokens must be a tuple of strings.")
        if any(not isinstance(token, str) or token == "" for token in self.tokens):
            raise ValueError("tokens must contain only non-empty strings.")
        if len(self.tokens) != self.token_end - self.token_start:
            raise ValueError("tokens length must match token_start/token_end.")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string.")
        if not isinstance(self.domain, StyleDomain):
            object.__setattr__(self, "domain", StyleDomain(self.domain))
        if self.language is not None:
            _validate_identity(self.language, "language")
        if self.pos_tags is not None:
            if not isinstance(self.pos_tags, tuple):
                raise TypeError("pos_tags must be a tuple or None.")
            if len(self.pos_tags) != len(self.tokens):
                raise ValueError("pos_tags must align one-to-one with tokens.")
            if any(not isinstance(tag, str) or tag == "" for tag in self.pos_tags):
                raise ValueError("pos_tags must contain only non-empty strings.")
        _validate_metadata(self.metadata, "metadata")

    def __len__(self) -> int:
        """Return the number of tokens in the style window."""

        return len(self.tokens)


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    """Stable feature schema for stylometric vectors."""

    schema_id: str
    feature_names: tuple[str, ...]
    feature_groups: tuple[FeatureGroup, ...]
    version: str

    def __post_init__(self) -> None:
        _validate_identity(self.schema_id, "schema_id")
        _validate_identity(self.version, "version")
        if not isinstance(self.feature_names, tuple):
            raise TypeError("feature_names must be a tuple.")
        if not self.feature_names:
            raise ValueError("feature_names must not be empty.")
        if any(not isinstance(name, str) or not name.strip() for name in self.feature_names):
            raise ValueError("feature_names must contain non-empty strings.")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique.")
        _validate_enum_tuple(self.feature_groups, FeatureGroup, "feature_groups")
        if len(self.feature_groups) != len(self.feature_names):
            raise ValueError("feature_groups length must match feature_names.")

    def __len__(self) -> int:
        """Return the number of features in the schema."""

        return len(self.feature_names)


@dataclass(frozen=True, slots=True)
class StylometricVector:
    """Numeric stylometric vector extracted from a window or whole document."""

    vector_id: str
    document_id: str
    schema: FeatureSchema
    values: FloatVector
    valid_mask: NDArray[np.bool_]
    token_count: int
    sentence_count: int
    character_count: int
    domain: StyleDomain
    language: str | None
    feature_confidence: float
    length_normalization_mode: LengthNormalizationMode
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_identity(self.vector_id, "vector_id")
        _validate_document_id(self.document_id)
        if not isinstance(self.schema, FeatureSchema):
            raise TypeError("schema must be a FeatureSchema.")
        values = _as_float_vector(self.values, "values")
        mask = np.asarray(self.valid_mask, dtype=np.bool_)
        if mask.ndim != 1:
            raise ValueError("valid_mask must be a 1-dimensional bool array.")
        if values.shape[0] != len(self.schema) or mask.shape[0] != len(self.schema):
            raise ValueError("values and valid_mask must match schema length.")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "valid_mask", np.ascontiguousarray(mask))
        for name in ("token_count", "sentence_count", "character_count"):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
        if not isinstance(self.domain, StyleDomain):
            object.__setattr__(self, "domain", StyleDomain(self.domain))
        if self.language is not None:
            _validate_identity(self.language, "language")
        _validate_confidence(self.feature_confidence, "feature_confidence")
        if not isinstance(self.length_normalization_mode, LengthNormalizationMode):
            object.__setattr__(
                self,
                "length_normalization_mode",
                LengthNormalizationMode(self.length_normalization_mode),
            )
        _validate_metadata(self.metadata, "metadata")


@dataclass(frozen=True, slots=True)
class DocumentStyleFingerprint:
    """Global stylometric fingerprint for a document."""

    document_id: str
    schema: FeatureSchema
    centroid: FloatVector
    dispersion: FloatVector | None
    robust_center: FloatVector | None
    robust_scale: FloatVector | None
    domain: StyleDomain
    language: str | None
    window_count: int
    token_count: int
    feature_confidence_mean: float
    excluded_token_count: int
    excluded_token_ratio: float
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_document_id(self.document_id)
        if not isinstance(self.schema, FeatureSchema):
            raise TypeError("schema must be a FeatureSchema.")
        object.__setattr__(self, "centroid", _as_float_vector(self.centroid, "centroid"))
        for name in ("dispersion", "robust_center", "robust_scale"):
            value = getattr(self, name)
            if value is not None:
                vector = _as_float_vector(value, name)
                if vector.shape[0] != len(self.schema):
                    raise ValueError(f"{name} must match schema length.")
                object.__setattr__(self, name, vector)
        if self.centroid.shape[0] != len(self.schema):
            raise ValueError("centroid must match schema length.")
        for name in ("window_count", "token_count", "excluded_token_count"):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
        _validate_confidence(self.feature_confidence_mean, "feature_confidence_mean")
        _validate_ratio(self.excluded_token_ratio, "excluded_token_ratio")
        if not isinstance(self.domain, StyleDomain):
            object.__setattr__(self, "domain", StyleDomain(self.domain))
        if self.language is not None:
            _validate_identity(self.language, "language")
        _validate_metadata(self.metadata, "metadata")


@dataclass(frozen=True, slots=True)
class ChunkStyleProfile:
    """Stylometric profile for one local document window."""

    window: StyleWindow
    vector: StylometricVector

    def __post_init__(self) -> None:
        if not isinstance(self.window, StyleWindow):
            raise TypeError("window must be a StyleWindow.")
        if not isinstance(self.vector, StylometricVector):
            raise TypeError("vector must be a StylometricVector.")
        if self.window.document_id != self.vector.document_id:
            raise ValueError("window and vector document_id must match.")
        if self.window.domain != self.vector.domain:
            raise ValueError("window and vector domain must match.")


@dataclass(frozen=True, slots=True)
class StyleAnomalyScore:
    """Local-vs-global stylometric anomaly score for one document window."""

    window_id: str
    document_id: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    domain: StyleDomain
    distance_metric: DistanceMetric
    raw_distance: float
    normalized_score: float
    severity: AnomalySeverity
    is_anomalous: bool
    contributing_features: tuple[str, ...] = field(default_factory=tuple)
    feature_contributions: Mapping[str, float] = field(default_factory=dict)
    confidence: float = 1.0
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _validate_identity(self.window_id, "window_id")
        _validate_document_id(self.document_id)
        _validate_interval(self.token_start, self.token_end, "token")
        _validate_interval(self.char_start, self.char_end, "char")
        if not isinstance(self.domain, StyleDomain):
            object.__setattr__(self, "domain", StyleDomain(self.domain))
        if not isinstance(self.distance_metric, DistanceMetric):
            object.__setattr__(self, "distance_metric", DistanceMetric(self.distance_metric))
        _validate_finite(self.raw_distance, "raw_distance")
        _validate_finite(self.normalized_score, "normalized_score")
        if self.raw_distance < 0.0 or self.normalized_score < 0.0:
            raise ValueError("distances must be non-negative.")
        if not isinstance(self.severity, AnomalySeverity):
            object.__setattr__(self, "severity", AnomalySeverity(self.severity))
        if not isinstance(self.is_anomalous, bool):
            raise TypeError("is_anomalous must be a boolean.")
        if not isinstance(self.contributing_features, tuple):
            raise TypeError("contributing_features must be a tuple.")
        if any(not isinstance(name, str) or not name for name in self.contributing_features):
            raise ValueError("contributing_features must contain non-empty strings.")
        _validate_numeric_mapping(self.feature_contributions, "feature_contributions")
        _validate_confidence(self.confidence, "confidence")
        _validate_warning_tuple(self.warnings)


@dataclass(frozen=True, slots=True)
class AuthorStyleProfile:
    """Historical author fingerprint used for authorship verification."""

    author_id: str
    profile_id: str
    schema: FeatureSchema
    centroid: FloatVector
    covariance: FloatMatrix | None
    robust_center: FloatVector | None
    robust_scale: FloatVector | None
    domain: StyleDomain
    language: str | None
    sample_document_count: int
    sample_window_count: int
    token_count: int
    profile_version: str
    created_at: str | None = None
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_identity(self.author_id, "author_id")
        _validate_identity(self.profile_id, "profile_id")
        if not isinstance(self.schema, FeatureSchema):
            raise TypeError("schema must be a FeatureSchema.")
        centroid = _as_float_vector(self.centroid, "centroid")
        if centroid.shape[0] != len(self.schema):
            raise ValueError("centroid must match schema length.")
        object.__setattr__(self, "centroid", centroid)
        if self.covariance is not None:
            covariance = _as_float_matrix(self.covariance, "covariance")
            if covariance.shape != (len(self.schema), len(self.schema)):
                raise ValueError("covariance must be schema_length x schema_length.")
            object.__setattr__(self, "covariance", covariance)
        for name in ("robust_center", "robust_scale"):
            value = getattr(self, name)
            if value is not None:
                vector = _as_float_vector(value, name)
                if vector.shape[0] != len(self.schema):
                    raise ValueError(f"{name} must match schema length.")
                object.__setattr__(self, name, vector)
        if not isinstance(self.domain, StyleDomain):
            object.__setattr__(self, "domain", StyleDomain(self.domain))
        if self.language is not None:
            _validate_identity(self.language, "language")
        for name in ("sample_document_count", "sample_window_count", "token_count"):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
        _validate_identity(self.profile_version, "profile_version")
        if self.created_at is not None and not isinstance(self.created_at, str):
            raise TypeError("created_at must be a string or None.")
        _validate_metadata(self.metadata, "metadata")


@dataclass(frozen=True, slots=True)
class AuthorVerificationResult:
    """Result of comparing a document fingerprint against an author profile."""

    author_id: str
    profile_id: str | None
    attempted: bool
    matched_author_profile: bool | None
    distance_metric: DistanceMetric | None
    raw_distance: float | None
    normalized_similarity: float | None
    confidence: float
    skip_reason: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _validate_identity(self.author_id, "author_id")
        if self.profile_id is not None:
            _validate_identity(self.profile_id, "profile_id")
        if not isinstance(self.attempted, bool):
            raise TypeError("attempted must be a boolean.")
        if self.matched_author_profile is not None and not isinstance(
            self.matched_author_profile,
            bool,
        ):
            raise TypeError("matched_author_profile must be bool or None.")
        if self.distance_metric is not None and not isinstance(
            self.distance_metric,
            DistanceMetric,
        ):
            object.__setattr__(self, "distance_metric", DistanceMetric(self.distance_metric))
        if self.raw_distance is not None:
            _validate_finite(self.raw_distance, "raw_distance")
            if self.raw_distance < 0.0:
                raise ValueError("raw_distance must be non-negative.")
        if self.normalized_similarity is not None:
            _validate_ratio(self.normalized_similarity, "normalized_similarity")
        _validate_confidence(self.confidence, "confidence")
        if self.skip_reason is not None and not isinstance(self.skip_reason, str):
            raise TypeError("skip_reason must be a string or None.")
        _validate_warning_tuple(self.warnings)


@dataclass(frozen=True, slots=True)
class StylometryDiagnostics:
    """Stage 5 execution diagnostics."""

    total_tokens: int
    analyzed_tokens: int
    excluded_tokens: int
    excluded_token_ratio: float
    style_windows_built: int
    style_windows_analyzed: int
    style_windows_skipped: int
    feature_schema_id: str
    feature_dimension: int
    author_profile_attempted: bool
    author_profile_available: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)
    elapsed_ms: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "total_tokens",
            "analyzed_tokens",
            "excluded_tokens",
            "style_windows_built",
            "style_windows_analyzed",
            "style_windows_skipped",
            "feature_dimension",
        ):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
        _validate_ratio(self.excluded_token_ratio, "excluded_token_ratio")
        _validate_identity(self.feature_schema_id, "feature_schema_id")
        if not isinstance(self.author_profile_attempted, bool):
            raise TypeError("author_profile_attempted must be a boolean.")
        if not isinstance(self.author_profile_available, bool):
            raise TypeError("author_profile_available must be a boolean.")
        _validate_warning_tuple(self.warnings)
        if self.elapsed_ms is not None:
            _validate_finite(self.elapsed_ms, "elapsed_ms")
            if self.elapsed_ms < 0.0:
                raise ValueError("elapsed_ms must be non-negative.")


@dataclass(frozen=True, slots=True)
class StylometryResult:
    """Canonical Stage 5 output consumed by Stage 6 ML Fusion."""

    document_id: str
    author_id: str | None
    fingerprint: DocumentStyleFingerprint
    chunk_profiles: tuple[ChunkStyleProfile, ...]
    anomaly_scores: tuple[StyleAnomalyScore, ...]
    author_verification: AuthorVerificationResult | None
    anomalous_window_count: int
    anomalous_token_count: int
    anomalous_token_ratio: float
    max_anomaly_score: float
    mean_anomaly_score: float
    diagnostics: StylometryDiagnostics
    feature_vector: Mapping[str, float | int | bool | str]
    stage5_config_digest: str

    def __post_init__(self) -> None:
        _validate_document_id(self.document_id)
        if self.author_id is not None:
            _validate_identity(self.author_id, "author_id")
        if not isinstance(self.fingerprint, DocumentStyleFingerprint):
            raise TypeError("fingerprint must be a DocumentStyleFingerprint.")
        if not isinstance(self.chunk_profiles, tuple):
            raise TypeError("chunk_profiles must be a tuple.")
        if any(not isinstance(profile, ChunkStyleProfile) for profile in self.chunk_profiles):
            raise TypeError("chunk_profiles must contain ChunkStyleProfile objects.")
        if not isinstance(self.anomaly_scores, tuple):
            raise TypeError("anomaly_scores must be a tuple.")
        if any(not isinstance(score, StyleAnomalyScore) for score in self.anomaly_scores):
            raise TypeError("anomaly_scores must contain StyleAnomalyScore objects.")
        if self.author_verification is not None and not isinstance(
            self.author_verification,
            AuthorVerificationResult,
        ):
            raise TypeError("author_verification must be AuthorVerificationResult or None.")
        for name in ("anomalous_window_count", "anomalous_token_count"):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
        _validate_ratio(self.anomalous_token_ratio, "anomalous_token_ratio")
        _validate_finite(self.max_anomaly_score, "max_anomaly_score")
        _validate_finite(self.mean_anomaly_score, "mean_anomaly_score")
        if not isinstance(self.diagnostics, StylometryDiagnostics):
            raise TypeError("diagnostics must be StylometryDiagnostics.")
        _validate_result_feature_vector(self.feature_vector)
        _validate_identity(self.stage5_config_digest, "stage5_config_digest")


def _validate_identity(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def _validate_document_id(value: object) -> None:
    _validate_identity(value, "document_id")


def _validate_interval(start: int, end: int, prefix: str) -> None:
    if not isinstance(start, int) or not isinstance(end, int):
        raise TypeError(f"{prefix}_start and {prefix}_end must be integers.")
    if start < 0:
        raise ValueError(f"{prefix}_start must be non-negative.")
    if end <= start:
        raise ValueError(f"{prefix}_end must exceed {prefix}_start.")


def _validate_finite(value: object, name: str) -> None:
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite.")


def _validate_ratio(value: object, name: str) -> None:
    _validate_finite(value, name)
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0].")


def _validate_confidence(value: object, name: str) -> None:
    _validate_ratio(value, name)


def _validate_enum_tuple(value: object, enum_type: type[Enum], name: str) -> None:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple.")
    if not value:
        raise ValueError(f"{name} must not be empty.")
    for item in value:
        if not isinstance(item, enum_type):
            enum_type(item)


def _validate_metadata(value: object, name: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} keys must be non-empty strings.")
        if not isinstance(item, (str, int, float, bool)):
            raise TypeError(f"{name} values must be JSON-scalar metadata values.")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"{name} float values must be finite.")


def _validate_numeric_mapping(value: object, name: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} keys must be non-empty strings.")
        _validate_finite(item, f"{name}[{key!r}]")


def _validate_warning_tuple(value: object) -> None:
    if not isinstance(value, tuple):
        raise TypeError("warnings must be a tuple.")
    if any(not isinstance(warning, str) or not warning for warning in value):
        raise ValueError("warnings must contain non-empty strings.")


def _validate_result_feature_vector(value: object) -> None:
    if not isinstance(value, Mapping):
        raise TypeError("feature_vector must be a mapping.")
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError("feature_vector keys must be non-empty strings.")
        if not isinstance(item, (str, int, float, bool)):
            raise TypeError("feature_vector values must be scalar values.")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("feature_vector float values must be finite.")


def _as_float_vector(value: object, name: str) -> FloatVector:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-dimensional float32 vector.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return np.ascontiguousarray(array, dtype=np.float32)


def _as_float_matrix(value: object, name: str) -> FloatMatrix:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-dimensional float32 matrix.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return np.ascontiguousarray(array, dtype=np.float32)
