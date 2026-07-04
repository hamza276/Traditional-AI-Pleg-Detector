"""Stage 5: intrinsic stylometry and author style verification."""

from .anomaly_detector import StyleAnomalyDetector
from .author_profile import AuthorProfileBuilder, AuthorProfileComparator
from .domain_filter import StyleDomainFilter
from .exceptions import (
    AuthorProfileUnavailableError,
    FeatureExtractionError,
    FeatureSchemaMismatchError,
    InsufficientTextError,
    Stage5StylometryError,
)
from .feature_extractor import StylometricFeatureExtractor
from .models import (
    AnomalySeverity,
    AuthorStyleProfile,
    AuthorVerificationResult,
    ChunkStyleProfile,
    DistanceMetric,
    DocumentStyleFingerprint,
    FeatureGroup,
    FeatureSchema,
    FloatMatrix,
    FloatVector,
    LengthNormalizationMode,
    StyleAnomalyScore,
    StyleDomain,
    StyleSpan,
    StyleWindow,
    StylometricVector,
    StylometryConfig,
    StylometryDiagnostics,
    StylometryResult,
)
from .orchestrator import StylometryOrchestrator
from .protocols import (
    AuthorProfileStore,
    DocumentStyleScopeProvider,
    POSTagProvider,
    StyleDomainClassifier,
)
from .serialization import (
    stylometry_result_to_dict,
    stylometry_result_to_json,
    to_json_safe,
)

__all__ = [
    "AnomalySeverity",
    "AuthorProfileBuilder",
    "AuthorProfileComparator",
    "AuthorProfileStore",
    "AuthorProfileUnavailableError",
    "AuthorStyleProfile",
    "AuthorVerificationResult",
    "ChunkStyleProfile",
    "DistanceMetric",
    "DocumentStyleFingerprint",
    "DocumentStyleScopeProvider",
    "FeatureExtractionError",
    "FeatureGroup",
    "FeatureSchema",
    "FeatureSchemaMismatchError",
    "FloatMatrix",
    "FloatVector",
    "InsufficientTextError",
    "LengthNormalizationMode",
    "POSTagProvider",
    "Stage5StylometryError",
    "StyleAnomalyScore",
    "StyleAnomalyDetector",
    "StyleDomain",
    "StyleDomainClassifier",
    "StyleDomainFilter",
    "StyleSpan",
    "StyleWindow",
    "StylometricFeatureExtractor",
    "StylometricVector",
    "StylometryConfig",
    "StylometryDiagnostics",
    "StylometryOrchestrator",
    "StylometryResult",
    "stylometry_result_to_dict",
    "stylometry_result_to_json",
    "to_json_safe",
]
