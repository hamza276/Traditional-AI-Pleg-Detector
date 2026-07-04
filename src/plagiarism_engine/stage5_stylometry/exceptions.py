"""Stage 5 stylometry exception hierarchy."""


class Stage5StylometryError(Exception):
    """Base exception for Stage 5 stylometry failures."""


class InsufficientTextError(Stage5StylometryError):
    """Raised when a document lacks enough analyzable text for stylometry."""


class FeatureExtractionError(Stage5StylometryError):
    """Raised when feature extraction fails for a stylometric window."""


class AuthorProfileUnavailableError(Stage5StylometryError):
    """Raised when a required author profile is unavailable."""


class FeatureSchemaMismatchError(Stage5StylometryError):
    """Raised when incompatible stylometric feature schemas are compared."""
