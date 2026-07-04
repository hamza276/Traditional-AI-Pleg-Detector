"""Author profile comparison and offline profile construction helpers."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .exceptions import FeatureSchemaMismatchError, InsufficientTextError
from .models import (
    AuthorStyleProfile,
    AuthorVerificationResult,
    DistanceMetric,
    DocumentStyleFingerprint,
    FeatureSchema,
)


class AuthorProfileComparator:
    """Compare document fingerprints against historical author profiles."""

    _EPSILON = 1e-6

    def verify_authorship(
        self,
        *,
        document_fingerprint: DocumentStyleFingerprint,
        author_profile: AuthorStyleProfile | None,
        metric: DistanceMetric = DistanceMetric.COSINE_DISTANCE,
        author_match_threshold: float = 0.75,
        valid_mask: Sequence[bool] | None = None,
    ) -> AuthorVerificationResult:
        """Verify whether a document matches a historical author profile.

        The comparison uses the document fingerprint centroid and the historical
        profile centroid over mutually valid finite features. Cosine similarity
        is the default because it is scale-tolerant for stylometric vectors;
        other metrics fall back to normalized Euclidean distance.
        """

        if not isinstance(document_fingerprint, DocumentStyleFingerprint):
            raise TypeError("document_fingerprint must be a DocumentStyleFingerprint.")
        if author_profile is None:
            return AuthorVerificationResult(
                author_id="unknown",
                profile_id=None,
                attempted=False,
                matched_author_profile=None,
                distance_metric=None,
                raw_distance=None,
                normalized_similarity=None,
                confidence=0.0,
                skip_reason="author_profile_unavailable",
            )
        if not isinstance(author_profile, AuthorStyleProfile):
            raise TypeError("author_profile must be an AuthorStyleProfile or None.")
        if not isinstance(metric, DistanceMetric):
            metric = DistanceMetric(metric)
        if not isinstance(author_match_threshold, (int, float)) or not math.isfinite(
            float(author_match_threshold)
        ):
            raise ValueError("author_match_threshold must be finite.")
        threshold = float(author_match_threshold)
        if threshold < 0.0 or threshold > 1.0:
            raise ValueError("author_match_threshold must be in [0.0, 1.0].")

        if not self.profiles_compatible(
            document_fingerprint=document_fingerprint,
            author_profile=author_profile,
        ):
            return AuthorVerificationResult(
                author_id=author_profile.author_id,
                profile_id=author_profile.profile_id,
                attempted=False,
                matched_author_profile=None,
                distance_metric=None,
                raw_distance=None,
                normalized_similarity=None,
                confidence=0.0,
                skip_reason="profile_incompatible",
            )

        mask = self._comparison_mask(
            document_fingerprint=document_fingerprint,
            author_profile=author_profile,
            valid_mask=valid_mask,
        )
        if not np.any(mask):
            return AuthorVerificationResult(
                author_id=author_profile.author_id,
                profile_id=author_profile.profile_id,
                attempted=False,
                matched_author_profile=None,
                distance_metric=None,
                raw_distance=None,
                normalized_similarity=None,
                confidence=0.0,
                skip_reason="no_valid_comparable_features",
            )

        left = document_fingerprint.centroid[mask]
        right = author_profile.centroid[mask]
        if metric == DistanceMetric.COSINE_DISTANCE:
            raw_distance = self._cosine_distance(left, right)
            similarity = self.normalized_similarity(distance=raw_distance, metric=metric)
        else:
            raw_distance = self._normalized_euclidean_distance(left, right)
            similarity = 1.0 / (1.0 + raw_distance)

        profile_strength = min(1.0, author_profile.sample_window_count / 20.0)
        confidence = min(
            1.0,
            document_fingerprint.feature_confidence_mean
            * (0.50 + (0.50 * profile_strength))
            * (float(np.sum(mask)) / max(1, len(mask))),
        )
        return AuthorVerificationResult(
            author_id=author_profile.author_id,
            profile_id=author_profile.profile_id,
            attempted=True,
            matched_author_profile=similarity >= threshold,
            distance_metric=metric,
            raw_distance=float(raw_distance),
            normalized_similarity=float(max(0.0, min(1.0, similarity))),
            confidence=float(max(0.0, min(1.0, confidence))),
        )

    def compare(
        self,
        *,
        document_fingerprint: DocumentStyleFingerprint,
        author_profile: AuthorStyleProfile,
        metric: DistanceMetric,
    ) -> float:
        """Return a deterministic distance between document and author profile."""

        if not isinstance(document_fingerprint, DocumentStyleFingerprint):
            raise TypeError("document_fingerprint must be a DocumentStyleFingerprint.")
        if not isinstance(author_profile, AuthorStyleProfile):
            raise TypeError("author_profile must be an AuthorStyleProfile.")
        if not isinstance(metric, DistanceMetric):
            metric = DistanceMetric(metric)
        if not self.profiles_compatible(
            document_fingerprint=document_fingerprint,
            author_profile=author_profile,
        ):
            raise FeatureSchemaMismatchError("document fingerprint and author profile are incompatible.")

        if metric == DistanceMetric.COSINE_DISTANCE:
            return self._cosine_distance(document_fingerprint.centroid, author_profile.centroid)
        if metric in {DistanceMetric.MAHALANOBIS, DistanceMetric.REGULARIZED_MAHALANOBIS}:
            if author_profile.covariance is None:
                return self._robust_distance(document_fingerprint, author_profile)
            covariance = author_profile.covariance.astype(np.float64)
            if metric == DistanceMetric.REGULARIZED_MAHALANOBIS:
                covariance = covariance + (
                    np.eye(covariance.shape[0], dtype=np.float64) * self._EPSILON
                )
            delta = (
                document_fingerprint.centroid - author_profile.centroid
            ).astype(np.float64)
            inverse = np.linalg.pinv(covariance, hermitian=True)
            return float(math.sqrt(max(0.0, float(delta.T @ inverse @ delta))))
        return self._robust_distance(document_fingerprint, author_profile)

    def normalized_similarity(self, *, distance: float, metric: DistanceMetric) -> float:
        """Convert a distance into a similarity score in ``[0.0, 1.0]``."""

        if not isinstance(distance, (int, float)) or not math.isfinite(float(distance)):
            raise ValueError("distance must be finite.")
        if distance < 0.0:
            raise ValueError("distance must be non-negative.")
        if not isinstance(metric, DistanceMetric):
            metric = DistanceMetric(metric)
        if metric == DistanceMetric.COSINE_DISTANCE:
            return float(max(0.0, min(1.0, 1.0 - (distance / 2.0))))
        return float(1.0 / (1.0 + float(distance)))

    def profiles_compatible(
        self,
        *,
        document_fingerprint: DocumentStyleFingerprint,
        author_profile: AuthorStyleProfile,
    ) -> bool:
        """Return whether a document fingerprint and author profile can compare."""

        if document_fingerprint.schema != author_profile.schema:
            return False
        if document_fingerprint.domain != author_profile.domain:
            return False
        if (
            document_fingerprint.language is not None
            and author_profile.language is not None
            and document_fingerprint.language.casefold() != author_profile.language.casefold()
        ):
            return False
        return True

    def _robust_distance(
        self,
        document_fingerprint: DocumentStyleFingerprint,
        author_profile: AuthorStyleProfile,
    ) -> float:
        center = (
            author_profile.robust_center
            if author_profile.robust_center is not None
            else author_profile.centroid
        )
        scale = (
            author_profile.robust_scale
            if author_profile.robust_scale is not None
            else np.ones_like(author_profile.centroid, dtype=np.float32)
        )
        z = np.abs(document_fingerprint.centroid - center) / np.maximum(
            np.abs(scale),
            self._EPSILON,
        )
        return float(np.sqrt(np.mean(np.square(z, dtype=np.float32))))

    def _cosine_distance(self, left: np.ndarray, right: np.ndarray) -> float:
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= self._EPSILON:
            return 0.0
        similarity = float(np.dot(left, right) / denominator)
        return float(max(0.0, min(2.0, 1.0 - similarity)))

    def _comparison_mask(
        self,
        *,
        document_fingerprint: DocumentStyleFingerprint,
        author_profile: AuthorStyleProfile,
        valid_mask: Sequence[bool] | None,
    ) -> np.ndarray:
        mask = np.isfinite(document_fingerprint.centroid) & np.isfinite(
            author_profile.centroid
        )
        if valid_mask is not None:
            supplied = np.asarray(valid_mask, dtype=np.bool_)
            if supplied.ndim != 1 or supplied.shape[0] != mask.shape[0]:
                raise ValueError("valid_mask must be 1-dimensional and match schema length.")
            mask &= supplied
        return np.ascontiguousarray(mask, dtype=np.bool_)

    def _normalized_euclidean_distance(self, left: np.ndarray, right: np.ndarray) -> float:
        if left.size == 0:
            return 0.0
        delta = left.astype(np.float64) - right.astype(np.float64)
        return float(np.linalg.norm(delta) / math.sqrt(float(left.size)))


class AuthorProfileBuilder:
    """Build historical author profiles from prior document fingerprints."""

    _EPSILON = 1e-6

    def build_profile(
        self,
        *,
        author_id: str,
        profile_id: str,
        fingerprints: Sequence[DocumentStyleFingerprint],
        schema: FeatureSchema,
        profile_version: str,
    ) -> AuthorStyleProfile:
        """Build an aggregate historical profile from prior fingerprints."""

        self._validate_identity(author_id, "author_id")
        self._validate_identity(profile_id, "profile_id")
        self._validate_identity(profile_version, "profile_version")
        if not isinstance(schema, FeatureSchema):
            raise TypeError("schema must be a FeatureSchema.")
        if not isinstance(fingerprints, Sequence):
            raise TypeError("fingerprints must be a sequence.")
        if not fingerprints:
            raise InsufficientTextError("at least one fingerprint is required.")
        for fingerprint in fingerprints:
            if not isinstance(fingerprint, DocumentStyleFingerprint):
                raise TypeError("fingerprints must contain DocumentStyleFingerprint objects.")
            if fingerprint.schema != schema:
                raise FeatureSchemaMismatchError("fingerprints must use the supplied schema.")

        ordered = tuple(sorted(fingerprints, key=lambda item: item.document_id))
        matrix = np.vstack([fingerprint.centroid for fingerprint in ordered]).astype(np.float32)
        weights = np.asarray(
            [max(1, fingerprint.window_count) for fingerprint in ordered],
            dtype=np.float64,
        )
        centroid = np.average(matrix.astype(np.float64), axis=0, weights=weights).astype(
            np.float32
        )
        covariance = (
            np.cov(matrix.astype(np.float64), rowvar=False, aweights=weights).astype(np.float32)
            if len(ordered) > 1
            else None
        )
        robust_center = np.median(matrix, axis=0).astype(np.float32)
        mad = np.median(np.abs(matrix - robust_center), axis=0).astype(np.float32) * np.float32(
            1.4826
        )
        robust_scale = np.maximum(mad, np.float32(self._EPSILON))
        domains = sorted({fingerprint.domain.value for fingerprint in ordered})
        languages = sorted({fingerprint.language for fingerprint in ordered if fingerprint.language})
        return AuthorStyleProfile(
            author_id=author_id,
            profile_id=profile_id,
            schema=schema,
            centroid=np.ascontiguousarray(centroid, dtype=np.float32),
            covariance=np.ascontiguousarray(covariance, dtype=np.float32)
            if covariance is not None
            else None,
            robust_center=np.ascontiguousarray(robust_center, dtype=np.float32),
            robust_scale=np.ascontiguousarray(robust_scale, dtype=np.float32),
            domain=ordered[0].domain if len(domains) == 1 else ordered[0].domain,
            language=languages[0] if len(languages) == 1 else None,
            sample_document_count=len(ordered),
            sample_window_count=sum(fingerprint.window_count for fingerprint in ordered),
            token_count=sum(fingerprint.token_count for fingerprint in ordered),
            profile_version=profile_version,
            metadata={
                "source_document_count": len(ordered),
                "mixed_domains": len(domains) > 1,
                "mixed_languages": len(languages) > 1,
            },
        )

    @staticmethod
    def _validate_identity(value: object, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
