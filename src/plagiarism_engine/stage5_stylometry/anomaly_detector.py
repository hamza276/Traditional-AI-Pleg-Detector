"""Stylometric anomaly detection and author-profile verification."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .exceptions import FeatureSchemaMismatchError, InsufficientTextError
from .models import (
    AnomalySeverity,
    AuthorStyleProfile,
    AuthorVerificationResult,
    ChunkStyleProfile,
    DistanceMetric,
    DocumentStyleFingerprint,
    FeatureSchema,
    FloatMatrix,
    FloatVector,
    StyleAnomalyScore,
    StylometricVector,
    StylometryConfig,
)


class StyleAnomalyDetector:
    """Compare local stylometric vectors against a document fingerprint."""

    _EPSILON = 1e-6

    def __init__(self, *, config: StylometryConfig) -> None:
        """Create the anomaly detector."""

        if not isinstance(config, StylometryConfig):
            raise TypeError("config must be a StylometryConfig.")
        self._config = config

    @property
    def config(self) -> StylometryConfig:
        """Return immutable anomaly detector configuration."""

        return self._config

    def build_document_fingerprint(
        self,
        *,
        document_id: str,
        vectors: Sequence[StylometricVector],
        excluded_token_count: int,
        total_token_count: int,
    ) -> DocumentStyleFingerprint:
        """Build a global document style fingerprint from local vectors."""

        self._validate_document_id(document_id)
        if not isinstance(vectors, Sequence):
            raise TypeError("vectors must be a sequence.")
        if not vectors:
            raise InsufficientTextError("no stylometric vectors available for fingerprint.")
        if not isinstance(excluded_token_count, int) or excluded_token_count < 0:
            raise ValueError("excluded_token_count must be a non-negative integer.")
        if not isinstance(total_token_count, int) or total_token_count < 0:
            raise ValueError("total_token_count must be a non-negative integer.")

        schema = vectors[0].schema
        for vector in vectors:
            if not isinstance(vector, StylometricVector):
                raise TypeError("vectors must contain only StylometricVector objects.")
            if not self.schema_compatible(left=schema, right=vector.schema):
                raise FeatureSchemaMismatchError("all stylometric vectors must share a schema.")

        values = np.vstack([vector.values for vector in vectors]).astype(np.float32)
        masks = np.vstack([vector.valid_mask for vector in vectors]).astype(np.bool_)
        confidences = np.asarray(
            [max(self._EPSILON, vector.feature_confidence) for vector in vectors],
            dtype=np.float32,
        )

        centroid = self._masked_feature_median(values, masks)
        dispersion = self._masked_feature_mad(values, masks, centroid)
        robust_center = centroid
        robust_scale = dispersion

        analyzed_tokens = sum(vector.token_count for vector in vectors)
        excluded_ratio = 0.0 if total_token_count == 0 else excluded_token_count / total_token_count
        languages = sorted(
            {vector.language for vector in vectors if vector.language is not None}
        )
        return DocumentStyleFingerprint(
            document_id=document_id,
            schema=schema,
            centroid=centroid,
            dispersion=dispersion,
            robust_center=robust_center,
            robust_scale=robust_scale,
            domain=vectors[0].domain,
            language=languages[0] if len(languages) == 1 else None,
            window_count=len(vectors),
            token_count=analyzed_tokens,
            feature_confidence_mean=float(np.mean(confidences)) if len(confidences) else 0.0,
            excluded_token_count=excluded_token_count,
            excluded_token_ratio=float(min(1.0, max(0.0, excluded_ratio))),
            metadata={
                "valid_feature_min": int(np.min(np.sum(masks, axis=1))) if len(vectors) else 0,
                "valid_feature_max": int(np.max(np.sum(masks, axis=1))) if len(vectors) else 0,
            },
        )

    def score_chunks(
        self,
        *,
        fingerprint: DocumentStyleFingerprint,
        chunk_profiles: Sequence[ChunkStyleProfile],
    ) -> tuple[StyleAnomalyScore, ...]:
        """Score each chunk profile against the global fingerprint."""

        if not isinstance(fingerprint, DocumentStyleFingerprint):
            raise TypeError("fingerprint must be a DocumentStyleFingerprint.")
        if not isinstance(chunk_profiles, Sequence):
            raise TypeError("chunk_profiles must be a sequence.")

        scores: list[StyleAnomalyScore] = []
        for profile in chunk_profiles:
            if not isinstance(profile, ChunkStyleProfile):
                raise TypeError("chunk_profiles must contain ChunkStyleProfile objects.")
            if not self.schema_compatible(left=profile.vector.schema, right=fingerprint.schema):
                raise FeatureSchemaMismatchError("chunk profile schema does not match fingerprint.")

            warnings: list[str] = []
            raw_distance = self.distance(vector=profile.vector, fingerprint=fingerprint)
            normalized_score = raw_distance
            severity = self.classify_severity(normalized_score=normalized_score)
            confidence = self._score_confidence(profile.vector)
            if confidence < self._config.min_feature_confidence:
                warnings.append(
                    "feature confidence below configured minimum; anomaly decision is weak."
                )
            contributions = self.feature_contributions(
                vector=profile.vector,
                fingerprint=fingerprint,
            )
            contributing_features = tuple(
                key
                for key, _ in sorted(
                    contributions.items(),
                    key=lambda item: (-item[1], item[0]),
                )[:8]
            )
            scores.append(
                StyleAnomalyScore(
                    window_id=profile.window.window_id,
                    document_id=profile.window.document_id,
                    token_start=profile.window.token_start,
                    token_end=profile.window.token_end,
                    char_start=profile.window.char_start,
                    char_end=profile.window.char_end,
                    domain=profile.window.domain,
                    distance_metric=self._config.distance_metric,
                    raw_distance=raw_distance,
                    normalized_score=normalized_score,
                    severity=severity,
                    is_anomalous=(
                        normalized_score >= self._config.anomaly_threshold
                        and confidence >= self._config.min_feature_confidence
                    ),
                    contributing_features=contributing_features,
                    feature_contributions=contributions,
                    confidence=confidence,
                    warnings=tuple(warnings),
                )
            )
        return tuple(scores)

    def distance(
        self,
        *,
        vector: StylometricVector,
        fingerprint: DocumentStyleFingerprint,
        metric: DistanceMetric | None = None,
    ) -> float:
        """Compute distance between one local vector and the global fingerprint."""

        if not isinstance(vector, StylometricVector):
            raise TypeError("vector must be a StylometricVector.")
        if not isinstance(fingerprint, DocumentStyleFingerprint):
            raise TypeError("fingerprint must be a DocumentStyleFingerprint.")
        if not self.schema_compatible(left=vector.schema, right=fingerprint.schema):
            raise FeatureSchemaMismatchError("vector and fingerprint schemas are incompatible.")
        selected = metric or self._config.distance_metric
        if not isinstance(selected, DistanceMetric):
            selected = DistanceMetric(selected)

        center = fingerprint.robust_center if fingerprint.robust_center is not None else fingerprint.centroid
        scale = fingerprint.robust_scale if fingerprint.robust_scale is not None else fingerprint.dispersion
        if scale is None:
            scale = np.ones_like(fingerprint.centroid, dtype=np.float32)
        valid_mask = self._valid_mask(vector=vector, fingerprint=fingerprint)

        if selected == DistanceMetric.ROBUST_Z_SCORE:
            return self.robust_z_score_distance(
                vector=vector.values,
                center=center,
                scale=scale,
                valid_mask=valid_mask,
            )
        if selected == DistanceMetric.COSINE_DISTANCE:
            return self.cosine_distance(
                vector=vector.values,
                centroid=fingerprint.centroid,
                valid_mask=valid_mask,
            )
        if selected in {DistanceMetric.MAHALANOBIS, DistanceMetric.REGULARIZED_MAHALANOBIS}:
            covariance = np.diag(np.maximum(scale, self._EPSILON) ** 2).astype(np.float32)
            regularization = (
                self._config.covariance_regularization
                if selected == DistanceMetric.REGULARIZED_MAHALANOBIS
                else None
            )
            return self.mahalanobis_distance(
                vector=vector.values,
                centroid=fingerprint.centroid,
                covariance=covariance,
                valid_mask=valid_mask,
                regularization=regularization,
            )

        robust = self.robust_z_score_distance(
            vector=vector.values,
            center=center,
            scale=scale,
            valid_mask=valid_mask,
        )
        cosine = self.cosine_distance(
            vector=vector.values,
            centroid=fingerprint.centroid,
            valid_mask=valid_mask,
        )
        mahalanobis = 0.0
        if fingerprint.window_count >= self._config.min_covariance_windows:
            covariance = np.diag(np.maximum(scale, self._EPSILON) ** 2).astype(np.float32)
            mahalanobis = self.mahalanobis_distance(
                vector=vector.values,
                centroid=fingerprint.centroid,
                covariance=covariance,
                valid_mask=valid_mask,
                regularization=self._config.covariance_regularization,
            )
        return float((0.70 * robust) + (0.20 * min(10.0, cosine * 5.0)) + (0.10 * mahalanobis))

    def robust_z_score_distance(
        self,
        *,
        vector: FloatVector,
        center: FloatVector,
        scale: FloatVector,
        valid_mask: Sequence[bool],
    ) -> float:
        """Compute max robust z-score distance over valid features."""

        values = np.asarray(vector, dtype=np.float32)
        centers = np.asarray(center, dtype=np.float32)
        scales = np.asarray(scale, dtype=np.float32)
        mask = np.asarray(valid_mask, dtype=np.bool_)
        self._validate_metric_arrays(values, centers, mask)
        if scales.shape != values.shape:
            raise ValueError("scale must match vector shape.")
        selected = mask & np.isfinite(values) & np.isfinite(centers) & np.isfinite(scales)
        if not np.any(selected):
            return 0.0
        safe_scale = np.maximum(np.abs(scales[selected]), self._EPSILON)
        z_scores = np.abs((values[selected] - centers[selected]) / safe_scale)
        return float(np.max(z_scores)) if z_scores.size else 0.0

    def cosine_distance(
        self,
        *,
        vector: FloatVector,
        centroid: FloatVector,
        valid_mask: Sequence[bool],
    ) -> float:
        """Compute cosine distance over valid features only."""

        values = np.asarray(vector, dtype=np.float32)
        centers = np.asarray(centroid, dtype=np.float32)
        mask = np.asarray(valid_mask, dtype=np.bool_)
        self._validate_metric_arrays(values, centers, mask)
        selected = mask & np.isfinite(values) & np.isfinite(centers)
        if not np.any(selected):
            return 0.0
        left = values[selected]
        right = centers[selected]
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= self._EPSILON:
            return 0.0
        similarity = float(np.dot(left, right) / denominator)
        return float(max(0.0, min(2.0, 1.0 - similarity)))

    def mahalanobis_distance(
        self,
        *,
        vector: FloatVector,
        centroid: FloatVector,
        covariance: FloatMatrix,
        valid_mask: Sequence[bool],
        regularization: float | None = None,
    ) -> float:
        """Compute Mahalanobis or regularized Mahalanobis distance."""

        values = np.asarray(vector, dtype=np.float32)
        centers = np.asarray(centroid, dtype=np.float32)
        matrix = np.asarray(covariance, dtype=np.float32)
        mask = np.asarray(valid_mask, dtype=np.bool_)
        self._validate_metric_arrays(values, centers, mask)
        if matrix.shape != (values.shape[0], values.shape[0]):
            raise ValueError("covariance must be square with vector dimension.")
        selected_indexes = np.flatnonzero(mask & np.isfinite(values) & np.isfinite(centers))
        if selected_indexes.size == 0:
            return 0.0
        sub_covariance = matrix[np.ix_(selected_indexes, selected_indexes)].astype(np.float64)
        if regularization is not None:
            if not isinstance(regularization, (int, float)) or regularization < 0.0:
                raise ValueError("regularization must be non-negative or None.")
            sub_covariance += np.eye(sub_covariance.shape[0], dtype=np.float64) * float(
                regularization
            )
        delta = (values[selected_indexes] - centers[selected_indexes]).astype(np.float64)
        inverse = np.linalg.pinv(sub_covariance, hermitian=True)
        distance_sq = float(delta.T @ inverse @ delta)
        return float(math.sqrt(max(0.0, distance_sq)))

    def feature_contributions(
        self,
        *,
        vector: StylometricVector,
        fingerprint: DocumentStyleFingerprint,
    ) -> Mapping[str, float]:
        """Estimate largest robust-z feature contributions."""

        center = fingerprint.robust_center if fingerprint.robust_center is not None else fingerprint.centroid
        scale = fingerprint.robust_scale if fingerprint.robust_scale is not None else fingerprint.dispersion
        if scale is None:
            scale = np.ones_like(fingerprint.centroid, dtype=np.float32)
        valid = self._valid_mask(vector=vector, fingerprint=fingerprint)
        contributions: dict[str, float] = {}
        for index, feature_name in enumerate(vector.schema.feature_names):
            if not bool(valid[index]):
                continue
            denominator = max(float(abs(scale[index])), self._EPSILON)
            score = abs(float(vector.values[index] - center[index])) / denominator
            if math.isfinite(score):
                contributions[feature_name] = score
        ordered = sorted(contributions.items(), key=lambda item: (-item[1], item[0]))[:12]
        return dict(ordered)

    def classify_severity(self, *, normalized_score: float) -> AnomalySeverity:
        """Convert numeric anomaly score into a stable severity label."""

        if not isinstance(normalized_score, (int, float)) or not math.isfinite(
            float(normalized_score)
        ):
            raise ValueError("normalized_score must be finite.")
        score = float(normalized_score)
        if score > self._config.high_anomaly_threshold:
            return AnomalySeverity.EXTREME
        if score > self._config.anomaly_threshold:
            return AnomalySeverity.HIGH
        if score >= self._config.anomaly_threshold * 0.50:
            return AnomalySeverity.MODERATE
        if score > 0.0:
            return AnomalySeverity.LOW
        return AnomalySeverity.NONE

    def verify_author_profile(
        self,
        *,
        document_fingerprint: DocumentStyleFingerprint,
        author_profile: AuthorStyleProfile | None,
    ) -> AuthorVerificationResult:
        """Compare a document fingerprint against a historical author profile."""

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
        if not isinstance(document_fingerprint, DocumentStyleFingerprint):
            raise TypeError("document_fingerprint must be a DocumentStyleFingerprint.")
        if not isinstance(author_profile, AuthorStyleProfile):
            raise TypeError("author_profile must be an AuthorStyleProfile or None.")
        if not self.schema_compatible(
            left=document_fingerprint.schema,
            right=author_profile.schema,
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
                skip_reason="feature_schema_mismatch",
            )
        if document_fingerprint.domain != author_profile.domain:
            return AuthorVerificationResult(
                author_id=author_profile.author_id,
                profile_id=author_profile.profile_id,
                attempted=False,
                matched_author_profile=None,
                distance_metric=None,
                raw_distance=None,
                normalized_similarity=None,
                confidence=0.0,
                skip_reason="style_domain_mismatch",
            )
        if (
            document_fingerprint.language is not None
            and author_profile.language is not None
            and document_fingerprint.language.casefold() != author_profile.language.casefold()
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
                skip_reason="language_mismatch",
            )

        valid = np.ones((len(document_fingerprint.schema),), dtype=np.bool_)
        if author_profile.covariance is not None and (
            self._config.distance_metric
            in {DistanceMetric.MAHALANOBIS, DistanceMetric.REGULARIZED_MAHALANOBIS}
        ):
            distance = self.mahalanobis_distance(
                vector=document_fingerprint.centroid,
                centroid=author_profile.centroid,
                covariance=author_profile.covariance,
                valid_mask=valid,
                regularization=self._config.covariance_regularization,
            )
        elif author_profile.robust_center is not None and author_profile.robust_scale is not None:
            distance = self.robust_z_score_distance(
                vector=document_fingerprint.centroid,
                center=author_profile.robust_center,
                scale=author_profile.robust_scale,
                valid_mask=valid,
            )
        else:
            distance = self.cosine_distance(
                vector=document_fingerprint.centroid,
                centroid=author_profile.centroid,
                valid_mask=valid,
            ) * 5.0

        similarity = 1.0 / (1.0 + max(0.0, distance))
        profile_strength = min(1.0, author_profile.sample_window_count / 20.0)
        confidence = min(
            1.0,
            document_fingerprint.feature_confidence_mean * (0.50 + 0.50 * profile_strength),
        )
        return AuthorVerificationResult(
            author_id=author_profile.author_id,
            profile_id=author_profile.profile_id,
            attempted=True,
            matched_author_profile=similarity >= self._config.author_match_threshold,
            distance_metric=self._config.distance_metric,
            raw_distance=float(distance),
            normalized_similarity=float(similarity),
            confidence=float(confidence),
        )

    def schema_compatible(self, *, left: FeatureSchema, right: FeatureSchema) -> bool:
        """Return whether two feature schemas are compatible for comparison."""

        if not isinstance(left, FeatureSchema) or not isinstance(right, FeatureSchema):
            raise TypeError("left and right must be FeatureSchema objects.")
        return (
            left.schema_id == right.schema_id
            and left.version == right.version
            and left.feature_names == right.feature_names
            and left.feature_groups == right.feature_groups
        )

    @classmethod
    def _weighted_feature_mean(
        cls,
        values: np.ndarray,
        masks: np.ndarray,
        confidences: np.ndarray,
    ) -> FloatVector:
        weights = masks.astype(np.float32) * confidences[:, None]
        numerator = np.sum(values * weights, axis=0, dtype=np.float64)
        denominator = np.sum(weights, axis=0, dtype=np.float64)
        mean = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float64),
            where=denominator > cls._EPSILON,
        )
        return np.ascontiguousarray(mean.astype(np.float32))

    @classmethod
    def _masked_feature_std(
        cls,
        values: np.ndarray,
        masks: np.ndarray,
        center: np.ndarray,
    ) -> FloatVector:
        output = np.ones((values.shape[1],), dtype=np.float32)
        for index in range(values.shape[1]):
            selected = values[masks[:, index], index]
            output[index] = (
                np.float32(max(cls._EPSILON, float(np.std(selected))))
                if selected.size > 1
                else np.float32(1.0)
            )
        return np.ascontiguousarray(output)

    @classmethod
    def _masked_feature_median(cls, values: np.ndarray, masks: np.ndarray) -> FloatVector:
        output = np.zeros((values.shape[1],), dtype=np.float32)
        for index in range(values.shape[1]):
            selected = values[masks[:, index], index]
            output[index] = (
                np.float32(float(np.median(selected))) if selected.size else np.float32(0.0)
            )
        return np.ascontiguousarray(output)

    @classmethod
    def _masked_feature_mad(
        cls,
        values: np.ndarray,
        masks: np.ndarray,
        center: np.ndarray,
    ) -> FloatVector:
        output = np.ones((values.shape[1],), dtype=np.float32)
        for index in range(values.shape[1]):
            selected = values[masks[:, index], index]
            if selected.size <= 1:
                output[index] = np.float32(cls._EPSILON)
                continue
            mad = float(np.median(np.abs(selected - center[index])))
            output[index] = np.float32(max(cls._EPSILON, mad))
        return np.ascontiguousarray(output)

    @staticmethod
    def _validate_metric_arrays(
        vector: np.ndarray,
        centroid: np.ndarray,
        valid_mask: np.ndarray,
    ) -> None:
        if vector.ndim != 1 or centroid.ndim != 1 or valid_mask.ndim != 1:
            raise ValueError("metric arrays must be 1-dimensional.")
        if vector.shape != centroid.shape or vector.shape != valid_mask.shape:
            raise ValueError("metric arrays must share the same shape.")

    @staticmethod
    def _validate_document_id(document_id: object) -> None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")

    def _valid_mask(
        self,
        *,
        vector: StylometricVector,
        fingerprint: DocumentStyleFingerprint,
    ) -> np.ndarray:
        mask = vector.valid_mask.copy()
        mask &= np.isfinite(vector.values)
        mask &= np.isfinite(fingerprint.centroid)
        return mask

    def _score_confidence(self, vector: StylometricVector) -> float:
        valid_ratio = float(np.sum(vector.valid_mask)) / max(1, len(vector.valid_mask))
        return float(min(1.0, max(0.0, vector.feature_confidence * valid_ratio)))
