"""Stage 5 orchestration for intrinsic stylometry and author verification."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import time
from typing import Mapping, Sequence

import numpy as np

from .anomaly_detector import StyleAnomalyDetector
from .author_profile import AuthorProfileComparator
from .domain_filter import StyleDomainFilter
from .exceptions import FeatureExtractionError, InsufficientTextError
from .feature_extractor import StylometricFeatureExtractor
from .models import (
    AnomalySeverity,
    AuthorStyleProfile,
    AuthorVerificationResult,
    ChunkStyleProfile,
    DocumentStyleFingerprint,
    StyleAnomalyScore,
    StyleSpan,
    StyleWindow,
    StylometricVector,
    StylometryConfig,
    StylometryDiagnostics,
    StylometryResult,
)
from .protocols import AuthorProfileStore, DocumentStyleScopeProvider


class StylometryOrchestrator:
    """Coordinate the full Stage 5 stylometry pipeline."""

    def __init__(
        self,
        *,
        config: StylometryConfig,
        document_provider: DocumentStyleScopeProvider,
        feature_extractor: StylometricFeatureExtractor | None = None,
        anomaly_detector: StyleAnomalyDetector | None = None,
        domain_filter: StyleDomainFilter | None = None,
        author_profile_store: AuthorProfileStore | None = None,
    ) -> None:
        """Create a Stage 5 orchestrator."""

        if not isinstance(config, StylometryConfig):
            raise TypeError("config must be a StylometryConfig.")
        if not isinstance(document_provider, DocumentStyleScopeProvider):
            raise TypeError("document_provider must implement DocumentStyleScopeProvider.")
        if feature_extractor is not None and not isinstance(
            feature_extractor,
            StylometricFeatureExtractor,
        ):
            raise TypeError("feature_extractor must be StylometricFeatureExtractor or None.")
        if anomaly_detector is not None and not isinstance(
            anomaly_detector,
            StyleAnomalyDetector,
        ):
            raise TypeError("anomaly_detector must be StyleAnomalyDetector or None.")
        if domain_filter is not None and not isinstance(domain_filter, StyleDomainFilter):
            raise TypeError("domain_filter must be StyleDomainFilter or None.")
        if author_profile_store is not None and not isinstance(
            author_profile_store,
            AuthorProfileStore,
        ):
            raise TypeError("author_profile_store must implement AuthorProfileStore.")

        self._config = config
        self._document_provider = document_provider
        self._feature_extractor = feature_extractor or StylometricFeatureExtractor(
            config=config
        )
        self._anomaly_detector = anomaly_detector or StyleAnomalyDetector(config=config)
        self._domain_filter = domain_filter or StyleDomainFilter(config=config)
        self._author_profile_store = author_profile_store
        self._author_profile_comparator = AuthorProfileComparator()

    @property
    def config(self) -> StylometryConfig:
        """Return immutable Stage 5 configuration."""

        return self._config

    def analyze_document(
        self,
        *,
        document_id: str,
        author_id: str | None = None,
    ) -> StylometryResult:
        """Run full Stage 5 stylometry analysis for one document."""

        started = time.perf_counter()
        warnings: list[str] = []
        text, tokens, metadata = self.load_document(document_id=document_id)
        if len(tokens) < self._config.min_document_tokens:
            warnings.append(
                f"document token count below min_document_tokens: "
                f"{len(tokens)} < {self._config.min_document_tokens}."
            )

        spans = self.classify_domains(
            document_id=document_id,
            text=text,
            tokens=tokens,
            metadata=metadata,
        )
        language = self._language_from_metadata(metadata)
        windows = self.build_windows(
            document_id=document_id,
            text=text,
            tokens=tokens,
            spans=spans,
            language=language,
        )
        if not windows:
            raise InsufficientTextError("no analyzable stylometric windows were built.")

        chunk_profiles = self.extract_features(windows=windows)
        if not chunk_profiles:
            raise InsufficientTextError("no stylometric feature vectors were extracted.")

        low_confidence_count = sum(
            1
            for profile in chunk_profiles
            if profile.vector.feature_confidence < self._config.min_feature_confidence
        )
        if low_confidence_count:
            warnings.append(
                f"{low_confidence_count} stylometric windows have low feature confidence."
            )

        excluded_token_count = self._domain_filter.excluded_token_count(spans=spans)
        fingerprint = self.build_fingerprint(
            document_id=document_id,
            chunk_profiles=chunk_profiles,
            excluded_token_count=excluded_token_count,
            total_token_count=len(tokens),
        )
        anomaly_scores = self.score_anomalies(
            fingerprint=fingerprint,
            chunk_profiles=chunk_profiles,
        )
        for score in anomaly_scores:
            warnings.extend(score.warnings)

        author_profile = self.fetch_author_profile(
            author_id=author_id,
            fingerprint=fingerprint,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        diagnostics = StylometryDiagnostics(
            total_tokens=len(tokens),
            analyzed_tokens=fingerprint.token_count,
            excluded_tokens=excluded_token_count,
            excluded_token_ratio=fingerprint.excluded_token_ratio,
            style_windows_built=len(windows),
            style_windows_analyzed=len(chunk_profiles),
            style_windows_skipped=max(0, len(windows) - len(chunk_profiles)),
            feature_schema_id=fingerprint.schema.schema_id,
            feature_dimension=len(fingerprint.schema),
            author_profile_attempted=author_id is not None,
            author_profile_available=author_profile is not None,
            warnings=tuple(dict.fromkeys(warnings)),
            elapsed_ms=elapsed_ms,
        )
        return self.compose_result(
            document_id=document_id,
            author_id=author_id,
            fingerprint=fingerprint,
            chunk_profiles=chunk_profiles,
            anomaly_scores=anomaly_scores,
            author_profile=author_profile,
            diagnostics=diagnostics,
        )

    def load_document(
        self,
        *,
        document_id: str,
    ) -> tuple[str, tuple[str, ...], Mapping[str, str | int | float | bool]]:
        """Load normalized text, normalized tokens, and metadata."""

        self._validate_identity(document_id, "document_id")
        text = self._document_provider.get_document_text(document_id=document_id)
        tokens = self._document_provider.get_document_tokens(document_id=document_id)
        metadata = self._document_provider.get_document_metadata(document_id=document_id)
        if not isinstance(text, str):
            raise TypeError("document_provider.get_document_text must return a string.")
        if not isinstance(tokens, tuple):
            raise TypeError("document_provider.get_document_tokens must return tuple[str, ...].")
        if any(not isinstance(token, str) or token == "" for token in tokens):
            raise ValueError("document tokens must contain only non-empty strings.")
        if not isinstance(metadata, Mapping):
            raise TypeError("document metadata must be a mapping.")
        for value in metadata.values():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("document metadata float values must be finite.")
        return text, tokens, dict(metadata)

    def classify_domains(
        self,
        *,
        document_id: str,
        text: str,
        tokens: Sequence[str],
        metadata: Mapping[str, str | int | float | bool],
    ) -> tuple[StyleSpan, ...]:
        """Classify document spans into stylometric domains."""

        return self._domain_filter.classify_document_spans(
            document_id=document_id,
            text=text,
            tokens=tokens,
            metadata=metadata,
        )

    def build_windows(
        self,
        *,
        document_id: str,
        text: str,
        tokens: Sequence[str],
        spans: Sequence[StyleSpan],
        language: str | None,
    ) -> tuple[StyleWindow, ...]:
        """Build fixed-size stylometric analysis windows from included domains."""

        return self._domain_filter.build_style_windows(
            document_id=document_id,
            text=text,
            tokens=tokens,
            spans=spans,
            language=language,
        )

    def extract_features(
        self,
        *,
        windows: Sequence[StyleWindow],
    ) -> tuple[ChunkStyleProfile, ...]:
        """Extract stylometric vectors for all analysis windows."""

        if not isinstance(windows, Sequence):
            raise TypeError("windows must be a sequence.")
        profiles: list[ChunkStyleProfile] = []
        for window in windows:
            try:
                vector = self._feature_extractor.extract_window_vector(window=window)
            except (TypeError, ValueError, FeatureExtractionError) as exc:
                raise FeatureExtractionError(
                    f"failed to extract stylometric features for {window.window_id!r}: {exc}"
                ) from exc
            profiles.append(ChunkStyleProfile(window=window, vector=vector))
        return tuple(profiles)

    def build_fingerprint(
        self,
        *,
        document_id: str,
        chunk_profiles: Sequence[ChunkStyleProfile],
        excluded_token_count: int,
        total_token_count: int,
    ) -> DocumentStyleFingerprint:
        """Build the global document style fingerprint."""

        eligible_vectors = tuple(
            profile.vector
            for profile in chunk_profiles
            if profile.vector.feature_confidence >= self._config.min_feature_confidence
            and bool(np.any(profile.vector.valid_mask))
        )
        if not eligible_vectors:
            eligible_vectors = tuple(
                profile.vector for profile in chunk_profiles if bool(np.any(profile.vector.valid_mask))
            )
        if not eligible_vectors:
            raise InsufficientTextError("no valid stylometric vectors for fingerprint.")
        return self._anomaly_detector.build_document_fingerprint(
            document_id=document_id,
            vectors=eligible_vectors,
            excluded_token_count=excluded_token_count,
            total_token_count=total_token_count,
        )

    def score_anomalies(
        self,
        *,
        fingerprint: DocumentStyleFingerprint,
        chunk_profiles: Sequence[ChunkStyleProfile],
    ) -> tuple[StyleAnomalyScore, ...]:
        """Score local stylometric windows against the document fingerprint."""

        return self._anomaly_detector.score_chunks(
            fingerprint=fingerprint,
            chunk_profiles=chunk_profiles,
        )

    def fetch_author_profile(
        self,
        *,
        author_id: str | None,
        fingerprint: DocumentStyleFingerprint,
    ) -> AuthorStyleProfile | None:
        """Fetch the best matching historical author profile, if available."""

        if author_id is None:
            return None
        self._validate_identity(author_id, "author_id")
        if self._author_profile_store is None:
            return None
        return self._author_profile_store.get_author_profile(
            author_id=author_id,
            domain=fingerprint.domain,
            language=fingerprint.language,
        )

    def compose_result(
        self,
        *,
        document_id: str,
        author_id: str | None,
        fingerprint: DocumentStyleFingerprint,
        chunk_profiles: Sequence[ChunkStyleProfile],
        anomaly_scores: Sequence[StyleAnomalyScore],
        author_profile: AuthorStyleProfile | None,
        diagnostics: StylometryDiagnostics,
    ) -> StylometryResult:
        """Compose the canonical Stage 5 ``StylometryResult``."""

        author_verification = self._author_verification(
            author_id=author_id,
            fingerprint=fingerprint,
            author_profile=author_profile,
        )
        anomalous_scores = [score for score in anomaly_scores if score.is_anomalous]
        anomalous_token_indexes = {
            token_index
            for score in anomalous_scores
            for token_index in range(score.token_start, score.token_end)
        }
        anomaly_values = [score.normalized_score for score in anomaly_scores]
        feature_vector = dict(
            self.build_feature_vector(
                fingerprint=fingerprint,
                anomaly_scores=anomaly_scores,
                author_profile_result_available=author_verification is not None,
                diagnostics=diagnostics,
            )
        )
        if author_verification is not None:
            feature_vector["author_match_confidence"] = author_verification.confidence
            feature_vector["stylometry_author_match_confidence"] = (
                author_verification.confidence
            )
            feature_vector["stylometry_author_profile_distance"] = (
                author_verification.raw_distance
                if author_verification.raw_distance is not None
                else 0.0
            )
            feature_vector["stylometry_author_profile_similarity"] = (
                author_verification.normalized_similarity
                if author_verification.normalized_similarity is not None
                else 0.0
            )
            feature_vector["stylometry_author_profile_matched"] = bool(
                author_verification.matched_author_profile
            )

        return StylometryResult(
            document_id=document_id,
            author_id=author_id,
            fingerprint=fingerprint,
            chunk_profiles=tuple(chunk_profiles),
            anomaly_scores=tuple(anomaly_scores),
            author_verification=author_verification,
            anomalous_window_count=len(anomalous_scores),
            anomalous_token_count=len(anomalous_token_indexes),
            anomalous_token_ratio=(
                0.0
                if fingerprint.token_count == 0
                else min(1.0, len(anomalous_token_indexes) / fingerprint.token_count)
            ),
            max_anomaly_score=max(anomaly_values, default=0.0),
            mean_anomaly_score=(
                sum(anomaly_values) / len(anomaly_values) if anomaly_values else 0.0
            ),
            diagnostics=diagnostics,
            feature_vector=feature_vector,
            stage5_config_digest=self.config_digest(),
        )

    def build_feature_vector(
        self,
        *,
        fingerprint: DocumentStyleFingerprint,
        anomaly_scores: Sequence[StyleAnomalyScore],
        author_profile_result_available: bool,
        diagnostics: StylometryDiagnostics,
    ) -> Mapping[str, float | int | bool | str]:
        """Build deterministic Stage 6 ML Fusion scalar features."""

        scores = [score.normalized_score for score in anomaly_scores]
        anomalous = [score for score in anomaly_scores if score.is_anomalous]
        anomalous_token_indexes = {
            token_index
            for score in anomalous
            for token_index in range(score.token_start, score.token_end)
        }
        confidence_values = [score.confidence for score in anomaly_scores]
        max_anomaly_score = max(scores, default=0.0)
        mean_anomaly_score = sum(scores) / len(scores) if scores else 0.0
        anomalous_window_count = len(anomalous)
        author_match_confidence = 0.0
        return {
            "max_anomaly_score": max_anomaly_score,
            "mean_anomaly_score": mean_anomaly_score,
            "anomalous_window_count": anomalous_window_count,
            "author_match_confidence": author_match_confidence,
            "stylometry_window_count": len(anomaly_scores),
            "stylometry_anomalous_window_count": anomalous_window_count,
            "stylometry_anomalous_token_ratio": (
                0.0
                if fingerprint.token_count == 0
                else min(1.0, len(anomalous_token_indexes) / fingerprint.token_count)
            ),
            "stylometry_max_anomaly_score": max_anomaly_score,
            "stylometry_mean_anomaly_score": mean_anomaly_score,
            "stylometry_high_severity_count": sum(
                1
                for score in anomaly_scores
                if score.severity in {AnomalySeverity.HIGH, AnomalySeverity.EXTREME}
            ),
            "stylometry_feature_confidence_mean": (
                sum(confidence_values) / len(confidence_values)
                if confidence_values
                else 0.0
            ),
            "stylometry_excluded_token_ratio": fingerprint.excluded_token_ratio,
            "stylometry_domain_excluded_ratio": diagnostics.excluded_token_ratio,
            "stylometry_author_profile_attempted": diagnostics.author_profile_attempted,
            "stylometry_author_profile_available": diagnostics.author_profile_available
            and author_profile_result_available,
            "stylometry_author_match_confidence": author_match_confidence,
            "stylometry_author_profile_distance": 0.0,
            "stylometry_analyzed_token_count": fingerprint.token_count,
            "stylometry_total_token_count": diagnostics.total_tokens,
            "stylometry_config_digest": self.config_digest(),
        }

    def config_digest(self) -> str:
        """Return a stable SHA-256 digest of Stage 5 configuration."""

        payload = self._json_safe(asdict(self._config))
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return f"sha256:{hashlib.sha256(encoded).hexdigest()}"

    def _author_verification(
        self,
        *,
        author_id: str | None,
        fingerprint: DocumentStyleFingerprint,
        author_profile: AuthorStyleProfile | None,
    ) -> AuthorVerificationResult | None:
        if author_id is None:
            return None
        if author_profile is None:
            return AuthorVerificationResult(
                author_id=author_id,
                profile_id=None,
                attempted=False,
                matched_author_profile=None,
                distance_metric=None,
                raw_distance=None,
                normalized_similarity=None,
                confidence=0.0,
                skip_reason="author_profile_unavailable",
            )
        return self._author_profile_comparator.verify_authorship(
            document_fingerprint=fingerprint,
            author_profile=author_profile,
            metric=self._config.distance_metric,
            author_match_threshold=self._config.author_match_threshold,
        )

    @staticmethod
    def _language_from_metadata(
        metadata: Mapping[str, str | int | float | bool],
    ) -> str | None:
        language = metadata.get("language")
        return language if isinstance(language, str) and language.strip() else None

    @staticmethod
    def _validate_identity(value: object, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")

    @classmethod
    def _json_safe(cls, value: object) -> object:
        if isinstance(value, tuple):
            return [cls._json_safe(item) for item in value]
        if hasattr(value, "value"):
            return getattr(value, "value")
        if isinstance(value, Mapping):
            return {str(key): cls._json_safe(item) for key, item in sorted(value.items())}
        return value
