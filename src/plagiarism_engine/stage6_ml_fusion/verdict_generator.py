"""Final Stage 6 verdict orchestration."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import math
from typing import Mapping, Sequence

from .calibration import (
    CalibrationDecision,
    StrictnessLevel,
    ThresholdCalibrator,
    VerdictLabel,
)
from .explanations import ExplanationMapper, VerdictExplanation
from .feature_aggregation import (
    AggregatedFeatureVector,
    FeatureAggregator,
    RawFeatureValue,
)
from .ml_engine import MLFusionEngine, ModelPrediction, RulesetFusionEngine


@dataclass(frozen=True, slots=True)
class PlagiarismVerdict:
    """Canonical Stage 6 output for downstream consumers and audit logs."""

    document_id: str | None
    source_document_id: str | None
    probability: float
    label: VerdictLabel
    strictness: StrictnessLevel
    should_review: bool
    decision: CalibrationDecision
    prediction: ModelPrediction
    feature_vector: AggregatedFeatureVector
    explanation: VerdictExplanation
    raw_features: Mapping[str, float]
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.document_id is not None and (
            not isinstance(self.document_id, str) or not self.document_id.strip()
        ):
            raise ValueError("document_id must be a non-empty string or None.")
        if self.source_document_id is not None and (
            not isinstance(self.source_document_id, str) or not self.source_document_id.strip()
        ):
            raise ValueError("source_document_id must be a non-empty string or None.")
        if not isinstance(self.probability, (int, float)) or not math.isfinite(
            float(self.probability)
        ):
            raise ValueError("probability must be finite.")
        if self.probability < 0.0 or self.probability > 1.0:
            raise ValueError("probability must be in [0.0, 1.0].")
        if not isinstance(self.label, VerdictLabel):
            object.__setattr__(self, "label", VerdictLabel(self.label))
        if not isinstance(self.strictness, StrictnessLevel):
            object.__setattr__(self, "strictness", StrictnessLevel(self.strictness))
        if not isinstance(self.should_review, bool):
            raise TypeError("should_review must be a boolean.")
        if not isinstance(self.decision, CalibrationDecision):
            raise TypeError("decision must be a CalibrationDecision.")
        if not isinstance(self.prediction, ModelPrediction):
            raise TypeError("prediction must be a ModelPrediction.")
        if not isinstance(self.feature_vector, AggregatedFeatureVector):
            raise TypeError("feature_vector must be an AggregatedFeatureVector.")
        if not isinstance(self.explanation, VerdictExplanation):
            raise TypeError("explanation must be a VerdictExplanation.")
        if not isinstance(self.raw_features, Mapping):
            raise TypeError("raw_features must be a mapping.")
        if not isinstance(self.warnings, tuple):
            raise TypeError("warnings must be a tuple.")


class VerdictGenerator:
    """Sequence the full Stage 6 feature, inference, calibration, and explanation flow."""

    def __init__(
        self,
        *,
        feature_aggregator: FeatureAggregator | None = None,
        fusion_engine: MLFusionEngine | None = None,
        threshold_calibrator: ThresholdCalibrator | None = None,
        explanation_mapper: ExplanationMapper | None = None,
    ) -> None:
        """Create the Stage 6 verdict generator."""

        if feature_aggregator is not None and not isinstance(
            feature_aggregator,
            FeatureAggregator,
        ):
            raise TypeError("feature_aggregator must be FeatureAggregator or None.")
        if fusion_engine is not None and not isinstance(fusion_engine, MLFusionEngine):
            raise TypeError("fusion_engine must implement MLFusionEngine.")
        if threshold_calibrator is not None and not isinstance(
            threshold_calibrator,
            ThresholdCalibrator,
        ):
            raise TypeError("threshold_calibrator must be ThresholdCalibrator or None.")
        if explanation_mapper is not None and not isinstance(
            explanation_mapper,
            ExplanationMapper,
        ):
            raise TypeError("explanation_mapper must be ExplanationMapper or None.")

        self._feature_aggregator = feature_aggregator or FeatureAggregator()
        self._fusion_engine = fusion_engine or RulesetFusionEngine(
            schema=self._feature_aggregator.schema
        )
        self._threshold_calibrator = threshold_calibrator or ThresholdCalibrator()
        self._explanation_mapper = explanation_mapper or ExplanationMapper()

    def generate(
        self,
        *,
        stage1_results: Sequence[object] = (),
        stage2_results: Sequence[object] = (),
        stage3_results: Sequence[object] = (),
        stage4_results: Sequence[object] = (),
        stage5_results: Sequence[object] = (),
        raw_features: Mapping[str, object] | None = None,
        strictness: StrictnessLevel = StrictnessLevel.STANDARD,
        document_id: str | None = None,
        source_document_id: str | None = None,
    ) -> PlagiarismVerdict:
        """Generate the final plagiarism verdict from Stage 1-5 outputs."""

        if not isinstance(strictness, StrictnessLevel):
            strictness = StrictnessLevel(strictness)
        merged_raw_features = self.collect_raw_features(
            stage1_results=stage1_results,
            stage2_results=stage2_results,
            stage3_results=stage3_results,
            stage4_results=stage4_results,
            stage5_results=stage5_results,
            raw_features=raw_features or {},
        )
        inferred_document_id = document_id or self._infer_attr(
            "document_id",
            stage5_results,
            stage4_results,
            stage3_results,
            stage2_results,
            stage1_results,
        ) or self._infer_attr(
            "suspicious_document_id",
            stage5_results,
            stage4_results,
            stage3_results,
            stage2_results,
            stage1_results,
        )
        inferred_source_id = source_document_id or self._infer_attr(
            "source_document_id",
            stage4_results,
            stage3_results,
            stage2_results,
            stage1_results,
        )

        aggregated = self._feature_aggregator.aggregate(raw_features=merged_raw_features)
        prediction = self._fusion_engine.predict(features=aggregated)
        decision = self._threshold_calibrator.decide(
            probability=prediction.probability,
            strictness=strictness,
        )
        warnings = tuple(
            dict.fromkeys(
                tuple(aggregated.warnings)
                + tuple(prediction.warnings)
            )
        )
        explanation = self._explanation_mapper.build_explanation(
            decision=decision,
            attributions=prediction.attributions,
            warnings=warnings,
        )
        return PlagiarismVerdict(
            document_id=inferred_document_id,
            source_document_id=inferred_source_id,
            probability=prediction.probability,
            label=decision.label,
            strictness=strictness,
            should_review=decision.within_review_margin,
            decision=decision,
            prediction=prediction,
            feature_vector=aggregated,
            explanation=explanation,
            raw_features=merged_raw_features,
            warnings=warnings,
        )

    def collect_raw_features(
        self,
        *,
        stage1_results: Sequence[object] = (),
        stage2_results: Sequence[object] = (),
        stage3_results: Sequence[object] = (),
        stage4_results: Sequence[object] = (),
        stage5_results: Sequence[object] = (),
        raw_features: Mapping[str, object] | None = None,
    ) -> dict[str, float]:
        """Collect and reduce raw Stage 1-5 features for schema aggregation."""

        buckets: dict[str, list[float]] = {}
        self._collect_stage1(stage1_results, buckets)
        self._collect_stage(stage2_results, "stage2", buckets)
        self._collect_stage(stage3_results, "stage3", buckets)
        self._collect_stage(stage4_results, "stage4", buckets)
        self._collect_stage5(stage5_results, buckets)
        for key, value in dict(raw_features or {}).items():
            self._append_feature(buckets, str(key), value)
        return {
            key: self._reduce_feature_values(key, values)
            for key, values in sorted(buckets.items())
            if values
        }

    def _collect_stage1(
        self,
        results: Sequence[object],
        buckets: dict[str, list[float]],
    ) -> None:
        if not isinstance(results, Sequence):
            raise TypeError("stage1_results must be a sequence.")
        similarities: list[float] = []
        matched_bands = 0.0
        candidate_count = 0.0
        for result in results:
            features = self._object_feature_mapping(result)
            if features:
                self._append_prefixed_mapping(buckets, "stage1", features)
                continue
            estimated_similarity = getattr(result, "estimated_similarity", None)
            if estimated_similarity is not None:
                coerced = self._coerce_optional_float(estimated_similarity)
                if coerced is not None:
                    similarities.append(coerced)
                    candidate_count += 1.0
            matched_band_value = getattr(result, "matched_bands", None)
            if matched_band_value is not None:
                coerced = self._coerce_optional_float(matched_band_value)
                if coerced is not None:
                    matched_bands += coerced
        if candidate_count:
            self._append_feature(buckets, "stage1_candidate_count", candidate_count)
            self._append_feature(buckets, "stage1_max_lsh_similarity", max(similarities))
            self._append_feature(
                buckets,
                "stage1_mean_lsh_similarity",
                sum(similarities) / len(similarities),
            )
            self._append_feature(buckets, "stage1_matched_band_total", matched_bands)

    def _collect_stage(
        self,
        results: Sequence[object],
        prefix: str,
        buckets: dict[str, list[float]],
    ) -> None:
        if not isinstance(results, Sequence):
            raise TypeError(f"{prefix}_results must be a sequence.")
        for result in results:
            self._append_prefixed_mapping(
                buckets,
                prefix,
                self._object_feature_mapping(result),
            )

    def _collect_stage5(
        self,
        results: Sequence[object],
        buckets: dict[str, list[float]],
    ) -> None:
        if not isinstance(results, Sequence):
            raise TypeError("stage5_results must be a sequence.")
        for result in results:
            mapping = self._object_feature_mapping(result)
            if not mapping and hasattr(result, "feature_vector"):
                candidate = getattr(result, "feature_vector")
                if isinstance(candidate, Mapping):
                    mapping = dict(candidate)
            for key, value in mapping.items():
                key_text = str(key)
                if key_text in {"max_anomaly_score", "stylometry_max_anomaly_score"}:
                    target = "stage5_max_anomaly_score"
                elif key_text in {"mean_anomaly_score", "stylometry_mean_anomaly_score"}:
                    target = "stage5_mean_anomaly_score"
                elif key_text in {"anomalous_window_count", "stylometry_anomalous_window_count"}:
                    target = "stage5_anomalous_window_count"
                elif key_text in {
                    "author_match_confidence",
                    "stylometry_author_match_confidence",
                }:
                    target = "stage5_author_match_confidence"
                elif key_text == "stylometry_excluded_token_ratio":
                    target = "stage5_stylometry_excluded_token_ratio"
                elif key_text == "stylometry_feature_confidence_mean":
                    target = "stage5_stylometry_feature_confidence_mean"
                elif key_text.startswith("stage5_"):
                    target = key_text
                else:
                    target = f"stage5_{key_text}"
                self._append_feature(buckets, target, value)

    def _append_prefixed_mapping(
        self,
        buckets: dict[str, list[float]],
        prefix: str,
        mapping: Mapping[str, object],
    ) -> None:
        for key, value in mapping.items():
            key_text = str(key)
            target = key_text if key_text.startswith(f"{prefix}_") else f"{prefix}_{key_text}"
            self._append_feature(buckets, target, value)

    @staticmethod
    def _append_feature(
        buckets: dict[str, list[float]],
        key: str,
        value: object,
    ) -> None:
        coerced = VerdictGenerator._coerce_optional_float(value)
        if coerced is None:
            return
        buckets.setdefault(key, []).append(coerced)

    @staticmethod
    def _object_feature_mapping(instance: object) -> dict[str, object]:
        if instance is None:
            return {}
        if isinstance(instance, Mapping):
            return dict(instance)
        feature_vector = getattr(instance, "feature_vector", None)
        if isinstance(feature_vector, Mapping):
            return dict(feature_vector)
        features_obj = getattr(instance, "features", None)
        if features_obj is None:
            return {}
        if isinstance(features_obj, Mapping):
            return dict(features_obj)
        if is_dataclass(features_obj):
            return {
                field.name: getattr(features_obj, field.name)
                for field in fields(features_obj)
            }
        values: dict[str, object] = {}
        for name in dir(features_obj):
            if name.startswith("_"):
                continue
            value = getattr(features_obj, name)
            if callable(value):
                continue
            if isinstance(value, (str, int, float, bool)):
                values[name] = value
        return values

    @staticmethod
    def _reduce_feature_values(key: str, values: Sequence[float]) -> float:
        clean = [float(value) for value in values if math.isfinite(float(value))]
        if not clean:
            return 0.0
        key_lower = key.casefold()
        if "max" in key_lower:
            return max(clean)
        if "min" in key_lower:
            return min(clean)
        if (
            "count" in key_lower
            or "token" in key_lower
            or "band_total" in key_lower
            or key_lower.endswith("_total")
        ):
            return sum(clean)
        if (
            "coverage" in key_lower
            or "similarity" in key_lower
            or "confidence" in key_lower
            or "ratio" in key_lower
            or "score" in key_lower
        ):
            return max(clean)
        return sum(clean) / len(clean)

    @staticmethod
    def _coerce_optional_float(value: object) -> float | None:
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if isinstance(value, (int, float)):
            output = float(value)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text.casefold() in {"true", "yes"}:
                output = 1.0
            elif text.casefold() in {"false", "no"}:
                output = 0.0
            else:
                try:
                    output = float(text)
                except ValueError:
                    return None
        else:
            return None
        return output if math.isfinite(output) else None

    @staticmethod
    def _infer_attr(name: str, *groups: Sequence[object]) -> str | None:
        for group in groups:
            for item in group:
                value = getattr(item, name, None)
                if isinstance(value, str) and value.strip():
                    return value
        return None
