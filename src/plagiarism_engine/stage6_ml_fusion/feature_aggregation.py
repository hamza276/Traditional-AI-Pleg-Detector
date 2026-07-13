"""Feature schema enforcement for Stage 6 ML evidence fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from plagiarism_engine.settings import Stage6Settings, default_settings


FloatVector = NDArray[np.float32]
BoolVector = NDArray[np.bool_]
RawFeatureValue = str | int | float | bool | np.integer | np.floating | np.bool_


class Stage6FeatureAggregationError(ValueError):
    """Raised when Stage 6 feature aggregation cannot produce a valid vector."""


class FeatureStage(str, Enum):
    """Pipeline stage that produced a feature."""

    STAGE1_RETRIEVAL = "stage1_retrieval"
    STAGE2_EXACT = "stage2_exact"
    STAGE3_ALIGNMENT = "stage3_alignment"
    STAGE4_SEMANTIC = "stage4_semantic"
    STAGE5_STYLOMETRY = "stage5_stylometry"
    CROSS_STAGE = "cross_stage"
    # Additive: features from the ai_text (machine-generated-text detection)
    # package -- see stage6_ml_fusion.ai_text_head. Never used by the
    # plagiarism FusionFeatureSchema/RulesetFusionEngine.
    AI_TEXT_SIGNAL = "ai_text_signal"


class ImputationStrategy(str, Enum):
    """Deterministic strategy for missing or unusable features."""

    ZERO = "zero"
    MEAN = "mean"
    CONSTANT = "constant"


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """One ordered ML feature specification."""

    name: str
    stage: FeatureStage
    min_value: float | None = None
    max_value: float | None = None
    imputation_strategy: ImputationStrategy = ImputationStrategy.ZERO
    constant_value: float = 0.0
    default_weight: float = 1.0
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("feature name must be a non-empty string.")
        if not isinstance(self.stage, FeatureStage):
            object.__setattr__(self, "stage", FeatureStage(self.stage))
        if not isinstance(self.imputation_strategy, ImputationStrategy):
            object.__setattr__(
                self,
                "imputation_strategy",
                ImputationStrategy(self.imputation_strategy),
            )
        for attr in ("min_value", "max_value"):
            value = getattr(self, attr)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{attr} must be finite or None.")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError("min_value must be <= max_value.")
        for attr in ("constant_value", "default_weight"):
            value = getattr(self, attr)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{attr} must be finite.")
        if not isinstance(self.description, str):
            raise TypeError("description must be a string.")


@dataclass(frozen=True, slots=True)
class FusionFeatureSchema:
    """Stable Stage 6 model feature schema."""

    schema_id: str
    version: str
    features: tuple[FeatureSpec, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.schema_id, str) or not self.schema_id.strip():
            raise ValueError("schema_id must be a non-empty string.")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version must be a non-empty string.")
        if not isinstance(self.features, tuple) or not self.features:
            raise ValueError("features must be a non-empty tuple.")
        names = [feature.name for feature in self.features]
        if len(set(names)) != len(names):
            raise ValueError("feature names must be unique.")

    def __len__(self) -> int:
        """Return feature dimension."""

        return len(self.features)

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return ordered feature names."""

        return tuple(feature.name for feature in self.features)


@dataclass(frozen=True, slots=True)
class AggregatedFeatureVector:
    """Ordered, schema-enforced Stage 6 feature vector."""

    schema: FusionFeatureSchema
    values: FloatVector
    missing_mask: BoolVector
    imputed_mask: BoolVector
    raw_feature_names: tuple[str, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.schema, FusionFeatureSchema):
            raise TypeError("schema must be a FusionFeatureSchema.")
        values = np.asarray(self.values, dtype=np.float32)
        missing = np.asarray(self.missing_mask, dtype=np.bool_)
        imputed = np.asarray(self.imputed_mask, dtype=np.bool_)
        if values.ndim != 1 or missing.ndim != 1 or imputed.ndim != 1:
            raise ValueError("values and masks must be 1-dimensional arrays.")
        if values.shape[0] != len(self.schema):
            raise ValueError("values length must match schema length.")
        if missing.shape != values.shape or imputed.shape != values.shape:
            raise ValueError("mask lengths must match values length.")
        if not np.all(np.isfinite(values)):
            raise ValueError("aggregated feature values must be finite.")
        object.__setattr__(self, "values", np.ascontiguousarray(values, dtype=np.float32))
        object.__setattr__(self, "missing_mask", np.ascontiguousarray(missing))
        object.__setattr__(self, "imputed_mask", np.ascontiguousarray(imputed))
        if not isinstance(self.raw_feature_names, tuple):
            raise TypeError("raw_feature_names must be a tuple.")
        if any(not isinstance(name, str) or not name for name in self.raw_feature_names):
            raise ValueError("raw_feature_names must contain non-empty strings.")
        if not isinstance(self.warnings, tuple):
            raise TypeError("warnings must be a tuple.")


class FeatureAggregator:
    """Construct an ordered model vector from raw Stage 1-5 feature maps."""

    def __init__(
        self,
        *,
        schema: FusionFeatureSchema | None = None,
        imputation_statistics: Mapping[str, float] | None = None,
        clip_out_of_range: bool | None = None,
        stage6_settings: Stage6Settings | None = None,
    ) -> None:
        """Create the schema-enforcing feature aggregator.

        Args:
            schema: Ordered Stage 6 schema. If omitted, the deterministic
                default schema is used.
            imputation_statistics: Optional per-feature means used by
                ``ImputationStrategy.MEAN``.
            clip_out_of_range: When true, out-of-range raw values are clipped
                to the configured feature bounds. When false, they raise.
                Defaults to ``stage6_settings.clip_out_of_range`` when
                omitted.
            stage6_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 6 group.
        """

        resolved_settings = stage6_settings or default_settings.stage6
        if clip_out_of_range is None:
            clip_out_of_range = resolved_settings.clip_out_of_range

        if schema is not None and not isinstance(schema, FusionFeatureSchema):
            raise TypeError("schema must be FusionFeatureSchema or None.")
        if imputation_statistics is not None and not isinstance(
            imputation_statistics,
            Mapping,
        ):
            raise TypeError("imputation_statistics must be a mapping or None.")
        if not isinstance(clip_out_of_range, bool):
            raise TypeError("clip_out_of_range must be a boolean.")
        self._schema = schema or self.default_schema()
        self._imputation_statistics = dict(imputation_statistics or {})
        self._clip_out_of_range = clip_out_of_range

    @property
    def schema(self) -> FusionFeatureSchema:
        """Return the ordered feature schema."""

        return self._schema

    @classmethod
    def default_schema(cls) -> FusionFeatureSchema:
        """Return a deterministic fallback schema covering Stage 1-5 outputs."""

        specs: tuple[FeatureSpec, ...] = (
            FeatureSpec("stage1_candidate_count", FeatureStage.STAGE1_RETRIEVAL, 0.0, None),
            FeatureSpec("stage1_max_lsh_similarity", FeatureStage.STAGE1_RETRIEVAL, 0.0, 1.0),
            FeatureSpec("stage1_mean_lsh_similarity", FeatureStage.STAGE1_RETRIEVAL, 0.0, 1.0),
            FeatureSpec("stage1_matched_band_total", FeatureStage.STAGE1_RETRIEVAL, 0.0, None),
            FeatureSpec("stage2_exact_tile_count", FeatureStage.STAGE2_EXACT, 0.0, None),
            FeatureSpec("stage2_exact_token_count", FeatureStage.STAGE2_EXACT, 0.0, None),
            FeatureSpec("stage2_weighted_exact_token_count", FeatureStage.STAGE2_EXACT, 0.0, None),
            FeatureSpec("stage2_max_tile_len", FeatureStage.STAGE2_EXACT, 0.0, None),
            FeatureSpec("stage2_mean_tile_len", FeatureStage.STAGE2_EXACT, 0.0, None),
            FeatureSpec("stage2_suspicious_window_coverage", FeatureStage.STAGE2_EXACT, 0.0, 1.0),
            FeatureSpec("stage2_source_window_coverage", FeatureStage.STAGE2_EXACT, 0.0, 1.0),
            FeatureSpec("stage2_max_stage1_similarity", FeatureStage.STAGE2_EXACT, 0.0, 1.0),
            FeatureSpec("stage3_aligned_window_count", FeatureStage.STAGE3_ALIGNMENT, 0.0, None),
            FeatureSpec("stage3_max_alignment_similarity", FeatureStage.STAGE3_ALIGNMENT, 0.0, 1.0),
            FeatureSpec("stage3_mean_alignment_similarity", FeatureStage.STAGE3_ALIGNMENT, 0.0, 1.0),
            FeatureSpec("stage3_exact_match_count", FeatureStage.STAGE3_ALIGNMENT, 0.0, None),
            FeatureSpec("stage3_soft_match_count", FeatureStage.STAGE3_ALIGNMENT, 0.0, None),
            FeatureSpec("stage3_mean_gap_density", FeatureStage.STAGE3_ALIGNMENT, 0.0, 1.0),
            FeatureSpec("stage3_mean_syntax_similarity", FeatureStage.STAGE3_ALIGNMENT, 0.0, 1.0),
            FeatureSpec("stage4_calibrated_match_count", FeatureStage.STAGE4_SEMANTIC, 0.0, None),
            FeatureSpec("stage4_max_raw_similarity", FeatureStage.STAGE4_SEMANTIC, -1.0, 1.0),
            FeatureSpec("stage4_mean_topk_calibrated_similarity", FeatureStage.STAGE4_SEMANTIC, 0.0, 1.0),
            FeatureSpec("stage4_semantic_coverage", FeatureStage.STAGE4_SEMANTIC, 0.0, 1.0),
            FeatureSpec("stage5_max_anomaly_score", FeatureStage.STAGE5_STYLOMETRY, 0.0, None),
            FeatureSpec("stage5_mean_anomaly_score", FeatureStage.STAGE5_STYLOMETRY, 0.0, None),
            FeatureSpec("stage5_anomalous_window_count", FeatureStage.STAGE5_STYLOMETRY, 0.0, None),
            FeatureSpec("stage5_author_match_confidence", FeatureStage.STAGE5_STYLOMETRY, 0.0, 1.0),
            FeatureSpec("stage5_stylometry_excluded_token_ratio", FeatureStage.STAGE5_STYLOMETRY, 0.0, 1.0),
            FeatureSpec("stage5_stylometry_feature_confidence_mean", FeatureStage.STAGE5_STYLOMETRY, 0.0, 1.0),
        )
        return FusionFeatureSchema(
            schema_id="stage6.default_fusion_schema",
            version="1.0.0",
            features=specs,
        )

    def aggregate(
        self,
        *,
        raw_features: Mapping[str, object],
    ) -> AggregatedFeatureVector:
        """Aggregate raw feature values into the ordered model vector."""

        if not isinstance(raw_features, Mapping):
            raise TypeError("raw_features must be a mapping.")

        values = np.zeros((len(self._schema),), dtype=np.float32)
        missing_mask = np.zeros((len(self._schema),), dtype=np.bool_)
        imputed_mask = np.zeros((len(self._schema),), dtype=np.bool_)
        warnings: list[str] = []

        for index, spec in enumerate(self._schema.features):
            if spec.name in raw_features:
                try:
                    coerced = self.coerce_feature_value(raw_features[spec.name])
                    values[index] = np.float32(
                        self.validate_feature_range(value=coerced, spec=spec)
                    )
                    continue
                except (TypeError, ValueError) as exc:
                    warnings.append(
                        f"feature {spec.name!r} unusable ({exc}); imputed instead."
                    )
            else:
                missing_mask[index] = True

            imputed_mask[index] = True
            values[index] = np.float32(self._impute(spec))

        if not np.all(np.isfinite(values)):
            raise Stage6FeatureAggregationError("aggregated vector contains non-finite values.")
        return AggregatedFeatureVector(
            schema=self._schema,
            values=values,
            missing_mask=missing_mask,
            imputed_mask=imputed_mask,
            raw_feature_names=tuple(sorted(str(key) for key in raw_features.keys())),
            warnings=tuple(warnings),
        )

    @staticmethod
    def coerce_feature_value(value: object) -> float:
        """Coerce one raw feature into a finite float."""

        if isinstance(value, (bool, np.bool_)):
            return 1.0 if bool(value) else 0.0
        if isinstance(value, (int, float, np.integer, np.floating)):
            coerced = float(value)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                raise ValueError("empty string cannot be coerced to a feature value.")
            if text.casefold() in {"true", "yes"}:
                coerced = 1.0
            elif text.casefold() in {"false", "no"}:
                coerced = 0.0
            else:
                coerced = float(text)
        else:
            raise TypeError(f"unsupported feature value type: {type(value).__name__}.")
        if not math.isfinite(coerced):
            raise ValueError("feature value must be finite.")
        return coerced

    def validate_feature_range(self, *, value: float, spec: FeatureSpec) -> float:
        """Validate or clip a feature value to its configured range."""

        if not math.isfinite(float(value)):
            raise ValueError("feature value must be finite.")
        output = float(value)
        if spec.min_value is not None and output < spec.min_value:
            if not self._clip_out_of_range:
                raise ValueError(f"value below minimum {spec.min_value}.")
            output = spec.min_value
        if spec.max_value is not None and output > spec.max_value:
            if not self._clip_out_of_range:
                raise ValueError(f"value above maximum {spec.max_value}.")
            output = spec.max_value
        return output

    def _impute(self, spec: FeatureSpec) -> float:
        if spec.imputation_strategy == ImputationStrategy.ZERO:
            candidate = 0.0
        elif spec.imputation_strategy == ImputationStrategy.MEAN:
            candidate = float(self._imputation_statistics.get(spec.name, 0.0))
        elif spec.imputation_strategy == ImputationStrategy.CONSTANT:
            candidate = spec.constant_value
        else:
            raise Stage6FeatureAggregationError(
                f"unsupported imputation strategy: {spec.imputation_strategy!r}."
            )
        return self.validate_feature_range(value=candidate, spec=spec)
