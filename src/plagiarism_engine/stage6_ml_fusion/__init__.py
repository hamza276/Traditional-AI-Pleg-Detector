"""Stage 6: ML evidence fusion and final verdict generation."""

from .calibration import (
    CalibrationDecision,
    StrictnessLevel,
    StrictnessProfile,
    ThresholdBand,
    ThresholdCalibrator,
    VerdictLabel,
)
from .explanations import ExplanationMapper, ExplanationReason, VerdictExplanation
from .feature_aggregation import (
    AggregatedFeatureVector,
    FeatureAggregator,
    FeatureSpec,
    FeatureStage,
    FusionFeatureSchema,
    ImputationStrategy,
    Stage6FeatureAggregationError,
)
from .ml_engine import (
    FeatureAttribution,
    MLFusionEngine,
    ModelPrediction,
    RulesetFusionEngine,
    TreeEnsembleFusionEngine,
)
from .verdict_generator import PlagiarismVerdict, VerdictGenerator

__all__ = [
    "AggregatedFeatureVector",
    "CalibrationDecision",
    "ExplanationMapper",
    "ExplanationReason",
    "FeatureAggregator",
    "FeatureAttribution",
    "FeatureSpec",
    "FeatureStage",
    "FusionFeatureSchema",
    "ImputationStrategy",
    "MLFusionEngine",
    "ModelPrediction",
    "PlagiarismVerdict",
    "RulesetFusionEngine",
    "Stage6FeatureAggregationError",
    "StrictnessLevel",
    "StrictnessProfile",
    "ThresholdBand",
    "ThresholdCalibrator",
    "TreeEnsembleFusionEngine",
    "VerdictExplanation",
    "VerdictGenerator",
    "VerdictLabel",
]
