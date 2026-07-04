"""Operating-point calibration for Stage 6 verdict decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Mapping


class StrictnessLevel(str, Enum):
    """Operating strictness for probability thresholds."""

    LENIENT = "lenient"
    STANDARD = "standard"
    STRICT = "strict"


class VerdictLabel(str, Enum):
    """Categorical Stage 6 plagiarism verdict."""

    CLEAR = "clear"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class ThresholdBand:
    """One calibrated probability band."""

    label: VerdictLabel
    lower_inclusive: float
    upper_exclusive: float
    decision_text: str

    def __post_init__(self) -> None:
        if not isinstance(self.label, VerdictLabel):
            object.__setattr__(self, "label", VerdictLabel(self.label))
        for name in ("lower_inclusive", "upper_exclusive"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
            if value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be in [0.0, 1.0].")
        if self.upper_exclusive <= self.lower_inclusive:
            raise ValueError("upper_exclusive must exceed lower_inclusive.")
        if not isinstance(self.decision_text, str) or not self.decision_text.strip():
            raise ValueError("decision_text must be a non-empty string.")


@dataclass(frozen=True, slots=True)
class StrictnessProfile:
    """Threshold profile for one operating point."""

    strictness: StrictnessLevel
    bands: tuple[ThresholdBand, ...]
    review_margin: float = 0.03

    def __post_init__(self) -> None:
        if not isinstance(self.strictness, StrictnessLevel):
            object.__setattr__(self, "strictness", StrictnessLevel(self.strictness))
        if not isinstance(self.bands, tuple) or not self.bands:
            raise ValueError("bands must be a non-empty tuple.")
        if not isinstance(self.review_margin, (int, float)) or not math.isfinite(
            float(self.review_margin)
        ):
            raise ValueError("review_margin must be finite.")
        if self.review_margin < 0.0 or self.review_margin > 0.5:
            raise ValueError("review_margin must be in [0.0, 0.5].")
        ordered = sorted(self.bands, key=lambda band: band.lower_inclusive)
        previous_upper = 0.0
        for index, band in enumerate(ordered):
            if not isinstance(band, ThresholdBand):
                raise TypeError("bands must contain ThresholdBand objects.")
            if index == 0 and band.lower_inclusive != 0.0:
                raise ValueError("first threshold band must start at 0.0.")
            if abs(band.lower_inclusive - previous_upper) > 1e-12:
                raise ValueError("threshold bands must be contiguous and non-overlapping.")
            previous_upper = band.upper_exclusive
        if abs(previous_upper - 1.0) > 1e-12:
            raise ValueError("last threshold band must end at 1.0.")


@dataclass(frozen=True, slots=True)
class CalibrationDecision:
    """Calibrated probability decision."""

    probability: float
    strictness: StrictnessLevel
    label: VerdictLabel
    band: ThresholdBand
    within_review_margin: bool
    decision_text: str

    def __post_init__(self) -> None:
        if not isinstance(self.probability, (int, float)) or not math.isfinite(
            float(self.probability)
        ):
            raise ValueError("probability must be finite.")
        if self.probability < 0.0 or self.probability > 1.0:
            raise ValueError("probability must be in [0.0, 1.0].")
        if not isinstance(self.strictness, StrictnessLevel):
            object.__setattr__(self, "strictness", StrictnessLevel(self.strictness))
        if not isinstance(self.label, VerdictLabel):
            object.__setattr__(self, "label", VerdictLabel(self.label))
        if not isinstance(self.band, ThresholdBand):
            raise TypeError("band must be a ThresholdBand.")
        if not isinstance(self.within_review_margin, bool):
            raise TypeError("within_review_margin must be a boolean.")
        if not isinstance(self.decision_text, str) or not self.decision_text.strip():
            raise ValueError("decision_text must be a non-empty string.")


class ThresholdCalibrator:
    """Convert a calibrated model probability into a verdict band."""

    def __init__(
        self,
        *,
        profiles: Mapping[StrictnessLevel, StrictnessProfile] | None = None,
    ) -> None:
        """Create a threshold calibrator."""

        if profiles is not None and not isinstance(profiles, Mapping):
            raise TypeError("profiles must be a mapping or None.")
        self._profiles = dict(profiles or self.default_profiles())

    @classmethod
    def default_profiles(cls) -> Mapping[StrictnessLevel, StrictnessProfile]:
        """Return deterministic default operating-point profiles."""

        return {
            StrictnessLevel.LENIENT: StrictnessProfile(
                strictness=StrictnessLevel.LENIENT,
                review_margin=0.025,
                bands=(
                    ThresholdBand(VerdictLabel.CLEAR, 0.00, 0.30, "No strong plagiarism signal."),
                    ThresholdBand(VerdictLabel.LOW, 0.30, 0.50, "Weak plagiarism signal."),
                    ThresholdBand(VerdictLabel.MODERATE, 0.50, 0.72, "Moderate plagiarism signal."),
                    ThresholdBand(VerdictLabel.HIGH, 0.72, 0.90, "Strong plagiarism signal."),
                    ThresholdBand(VerdictLabel.CRITICAL, 0.90, 1.00, "Critical plagiarism signal."),
                ),
            ),
            StrictnessLevel.STANDARD: StrictnessProfile(
                strictness=StrictnessLevel.STANDARD,
                review_margin=0.03,
                bands=(
                    ThresholdBand(VerdictLabel.CLEAR, 0.00, 0.25, "No strong plagiarism signal."),
                    ThresholdBand(VerdictLabel.LOW, 0.25, 0.45, "Weak plagiarism signal."),
                    ThresholdBand(VerdictLabel.MODERATE, 0.45, 0.65, "Moderate plagiarism signal."),
                    ThresholdBand(VerdictLabel.HIGH, 0.65, 0.85, "Strong plagiarism signal."),
                    ThresholdBand(VerdictLabel.CRITICAL, 0.85, 1.00, "Critical plagiarism signal."),
                ),
            ),
            StrictnessLevel.STRICT: StrictnessProfile(
                strictness=StrictnessLevel.STRICT,
                review_margin=0.04,
                bands=(
                    ThresholdBand(VerdictLabel.CLEAR, 0.00, 0.20, "No strong plagiarism signal."),
                    ThresholdBand(VerdictLabel.LOW, 0.20, 0.38, "Weak plagiarism signal."),
                    ThresholdBand(VerdictLabel.MODERATE, 0.38, 0.58, "Moderate plagiarism signal."),
                    ThresholdBand(VerdictLabel.HIGH, 0.58, 0.80, "Strong plagiarism signal."),
                    ThresholdBand(VerdictLabel.CRITICAL, 0.80, 1.00, "Critical plagiarism signal."),
                ),
            ),
        }

    def decide(
        self,
        *,
        probability: float,
        strictness: StrictnessLevel = StrictnessLevel.STANDARD,
    ) -> CalibrationDecision:
        """Return the calibrated threshold decision for a probability."""

        if not isinstance(probability, (int, float)) or not math.isfinite(float(probability)):
            raise ValueError("probability must be finite.")
        prob = float(probability)
        if prob < 0.0 or prob > 1.0:
            raise ValueError("probability must be in [0.0, 1.0].")
        if not isinstance(strictness, StrictnessLevel):
            strictness = StrictnessLevel(strictness)
        profile = self._profiles.get(strictness)
        if profile is None:
            raise ValueError(f"no threshold profile configured for {strictness.value!r}.")

        selected: ThresholdBand | None = None
        for band in profile.bands:
            if band.lower_inclusive <= prob < band.upper_exclusive:
                selected = band
                break
        if selected is None and prob == 1.0:
            selected = profile.bands[-1]
        if selected is None:
            raise ValueError("probability did not fall into any threshold band.")

        within_margin = self._within_review_margin(
            probability=prob,
            profile=profile,
        )
        return CalibrationDecision(
            probability=prob,
            strictness=strictness,
            label=selected.label,
            band=selected,
            within_review_margin=within_margin,
            decision_text=selected.decision_text,
        )

    @staticmethod
    def _within_review_margin(
        *,
        probability: float,
        profile: StrictnessProfile,
    ) -> bool:
        boundaries = sorted(
            {
                band.lower_inclusive
                for band in profile.bands
                if band.lower_inclusive > 0.0
            }
            | {
                band.upper_exclusive
                for band in profile.bands
                if band.upper_exclusive < 1.0
            }
        )
        return any(abs(probability - boundary) <= profile.review_margin for boundary in boundaries)
