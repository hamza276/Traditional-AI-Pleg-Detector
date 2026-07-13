"""IDF annotation and structural weighting for exact-match tiles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
from types import MappingProxyType
from typing import Iterable, Mapping

from plagiarism_engine.settings import Stage2Settings, default_settings

from .rkr_gst import RawTile


class RarityLabel(StrEnum):
    """Categorical rarity label assigned to an exact tile."""

    RARE = "rare"
    MIXED = "mixed"
    COMMON = "common"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ExactTile:
    """IDF-annotated exact tile.

    Attributes mirror ``RawTile`` coordinates and add rarity/weighting fields.
    """

    suspicious_document_id: str
    source_document_id: str
    suspicious_start: int
    suspicious_end: int
    source_start: int
    source_end: int
    length: int
    tokens: tuple[str, ...]
    mean_idf: float | None
    rarity_label: RarityLabel
    structural_weight: float
    weighted_token_count: float


class StaticIDFWeighter:
    """Annotate raw exact tiles using immutable corpus-level IDF weights.

    The label algorithm is deterministic:

    * no known token weights -> ``unknown``
    * mostly low-IDF tokens and low mean IDF -> ``common``
    * mostly high-IDF tokens and high mean IDF -> ``rare``
    * everything else -> ``mixed``

    When common-match suppression is enabled, the label maps to a geometric
    multiplicative decay ``decay_factor ** tile_length`` with a configurable
    lower bound to avoid numerical collapse.
    """

    def __init__(
        self,
        idf_weights: Mapping[str, float] | None = None,
        *,
        common_idf_threshold: float | None = None,
        rare_idf_threshold: float | None = None,
        decisive_fraction: float | None = None,
        suppress_common_matches: bool | None = None,
        rare_decay: float | None = None,
        mixed_decay: float | None = None,
        common_decay: float | None = None,
        unknown_decay: float | None = None,
        min_structural_weight: float | None = None,
        stage2_settings: Stage2Settings | None = None,
    ) -> None:
        """Create a static IDF weighter.

        Args:
            idf_weights: Token-to-IDF mapping. The mapping is copied and then
                treated as immutable.
            common_idf_threshold: Tokens at or below this IDF are common.
            rare_idf_threshold: Tokens at or above this IDF are rare.
            decisive_fraction: Fraction of known tokens required for a clear
                common/rare label.
            suppress_common_matches: If true, apply geometric structural decay
                based on rarity label.
            rare_decay: Per-token decay factor for rare tiles.
            mixed_decay: Per-token decay factor for mixed tiles.
            common_decay: Per-token decay factor for common tiles.
            unknown_decay: Per-token decay factor for unknown tiles.
            min_structural_weight: Lower clamp for geometric decay.
            stage2_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 2 group. Every argument above defaults to the matching
                attribute on this settings group when omitted.
        """

        resolved_settings = stage2_settings or default_settings.stage2
        if common_idf_threshold is None:
            common_idf_threshold = resolved_settings.common_idf_threshold
        if rare_idf_threshold is None:
            rare_idf_threshold = resolved_settings.rare_idf_threshold
        if decisive_fraction is None:
            decisive_fraction = resolved_settings.decisive_fraction
        if suppress_common_matches is None:
            suppress_common_matches = resolved_settings.suppress_common_matches
        if rare_decay is None:
            rare_decay = resolved_settings.rare_decay
        if mixed_decay is None:
            mixed_decay = resolved_settings.mixed_decay
        if common_decay is None:
            common_decay = resolved_settings.common_decay
        if unknown_decay is None:
            unknown_decay = resolved_settings.unknown_decay
        if min_structural_weight is None:
            min_structural_weight = resolved_settings.min_structural_weight

        for name, value in {
            "common_idf_threshold": common_idf_threshold,
            "rare_idf_threshold": rare_idf_threshold,
            "decisive_fraction": decisive_fraction,
            "rare_decay": rare_decay,
            "mixed_decay": mixed_decay,
            "common_decay": common_decay,
            "unknown_decay": unknown_decay,
            "min_structural_weight": min_structural_weight,
        }.items():
            if not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")

        if common_idf_threshold < 0.0:
            raise ValueError("common_idf_threshold must be non-negative.")
        if rare_idf_threshold < common_idf_threshold:
            raise ValueError("rare_idf_threshold must be >= common_idf_threshold.")
        if decisive_fraction <= 0.0 or decisive_fraction > 1.0:
            raise ValueError("decisive_fraction must be in (0.0, 1.0].")
        if not isinstance(suppress_common_matches, bool):
            raise TypeError("suppress_common_matches must be a boolean.")

        decay_values = {
            RarityLabel.RARE: float(rare_decay),
            RarityLabel.MIXED: float(mixed_decay),
            RarityLabel.COMMON: float(common_decay),
            RarityLabel.UNKNOWN: float(unknown_decay),
        }
        for label, decay in decay_values.items():
            if decay <= 0.0 or decay > 1.0:
                raise ValueError(f"{label.value} decay must be in (0.0, 1.0].")
        if min_structural_weight <= 0.0 or min_structural_weight > 1.0:
            raise ValueError("min_structural_weight must be in (0.0, 1.0].")

        weights: dict[str, float] = {}
        source_weights = idf_weights or {}
        if not isinstance(source_weights, Mapping):
            raise TypeError("idf_weights must be a mapping if provided.")
        for token, value in source_weights.items():
            if not isinstance(token, str) or token == "":
                raise ValueError("idf_weights keys must be non-empty strings.")
            if not isinstance(value, (int, float)):
                raise TypeError("idf_weights values must be numeric.")
            idf = float(value)
            if not math.isfinite(idf) or idf < 0.0:
                raise ValueError("idf_weights values must be finite and non-negative.")
            weights[token] = idf

        self._idf_weights: Mapping[str, float] = MappingProxyType(weights)
        self._common_idf_threshold = float(common_idf_threshold)
        self._rare_idf_threshold = float(rare_idf_threshold)
        self._decisive_fraction = float(decisive_fraction)
        self._suppress_common_matches = suppress_common_matches
        self._decay_values = decay_values
        self._min_structural_weight = float(min_structural_weight)

    def annotate_tiles(self, raw_tiles: Iterable[RawTile]) -> tuple[ExactTile, ...]:
        """Convert raw exact tiles into IDF-weighted exact tiles."""

        exact_tiles: list[ExactTile] = []
        for raw_tile in raw_tiles:
            if not isinstance(raw_tile, RawTile):
                raise TypeError("raw_tiles must contain only RawTile objects.")
            self._validate_raw_tile(raw_tile)

            mean_idf, rarity_label = self._summarize_rarity(raw_tile.tokens)
            structural_weight = self._structural_weight(
                label=rarity_label,
                length=raw_tile.length,
            )
            exact_tiles.append(
                ExactTile(
                    suspicious_document_id=raw_tile.suspicious_document_id,
                    source_document_id=raw_tile.source_document_id,
                    suspicious_start=raw_tile.suspicious_start,
                    suspicious_end=raw_tile.suspicious_end,
                    source_start=raw_tile.source_start,
                    source_end=raw_tile.source_end,
                    length=raw_tile.length,
                    tokens=raw_tile.tokens,
                    mean_idf=mean_idf,
                    rarity_label=rarity_label,
                    structural_weight=structural_weight,
                    weighted_token_count=raw_tile.length * structural_weight,
                )
            )

        exact_tiles.sort(
            key=lambda tile: (
                tile.suspicious_start,
                tile.source_start,
                -tile.length,
            )
        )
        return tuple(exact_tiles)

    def _summarize_rarity(self, tokens: tuple[str, ...]) -> tuple[float | None, RarityLabel]:
        known_weights = [self._idf_weights[token] for token in tokens if token in self._idf_weights]
        if not known_weights:
            return None, RarityLabel.UNKNOWN

        mean_idf = sum(known_weights) / len(known_weights)
        common_count = sum(
            1 for value in known_weights if value <= self._common_idf_threshold
        )
        rare_count = sum(1 for value in known_weights if value >= self._rare_idf_threshold)
        known_count = len(known_weights)

        if (
            mean_idf <= self._common_idf_threshold
            and common_count / known_count >= self._decisive_fraction
        ):
            return mean_idf, RarityLabel.COMMON
        if (
            mean_idf >= self._rare_idf_threshold
            and rare_count / known_count >= self._decisive_fraction
        ):
            return mean_idf, RarityLabel.RARE
        return mean_idf, RarityLabel.MIXED

    def _structural_weight(self, *, label: RarityLabel, length: int) -> float:
        if not self._suppress_common_matches:
            return 1.0
        decay = self._decay_values[label]
        return max(self._min_structural_weight, decay**length)

    @staticmethod
    def _validate_raw_tile(raw_tile: RawTile) -> None:
        if raw_tile.length <= 0:
            raise ValueError("raw tile length must be positive.")
        if len(raw_tile.tokens) != raw_tile.length:
            raise ValueError("raw tile token count must match length.")
        if raw_tile.suspicious_end - raw_tile.suspicious_start != raw_tile.length:
            raise ValueError("suspicious tile boundaries must match length.")
        if raw_tile.source_end - raw_tile.source_start != raw_tile.length:
            raise ValueError("source tile boundaries must match length.")
        if any(not isinstance(token, str) or token == "" for token in raw_tile.tokens):
            raise ValueError("raw tile tokens must be non-empty strings.")
