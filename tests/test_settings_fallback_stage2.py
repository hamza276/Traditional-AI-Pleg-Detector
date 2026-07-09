"""Coverage for Stage 2 settings-fallback branches.

Each Stage 2 constructor below resolves one or more parameters from injected
(or default) settings whenever the caller omits the corresponding constructor
argument. Pre-existing Stage 2 tests always pass these arguments explicitly
(or only exercise one field per class), so most of these fallback branches
were never exercised at the value-assertion level. These tests construct the
objects with the arguments omitted so the fallback-to-settings code path
actually runs, and assert the effective value equals the settings default.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from plagiarism_engine.settings import (
    PlagEngineSettings,
    Stage2Settings,
    default_settings,
)
from plagiarism_engine.stage1_ingestion_retrieval.tokenizer_chunker import TextChunk
from plagiarism_engine.stage2_candidate_verification.chunk_stitcher import (
    BoundaryAwareChunkStitcher,
)
from plagiarism_engine.stage2_candidate_verification.composer import (
    VerificationComposer,
)
from plagiarism_engine.stage2_candidate_verification.idf_weighter import (
    RarityLabel,
    StaticIDFWeighter,
)
from plagiarism_engine.stage2_candidate_verification.rkr_gst import RKRGSTEngine


class _EmptyChunkProvider:
    def get_chunk(self, document_id: str, chunk_id: str) -> TextChunk | None:
        return None


def test_stage2_settings_rejects_stitcher_window_over_sequence_cap() -> None:
    # Regression for S1-2: a stitcher cap larger than the RKR-GST sequence cap
    # could emit a window that verification would reject, so the invalid
    # relationship is caught at settings-load time with a clear typed error.
    with pytest.raises(ValidationError):
        Stage2Settings(stitcher_max_window_tokens=100, max_sequence_tokens=50)


def test_stage2_settings_allows_window_within_sequence_cap() -> None:
    # Equal caps are valid (the shipped defaults are 50_000 == 50_000).
    settings = Stage2Settings(stitcher_max_window_tokens=50, max_sequence_tokens=50)
    assert settings.stitcher_max_window_tokens == 50
    assert settings.max_sequence_tokens == 50
    assert default_settings.stage2.stitcher_max_window_tokens == 50_000
    assert default_settings.stage2.max_sequence_tokens == 50_000


def test_chunk_stitcher_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage2.stitcher_max_chunks_per_stitch == 512
    assert default_settings.stage2.stitcher_max_window_tokens == 50_000

    stitcher = BoundaryAwareChunkStitcher()

    assert stitcher._max_chunks_per_stitch == 512
    assert stitcher.max_window_tokens == 50_000


def test_chunk_stitcher_max_chunks_env_override_flows_through_fallback(monkeypatch) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE2__STITCHER_MAX_CHUNKS_PER_STITCH", "7")
    fresh = PlagEngineSettings()
    assert fresh.stage2.stitcher_max_chunks_per_stitch == 7

    stitcher = BoundaryAwareChunkStitcher(stage2_settings=fresh.stage2)
    assert stitcher._max_chunks_per_stitch == 7

    # Omitting the injected settings still yields the historical default.
    unaffected = BoundaryAwareChunkStitcher()
    assert unaffected._max_chunks_per_stitch == 512


def test_verification_composer_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage2.max_candidates_per_pair == 1_000
    assert default_settings.stage2.max_window_pairs_per_pair == 256

    composer = VerificationComposer(chunk_provider=_EmptyChunkProvider())

    assert composer._max_candidates_per_pair == 1_000
    assert composer._max_window_pairs_per_pair == 256


def test_static_idf_weighter_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage2.common_idf_threshold == 1.0
    assert default_settings.stage2.rare_idf_threshold == 3.0
    assert default_settings.stage2.decisive_fraction == 0.70
    assert default_settings.stage2.suppress_common_matches is True
    assert default_settings.stage2.rare_decay == 1.0
    assert default_settings.stage2.mixed_decay == 0.985
    assert default_settings.stage2.common_decay == 0.90
    assert default_settings.stage2.unknown_decay == 0.95
    assert default_settings.stage2.min_structural_weight == 0.05

    weighter = StaticIDFWeighter()

    assert weighter._common_idf_threshold == 1.0
    assert weighter._rare_idf_threshold == 3.0
    assert weighter._decisive_fraction == 0.70
    assert weighter._suppress_common_matches is True
    assert weighter._decay_values[RarityLabel.RARE] == 1.0
    assert weighter._decay_values[RarityLabel.MIXED] == 0.985
    assert weighter._decay_values[RarityLabel.COMMON] == 0.90
    assert weighter._decay_values[RarityLabel.UNKNOWN] == 0.95
    assert weighter._min_structural_weight == 0.05


def test_static_idf_weighter_common_idf_threshold_env_override_flows_through_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE2__COMMON_IDF_THRESHOLD", "2.5")
    fresh = PlagEngineSettings()
    assert fresh.stage2.common_idf_threshold == 2.5

    weighter = StaticIDFWeighter(stage2_settings=fresh.stage2)
    assert weighter._common_idf_threshold == 2.5

    # Omitting the injected settings still yields the historical default.
    unaffected = StaticIDFWeighter()
    assert unaffected._common_idf_threshold == 1.0


def test_rkr_gst_engine_remaining_fields_fall_back_to_settings_defaults() -> None:
    assert default_settings.stage2.max_window_tokens == 128
    assert default_settings.stage2.max_sequence_tokens == 50_000
    assert default_settings.stage2.max_hash_bucket_size == 128
    assert default_settings.stage2.max_match_candidates_per_pass == 200_000
    assert default_settings.stage2.max_tiles == 50_000
    assert default_settings.stage2.base == 257

    engine = RKRGSTEngine()

    assert engine._max_window_tokens == 128
    assert engine._max_sequence_tokens == 50_000
    assert engine._max_hash_bucket_size == 128
    assert engine._max_match_candidates_per_pass == 200_000
    assert engine._max_tiles == 50_000
    assert engine._base == 257
