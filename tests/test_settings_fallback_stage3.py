"""Coverage for Stage 3 settings-fallback branches.

Each Stage 3 constructor below resolves one or more parameters from injected
(or default) settings whenever the caller omits the corresponding constructor
argument. Pre-existing Stage 3 tests always pass these arguments explicitly
(or only exercise one field per class), so most of these fallback branches
were never exercised at the value-assertion level. These tests construct the
objects with the arguments omitted so the fallback-to-settings code path
actually runs, and assert the effective value equals the settings default.
"""

from __future__ import annotations

from plagiarism_engine.settings import PlagEngineSettings, default_settings
from plagiarism_engine.stage3_local_alignment.local_alignment import (
    LocalAlignmentEngine,
)
from plagiarism_engine.stage3_local_alignment.orchestrator import (
    AlignmentOrchestrator,
    DocumentSlice,
)
from plagiarism_engine.stage3_local_alignment.substitution import SubstitutionMatrix
from plagiarism_engine.stage3_local_alignment.syntactic_tree import (
    SyntacticTreeDistanceEngine,
)
from plagiarism_engine.stage3_local_alignment.window_builder import (
    AnchorDrivenWindowBuilder,
)


class _EmptySliceStore:
    def get_token_count(self, document_id: str) -> int | None:
        return None

    def get_slice(
        self,
        document_id: str,
        token_start: int,
        token_end: int,
    ) -> DocumentSlice | None:
        return None


def test_substitution_matrix_remaining_fields_fall_back_to_settings_defaults() -> None:
    assert default_settings.stage3.exact_match_score == 2.0
    assert default_settings.stage3.allow_subword_similarity is True
    assert default_settings.stage3.subword_jaccard_threshold == 0.45
    assert default_settings.stage3.soft_match_score == 1.0
    assert default_settings.stage3.symmetric is True
    assert default_settings.stage3.casefold_subword is True

    matrix = SubstitutionMatrix()

    assert matrix.max_match_score == 2.0
    assert matrix._allow_subword_similarity is True
    assert matrix._subword_jaccard_threshold == 0.45
    assert matrix._soft_match_score == 1.0
    assert matrix._symmetric is True
    assert matrix._casefold_subword is True


def test_alignment_orchestrator_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage3.trigger_syntax_min_alignment_similarity == 0.65
    assert default_settings.stage3.band_width is None
    assert default_settings.stage3.max_windows_per_pair == 1_000

    orchestrator = AlignmentOrchestrator(slice_store=_EmptySliceStore())

    assert orchestrator._syntax_threshold == 0.65
    assert orchestrator._band_width is None
    assert orchestrator._max_windows_per_pair == 1_000


def test_alignment_orchestrator_max_windows_env_override_flows_through_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE3__MAX_WINDOWS_PER_PAIR", "17")
    fresh = PlagEngineSettings()
    assert fresh.stage3.max_windows_per_pair == 17

    orchestrator = AlignmentOrchestrator(
        slice_store=_EmptySliceStore(),
        stage3_settings=fresh.stage3,
    )
    assert orchestrator._max_windows_per_pair == 17

    # Omitting the injected settings still yields the historical default.
    unaffected = AlignmentOrchestrator(slice_store=_EmptySliceStore())
    assert unaffected._max_windows_per_pair == 1_000


def test_local_alignment_engine_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage3.gap_open == -2.0
    assert default_settings.stage3.gap_extend == -0.5
    assert default_settings.stage3.max_dp_cells == 2_000_000
    assert default_settings.stage3.max_rolling_cells == 50_000_000
    assert default_settings.stage3.default_band_width == 64

    engine = LocalAlignmentEngine()

    assert engine._gap_open == -2.0
    assert engine._gap_extend == -0.5
    assert engine._max_dp_cells == 2_000_000
    assert engine._max_rolling_cells == 50_000_000
    assert engine._default_band_width == 64


def test_anchor_driven_window_builder_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage3.flank_ratio == 0.50
    assert default_settings.stage3.min_flank_tokens == 8
    assert default_settings.stage3.max_flank_tokens == 128
    assert default_settings.stage3.max_anchors_per_pair == 10_000
    assert default_settings.stage3.window_builder_max_windows_per_pair == 2_000

    builder = AnchorDrivenWindowBuilder()

    assert builder._flank_ratio == 0.50
    assert builder._min_flank_tokens == 8
    assert builder._max_flank_tokens == 128
    assert builder._max_anchors_per_pair == 10_000
    assert builder._max_windows_per_pair == 2_000


def test_anchor_driven_window_builder_flank_ratio_env_override_flows_through_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE3__FLANK_RATIO", "0.75")
    fresh = PlagEngineSettings()
    assert fresh.stage3.flank_ratio == 0.75

    builder = AnchorDrivenWindowBuilder(stage3_settings=fresh.stage3)
    assert builder._flank_ratio == 0.75

    # Omitting the injected settings still yields the historical default.
    unaffected = AnchorDrivenWindowBuilder()
    assert unaffected._flank_ratio == 0.50


def test_syntactic_tree_distance_engine_falls_back_to_settings_defaults() -> None:
    assert default_settings.stage3.max_exact_ted_nodes == 256
    assert default_settings.stage3.max_total_nodes == 100_000
    assert default_settings.stage3.use_structural_hash_for_fallback is True

    engine = SyntacticTreeDistanceEngine()

    assert engine._max_exact_ted_nodes == 256
    assert engine._max_total_nodes == 100_000
    assert engine._use_structural_hash_for_fallback is True
