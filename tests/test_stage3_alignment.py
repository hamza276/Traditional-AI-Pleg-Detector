"""Stage 3 local alignment and syntactic similarity contract tests."""

from __future__ import annotations

from plagiarism_engine.stage2_candidate_verification.rkr_gst import RawTile
from plagiarism_engine.stage3_local_alignment.local_alignment import (
    AlignmentMode,
    LocalAlignmentEngine,
    SkipReason,
)
from plagiarism_engine.stage3_local_alignment.orchestrator import (
    AlignmentOrchestrator,
    DocumentSlice,
)
from plagiarism_engine.stage3_local_alignment.substitution import SubstitutionMatrix
from plagiarism_engine.stage3_local_alignment.syntactic_tree import (
    SyntaxNode,
    TreeComparisonMode,
    SyntacticTreeDistanceEngine,
)
from plagiarism_engine.stage3_local_alignment.window_builder import (
    AnchorDrivenWindowBuilder,
)


def test_alignment_modes_and_budget_fallback() -> None:
    tokens = ("alpha", "beta", "gamma")
    full = LocalAlignmentEngine(max_dp_cells=10_000).align(tokens, tokens)
    banded = LocalAlignmentEngine(max_dp_cells=10_000).align(tokens, tokens, band_width=1)
    long_tokens = tuple(f"tok{i}" for i in range(20))
    rolling = LocalAlignmentEngine(max_dp_cells=10, max_rolling_cells=1_000).align(
        long_tokens,
        long_tokens,
    )
    skipped = LocalAlignmentEngine(max_dp_cells=10, max_rolling_cells=10).rolling_score_only(
        long_tokens,
        long_tokens,
    )

    assert full.mode == AlignmentMode.FULL
    assert full.normalized_score > 0.0
    assert banded.mode == AlignmentMode.BANDED
    assert rolling.mode == AlignmentMode.ROLLING_SCORE_ONLY
    assert skipped.skip_reason == SkipReason.DP_CELL_BUDGET_EXCEEDED


def test_substitution_matrix_soft_match_fallback() -> None:
    matrix = SubstitutionMatrix(subword_jaccard_threshold=0.40, soft_match_score=1.5)

    decision = matrix.decision("internationalization", "internationalisation")

    assert decision.is_soft_match
    assert decision.score > matrix.mismatch_penalty
    assert decision.subword_jaccard is not None


def test_syntactic_tree_budget_falls_back_to_multiset_jaccard() -> None:
    left = SyntaxNode("root", (SyntaxNode("child"),))
    right = SyntaxNode("root", (SyntaxNode("child"),))
    engine = SyntacticTreeDistanceEngine(max_exact_ted_nodes=1)

    result = engine.compare(left, right)

    assert result.mode == TreeComparisonMode.MULTISET_JACCARD
    assert result.exact_node_budget_exceeded
    assert result.similarity == 1.0


def test_alignment_orchestrator_builds_stage3_result(
    sample_document_ids: tuple[str, str],
) -> None:
    suspicious_id, source_id = sample_document_ids
    tokens = ("zero", "alpha", "beta", "gamma", "omega")
    store = _SliceStore({suspicious_id: tokens, source_id: tokens})
    orchestrator = AlignmentOrchestrator(
        slice_store=store,
        window_builder=AnchorDrivenWindowBuilder(min_flank_tokens=1, max_flank_tokens=2),
        alignment_engine=LocalAlignmentEngine(max_dp_cells=10_000),
        trigger_syntax_min_alignment_similarity=1.0,
    )
    anchor = RawTile(
        suspicious_document_id=suspicious_id,
        source_document_id=source_id,
        suspicious_start=1,
        suspicious_end=3,
        source_start=1,
        source_end=3,
        suspicious_local_start=1,
        source_local_start=1,
        length=2,
        tokens=("alpha", "beta"),
    )

    result = orchestrator.align_pair(
        suspicious_document_id=suspicious_id,
        source_document_id=source_id,
        anchors=(anchor,),
    )

    assert result.features.window_count == 1
    assert result.features.aligned_window_count == 1
    assert result.features.max_alignment_similarity > 0.0


class _SliceStore:
    def __init__(self, documents: dict[str, tuple[str, ...]]) -> None:
        self._documents = documents

    def get_token_count(self, document_id: str) -> int | None:
        tokens = self._documents.get(document_id)
        return None if tokens is None else len(tokens)

    def get_slice(
        self,
        document_id: str,
        token_start: int,
        token_end: int,
    ) -> DocumentSlice | None:
        tokens = self._documents.get(document_id)
        if tokens is None:
            return None
        return DocumentSlice(
            document_id=document_id,
            token_start=token_start,
            token_end=token_end,
            tokens=tokens[token_start:token_end],
        )
