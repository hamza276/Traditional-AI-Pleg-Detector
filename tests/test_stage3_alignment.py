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


# ---------------------------------------------------------------------------
# SubstitutionMatrix decision() memoization: correctness parity + bounds
# ---------------------------------------------------------------------------


def test_decision_cache_matches_uncached_computation() -> None:
    """Cached decision() must be byte-for-byte identical to the raw computation."""

    import random

    matrix = SubstitutionMatrix()
    rng = random.Random(11)
    vocabulary = [f"tok{i}" for i in range(20)] + ["internationalization", "internationalisation"]

    for _ in range(500):
        left = rng.choice(vocabulary)
        right = rng.choice(vocabulary)
        cached = matrix.decision(left, right)
        uncached = matrix._compute_decision(left, right)
        assert cached == uncached


def test_decision_cache_is_consistent_across_repeated_calls() -> None:
    matrix = SubstitutionMatrix()
    first = matrix.decision("alpha", "beta")
    second = matrix.decision("alpha", "beta")
    assert first == second


def test_decision_cache_lru_evicts_least_recently_used() -> None:
    matrix = SubstitutionMatrix(decision_cache_max_size=2)
    matrix.decision("a", "1")
    matrix.decision("a", "2")
    matrix.decision("a", "1")  # touch -- ("a","1") is no longer least-recently-used
    matrix.decision("a", "3")  # forces eviction of the true LRU entry

    assert ("a", "1") in matrix._decision_cache
    assert ("a", "3") in matrix._decision_cache
    assert ("a", "2") not in matrix._decision_cache
    assert len(matrix._decision_cache) == 2


def test_decision_cache_max_size_rejects_non_positive() -> None:
    for invalid in (0, -1):
        try:
            SubstitutionMatrix(decision_cache_max_size=invalid)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for non-positive decision_cache_max_size")


def test_alignment_result_unchanged_with_and_without_effective_caching() -> None:
    """Proves the memoization is behavior-preserving on a fixed alignment input.

    A cache of size 1 forces near-constant eviction (almost every lookup is
    a miss), while the default cache size lets nearly everything hit; both
    must still traverse the exact same ``_compute_decision`` logic and
    therefore produce an identical alignment result.
    """

    suspicious = tuple(f"tok{i % 12}" for i in range(60))
    source = tuple(f"tok{(i * 5) % 12}" for i in range(60))

    engine_effectively_uncached = LocalAlignmentEngine(
        substitution_matrix=SubstitutionMatrix(decision_cache_max_size=1),
    )
    engine_cached = LocalAlignmentEngine(
        substitution_matrix=SubstitutionMatrix(decision_cache_max_size=100_000),
    )

    result_uncached = engine_effectively_uncached.smith_waterman_full(suspicious, source)
    result_cached = engine_cached.smith_waterman_full(suspicious, source)

    assert result_uncached.score == result_cached.score
    assert result_uncached.normalized_score == result_cached.normalized_score
    assert result_uncached.exact_match_count == result_cached.exact_match_count
    assert result_uncached.soft_match_count == result_cached.soft_match_count
    assert result_uncached.traceback == result_cached.traceback


def test_full_alignment_bounded_cost_at_large_realistic_scale() -> None:
    """A large per-pair alignment at real production caps must stay bounded.

    600 tokens/side (~360K cells) stays within the real default
    ``max_dp_cells`` (2,000,000), so this exercises full-mode Smith-Waterman
    -- the DP hot loop -- at a realistic large-document scale, not an
    artificially shrunk test-only cap. The wall-clock cap is deliberately
    generous (a shared, loaded CI runner is far slower than an isolated
    benchmark): it exists to catch a genuine blow-up (e.g. the decision
    cache regressing to unbounded per-cell recomputation), not to assert a
    specific performance number.
    """

    import random
    import time

    rng = random.Random(3)
    vocabulary = [f"tok{i}" for i in range(200)]
    suspicious = tuple(rng.choice(vocabulary) for _ in range(600))
    source = tuple(rng.choice(vocabulary) for _ in range(600))

    engine = LocalAlignmentEngine()
    start = time.perf_counter()
    result = engine.align(suspicious, source)
    elapsed = time.perf_counter() - start

    assert result.mode == AlignmentMode.FULL
    assert elapsed < 60.0, f"large full-mode alignment took too long: {elapsed:.2f}s"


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
