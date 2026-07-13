"""Correctness-parity and bounded-cost tests for the deterministic smoke pipeline.

``pipeline_runner._longest_common_run`` was rewritten from a pure-Python
O(len(a) * len(b)) nested loop into a row-wise numpy-vectorized recurrence
(see the module docstring for the same function). These tests prove the
rewrite is behavior-preserving and that its token cap keeps worst-case cost
bounded.
"""

from __future__ import annotations

import time

import pytest

from plagiarism_engine import pipeline_runner
from plagiarism_engine.pipeline_runner import (
    _longest_common_run,
    run_deterministic_pipeline,
)
from plagiarism_engine.stage6_ml_fusion import StrictnessLevel


def _naive_longest_common_run(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    """Reference O(len(a) * len(b)) implementation identical to the original."""

    if not a or not b:
        return 0
    la, lb = len(a), len(b)
    prev = [0] * (lb + 1)
    best = 0
    for i in range(1, la + 1):
        curr = [0] * (lb + 1)
        for j in range(1, lb + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
                if curr[j] > best:
                    best = curr[j]
            else:
                curr[j] = 0
        prev = curr
    return best


# ---------------------------------------------------------------------------
# Correctness parity: vectorized implementation vs. the original naive DP
# ---------------------------------------------------------------------------

_FIXED_CASES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    ((), ()),
    (("x",), ()),
    ((), ("y",)),
    (("x", "y"), ("y", "x", "y")),
    (("a", "a", "a"), ("a", "a")),
    (("a", "b", "c", "d"), ("b", "c", "d", "a")),
    (("same", "same", "same"), ("same", "same", "same")),
    (("unicode-é", "z"), ("z", "unicode-é")),
    (("alpha", "beta", "gamma"), ("delta", "epsilon", "zeta")),
    (("repeat",) * 50, ("repeat",) * 30),
)


@pytest.mark.parametrize("a,b", _FIXED_CASES)
def test_vectorized_dp_matches_naive_reference_on_fixed_cases(
    a: tuple[str, ...],
    b: tuple[str, ...],
) -> None:
    assert _longest_common_run(a, b) == _naive_longest_common_run(a, b)


def test_vectorized_dp_matches_naive_reference_on_random_cases() -> None:
    import random

    rng = random.Random(42)
    vocabulary = [f"tok{i}" for i in range(15)]
    for _ in range(100):
        a = tuple(rng.choice(vocabulary) for _ in range(rng.randint(0, 40)))
        b = tuple(rng.choice(vocabulary) for _ in range(rng.randint(0, 40)))
        assert _longest_common_run(a, b) == _naive_longest_common_run(a, b)


def test_cap_truncates_both_sides_identically_to_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """A small cap must truncate exactly like slicing each side before the DP."""

    monkeypatch.setattr(
        pipeline_runner.default_settings.pipeline_runner,
        "max_longest_common_run_tokens",
        5,
    )
    a = tuple(f"a{i}" for i in range(20)) + ("shared", "shared", "shared")
    b = ("shared", "shared", "shared") + tuple(f"b{i}" for i in range(20))

    # Only the first 5 tokens of each side are considered, so the "shared"
    # run beyond the cap boundary must not be found.
    assert _longest_common_run(a, b) == _naive_longest_common_run(a[:5], b[:5])
    assert _longest_common_run(a, b) == 0


def test_end_to_end_verdict_unchanged_by_vectorization(monkeypatch: pytest.MonkeyPatch) -> None:
    """The full deterministic pipeline verdict must be identical old vs. new.

    Runs ``run_deterministic_pipeline`` once with the original naive DP
    (monkeypatched in) and once with the current vectorized implementation
    on the same fixed input, and asserts every verdict field matches.
    """

    suspicious_text = (
        "The quick brown fox jumps over the lazy dog near the riverbank "
        "while researchers document unusual animal behavior patterns."
    )
    source_text = (
        "A quick brown fox jumped over a lazy dog by the riverbank as "
        "researchers documented unusual animal behavior patterns in detail."
    )

    def _run() -> dict[str, object]:
        verdict = run_deterministic_pipeline(
            suspicious_text=suspicious_text,
            source_texts=(source_text,),
            strictness=StrictnessLevel.STANDARD,
        )
        return {
            "label": verdict.label,
            "probability": verdict.probability,
            "document_id": verdict.document_id,
            "source_document_id": verdict.source_document_id,
            "raw_features": dict(verdict.raw_features),
        }

    monkeypatch.setattr(pipeline_runner, "_longest_common_run", _naive_longest_common_run)
    naive_result = _run()

    monkeypatch.undo()
    vectorized_result = _run()

    assert naive_result == vectorized_result


# ---------------------------------------------------------------------------
# Bounded cost: the cap must keep worst-case wall-clock low
# ---------------------------------------------------------------------------


def test_longest_common_run_bounded_cost_at_cap_size() -> None:
    """Two token sequences at the configured cap must complete quickly.

    A small shared vocabulary maximizes hash/comparison collisions, which is
    the worst case for the row-wise recurrence.
    """

    import random

    rng = random.Random(7)
    cap = pipeline_runner.default_settings.pipeline_runner.max_longest_common_run_tokens
    vocabulary = [f"tok{i}" for i in range(500)]
    a = tuple(rng.choice(vocabulary) for _ in range(cap))
    b = tuple(rng.choice(vocabulary) for _ in range(cap))

    start = time.perf_counter()
    _longest_common_run(a, b)
    elapsed = time.perf_counter() - start

    assert elapsed < 5.0, f"longest-common-run at cap size took too long: {elapsed:.2f}s"


def test_longest_common_run_ignores_tokens_beyond_cap() -> None:
    """Inputs far larger than the cap must not change the cap-bound cost."""

    cap = pipeline_runner.default_settings.pipeline_runner.max_longest_common_run_tokens
    oversized_a = tuple(f"a{i}" for i in range(cap * 3))
    oversized_b = tuple(f"b{i}" for i in range(cap * 3))

    start = time.perf_counter()
    result = _longest_common_run(oversized_a, oversized_b)
    elapsed = time.perf_counter() - start

    assert result == 0
    assert elapsed < 5.0
