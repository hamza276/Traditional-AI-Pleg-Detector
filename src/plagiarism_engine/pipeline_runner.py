"""Deterministic CLI smoke pipeline runner.

This module wires real file text into Stage 6 without requiring production
Stage 1-5 model artefacts, external databases, GPU inference, or network calls.

It computes a minimal but meaningful set of lexical/stylometric heuristic
features from the raw text, then delegates to the existing Stage 6 components
(FeatureAggregator -> RulesetFusionEngine -> ThresholdCalibrator ->
ExplanationMapper -> VerdictGenerator) to produce a valid PlagiarismVerdict.

Design constraints
------------------
* No network calls.
* No subprocess / shell execution.
* No pickling.
* No GPU dependencies.
* All derived scores are deterministic given the same input text.
* Document IDs are SHA-256 digests of normalised text (hex, first 16 chars).
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Sequence

import numpy as np

from .settings import default_settings
from .stage6_ml_fusion import (
    PlagiarismVerdict,
    StrictnessLevel,
    VerdictGenerator,
)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = ["run_deterministic_pipeline"]

_WS_RE = re.compile(r"\s+")


def run_deterministic_pipeline(
    *,
    suspicious_text: str,
    source_texts: Sequence[str],
    strictness: StrictnessLevel = StrictnessLevel.STANDARD,
) -> PlagiarismVerdict:
    """Run a deterministic end-to-end plagiarism check on raw text.

    Parameters
    ----------
    suspicious_text:
        Full text of the suspicious document (already decoded).
    source_texts:
        Non-empty sequence of source document texts.
    strictness:
        Operating-point for threshold calibration.

    Returns
    -------
    PlagiarismVerdict
        A fully populated Stage 6 verdict.  The ``raw_features`` mapping on
        the verdict contains the heuristic feature names and values used.

    Notes
    -----
    This is a **smoke-level** runner.  It does *not* invoke production
    Stage 1-5 models.  The verdict metadata will contain
    ``"runner_mode": "deterministic_cli_smoke"`` to make this explicit.
    """
    if not isinstance(suspicious_text, str):
        raise TypeError("suspicious_text must be a str.")
    if (
        isinstance(source_texts, (str, bytes))
        or not isinstance(source_texts, Sequence)
        or not source_texts
    ):
        raise ValueError("source_texts must be a non-empty sequence.")

    susp_norm = _normalise(suspicious_text)
    susp_tokens = _tokenise(susp_norm)
    susp_id = _document_id(susp_norm)

    # Evaluate sources independently and select the strongest single source.
    # This avoids a mixed-source verdict assembled from unrelated maxima.
    best_raw: dict[str, float] | None = None
    best_source_id: str | None = None
    best_score = -math.inf

    for source_text in source_texts:
        if not isinstance(source_text, str):
            raise TypeError("source_texts must contain only str values.")
        source_norm = _normalise(source_text)
        source_tokens = _tokenise(source_norm)
        features = _compute_heuristic_features(
            susp_tokens=susp_tokens,
            source_tokens=source_tokens,
        )
        source_score = _source_signal_score(features)
        if source_score > best_score:
            best_raw = features
            best_source_id = _document_id(source_norm)
            best_score = source_score

    if best_raw is None or best_source_id is None:
        raise ValueError("no source document could be evaluated.")

    generator = VerdictGenerator()
    verdict = generator.generate(
        raw_features=best_raw,
        strictness=strictness,
        document_id=susp_id,
        source_document_id=best_source_id,
    )
    return verdict


# ---------------------------------------------------------------------------
# Heuristic feature computation
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """NFKC-normalise, collapse whitespace, and casefold text."""
    canonical = unicodedata.normalize("NFKC", text)
    return _WS_RE.sub(" ", canonical).strip().casefold()


def _tokenise(text: str) -> tuple[str, ...]:
    """Split on non-word characters and remove empty tokens."""
    return tuple(tok for tok in re.split(r"\W+", text) if tok)


def _document_id(normalised_text: str) -> str:
    """Return first 16 hex chars of SHA-256 of UTF-8 encoded normalised text."""
    return hashlib.sha256(normalised_text.encode("utf-8")).hexdigest()[:16]


def _compute_heuristic_features(
    *,
    susp_tokens: tuple[str, ...],
    source_tokens: tuple[str, ...],
) -> dict[str, float]:
    """Compute deterministic heuristic features from two token sequences.

    All values are derived from plain token operations - no models, no net.
    Feature names are chosen to map onto the Stage 6 default schema where
    possible, so that the schema aggregator picks them up with correct weights.
    Missing schema slots are left absent (the aggregator will impute them).
    """

    susp_set = set(susp_tokens)
    source_set = set(source_tokens)

    n_susp = len(susp_tokens)
    n_source = len(source_tokens)

    # --- lexical overlap -------------------------------------------------
    intersection = susp_set & source_set
    union = susp_set | source_set

    jaccard = len(intersection) / len(union) if union else 0.0
    overlap_ratio = len(intersection) / len(susp_set) if susp_set else 0.0

    # Suspicious window coverage approximates the fraction of suspicious tokens
    # present in the source vocabulary.
    susp_window_coverage = (
        sum(1 for t in susp_tokens if t in source_set) / n_susp if n_susp else 0.0
    )
    # Source window coverage approximates the fraction of source tokens present
    # in the suspicious vocabulary.
    source_window_coverage = (
        sum(1 for t in source_tokens if t in susp_set) / n_source if n_source else 0.0
    )

    # --- exact tile approximation ----------------------------------------
    # Count exact bigrams shared between suspicious and source.
    susp_bigrams = _ngrams(susp_tokens, 2)
    source_bigrams = _ngrams(source_tokens, 2)
    shared_bigrams = set(susp_bigrams) & set(source_bigrams)

    exact_tile_count = float(len(shared_bigrams))
    exact_token_count = float(sum(1 for t in susp_tokens if t in source_set))

    # --- longest common token run (approximate, O(n)) --------------------
    lcr = _longest_common_run(susp_tokens, source_tokens)
    max_tile_len = float(lcr)
    mean_tile_len = float(lcr) if exact_tile_count == 0.0 else (
        exact_token_count / max(exact_tile_count, 1.0)
    )

    # --- semantic placeholder (token Jaccard as proxy for sentence embedding) --
    semantic_similarity = jaccard  # deterministic, no model needed
    semantic_coverage = susp_window_coverage

    # --- stylometry placeholders -----------------------------------------
    mean_word_length_susp = (
        sum(len(t) for t in susp_tokens) / n_susp if n_susp else 0.0
    )
    # Normalise to [0, 1] by capping at 15 chars.
    mean_word_length_norm = min(mean_word_length_susp / 15.0, 1.0)

    # Pack into Stage 6 feature names (see FeatureAggregator.default_schema)
    features: dict[str, float] = {
        # Stage 1 retrieval-style features
        "stage1_candidate_count": 1.0 if source_tokens else 0.0,
        "stage1_max_lsh_similarity": jaccard,
        "stage1_mean_lsh_similarity": jaccard,
        "stage1_matched_band_total": float(len(intersection)),
        # Stage 2 exact-match features
        "stage2_exact_tile_count": exact_tile_count,
        "stage2_exact_token_count": exact_token_count,
        "stage2_weighted_exact_token_count": exact_token_count * jaccard,
        "stage2_max_tile_len": max_tile_len,
        "stage2_mean_tile_len": mean_tile_len,
        "stage2_suspicious_window_coverage": susp_window_coverage,
        "stage2_source_window_coverage": source_window_coverage,
        # Stage 3 alignment features (heuristic approximations)
        "stage3_max_alignment_similarity": overlap_ratio,
        "stage3_mean_alignment_similarity": jaccard,
        "stage3_exact_match_count": exact_tile_count,
        "stage3_soft_match_count": float(len(intersection)),
        "stage3_mean_gap_density": max(0.0, 1.0 - jaccard),
        "stage3_mean_syntax_similarity": jaccard,
        # Stage 4 semantic features (token Jaccard as proxy)
        "stage4_max_raw_similarity": semantic_similarity,
        "stage4_mean_topk_calibrated_similarity": semantic_similarity,
        "stage4_semantic_coverage": semantic_coverage,
        "stage4_calibrated_match_count": float(len(intersection)),
        # Stage 5 stylometry (placeholder heuristics)
        "stage5_max_anomaly_score": mean_word_length_norm * 4.0,
        "stage5_mean_anomaly_score": mean_word_length_norm * 2.0,
        "stage5_anomalous_window_count": 0.0,
        "stage5_author_match_confidence": 1.0 - jaccard,
        "stage5_stylometry_excluded_token_ratio": 0.0,
        "stage5_stylometry_feature_confidence_mean": mean_word_length_norm,
        # CLI-only diagnostics preserved in verdict.raw_features.
        "cli_suspicious_token_count": float(n_susp),
        "cli_source_token_count": float(n_source),
        "cli_lexical_overlap_ratio": overlap_ratio,
        "cli_longest_common_token_run": float(lcr),
        "cli_exact_overlap_density": susp_window_coverage,
        "cli_token_jaccard": jaccard,
        "cli_mean_word_length": mean_word_length_susp,
    }

    # Guard: all values must be finite
    return {k: v for k, v in features.items() if math.isfinite(v)}


def _source_signal_score(features: dict[str, float]) -> float:
    """Return a deterministic source-ranking score from heuristic features."""
    return (
        2.0 * features.get("stage2_suspicious_window_coverage", 0.0)
        + 1.5 * features.get("stage3_max_alignment_similarity", 0.0)
        + 1.5 * features.get("stage4_mean_topk_calibrated_similarity", 0.0)
        + 0.5 * min(features.get("cli_longest_common_token_run", 0.0) / 100.0, 1.0)
    )


def _ngrams(tokens: tuple[str, ...], n: int) -> list[tuple[str, ...]]:
    """Return all n-grams from a token sequence."""
    return [tuple(tokens[i: i + n]) for i in range(len(tokens) - n + 1)]


def _longest_common_run(
    a: tuple[str, ...],
    b: tuple[str, ...],
) -> int:
    """Return the length of the longest common contiguous sub-sequence.

    Same O(len(a) * len(b)) recurrence as a naive DP, but tokens are
    integer-encoded and each row is computed as one vectorized numpy
    operation instead of a per-cell Python loop, so the Python-level loop
    count drops from ``len(a) * len(b)`` to ``len(a)``. Each side is capped
    at ``settings.pipeline_runner.max_longest_common_run_tokens`` tokens to
    keep worst-case cost bounded on large files.
    """
    cap = default_settings.pipeline_runner.max_longest_common_run_tokens
    a = a[:cap]
    b = b[:cap]
    if not a or not b:
        return 0

    vocabulary: dict[str, int] = {}
    b_ids = _encode_tokens(b, vocabulary)
    a_ids = _encode_tokens(a, vocabulary)

    previous_row = np.zeros(len(b) + 1, dtype=np.int64)
    best = 0
    for token_id in a_ids:
        matches = b_ids == token_id
        current_row = np.zeros(len(b) + 1, dtype=np.int64)
        current_row[1:] = np.where(matches, previous_row[:-1] + 1, 0)
        row_best = int(current_row.max())
        if row_best > best:
            best = row_best
        previous_row = current_row
    return best


def _encode_tokens(tokens: tuple[str, ...], vocabulary: dict[str, int]) -> np.ndarray:
    """Map tokens to per-call integer ids so comparisons run at numpy speed.

    ``vocabulary`` is shared across both token sequences being compared so
    equal tokens always receive equal ids.
    """
    ids = np.empty(len(tokens), dtype=np.int64)
    for index, token in enumerate(tokens):
        token_id = vocabulary.get(token)
        if token_id is None:
            token_id = len(vocabulary)
            vocabulary[token] = token_id
        ids[index] = token_id
    return ids
