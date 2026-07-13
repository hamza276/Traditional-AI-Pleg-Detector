"""Tests proving Stage 4 semantic evidence catches what Stage 1-3 miss.

Two complementary tests are provided:

* ``test_bag_of_words_paraphrase_defeats_stage23_but_stage4_still_flags_it``
  runs through the default (mock, network-free) ``DeterministicHashingEncoder``
  and is always collected in CI. It proves the Stage 4 *wiring* end-to-end:
  Stage 2/3's contiguous-exact-match requirement is fragmented into nothing by
  scattered filler words, yet Stage 4's order-insensitive bag-of-words
  similarity still fires and measurably raises the verdict.

* ``test_true_synonym_paraphrase_is_rescued_by_real_bi_encoder`` runs the real
  ``sentence-transformers`` bi-encoder against a genuine synonym-level
  paraphrase (no shared surface tokens for the swapped words at all -- a case
  the hash-trick mock fundamentally cannot solve, since it only ever measures
  literal token overlap). This is the test that proves real *meaning*
  understanding, not just lexical overlap.

  It needs network on first run to download ``all-MiniLM-L6-v2`` weights
  (cached under the Hugging Face cache afterward). CI containers are
  ephemeral with no persistent cache, and committing model weights into the
  repository is explicitly out of scope, so this test is skipped by default
  and only runs when ``PLAGENGINE_RUN_REAL_MODEL_TESTS=1`` is set in the
  environment (e.g. for a manual/local verification run).
"""

from __future__ import annotations

import os

import pytest

from plagiarism_engine.orchestration import PlagiarismPipeline
from plagiarism_engine.settings import Stage1Settings, Stage4Settings
from plagiarism_engine.stage6_ml_fusion import VerdictLabel


_STAGE1_SETTINGS = Stage1Settings(chunk_size=200, overlap=20)

_UNRELATED_TEXT = (
    "the stock market fluctuated wildly amid economic uncertainty this fiscal "
    "quarter as investors weighed interest rate decisions from central banks"
)


def _unrelated_baseline_probability(
    *,
    source_text: str,
    stage4_settings: Stage4Settings | None = None,
) -> float:
    """Return the verdict probability for content sharing nothing with the source."""

    pipeline = PlagiarismPipeline(
        stage1_settings=_STAGE1_SETTINGS,
        stage4_settings=stage4_settings,
    )
    verdict = pipeline.check(
        suspicious_document_id="unrelated-doc",
        suspicious_text=_UNRELATED_TEXT,
        source_documents={"source-match": source_text},
    )
    assert verdict.label == VerdictLabel.CLEAR
    assert verdict.source_document_id is None
    return verdict.probability


# ---------------------------------------------------------------------------
# CI-safe: mock DeterministicHashingEncoder, validates the Stage 4 wiring.
# ---------------------------------------------------------------------------

_BAG_OF_WORDS_SOURCE = (
    "Photosynthesis is the process by which green plants and some other "
    "organisms use sunlight to synthesize nutrients from carbon dioxide and "
    "water. Photosynthesis in plants generally involves the green pigment "
    "chlorophyll and generates oxygen as a byproduct. This process occurs "
    "primarily in the leaves of plants and is essential for most life on Earth. "
    "Without photosynthesis the atmosphere would lack the oxygen that animals "
    "depend on for cellular respiration and survival."
)

# Every 4th word replaced by a distinct, unrelated filler so no contiguous
# exact run of 8+ tokens survives (Stage 2's min_match_len), even though the
# token *set* overlap with the source stays high (Stage 1 retrieval still
# finds it). This isolates exactly the gap Stage 4 is meant to close.
_FILLERS = (
    "xylophone bicycle umbrella trombone kayak lantern mattress compass "
    "sandwich telescope hammock violin pretzel anchor blanket raccoon "
    "asteroid canyon"
).split()


def _make_filler_paraphrase(text: str, fillers: list[str]) -> str:
    words = text.split()
    fillers_cycle = iter(fillers * 3)
    return " ".join(
        next(fillers_cycle) if index % 4 == 3 else word
        for index, word in enumerate(words)
    )


_BAG_OF_WORDS_SUSPICIOUS = _make_filler_paraphrase(_BAG_OF_WORDS_SOURCE, _FILLERS)


def test_bag_of_words_paraphrase_defeats_stage23_but_stage4_still_flags_it() -> None:
    pipeline = PlagiarismPipeline(stage1_settings=_STAGE1_SETTINGS)

    verdict = pipeline.check(
        suspicious_document_id="suspicious-doc",
        suspicious_text=_BAG_OF_WORDS_SUSPICIOUS,
        source_documents={"source-match": _BAG_OF_WORDS_SOURCE},
    )

    # Stage 2/3 exact/near-exact matching found nothing: the filler words
    # break up every contiguous run below the 8-token minimum tile length.
    assert verdict.raw_features["stage2_exact_tile_count"] == 0
    assert verdict.raw_features["stage3_max_alignment_similarity"] == 0.0

    # Stage 4's order-insensitive semantic similarity still fires.
    assert verdict.raw_features["stage4_calibrated_match_count"] >= 1
    assert verdict.raw_features["stage4_mean_topk_calibrated_similarity"] > 0.5

    baseline_probability = _unrelated_baseline_probability(source_text=_BAG_OF_WORDS_SOURCE)
    assert verdict.source_document_id == "source-match"
    assert verdict.label in (VerdictLabel.HIGH, VerdictLabel.CRITICAL)
    assert verdict.probability > baseline_probability + 0.3


# ---------------------------------------------------------------------------
# Opt-in: real sentence-transformers bi-encoder, validates true meaning
# understanding (no shared surface tokens for the swapped words at all).
# ---------------------------------------------------------------------------

_SYNONYM_SOURCE = (
    "The company announced a significant increase in quarterly profits due to "
    "strong consumer demand and improved operational efficiency across all "
    "major divisions."
)
# True synonym swaps: "firm"/"company", "revealed"/"announced", "rise"/
# "increase", "earnings"/"profits", "customer appetite"/"consumer demand",
# "enhanced"/"improved", "productivity"/"efficiency", "principal"/"major" --
# none of the swapped words share any surface characters with their source
# counterpart, so a bag-of-words hash trick would see this as unrelated.
_SYNONYM_SUSPICIOUS = (
    "The firm revealed a substantial rise in quarterly earnings due to "
    "robust customer appetite and enhanced operational productivity across all "
    "principal divisions."
)


@pytest.mark.real_model
@pytest.mark.skipif(
    os.environ.get("PLAGENGINE_RUN_REAL_MODEL_TESTS") != "1",
    reason=(
        "needs network to download all-MiniLM-L6-v2 weights on first use; "
        "set PLAGENGINE_RUN_REAL_MODEL_TESTS=1 to opt in for a manual run"
    ),
)
def test_true_synonym_paraphrase_is_rescued_by_real_bi_encoder() -> None:
    stage4_settings = Stage4Settings(encoder_backend="sentence_transformer")
    pipeline = PlagiarismPipeline(
        stage1_settings=_STAGE1_SETTINGS,
        stage4_settings=stage4_settings,
    )

    verdict = pipeline.check(
        suspicious_document_id="suspicious-doc",
        suspicious_text=_SYNONYM_SUSPICIOUS,
        source_documents={"source-match": _SYNONYM_SOURCE},
    )

    # Stage 1 retrieval (and therefore Stage 2/3) found nothing at all for
    # this pair -- the shared vocabulary is just common stopwords, well below
    # the MinHash Jaccard threshold. No stage1_/stage2_/stage3_ keys are even
    # present in this fallback path.
    assert "stage2_exact_tile_count" not in verdict.raw_features
    assert "stage3_max_alignment_similarity" not in verdict.raw_features

    # The real bi-encoder recognizes the paraphrase as semantically close.
    assert verdict.raw_features["stage4_calibrated_match_count"] >= 1
    assert verdict.raw_features["stage4_mean_topk_calibrated_similarity"] > 0.6

    baseline_probability = _unrelated_baseline_probability(
        source_text=_SYNONYM_SOURCE,
        stage4_settings=stage4_settings,
    )
    assert verdict.source_document_id == "source-match"
    assert verdict.label != VerdictLabel.CLEAR
    assert verdict.probability > baseline_probability + 0.2
