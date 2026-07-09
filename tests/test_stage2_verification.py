"""Stage 2 candidate verification and exact-match contract tests."""

from __future__ import annotations

from plagiarism_engine.stage1_ingestion_retrieval.tokenizer_chunker import (
    SlidingWindowChunker,
    TextChunk,
)
from plagiarism_engine.stage2_candidate_verification.chunk_stitcher import (
    BoundaryAwareChunkStitcher,
    StitchedTokenWindow,
)
from plagiarism_engine.stage2_candidate_verification.composer import (
    Stage1Candidate,
    VerificationComposer,
)
from plagiarism_engine.stage2_candidate_verification.idf_weighter import (
    RarityLabel,
    StaticIDFWeighter,
)
from plagiarism_engine.stage2_candidate_verification.rkr_gst import RKRGSTEngine, RawTile


def test_rkr_gst_finds_known_exact_match(sample_document_ids: tuple[str, str]) -> None:
    suspicious_id, source_id = sample_document_ids
    tokens = ("alpha", "beta", "gamma", "delta", "epsilon")
    suspicious_window = StitchedTokenWindow(
        document_id=suspicious_id,
        chunk_ids=("suspicious-doc:chunk:00000000",),
        chunk_indexes=(0,),
        token_start=0,
        token_end=len(tokens),
        tokens=tokens,
        global_token_indexes=tuple(range(len(tokens))),
    )
    source_window = StitchedTokenWindow(
        document_id=source_id,
        chunk_ids=("source-doc:chunk:00000000",),
        chunk_indexes=(0,),
        token_start=10,
        token_end=10 + len(tokens),
        tokens=tokens,
        global_token_indexes=tuple(range(10, 10 + len(tokens))),
    )

    result = RKRGSTEngine(min_match_len=3, max_window_tokens=5).find_tiles(
        suspicious_window=suspicious_window,
        source_window=source_window,
    )

    assert result.tiles
    assert result.tiles[0].length == len(tokens)
    assert result.tiles[0].source_start == 10
    assert result.diagnostics.tiles_emitted == 1


def test_idf_weighter_labels_common_and_rare_tiles(
    sample_document_ids: tuple[str, str],
) -> None:
    suspicious_id, source_id = sample_document_ids
    common = _raw_tile(suspicious_id, source_id, ("the", "and", "of"), 0, 0)
    rare = _raw_tile(suspicious_id, source_id, ("quasar", "xenolith", "zeolite"), 5, 8)
    weighter = StaticIDFWeighter(
        {"the": 0.2, "and": 0.3, "of": 0.4, "quasar": 4.5, "xenolith": 5.0, "zeolite": 4.0}
    )

    tiles = weighter.annotate_tiles((common, rare))

    assert tiles[0].rarity_label == RarityLabel.COMMON
    assert tiles[1].rarity_label == RarityLabel.RARE
    assert tiles[0].structural_weight < tiles[1].structural_weight


def test_chunk_stitching_deduplicates_overlap_without_drift() -> None:
    first = _text_chunk("doc-1", 0, 0, ("alpha", "beta", "gamma", "delta"))
    second = _text_chunk("doc-1", 1, 2, ("gamma", "delta", "epsilon"))

    windows = BoundaryAwareChunkStitcher().stitch_chunks((second, first))

    assert len(windows) == 1
    assert windows[0].tokens == ("alpha", "beta", "gamma", "delta", "epsilon")
    assert windows[0].global_token_indexes == (0, 1, 2, 3, 4)
    assert windows[0].local_to_global(4) == 4


def test_verification_composer_smoke_builds_feature_vector(
    sample_document_ids: tuple[str, str],
) -> None:
    suspicious_id, source_id = sample_document_ids
    tokens = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")
    suspicious_chunk = _text_chunk(suspicious_id, 0, 0, tokens)
    source_chunk = _text_chunk(source_id, 0, 0, tokens)
    provider = _ChunkProvider((suspicious_chunk, source_chunk))
    composer = VerificationComposer(
        chunk_provider=provider,
        rkr_gst_engine=RKRGSTEngine(min_match_len=3, max_window_tokens=6),
    )

    results = composer.verify(
        (
            Stage1Candidate(
                suspicious_document_id=suspicious_id,
                suspicious_chunk_id=suspicious_chunk.chunk_id,
                source_document_id=source_id,
                source_chunk_id=source_chunk.chunk_id,
                estimated_similarity=0.9,
                matched_bands=4,
            ),
        )
    )

    assert len(results) == 1
    assert results[0].features.exact_tile_count >= 1
    assert results[0].features.max_stage1_similarity == 0.9


def test_verification_composer_skips_oversized_window_without_crashing(
    sample_document_ids: tuple[str, str],
) -> None:
    # Regression for S1-2: when a stitched window exceeds the engine's
    # max_sequence_tokens (as happens under a misconfigured
    # stitcher_max_window_tokens > max_sequence_tokens that bypasses the
    # settings validator via explicit constructor args), the composer must
    # degrade gracefully -- the pair still verifies, emitting a warning and no
    # tiles -- instead of aborting the pair with a raw ValueError.
    suspicious_id, source_id = sample_document_ids
    tokens = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")
    suspicious_chunk = _text_chunk(suspicious_id, 0, 0, tokens)
    source_chunk = _text_chunk(source_id, 0, 0, tokens)
    provider = _ChunkProvider((suspicious_chunk, source_chunk))
    composer = VerificationComposer(
        chunk_provider=provider,
        rkr_gst_engine=RKRGSTEngine(
            min_match_len=3, max_window_tokens=6, max_sequence_tokens=3
        ),
    )

    results = composer.verify(
        (
            Stage1Candidate(
                suspicious_document_id=suspicious_id,
                suspicious_chunk_id=suspicious_chunk.chunk_id,
                source_document_id=source_id,
                source_chunk_id=source_chunk.chunk_id,
                estimated_similarity=0.9,
                matched_bands=4,
            ),
        )
    )

    assert len(results) == 1
    assert results[0].features.exact_tile_count == 0
    assert any("oversized window" in warning for warning in results[0].warnings)


def _text_chunk(
    document_id: str,
    chunk_index: int,
    token_start: int,
    tokens: tuple[str, ...],
) -> TextChunk:
    return TextChunk(
        document_id=document_id,
        chunk_id=SlidingWindowChunker.build_chunk_id(document_id, chunk_index),
        chunk_index=chunk_index,
        token_start_index=token_start,
        token_end_index=token_start + len(tokens),
        char_start_offset=token_start,
        char_end_offset=token_start + len(tokens),
        tokens=tokens,
        text=" ".join(tokens),
    )


def _raw_tile(
    suspicious_id: str,
    source_id: str,
    tokens: tuple[str, ...],
    suspicious_start: int,
    source_start: int,
) -> RawTile:
    return RawTile(
        suspicious_document_id=suspicious_id,
        source_document_id=source_id,
        suspicious_start=suspicious_start,
        suspicious_end=suspicious_start + len(tokens),
        source_start=source_start,
        source_end=source_start + len(tokens),
        suspicious_local_start=suspicious_start,
        source_local_start=source_start,
        length=len(tokens),
        tokens=tokens,
    )


class _ChunkProvider:
    def __init__(self, chunks: tuple[TextChunk, ...]) -> None:
        self._chunks = {(chunk.document_id, chunk.chunk_id): chunk for chunk in chunks}

    def get_chunk(self, document_id: str, chunk_id: str) -> TextChunk | None:
        return self._chunks.get((document_id, chunk_id))
