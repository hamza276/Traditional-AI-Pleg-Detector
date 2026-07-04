"""Stage 2: candidate verification and exact-match engine."""

from .chunk_stitcher import (
    BoundaryAwareChunkStitcher,
    ParsedChunkId,
    StitchedTokenWindow,
)
from .composer import (
    ChunkProvider,
    Stage1Candidate,
    VerificationComposer,
    VerificationFeatures,
    VerificationResult,
)
from .idf_weighter import ExactTile, RarityLabel, StaticIDFWeighter
from .rkr_gst import EngineDiagnostics, RawTile, RKRResult, RKRGSTEngine

__all__ = [
    "BoundaryAwareChunkStitcher",
    "ChunkProvider",
    "EngineDiagnostics",
    "ExactTile",
    "ParsedChunkId",
    "RKRResult",
    "RKRGSTEngine",
    "RarityLabel",
    "RawTile",
    "Stage1Candidate",
    "StaticIDFWeighter",
    "StitchedTokenWindow",
    "VerificationComposer",
    "VerificationFeatures",
    "VerificationResult",
]
