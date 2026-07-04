"""Stage 4: semantic vector search and cross-lingual embedding layer."""

from .calibration import (
    CalibratedVectorMatch,
    LanguagePairCalibration,
    LanguagePairThresholdPolicy,
)
from .embedding_cache import (
    CacheLookupStats,
    EmbeddingCacheBackend,
    EmbeddingCacheKeyBuilder,
    Float32Vector,
    InMemoryEmbeddingCache,
)
from .embedding_engine import (
    DeterministicHashingEncoder,
    EmbeddingBatch,
    EmbeddingEngineResult,
    EmbeddingPayload,
    EmbeddingRequest,
    EmbeddingResult,
    Float32Matrix,
    VectorEmbeddingEngine,
    VectorEncoder,
)
from .local_vector_index import (
    LocalVectorIndex,
    VectorIndexType,
    VectorSearchResult,
)
from .orchestrator import (
    SemanticSearchOrchestrator,
    SemanticSearchPair,
    SemanticVectorMatch,
    Stage4Features,
    Stage4Result,
)
from .segmentation import (
    MultiGranularFrameSplitter,
    SegmentationMode,
    SemanticSegment,
    TextScope,
)

__all__ = [
    "CacheLookupStats",
    "CalibratedVectorMatch",
    "DeterministicHashingEncoder",
    "EmbeddingBatch",
    "EmbeddingCacheBackend",
    "EmbeddingCacheKeyBuilder",
    "EmbeddingEngineResult",
    "EmbeddingPayload",
    "EmbeddingRequest",
    "EmbeddingResult",
    "Float32Matrix",
    "Float32Vector",
    "InMemoryEmbeddingCache",
    "LanguagePairCalibration",
    "LanguagePairThresholdPolicy",
    "LocalVectorIndex",
    "MultiGranularFrameSplitter",
    "SegmentationMode",
    "SemanticSearchOrchestrator",
    "SemanticSearchPair",
    "SemanticSegment",
    "SemanticVectorMatch",
    "Stage4Features",
    "Stage4Result",
    "TextScope",
    "VectorEmbeddingEngine",
    "VectorEncoder",
    "VectorIndexType",
    "VectorSearchResult",
]
