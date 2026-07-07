"""Stage 4: semantic vector search and cross-lingual embedding layer."""

from .ann_index import HnswVectorIndex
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
    build_default_embedding_cache_backend,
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
from .redis_embedding_cache import RedisEmbeddingCacheBackend
from .segmentation import (
    MultiGranularFrameSplitter,
    SegmentationMode,
    SemanticSegment,
    TextScope,
)
from .sentence_transformer_encoder import SentenceTransformerEncoder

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
    "HnswVectorIndex",
    "InMemoryEmbeddingCache",
    "LanguagePairCalibration",
    "LanguagePairThresholdPolicy",
    "LocalVectorIndex",
    "MultiGranularFrameSplitter",
    "RedisEmbeddingCacheBackend",
    "SegmentationMode",
    "SemanticSearchOrchestrator",
    "SemanticSearchPair",
    "SemanticSegment",
    "SemanticVectorMatch",
    "SentenceTransformerEncoder",
    "Stage4Features",
    "Stage4Result",
    "TextScope",
    "VectorEmbeddingEngine",
    "VectorEncoder",
    "VectorIndexType",
    "VectorSearchResult",
    "build_default_embedding_cache_backend",
]
