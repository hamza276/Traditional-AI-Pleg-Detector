"""Stage 1: deterministic ingestion, chunk retrieval, and fingerprinting."""

from .minhash_lsh_retriever import (
    ChunkMinHashSignature,
    InMemoryStorageBackend,
    LSHChunkCandidate,
    MinHashLSHRetriever,
    StorageBackend,
    build_default_storage_backend,
)
from .redis_storage_backend import RedisStorageBackend
from .text_ingestor import NormalizedDocument, TextIngestor
from .tokenizer_chunker import (
    SlidingWindowChunker,
    TextChunk,
    TokenSpan,
    UnicodeWordTokenizer,
)
from .winnowing_fingerprinter import KGramFingerprint, WinnowingFingerprinter

__all__ = [
    "ChunkMinHashSignature",
    "InMemoryStorageBackend",
    "KGramFingerprint",
    "LSHChunkCandidate",
    "MinHashLSHRetriever",
    "NormalizedDocument",
    "RedisStorageBackend",
    "SlidingWindowChunker",
    "StorageBackend",
    "TextChunk",
    "TextIngestor",
    "TokenSpan",
    "UnicodeWordTokenizer",
    "WinnowingFingerprinter",
    "build_default_storage_backend",
]
