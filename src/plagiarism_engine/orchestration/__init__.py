"""Real Stage 1 -> Stage 2 -> Stage 3 plagiarism-detection pipeline orchestration."""

from .plagiarism_pipeline import (
    IngestedDocument,
    PlagiarismCorpus,
    PlagiarismPipeline,
    derive_document_id,
)

__all__ = [
    "IngestedDocument",
    "PlagiarismCorpus",
    "PlagiarismPipeline",
    "derive_document_id",
]
