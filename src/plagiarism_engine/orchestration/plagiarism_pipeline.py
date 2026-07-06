"""Real Stage 1->2->3 plagiarism-detection pipeline composition.

This module wires the actual Stage 1 (ingestion, chunking, fingerprinting,
MinHash LSH retrieval), Stage 2 (RKR-GST exact tiling), and Stage 3
(anchor-driven Smith-Waterman local alignment) components together and feeds
their real result objects into Stage 6's ``VerdictGenerator`` using the
duck-typed shapes it already understands.

It only composes the existing public stage orchestrator/engine classes; it
does not implement or alter any stage's detection algorithm.
``pipeline_runner.run_deterministic_pipeline`` remains a separate,
heuristic-only fixture used strictly by tests -- it is not used here.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from typing import Mapping, Sequence

from plagiarism_engine.settings import (
    Stage1Settings,
    Stage2Settings,
    Stage3Settings,
    default_settings,
)
from plagiarism_engine.stage1_ingestion_retrieval.minhash_lsh_retriever import (
    InMemoryStorageBackend,
    MinHashLSHRetriever,
    StorageBackend,
)
from plagiarism_engine.stage1_ingestion_retrieval.text_ingestor import (
    NormalizedDocument,
    TextIngestor,
)
from plagiarism_engine.stage1_ingestion_retrieval.tokenizer_chunker import (
    SlidingWindowChunker,
    TextChunk,
    TokenSpan,
    UnicodeWordTokenizer,
)
from plagiarism_engine.stage1_ingestion_retrieval.winnowing_fingerprinter import (
    KGramFingerprint,
    WinnowingFingerprinter,
)
from plagiarism_engine.stage2_candidate_verification.composer import (
    Stage1Candidate,
    VerificationComposer,
    VerificationResult,
)
from plagiarism_engine.stage2_candidate_verification.idf_weighter import (
    StaticIDFWeighter,
)
from plagiarism_engine.stage3_local_alignment.orchestrator import (
    AlignmentOrchestrator,
    DocumentSlice,
    Stage3Result,
)
from plagiarism_engine.stage6_ml_fusion import (
    PlagiarismVerdict,
    StrictnessLevel,
    VerdictGenerator,
)

__all__ = [
    "IngestedDocument",
    "PlagiarismCorpus",
    "PlagiarismPipeline",
    "derive_document_id",
]


def derive_document_id(raw_text: str) -> str:
    """Derive a stable, content-addressed document id from raw text.

    Uses the first 16 hex characters of the SHA-256 digest of the UTF-8
    encoded raw text, mirroring the id scheme already used by
    ``pipeline_runner.run_deterministic_pipeline``.
    """

    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string.")
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class IngestedDocument:
    """Stage 1 output for one document: normalized text, tokens, chunks, fingerprints."""

    document_id: str
    normalized: NormalizedDocument
    tokens: tuple[TokenSpan, ...]
    chunks: tuple[TextChunk, ...]
    fingerprints: tuple[KGramFingerprint, ...]


class PlagiarismCorpus:
    """Hold the Stage 1 retrieval index, chunk store, slice store, and IDF table.

    Implements the Stage 2 ``ChunkProvider`` protocol (``get_chunk``) and the
    Stage 3 ``DocumentSliceStore`` protocol (``get_token_count``,
    ``get_slice``) directly, so an instance can be injected straight into
    ``VerificationComposer`` and ``AlignmentOrchestrator``.

    ``storage_backend`` defaults to ``InMemoryStorageBackend`` but accepts any
    ``StorageBackend`` implementation (e.g. a future Redis-backed one) via
    constructor injection.
    """

    def __init__(
        self,
        *,
        storage_backend: StorageBackend | None = None,
        stage1_settings: Stage1Settings | None = None,
    ) -> None:
        resolved = stage1_settings or default_settings.stage1
        self._settings = resolved
        self._text_ingestor = TextIngestor(stage1_settings=resolved)
        self._tokenizer = UnicodeWordTokenizer(stage1_settings=resolved)
        self._chunker = SlidingWindowChunker(stage1_settings=resolved)
        self._fingerprinter = WinnowingFingerprinter(
            k=resolved.winnowing_k,
            window_size=resolved.winnowing_window_size,
            stage1_settings=resolved,
        )
        self._retriever = MinHashLSHRetriever(
            storage_backend=storage_backend or InMemoryStorageBackend(),
            stage1_settings=resolved,
        )
        self._documents: dict[str, IngestedDocument] = {}
        self._chunks_by_id: dict[tuple[str, str], TextChunk] = {}
        self._document_frequency: Counter[str] = Counter()
        self._source_document_count = 0

    @property
    def retriever(self) -> MinHashLSHRetriever:
        """Return the Stage 1 MinHash LSH retriever backing this corpus."""

        return self._retriever

    def document_ids(self) -> tuple[str, ...]:
        """Return every ingested document id (source and suspicious)."""

        return tuple(self._documents.keys())

    def ingest_document(self, document_id: str, raw_text: str) -> IngestedDocument:
        """Normalize, tokenize, chunk, and fingerprint one document.

        Stores the result so ``get_chunk``/``get_slice``/``get_token_count``
        can serve it, but does not add it to the retrieval index or the
        corpus IDF statistics. Use ``add_source_document`` for that.
        """

        normalized = self._text_ingestor.ingest(document_id, raw_text)
        tokens = self._tokenizer.tokenize(normalized.normalized_text)
        chunks = self._chunker.chunk(document_id, tokens)
        fingerprints = tuple(
            self._fingerprinter.fingerprint(document_id, tokens, granularity="document")
        )
        document = IngestedDocument(
            document_id=document_id,
            normalized=normalized,
            tokens=tokens,
            chunks=chunks,
            fingerprints=fingerprints,
        )
        self._documents[document_id] = document
        for chunk in chunks:
            self._chunks_by_id[(document_id, chunk.chunk_id)] = chunk
        return document

    def add_source_document(self, document_id: str, raw_text: str) -> IngestedDocument:
        """Ingest one source document and index its chunks for retrieval."""

        document = self.ingest_document(document_id, raw_text)
        for chunk in document.chunks:
            self._retriever.index_text_chunk(chunk)
        self._document_frequency.update({span.token for span in document.tokens})
        self._source_document_count += 1
        return document

    def build_idf_weights(self) -> dict[str, float]:
        """Build the corpus-level token -> IDF table ``StaticIDFWeighter`` expects.

        Uses the standard smoothed IDF formula ``log((1 + N) / (1 + df)) + 1``
        (always positive, deterministic), where ``N`` is the number of
        indexed source documents and ``df`` is the number of source
        documents containing the token at least once.
        """

        n = self._source_document_count
        return {
            token: math.log((1.0 + n) / (1.0 + document_frequency)) + 1.0
            for token, document_frequency in self._document_frequency.items()
        }

    # -- ChunkProvider protocol (Stage 2) ---------------------------------

    def get_chunk(self, document_id: str, chunk_id: str) -> TextChunk | None:
        """Return a stored ``TextChunk`` for ``(document_id, chunk_id)``, if any."""

        return self._chunks_by_id.get((document_id, chunk_id))

    # -- DocumentSliceStore protocol (Stage 3) ----------------------------

    def get_token_count(self, document_id: str) -> int | None:
        """Return the total token count for a previously ingested document."""

        document = self._documents.get(document_id)
        return None if document is None else len(document.tokens)

    def get_slice(
        self,
        document_id: str,
        token_start: int,
        token_end: int,
    ) -> DocumentSlice | None:
        """Return a document-global token slice for a previously ingested document."""

        document = self._documents.get(document_id)
        if document is None:
            return None
        if token_start < 0 or token_end <= token_start or token_end > len(document.tokens):
            return None
        token_values = tuple(span.token for span in document.tokens[token_start:token_end])
        return DocumentSlice(
            document_id=document_id,
            token_start=token_start,
            token_end=token_end,
            tokens=token_values,
        )


class PlagiarismPipeline:
    """Compose the real Stage 1 (retrieval) -> Stage 2 (exact tiling) ->
    Stage 3 (local alignment) -> Stage 6 (verdict fusion) path.

    This class only composes existing stage orchestrator/engine classes; it
    does not reimplement or alter any stage's detection algorithm.
    """

    def __init__(
        self,
        *,
        corpus: PlagiarismCorpus | None = None,
        storage_backend: StorageBackend | None = None,
        stage1_settings: Stage1Settings | None = None,
        stage2_settings: Stage2Settings | None = None,
        stage3_settings: Stage3Settings | None = None,
        verdict_generator: VerdictGenerator | None = None,
    ) -> None:
        self._stage1_settings = stage1_settings or default_settings.stage1
        self._stage2_settings = stage2_settings or default_settings.stage2
        self._stage3_settings = stage3_settings or default_settings.stage3
        self._corpus = corpus or PlagiarismCorpus(
            storage_backend=storage_backend,
            stage1_settings=self._stage1_settings,
        )
        self._verdict_generator = verdict_generator or VerdictGenerator()

    @property
    def corpus(self) -> PlagiarismCorpus:
        """Return the Stage 1 corpus index backing this pipeline."""

        return self._corpus

    def index_source_documents(self, source_documents: Mapping[str, str]) -> None:
        """Ingest and retrieval-index a batch of source documents."""

        if not isinstance(source_documents, Mapping):
            raise TypeError("source_documents must be a mapping of document id to text.")
        for document_id, text in source_documents.items():
            self._corpus.add_source_document(document_id, text)

    def check(
        self,
        *,
        suspicious_document_id: str,
        suspicious_text: str,
        source_documents: Mapping[str, str] | None = None,
        strictness: StrictnessLevel = StrictnessLevel.STANDARD,
    ) -> PlagiarismVerdict:
        """Run the real Stage 1-3 pipeline for one suspicious document.

        Args:
            suspicious_document_id: Stable identifier for the suspicious doc.
            suspicious_text: Raw suspicious document text.
            source_documents: Optional additional source documents to index
                before checking (mapping of document id to raw text). Source
                documents indexed by an earlier call are retained.
            strictness: Stage 6 threshold-calibration operating point.

        Returns:
            The real ``PlagiarismVerdict`` built from Stage 1/2/3 evidence.
            Only stage1_/stage2_/stage3_ features are ever populated; stage4_
            and stage5_ keys are never emitted by this path.

        Raises:
            ValueError: If no source documents have been indexed.
        """

        if source_documents:
            self.index_source_documents(source_documents)
        if not self._corpus.document_ids():
            raise ValueError("no source documents have been indexed.")

        suspicious_document = self._corpus.ingest_document(
            suspicious_document_id,
            suspicious_text,
        )
        stage1_candidates = self._retrieve_candidates(suspicious_document)

        composer = VerificationComposer(
            chunk_provider=self._corpus,
            idf_weighter=StaticIDFWeighter(
                self._corpus.build_idf_weights(),
                stage2_settings=self._stage2_settings,
            ),
            stage2_settings=self._stage2_settings,
        )
        verification_results = composer.verify(stage1_candidates)

        if not verification_results:
            return self._verdict_generator.generate(
                document_id=suspicious_document_id,
                source_document_id=None,
                strictness=strictness,
            )

        orchestrator = AlignmentOrchestrator(
            slice_store=self._corpus,
            stage3_settings=self._stage3_settings,
        )
        stage3_results = orchestrator.run(verification_results)
        stage3_by_pair = {
            (result.suspicious_document_id, result.source_document_id): result
            for result in stage3_results
        }

        best_verification = self._select_best_pair(verification_results, stage3_by_pair)
        best_source_id = best_verification.source_document_id
        best_stage3 = stage3_by_pair[(suspicious_document_id, best_source_id)]
        best_stage1_candidates = tuple(
            candidate
            for candidate in stage1_candidates
            if candidate.source_document_id == best_source_id
        )

        return self._verdict_generator.generate(
            stage1_results=best_stage1_candidates,
            stage2_results=(best_verification,),
            stage3_results=(best_stage3,),
            document_id=suspicious_document_id,
            source_document_id=best_source_id,
            strictness=strictness,
        )

    def _retrieve_candidates(
        self,
        suspicious_document: IngestedDocument,
    ) -> tuple[Stage1Candidate, ...]:
        """Query Stage 1 retrieval for every suspicious chunk and pair the hits."""

        retriever = self._corpus.retriever
        limit = self._stage1_settings.retrieval_limit_per_chunk
        candidates: list[Stage1Candidate] = []
        for chunk in suspicious_document.chunks:
            signature = retriever.build_signature_for_chunk(chunk)
            for hit in retriever.query(signature, limit=limit, include_self=False):
                candidates.append(
                    Stage1Candidate(
                        suspicious_document_id=suspicious_document.document_id,
                        suspicious_chunk_id=chunk.chunk_id,
                        source_document_id=hit.document_id,
                        source_chunk_id=hit.chunk_id,
                        estimated_similarity=hit.estimated_jaccard,
                        matched_bands=hit.matched_bands,
                    )
                )
        return tuple(candidates)

    @staticmethod
    def _select_best_pair(
        verification_results: Sequence[VerificationResult],
        stage3_by_pair: Mapping[tuple[str, str], Stage3Result],
    ) -> VerificationResult:
        """Pick the single source document with the strongest real evidence.

        Ranked by suspicious-side exact-match coverage, then Stage 3 max
        alignment similarity, then weighted exact-token count, with the
        source document id as a final deterministic tie-break. Restricting
        the verdict to one source avoids a mixed-source verdict assembled
        from unrelated maxima across unrelated candidate documents.
        """

        def score(result: VerificationResult) -> tuple[float, float, float, str]:
            pair_key = (result.suspicious_document_id, result.source_document_id)
            stage3 = stage3_by_pair[pair_key]
            return (
                result.features.suspicious_window_coverage,
                stage3.features.max_alignment_similarity,
                float(result.features.weighted_exact_token_count),
                result.source_document_id,
            )

        return max(verification_results, key=score)
