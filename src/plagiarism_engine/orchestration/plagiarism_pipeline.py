"""Real Stage 1->2->3->4 plagiarism-detection pipeline composition.

This module wires the actual Stage 1 (ingestion, chunking, fingerprinting,
MinHash LSH retrieval), Stage 2 (RKR-GST exact tiling), Stage 3
(anchor-driven Smith-Waterman local alignment), and Stage 4 (bi-encoder
semantic search) components together and feeds their real result objects into
Stage 6's ``VerdictGenerator`` using the duck-typed shapes it already
understands.

It only composes the existing public stage orchestrator/engine classes; it
does not implement or alter any stage's detection algorithm.
``pipeline_runner.run_deterministic_pipeline`` remains a separate,
heuristic-only fixture used strictly by tests -- it is not used here.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import logging
import math
from typing import Mapping, Sequence

from plagiarism_engine.observability import observe_stage
from plagiarism_engine.observability.metrics import record_verdict
from plagiarism_engine.language_detection import (
    LangidLanguageDetector,
    LanguageDetectionSettings,
    LanguageDetector,
)
from plagiarism_engine.settings import (
    Stage1Settings,
    Stage2Settings,
    Stage3Settings,
    Stage4Settings,
    StorageSettings,
    default_settings,
)
from plagiarism_engine.stage1_ingestion_retrieval.minhash_lsh_retriever import (
    MinHashLSHRetriever,
    StorageBackend,
    build_default_storage_backend,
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
from plagiarism_engine.stage4_semantic_search.orchestrator import (
    SemanticSearchOrchestrator,
    Stage4Result,
)
from plagiarism_engine.stage4_semantic_search.segmentation import TextScope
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

LOGGER = logging.getLogger(__name__)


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
    language_code: str


class PlagiarismCorpus:
    """Hold the Stage 1 retrieval index, chunk store, slice store, and IDF table.

    Implements the Stage 2 ``ChunkProvider`` protocol (``get_chunk``) and the
    Stage 3 ``DocumentSliceStore`` protocol (``get_token_count``,
    ``get_slice``) directly, so an instance can be injected straight into
    ``VerificationComposer`` and ``AlignmentOrchestrator``.

    ``storage_backend`` defaults to the backend selected by
    ``storage_settings.retrieval_backend`` (``"memory"`` -> the runtime
    default ``InMemoryStorageBackend``; ``"redis"`` -> a lazily-constructed
    ``RedisStorageBackend``), but accepts any ``StorageBackend``
    implementation via direct constructor injection, which always wins.
    """

    def __init__(
        self,
        *,
        storage_backend: StorageBackend | None = None,
        stage1_settings: Stage1Settings | None = None,
        storage_settings: StorageSettings | None = None,
        language_detector: LanguageDetector | None = None,
        language_settings: LanguageDetectionSettings | None = None,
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
            storage_backend=storage_backend
            or build_default_storage_backend(storage_settings=storage_settings),
            stage1_settings=resolved,
        )
        self._language_detector = language_detector or LangidLanguageDetector(
            language_settings=language_settings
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

    def get_ingested_document(self, document_id: str) -> IngestedDocument | None:
        """Return a previously ingested document by id, or ``None`` if absent."""

        return self._documents.get(document_id)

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
        language = self._language_detector.detect(normalized.normalized_text)
        document = IngestedDocument(
            document_id=document_id,
            normalized=normalized,
            tokens=tokens,
            chunks=chunks,
            fingerprints=fingerprints,
            language_code=language.language_code,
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
    Stage 3 (local alignment) -> Stage 4 (semantic search) -> Stage 6
    (verdict fusion) path.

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
        stage4_settings: Stage4Settings | None = None,
        storage_settings: StorageSettings | None = None,
        semantic_orchestrator: SemanticSearchOrchestrator | None = None,
        verdict_generator: VerdictGenerator | None = None,
    ) -> None:
        self._stage1_settings = stage1_settings or default_settings.stage1
        self._stage2_settings = stage2_settings or default_settings.stage2
        self._stage3_settings = stage3_settings or default_settings.stage3
        self._stage4_settings = stage4_settings or default_settings.stage4
        self._corpus = corpus or PlagiarismCorpus(
            storage_backend=storage_backend,
            stage1_settings=self._stage1_settings,
            storage_settings=storage_settings,
        )
        self._semantic_orchestrator = semantic_orchestrator or SemanticSearchOrchestrator(
            stage4_settings=self._stage4_settings,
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
        """Run the real Stage 1-4 pipeline for one suspicious document.

        Args:
            suspicious_document_id: Stable identifier for the suspicious doc.
            suspicious_text: Raw suspicious document text.
            source_documents: Optional additional source documents to index
                before checking (mapping of document id to raw text). Source
                documents indexed by an earlier call are retained.
            strictness: Stage 6 threshold-calibration operating point.

        Returns:
            The real ``PlagiarismVerdict`` built from Stage 1/2/3 evidence,
            plus Stage 4 semantic-similarity evidence for the same source
            document (or, when Stage 1-3 found no evidence at all, for
            whichever indexed source document Stage 4 itself matches most
            strongly -- this is what lets a meaning-preserving paraphrase
            that defeats exact/near-exact matching still be caught). Only
            stage1_/stage2_/stage3_/stage4_ features are ever populated;
            stage5_ keys are never emitted by this path.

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
        with observe_stage("stage1"):
            stage1_candidates = self._retrieve_candidates(suspicious_document)

        with observe_stage("stage2"):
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
            with observe_stage("stage4"):
                stage4_result = self._best_stage4_result(suspicious_document)
            if stage4_result is not None and stage4_result.matches:
                with observe_stage("stage6"):
                    verdict = self._verdict_generator.generate(
                        stage4_results=(stage4_result,),
                        document_id=suspicious_document_id,
                        source_document_id=stage4_result.source_document_id,
                        strictness=strictness,
                    )
                return self._finalize_verdict(verdict)
            with observe_stage("stage6"):
                verdict = self._verdict_generator.generate(
                    document_id=suspicious_document_id,
                    source_document_id=None,
                    strictness=strictness,
                )
            return self._finalize_verdict(verdict)

        with observe_stage("stage3"):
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
        with observe_stage("stage4"):
            stage4_result = self._stage4_result_for_source(suspicious_document, best_source_id)

        with observe_stage("stage6"):
            verdict = self._verdict_generator.generate(
                stage1_results=best_stage1_candidates,
                stage2_results=(best_verification,),
                stage3_results=(best_stage3,),
                stage4_results=(stage4_result,) if stage4_result is not None else (),
                document_id=suspicious_document_id,
                source_document_id=best_source_id,
                strictness=strictness,
            )
        return self._finalize_verdict(verdict)

    @staticmethod
    def _finalize_verdict(verdict: PlagiarismVerdict) -> PlagiarismVerdict:
        """Record the verdict-band metric and emit a leak-safe completion log.

        Behavior-preserving: the verdict is returned unchanged. Only IDs,
        counts, and the verdict band are logged -- never suspicious or source
        text -- preserving the tested leak-safety guarantee.
        """

        band = str(verdict.label.value)
        record_verdict(band)
        LOGGER.info(
            "plagiarism check complete",
            extra={
                "event": "plagiarism_check",
                "document_id": verdict.document_id,
                "source_document_id": verdict.source_document_id,
                "verdict": band,
                "should_review": bool(verdict.should_review),
            },
        )
        return verdict

    def _document_scope(self, document: IngestedDocument, *, scope_id: str) -> TextScope:
        """Build a whole-document Stage 4 ``TextScope`` from an ingested document."""

        tokens = tuple(span.token for span in document.tokens)
        token_char_starts = tuple(span.start_offset for span in document.tokens)
        token_char_ends = tuple(span.end_offset for span in document.tokens)
        text = document.normalized.normalized_text
        return TextScope(
            document_id=document.document_id,
            scope_id=scope_id,
            text=text,
            tokens=tokens,
            token_start=0,
            token_end=len(tokens),
            char_start=0,
            char_end=len(text),
            token_char_starts=token_char_starts,
            token_char_ends=token_char_ends,
            language_code=document.language_code,
        )

    def _stage4_result_for_source(
        self,
        suspicious_document: IngestedDocument,
        source_document_id: str,
    ) -> Stage4Result | None:
        """Run Stage 4 semantic search between the suspicious and one source document.

        Returns ``None`` when either document has no tokens (nothing to
        embed), rather than a degenerate zero-segment ``Stage4Result``.
        """

        if not suspicious_document.tokens:
            return None
        source_document = self._corpus.get_ingested_document(source_document_id)
        if source_document is None or not source_document.tokens:
            return None

        suspicious_scope = self._document_scope(
            suspicious_document,
            scope_id=f"{suspicious_document.document_id}:full",
        )
        source_scope = self._document_scope(
            source_document,
            scope_id=f"{source_document_id}:full",
        )
        return self._semantic_orchestrator.search_pair(
            suspicious_scope=suspicious_scope,
            source_scope=source_scope,
        )

    def _best_stage4_result(
        self,
        suspicious_document: IngestedDocument,
    ) -> Stage4Result | None:
        """Semantically compare the suspicious document against every indexed source.

        Only used as a fallback when Stage 1-3 found zero evidence for any
        source document (their exact/near-exact matching missed it entirely,
        e.g. a heavily paraphrased rewrite) -- otherwise Stage 4 runs just
        once, for the source Stage 1-3 already selected. Bounded by
        ``max_source_documents_per_semantic_scan`` so a large corpus cannot
        turn this fallback into an unbounded per-check brute-force scan.
        """

        candidate_ids = [
            document_id
            for document_id in self._corpus.document_ids()
            if document_id != suspicious_document.document_id
        ][: self._stage4_settings.max_source_documents_per_semantic_scan]

        best: Stage4Result | None = None
        for source_document_id in candidate_ids:
            result = self._stage4_result_for_source(suspicious_document, source_document_id)
            if result is None:
                continue
            if best is None or self._stage4_rank(result) > self._stage4_rank(best):
                best = result
        return best

    @staticmethod
    def _stage4_rank(result: Stage4Result) -> tuple[float, int]:
        return (
            result.features.mean_topk_calibrated_similarity,
            result.features.calibrated_match_count,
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
