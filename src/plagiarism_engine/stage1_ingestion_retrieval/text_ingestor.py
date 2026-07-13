"""Deterministic text ingestion for Stage 1 retrieval.

This module is intentionally small and strict. Stage 1 depends on identical
raw text producing identical normalized output across deployments, so the
normalization form and homoglyph policy are injected and versioned.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from types import MappingProxyType
from typing import Mapping
import unicodedata

from plagiarism_engine.settings import Stage1Settings, default_settings


@dataclass(frozen=True, slots=True)
class NormalizedDocument:
    """Canonical representation emitted by Stage 1 ingestion.

    Attributes:
        document_id: Stable external or internal document identifier.
        raw_text_sha256: SHA-256 hex digest of the original raw text.
        normalized_text: Text after NFKC normalization and homoglyph
            canonicalization.
        normalization_version: Version of the normalization and homoglyph
            policy used to produce this output.
        substitutions: Audit trail of homoglyph replacements as
            ``(offset, original, canonical)`` tuples. Offsets are character
            offsets in the intermediate NFKC-normalized string.
    """

    document_id: str
    raw_text_sha256: str
    normalized_text: str
    normalization_version: str
    substitutions: tuple[tuple[int, str, str], ...]


class TextIngestor:
    """Normalize and canonicalize raw document text.

    The ingestor performs two deterministic transformations:

    1. Unicode NFKC normalization through :func:`unicodedata.normalize`.
    2. Homoglyph-to-canonical replacement using an injected frozen mapping.

    This class does not tokenize, chunk, or fingerprint text. Those operations
    belong to later Stage 1 components.
    """

    REQUIRED_NORMALIZATION_FORM = "NFKC"

    def __init__(
        self,
        homoglyph_map: Mapping[str, str] | None = None,
        normalization_form: str = REQUIRED_NORMALIZATION_FORM,
        normalization_version: str | None = None,
        *,
        stage1_settings: Stage1Settings | None = None,
    ) -> None:
        """Create a text ingestor.

        Args:
            homoglyph_map: Mapping from confusable Unicode characters to
                canonical replacement strings. The mapping is copied on input
                so later caller mutations cannot affect deterministic behavior.
            normalization_form: Unicode normalization form. Stage 1 requires
                ``NFKC``.
            normalization_version: Persisted policy version for auditability.
                Defaults to ``stage1_settings.normalization_version`` when
                omitted.
            stage1_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 1 group.

        Raises:
            TypeError: If the mapping or version values are not strings.
            ValueError: If the normalization form or mapping entries are
                invalid.
        """

        resolved_settings = stage1_settings or default_settings.stage1
        if normalization_version is None:
            normalization_version = resolved_settings.normalization_version

        if normalization_form != self.REQUIRED_NORMALIZATION_FORM:
            raise ValueError(
                "Stage 1 ingestion requires NFKC normalization; "
                f"received {normalization_form!r}."
            )
        if not isinstance(normalization_version, str):
            raise TypeError("normalization_version must be a string.")
        if not normalization_version.strip():
            raise ValueError("normalization_version must not be empty.")

        source_map = homoglyph_map or {}
        if not isinstance(source_map, Mapping):
            raise TypeError("homoglyph_map must be a mapping.")

        canonical_map: dict[str, str] = {}
        for original, canonical in source_map.items():
            if not isinstance(original, str) or not isinstance(canonical, str):
                raise TypeError("homoglyph_map keys and values must be strings.")
            if original == "":
                raise ValueError("homoglyph_map keys must not be empty.")
            if canonical == "":
                raise ValueError("homoglyph_map values must not be empty.")
            canonical_map[original] = canonical

        self._homoglyph_map: Mapping[str, str] = MappingProxyType(canonical_map)
        self._normalization_form = normalization_form
        self._normalization_version = normalization_version

    @property
    def normalization_version(self) -> str:
        """Return the immutable normalization policy version."""

        return self._normalization_version

    @property
    def homoglyph_map(self) -> Mapping[str, str]:
        """Return a read-only view of the canonical homoglyph mapping."""

        return self._homoglyph_map

    def ingest(self, document_id: str, raw_text: str) -> NormalizedDocument:
        """Normalize and canonicalize a raw document.

        Args:
            document_id: Stable non-empty document identifier.
            raw_text: Original extracted text.

        Returns:
            A :class:`NormalizedDocument` ready for tokenization, chunking,
            MinHash retrieval, and Winnowing.

        Raises:
            TypeError: If ``document_id`` or ``raw_text`` is not a string.
            ValueError: If ``document_id`` is empty.
        """

        self._validate_document_id(document_id)
        if not isinstance(raw_text, str):
            raise TypeError("raw_text must be a string.")

        raw_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        normalized = unicodedata.normalize(self._normalization_form, raw_text)

        if not self._homoglyph_map:
            return NormalizedDocument(
                document_id=document_id,
                raw_text_sha256=raw_hash,
                normalized_text=normalized,
                normalization_version=self._normalization_version,
                substitutions=(),
            )

        output_parts: list[str] = []
        substitutions: list[tuple[int, str, str]] = []

        for offset, character in enumerate(normalized):
            canonical = self._homoglyph_map.get(character)
            if canonical is None:
                output_parts.append(character)
                continue

            output_parts.append(canonical)
            if canonical != character:
                substitutions.append((offset, character, canonical))

        return NormalizedDocument(
            document_id=document_id,
            raw_text_sha256=raw_hash,
            normalized_text="".join(output_parts),
            normalization_version=self._normalization_version,
            substitutions=tuple(substitutions),
        )

    @staticmethod
    def _validate_document_id(document_id: str) -> None:
        if not isinstance(document_id, str):
            raise TypeError("document_id must be a string.")
        if not document_id.strip():
            raise ValueError("document_id must not be empty.")
