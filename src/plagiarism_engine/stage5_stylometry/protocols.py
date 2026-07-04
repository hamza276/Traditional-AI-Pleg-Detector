"""Injection protocols for Stage 5 stylometry."""

from __future__ import annotations

from typing import Mapping, Protocol, Sequence, runtime_checkable

from .models import AuthorStyleProfile, StyleDomain, StyleSpan, StyleWindow


@runtime_checkable
class AuthorProfileStore(Protocol):
    """Read boundary for historical author style profiles."""

    def get_author_profile(
        self,
        *,
        author_id: str,
        domain: StyleDomain,
        language: str | None = None,
    ) -> AuthorStyleProfile | None:
        """Return the best available historical style profile for an author."""

    def list_author_profiles(self, *, author_id: str) -> Sequence[AuthorStyleProfile]:
        """Return all profiles available for an author."""


@runtime_checkable
class DocumentStyleScopeProvider(Protocol):
    """Provides normalized text and token scopes for Stage 5."""

    def get_document_tokens(self, *, document_id: str) -> tuple[str, ...]:
        """Return the normalized token stream for a document."""

    def get_document_text(self, *, document_id: str) -> str:
        """Return normalized document text."""

    def get_document_metadata(
        self,
        *,
        document_id: str,
    ) -> Mapping[str, str | int | float | bool]:
        """Return immutable document metadata."""


@runtime_checkable
class StyleDomainClassifier(Protocol):
    """Classifies document spans into stylometric domains."""

    def classify_spans(
        self,
        *,
        document_id: str,
        text: str,
        tokens: Sequence[str],
        metadata: Mapping[str, str | int | float | bool],
    ) -> Sequence[StyleSpan]:
        """Return document-global spans annotated with ``StyleDomain`` labels."""


@runtime_checkable
class POSTagProvider(Protocol):
    """Optional POS tag provider for syntactic stylometric features."""

    def get_pos_tags(self, *, window: StyleWindow) -> tuple[str, ...] | None:
        """Return POS tags aligned one-to-one with ``window.tokens``."""
