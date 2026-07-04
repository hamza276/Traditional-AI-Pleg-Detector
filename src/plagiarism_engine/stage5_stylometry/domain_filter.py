"""Domain-aware span filtering and stylometric window construction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import regex

from .models import StyleDomain, StyleSpan, StyleWindow, StylometryConfig
from .protocols import StyleDomainClassifier


@dataclass(frozen=True, slots=True)
class _TokenOffset:
    token_index: int
    char_start: int
    char_end: int


class StyleDomainFilter:
    """Build stylometry-safe analysis windows from compatible style domains."""

    _YEAR_PATTERN = regex.compile(r"\b(?:18|19|20)\d{2}[a-z]?\b", regex.VERSION1)
    _MATH_PATTERN = regex.compile(r"[=+\-*/^<>∑∫√≈≤≥≠]|\\(?:frac|sum|int|sqrt|alpha|beta)", regex.VERSION1)
    _CODE_PATTERN = regex.compile(
        r"\b(?:def|class|import|from|return|function|var|let|const|public|private|static|void|int|string|if|else|for|while)\b|[{};]",
        regex.VERSION1 | regex.IGNORECASE,
    )
    _BIBLIO_HEADING_PATTERN = regex.compile(
        r"^\s*(?:references|bibliography|works\s+cited|literature\s+cited)\s*:?\s*$",
        regex.VERSION1 | regex.IGNORECASE,
    )
    _CITATION_PATTERN = regex.compile(
        r"\([A-Z][\p{L}'-]+(?:\s+(?:and|&)\s+[A-Z][\p{L}'-]+|\s+et\s+al\.)?,?\s+(?:18|19|20)\d{2}[a-z]?\)|\[(?:\d+|[A-Z][A-Za-z]+(?:,\s*(?:18|19|20)\d{2})?)\]",
        regex.VERSION1,
    )

    def __init__(
        self,
        *,
        config: StylometryConfig,
        domain_classifier: StyleDomainClassifier | None = None,
    ) -> None:
        """Create a domain filter.

        Args:
            config: Stage 5 configuration controlling included/excluded domains.
            domain_classifier: Optional external classifier. When omitted, a
                deterministic rule-based classifier is used.
        """

        if not isinstance(config, StylometryConfig):
            raise TypeError("config must be a StylometryConfig.")
        if domain_classifier is not None and not isinstance(
            domain_classifier,
            StyleDomainClassifier,
        ):
            raise TypeError("domain_classifier must implement StyleDomainClassifier.")
        self._config = config
        self._domain_classifier = domain_classifier

    @property
    def config(self) -> StylometryConfig:
        """Return immutable stylometry configuration."""

        return self._config

    def classify_document_spans(
        self,
        *,
        document_id: str,
        text: str,
        tokens: Sequence[str],
        metadata: Mapping[str, str | int | float | bool],
    ) -> tuple[StyleSpan, ...]:
        """Classify document spans into stylometric domains."""

        self._validate_document_input(document_id, text, tokens, metadata)
        if not tokens:
            return ()

        if self._domain_classifier is not None:
            spans = tuple(
                self._domain_classifier.classify_spans(
                    document_id=document_id,
                    text=text,
                    tokens=tokens,
                    metadata=metadata,
                )
            )
            self._validate_spans(document_id=document_id, token_count=len(tokens), spans=spans)
            return self._merge_adjacent_spans(spans)

        token_offsets = self._compute_token_offsets(text, tokens)
        token_domains = [StyleDomain.PROSE] * len(tokens)
        token_reasons = ["default_prose"] * len(tokens)

        bibliography_mode = False
        for line_start, line_end, line_text in self._iter_lines(text):
            token_indexes = self._tokens_for_char_range(token_offsets, line_start, line_end)
            if not token_indexes:
                continue
            domain, reason = self._classify_line(line_text, bibliography_mode)
            if reason == "bibliography_heading":
                bibliography_mode = True
                domain = StyleDomain.BIBLIOGRAPHY
            elif bibliography_mode:
                domain = StyleDomain.BIBLIOGRAPHY
                reason = "bibliography_section"
            for token_index in token_indexes:
                token_domains[token_index] = domain
                token_reasons[token_index] = reason

        return self._merge_token_domains(
            document_id=document_id,
            token_offsets=token_offsets,
            domains=token_domains,
            reasons=token_reasons,
        )

    def build_style_windows(
        self,
        *,
        document_id: str,
        text: str,
        tokens: Sequence[str],
        spans: Sequence[StyleSpan],
        language: str | None = None,
    ) -> tuple[StyleWindow, ...]:
        """Build fixed-size sliding stylometry windows from included domains."""

        self._validate_document_input(document_id, text, tokens, {})
        if language is not None and (not isinstance(language, str) or not language.strip()):
            raise ValueError("language must be a non-empty string or None.")
        if not isinstance(spans, Sequence):
            raise TypeError("spans must be a sequence.")
        self._validate_spans(document_id=document_id, token_count=len(tokens), spans=spans)
        if not tokens:
            return ()

        token_offsets = self._compute_token_offsets(text, tokens)
        windows: list[StyleWindow] = []
        for span in sorted(spans, key=lambda item: (item.token_start, item.token_end)):
            if not self.should_include_span(span=span):
                continue
            span_len = span.token_end - span.token_start
            if span_len < self._config.min_window_tokens:
                continue
            for local_start, local_end in self._window_ranges(span.token_start, span.token_end):
                window_offsets = token_offsets[local_start:local_end]
                if not window_offsets:
                    continue
                char_start = window_offsets[0].char_start
                char_end = window_offsets[-1].char_end
                window_text = text[char_start:char_end] if text else " ".join(
                    tokens[local_start:local_end]
                )
                windows.append(
                    StyleWindow(
                        window_id=f"{document_id}:style_window:{len(windows):08d}",
                        document_id=document_id,
                        token_start=local_start,
                        token_end=local_end,
                        char_start=char_start,
                        char_end=char_end,
                        tokens=tuple(tokens[local_start:local_end]),
                        text=window_text,
                        domain=span.domain,
                        language=language,
                        metadata={
                            "source_span_start": span.token_start,
                            "source_span_end": span.token_end,
                            "source_span_reason": span.reason or "",
                            "source_span_confidence": span.confidence,
                        },
                    )
                )
        return tuple(windows)

    def should_include_span(self, *, span: StyleSpan) -> bool:
        """Return whether a domain span contributes to authorial fingerprinting."""

        if not isinstance(span, StyleSpan):
            raise TypeError("span must be a StyleSpan.")
        return (
            span.domain in self._config.include_domains
            and span.domain not in self._config.exclude_domains
        )

    def excluded_token_count(self, *, spans: Sequence[StyleSpan]) -> int:
        """Return number of tokens excluded from stylometric analysis."""

        if not isinstance(spans, Sequence):
            raise TypeError("spans must be a sequence.")
        excluded = 0
        for span in spans:
            if not isinstance(span, StyleSpan):
                raise TypeError("spans must contain only StyleSpan objects.")
            if not self.should_include_span(span=span):
                excluded += span.token_end - span.token_start
        return excluded

    def _classify_line(
        self,
        line_text: str,
        bibliography_mode: bool,
    ) -> tuple[StyleDomain, str]:
        stripped = line_text.strip()
        if not stripped:
            return StyleDomain.METADATA, "blank_or_spacing"
        if self._BIBLIO_HEADING_PATTERN.match(stripped):
            return StyleDomain.BIBLIOGRAPHY, "bibliography_heading"
        if bibliography_mode:
            return StyleDomain.BIBLIOGRAPHY, "bibliography_section"
        if stripped.startswith((">", "“", '"', "'")) and len(stripped.split()) >= 3:
            return StyleDomain.QUOTE, "quote_marker"
        if stripped.count("|") >= 2 or "\t" in line_text:
            return StyleDomain.TABLE, "table_delimiter"
        if self._looks_like_code(line_text):
            return StyleDomain.CODE, "code_syntax"
        if self._looks_like_equation(stripped):
            return StyleDomain.EQUATION, "equation_syntax"
        if self._looks_like_citation(stripped):
            return StyleDomain.CITATION, "citation_pattern"
        return StyleDomain.PROSE, "default_prose"

    def _looks_like_code(self, line_text: str) -> bool:
        stripped = line_text.strip()
        if line_text.startswith(("    ", "\t")) and self._CODE_PATTERN.search(stripped):
            return True
        if self._CODE_PATTERN.search(stripped):
            symbol_count = sum(stripped.count(symbol) for symbol in "{}[]();=<>")
            return symbol_count >= 2 or stripped.endswith((";", "{", "}"))
        return False

    def _looks_like_equation(self, stripped: str) -> bool:
        if len(stripped.split()) > 20:
            return False
        symbol_hits = len(self._MATH_PATTERN.findall(stripped))
        alpha_hits = sum(ch.isalpha() for ch in stripped)
        return symbol_hits >= 2 and symbol_hits >= max(2, alpha_hits // 8)

    def _looks_like_citation(self, stripped: str) -> bool:
        if self._CITATION_PATTERN.search(stripped):
            return True
        year_hits = len(self._YEAR_PATTERN.findall(stripped))
        punctuation_hits = sum(stripped.count(symbol) for symbol in ".,:;()[]")
        return year_hits >= 1 and punctuation_hits >= 3 and len(stripped.split()) <= 32

    def _window_ranges(self, start: int, end: int) -> tuple[tuple[int, int], ...]:
        ranges: list[tuple[int, int]] = []
        cursor = start
        while cursor < end:
            window_end = min(cursor + self._config.target_window_tokens, end)
            if window_end - cursor >= self._config.min_window_tokens:
                ranges.append((cursor, window_end))
            if window_end == end:
                break
            cursor += self._config.window_stride_tokens
        return tuple(ranges)

    @staticmethod
    def _iter_lines(text: str) -> tuple[tuple[int, int, str], ...]:
        if not text:
            return ()
        lines: list[tuple[int, int, str]] = []
        cursor = 0
        for line in text.splitlines(keepends=True):
            start = cursor
            end = cursor + len(line)
            lines.append((start, end, line))
            cursor = end
        if cursor < len(text):
            lines.append((cursor, len(text), text[cursor:]))
        return tuple(lines)

    @staticmethod
    def _tokens_for_char_range(
        token_offsets: Sequence[_TokenOffset],
        char_start: int,
        char_end: int,
    ) -> tuple[int, ...]:
        indexes: list[int] = []
        for offset in token_offsets:
            if offset.char_end <= char_start:
                continue
            if offset.char_start >= char_end:
                break
            indexes.append(offset.token_index)
        return tuple(indexes)

    @staticmethod
    def _compute_token_offsets(text: str, tokens: Sequence[str]) -> tuple[_TokenOffset, ...]:
        if not tokens:
            return ()
        offsets: list[_TokenOffset] = []
        cursor = 0
        lower_text = text.casefold()
        for index, token in enumerate(tokens):
            token_text = str(token)
            if text:
                found = lower_text.find(token_text.casefold(), cursor)
            else:
                found = -1
            if found >= 0:
                start = found
                end = found + len(token_text)
                cursor = end
            else:
                start = cursor
                end = start + len(token_text)
                cursor = min(len(text), end + 1) if text else end + 1
                if text:
                    start = min(start, len(text))
                    end = min(max(start + 1, end), len(text))
            offsets.append(_TokenOffset(token_index=index, char_start=start, char_end=end))
        return tuple(offsets)

    @staticmethod
    def _merge_token_domains(
        *,
        document_id: str,
        token_offsets: Sequence[_TokenOffset],
        domains: Sequence[StyleDomain],
        reasons: Sequence[str],
    ) -> tuple[StyleSpan, ...]:
        spans: list[StyleSpan] = []
        if not token_offsets:
            return ()

        start = 0
        current_domain = domains[0]
        current_reason = reasons[0]
        for index in range(1, len(token_offsets)):
            if domains[index] == current_domain and reasons[index] == current_reason:
                continue
            spans.append(
                StyleSpan(
                    document_id=document_id,
                    token_start=start,
                    token_end=index,
                    char_start=token_offsets[start].char_start,
                    char_end=token_offsets[index - 1].char_end,
                    domain=current_domain,
                    confidence=0.95 if current_domain != StyleDomain.PROSE else 0.80,
                    reason=current_reason,
                )
            )
            start = index
            current_domain = domains[index]
            current_reason = reasons[index]

        spans.append(
            StyleSpan(
                document_id=document_id,
                token_start=start,
                token_end=len(token_offsets),
                char_start=token_offsets[start].char_start,
                char_end=token_offsets[-1].char_end,
                domain=current_domain,
                confidence=0.95 if current_domain != StyleDomain.PROSE else 0.80,
                reason=current_reason,
            )
        )
        return tuple(spans)

    @staticmethod
    def _merge_adjacent_spans(spans: Sequence[StyleSpan]) -> tuple[StyleSpan, ...]:
        ordered = sorted(spans, key=lambda item: (item.token_start, item.token_end))
        merged: list[StyleSpan] = []
        for span in ordered:
            if (
                merged
                and merged[-1].token_end == span.token_start
                and merged[-1].char_end <= span.char_start
                and merged[-1].domain == span.domain
                and merged[-1].reason == span.reason
            ):
                previous = merged[-1]
                confidence = min(previous.confidence, span.confidence)
                merged[-1] = StyleSpan(
                    document_id=previous.document_id,
                    token_start=previous.token_start,
                    token_end=span.token_end,
                    char_start=previous.char_start,
                    char_end=span.char_end,
                    domain=previous.domain,
                    confidence=confidence,
                    reason=previous.reason,
                    metadata=previous.metadata,
                )
            else:
                merged.append(span)
        return tuple(merged)

    @staticmethod
    def _validate_document_input(
        document_id: str,
        text: str,
        tokens: Sequence[str],
        metadata: Mapping[str, str | int | float | bool],
    ) -> None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not isinstance(tokens, Sequence):
            raise TypeError("tokens must be a sequence.")
        if any(not isinstance(token, str) or token == "" for token in tokens):
            raise ValueError("tokens must contain only non-empty strings.")
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping.")
        for value in metadata.values():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("metadata float values must be finite.")

    @staticmethod
    def _validate_spans(
        *,
        document_id: str,
        token_count: int,
        spans: Sequence[StyleSpan],
    ) -> None:
        previous_end = 0
        for span in sorted(spans, key=lambda item: (item.token_start, item.token_end)):
            if not isinstance(span, StyleSpan):
                raise TypeError("spans must contain only StyleSpan objects.")
            if span.document_id != document_id:
                raise ValueError("span document_id must match document_id.")
            if span.token_end > token_count:
                raise ValueError("span token_end exceeds token count.")
            if span.token_start < previous_end:
                raise ValueError("spans must not overlap in token coordinates.")
            previous_end = span.token_end
