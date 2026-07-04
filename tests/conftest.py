"""Shared pytest fixtures for deterministic contract tests."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import tempfile

import pytest

from plagiarism_engine.stage4_semantic_search.segmentation import TextScope


_PYTEST_TEMP_ROOT = Path(__file__).resolve().parents[1] / ".pytest_tmp"
_PYTEST_TEMP_ROOT.mkdir(exist_ok=True)
os.environ["TMP"] = str(_PYTEST_TEMP_ROOT)
os.environ["TEMP"] = str(_PYTEST_TEMP_ROOT)
os.environ["TMPDIR"] = str(_PYTEST_TEMP_ROOT)
tempfile.tempdir = str(_PYTEST_TEMP_ROOT)


@pytest.fixture
def sample_document_ids() -> tuple[str, str]:
    """Return stable suspicious/source document ids."""

    return "suspicious-doc", "source-doc"


@pytest.fixture
def sample_tokens() -> tuple[str, ...]:
    """Return a tiny deterministic token stream used across stage tests."""

    return ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")


@pytest.fixture
def tiny_text_scope_factory() -> Callable[..., TextScope]:
    """Build small Stage 4 text scopes with document-global coordinates."""

    def build_scope(
        *,
        document_id: str,
        scope_id: str,
        text: str,
        tokens: tuple[str, ...],
        token_start: int = 0,
        char_start: int = 0,
        language_code: str | None = "en",
    ) -> TextScope:
        starts, ends = _token_offsets(text=text, tokens=tokens, char_start=char_start)
        return TextScope(
            document_id=document_id,
            scope_id=scope_id,
            text=text,
            tokens=tokens,
            token_start=token_start,
            token_end=token_start + len(tokens),
            char_start=char_start,
            char_end=char_start + len(text),
            token_char_starts=starts,
            token_char_ends=ends,
            language_code=language_code,
        )

    return build_scope


def _token_offsets(
    *,
    text: str,
    tokens: tuple[str, ...],
    char_start: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    starts: list[int] = []
    ends: list[int] = []
    cursor = 0
    lower_text = text.casefold()
    for token in tokens:
        found = lower_text.find(token.casefold(), cursor)
        if found < 0:
            raise ValueError(f"token {token!r} is not present after offset {cursor}.")
        starts.append(char_start + found)
        end = found + len(token)
        ends.append(char_start + end)
        cursor = end
    return tuple(starts), tuple(ends)
