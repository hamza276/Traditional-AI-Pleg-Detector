"""Deterministic, offline, no-weights stand-in signal generation.

Shared by ``MockPerplexityScorer`` and ``MockZeroShotDetector`` so their
outputs cohere (a document that looks "AI-like" to one looks "AI-like" to
the other, since both derive from the same underlying pseudo-surprisal
values). This is NOT a real language model and has no actual language
understanding -- it exists purely so the ai_text package can run fully
offline and deterministically in tests and CI.

The proxy approximates "AI-like" text as text whose tokens are individually
stable-hashed to a per-token base surprisal, damped whenever a token repeats
within the document. Repetitive/templated text is thereby pulled toward a
low-mean, low-variance ("uniform"/predictable) region, while lexically
varied text keeps a higher mean and higher variance ("bursty") -- a crude,
fully-documented stand-in, never a trained detector, and never a real
accuracy claim.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import re

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> tuple[str, ...]:
    """Dependency-free word tokenizer used only by the deterministic mocks."""

    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    return tuple(_TOKEN_PATTERN.findall(text))


def deterministic_token_surprisals(tokens: tuple[str, ...]) -> tuple[float, ...]:
    """Return one deterministic pseudo-surprisal (> 0) value per token.

    Stable across processes/platforms (SHA-256 based, no ``hash()``/RNG).
    """

    if not tokens:
        return ()
    seen: Counter[str] = Counter()
    surprisals: list[float] = []
    for token in tokens:
        key = token.casefold()
        seen[key] += 1
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        base_surprisal = 1.0 + 7.0 * (int.from_bytes(digest[:2], "big") / 65535.0)
        # Tokens recurring within the document contribute less surprisal each
        # subsequent time, pulling repetitive/templated text toward a
        # low-mean, low-variance ("uniform") region and lexically diverse
        # text toward a higher-mean, higher-variance region.
        frequency_damping = 1.0 / math.sqrt(seen[key])
        surprisals.append(base_surprisal * frequency_damping)
    return tuple(surprisals)
