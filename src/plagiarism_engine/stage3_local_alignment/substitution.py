"""Token substitution scoring for Stage 3 local alignment."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping

from plagiarism_engine.settings import Stage3Settings, default_settings


@dataclass(frozen=True, slots=True)
class SubstitutionDecision:
    """Detailed token-pair scoring decision."""

    left_token: str
    right_token: str
    score: float
    is_exact_match: bool
    is_soft_match: bool
    subword_jaccard: float | None


class SubstitutionMatrix:
    """Deterministic token substitution scoring table.

    Explicit matrix scores take precedence over all fallback behavior. Exact
    token equality receives ``exact_match_score``. If tokens differ and
    ``allow_subword_similarity`` is enabled, a combined character 3-gram and
    4-gram Jaccard comparison can emit a positive soft-match score.
    """

    def __init__(
        self,
        scores: Mapping[tuple[str, str], float] | None = None,
        *,
        exact_match_score: float | None = None,
        mismatch_penalty: float | None = None,
        allow_subword_similarity: bool | None = None,
        subword_ngram_sizes: Iterable[int] = (3, 4),
        subword_jaccard_threshold: float | None = None,
        soft_match_score: float | None = None,
        symmetric: bool | None = None,
        casefold_subword: bool | None = None,
        decision_cache_max_size: int | None = None,
        stage3_settings: Stage3Settings | None = None,
    ) -> None:
        """Create a substitution matrix.

        Args:
            scores: Optional explicit ``(left_token, right_token)`` scores.
            exact_match_score: Score returned for exact token equality.
            mismatch_penalty: Score returned for non-matching tokens with no
                explicit or subword fallback match.
            allow_subword_similarity: Enables the character n-gram Jaccard
                fallback for mismatching tokens.
            subword_ngram_sizes: Character n-gram sizes to union; defaults to
                3-grams and 4-grams as required by the Stage 3 design.
            subword_jaccard_threshold: Minimum Jaccard needed to emit a soft
                substitution score.
            soft_match_score: Maximum scale used for fallback soft matches.
            symmetric: If true, explicit scores are looked up bidirectionally.
            casefold_subword: If true, Unicode casefold before subword n-grams.
            decision_cache_max_size: Bounds a per-instance least-recently-used
                cache of ``decision()`` results keyed by
                ``(left_token, right_token)``. ``decision()`` is a pure
                function of its arguments for a given instance (this
                instance's own configuration never changes after
                construction), so caching never changes its output -- it
                only avoids repeating the subword n-gram Jaccard computation
                for token pairs the alignment DP revisits, which real text
                does heavily via repeated common words.
            stage3_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 3 group. Every argument above (except ``scores`` and
                ``subword_ngram_sizes``) defaults to the matching attribute on
                this settings group when omitted.
        """

        resolved_settings = stage3_settings or default_settings.stage3
        if exact_match_score is None:
            exact_match_score = resolved_settings.exact_match_score
        if mismatch_penalty is None:
            mismatch_penalty = resolved_settings.mismatch_penalty
        if allow_subword_similarity is None:
            allow_subword_similarity = resolved_settings.allow_subword_similarity
        if subword_jaccard_threshold is None:
            subword_jaccard_threshold = resolved_settings.subword_jaccard_threshold
        if soft_match_score is None:
            soft_match_score = resolved_settings.soft_match_score
        if symmetric is None:
            symmetric = resolved_settings.symmetric
        if casefold_subword is None:
            casefold_subword = resolved_settings.casefold_subword
        if decision_cache_max_size is None:
            decision_cache_max_size = resolved_settings.decision_cache_max_size

        numeric_values = {
            "exact_match_score": exact_match_score,
            "mismatch_penalty": mismatch_penalty,
            "subword_jaccard_threshold": subword_jaccard_threshold,
            "soft_match_score": soft_match_score,
        }
        for name, value in numeric_values.items():
            if not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        if exact_match_score <= 0.0:
            raise ValueError("exact_match_score must be positive.")
        if not 0.0 <= subword_jaccard_threshold <= 1.0:
            raise ValueError("subword_jaccard_threshold must be in [0.0, 1.0].")
        if soft_match_score < 0.0:
            raise ValueError("soft_match_score must be non-negative.")
        if not isinstance(allow_subword_similarity, bool):
            raise TypeError("allow_subword_similarity must be a boolean.")
        if not isinstance(symmetric, bool):
            raise TypeError("symmetric must be a boolean.")
        if not isinstance(casefold_subword, bool):
            raise TypeError("casefold_subword must be a boolean.")
        if not isinstance(decision_cache_max_size, int):
            raise TypeError("decision_cache_max_size must be an integer.")
        if decision_cache_max_size <= 0:
            raise ValueError("decision_cache_max_size must be greater than zero.")

        ngram_sizes = tuple(subword_ngram_sizes)
        if not ngram_sizes:
            raise ValueError("subword_ngram_sizes must not be empty.")
        if any(not isinstance(size, int) or size <= 0 for size in ngram_sizes):
            raise ValueError("subword_ngram_sizes must contain positive integers.")

        explicit_scores: dict[tuple[str, str], float] = {}
        if scores is not None:
            if not isinstance(scores, Mapping):
                raise TypeError("scores must be a mapping if provided.")
            for key, value in scores.items():
                if (
                    not isinstance(key, tuple)
                    or len(key) != 2
                    or not isinstance(key[0], str)
                    or not isinstance(key[1], str)
                    or key[0] == ""
                    or key[1] == ""
                ):
                    raise ValueError(
                        "score keys must be non-empty token pairs of type tuple[str, str]."
                    )
                if not isinstance(value, (int, float)):
                    raise TypeError("score values must be numeric.")
                score = float(value)
                if not math.isfinite(score):
                    raise ValueError("score values must be finite.")
                explicit_scores[(key[0], key[1])] = score

        self._scores: Mapping[tuple[str, str], float] = MappingProxyType(explicit_scores)
        self._exact_match_score = float(exact_match_score)
        self._mismatch_penalty = float(mismatch_penalty)
        self._allow_subword_similarity = allow_subword_similarity
        self._subword_ngram_sizes = tuple(sorted(set(ngram_sizes)))
        self._subword_jaccard_threshold = float(subword_jaccard_threshold)
        self._soft_match_score = float(soft_match_score)
        self._symmetric = symmetric
        self._casefold_subword = casefold_subword
        self._decision_cache_max_size = decision_cache_max_size
        self._decision_cache: OrderedDict[tuple[str, str], SubstitutionDecision] = OrderedDict()

    @property
    def max_match_score(self) -> float:
        """Return the maximum intended score for an exact token match."""

        return self._exact_match_score

    @property
    def mismatch_penalty(self) -> float:
        """Return the configured rigid mismatch penalty."""

        return self._mismatch_penalty

    def score(self, left_token: str, right_token: str) -> float:
        """Return the substitution score for a token pair."""

        return self.decision(left_token, right_token).score

    def decision(self, left_token: str, right_token: str) -> SubstitutionDecision:
        """Return a detailed deterministic scoring decision for a token pair.

        Results are memoized per instance in a bounded least-recently-used
        cache keyed by ``(left_token, right_token)``: this instance's own
        configuration never changes after construction, so the result for a
        given token pair is always identical -- memoizing it only avoids
        repeating the subword n-gram Jaccard computation for pairs the
        alignment DP revisits, which real text does heavily via repeated
        common words.
        """

        self._validate_token(left_token, "left_token")
        self._validate_token(right_token, "right_token")

        cache_key = (left_token, right_token)
        cached = self._decision_cache.get(cache_key)
        if cached is not None:
            self._decision_cache.move_to_end(cache_key)
            return cached

        result = self._compute_decision(left_token, right_token)
        self._decision_cache[cache_key] = result
        if len(self._decision_cache) > self._decision_cache_max_size:
            self._decision_cache.popitem(last=False)
        return result

    def _compute_decision(self, left_token: str, right_token: str) -> SubstitutionDecision:
        """Compute a scoring decision for a token pair (uncached)."""

        explicit = self._lookup_explicit(left_token, right_token)
        if explicit is not None:
            return SubstitutionDecision(
                left_token=left_token,
                right_token=right_token,
                score=explicit,
                is_exact_match=left_token == right_token,
                is_soft_match=False,
                subword_jaccard=None,
            )

        if left_token == right_token:
            return SubstitutionDecision(
                left_token=left_token,
                right_token=right_token,
                score=self._exact_match_score,
                is_exact_match=True,
                is_soft_match=False,
                subword_jaccard=None,
            )

        if self._allow_subword_similarity:
            jaccard = self.subword_jaccard(left_token, right_token)
            if jaccard >= self._subword_jaccard_threshold:
                soft_score = min(
                    self._exact_match_score,
                    max(self._mismatch_penalty, self._soft_match_score * jaccard),
                )
                return SubstitutionDecision(
                    left_token=left_token,
                    right_token=right_token,
                    score=soft_score,
                    is_exact_match=False,
                    is_soft_match=soft_score > self._mismatch_penalty,
                    subword_jaccard=jaccard,
                )

        return SubstitutionDecision(
            left_token=left_token,
            right_token=right_token,
            score=self._mismatch_penalty,
            is_exact_match=False,
            is_soft_match=False,
            subword_jaccard=None,
        )

    def subword_jaccard(self, left_token: str, right_token: str) -> float:
        """Return combined character n-gram Jaccard overlap for two tokens."""

        self._validate_token(left_token, "left_token")
        self._validate_token(right_token, "right_token")
        left_grams = self._character_ngrams(left_token)
        right_grams = self._character_ngrams(right_token)
        if not left_grams and not right_grams:
            return 1.0
        if not left_grams or not right_grams:
            return 0.0
        intersection = len(left_grams.intersection(right_grams))
        union = len(left_grams.union(right_grams))
        return 0.0 if union == 0 else intersection / union

    def _lookup_explicit(self, left_token: str, right_token: str) -> float | None:
        direct = self._scores.get((left_token, right_token))
        if direct is not None:
            return direct
        if not self._symmetric:
            return None
        return self._scores.get((right_token, left_token))

    def _character_ngrams(self, token: str) -> set[str]:
        text = token.casefold() if self._casefold_subword else token
        grams: set[str] = set()
        for size in self._subword_ngram_sizes:
            if len(text) < size:
                grams.add(f"{size}:{text}")
                continue
            for start in range(0, len(text) - size + 1):
                grams.add(f"{size}:{text[start:start + size]}")
        return grams

    @staticmethod
    def _validate_token(token: str, name: str) -> None:
        if not isinstance(token, str):
            raise TypeError(f"{name} must be a string.")
        if token == "":
            raise ValueError(f"{name} must not be empty.")
