"""AI-generated text detection: additive scaffolding, no GPU, no training data.

This package adds a "was this text machine-generated" signal track alongside
the existing plagiarism-detection pipeline. It does NOT change any Stage 1-5
plagiarism detection algorithm.

Every model here lazy-loads (importing/constructing an adapter touches no
network and loads no weights; only the first real ``score()`` call does)
and has a deterministic, offline mock fallback selected by default via
``AiTextSettings``. Real backends (``perplexity_backend="causal_lm"``,
``zero_shot_backend="cross_perplexity"``) are optional and never used in
the default/test configuration.

``AiTextResult.ai_probability`` is produced by an explicitly UNTRAINED
heuristic (see :mod:`heuristic_fusion`): there is no labeled
machine-generated-text dataset and no GPU available in this phase, so
nothing here has been fit or validated against real data. Treat it as
illustrative plumbing pending real training and evaluation, never as an
accuracy claim.
"""

from __future__ import annotations

from .models import AiTextResult, FeatureContribution, PerplexityFeatures, ZeroShotScore
from .orchestrator import AiTextOrchestrator
from .perplexity_scorer import (
    CausalLMPerplexityScorer,
    MockPerplexityScorer,
    PerplexityScorer,
)
from .zero_shot_detector import (
    BinocularsZeroShotDetector,
    MockZeroShotDetector,
    ZeroShotDetector,
)

__all__ = [
    "AiTextOrchestrator",
    "AiTextResult",
    "BinocularsZeroShotDetector",
    "CausalLMPerplexityScorer",
    "FeatureContribution",
    "MockPerplexityScorer",
    "MockZeroShotDetector",
    "PerplexityFeatures",
    "PerplexityScorer",
    "ZeroShotDetector",
    "ZeroShotScore",
]
