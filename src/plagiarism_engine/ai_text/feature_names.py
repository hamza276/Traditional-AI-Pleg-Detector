"""Canonical ai_text feature name constants.

Shared between :mod:`heuristic_fusion` (Part A, which produces these
feature values) and ``stage6_ml_fusion.ai_text_head`` (Part B, which
consumes them into its own separate schema) so producer and consumer never
drift out of sync on feature-name spelling. ``stage6_ml_fusion`` imports
this module; ``ai_text`` never imports anything from ``stage6_ml_fusion``.
"""

from __future__ import annotations

# Weighted by Part A's own heuristic AND (separately) by the Stage 6 ai-text
# head -- see AiTextSettings.heuristic_feature_weights and
# Stage6Settings.ai_text_ruleset_default_feature_weights respectively.
PERPLEXITY_ZSCORE = "ai_text_perplexity_zscore"
BURSTINESS_SIGNAL = "ai_text_burstiness_signal"
BINOCULARS_SIGNAL = "ai_text_binoculars_signal"
STYLOMETRY_SIGNAL = "ai_text_stylometry_signal"
HEURISTIC_PROBABILITY = "ai_text_heuristic_probability"
CONFIDENCE = "ai_text_confidence"

# Diagnostic-only: exposed for transparency/explanation but not weighted by
# either fusion layer by default (absent from both default weight maps).
DOCUMENT_PERPLEXITY = "ai_text_document_perplexity"
MEAN_LOG_PROB = "ai_text_mean_log_prob"
RAW_BURSTINESS = "ai_text_raw_burstiness"
RAW_BINOCULARS_SCORE = "ai_text_raw_binoculars_score"
TOKEN_COUNT = "ai_text_token_count"
