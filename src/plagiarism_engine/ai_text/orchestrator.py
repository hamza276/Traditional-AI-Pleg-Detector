"""Top-level ai_text orchestration: signals in, ``AiTextResult`` out.

Composes a :class:`~.perplexity_scorer.PerplexityScorer` and a
:class:`~.zero_shot_detector.ZeroShotDetector` (each backend-selected via
``AiTextSettings``, mirroring the ``encoder_backend`` selection pattern
already used by ``stage4_semantic_search.embedding_engine``), wires in the
Stage 5 stylometry supporting feature, and applies the token-floor
abstention policy before delegating to :mod:`heuristic_fusion` for the
actual combination.
"""

from __future__ import annotations

from plagiarism_engine.settings import AiTextSettings, default_settings

from . import heuristic_fusion
from .models import AiTextResult
from .perplexity_scorer import MockPerplexityScorer, PerplexityScorer
from .zero_shot_detector import MockZeroShotDetector, ZeroShotDetector


class AiTextOrchestrator:
    """Coordinate the full ai_text scoring pipeline for one document."""

    def __init__(
        self,
        *,
        perplexity_scorer: PerplexityScorer | None = None,
        zero_shot_detector: ZeroShotDetector | None = None,
        ai_text_settings: AiTextSettings | None = None,
    ) -> None:
        """Create the ai_text orchestrator.

        Args:
            perplexity_scorer: Injected scorer, or ``None`` to select one via
                ``ai_text_settings.perplexity_backend`` ("mock", the
                default, or "causal_lm" for the real, lazily-loaded LM).
            zero_shot_detector: Injected detector, or ``None`` to select one
                via ``ai_text_settings.zero_shot_backend`` ("mock", the
                default, or "cross_perplexity" for the real Binoculars-style
                detector).
            ai_text_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                ai_text group.
        """

        resolved_settings = ai_text_settings or default_settings.ai_text
        if perplexity_scorer is not None and not isinstance(
            perplexity_scorer, PerplexityScorer
        ):
            raise TypeError("perplexity_scorer must implement PerplexityScorer.")
        if zero_shot_detector is not None and not isinstance(
            zero_shot_detector, ZeroShotDetector
        ):
            raise TypeError("zero_shot_detector must implement ZeroShotDetector.")

        self._settings = resolved_settings
        self._perplexity_scorer = perplexity_scorer or self._build_perplexity_scorer(
            resolved_settings
        )
        self._zero_shot_detector = zero_shot_detector or self._build_zero_shot_detector(
            resolved_settings
        )

    @staticmethod
    def _build_perplexity_scorer(settings: AiTextSettings) -> PerplexityScorer:
        if settings.perplexity_backend == "mock":
            return MockPerplexityScorer()
        if settings.perplexity_backend == "causal_lm":
            from .perplexity_scorer import CausalLMPerplexityScorer

            return CausalLMPerplexityScorer(ai_text_settings=settings)
        raise ValueError(
            f"unsupported ai_text perplexity_backend: {settings.perplexity_backend!r}."
        )

    @staticmethod
    def _build_zero_shot_detector(settings: AiTextSettings) -> ZeroShotDetector:
        if settings.zero_shot_backend == "mock":
            return MockZeroShotDetector()
        if settings.zero_shot_backend == "cross_perplexity":
            from .zero_shot_detector import BinocularsZeroShotDetector

            return BinocularsZeroShotDetector(ai_text_settings=settings)
        raise ValueError(
            f"unsupported ai_text zero_shot_backend: {settings.zero_shot_backend!r}."
        )

    def analyze(self, text: str, *, document_id: str | None = None) -> AiTextResult:
        """Run the full ai_text pipeline over ``text`` and return its result."""

        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        perplexity = self._perplexity_scorer.score(text)
        zero_shot = self._zero_shot_detector.score(text)
        ai_probability, confidence, attributions, warnings = heuristic_fusion.combine_signals(
            perplexity=perplexity,
            zero_shot=zero_shot,
            text=text,
            document_id=document_id,
            ai_text_settings=self._settings,
        )

        token_count = perplexity.token_count
        abstained = token_count < self._settings.min_tokens_for_scoring
        warnings = list(warnings)
        if abstained:
            warnings.append(
                f"token_count={token_count} is below min_tokens_for_scoring="
                f"{self._settings.min_tokens_for_scoring}; abstaining instead of guessing."
            )

        return AiTextResult(
            document_id=document_id,
            ai_probability=0.5 if abstained else ai_probability,
            confidence=0.0 if abstained else confidence,
            per_feature_attributions=attributions,
            abstained=abstained,
            token_count=token_count,
            model_id=self._settings.heuristic_model_id,
            warnings=tuple(dict.fromkeys(warnings)),
        )
