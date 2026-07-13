"""Opt-in hybrid path: a plagiarism verdict PLUS a separate ai-text verdict.

This module composes the existing (unmodified) plagiarism path -- either
``orchestration.PlagiarismPipeline.check`` (the real Stage 1-4 pipeline) or
``pipeline_runner.run_deterministic_pipeline`` (the smoke runner) -- with the
additive, untrained ``ai_text`` detection track, wired through Stage 6's
``AiTextVerdictGenerator``. It does not alter either existing pipeline call
at all: :func:`run_ai_text_head` only ever adds a second, independent result
alongside whatever plagiarism verdict a caller already computed.

Only invoked when a caller explicitly opts in (CLI ``--hybrid``/``--ai-text``,
or the web ``ai_text`` request field); the default (non-hybrid) path never
imports or executes anything in this module.
"""

from __future__ import annotations

from dataclasses import dataclass

from plagiarism_engine.ai_text import AiTextOrchestrator, AiTextResult
from plagiarism_engine.settings import AiTextSettings, default_settings
from plagiarism_engine.stage6_ml_fusion import PlagiarismVerdict
from plagiarism_engine.stage6_ml_fusion.ai_text_head import (
    AiTextHeadResult,
    AiTextVerdictGenerator,
)

__all__ = ["HybridVerdict", "build_hybrid_verdict", "run_ai_text_head"]


@dataclass(frozen=True, slots=True)
class HybridVerdict:
    """A plagiarism verdict and an ai-text verdict for the same document.

    The two verdicts are computed independently; neither influences the
    other's values.
    """

    plagiarism_verdict: PlagiarismVerdict
    ai_text: AiTextHeadResult

    def __post_init__(self) -> None:
        if not isinstance(self.plagiarism_verdict, PlagiarismVerdict):
            raise TypeError("plagiarism_verdict must be a PlagiarismVerdict.")
        if not isinstance(self.ai_text, AiTextHeadResult):
            raise TypeError("ai_text must be an AiTextHeadResult.")


def run_ai_text_head(
    *,
    suspicious_text: str,
    document_id: str | None = None,
    ai_text_settings: AiTextSettings | None = None,
    orchestrator: AiTextOrchestrator | None = None,
    verdict_generator: AiTextVerdictGenerator | None = None,
) -> AiTextHeadResult:
    """Run the additive ai-text stage alone and return its Stage 6 head.

    Independent of which plagiarism engine (if any) is used -- it only reads
    ``suspicious_text``.
    """

    if not isinstance(suspicious_text, str):
        raise TypeError("suspicious_text must be a string.")
    resolved_orchestrator = orchestrator or AiTextOrchestrator(
        ai_text_settings=ai_text_settings or default_settings.ai_text
    )
    resolved_generator = verdict_generator or AiTextVerdictGenerator()
    result: AiTextResult = resolved_orchestrator.analyze(
        suspicious_text, document_id=document_id
    )
    return resolved_generator.generate(ai_text_result=result, document_id=document_id)


def build_hybrid_verdict(
    *,
    plagiarism_verdict: PlagiarismVerdict,
    suspicious_text: str,
    document_id: str | None = None,
    ai_text_settings: AiTextSettings | None = None,
) -> HybridVerdict:
    """Pair an already-computed plagiarism verdict with a fresh ai-text head."""

    if not isinstance(plagiarism_verdict, PlagiarismVerdict):
        raise TypeError("plagiarism_verdict must be a PlagiarismVerdict.")
    ai_text_head = run_ai_text_head(
        suspicious_text=suspicious_text,
        document_id=document_id or plagiarism_verdict.document_id,
        ai_text_settings=ai_text_settings,
    )
    return HybridVerdict(plagiarism_verdict=plagiarism_verdict, ai_text=ai_text_head)
