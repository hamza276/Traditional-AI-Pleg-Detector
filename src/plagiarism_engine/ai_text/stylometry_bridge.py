"""Stage 5 stylometry supporting-feature bridge for ai_text.

Calls the EXISTING, unmodified Stage 5 ``StylometricFeatureExtractor``
directly on a single whole-document ``StyleWindow`` -- this module does not
rebuild, retrain, or alter stylometric feature extraction in any way, it
only reduces one of its schema-stable outputs (``mattr``, a moving-average
type-token-ratio lexical-diversity measure) into ONE bounded "uniformity"
supporting signal for the ai_text heuristic: lower lexical diversity is,
crudely, treated as more consistent with templated/uniform ("AI-like")
writing under this heuristic's stated assumption -- this is an untrained
assumption, not a validated finding.
"""

from __future__ import annotations

from plagiarism_engine.stage1_ingestion_retrieval.tokenizer_chunker import (
    UnicodeWordTokenizer,
)
from plagiarism_engine.stage5_stylometry.feature_extractor import (
    StylometricFeatureExtractor,
)
from plagiarism_engine.stage5_stylometry.models import (
    StyleDomain,
    StyleWindow,
    StylometryConfig,
)

from ._math_utils import clip

# A plausible "typical" moving-average type-token ratio for varied prose --
# an internal reference point for normalization, not a calibrated threshold.
_REFERENCE_MATTR = 0.5
_MATTR_FEATURE_NAME = "mattr"


def stylometry_uniformity_signal(
    text: str,
    *,
    document_id: str | None = None,
) -> tuple[float, bool, str | None]:
    """Return ``(signal, is_valid, note)`` for the stylometry supporting feature.

    ``signal`` is clipped to ``[-1.0, 1.0]``; positive values indicate lower
    lexical diversity than the reference (treated, crudely, as more
    "AI-like" uniformity under this heuristic's stated assumption).
    ``is_valid`` is ``False`` (with ``signal`` forced to ``0.0`` and ``note``
    explaining why) when the document is too short for the Stage 5
    extractor to consider ``mattr`` reliable -- callers should exclude the
    feature from any weighted combination in that case rather than trust a
    noisy estimate.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    tokens = tuple(span.token for span in UnicodeWordTokenizer().tokenize(text))
    if not tokens:
        return 0.0, False, "stylometry supporting feature unavailable: no tokens."

    window = StyleWindow(
        window_id=f"ai_text:{document_id or 'anonymous'}:style_window:0",
        document_id=document_id or "ai_text_anonymous",
        token_start=0,
        token_end=len(tokens),
        char_start=0,
        char_end=len(text),
        tokens=tokens,
        text=text,
        domain=StyleDomain.PROSE,
    )
    extractor = StylometricFeatureExtractor(config=StylometryConfig())
    vector = extractor.extract_window_vector(window=window)

    schema = vector.schema
    if _MATTR_FEATURE_NAME not in schema.feature_names:
        return (
            0.0,
            False,
            "stylometry supporting feature unavailable: mattr not in feature schema.",
        )
    index = schema.feature_names.index(_MATTR_FEATURE_NAME)
    if not bool(vector.valid_mask[index]):
        return (
            0.0,
            False,
            "stylometry supporting feature unavailable: document too short for "
            "a reliable mattr estimate.",
        )
    mattr = float(vector.values[index])
    signal = clip((_REFERENCE_MATTR - mattr) / _REFERENCE_MATTR, -1.0, 1.0)
    return signal, True, None
