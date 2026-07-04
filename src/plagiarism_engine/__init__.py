"""Enterprise plagiarism detection engine package.

The root package intentionally stays lightweight. Stage modules are exposed via
lazy attribute access so importing ``plagiarism_engine`` does not eagerly load
optional model, vector, or storage integrations.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Final


__version__: Final[str] = "0.1.0"

_STAGE_SUBPACKAGES: Final[frozenset[str]] = frozenset(
    {
        "stage1_ingestion_retrieval",
        "stage2_candidate_verification",
        "stage3_local_alignment",
        "stage4_semantic_search",
        "stage5_stylometry",
        "stage6_ml_fusion",
    }
)

__all__: Final[tuple[str, ...]] = (
    "__version__",
    "stage1_ingestion_retrieval",
    "stage2_candidate_verification",
    "stage3_local_alignment",
    "stage4_semantic_search",
    "stage5_stylometry",
    "stage6_ml_fusion",
)


def __getattr__(name: str) -> ModuleType:
    """Lazily import and expose supported stage subpackages."""

    if name in _STAGE_SUBPACKAGES:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return deterministic root package attributes for interactive use."""

    return sorted(set(globals()) | set(__all__))
