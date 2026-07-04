"""Stage 3: local alignment and syntactic tree similarity."""

from .local_alignment import (
    AlignmentMode,
    AlignmentOperation,
    AlignmentTraceStep,
    LocalAlignmentEngine,
    LocalAlignmentResult,
    SkipReason,
)
from .orchestrator import (
    AlignmentOrchestrator,
    DocumentSlice,
    DocumentSliceStore,
    Stage3Features,
    Stage3Result,
    VerificationResultLike,
    WindowAlignmentResult,
)
from .substitution import SubstitutionDecision, SubstitutionMatrix
from .syntactic_tree import (
    SyntaxNode,
    SyntacticTreeDistanceEngine,
    TreeComparisonMode,
    TreeNodeLike,
    TreeSimilarityResult,
)
from .window_builder import (
    AlignmentFrame,
    AlignmentWindowKind,
    AnchorDrivenWindowBuilder,
    AnchorSpan,
    ExactTileLike,
)

__all__ = [
    "AlignmentFrame",
    "AlignmentMode",
    "AlignmentOperation",
    "AlignmentOrchestrator",
    "AlignmentTraceStep",
    "AlignmentWindowKind",
    "AnchorDrivenWindowBuilder",
    "AnchorSpan",
    "DocumentSlice",
    "DocumentSliceStore",
    "ExactTileLike",
    "LocalAlignmentEngine",
    "LocalAlignmentResult",
    "SkipReason",
    "Stage3Features",
    "Stage3Result",
    "SubstitutionDecision",
    "SubstitutionMatrix",
    "SyntaxNode",
    "SyntacticTreeDistanceEngine",
    "TreeComparisonMode",
    "TreeNodeLike",
    "TreeSimilarityResult",
    "VerificationResultLike",
    "WindowAlignmentResult",
]
