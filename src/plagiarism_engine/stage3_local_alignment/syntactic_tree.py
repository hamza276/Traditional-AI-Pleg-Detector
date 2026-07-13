"""Syntactic tree similarity for Stage 3 alignment features."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable, Protocol

from plagiarism_engine.settings import Stage3Settings, default_settings


class TreeNodeLike(Protocol):
    """Parser-neutral syntax tree node protocol."""

    kind: str
    children: Sequence["TreeNodeLike"]


@dataclass(frozen=True, slots=True)
class SyntaxNode:
    """Simple immutable syntax tree node usable by tests and adapters."""

    kind: str
    children: tuple["SyntaxNode", ...] = ()
    structural_hash: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("kind must be a non-empty string.")
        if not isinstance(self.children, tuple):
            raise TypeError("children must be a tuple.")
        if self.structural_hash is not None and not isinstance(self.structural_hash, str):
            raise TypeError("structural_hash must be a string or None.")


class TreeComparisonMode(StrEnum):
    """Syntax comparison execution mode."""

    EXACT_STRUCTURAL = "exact_structural"
    MULTISET_JACCARD = "multiset_jaccard"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class TreeSimilarityResult:
    """Syntactic similarity result."""

    mode: TreeComparisonMode
    similarity: float
    distance: float
    suspicious_node_count: int
    source_node_count: int
    exact_node_budget_exceeded: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _FlatNode:
    kind: str
    structural_hash: str | None
    children: tuple[int, ...]


class SyntacticTreeDistanceEngine:
    """Compute deterministic structural similarity for syntax trees.

    For trees within ``max_exact_ted_nodes`` the engine computes an ordered
    structural comparison with dynamic programming over child sequences. Larger
    trees fall back to an absolute multiset Jaccard overlap over structural
    hashes when present, otherwise node kinds.
    """

    def __init__(
        self,
        *,
        max_exact_ted_nodes: int | None = None,
        max_total_nodes: int | None = None,
        use_structural_hash_for_fallback: bool | None = None,
        stage3_settings: Stage3Settings | None = None,
    ) -> None:
        """Create the syntax similarity engine.

        Args:
            max_exact_ted_nodes: Exact structural comparison is used only when
                both trees are at or below this node count.
            max_total_nodes: Hard cap for flattening a single tree.
            use_structural_hash_for_fallback: Prefer ``structural_hash`` values
                over raw node kinds during multiset fallback.
            stage3_settings: Optional settings override. Defaults to the
                shared :data:`~plagiarism_engine.settings.default_settings`
                Stage 3 group.
        """

        resolved_settings = stage3_settings or default_settings.stage3
        if max_exact_ted_nodes is None:
            max_exact_ted_nodes = resolved_settings.max_exact_ted_nodes
        if max_total_nodes is None:
            max_total_nodes = resolved_settings.max_total_nodes
        if use_structural_hash_for_fallback is None:
            use_structural_hash_for_fallback = (
                resolved_settings.use_structural_hash_for_fallback
            )

        for name, value in {
            "max_exact_ted_nodes": max_exact_ted_nodes,
            "max_total_nodes": max_total_nodes,
        }.items():
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if max_exact_ted_nodes > max_total_nodes:
            raise ValueError("max_exact_ted_nodes must be <= max_total_nodes.")
        if not isinstance(use_structural_hash_for_fallback, bool):
            raise TypeError("use_structural_hash_for_fallback must be a boolean.")

        self._max_exact_ted_nodes = max_exact_ted_nodes
        self._max_total_nodes = max_total_nodes
        self._use_structural_hash_for_fallback = use_structural_hash_for_fallback

    def compare(
        self,
        suspicious_root: TreeNodeLike | None,
        source_root: TreeNodeLike | None,
    ) -> TreeSimilarityResult:
        """Compare two syntax trees and return a normalized similarity."""

        if suspicious_root is None or source_root is None:
            return TreeSimilarityResult(
                mode=TreeComparisonMode.UNAVAILABLE,
                similarity=0.0,
                distance=1.0,
                suspicious_node_count=0,
                source_node_count=0,
                exact_node_budget_exceeded=False,
                warnings=("syntax tree comparison skipped because a tree is missing.",),
            )

        suspicious_nodes = self._flatten_tree(suspicious_root)
        source_nodes = self._flatten_tree(source_root)
        suspicious_count = len(suspicious_nodes)
        source_count = len(source_nodes)

        if (
            suspicious_count <= self._max_exact_ted_nodes
            and source_count <= self._max_exact_ted_nodes
        ):
            similarity = self._ordered_structural_similarity(
                suspicious_nodes,
                source_nodes,
            )
            return TreeSimilarityResult(
                mode=TreeComparisonMode.EXACT_STRUCTURAL,
                similarity=similarity,
                distance=1.0 - similarity,
                suspicious_node_count=suspicious_count,
                source_node_count=source_count,
                exact_node_budget_exceeded=False,
                warnings=(),
            )

        similarity = self._multiset_jaccard(suspicious_nodes, source_nodes)
        return TreeSimilarityResult(
            mode=TreeComparisonMode.MULTISET_JACCARD,
            similarity=similarity,
            distance=1.0 - similarity,
            suspicious_node_count=suspicious_count,
            source_node_count=source_count,
            exact_node_budget_exceeded=True,
            warnings=(
                "exact tree comparison skipped because node budget was exceeded.",
            ),
        )

    def _flatten_tree(self, root: TreeNodeLike) -> tuple[_FlatNode, ...]:
        kinds: list[str] = []
        structural_hashes: list[str | None] = []
        child_indexes: list[list[int]] = []
        seen_node_ids: set[int] = set()
        stack: list[tuple[TreeNodeLike, int | None]] = [(root, None)]

        while stack:
            node, parent_index = stack.pop()
            node_id = id(node)
            if node_id in seen_node_ids:
                raise ValueError("syntax tree contains a cycle or shared node reference.")
            seen_node_ids.add(node_id)

            kind = self._node_kind(node)
            structural_hash = self._node_structural_hash(node)
            node_index = len(kinds)
            kinds.append(kind)
            structural_hashes.append(structural_hash)
            child_indexes.append([])
            if parent_index is not None:
                child_indexes[parent_index].append(node_index)
            if len(kinds) > self._max_total_nodes:
                raise ValueError(
                    f"syntax tree node cap exceeded: {len(kinds)} > {self._max_total_nodes}."
                )

            children = self._node_children(node)
            for child in reversed(children):
                stack.append((child, node_index))

        return tuple(
            _FlatNode(
                kind=kinds[index],
                structural_hash=structural_hashes[index],
                children=tuple(child_indexes[index]),
            )
            for index in range(len(kinds))
        )

    def _ordered_structural_similarity(
        self,
        suspicious_nodes: tuple[_FlatNode, ...],
        source_nodes: tuple[_FlatNode, ...],
    ) -> float:
        memo: dict[tuple[int, int], float] = {}

        def similarity(left_index: int, right_index: int) -> float:
            key = (left_index, right_index)
            cached = memo.get(key)
            if cached is not None:
                return cached

            left = suspicious_nodes[left_index]
            right = source_nodes[right_index]
            label_score = 1.0 if left.kind == right.kind else 0.0
            left_children = left.children
            right_children = right.children
            if not left_children and not right_children:
                memo[key] = label_score
                return label_score

            child_score = self._ordered_child_alignment_score(
                left_children,
                right_children,
                similarity,
            )
            denominator = 1 + max(len(left_children), len(right_children))
            score = (label_score + child_score) / denominator
            memo[key] = score
            return score

        if not suspicious_nodes or not source_nodes:
            return 0.0
        return max(0.0, min(1.0, similarity(0, 0)))

    @staticmethod
    def _ordered_child_alignment_score(
        left_children: tuple[int, ...],
        right_children: tuple[int, ...],
        similarity_fn: Callable[[int, int], float],
    ) -> float:
        rows = len(left_children) + 1
        cols = len(right_children) + 1
        dp = [[0.0 for _ in range(cols)] for _ in range(rows)]

        for i in range(1, rows):
            for j in range(1, cols):
                match_score = dp[i - 1][j - 1] + similarity_fn(
                    left_children[i - 1],
                    right_children[j - 1],
                )
                skip_left = dp[i - 1][j]
                skip_right = dp[i][j - 1]
                dp[i][j] = max(match_score, skip_left, skip_right)

        return dp[-1][-1]

    def _multiset_jaccard(
        self,
        suspicious_nodes: tuple[_FlatNode, ...],
        source_nodes: tuple[_FlatNode, ...],
    ) -> float:
        suspicious_counter = Counter(self._fallback_token(node) for node in suspicious_nodes)
        source_counter = Counter(self._fallback_token(node) for node in source_nodes)
        keys = set(suspicious_counter)
        keys.update(source_counter)
        if not keys:
            return 0.0
        intersection = sum(
            min(suspicious_counter[key], source_counter[key]) for key in keys
        )
        union = sum(max(suspicious_counter[key], source_counter[key]) for key in keys)
        return 0.0 if union == 0 else intersection / union

    def _fallback_token(self, node: _FlatNode) -> str:
        if (
            self._use_structural_hash_for_fallback
            and node.structural_hash is not None
            and node.structural_hash.strip()
        ):
            return f"hash:{node.structural_hash}"
        return f"kind:{node.kind}"

    @staticmethod
    def _node_kind(node: TreeNodeLike) -> str:
        kind = getattr(node, "kind", None)
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("syntax tree nodes must expose a non-empty string kind.")
        return kind

    @staticmethod
    def _node_children(node: TreeNodeLike) -> tuple[TreeNodeLike, ...]:
        children = getattr(node, "children", ())
        if children is None:
            return ()
        if isinstance(children, (str, bytes)) or not isinstance(children, Sequence):
            raise TypeError("syntax tree node children must be a sequence.")
        return tuple(children)

    @staticmethod
    def _node_structural_hash(node: TreeNodeLike) -> str | None:
        value = getattr(node, "structural_hash", None)
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("syntax tree structural_hash must be a string when present.")
        return value
