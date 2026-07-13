#!/usr/bin/env python3
"""Deterministic, static repo-map generator for ``plagiarism_engine``.

Statically analyzes every module under a source package using only the
``ast`` module -- it never imports or executes the target code, so it has
no third-party dependencies and cannot be affected by missing optional
packages (torch, redis, faiss, ...). For each module it extracts:

* the file path and a one-line purpose (the module docstring's first line,
  or an empty string if there is none -- never invented);
* public classes (name, base classes, public methods with signatures) and
  public top-level functions (name, signature);
* the internal import graph (which other modules of the same package this
  module imports, including lazy/conditional imports found anywhere in the
  module, not just at the top level);
* a best-effort, conservative list of ``default_settings.<group>.<field>``
  references (skipped entirely if a module does not import
  ``default_settings`` from ``<package>.settings`` by name -- no guessing
  from naming conventions).

Every list in the output is sorted, so re-running this script against
unchanged source produces byte-identical output (see ``--check``).

A third artifact, the marked block in ``CLAUDE.md`` between
``<!-- REPO-MAP:BEGIN -->`` and ``<!-- REPO-MAP:END -->``, is also
regenerated: a small structural summary (module counts per package)
rendered from the same data. Only the exact span between (and including)
those two marker lines is ever touched -- everything else in ``CLAUDE.md``
(the session-start protocol, guardrails, ...) is hand-written prose this
script never modifies.

Usage
-----
Regenerate all three committed artifacts (``docs/REPO_MAP.json``,
``docs/REPO_MAP.md``, and the marked block in ``CLAUDE.md``) in place::

    python tools/repo_map.py

Check that all three are still up to date without writing anything (used
in CI and the pre-commit hook; exits 1 with a diff summary if any is
stale)::

    python tools/repo_map.py --check

``--source-root``, ``--package-name``, ``--json-out``, ``--md-out``, and
``--claude-md`` override the defaults (used by tests to point the
generator at a small synthetic fixture package instead of the real source
tree).
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PACKAGE_NAME = "plagiarism_engine"
DEFAULT_SOURCE_ROOT = REPO_ROOT / "src" / DEFAULT_PACKAGE_NAME
DEFAULT_JSON_OUT = REPO_ROOT / "docs" / "REPO_MAP.json"
DEFAULT_MD_OUT = REPO_ROOT / "docs" / "REPO_MAP.md"
DEFAULT_CLAUDE_MD = REPO_ROOT / "CLAUDE.md"
GENERATOR_LABEL = "tools/repo_map.py"

_SETTINGS_SINGLETON_NAME = "default_settings"
_TAGGED_DECORATORS = {"staticmethod", "classmethod", "property"}

_MARKER_BEGIN = "<!-- REPO-MAP:BEGIN -->"
_MARKER_END = "<!-- REPO-MAP:END -->"
_MARKER_PATTERN = re.compile(re.escape(_MARKER_BEGIN) + r".*?" + re.escape(_MARKER_END), re.DOTALL)

__all__ = [
    "apply_claude_md_block",
    "build_repo_map",
    "check_stale",
    "render_claude_md_block",
    "render_json",
    "render_markdown",
]


# ---------------------------------------------------------------------------
# Module discovery and dotted-name resolution
# ---------------------------------------------------------------------------


def discover_modules(source_root: Path) -> list[Path]:
    """Return every ``.py`` file under ``source_root``, sorted for determinism."""

    return sorted(source_root.rglob("*.py"))


def module_dotted_name(file_path: Path, source_root: Path, package_name: str) -> tuple[str, bool]:
    """Return ``(dotted_module_name, is_package)`` for a file under ``source_root``."""

    rel = file_path.relative_to(source_root)
    parts = list(rel.parts)
    parts[-1] = parts[-1][: -len(".py")]
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    dotted = ".".join([package_name, *parts]) if parts else package_name
    return dotted, is_package


# ---------------------------------------------------------------------------
# Import-graph extraction
# ---------------------------------------------------------------------------


def _relative_import_base(node: ast.ImportFrom, current_module: str, is_package: bool) -> str | None:
    """Resolve a relative ``ImportFrom``'s base dotted path (PEP 328 semantics)."""

    parts = current_module.split(".")
    base_parts = parts if is_package else parts[:-1]
    levels_to_strip = node.level - 1
    if levels_to_strip > 0:
        base_parts = base_parts[: max(0, len(base_parts) - levels_to_strip)]
    if node.module:
        return ".".join([*base_parts, node.module]) if base_parts else node.module
    return ".".join(base_parts) if base_parts else None


def extract_internal_imports(
    tree: ast.Module,
    *,
    current_module: str,
    is_package: bool,
    package_name: str,
) -> list[str]:
    """Return sorted, deduplicated ``package_name`` module paths this module imports.

    Walks the entire module (not just top-level statements), so imports
    deferred behind a function body, ``try/except``, or ``if
    TYPE_CHECKING:`` are captured too -- those are real dependency edges.
    """

    edges: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == package_name or alias.name.startswith(package_name + "."):
                    edges.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module and (
                    node.module == package_name or node.module.startswith(package_name + ".")
                ):
                    edges.add(node.module)
            else:
                base = _relative_import_base(node, current_module, is_package)
                if base is None:
                    continue
                if node.module is not None:
                    edges.add(base)
                else:
                    for alias in node.names:
                        edges.add(f"{base}.{alias.name}")
    edges.discard(current_module)
    return sorted(edges)


# ---------------------------------------------------------------------------
# Best-effort settings-reference extraction
# ---------------------------------------------------------------------------


def _attribute_chain(node: ast.Attribute) -> list[str] | None:
    """Return ``["name", "attr1", "attr2", ...]`` for a dotted attribute chain."""

    parts: list[str] = [node.attr]
    current: ast.expr = node.value
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        parts.reverse()
        return parts
    return None


def _drop_prefixes(refs: set[str]) -> list[str]:
    """Keep only the longest chain when a shorter one is a strict prefix of it."""

    return sorted(ref for ref in refs if not any(other.startswith(ref + ".") for other in refs))


def extract_settings_refs(
    tree: ast.Module,
    *,
    current_module: str,
    is_package: bool,
    package_name: str,
) -> list[str]:
    """Best-effort ``default_settings.<group>.<field>`` references.

    Conservative by construction: only fires when this module imports
    ``default_settings`` by name from ``{package_name}.settings`` (the only
    pattern this codebase actually uses). Any other way of reaching
    settings data (a module-level import alias, constructing a Settings
    class directly, etc.) is skipped rather than guessed at.
    """

    settings_module = f"{package_name}.settings"
    settings_names: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        resolved = node.module if node.level == 0 else _relative_import_base(
            node, current_module, is_package
        )
        if resolved != settings_module:
            continue
        for alias in node.names:
            if alias.name == _SETTINGS_SINGLETON_NAME:
                settings_names.add(alias.asname or alias.name)

    if not settings_names:
        return []

    refs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain = _attribute_chain(node)
            if chain and len(chain) >= 2 and chain[0] in settings_names:
                refs.add(".".join(chain[1:]))
    return _drop_prefixes(refs)


# ---------------------------------------------------------------------------
# Class/function/signature extraction
# ---------------------------------------------------------------------------


def _decorator_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _decorator_tags(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    names = {_decorator_name(dec) for dec in node.decorator_list}
    return sorted(name for name in names if name in _TAGGED_DECORATORS)


def _function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = ast.unparse(node.args)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    return f"{prefix}{node.name}({args}){ret}"


def _public_functions(body: Sequence[ast.stmt]) -> list[dict[str, Any]]:
    functions: list[dict[str, Any]] = []
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            functions.append(
                {
                    "name": node.name,
                    "signature": _function_signature(node),
                    "tags": _decorator_tags(node),
                }
            )
    functions.sort(key=lambda item: item["name"])
    return functions


def _public_classes(body: Sequence[ast.stmt]) -> list[dict[str, Any]]:
    classes: list[dict[str, Any]] = []
    for node in body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            classes.append(
                {
                    "name": node.name,
                    "bases": [ast.unparse(base) for base in node.bases],
                    "methods": _public_functions(node.body),
                }
            )
    classes.sort(key=lambda item: item["name"])
    return classes


# ---------------------------------------------------------------------------
# Per-module extraction and full-repo assembly
# ---------------------------------------------------------------------------


def extract_module_info(file_path: Path, source_root: Path, package_name: str) -> dict[str, Any]:
    """Extract one module's map entry using only ``ast`` (no import/execution)."""

    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    dotted, is_package = module_dotted_name(file_path, source_root, package_name)

    docstring = ast.get_docstring(tree, clean=True)
    purpose = docstring.strip().splitlines()[0].strip() if docstring else ""

    return {
        "module": dotted,
        "path": file_path.relative_to(source_root).as_posix(),
        "purpose": purpose,
        "classes": _public_classes(tree.body),
        "functions": _public_functions(tree.body),
        "imports": extract_internal_imports(
            tree, current_module=dotted, is_package=is_package, package_name=package_name
        ),
        "settings_refs": extract_settings_refs(
            tree, current_module=dotted, is_package=is_package, package_name=package_name
        ),
    }


def build_repo_map(
    source_root: Path,
    package_name: str = DEFAULT_PACKAGE_NAME,
    *,
    source_root_label: str | None = None,
) -> dict[str, Any]:
    """Build the full, deterministic repo-map data structure.

    Args:
        source_root: Directory containing the package's top-level
            ``__init__.py`` (walked recursively for ``.py`` files).
        package_name: Dotted root package name modules are reported under.
        source_root_label: Display string for ``source_root`` embedded in
            the output (defaults to its path relative to the repo root when
            it is actually inside this repo; falls back to the absolute
            posix path otherwise, e.g. for synthetic test fixtures).
    """

    if source_root_label is None:
        try:
            source_root_label = source_root.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            source_root_label = source_root.as_posix()

    modules = [
        extract_module_info(file_path, source_root, package_name)
        for file_path in discover_modules(source_root)
    ]
    modules.sort(key=lambda item: item["module"])

    return {
        "generated_by": GENERATOR_LABEL,
        "package": package_name,
        "source_root": source_root_label,
        "module_count": len(modules),
        "modules": modules,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_json(data: dict[str, Any]) -> str:
    """Render the repo-map data as deterministic, LF-terminated JSON text."""

    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def render_markdown(data: dict[str, Any]) -> str:
    """Render the repo-map data as a human/agent-readable Markdown document."""

    lines: list[str] = [
        "# Repository Map (auto-generated -- do not edit by hand)",
        "",
        f"Generated by `{data['generated_by']}`. To refresh: "
        f"`python {data['generated_by']}`. Verify freshness: "
        f"`python {data['generated_by']} --check`.",
        "",
        f"Package: `{data['package']}` | Source root: `{data['source_root']}` | "
        f"Modules: {data['module_count']}",
        "",
        "## Module Inventory",
        "",
    ]

    for module in data["modules"]:
        full_path = f"{data['source_root']}/{module['path']}"
        lines.append(f"### `{module['module']}` ({full_path})")
        lines.append("")
        if module["purpose"]:
            lines.append(module["purpose"])
            lines.append("")
        imports = ", ".join(f"`{m}`" for m in module["imports"]) if module["imports"] else "_(none)_"
        lines.append(f"**Imports:** {imports}")
        if module["settings_refs"]:
            settings_refs = ", ".join(f"`{s}`" for s in module["settings_refs"])
            lines.append(f"**Settings referenced:** {settings_refs}")
        lines.append("")

        if module["classes"]:
            lines.append("**Classes:**")
            for cls in module["classes"]:
                bases = f"({', '.join(cls['bases'])})" if cls["bases"] else ""
                lines.append(f"- `{cls['name']}{bases}`")
                if cls["methods"]:
                    for method in cls["methods"]:
                        tag = f"[{', '.join(method['tags'])}] " if method["tags"] else ""
                        lines.append(f"  - {tag}`{method['signature']}`")
                else:
                    lines.append("  - _(no public methods)_")
            lines.append("")

        if module["functions"]:
            lines.append("**Functions:**")
            for fn in module["functions"]:
                tag = f"[{', '.join(fn['tags'])}] " if fn["tags"] else ""
                lines.append(f"- {tag}`{fn['signature']}`")
            lines.append("")

        if not module["classes"] and not module["functions"]:
            lines.append("_(no public classes or functions)_")
            lines.append("")

    lines.append("## Dependency Graph (adjacency list)")
    lines.append("")
    for module in data["modules"]:
        deps = ", ".join(module["imports"])
        lines.append(f"- `{module['module']}` -> imports -> [{deps}]")
    lines.append("")

    return "\n".join(lines) + "\n"


def render_claude_md_block(data: dict[str, Any]) -> str:
    """Render the auto-generated structural-summary block for ``CLAUDE.md``.

    Returns the block including both marker lines but with no leading or
    trailing newline outside them -- ``apply_claude_md_block`` splices this
    in as an exact replacement for the existing marker-to-marker span, so
    whatever whitespace surrounds the markers in the hand-written file is
    never touched.
    """

    counts: dict[str, int] = {}
    for module in data["modules"]:
        parts = module["module"].split(".")
        key = parts[1] if len(parts) > 1 else ""
        counts[key] = counts.get(key, 0) + 1

    lines = [
        _MARKER_BEGIN,
        "<!-- Auto-generated by tools/repo_map.py from docs/REPO_MAP.json -- "
        "do not edit by hand, edits here are overwritten on the next "
        "regenerate. Full per-module detail: docs/REPO_MAP.md. -->",
        "",
        f"**Modules:** {data['module_count']} under `{data['package']}` "
        f"(source: `{data['source_root']}`).",
        "",
        "**Per-package module counts:**",
        "",
    ]
    for key in sorted(counts):
        label = data["package"] if key == "" else f"{data['package']}.{key}"
        lines.append(f"- `{label}`: {counts[key]}")
    lines.append("")
    lines.append(_MARKER_END)
    return "\n".join(lines)


def apply_claude_md_block(original: str, data: dict[str, Any]) -> str:
    """Return ``original`` with only its ``REPO-MAP`` marker span replaced.

    Everything outside the exact span from ``<!-- REPO-MAP:BEGIN -->``
    through ``<!-- REPO-MAP:END -->`` (inclusive) is passed through
    byte-for-byte, so hand-written sections can never be affected.

    Raises:
        ValueError: If the markers are missing, out of order, or duplicated
            (anything other than exactly one well-formed span).
    """

    if _MARKER_BEGIN not in original or _MARKER_END not in original:
        raise ValueError(
            f"CLAUDE.md is missing the {_MARKER_BEGIN} / {_MARKER_END} markers."
        )
    block = render_claude_md_block(data)
    new_content, count = _MARKER_PATTERN.subn(lambda _match: block, original, count=1)
    if count != 1:
        raise ValueError(
            "CLAUDE.md markers are malformed (expected exactly one "
            f"{_MARKER_BEGIN} ... {_MARKER_END} span)."
        )
    return new_content


# ---------------------------------------------------------------------------
# --check mode
# ---------------------------------------------------------------------------


def _read_normalized(path: Path) -> str | None:
    """Read a text file normalizing CRLF -> LF, or None if it does not exist.

    Normalizing on read makes staleness checks robust to git's line-ending
    normalization of the working tree (e.g. autocrlf on Windows checkouts)
    without needing the generator to special-case any platform.
    """

    if not path.exists():
        return None
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def _stale_diff(path: Path, existing: str, fresh: str) -> str:
    diff = "".join(
        difflib.unified_diff(
            existing.splitlines(keepends=True),
            fresh.splitlines(keepends=True),
            fromfile=str(path),
            tofile="<regenerated>",
            n=2,
        )
    )
    return f"{path} is stale:\n{diff}"


def check_stale(
    source_root: Path,
    package_name: str,
    json_out: Path,
    md_out: Path,
    claude_md_path: Path = DEFAULT_CLAUDE_MD,
    *,
    source_root_label: str | None = None,
) -> tuple[bool, str]:
    """Return ``(is_stale, summary)`` comparing all three committed artifacts
    (``json_out``, ``md_out``, and ``claude_md_path``'s generated block) to
    current code."""

    data = build_repo_map(source_root, package_name, source_root_label=source_root_label)
    fresh_json = render_json(data)
    fresh_md = render_markdown(data)

    problems: list[str] = []

    existing_json = _read_normalized(json_out)
    if existing_json is None:
        problems.append(f"{json_out} does not exist.")
    elif existing_json != fresh_json:
        problems.append(_stale_diff(json_out, existing_json, fresh_json))

    existing_md = _read_normalized(md_out)
    if existing_md is None:
        problems.append(f"{md_out} does not exist.")
    elif existing_md != fresh_md:
        problems.append(_stale_diff(md_out, existing_md, fresh_md))

    existing_claude_md = _read_normalized(claude_md_path)
    if existing_claude_md is None:
        problems.append(f"{claude_md_path} does not exist.")
    else:
        try:
            fresh_claude_md = apply_claude_md_block(existing_claude_md, data)
        except ValueError as exc:
            problems.append(f"{claude_md_path}: {exc}")
        else:
            if existing_claude_md != fresh_claude_md:
                problems.append(_stale_diff(claude_md_path, existing_claude_md, fresh_claude_md))

    if not problems:
        return False, "up to date"
    return True, "\n\n".join(problems)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repo_map",
        description="Deterministic, ast-only repo-map generator for plagiarism_engine.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        default=False,
        help="Check committed artifacts for staleness instead of regenerating them; "
        "exits non-zero with a diff summary if stale.",
    )
    parser.add_argument("--source-root", default=None, metavar="PATH")
    parser.add_argument("--package-name", default=DEFAULT_PACKAGE_NAME, metavar="NAME")
    parser.add_argument("--json-out", default=None, metavar="PATH")
    parser.add_argument("--md-out", default=None, metavar="PATH")
    parser.add_argument("--claude-md", default=None, metavar="PATH")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    source_root = Path(args.source_root) if args.source_root else DEFAULT_SOURCE_ROOT
    json_out = Path(args.json_out) if args.json_out else DEFAULT_JSON_OUT
    md_out = Path(args.md_out) if args.md_out else DEFAULT_MD_OUT
    claude_md_path = Path(args.claude_md) if args.claude_md else DEFAULT_CLAUDE_MD

    if args.check:
        is_stale, summary = check_stale(
            source_root, args.package_name, json_out, md_out, claude_md_path
        )
        if is_stale:
            print("[repo_map] STALE:", file=sys.stderr)
            print(summary, file=sys.stderr)
            print(
                "\n[repo_map] Run `python tools/repo_map.py` to regenerate, then commit.",
                file=sys.stderr,
            )
            return 1
        print(f"[repo_map] up to date: {json_out}, {md_out}, and {claude_md_path}.")
        return 0

    data = build_repo_map(source_root, args.package_name)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(render_json(data), encoding="utf-8", newline="\n")
    md_out.write_text(render_markdown(data), encoding="utf-8", newline="\n")

    if not claude_md_path.exists():
        print(f"[repo_map] ERROR: {claude_md_path} does not exist; cannot update its generated block.", file=sys.stderr)
        return 1
    original_claude_md = claude_md_path.read_text(encoding="utf-8")
    try:
        updated_claude_md = apply_claude_md_block(original_claude_md, data)
    except ValueError as exc:
        print(f"[repo_map] ERROR: {exc}", file=sys.stderr)
        return 1
    if updated_claude_md != original_claude_md:
        claude_md_path.write_text(updated_claude_md, encoding="utf-8", newline="\n")

    print(
        f"[repo_map] wrote {json_out}, {md_out}, and updated {claude_md_path} "
        f"({data['module_count']} modules)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
