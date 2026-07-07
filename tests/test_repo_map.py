"""Tests for tools/repo_map.py.

Covers: determinism (byte-identical regeneration), --check staleness
detection (passes when fresh, fails when the source tree drifts), and
proof that the generator is ast-only and never imports/executes the
modules it analyzes. ``tools`` is on pytest's pythonpath (see
pyproject.toml) so this imports the script directly as ``repo_map``.
"""

from __future__ import annotations

from pathlib import Path

import repo_map


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _build_fixture_package(root: Path) -> Path:
    """Build a tiny synthetic package at ``root/src/fake_pkg`` and return its source root.

    ``module_b.py`` is deliberately unimportable (imports a module that does
    not exist, and raises at module level) -- if the generator ever
    actually imported/executed it instead of just parsing its AST, any
    test using this fixture would fail with an exception, not an
    assertion mismatch.
    """

    source_root = root / "src" / "fake_pkg"
    _write(
        source_root / "__init__.py",
        '"""Fake package for repo_map tests."""\n'
        "from .module_a import PublicThing\n",
    )
    _write(
        source_root / "module_a.py",
        '"""Module A does a thing."""\n'
        "from __future__ import annotations\n"
        "from .module_b import helper\n"
        "from fake_pkg.settings import default_settings\n"
        "import os\n"
        "\n"
        "class PublicThing:\n"
        '    """A public class."""\n'
        "    def public_method(self, x: int) -> bool:\n"
        "        return x > 0\n"
        "    def _private_method(self) -> None:\n"
        "        pass\n"
        "    @staticmethod\n"
        "    def a_static_method() -> int:\n"
        "        return 1\n"
        "\n"
        "class _PrivateClass:\n"
        "    def method(self) -> None:\n"
        "        pass\n"
        "\n"
        "def public_function(a: int, b: str = 'x') -> str:\n"
        "    return b * a\n"
        "\n"
        "def _private_function() -> None:\n"
        "    pass\n"
        "\n"
        "_GROUP_LEVEL = default_settings.group_a\n"
        "_FIELD_LEVEL = default_settings.group_a.field_one\n",
    )
    _write(
        source_root / "module_b.py",
        '"""Module B -- deliberately unimportable to prove ast-only analysis."""\n'
        "import this_module_does_not_exist_anywhere_xyz\n"
        "\n"
        "raise RuntimeError('module_b must never actually be imported/executed')\n"
        "\n"
        "\n"
        "def helper() -> None:\n"
        "    pass\n",
    )
    _write(
        source_root / "settings.py",
        '"""Fake settings module."""\n'
        "class _Group:\n"
        "    field_one = 1\n"
        "\n"
        "class _Settings:\n"
        "    group_a = _Group()\n"
        "\n"
        "default_settings = _Settings()\n",
    )
    return source_root


def _generate(source_root: Path, json_out: Path, md_out: Path) -> None:
    data = repo_map.build_repo_map(source_root, "fake_pkg", source_root_label="src/fake_pkg")
    json_out.write_text(repo_map.render_json(data), encoding="utf-8", newline="\n")
    md_out.write_text(repo_map.render_markdown(data), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_generation_is_byte_identical_across_runs_on_synthetic_fixture(tmp_path: Path) -> None:
    source_root = _build_fixture_package(tmp_path)

    data1 = repo_map.build_repo_map(source_root, "fake_pkg", source_root_label="src/fake_pkg")
    data2 = repo_map.build_repo_map(source_root, "fake_pkg", source_root_label="src/fake_pkg")

    assert repo_map.render_json(data1) == repo_map.render_json(data2)
    assert repo_map.render_markdown(data1) == repo_map.render_markdown(data2)


def test_generation_is_byte_identical_across_runs_on_real_repo() -> None:
    """End-to-end determinism proof against the real, larger source tree."""

    data1 = repo_map.build_repo_map(repo_map.DEFAULT_SOURCE_ROOT, repo_map.DEFAULT_PACKAGE_NAME)
    data2 = repo_map.build_repo_map(repo_map.DEFAULT_SOURCE_ROOT, repo_map.DEFAULT_PACKAGE_NAME)

    assert repo_map.render_json(data1) == repo_map.render_json(data2)
    assert repo_map.render_markdown(data1) == repo_map.render_markdown(data2)


# ---------------------------------------------------------------------------
# --check staleness detection
# ---------------------------------------------------------------------------


def test_check_passes_on_the_freshly_generated_committed_map() -> None:
    """The real, actually-committed docs/REPO_MAP.* must be up to date."""

    is_stale, summary = repo_map.check_stale(
        repo_map.DEFAULT_SOURCE_ROOT,
        repo_map.DEFAULT_PACKAGE_NAME,
        repo_map.DEFAULT_JSON_OUT,
        repo_map.DEFAULT_MD_OUT,
    )
    assert is_stale is False, summary
    assert summary == "up to date"


def test_check_stale_passes_on_synthetic_fixture_when_fresh(tmp_path: Path) -> None:
    source_root = _build_fixture_package(tmp_path)
    json_out = tmp_path / "REPO_MAP.json"
    md_out = tmp_path / "REPO_MAP.md"
    _generate(source_root, json_out, md_out)

    is_stale, summary = repo_map.check_stale(
        source_root, "fake_pkg", json_out, md_out, source_root_label="src/fake_pkg"
    )
    assert is_stale is False
    assert summary == "up to date"


def test_check_stale_fails_when_a_module_is_added(tmp_path: Path) -> None:
    """Simulates drift: code changes after the map was committed."""

    source_root = _build_fixture_package(tmp_path)
    json_out = tmp_path / "REPO_MAP.json"
    md_out = tmp_path / "REPO_MAP.md"
    _generate(source_root, json_out, md_out)

    _write(
        source_root / "module_c.py",
        '"""A brand new module added after the map was generated."""\n'
        "def new_function() -> None:\n"
        "    pass\n",
    )

    is_stale, summary = repo_map.check_stale(
        source_root, "fake_pkg", json_out, md_out, source_root_label="src/fake_pkg"
    )
    assert is_stale is True
    assert "stale" in summary.lower()


def test_check_stale_fails_when_a_public_function_is_added(tmp_path: Path) -> None:
    """Simulates drift within an existing (already-mapped) file."""

    source_root = _build_fixture_package(tmp_path)
    json_out = tmp_path / "REPO_MAP.json"
    md_out = tmp_path / "REPO_MAP.md"
    _generate(source_root, json_out, md_out)

    module_a = source_root / "module_a.py"
    module_a.write_text(
        module_a.read_text(encoding="utf-8") + "\ndef brand_new_public_function() -> None:\n    pass\n",
        encoding="utf-8",
    )

    is_stale, summary = repo_map.check_stale(
        source_root, "fake_pkg", json_out, md_out, source_root_label="src/fake_pkg"
    )
    assert is_stale is True


def test_check_stale_reports_missing_artifacts(tmp_path: Path) -> None:
    source_root = _build_fixture_package(tmp_path)
    is_stale, summary = repo_map.check_stale(
        source_root,
        "fake_pkg",
        tmp_path / "does_not_exist.json",
        tmp_path / "does_not_exist.md",
        source_root_label="src/fake_pkg",
    )
    assert is_stale is True
    assert "does not exist" in summary


def test_check_is_robust_to_crlf_normalized_working_tree(tmp_path: Path) -> None:
    """A CRLF-normalized checkout (e.g. git autocrlf on Windows) must not
    look stale just because of line-ending differences."""

    source_root = _build_fixture_package(tmp_path)
    json_out = tmp_path / "REPO_MAP.json"
    md_out = tmp_path / "REPO_MAP.md"
    _generate(source_root, json_out, md_out)

    md_out.write_bytes(md_out.read_bytes().replace(b"\n", b"\r\n"))
    json_out.write_bytes(json_out.read_bytes().replace(b"\n", b"\r\n"))

    is_stale, summary = repo_map.check_stale(
        source_root, "fake_pkg", json_out, md_out, source_root_label="src/fake_pkg"
    )
    assert is_stale is False, summary


# ---------------------------------------------------------------------------
# ast-only: never imports or executes the analyzed modules
# ---------------------------------------------------------------------------


def test_generator_never_imports_or_executes_target_modules(tmp_path: Path) -> None:
    """module_b.py raises at import time and imports a nonexistent module.

    If build_repo_map ever actually imported/executed it, this test would
    raise a RuntimeError or ModuleNotFoundError instead of reaching the
    assertions below.
    """

    source_root = _build_fixture_package(tmp_path)
    data = repo_map.build_repo_map(source_root, "fake_pkg", source_root_label="src/fake_pkg")

    module_b = next(m for m in data["modules"] if m["module"] == "fake_pkg.module_b")
    assert module_b["purpose"] == "Module B -- deliberately unimportable to prove ast-only analysis."
    assert module_b["functions"] == [{"name": "helper", "signature": "def helper() -> None", "tags": []}]


def test_generator_works_on_the_real_repo_without_importing_optional_heavy_deps(
    monkeypatch,
) -> None:
    """Guard against a regression to import-based analysis: block the
    heaviest optional deps at the import machinery level and confirm the
    real source tree still maps cleanly."""

    import builtins

    blocked = {"torch", "transformers", "faiss", "sentence_transformers", "redis"}
    real_import = builtins.__import__

    def _guarded_import(name, *args, **kwargs):
        if name in blocked or name.split(".")[0] in blocked:
            raise AssertionError(f"repo_map must not import {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)

    data = repo_map.build_repo_map(repo_map.DEFAULT_SOURCE_ROOT, repo_map.DEFAULT_PACKAGE_NAME)
    assert data["module_count"] > 0


# ---------------------------------------------------------------------------
# Extraction correctness
# ---------------------------------------------------------------------------


def test_public_private_filtering_and_signatures(tmp_path: Path) -> None:
    source_root = _build_fixture_package(tmp_path)
    data = repo_map.build_repo_map(source_root, "fake_pkg", source_root_label="src/fake_pkg")
    module_a = next(m for m in data["modules"] if m["module"] == "fake_pkg.module_a")

    class_names = {c["name"] for c in module_a["classes"]}
    assert class_names == {"PublicThing"}  # _PrivateClass excluded

    public_thing = next(c for c in module_a["classes"] if c["name"] == "PublicThing")
    method_names = {m["name"] for m in public_thing["methods"]}
    assert method_names == {"public_method", "a_static_method"}  # _private_method excluded

    static_method = next(m for m in public_thing["methods"] if m["name"] == "a_static_method")
    assert static_method["tags"] == ["staticmethod"]

    function_names = {f["name"] for f in module_a["functions"]}
    assert function_names == {"public_function"}  # _private_function excluded

    public_function = next(f for f in module_a["functions"] if f["name"] == "public_function")
    assert public_function["signature"] == "def public_function(a: int, b: str='x') -> str"


def test_import_graph_resolves_relative_and_absolute_internal_imports_only(tmp_path: Path) -> None:
    source_root = _build_fixture_package(tmp_path)
    data = repo_map.build_repo_map(source_root, "fake_pkg", source_root_label="src/fake_pkg")
    module_a = next(m for m in data["modules"] if m["module"] == "fake_pkg.module_a")

    assert module_a["imports"] == ["fake_pkg.module_b", "fake_pkg.settings"]
    assert "os" not in module_a["imports"]  # external stdlib import excluded


def test_settings_refs_are_conservative_and_prefix_deduplicated(tmp_path: Path) -> None:
    source_root = _build_fixture_package(tmp_path)
    data = repo_map.build_repo_map(source_root, "fake_pkg", source_root_label="src/fake_pkg")

    module_a = next(m for m in data["modules"] if m["module"] == "fake_pkg.module_a")
    # Both "group_a" and "group_a.field_one" are accessed; only the longer
    # chain should survive the prefix-dedup step.
    assert module_a["settings_refs"] == ["group_a.field_one"]

    module_b = next(m for m in data["modules"] if m["module"] == "fake_pkg.module_b")
    assert module_b["settings_refs"] == []  # never imports default_settings -> skip, not guess


def test_module_dotted_name_handles_init_and_regular_modules(tmp_path: Path) -> None:
    source_root = _build_fixture_package(tmp_path)

    dotted, is_pkg = repo_map.module_dotted_name(source_root / "__init__.py", source_root, "fake_pkg")
    assert (dotted, is_pkg) == ("fake_pkg", True)

    dotted, is_pkg = repo_map.module_dotted_name(source_root / "module_a.py", source_root, "fake_pkg")
    assert (dotted, is_pkg) == ("fake_pkg.module_a", False)


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


def test_cli_check_exits_zero_when_fresh_and_nonzero_when_stale(tmp_path: Path) -> None:
    source_root = _build_fixture_package(tmp_path)
    json_out = tmp_path / "REPO_MAP.json"
    md_out = tmp_path / "REPO_MAP.md"

    generate_argv = [
        "--source-root", str(source_root),
        "--package-name", "fake_pkg",
        "--json-out", str(json_out),
        "--md-out", str(md_out),
    ]
    assert repo_map.main(generate_argv) == 0
    assert json_out.exists()
    assert md_out.exists()

    check_argv = ["--check", *generate_argv]
    assert repo_map.main(check_argv) == 0

    _write(source_root / "module_c.py", '"""New module."""\n')
    assert repo_map.main(check_argv) == 1


def test_cli_defaults_target_the_real_repo_and_pass_check() -> None:
    assert repo_map.main(["--check"]) == 0
