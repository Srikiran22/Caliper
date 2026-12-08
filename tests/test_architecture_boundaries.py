"""Automated architectural dependency and import-boundary checks."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SDK_ROOT = PROJECT_ROOT / "src" / "caliper"
WORKBENCH_ROOT = PROJECT_ROOT / "workbench"
WORKBENCH_PAGES_ROOT = PROJECT_ROOT / "pages"

FORBIDDEN_SDK_TOP_LEVEL_MODULES = frozenset(
    {
        "app",
        "benchmarks",
        "examples",
        "matplotlib",
        "pages",
        "plotly",
        "reportlab",
        "scripts",
        "statsmodels",
        "streamlit",
        "tests",
        "utils",
        "workbench",
    }
)

# Strictly acyclic subpackage layer DAG inside workbench/:
#   config (base), ml -> config, security -> {config, ml},
#   data -> {config, security}, pdf -> {config, security, data},
#   ui -> {config, security, data, ml, pdf}
WORKBENCH_LAYER_DEPS: dict[str, frozenset[str]] = {
    "config": frozenset(),
    "ml": frozenset({"config"}),
    "security": frozenset({"config", "ml"}),
    "data": frozenset({"config", "security"}),
    "pdf": frozenset({"config", "security", "data"}),
    "ui": frozenset({"config", "security", "data", "ml", "pdf"}),
}

UI_STREAMLIT_ALLOWLIST = frozenset(
    {
        "workbench/ui/ml_helpers.py",
        "workbench/ui/session.py",
        "workbench/ui/theme.py",
    }
)

UI_CHART_REPORT_ALLOWLIST = frozenset(
    {
        "workbench/ui/charts.py",
        "workbench/ui/ml_helpers.py",
    }
)


def _iter_python_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*.py") if "__pycache__" not in p.parts)


def _module_name_for_path(path: Path, *, base_root: Path | None = None) -> str:
    if base_root is not None:
        base = base_root
    elif SDK_ROOT in path.parents or path == SDK_ROOT:
        base = PROJECT_ROOT / "src"
    else:
        base = PROJECT_ROOT
    rel = path.relative_to(base).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_import_from_module(
    path: Path,
    node: ast.ImportFrom,
    *,
    base_root: Path | None = None,
) -> str:
    if node.level == 0:
        return node.module or ""
    src_mod = _module_name_for_path(path, base_root=base_root)
    mod_parts = [p for p in src_mod.split(".") if p]
    pkg_parts = mod_parts if path.name == "__init__.py" else mod_parts[:-1]
    up = node.level - 1
    if up > len(pkg_parts):
        # Escapes package root; mark explicitly so boundary checks flag or ignore safely.
        return f"__invalid_relative_{node.level}__"
    anchor = pkg_parts[: len(pkg_parts) - up]
    if node.module:
        return ".".join([*anchor, node.module])
    return ".".join(anchor)


def _extract_imported_modules(
    path: Path,
    *,
    top_level_only: bool = False,
    base_root: Path | None = None,
) -> list[tuple[int, str, list[str]]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if top_level_only:
        nodes: list[ast.AST] = []
        for stmt in tree.body:
            if isinstance(stmt, ast.If) and "TYPE_CHECKING" in ast.unparse(stmt.test):
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            nodes.extend(ast.walk(stmt))
    else:
        nodes = list(ast.walk(tree))

    extracted: list[tuple[int, str, list[str]]] = []
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                extracted.append((node.lineno, alias.name, []))
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from_module(path, node, base_root=base_root)
            names = [alias.name for alias in node.names]
            if resolved or names:
                extracted.append((node.lineno, resolved, names))
    return extracted


def _extract_private_caliper_attr_accesses(path: Path, *, base_root: Path | None = None) -> list[tuple[int, str]]:
    """Detect ``caliper_mod._private_member`` attribute access on imported caliper module aliases."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    caliper_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "caliper" or alias.name.startswith("caliper."):
                    caliper_aliases[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from_module(path, node, base_root=base_root)
            if resolved == "caliper" or resolved.startswith("caliper."):
                for alias in node.names:
                    caliper_aliases[alias.asname or alias.name] = f"{resolved}.{alias.name}"

    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
            and isinstance(node.value, ast.Name)
            and node.value.id in caliper_aliases
        ):
            hits.append((node.lineno, f"{caliper_aliases[node.value.id]}.{node.attr}"))
    return hits


def _find_import_cycles(files: list[Path], *, base_root: Path | None = None) -> list[str]:
    mod_by_file = {p: _module_name_for_path(p, base_root=base_root) for p in files}
    known_mods = set(mod_by_file.values())
    graph: dict[str, set[str]] = {mod: set() for mod in known_mods}

    for path, src_mod in mod_by_file.items():
        for _, module, imported_names in _extract_imported_modules(path, top_level_only=True, base_root=base_root):
            # When importing submodules from a package (`from workbench.ml import training`),
            # prefer the exact child module target so parent re-export barrels don't mask real edges.
            resolved_children = [
                f"{module}.{name}".lstrip(".")
                for name in imported_names
                if f"{module}.{name}".lstrip(".") in known_mods
            ]
            if resolved_children:
                targets = resolved_children
            elif module in known_mods:
                targets = [module]
            else:
                targets = []
            for target in targets:
                if target != src_mod:
                    graph[src_mod].add(target)

    state: dict[str, int] = {}
    cycles: list[str] = []

    def _dfs(node: str, trail: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                cycle_start = trail.index(nxt)
                cycles.append(" -> ".join([*trail[cycle_start:], nxt]))
            elif state.get(nxt, 0) == 0:
                _dfs(nxt, [*trail, nxt])
        state[node] = 2

    for mod in sorted(graph):
        if state.get(mod, 0) == 0:
            _dfs(mod, [mod])
    return cycles


class ArchitectureBoundaryTests(unittest.TestCase):
    def test_sdk_never_imports_workbench_or_ui_packages(self) -> None:
        violations: list[str] = []
        for path in _iter_python_files(SDK_ROOT):
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            for lineno, module, _ in _extract_imported_modules(path):
                top = module.split(".")[0]
                if top in FORBIDDEN_SDK_TOP_LEVEL_MODULES:
                    violations.append(f"{rel}:{lineno}: forbidden SDK import '{module}'")
        self.assertEqual(
            violations,
            [],
            "SDK modules under src/caliper/ must stay headless and isolated from Workbench/UI:\n"
            + "\n".join(violations),
        )

    def test_no_top_level_circular_imports_in_sdk_or_workbench(self) -> None:
        sdk_cycles = _find_import_cycles(_iter_python_files(SDK_ROOT))
        self.assertEqual(
            sdk_cycles,
            [],
            "Circular top-level imports detected in src/caliper/:\n" + "\n".join(sdk_cycles),
        )
        workbench_cycles = _find_import_cycles(_iter_python_files(WORKBENCH_ROOT))
        self.assertEqual(
            workbench_cycles,
            [],
            "Circular top-level imports detected in workbench/:\n" + "\n".join(workbench_cycles),
        )

    def test_workbench_direction_and_ui_isolation_rules(self) -> None:
        violations: list[str] = []

        # Legacy utils/ package is retired; no production module or test may import it.
        python_roots = [
            PROJECT_ROOT / "app.py",
            *_iter_python_files(SDK_ROOT),
            *_iter_python_files(WORKBENCH_ROOT),
            *_iter_python_files(WORKBENCH_PAGES_ROOT),
            *_iter_python_files(PROJECT_ROOT / "scripts"),
            *_iter_python_files(PROJECT_ROOT / "examples"),
            *_iter_python_files(PROJECT_ROOT / "benchmarks"),
            *_iter_python_files(PROJECT_ROOT / "tests"),
        ]
        for path in python_roots:
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            for lineno, module, _ in _extract_imported_modules(path):
                if module == "utils" or module.startswith("utils."):
                    violations.append(f"{rel}:{lineno}: forbidden legacy utils import '{module}'")

        # Full Workbench (app.py, pages/, and workbench/) must only use public caliper APIs, never private SDK helpers.
        workbench_all = [
            PROJECT_ROOT / "app.py",
            *_iter_python_files(WORKBENCH_PAGES_ROOT),
            *_iter_python_files(WORKBENCH_ROOT),
        ]
        for path in workbench_all:
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            is_entrypoint = path == PROJECT_ROOT / "app.py" or WORKBENCH_PAGES_ROOT in path.parents
            for lineno, module, names in _extract_imported_modules(path):
                if (
                    is_entrypoint
                    and path != PROJECT_ROOT / "app.py"
                    and (module == "app" or module.startswith(("app.", "pages.")))
                ):
                    violations.append(f"{rel}:{lineno}: page must not import '{module}'")
                if (module == "caliper" or module.startswith("caliper.")) and (
                    "._" in module or any(name.startswith("_") for name in names)
                ):
                    private_names = [n for n in names if n.startswith("_")]
                    detail = f"{module} ({', '.join(private_names)})" if private_names else module
                    violations.append(f"{rel}:{lineno}: Workbench must use public caliper APIs instead of '{detail}'")
            for lineno, attr_ref in _extract_private_caliper_attr_accesses(path):
                violations.append(f"{rel}:{lineno}: Workbench must not access private SDK attribute '{attr_ref}'")

        # Enforce acyclic subpackage layers and keep UI dependencies isolated to workbench/ui and workbench/pdf.
        for path in _iter_python_files(WORKBENCH_ROOT):
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            rel_parts = path.relative_to(WORKBENCH_ROOT).parts
            src_layer = rel_parts[0] if len(rel_parts) > 1 else None
            allowed_layers = WORKBENCH_LAYER_DEPS.get(src_layer or "", frozenset())
            for lineno, module, imported_names in _extract_imported_modules(path):
                top = module.split(".")[0]
                if top == "workbench":
                    mod_parts = module.split(".")
                    target_layer = mod_parts[1] if len(mod_parts) > 1 else None
                    if (
                        src_layer is not None
                        and target_layer is None
                        and any(name in WORKBENCH_LAYER_DEPS for name in imported_names)
                    ):
                        for name in imported_names:
                            if name in WORKBENCH_LAYER_DEPS and name != src_layer and name not in allowed_layers:
                                violations.append(
                                    f"{rel}:{lineno}: workbench.{src_layer} must not depend on workbench.{name} ('workbench.{name}')"
                                )
                    elif (
                        src_layer is not None
                        and target_layer in WORKBENCH_LAYER_DEPS
                        and target_layer != src_layer
                        and target_layer not in allowed_layers
                    ):
                        violations.append(
                            f"{rel}:{lineno}: workbench.{src_layer} must not depend on workbench.{target_layer} ('{module}')"
                        )
                if top == "streamlit" and rel not in UI_STREAMLIT_ALLOWLIST:
                    violations.append(f"{rel}:{lineno}: unexpected streamlit import outside workbench/ui/")
                if top == "plotly" and rel not in UI_CHART_REPORT_ALLOWLIST and rel not in UI_STREAMLIT_ALLOWLIST:
                    violations.append(f"{rel}:{lineno}: unexpected plotly import outside workbench/ui/")
                if top in {"reportlab", "matplotlib"} and not rel.startswith("workbench/pdf/"):
                    violations.append(f"{rel}:{lineno}: unexpected PDF/matplotlib import outside workbench/pdf/")

        self.assertEqual(
            violations,
            [],
            "Workbench dependency-direction or UI isolation violations:\n" + "\n".join(violations),
        )

    def test_boundary_detectors_flag_cycles_and_forbidden_imports_with_clear_messages(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            pkg = tmp_root / "caliper_pkg"
            sub = pkg / "sub"
            sub.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (sub / "__init__.py").write_text("", encoding="utf-8")

            mod_a = sub / "fake_a.py"
            mod_b = sub / "fake_b.py"
            mod_a.write_text("import streamlit\nfrom . import fake_b\nfrom ..other import secret\n", encoding="utf-8")
            mod_b.write_text("from .fake_a import helper\n", encoding="utf-8")

            bad_imports = _extract_imported_modules(mod_a, base_root=tmp_root)
            self.assertTrue(any(m == "streamlit" and ln == 1 for ln, m, _ in bad_imports))
            self.assertTrue(any(m == "caliper_pkg.sub" and names == ["fake_b"] for _, m, names in bad_imports))
            self.assertTrue(any(m == "caliper_pkg.other" and names == ["secret"] for _, m, names in bad_imports))

            cycles = _find_import_cycles([mod_a, mod_b], base_root=tmp_root)
            self.assertEqual(cycles, ["caliper_pkg.sub.fake_a -> caliper_pkg.sub.fake_b -> caliper_pkg.sub.fake_a"])


if __name__ == "__main__":
    unittest.main()
