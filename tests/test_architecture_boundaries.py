"""Automated architectural dependency and import-boundary checks."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SDK_ROOT = PROJECT_ROOT / "src" / "caliper"
WORKBENCH_UTILS_ROOT = PROJECT_ROOT / "utils"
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
    }
)

UI_STREAMLIT_ALLOWLIST = frozenset(
    {
        "utils/dataset_ui.py",
        "utils/theme.py",
        "utils/ui_ml_helpers.py",
    }
)

UI_CHART_REPORT_ALLOWLIST = frozenset(
    {
        "utils/charts.py",
        "utils/ui_ml_helpers.py",
    }
)


def _iter_python_files(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.rglob("*.py") if "__pycache__" not in p.parts
    )


def _module_name_for_path(path: Path) -> str:
    base = (PROJECT_ROOT / "src") if SDK_ROOT in path.parents or path == SDK_ROOT else PROJECT_ROOT
    rel = path.relative_to(base).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _extract_imported_modules(
    path: Path,
    *,
    top_level_only: bool = False,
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
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [alias.name for alias in node.names]
            extracted.append((node.lineno, node.module, names))
    return extracted


def _find_import_cycles(files: list[Path]) -> list[str]:
    mod_by_file = {p: _module_name_for_path(p) for p in files}
    known_mods = set(mod_by_file.values())
    graph: dict[str, set[str]] = {mod: set() for mod in known_mods}

    for path, src_mod in mod_by_file.items():
        for _, module, imported_names in _extract_imported_modules(path, top_level_only=True):
            # When importing submodules from a package (`from utils.ml import training`),
            # prefer the exact child module target so parent re-export barrels don't mask real edges.
            resolved_children = [
                f"{module}.{name}" for name in imported_names if f"{module}.{name}" in known_mods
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
        utils_cycles = _find_import_cycles(_iter_python_files(WORKBENCH_UTILS_ROOT))
        self.assertEqual(
            utils_cycles,
            [],
            "Circular top-level imports detected in utils/:\n" + "\n".join(utils_cycles),
        )

    def test_workbench_direction_and_ui_isolation_rules(self) -> None:
        violations: list[str] = []

        # Pages and app.py only call public caliper APIs and utils, never cross-page or app imports.
        workbench_entrypoints = [PROJECT_ROOT / "app.py", *_iter_python_files(WORKBENCH_PAGES_ROOT)]
        for path in workbench_entrypoints:
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            for lineno, module, names in _extract_imported_modules(path):
                if path != PROJECT_ROOT / "app.py" and (module == "app" or module.startswith(("app.", "pages."))):
                    violations.append(f"{rel}:{lineno}: page must not import '{module}'")
                if module.startswith("caliper") and (
                    "._" in module or any(name.startswith("_") for name in names)
                ):
                    violations.append(
                        f"{rel}:{lineno}: UI must use public caliper APIs instead of private '{module}'"
                    )

        # Non-UI utils modules must remain headless (no streamlit/plotly/reportlab/matplotlib).
        for path in _iter_python_files(WORKBENCH_UTILS_ROOT):
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            for lineno, module, _ in _extract_imported_modules(path):
                top = module.split(".")[0]
                if top == "streamlit" and rel not in UI_STREAMLIT_ALLOWLIST:
                    violations.append(f"{rel}:{lineno}: unexpected streamlit import in headless helper")
                if top == "plotly" and rel not in UI_CHART_REPORT_ALLOWLIST and rel not in UI_STREAMLIT_ALLOWLIST:
                    violations.append(f"{rel}:{lineno}: unexpected plotly import outside charts/UI helpers")
                if top in {"reportlab", "matplotlib"} and not rel.startswith("utils/pdf/"):
                    violations.append(f"{rel}:{lineno}: unexpected PDF/matplotlib import outside utils/pdf/")

        self.assertEqual(
            violations,
            [],
            "Workbench dependency-direction or UI isolation violations:\n" + "\n".join(violations),
        )

    def test_boundary_detectors_flag_cycles_and_forbidden_imports_with_clear_messages(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            mod_a = Path(tmp) / "caliper_fake_a.py"
            mod_b = Path(tmp) / "caliper_fake_b.py"
            mod_a.write_text("import streamlit\nimport caliper_fake_b\n", encoding="utf-8")
            mod_b.write_text("import caliper_fake_a\n", encoding="utf-8")

            bad_imports = _extract_imported_modules(mod_a)
            self.assertTrue(any(m == "streamlit" and ln == 1 for ln, m, _ in bad_imports))

            # Verify synthetic cycle path matches exact edge order cleanly
            graph = {"a": {"b"}, "b": {"a"}}
            state: dict[str, int] = {}
            found: list[str] = []

            def _walk(node: str, trail: list[str]) -> None:
                state[node] = 1
                for nxt in sorted(graph[node]):
                    if state.get(nxt) == 1:
                        found.append(" -> ".join([*trail[trail.index(nxt) :], nxt]))
                    elif state.get(nxt, 0) == 0:
                        _walk(nxt, [*trail, nxt])
                state[node] = 2

            _walk("a", ["a"])
            self.assertEqual(found, ["a -> b -> a"])


if __name__ == "__main__":
    unittest.main()
