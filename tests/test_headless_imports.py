"""Subprocess import-isolation tests proving headless core modules avoid Streamlit and cycles."""

from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path

from tests._subprocess_env import build_subprocess_env

SRC_CALIPER_DIR = Path(__file__).resolve().parent.parent / "src" / "caliper"

HEADLESS_MODULES = (
    "caliper",
    "caliper.audit",
    "caliper.cli",
    "caliper.io",
    "caliper.policy",
    "caliper.results",
    "workbench.config",
    "workbench.security",
    "workbench.data",
    "workbench.ml",
    "workbench.pdf",
)


class HeadlessImportIsolationTests(unittest.TestCase):
    def test_core_modules_import_without_streamlit(self):
        for mod_name in HEADLESS_MODULES:
            with self.subTest(module=mod_name):
                script = (
                    "import sys\n"
                    "class _BlockStreamlit:\n"
                    "    def find_spec(self, fullname, path=None, target=None):\n"
                    "        if fullname == 'streamlit' or fullname.startswith('streamlit.'):\n"
                    "            raise ImportError('streamlit blocked in headless test')\n"
                    "sys.meta_path.insert(0, _BlockStreamlit())\n"
                    f"import {mod_name}\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    env=build_subprocess_env(),
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Importing {mod_name} failed without streamlit:\n{proc.stderr}",
                )

    def test_caliper_io_and_workbench_data_import_standalone_without_circular_import(self):
        proc = subprocess.run(
            [sys.executable, "-c", "import caliper.io; import workbench.data"],
            capture_output=True,
            text=True,
            env=build_subprocess_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Standalone import caliper.io / workbench.data failed:\n{proc.stderr}",
        )

    def test_src_caliper_has_no_workbench_pages_ui_or_eager_data_imports(self):
        forbidden_always = {
            "utils",
            "workbench",
            "pages",
            "app",
            "streamlit",
            "plotly",
            "reportlab",
            "matplotlib",
            "statsmodels",
        }
        forbidden_top_level = {"pyarrow", "openpyxl", "xlrd", "pypdf"}

        for py_file in sorted(SRC_CALIPER_DIR.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel = py_file.relative_to(SRC_CALIPER_DIR.parent.parent)
            for node in ast.walk(tree):
                roots: list[str] = []
                if isinstance(node, ast.Import):
                    roots = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots = [node.module.split(".")[0]]
                for root in roots:
                    self.assertNotIn(root, forbidden_always, f"{rel} must not import {root}")

            for top_node in tree.body:
                roots = []
                if isinstance(top_node, ast.Import):
                    roots = [alias.name.split(".")[0] for alias in top_node.names]
                elif isinstance(top_node, ast.ImportFrom) and top_node.module:
                    roots = [top_node.module.split(".")[0]]
                for root in roots:
                    self.assertNotIn(
                        root,
                        forbidden_top_level,
                        f"{rel} must lazy-import optional dependency {root}",
                    )

    def test_all_caliper_modules_import_without_ui_or_optional_data_packages(self):
        blocked = (
            "streamlit",
            "plotly",
            "reportlab",
            "matplotlib",
            "statsmodels",
            "pyarrow",
            "openpyxl",
            "xlrd",
            "pypdf",
        )
        caliper_modules = []
        for py_file in sorted(SRC_CALIPER_DIR.rglob("*.py")):
            rel = py_file.relative_to(SRC_CALIPER_DIR.parent).with_suffix("")
            parts = list(rel.parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            elif parts[-1] == "__main__":
                continue
            caliper_modules.append(".".join(parts))

        for mod_name in caliper_modules:
            with self.subTest(module=mod_name):
                script = (
                    "import sys\n"
                    f"BLOCKED = {blocked!r}\n"
                    "class _BlockOptional:\n"
                    "    def find_spec(self, fullname, path=None, target=None):\n"
                    "        root = fullname.split('.')[0]\n"
                    "        if root in BLOCKED:\n"
                    "            raise ImportError(f'{root} blocked in isolated test')\n"
                    "sys.meta_path.insert(0, _BlockOptional())\n"
                    f"import {mod_name}\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    env=build_subprocess_env(),
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Importing {mod_name} failed without UI/data extras:\n{proc.stderr}",
                )

    def test_workbench_data_imports_without_pyarrow_or_openpyxl(self):
        script = (
            "import sys\n"
            "class _BlockData:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname.split('.')[0] in {'pyarrow', 'openpyxl', 'xlrd'}:\n"
            "            raise ImportError('data extra blocked')\n"
            "sys.meta_path.insert(0, _BlockData())\n"
            "import caliper.io.readers\n"
            "import workbench.data\n"
            "import workbench.data.readers\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=build_subprocess_env(),
        )
        self.assertEqual(proc.returncode, 0, f"workbench.data failed without pyarrow/openpyxl:\n{proc.stderr}")

    def test_verify_and_cli_import_without_heavy_ml_packages(self):
        heavy = ("pandas", "numpy", "scipy", "sklearn", "joblib")
        for target_stmt in (
            "from caliper.bundle import verify_bundle, generate_ed25519_keypair, load_keyring",
            "from caliper.release import release_check",
            "import caliper, caliper.cli; caliper.cli._build_parser()",
        ):
            with self.subTest(stmt=target_stmt):
                script = (
                    "import sys\n"
                    f"BLOCKED = {heavy!r}\n"
                    "class _BlockHeavy:\n"
                    "    def find_spec(self, fullname, path=None, target=None):\n"
                    "        if fullname.split('.')[0] in BLOCKED:\n"
                    "            raise ImportError(f'{fullname} blocked for lightweight path')\n"
                    "sys.meta_path.insert(0, _BlockHeavy())\n"
                    f"{target_stmt}\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    env=build_subprocess_env(),
                )
                self.assertEqual(proc.returncode, 0, f"{target_stmt} failed without heavy deps:\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
