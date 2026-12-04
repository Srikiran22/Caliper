"""Subprocess import-isolation tests proving headless core modules avoid Streamlit and cycles."""

from __future__ import annotations

import subprocess
import sys
import unittest

HEADLESS_MODULES = (
    "caliper",
    "caliper.audit",
    "caliper.cli",
    "caliper.policy",
    "caliper.results",
    "utils.checks",
    "utils.limits",
    "utils.paths",
    "utils.parsing",
    "utils.ml",
    "utils.model_security",
    "utils.compare_logic",
    "utils.quality",
    "utils.eda_logic",
    "utils.feature_engineering",
    "utils.pdf",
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
                proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Importing {mod_name} failed without streamlit:\n{proc.stderr}",
                )

    def test_utils_parsing_imports_standalone_without_circular_import(self):
        proc = subprocess.run([sys.executable, "-c", "import utils.parsing"], capture_output=True, text=True)
        self.assertEqual(
            proc.returncode,
            0,
            f"Standalone import utils.parsing failed:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
