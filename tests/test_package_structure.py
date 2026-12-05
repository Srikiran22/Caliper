import unittest
from pathlib import Path


class TestPackageStructure(unittest.TestCase):
    def test_root_and_package_naming(self):
        self.assertTrue(Path("app.py").is_file(), "app.py must be lowercase")
        self.assertTrue(Path("workbench").is_dir(), "workbench/ directory must be lowercase")
        self.assertTrue(Path("pages").is_dir(), "pages/ directory must be lowercase")
        for p in Path("workbench").rglob("*.py"):
            self.assertEqual(p.name, p.name.lower(), f"{p.name} must be lowercase")
        for p in Path("pages").glob("*.py"):
            self.assertEqual(p.name, p.name.lower(), f"{p.name} must be lowercase")

    def test_clean_imports(self):
        from workbench import config as paths
        from workbench.config import limits

        self.assertIsNotNone(limits.ResourcePolicy)
        self.assertIsNotNone(paths.DATASETS_DIR)
