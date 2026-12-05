"""Tests verifying the real-dataset group-leakage hero demo end-to-end."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from tests._subprocess_env import build_subprocess_env

HERO_SCRIPT = Path("examples/hero_demo.py")
DATASET_PATH = Path("examples/data/parkinsons.csv")


class HeroDemoTests(unittest.TestCase):
    def test_parkinsons_dataset_present_with_subject_groups(self):
        import pandas as pd

        self.assertTrue(DATASET_PATH.is_file())
        df = pd.read_csv(DATASET_PATH)
        self.assertEqual(len(df), 195)
        self.assertIn("subject_id", df.columns)
        self.assertIn("status", df.columns)
        self.assertGreater(len(df), df["subject_id"].nunique())

    def test_hero_demo_runs_and_shows_leakage_drop(self):
        self.assertTrue(HERO_SCRIPT.is_file(), "Missing examples/hero_demo.py")
        proc = subprocess.run(
            [sys.executable, str(HERO_SCRIPT)],
            capture_output=True,
            text=True,
            env=build_subprocess_env(),
        )
        self.assertEqual(proc.returncode, 0, f"hero_demo failed:\n{proc.stderr}\n{proc.stdout}")
        out = proc.stdout
        self.assertIn("FAIL", out)
        self.assertIn("PASS", out)
        self.assertIn("subject_id", out)


if __name__ == "__main__":
    unittest.main()
