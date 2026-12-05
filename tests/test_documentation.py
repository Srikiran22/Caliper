import os
import re
import tomllib
import unittest
from pathlib import Path


class TestRepositoryDocumentation(unittest.TestCase):
    def test_readme_covers_core_sections_and_links(self):
        self.assertTrue(os.path.exists("README.md"), "README.md should exist")
        with open("README.md", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("Caliper", content)
        self.assertIn("## System architecture", content)
        self.assertIn("## Security and methodology controls", content)
        self.assertIn("## Quickstart", content)
        self.assertIn("### Docker quickstart", content)
        self.assertIn("docs/ARCHITECTURE.md", content)
        self.assertIn("docs/METHODOLOGY.md", content)
        self.assertIn("docs/reference/python-api.md", content)
        self.assertIn("docs/reference/cli.md", content)
        self.assertIn("docs/workbench/internal-api.md", content)
        self.assertIn("docs/API.md", content)
        self.assertIn("docs/BENCHMARKS.md", content)
        self.assertIn("overlap_hac_t", content)
        self.assertIn("29/80", content)
        self.assertIn("0/80", content)
        self.assertIn("docs/decisions/README.md", content)
        self.assertIn("SECURITY.md", content)
        for asset in (
            "assets/workbench-overview.png",
            "assets/ml-drift.png",
            "assets/signed-export.png",
        ):
            self.assertIn(asset, content)
            self.assertTrue(Path(asset).is_file(), f"{asset} should exist")

    def test_methodology_doc_exists_and_covers_core_methods(self):
        self.assertTrue(os.path.exists("docs/METHODOLOGY.md"), "docs/METHODOLOGY.md should exist")
        with open("docs/METHODOLOGY.md", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("Statistical and machine learning methodology", content)
        self.assertIn("Kolmogorov-Smirnov", content)
        self.assertIn("Benjamini-Hochberg", content)
        self.assertIn("Variance Inflation Factor", content)
        self.assertIn("Decision threshold optimization", content)

    def test_architecture_decision_records_present(self):
        decisions_dir = Path("docs/decisions")
        self.assertTrue((decisions_dir / "README.md").is_file(), "docs/decisions/README.md should exist")
        adrs = sorted(p for p in decisions_dir.glob("00*.md"))
        self.assertGreaterEqual(len(adrs), 5, "Expected at least 5 ADRs in docs/decisions/")
        for adr in adrs:
            text = adr.read_text(encoding="utf-8")
            self.assertIn("## Status", text, f"{adr.name} missing Status section")
            self.assertIn("## Context", text, f"{adr.name} missing Context section")
            self.assertIn("## Decision", text, f"{adr.name} missing Decision section")
            self.assertIn("## Consequences", text, f"{adr.name} missing Consequences section")
            self.assertIn("## Verification", text, f"{adr.name} missing Verification section")

    def test_all_internal_markdown_links_resolve(self):
        root = Path(__file__).resolve().parent.parent
        doc_files = [
            root / "README.md",
            root / "CONTRIBUTING.md",
            root / "SECURITY.md",
            root / "CHANGELOG.md",
            *sorted((root / "docs").rglob("*.md")),
        ]
        link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
        for doc_path in doc_files:
            lines = doc_path.read_text(encoding="utf-8").splitlines()
            in_fence = False
            for line_no, line in enumerate(lines, start=1):
                stripped = line.lstrip()
                if stripped.startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                for match in link_re.finditer(line):
                    raw_target = match.group(1).strip()
                    if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    rel_target = raw_target.split("#", 1)[0]
                    if not rel_target:
                        continue
                    resolved = (doc_path.parent / rel_target).resolve()
                    self.assertTrue(
                        resolved.exists(),
                        f"Broken internal link in {doc_path.relative_to(root)}:{line_no} -> {raw_target}",
                    )

    def test_changelog_matches_pyproject_version(self):
        root = Path(__file__).resolve().parent.parent
        pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        version = pyproject["project"]["version"]
        changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(version, "3.0.0")
        self.assertIn(f"## [{version}]", changelog)

    def test_split_api_and_architecture_ownership_docs_stay_aligned(self):
        root = Path(__file__).resolve().parent.parent
        arch = (root / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
        self.assertIn("src/caliper/io/limits.py", arch)
        self.assertIn("Standalone Headless SDK & CLI", arch)
        self.assertIn("Optional Source-Checkout Workbench", arch)

        sdk_api = (root / "docs" / "reference" / "python-api.md").read_text(encoding="utf-8")
        self.assertNotIn("utils/limits.py", sdk_api)
        self.assertIn("caliper.audit", sdk_api)

        wb_api = (root / "docs" / "workbench" / "internal-api.md").read_text(encoding="utf-8")
        self.assertIn("Internal / Unsupported Outside Workbench", wb_api)
        self.assertIn("workbench/ml/", wb_api)
        self.assertIn("workbench/config/", wb_api)

        cli_ref = (root / "docs" / "reference" / "cli.md").read_text(encoding="utf-8")
        self.assertIn("overlap_hac_t", cli_ref)
        self.assertIn("caliper-ui", cli_ref)


if __name__ == "__main__":
    unittest.main()
