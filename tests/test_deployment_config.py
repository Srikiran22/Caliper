import unittest
from pathlib import Path


class TestDeploymentConfig(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent.parent

    def test_dockerfile_is_genuine_multistage_and_non_root(self):
        df_path = self.root / "Dockerfile"
        self.assertTrue(df_path.is_file(), "Dockerfile should exist")
        content = df_path.read_text(encoding="utf-8")
        self.assertIn("AS builder", content)
        self.assertIn("AS runner", content)
        self.assertIn("USER appuser", content)
        self.assertIn("app.py", content)
        self.assertNotIn("App.py", content)
        self.assertIn("HEALTHCHECK", content)

    def test_dockerignore_excludes_data_and_artifacts(self):
        di_path = self.root / ".dockerignore"
        self.assertTrue(di_path.is_file(), ".dockerignore should exist")
        content = di_path.read_text(encoding="utf-8")
        self.assertIn(".venv", content)
        self.assertIn(".git", content)
        self.assertIn("datasets", content)
        self.assertIn("models", content)
        self.assertIn("reports", content)

    def test_docker_compose_references_caliper(self):
        dc_path = self.root / "docker-compose.yml"
        self.assertTrue(dc_path.is_file(), "docker-compose.yml should exist")
        content = dc_path.read_text(encoding="utf-8")
        self.assertIn("caliper", content)
        self.assertIn("image: caliper:latest", content)
        self.assertIn("healthcheck", content)

    def test_github_actions_ci_workflow_configured(self):
        ci_path = self.root / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.is_file(), ".github/workflows/ci.yml should exist")
        content = ci_path.read_text(encoding="utf-8")
        self.assertIn("lint-and-types:", content)
        self.assertIn("tests:", content)
        self.assertIn("docs:", content)
        self.assertIn("cross-platform:", content)
        self.assertIn("windows-latest", content)
        self.assertIn("ubuntu-latest", content)
        self.assertNotIn("macos-latest", content)
        self.assertIn("docker-build:", content)
        self.assertIn("ruff check", content)
        self.assertIn("ruff format --check", content)
        self.assertIn("mypy workbench", content)
        self.assertIn("test_architecture_boundaries.py", content)
        self.assertIn("pytest", content)
        self.assertIn("--cov=workbench", content)
        self.assertIn("--cov=src/caliper", content)
        self.assertIn("--cov-fail-under=80", content)
        self.assertIn(".[all,dev]", content)
        self.assertIn("src/caliper benchmarks", content)
        self.assertIn("examples/ci_release_gate/run_release_gate.py", content)
        self.assertIn("3.11", content)
        self.assertIn("3.12", content)
        self.assertIn("3.13", content)
        self.assertTrue((self.root / ".gitattributes").is_file(), ".gitattributes should exist")
        self.assertIn("contents: read", content)
        self.assertIn("persist-credentials: false", content)
        uses_lines = [line.strip() for line in content.splitlines() if line.strip().startswith("uses:")]
        self.assertGreaterEqual(len(uses_lines), 5)
        for line in uses_lines:
            self.assertRegex(line, r"@[0-9a-f]{40}(\s+#.*)?$", f"Action must be SHA-pinned: {line}")
        self.assertTrue((self.root / ".github" / "dependabot.yml").is_file(), ".github/dependabot.yml should exist")
        self.assertTrue((self.root / ".github" / "CODEOWNERS").is_file(), ".github/CODEOWNERS should exist")
        self.assertTrue((self.root / ".github" / "PULL_REQUEST_TEMPLATE.md").is_file())
        self.assertTrue((self.root / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml").is_file())
        self.assertTrue((self.root / ".github" / "ISSUE_TEMPLATE" / "audit_false_positive.yml").is_file())
        self.assertTrue((self.root / ".github" / "ISSUE_TEMPLATE" / "external_evaluation_feedback.yml").is_file())
        self.assertTrue((self.root / "MANIFEST.in").is_file())
        self.assertTrue((self.root / "CITATION.cff").is_file(), "CITATION.cff should exist")
        self.assertTrue((self.root / ".env.example").is_file(), ".env.example should exist")
        self.assertTrue((self.root / "Makefile").is_file(), "Makefile should exist")

    def test_release_and_docs_workflows_are_trusted_publishing_and_pinned(self):
        rel_path = self.root / ".github" / "workflows" / "release.yml"
        docs_path = self.root / ".github" / "workflows" / "docs.yml"
        self.assertTrue(rel_path.is_file(), "release.yml must exist")
        self.assertTrue(docs_path.is_file(), "docs.yml must exist")

        rel = rel_path.read_text(encoding="utf-8")
        docs = docs_path.read_text(encoding="utf-8")
        for txt in (rel, docs):
            uses_lines = [line.strip() for line in txt.splitlines() if line.strip().startswith("uses:")]
            self.assertGreaterEqual(len(uses_lines), 2)
            for line in uses_lines:
                self.assertRegex(line, r"@[0-9a-f]{40}(\s+#.*)?$", f"Action must be SHA-pinned: {line}")
            self.assertNotIn("PYPI_API_TOKEN", txt)
            self.assertNotIn("TEST_PYPI_API_TOKEN", txt)

        self.assertIn("id-token: write", rel)
        self.assertIn("attest-build-provenance", rel)
        self.assertIn("gh-action-pypi-publish", rel)
        self.assertIn("packaging.version", rel)
        self.assertIn("is_prerelease", rel)
        self.assertIn("needs.build-and-verify.outputs.is_prerelease == 'false'", rel)
        self.assertIn("needs.build-and-verify.outputs.is_prerelease == 'true'", rel)
        self.assertNotIn("contains(github.ref_name, '-')", rel)
        self.assertNotIn("'-' in ver", rel)
        self.assertIn("twine check --strict", rel)

        self.assertIn("mkdocs build --strict", docs)
        self.assertIn("mike deploy --push", docs)

    def test_start_script_moved_to_scripts(self):
        self.assertFalse((self.root / "start.bat").exists(), "root start.bat should be moved to scripts/start.bat")
        self.assertTrue((self.root / "scripts" / "start.bat").is_file(), "scripts/start.bat should exist")

    def test_pyproject_ships_lean_caliper_package_without_ui_or_top_level_utils(self):
        import tomllib

        data = tomllib.loads((self.root / "pyproject.toml").read_text(encoding="utf-8"))
        core_deps = [d.lower() for d in data["project"]["dependencies"]]
        for forbidden in (
            "streamlit",
            "plotly",
            "reportlab",
            "matplotlib",
            "statsmodels",
            "pyarrow",
            "openpyxl",
            "xlrd",
        ):
            self.assertFalse(
                any(dep.startswith(forbidden) for dep in core_deps),
                f"Core dependencies must not include {forbidden}: {core_deps}",
            )
        extras = data["project"]["optional-dependencies"]
        for extra_name in ("data", "ui", "report", "security", "dev", "all"):
            self.assertIn(extra_name, extras)
        self.assertIn("jsonschema", " ".join(extras["dev"]).lower())
        self.assertIn("keywords", data["project"])
        self.assertIn("urls", data["project"])

        pkg_find = data["tool"]["setuptools"]["packages"]["find"]
        self.assertEqual(pkg_find["where"], ["src"])
        self.assertEqual(pkg_find["include"], ["caliper*"])
        self.assertNotIn("py-modules", data["tool"]["setuptools"])
        pkg_data = data["tool"]["setuptools"]["package-data"]["caliper"]
        self.assertIn("schemas/*.json", pkg_data)
        self.assertIn("py.typed", pkg_data)
        self.assertTrue((self.root / "src" / "caliper" / "py.typed").is_file())

        # Verify requirements.txt stays strictly synchronized with pyproject.toml [dependencies] + [all]
        req_lines = []
        for raw_line in (self.root / "requirements.txt").read_text(encoding="utf-8").splitlines():
            stripped = raw_line.split("#", 1)[0].strip()
            if stripped:
                req_lines.append(stripped)
        expected_reqs = [*data["project"]["dependencies"], *extras["all"]]
        self.assertEqual(sorted(req_lines), sorted(expected_reqs))

        dockerfile = (self.root / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("/app/src", dockerfile)

    def test_lockfile_header_matches_makefile_and_no_broad_warning_suppression(self):
        import tomllib

        makefile = (self.root / "Makefile").read_text(encoding="utf-8")
        lock_head = "\n".join((self.root / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()[:4])
        canonical_cmd = "uv pip compile --python-version 3.11 --extra all pyproject.toml -o requirements-lock.txt"
        self.assertIn(canonical_cmd, makefile)
        self.assertIn(canonical_cmd, lock_head)

        data = tomllib.loads((self.root / "pyproject.toml").read_text(encoding="utf-8"))
        filters = data["tool"]["pytest"]["ini_options"].get("filterwarnings", [])
        self.assertNotIn("ignore::DeprecationWarning", filters)
        self.assertNotIn("ignore::UserWarning", filters)


if __name__ == "__main__":
    unittest.main()
