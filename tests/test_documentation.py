import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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
        self.assertIn("docs/index.md", content)
        self.assertIn("docs/ARCHITECTURE.md", content)
        self.assertIn("docs/METHODOLOGY.md", content)
        self.assertIn("docs/reference/python-api.md", content)
        self.assertIn("docs/reference/cli.md", content)
        self.assertIn("docs/reference/configuration.md", content)
        self.assertIn("docs/workbench/internal-api.md", content)
        self.assertIn("docs/BENCHMARKS.md", content)
        self.assertIn("overlap_hac_t", content)
        self.assertIn("35/96", content)
        self.assertIn("0/96", content)
        self.assertIn("docs/decisions/README.md", content)
        self.assertIn("SECURITY.md", content)
        self.assertIn("examples/README.md", content)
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
        doc_files = [
            ROOT / "README.md",
            ROOT / "CONTRIBUTING.md",
            ROOT / "SECURITY.md",
            ROOT / "CHANGELOG.md",
            *sorted((ROOT / "docs").rglob("*.md")),
            *sorted((ROOT / "examples").rglob("*.md")),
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
                        f"Broken internal link in {doc_path.relative_to(ROOT)}:{line_no} -> {raw_target}",
                    )

    def test_changelog_matches_pyproject_version(self):
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        version = pyproject["project"]["version"]
        changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(version, "3.0.0")
        self.assertIn(f"## [{version}]", changelog)

    def test_split_api_and_architecture_ownership_docs_stay_aligned(self):
        arch = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
        self.assertIn("src/caliper/io/limits.py", arch)
        self.assertIn("Standalone Headless SDK & CLI", arch)
        self.assertIn("Optional Source-Checkout Workbench", arch)

        sdk_api = (ROOT / "docs" / "reference" / "python-api.md").read_text(encoding="utf-8")
        self.assertNotIn("utils/limits.py", sdk_api)
        self.assertIn("::: caliper.audit", sdk_api)
        for mod in (
            "::: caliper.results",
            "::: caliper.policy",
            "::: caliper.io.readers",
            "::: caliper.splitting.strategies",
            "::: caliper.evaluation.runner",
            "::: caliper.drift.runner",
            "::: caliper.bundle.verify",
            "::: caliper.release",
        ):
            self.assertIn(mod, sdk_api)

        wb_api = (ROOT / "docs" / "workbench" / "internal-api.md").read_text(encoding="utf-8")
        self.assertIn("Internal / Unsupported Outside Workbench", wb_api)
        self.assertIn("workbench/ml/", wb_api)
        self.assertIn("workbench/config/", wb_api)

        cli_ref = (ROOT / "docs" / "reference" / "cli.md").read_text(encoding="utf-8")
        self.assertIn("overlap_hac_t", cli_ref)
        self.assertIn("caliper-ui", cli_ref)

        from caliper.cli import _build_parser

        parser = _build_parser()
        for action in parser._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict):
                for subcmd in action.choices:
                    self.assertIn(f"caliper {subcmd}", cli_ref)

        schemas_doc = (ROOT / "docs" / "reference" / "schemas.md").read_text(encoding="utf-8")
        for schema_path in sorted((ROOT / "src" / "caliper" / "schemas").glob("*.json")):
            self.assertIn(schema_path.name, schemas_doc)

    def test_testing_doc_lists_all_test_modules_and_policy_metrics_match_code(self):
        import importlib

        from caliper import policy as policy_mod

        testing_doc = (ROOT / "docs" / "developer" / "testing.md").read_text(encoding="utf-8")
        for test_file in sorted((ROOT / "tests").glob("test_*.py")):
            self.assertIn(f"tests/{test_file.name}", testing_doc)

        config_doc = (ROOT / "docs" / "reference" / "configuration.md").read_text(encoding="utf-8")
        metrics_doc = (ROOT / "docs" / "how-to" / "custom-evaluation-metrics.md").read_text(encoding="utf-8")
        for metric_set in (
            policy_mod._ALLOWED_EVAL_METRICS,
            policy_mod._ALLOWED_SLICE_METRICS,
            policy_mod._ALLOWED_THRESHOLD_METRICS,
        ):
            for metric_name in metric_set:
                pattern = rf'(?:`|"){re.escape(metric_name)}(?:`|")'
                self.assertRegex(config_doc, pattern)
                self.assertRegex(metrics_doc, pattern)

        wb_checks = {
            "workbench.data.batch": ("merge_frames",),
            "workbench.ml.contracts": (
                "ModelEvaluationMetrics",
                "ModelArtifactBundle",
                "MODEL_BUNDLE_VERSION",
                "ML_MAX_TRAIN_CELLS",
                "MAX_MODEL_FILE_SIZE",
            ),
            "workbench.ml.evaluation": (
                "evaluate_classification",
                "evaluate_regression",
                "_run_cv_metrics",
                "_collect_expanding_oof_proba",
            ),
            "workbench.ml.features": (
                "detect_problem_type",
                "is_likely_id_column",
                "coerce_and_validate_inference_features",
            ),
            "workbench.ml.thresholds": (
                "evaluate_threshold_metrics",
                "apply_binary_threshold",
                "infer_default_positive_class",
                "resolve_positive_class",
            ),
            "workbench.ml.training": ("train_and_evaluate_model",),
            "workbench.ml.inference": ("predict_with_model", "detect_inference_category_drift"),
            "workbench.ml.export": ("generate_standalone_inference_code",),
            "workbench.data.drift": ("benjamini_hochberg_correction", "schema_diff", "column_drift_rows"),
        }
        wb_api = (ROOT / "docs" / "workbench" / "internal-api.md").read_text(encoding="utf-8")
        for mod_name, symbols in wb_checks.items():
            mod = importlib.import_module(mod_name)
            for sym in symbols:
                self.assertIn(sym, wb_api)
                self.assertTrue(hasattr(mod, sym), f"{mod_name}.{sym} missing from module")

    def test_mkdocs_strict_build_passes_when_installed(self):
        if importlib.util.find_spec("mkdocs") is None:
            self.skipTest("mkdocs not installed in environment")
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", tmp],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"mkdocs build --strict failed:\n{proc.stdout}\n{proc.stderr}",
            )

    def test_curated_examples_execute_cleanly(self):
        for rel_script in (
            "examples/temporal_evaluation_walkthrough.py",
            "examples/drift_and_bundle_workflow.py",
        ):
            with self.subTest(script=rel_script):
                proc = subprocess.run(
                    [sys.executable, str(ROOT / rel_script)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"{rel_script} failed:\n{proc.stdout}\n{proc.stderr}",
                )

    def test_documentation_python_and_cli_snippets_execute(self):
        fence_re = re.compile(r"```(python|bash)\n(.*?)```", re.DOTALL)

        def _extract(rel_doc: str, lang: str) -> list[str]:
            txt = (ROOT / rel_doc).read_text(encoding="utf-8")
            return [code for flang, code in fence_re.findall(txt) if flang == lang]

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "examples" / "data").mkdir(parents=True)
            (work / "examples" / "ci_release_gate").mkdir(parents=True)
            shutil.copy2(
                ROOT / "examples" / "data" / "parkinsons.csv",
                work / "examples" / "data" / "parkinsons.csv",
            )
            shutil.copy2(
                ROOT / "examples" / "ci_release_gate" / "caliper.toml",
                work / "examples" / "ci_release_gate" / "caliper.toml",
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

            # Execute standalone/chained Python tutorial snippets directly against live SDK
            py_snippets = {
                "leakage-detection": "\n".join(_extract("docs/tutorials/leakage-detection.md", "python")),
                "grouped-and-temporal-validation": "\n".join(
                    _extract("docs/tutorials/grouped-and-temporal-validation.md", "python")
                ),
                "calibration-and-slices": _extract("docs/tutorials/calibration-and-slices.md", "python")[0],
                "drift-detection": "\n".join(_extract("docs/tutorials/drift-detection.md", "python")),
            }
            for name, code in py_snippets.items():
                with self.subTest(python_snippet=name):
                    proc = subprocess.run(
                        [sys.executable, "-c", code],
                        cwd=work,
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(proc.returncode, 0, f"Snippet {name} failed:\n{proc.stdout}\n{proc.stderr}")

            # Execute verifiable CLI commands from quickstart & tutorials
            cli_blocks = [
                _extract("docs/getting-started/quickstart.md", "bash")[1],
                _extract("docs/tutorials/grouped-and-temporal-validation.md", "bash")[0],
                _extract("docs/tutorials/calibration-and-slices.md", "bash")[0],
            ]
            for idx, block in enumerate(cli_blocks):
                joined = block.replace("\\\n", " ")
                for raw_line in joined.splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or not line.startswith("caliper "):
                        continue
                    tokens = shlex.split(line)
                    with self.subTest(cli_block=idx, cmd=tokens[1]):
                        proc = subprocess.run(
                            [sys.executable, "-m", "caliper", *tokens[1:]],
                            cwd=work,
                            env=env,
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(proc.returncode, 0, f"CLI snippet failed ({line}):\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
