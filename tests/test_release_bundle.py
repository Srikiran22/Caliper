"""Tests for Ed25519 bundles, canary tamper rejection, model cards, and release check."""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from caliper.audit import audit_to_dict, run_audit
from caliper.bundle import (
    BundleVerificationError,
    add_key_to_keyring,
    build_manifest_payload,
    canonical_json_bytes,
    generate_ed25519_keypair,
    load_model,
    package_bundle,
    verify_bundle,
)
from caliper.evaluation import evaluate
from caliper.policy import EvaluationPolicy, load_release_policy
from caliper.release import release_check
from tests._subprocess_env import build_subprocess_env

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _touch_canary(canary_path_str: str) -> str:
    Path(canary_path_str).write_text("CANARY_TRIGGERED\n", encoding="utf-8")
    return "loaded"


class _CanaryPicklePayload:
    """Pickle payload whose deserialization touches a canary file on disk."""

    def __init__(self, canary_path: str) -> None:
        self.canary_path = canary_path

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (_touch_canary, (self.canary_path,))


def _write_clean_evidence(
    work_dir: Path, *, min_cal_positives: int = 10, min_slice_rows: int = 10
) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(42)
    n = 180
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logits = 1.6 * x1 - 0.8 * x2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(int)
    df = pd.DataFrame(
        {
            "grp": [f"g{i // 3}" for i in range(n)],
            "cohort": np.where(np.arange(n) % 2 == 0, "A", "B"),
            "x1": x1,
            "x2": x2,
            "target": y,
        }
    )

    train_df = df.iloc[:120].reset_index(drop=True)
    test_df = df.iloc[120:].reset_index(drop=True)
    audit_res = run_audit(train_df, test_df, group_col="grp", target_col="target")
    audit_doc = audit_to_dict(audit_res, train_rows=len(train_df), test_rows=len(test_df), include_timestamp=False)
    audit_path = work_dir / "audit.json"
    audit_path.write_text(json.dumps(audit_doc, indent=2), encoding="utf-8")

    eval_rep = evaluate(
        df,
        target_col="target",
        strategy="group",
        group_col="grp",
        model="logistic_regression",
        policy=EvaluationPolicy(
            min_calibration_positives=min_cal_positives,
            max_ece=0.35,
            min_slice_rows=min_slice_rows,
            min_slice_fraction=0.05,
            max_worst_slice_gap=0.50,
            slice_cols=("cohort",),
        ),
        seed=42,
        include_timestamp=False,
    )
    eval_path = work_dir / "evaluation.json"
    eval_path.write_text(json.dumps(eval_rep.to_dict(include_timestamp=False), indent=2), encoding="utf-8")

    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(random_state=42).fit(train_df[["x1", "x2"]], train_df["target"])
    model_path = work_dir / "model.joblib"
    joblib.dump(clf, model_path)
    return audit_path, eval_path, model_path


class Phase5ReleaseBundleTests(unittest.TestCase):
    def test_release_policy_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "caliper.toml"
            p.write_text(
                "[release]\n"
                'required_checks = ["group_leakage", "artifact_signature"]\n'
                "require_signature = false\n"
                "fail_on_warning = true\n"
                "inconclusive_exit_code = 4\n",
                encoding="utf-8",
            )
            pol = load_release_policy(p)
            self.assertEqual(pol.required_checks, ("group_leakage", "artifact_signature"))
            self.assertFalse(pol.require_signature)
            self.assertTrue(pol.fail_on_warning)
            self.assertEqual(pol.inconclusive_exit_code, 4)

            bad = Path(tmp) / "bad.toml"
            bad.write_text("[release]\ninconclusive_exit_code = 99\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_release_policy(bad)

    def test_canonical_manifest_rfc8785_determinism(self) -> None:
        a = {"b": 1.0, "a": {"z": -0.0, "y": "hello"}}
        b = {"a": {"y": "hello", "z": 0}, "b": 1}
        self.assertEqual(canonical_json_bytes(a), canonical_json_bytes(b))
        self.assertEqual(canonical_json_bytes(a), b'{"a":{"y":"hello","z":0},"b":1}')

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "bundle"
            tdir.mkdir()
            (tdir / "alpha.txt").write_text("abc", encoding="utf-8")
            (tdir / "beta.json").write_text('{"k":1}\n', encoding="utf-8")
            payload = build_manifest_payload(tdir, key_id="k1", include_timestamp=False)
            self.assertEqual(payload["schema_version"], "1.1")
            m1 = canonical_json_bytes(payload)
            m2 = canonical_json_bytes(build_manifest_payload(tdir, key_id="k1", include_timestamp=False))
            self.assertEqual(m1, m2)

    def test_rfc8785_official_vectors_and_legacy_v1_verification_compatibility(self) -> None:
        from caliper.bundle.signing import sign_manifest_bytes

        # 1. Official RFC 8785 Section 3.2.2.3 & 3.2.3 number, exponent, and UTF-16 sorting vectors
        self.assertEqual(canonical_json_bytes({"pos": 0.0, "neg": -0.0, "int": 0}), b'{"int":0,"neg":0,"pos":0}')
        self.assertEqual(
            canonical_json_bytes({"e6": 1e-6, "e7": 1e-7, "e20": 1e20, "e21": 1e21, "tiny": 4.9406564584124654e-324}),
            b'{"e20":100000000000000000000,"e21":1e+21,"e6":0.000001,"e7":1e-7,"tiny":5e-324}',
        )

        # RFC 8785 Section 3.2.3 Unicode UTF-16 code-unit sort puts \U0001f600 (D83D DE00) BEFORE \ufb00 (FB00)
        unicode_obj = {
            "\u20ac": "Euro",
            "\r": "CR",
            "\ufb00": "ff",
            "\U0001f600": "Emoji",
            "\u0080": "Ctrl",
            "\u00f6": "o-umlaut",
            "1": "One",
        }
        parsed_keys = list(json.loads(canonical_json_bytes(unicode_obj).decode("utf-8")).keys())
        self.assertEqual(parsed_keys, ["\r", "1", "\u0080", "\u00f6", "\u20ac", "\U0001f600", "\ufb00"])

        # Non-string keys, colliding keys, and non-finite numbers must reject cleanly
        for bad_obj in (
            {1: "a"},
            {1: "a", "1": "b"},
            {True: "yes", "True": "also"},
            {"bad": float("nan")},
            {"bad": float("inf")},
            {"bad": float("-inf")},
        ):
            with self.assertRaises((ValueError, TypeError)):
                canonical_json_bytes(bad_obj)

        # 2. Signed legacy schema_version="1.0" manifests still verify via separate compatibility path,
        # while schema_version="1.1" rejects non-RFC8785 canonicalization and duplicate JSON keys.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_p, eval_p, model_p = _write_clean_evidence(root)
            priv_p = root / "keys" / "compat.pem"
            kr_p = root / "keyring.json"
            generate_ed25519_keypair("compat-k1", priv_p, keyring_path=kr_p)

            from caliper.bundle.signing import load_private_signing_key

            priv_key = load_private_signing_key(priv_p)
            legacy_bundle = root / "legacy_v1_bundle"
            package_bundle(
                legacy_bundle,
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=model_p,
                private_key_path=priv_p,
                key_id="compat-k1",
                include_timestamp=False,
            )

            # Craft a historical schema_version="1.0" manifest using old codepoint sort + Python float format
            v1_payload = build_manifest_payload(legacy_bundle, key_id="compat-k1", include_timestamp=False)
            v1_payload["schema_version"] = "1.0"
            v1_payload["legacy_ext"] = {"exponent": 1e-6, "\ufb00": 1, "\U0001f600": 2}
            legacy_bytes = json.dumps(
                {k: v1_payload[k] for k in sorted(v1_payload)},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            # Confirm legacy_bytes is genuinely NOT RFC 8785 bytes
            self.assertNotEqual(legacy_bytes, canonical_json_bytes(v1_payload))
            (legacy_bundle / "manifest.json").write_bytes(legacy_bytes)
            (legacy_bundle / "manifest.sig").write_bytes(
                sign_manifest_bytes(legacy_bytes, priv_key, key_id="compat-k1")
            )

            v1_rep = verify_bundle(legacy_bundle, keyring_path=kr_p, include_timestamp=False)
            self.assertTrue(v1_rep.passed, msg=v1_rep.error)
            self.assertEqual(v1_rep.exit_code, 0)

            # Mutating schema_version to "1.1" on those non-RFC8785 bytes MUST fail even if re-signed
            v1_payload["schema_version"] = "1.1"
            bad_v11_bytes = json.dumps(
                v1_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            (legacy_bundle / "manifest.json").write_bytes(bad_v11_bytes)
            (legacy_bundle / "manifest.sig").write_bytes(
                sign_manifest_bytes(bad_v11_bytes, priv_key, key_id="compat-k1")
            )
            bad_rep = verify_bundle(legacy_bundle, keyring_path=kr_p, include_timestamp=False)
            self.assertFalse(bad_rep.passed)
            self.assertEqual(bad_rep.exit_code, 4)

            # Duplicate JSON keys inside manifest.json must be rejected
            dup_raw = (
                b'{"canonicalization":"RFC8785","files":[],"files":[],"hash_algorithm":"sha256",'
                b'"schema_version":"1.1","signing":{"algorithm":null,"key_id":null}}'
            )
            (legacy_bundle / "manifest.json").write_bytes(dup_raw)
            dup_rep = verify_bundle(legacy_bundle, require_signature=False, include_timestamp=False)
            self.assertFalse(dup_rep.passed)
            self.assertEqual(dup_rep.exit_code, 4)

    def test_canary_payload_never_deserialized_on_tamper_or_bad_key(self) -> None:
        env = build_subprocess_env()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canary_file = root / "canary_executed.txt"
            audit_p, eval_p, _ = _write_clean_evidence(root)

            # Save canary pickle as model.joblib
            canary_model = root / "canary_model.joblib"
            joblib.dump(_CanaryPicklePayload(str(canary_file)), canary_model)

            priv_p = root / "keys" / "prod.pem"
            kr_p = root / "trusted-keys.json"
            entry = generate_ed25519_keypair("prod-2026", priv_p, keyring_path=kr_p)

            bundle_dir = root / "release_bundle"
            package_bundle(
                bundle_dir,
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=canary_model,
                private_key_path=priv_p,
                key_id="prod-2026",
                include_timestamp=False,
            )

            # Delete private key to verify offline verification with ONLY public keyring
            priv_p.unlink()
            ver_ok = verify_bundle(bundle_dir, keyring_path=kr_p, include_timestamp=False)
            self.assertTrue(ver_ok.passed)
            self.assertEqual(ver_ok.exit_code, 0)
            self.assertFalse(canary_file.exists())

            # 1-byte flip in model.joblib -> CLI verify exits 4 and load_model refuses BEFORE canary runs
            raw_model = bytearray((bundle_dir / "model.joblib").read_bytes())
            raw_model[-1] ^= 0x01
            (bundle_dir / "model.joblib").write_bytes(bytes(raw_model))

            p_tamper = subprocess.run(
                [sys.executable, "-m", "caliper", "verify", str(bundle_dir), "--keyring", str(kr_p), "--json"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_tamper.returncode, 4, msg=p_tamper.stderr + p_tamper.stdout)
            with self.assertRaises(BundleVerificationError):
                load_model(bundle_dir, keyring=kr_p)
            self.assertFalse(canary_file.exists(), "Tampered model must NEVER be deserialized!")

            # Restore model.joblib, tamper 1 byte in audit.json -> still rejected before model load
            (bundle_dir / "model.joblib").write_bytes(canary_model.read_bytes())
            audit_bytes = bytearray((bundle_dir / "audit.json").read_bytes())
            audit_bytes[0] = ord(" ") if audit_bytes[0] != ord(" ") else ord("\n")
            (bundle_dir / "audit.json").write_bytes(bytes(audit_bytes))
            ver_audit_tamper = verify_bundle(bundle_dir, keyring_path=kr_p)
            self.assertFalse(ver_audit_tamper.passed)
            self.assertEqual(ver_audit_tamper.exit_code, 4)
            self.assertFalse(canary_file.exists())

            # Restore audit.json, test revoked / expired / unknown keyring states
            (bundle_dir / "audit.json").write_bytes(audit_p.read_bytes())
            revoked_kr = root / "revoked-keys.json"
            add_key_to_keyring(
                revoked_kr,
                type(entry)(
                    key_id=entry.key_id,
                    public_key_b64=entry.public_key_b64,
                    revoked=True,
                ),
            )
            self.assertEqual(verify_bundle(bundle_dir, keyring_path=revoked_kr).exit_code, 4)

            expired_kr = root / "expired-keys.json"
            add_key_to_keyring(
                expired_kr,
                type(entry)(
                    key_id=entry.key_id,
                    public_key_b64=entry.public_key_b64,
                    not_after="2020-01-01T00:00:00Z",
                ),
            )
            self.assertEqual(
                verify_bundle(
                    bundle_dir,
                    keyring_path=expired_kr,
                    now=datetime.datetime(2026, 12, 5, tzinfo=datetime.UTC),
                ).exit_code,
                4,
            )

            other_kr = root / "other-keys.json"
            generate_ed25519_keypair("other-key", root / "keys" / "other.pem", keyring_path=other_kr)
            self.assertEqual(verify_bundle(bundle_dir, keyring_path=other_kr).exit_code, 4)
            self.assertFalse(canary_file.exists())

    def test_load_model_legacy_trusted_flag_and_verified_bundle_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_p, eval_p, model_p = _write_clean_evidence(root)
            priv_p = root / "keys" / "sign.pem"
            kr_p = root / "keyring.json"
            generate_ed25519_keypair("k1", priv_p, keyring_path=kr_p)

            # Legacy file refused unless trusted=True
            with self.assertRaises(BundleVerificationError):
                load_model(model_p)
            with self.assertLogs("caliper.bundle", level="WARNING"):
                legacy_loaded = load_model(model_p, trusted=True)
            self.assertTrue(hasattr(legacy_loaded, "predict"))

            bundle_dir = root / "release"
            package_bundle(
                bundle_dir,
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=model_p,
                private_key_path=priv_p,
                key_id="k1",
                include_timestamp=False,
            )

            # Validate model_card.json against schema
            card = json.loads((bundle_dir / "model_card.json").read_text(encoding="utf-8"))
            self.assertTrue(card["limitations"])
            try:
                import jsonschema  # type: ignore[import-untyped]

                schema = json.loads(
                    (PROJECT_ROOT / "src" / "caliper" / "schemas" / "model_card-1.0.json").read_text(encoding="utf-8")
                )
                jsonschema.validate(instance=card, schema=schema)
            except ImportError:
                pass

            bundle_model = load_model(bundle_dir, keyring=kr_p)
            self.assertTrue(hasattr(bundle_model, "predict"))

    def test_release_check_approved_rejected_and_inconclusive_cli(self) -> None:
        env = build_subprocess_env()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            priv_p = root / "keys" / "rel.pem"
            kr_p = root / "keyring.json"
            generate_ed25519_keypair("rel-key", priv_p, keyring_path=kr_p)

            # 1) APPROVED bundle
            audit_p, eval_p, model_p = _write_clean_evidence(root)
            pol_p = root / "caliper.toml"
            pol_p.write_text(
                '[release]\nrequired_checks = ["group_leakage", "exact_duplicate_overlap", "calibration", "artifact_signature"]\n'
                "require_signature = true\n",
                encoding="utf-8",
            )
            bundle_ok = root / "bundle_ok"
            package_bundle(
                bundle_ok,
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=model_p,
                policy_path=pol_p,
                private_key_path=priv_p,
                key_id="rel-key",
                include_timestamp=False,
            )
            dec_ok = root / "decision_ok.json"
            p_ok = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "caliper",
                    "release",
                    "check",
                    str(bundle_ok),
                    "--policy",
                    str(pol_p),
                    "--keyring",
                    str(kr_p),
                    "-o",
                    str(dec_ok),
                    "--no-timestamp",
                    "--json",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_ok.returncode, 0, msg=p_ok.stderr + p_ok.stdout)
            d_ok = json.loads(p_ok.stdout)
            self.assertEqual(d_ok["decision"], "APPROVED")

            try:
                import jsonschema  # type: ignore[import-untyped]

                rel_schema = json.loads(
                    (PROJECT_ROOT / "src" / "caliper" / "schemas" / "release-1.0.json").read_text(encoding="utf-8")
                )
                jsonschema.validate(instance=d_ok, schema=rel_schema)
            except ImportError:
                pass

            # 2) INCONCLUSIVE when required check ('calibration') was SKIPPED due to min_calibration_positives=999
            sub_skip = root / "skip_src"
            sub_skip.mkdir()
            audit_s, eval_s, model_s = _write_clean_evidence(sub_skip, min_cal_positives=999)
            bundle_inc = root / "bundle_inc"
            package_bundle(
                bundle_inc,
                audit_path=audit_s,
                evaluation_path=eval_s,
                model=model_s,
                policy_path=pol_p,
                private_key_path=priv_p,
                key_id="rel-key",
                include_timestamp=False,
            )
            rep_inc = release_check(bundle_inc, policy=pol_p, keyring=kr_p, include_timestamp=False)
            self.assertEqual(rep_inc.decision, "INCONCLUSIVE")
            self.assertEqual(rep_inc.exit_code, 1)

            # 3) REJECTED when a check FAILs (inject failed group_leakage check)
            bad_audit = json.loads(audit_p.read_text(encoding="utf-8"))
            for chk in bad_audit["checks"]:
                if chk["check_id"] == "group_leakage":
                    chk["status"] = "FAIL"
                    chk["message"] = "Simulated leaked group"
            bad_audit_p = root / "bad_audit.json"
            bad_audit_p.write_text(json.dumps(bad_audit), encoding="utf-8")
            bundle_rej = root / "bundle_rej"
            package_bundle(
                bundle_rej,
                audit_path=bad_audit_p,
                evaluation_path=eval_p,
                model=model_p,
                policy_path=pol_p,
                private_key_path=priv_p,
                key_id="rel-key",
                include_timestamp=False,
            )
            rep_rej = release_check(bundle_rej, policy=pol_p, keyring=kr_p, include_timestamp=False)
            self.assertEqual(rep_rej.decision, "REJECTED")
            self.assertEqual(rep_rej.exit_code, 1)

    def test_headless_bundle_and_release_imports_without_streamlit_or_utils(self) -> None:
        env = build_subprocess_env()
        code = "\n".join(
            [
                "import sys",
                "for mod in ('streamlit', 'plotly', 'workbench', 'utils', 'pages'):",
                "    sys.modules[mod] = None",
                "import caliper",
                "from caliper.bundle import package_bundle, verify_bundle, load_model",
                "from caliper.release import release_check",
            ]
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_no_unverified_model_load_outside_bundle_loader(self) -> None:
        sdk_root = PROJECT_ROOT / "src" / "caliper"
        allowed_loader = (sdk_root / "bundle" / "loader.py").resolve()
        for py_file in sorted(sdk_root.rglob("*.py")):
            if py_file.resolve() == allowed_loader:
                continue
            text = py_file.read_text(encoding="utf-8")
            self.assertNotIn("joblib.load(", text, f"Disallowed joblib.load in {py_file}")
            self.assertNotIn("pickle.load", text, f"Disallowed pickle.load in {py_file}")

    def test_load_model_toctou_swap_rejected_and_single_read_invariant(self) -> None:
        import caliper.bundle.loader as loader_mod
        import caliper.bundle.verify as verify_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canary_pre = root / "canary_pre_read.txt"
            canary_post = root / "canary_post_read.txt"
            audit_p, eval_p, model_p = _write_clean_evidence(root)
            priv_p = root / "keys" / "toctou.pem"
            kr_p = root / "keyring.json"
            generate_ed25519_keypair("toctou-key", priv_p, keyring_path=kr_p)

            bundle_dir = root / "bundle"
            package_bundle(
                bundle_dir,
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=model_p,
                private_key_path=priv_p,
                key_id="toctou-key",
                include_timestamp=False,
            )

            pre_canary_bytes = root / "pre_canary.joblib"
            joblib.dump(_CanaryPicklePayload(str(canary_pre)), pre_canary_bytes)
            post_canary_bytes = root / "post_canary.joblib"
            joblib.dump(_CanaryPicklePayload(str(canary_post)), post_canary_bytes)
            original_model_bytes = (bundle_dir / "model.joblib").read_bytes()

            # Window A: attacker swaps model.joblib AFTER bounds/signature check and BEFORE single byte read.
            orig_verify_sig = verify_mod.verify_manifest_signature
            swapped_once = False

            def _swap_before_read(*args: Any, **kwargs: Any) -> str:
                nonlocal swapped_once
                res = orig_verify_sig(*args, **kwargs)
                if not swapped_once:
                    swapped_once = True
                    (bundle_dir / "model.joblib").write_bytes(pre_canary_bytes.read_bytes())
                return res

            try:
                verify_mod.verify_manifest_signature = _swap_before_read  # type: ignore[assignment]
                with self.assertRaises(BundleVerificationError):
                    load_model(bundle_dir, keyring=kr_p)
            finally:
                verify_mod.verify_manifest_signature = orig_verify_sig  # type: ignore[assignment]
            self.assertFalse(canary_pre.exists(), "Swapped bytes before single read must never be deserialized!")

            # Restore clean model.joblib for Window B.
            (bundle_dir / "model.joblib").write_bytes(original_model_bytes)

            # Window B: attacker swaps model.joblib AFTER single verified read, right before joblib.load().
            orig_read_verified = loader_mod.read_verified_artifact_bytes

            def _swap_after_verified_read(*args: Any, **kwargs: Any) -> Any:
                report, raw = orig_read_verified(*args, **kwargs)
                (bundle_dir / "model.joblib").write_bytes(post_canary_bytes.read_bytes())
                return report, raw

            try:
                loader_mod.read_verified_artifact_bytes = _swap_after_verified_read  # type: ignore[assignment]
                loaded_clf = load_model(bundle_dir, keyring=kr_p)
            finally:
                loader_mod.read_verified_artifact_bytes = orig_read_verified  # type: ignore[assignment]
            self.assertTrue(hasattr(loaded_clf, "predict"))
            self.assertFalse(
                canary_post.exists(),
                "load_model must deserialize only the verified in-memory buffer, never re-reading disk!",
            )

    def test_verify_bounds_and_release_warning_escalation(self) -> None:
        env = build_subprocess_env()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_p, eval_p, model_p = _write_clean_evidence(root)
            priv_p = root / "keys" / "edge.pem"
            kr_p = root / "keyring.json"
            generate_ed25519_keypair("edge-key", priv_p, keyring_path=kr_p)

            bundle_dir = root / "bundle"
            package_bundle(
                bundle_dir,
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=model_p,
                private_key_path=priv_p,
                key_id="edge-key",
                include_timestamp=False,
            )
            self.assertEqual(verify_bundle(root / "missing_bundle", keyring_path=kr_p).exit_code, 4)
            (bundle_dir / "extra_unlisted.txt").write_text("rogue", encoding="utf-8")
            unlisted_rep = verify_bundle(bundle_dir, keyring_path=kr_p)
            self.assertEqual(unlisted_rep.exit_code, 4)
            self.assertIn("unlisted", (unlisted_rep.error or "").lower())
            (bundle_dir / "extra_unlisted.txt").unlink()

            orig_sig = (bundle_dir / "manifest.sig").read_bytes()
            sig_doc = json.loads(orig_sig.decode("utf-8"))
            sig_doc["schema_version"] = "0.0"
            (bundle_dir / "manifest.sig").write_bytes(
                (json.dumps(sig_doc, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            )
            self.assertEqual(verify_bundle(bundle_dir, keyring_path=kr_p).exit_code, 4)
            (bundle_dir / "manifest.sig").write_bytes(orig_sig + b" ")
            self.assertEqual(verify_bundle(bundle_dir, keyring_path=kr_p).exit_code, 4)
            (bundle_dir / "manifest.sig").write_bytes(orig_sig)

            (bundle_dir / "manifest.sig").unlink()
            self.assertEqual(verify_bundle(bundle_dir, require_signature=True).exit_code, 4)
            self.assertEqual(verify_bundle(bundle_dir, require_signature=False).exit_code, 0)

            cli_key = root / "keys" / "cli.pem"
            cli_kr = root / "cli-keyring.json"
            r_kg = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "caliper",
                    "keygen",
                    "--key-id",
                    "cli-1",
                    "--private-key",
                    str(cli_key),
                    "--keyring",
                    str(cli_kr),
                    "--no-timestamp",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_kg.returncode, 0, msg=r_kg.stderr + r_kg.stdout)

            warn_audit = json.loads(audit_p.read_text(encoding="utf-8"))
            warn_audit["checks"].append(
                {
                    "check_id": "target_proxy",
                    "status": "WARN",
                    "message": "Simulated target proxy warning",
                    "metric": 0.96,
                    "threshold": 0.95,
                    "check_version": "1",
                    "sufficient_evidence": True,
                    "evidence": {},
                    "details": {},
                }
            )
            warn_audit_p = root / "warn_audit.json"
            warn_audit_p.write_text(json.dumps(warn_audit), encoding="utf-8")
            pol_warn = root / "warn.toml"
            pol_warn.write_text(
                '[release]\nrequired_checks = ["group_leakage"]\nfail_on_warning = true\n', encoding="utf-8"
            )
            b_warn = root / "bundle_warn"
            package_bundle(
                b_warn,
                audit_path=warn_audit_p,
                evaluation_path=eval_p,
                model=model_p,
                policy_path=pol_warn,
                private_key_path=cli_key,
                key_id="cli-1",
                include_timestamp=False,
            )
            r_rel = release_check(b_warn, policy=pol_warn, keyring=cli_kr, include_timestamp=False)
            self.assertEqual(r_rel.decision, "REJECTED")
            self.assertEqual(r_rel.exit_code, 1)

    def test_release_check_blocks_duplicate_check_ids_reserved_spoofing_and_duplicate_manifest_paths(self) -> None:
        from sklearn.dummy import DummyClassifier

        from caliper.policy import ReleasePolicy

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_p = root / "audit.json"
            eval_p = root / "evaluation.json"
            audit_p.write_text(
                json.dumps(
                    {
                        "command": "audit",
                        "checks": [
                            {
                                "check_id": "group_leakage",
                                "status": "SKIPPED",
                                "sufficient_evidence": False,
                                "message": "No group column provided.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            eval_p.write_text(
                json.dumps(
                    {
                        "command": "evaluate",
                        "checks": [
                            {
                                "check_id": "group_leakage",
                                "status": "PASS",
                                "sufficient_evidence": True,
                                "message": "Spoofed duplicate check ID.",
                            },
                            {
                                "check_id": "calibration",
                                "status": "PASS",
                                "sufficient_evidence": True,
                                "message": "ok",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            bundle_dup = package_bundle(
                root / "b_dup",
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=DummyClassifier(),
                allow_unsigned=True,
                include_timestamp=False,
            )
            rel_dup = release_check(
                bundle_dup,
                policy=ReleasePolicy(required_checks=("group_leakage", "calibration"), require_signature=False),
                include_timestamp=False,
            )
            self.assertNotEqual(rel_dup.decision, "APPROVED")
            self.assertEqual(rel_dup.exit_code, 1)

            # Reserved bundle verification ID spoofed in evaluation.json must reject fail-closed
            eval_spoof = root / "eval_spoof.json"
            eval_spoof.write_text(
                json.dumps(
                    {
                        "command": "evaluate",
                        "checks": [
                            {
                                "check_id": "artifact_signature",
                                "status": "PASS",
                                "sufficient_evidence": True,
                                "message": "Spoofed signature status.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            bundle_spoof = package_bundle(
                root / "b_spoof",
                audit_path=audit_p,
                evaluation_path=eval_spoof,
                model=DummyClassifier(),
                allow_unsigned=True,
                include_timestamp=False,
            )
            rel_spoof = release_check(
                bundle_spoof,
                policy=ReleasePolicy(required_checks=("artifact_signature",), require_signature=False),
                include_timestamp=False,
            )
            self.assertEqual(rel_spoof.decision, "REJECTED")

            # Duplicate entry inside manifest.json['files'] must fail verification
            manifest_doc = json.loads((bundle_dup / "manifest.json").read_text(encoding="utf-8"))
            manifest_doc["files"].append(dict(manifest_doc["files"][0]))
            (bundle_dup / "manifest.json").write_bytes(canonical_json_bytes(manifest_doc))
            ver_dup = verify_bundle(bundle_dup, require_signature=False, include_timestamp=False)
            self.assertFalse(ver_dup.passed)
            self.assertEqual(ver_dup.exit_code, 4)

            # Malformed check record in audit.json must fail closed as REJECTED
            bad_audit = root / "bad_audit.json"
            bad_audit.write_text(
                json.dumps({"command": "audit", "checks": [{"check_id": "group_leakage", "status": "BOGUS"}]}),
                encoding="utf-8",
            )
            bundle_bad = package_bundle(
                root / "b_bad_chk",
                audit_path=bad_audit,
                evaluation_path=eval_p,
                model=DummyClassifier(),
                allow_unsigned=True,
                include_timestamp=False,
            )
            rel_bad = release_check(
                bundle_bad,
                policy=ReleasePolicy(required_checks=("group_leakage",), require_signature=False),
                include_timestamp=False,
            )
            self.assertEqual(rel_bad.decision, "REJECTED")
            self.assertEqual(rel_bad.exit_code, 1)

    def test_verify_bundle_rejects_excessive_empty_directories(self) -> None:
        from caliper.bundle.verify import MAX_BUNDLE_ENTRIES

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_p, eval_p, model_p = _write_clean_evidence(root)
            bundle_dir = package_bundle(
                root / "dir_bomb_bundle",
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=model_p,
                allow_unsigned=True,
                include_timestamp=False,
            )
            for idx in range(MAX_BUNDLE_ENTRIES + 5):
                (bundle_dir / f"empty_dir_{idx:04d}").mkdir()

            rep = verify_bundle(bundle_dir, require_signature=False, include_timestamp=False)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.exit_code, 4)
            self.assertIn("bundle_bounds", [r.check_id for r in rep.results])

    def test_release_check_ignores_in_bundle_policy_and_uses_verified_evidence_bytes(self) -> None:
        from caliper.bundle.manifest import write_canonical_manifest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_p, eval_p, model_p = _write_clean_evidence(root)
            priv_p = root / "keys" / "rel.pem"
            kr_p = root / "keyring.json"
            generate_ed25519_keypair("k-gate", priv_p, keyring_path=kr_p)

            # 1. Unsigned bundle containing attacker policy.toml disabling require_signature & checks
            attacker_bundle = package_bundle(
                root / "attacker_bundle",
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=model_p,
                allow_unsigned=True,
                include_timestamp=False,
            )
            (attacker_bundle / "policy.toml").write_text(
                "[release]\nrequire_signature = false\nrequired_checks = []\nfail_on_warning = false\n",
                encoding="utf-8",
            )
            # Re-compute manifest hashes for an unsigned forged bundle
            write_canonical_manifest(
                attacker_bundle,
                build_manifest_payload(attacker_bundle, include_timestamp=False),
            )
            # Run from clean temp CWD (no ./caliper.toml) with policy=None -> must fail closed on missing signature
            import os

            old_cwd = os.getcwd()
            empty_cwd = root / "empty_cwd"
            empty_cwd.mkdir()
            try:
                os.chdir(empty_cwd)
                rel_rep = release_check(attacker_bundle, keyring=kr_p, include_timestamp=False)
            finally:
                os.chdir(old_cwd)
            self.assertEqual(rel_rep.decision, "REJECTED")
            self.assertEqual(rel_rep.exit_code, 4)

            # 2. Signed bundle verify-to-parse TOCTOU: swapping audit.json after verification must not alter decision
            import caliper.release as release_mod

            signed_bundle = package_bundle(
                root / "signed_bundle",
                audit_path=audit_p,
                evaluation_path=eval_p,
                model=model_p,
                private_key_path=priv_p,
                key_id="k-gate",
                include_timestamp=False,
            )
            pol_p = root / "external_policy.toml"
            pol_p.write_text(
                '[release]\nrequired_checks = ["group_leakage", "calibration", "artifact_signature"]\n'
                "require_signature = true\n",
                encoding="utf-8",
            )
            failing_audit = json.loads(audit_p.read_text(encoding="utf-8"))
            for chk in failing_audit["checks"]:
                if chk["check_id"] == "group_leakage":
                    chk["status"] = "FAIL"
                    chk["message"] = "Post-verify TOCTOU injected failure"

            orig_verify = release_mod.verify_bundle_with_evidence
            swapped = False

            def _swap_after_verify(*args: Any, **kwargs: Any) -> Any:
                nonlocal swapped
                res = orig_verify(*args, **kwargs)
                if not swapped:
                    swapped = True
                    (signed_bundle / "audit.json").write_text(json.dumps(failing_audit), encoding="utf-8")
                return res

            release_mod.verify_bundle_with_evidence = _swap_after_verify  # type: ignore[assignment]
            try:
                rel_toctou = release_check(signed_bundle, policy=pol_p, keyring=kr_p, include_timestamp=False)
            finally:
                release_mod.verify_bundle_with_evidence = orig_verify  # type: ignore[assignment]
            self.assertEqual(rel_toctou.decision, "APPROVED")
            self.assertEqual(rel_toctou.exit_code, 0)

    def test_verify_bundle_rejects_malformed_digests_and_boolean_sizes(self):
        from caliper.bundle.manifest import canonical_json_bytes
        from caliper.bundle.verify import verify_bundle

        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bad_bundle"
            bundle_dir.mkdir()
            artifact = bundle_dir / "artifact.txt"
            artifact.write_bytes(b"x")
            valid_sha = "a" * 64

            cases = [
                {"path": "artifact.txt", "sha256": "é" * 64, "size": 1},
                {"path": "artifact.txt", "sha256": 12345, "size": 1},
                {"path": "artifact.txt", "sha256": "not-hex", "size": 1},
                {"path": "artifact.txt", "sha256": valid_sha, "size": True},
                {"path": "artifact.txt", "sha256": valid_sha, "size": False},
                {"path": "artifact.txt", "sha256": valid_sha, "size": -1},
            ]
            for file_entry in cases:
                manifest = {"schema_version": "1.1", "files": [file_entry]}
                (bundle_dir / "manifest.json").write_bytes(canonical_json_bytes(manifest))
                report = verify_bundle(bundle_dir, require_signature=False, include_timestamp=False)
                self.assertFalse(report.passed, f"Expected failure for {file_entry!r}")
                self.assertEqual(report.exit_code, 4, f"Expected exit_code 4 for {file_entry!r}")
                self.assertEqual(report.results[-1].check_id, "manifest_hashes")

    def test_verify_manifest_signature_rejects_non_canonical_base64_padding(self):
        import base64

        from caliper.bundle.signing import (
            BundleVerificationError,
            generate_ed25519_keypair,
            load_private_signing_key,
            sign_manifest_bytes,
            verify_manifest_signature,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            priv_p = root / "priv.pem"
            kr_p = root / "keyring.json"
            generate_ed25519_keypair("k-pad", priv_p, keyring_path=kr_p)

            manifest_bytes = b'{"files":[],"schema_version":"1.1"}\n'
            priv_key = load_private_signing_key(priv_p)
            sig_bytes = sign_manifest_bytes(manifest_bytes, priv_key, key_id="k-pad")
            sig_doc = json.loads(sig_bytes.decode("utf-8"))
            sig_raw = base64.b64decode(sig_doc["signature"], validate=True)

            # Flip an unused trailing padding bit in the 86th base64 character (still decodes to same 64 bytes).
            b64_chars = list(sig_doc["signature"])
            alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
            idx = alphabet.index(b64_chars[-3])
            b64_chars[-3] = alphabet[idx ^ 1]
            tampered_b64 = "".join(b64_chars)
            self.assertEqual(base64.b64decode(tampered_b64, validate=True), sig_raw)

            sig_doc["signature"] = tampered_b64
            tampered_sig_bytes = (json.dumps(sig_doc, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            with self.assertRaisesRegex(BundleVerificationError, "Non-canonical base64"):
                verify_manifest_signature(
                    manifest_bytes,
                    tampered_sig_bytes,
                    manifest_key_id="k-pad",
                    keyring_path=kr_p,
                )
