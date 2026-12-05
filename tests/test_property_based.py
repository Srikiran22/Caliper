"""Hypothesis property-based tests for Caliper security, parsing, audit, and serialization invariants."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.dummy import DummyClassifier

import caliper
from caliper.audit import check_group_leakage, check_temporal_leakage
from caliper.bundle.manifest import canonical_json_bytes
from caliper.drift import (
    benjamini_hochberg_correction,
    compute_tvd_and_novelty,
    compute_wasserstein_iqr,
)
from caliper.io import read_tabular
from caliper.io.frames import sanitize_for_csv_export
from caliper.io.limits import MAX_UPLOAD_BYTES
from caliper.io.security import enforce_size_limit
from caliper.splitting import time_holdout_split
from workbench.config import limits as wb_limits
from workbench.config.paths import resolve_dataset_path
from workbench.security.upload_guards import safe_stem

_MAX_EXAMPLES = 35

_JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1_000_000, max_value=1_000_000),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(max_size=25),
)

_JSON_VALUES = st.recursive(
    _JSON_SCALARS,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(st.text(max_size=12), children, max_size=5),
    ),
    max_leaves=15,
)


class PropertyBasedInvariantTests(unittest.TestCase):
    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(
        payload=st.dictionaries(
            st.text(min_size=1, max_size=12),
            _JSON_VALUES,
            min_size=1,
            max_size=8,
        )
    )
    def test_canonical_json_is_key_order_invariant_and_zero_normalized(self, payload: dict) -> None:
        reversed_payload = dict(reversed(list(payload.items())))
        b1 = canonical_json_bytes(payload)
        b2 = canonical_json_bytes(reversed_payload)
        self.assertEqual(b1, b2)
        self.assertEqual(canonical_json_bytes({"z": -0.0}), canonical_json_bytes({"z": 0}))
        self.assertEqual(canonical_json_bytes({"z": 1.0}), canonical_json_bytes({"z": 1}))

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(bad_float=st.sampled_from([float("nan"), float("inf"), float("-inf")]))
    def test_canonical_json_rejects_non_finite_floats(self, bad_float: float) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes({"bad": bad_float})

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(raw_name=st.text(max_size=160))
    def test_safe_stem_never_emits_separators_traversal_or_reserved_names(self, raw_name: str) -> None:
        stem = safe_stem(raw_name, fallback="model", max_len=40)
        self.assertTrue(len(stem) > 0)
        self.assertLessEqual(len(stem), 40 + len("_safe"))
        for bad in ("/", "\\", ":", "..", "\x00"):
            self.assertNotIn(bad, stem)
        self.assertNotIn(stem.upper(), wb_limits.WINDOWS_RESERVED_NAMES)

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(
        candidate=st.one_of(
            st.just("../escape.csv"),
            st.just("..\\escape.csv"),
            st.just("sub/nested.csv"),
            st.just("data.csv:ads"),
            st.sampled_from(["CON.csv", "PRN.csv", "AUX.csv", "NUL.csv", "COM1.csv", "LPT9.csv"]),
            st.text(alphabet=st.characters(categories=("Ll", "Nd"), include_characters="._-/\\:"), max_size=30),
        )
    )
    def test_resolve_dataset_path_stays_strictly_contained(self, candidate: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with mock.patch.object(wb_limits, "DATASETS_DIR", root):
                try:
                    resolved = resolve_dataset_path(candidate)
                except (ValueError, OSError):
                    return
                self.assertEqual(resolved.parent, root)
                self.assertNotIn(resolved.stem.upper(), wb_limits.WINDOWS_RESERVED_NAMES)

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(excess=st.integers(min_value=1, max_value=10_000_000))
    def test_enforce_size_limit_rejects_oversized_uploads(self, excess: int) -> None:
        with self.assertRaises(ValueError):
            enforce_size_limit(MAX_UPLOAD_BYTES + excess)

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(
        formula=st.from_regex(r"[\t\r ]*[=+\-@][A-Za-z0-9()+\-*/]{0,12}", fullmatch=True),
        num=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    )
    def test_sanitize_csv_export_escapes_formulas_but_keeps_finite_numbers(self, formula: str, num: float) -> None:
        # Non-numeric formula triggers must be escaped with a leading quote; finite numeric strings stay intact.
        num_str = f"{num:+.4f}"
        df = pd.DataFrame({"txt": [formula, num_str, "-nan", "+inf", "safe_text"]})
        sanitized = sanitize_for_csv_export(df)
        out_formula = str(sanitized["txt"].iloc[0])
        is_finite_float = False
        try:
            is_finite_float = math.isfinite(float(formula.lstrip()))
        except ValueError:
            is_finite_float = False
        if not is_finite_float and formula.strip():
            self.assertTrue(out_formula.startswith("'"), f"Expected leading quote on {formula!r}, got {out_formula!r}")
        self.assertEqual(sanitized["txt"].iloc[1], num_str)
        self.assertEqual(sanitized["txt"].iloc[2], "'-nan")
        self.assertEqual(sanitized["txt"].iloc[3], "'+inf")
        self.assertEqual(sanitized["txt"].iloc[4], "safe_text")

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(bad_bytes=st.binary(min_size=0, max_size=256))
    def test_read_tabular_json_rejects_malformed_or_non_record_without_crash(self, bad_bytes: bytes) -> None:
        try:
            df = read_tabular(bad_bytes, filename="fuzz.json")
        except (ValueError, UnicodeDecodeError):
            return
        self.assertIsInstance(df, pd.DataFrame)

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(
        shared_ids=st.lists(st.integers(min_value=1, max_value=500), min_size=1, max_size=6, unique=True),
        train_only=st.lists(st.integers(min_value=1000, max_value=2000), min_size=2, max_size=6, unique=True),
        test_only=st.lists(st.integers(min_value=3000, max_value=4000), min_size=2, max_size=6, unique=True),
        as_float=st.booleans(),
    )
    def test_group_leakage_catches_cross_type_collisions(
        self,
        shared_ids: list[int],
        train_only: list[int],
        test_only: list[int],
        as_float: bool,
    ) -> None:
        tr_groups = [*train_only, *shared_ids]
        te_groups: list[object] = [*test_only, *[float(g) if as_float else str(g) for g in shared_ids]]
        train_df = pd.DataFrame({"grp": tr_groups, "x": range(len(tr_groups))})
        test_df = pd.DataFrame({"grp": te_groups, "x": range(len(te_groups))})

        res = check_group_leakage(train_df, test_df, group_col="grp", max_shared_groups=0)
        self.assertEqual(res.status, caliper.CheckStatus.FAIL)
        self.assertEqual(res.metric, len(shared_ids))

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(
        timestamps=st.lists(st.integers(min_value=0, max_value=10_000), min_size=10, max_size=40),
        test_size=st.floats(min_value=0.1, max_value=0.4),
    )
    def test_time_holdout_split_is_monotonic_and_strictly_ordered(
        self,
        timestamps: list[int],
        test_size: float,
    ) -> None:
        df = pd.DataFrame({"ts": timestamps, "val": range(len(timestamps))})
        tr, te = time_holdout_split(df, time_col="ts", test_size=test_size)
        self.assertEqual(len(tr) + len(te), len(df))
        self.assertLessEqual(tr["ts"].max(), te["ts"].min())

        # Distinct timestamps without boundary ties must pass check_temporal_leakage
        strict_tr = tr[tr["ts"] < te["ts"].min()]
        if not strict_tr.empty:
            chk = check_temporal_leakage(strict_tr, te, time_col="ts")
            self.assertEqual(chk.status, caliper.CheckStatus.PASS)

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(p_values=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False), min_size=0, max_size=30))
    def test_bh_fdr_bounded_and_above_raw_pvalues(self, p_values: list[float]) -> None:
        q_values = benjamini_hochberg_correction(p_values)
        self.assertEqual(len(q_values), len(p_values))
        for p, q in zip(p_values, q_values):
            self.assertGreaterEqual(q, 0.0)
            self.assertLessEqual(q, 1.0)
            self.assertGreaterEqual(q + 1e-4, p)

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(
        ref_vals=st.lists(
            st.one_of(
                st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
                st.sampled_from([float("nan"), float("inf"), float("-inf")]),
            ),
            min_size=5,
            max_size=30,
        ),
        cur_vals=st.lists(
            st.one_of(
                st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
                st.sampled_from([float("nan"), float("inf"), float("-inf")]),
            ),
            min_size=5,
            max_size=30,
        ),
        ref_cats=st.lists(st.sampled_from(["a", "b", "c", None]), min_size=5, max_size=25),
        cur_cats=st.lists(st.sampled_from(["a", "b", "d", "e", None]), min_size=5, max_size=25),
    )
    def test_drift_primitives_tolerate_non_finite_and_stay_bounded(
        self,
        ref_vals: list[float],
        cur_vals: list[float],
        ref_cats: list[str | None],
        cur_cats: list[str | None],
    ) -> None:
        ref_clean = np.asarray([v for v in ref_vals if math.isfinite(v)], dtype=float)
        cur_clean = np.asarray([v for v in cur_vals if math.isfinite(v)], dtype=float)
        w_res = compute_wasserstein_iqr(ref_clean, cur_clean)
        if w_res["wasserstein_distance"] is not None:
            self.assertGreaterEqual(w_res["wasserstein_distance"], 0.0)
        if w_res["wasserstein_normalized"] is not None:
            self.assertGreaterEqual(w_res["wasserstein_normalized"], 0.0)
        if w_res["reference_iqr"] is not None:
            self.assertGreaterEqual(w_res["reference_iqr"], 0.0)
        if w_res["wasserstein_normalized"] is None:
            self.assertEqual(w_res["wasserstein_norm_status"], "undefined")

        tvd_res = compute_tvd_and_novelty(pd.Series(ref_cats), pd.Series(cur_cats))
        if tvd_res["tvd"] is not None:
            self.assertGreaterEqual(tvd_res["tvd"], 0.0)
            self.assertLessEqual(tvd_res["tvd"], 1.0)
        self.assertGreaterEqual(tvd_res["unseen_category_rate"], 0.0)
        self.assertLessEqual(tvd_res["unseen_category_rate"], 1.0)

    @settings(max_examples=25, deadline=None)
    @given(
        target_rel=st.sampled_from(["model.joblib", "audit.json", "manifest.json", "manifest.sig"]),
        byte_frac=st.floats(min_value=0.0, max_value=0.99),
        xor_mask=st.integers(min_value=1, max_value=255),
    )
    def test_any_single_byte_bundle_tampering_fails_closed(
        self,
        target_rel: str,
        byte_frac: float,
        xor_mask: int,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            tr = pd.DataFrame(
                {"g": list(range(10)), "x": [i * 0.1 for i in range(10)], "y": [i % 2 for i in range(10)]}
            )
            te = pd.DataFrame(
                {"g": list(range(10, 20)), "x": [i * 0.1 for i in range(10, 20)], "y": [i % 2 for i in range(10)]}
            )
            aud = caliper.audit(tr, te, group_col="g", target_col="y", include_timestamp=False)
            ev = caliper.evaluate(
                pd.concat([tr, te], ignore_index=True),
                target_col="y",
                strategy="group",
                group_col="g",
                n_splits=2,
                policy=caliper.EvaluationPolicy(min_calibration_positives=1),
                include_timestamp=False,
            )
            aud_p = work / "a.json"
            ev_p = work / "e.json"
            m_p = work / "m.joblib"
            k_p = work / "k.pem"
            kr_p = work / "kr.json"
            tmpl_dir = work / "bundle_template"
            tampered_dir = work / "bundle_tampered"
            aud_p.write_text(json.dumps(aud.to_dict(include_timestamp=False)), encoding="utf-8")
            ev_p.write_text(json.dumps(ev.to_dict(include_timestamp=False)), encoding="utf-8")
            clf = DummyClassifier().fit([[0.1], [0.2]], [0, 1])
            joblib.dump(clf, m_p)
            caliper.generate_ed25519_keypair("prop-k", k_p, keyring_path=kr_p)
            caliper.package_bundle(
                tmpl_dir,
                audit_path=aud_p,
                evaluation_path=ev_p,
                model=m_p,
                private_key_path=k_p,
                key_id="prop-k",
                include_timestamp=False,
            )
            shutil.copytree(tmpl_dir, tampered_dir)

            tpath = tampered_dir / target_rel
            raw = bytearray(tpath.read_bytes())
            idx = min(len(raw) - 1, int(byte_frac * len(raw)))
            raw[idx] ^= xor_mask
            tpath.write_bytes(bytes(raw))

            ver = caliper.verify_bundle(tampered_dir, keyring_path=kr_p, include_timestamp=False)
            self.assertFalse(ver.passed)
            self.assertEqual(ver.exit_code, 4)


if __name__ == "__main__":
    unittest.main()
