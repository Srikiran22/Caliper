"""Tests for the src/caliper package and canonical CheckResult contract."""

from __future__ import annotations

import json
import unittest


class CheckResultTests(unittest.TestCase):
    def test_check_result_creation_and_serialization(self):
        from caliper import CheckResult, CheckStatus

        result = CheckResult(
            check_id="duplicate_overlap",
            status=CheckStatus.FAIL,
            message="Train/test splits share 14 exact duplicate rows.",
            metric=14,
            threshold=0,
            check_version="1",
            sufficient_evidence=True,
            evidence={"train_rows": 100, "test_rows": 100},
            details={"overlap_rate": 0.14},
        )
        self.assertEqual(result.check_id, "duplicate_overlap")
        self.assertEqual(result.status, CheckStatus.FAIL)
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(result.metric, 14)
        self.assertEqual(result.threshold, 0)
        self.assertEqual(result.check_version, "1")
        self.assertTrue(result.sufficient_evidence)
        self.assertEqual(result.evidence, {"train_rows": 100, "test_rows": 100})

        payload = result.to_dict()
        self.assertEqual(payload["check_id"], "duplicate_overlap")
        self.assertEqual(payload["status"], "FAIL")
        self.assertEqual(payload["metric"], 14)
        self.assertEqual(payload["threshold"], 0)
        self.assertEqual(payload["check_version"], "1")
        self.assertTrue(payload["sufficient_evidence"])
        self.assertEqual(payload["evidence"], {"train_rows": 100, "test_rows": 100})
        self.assertEqual(payload["details"], {"overlap_rate": 0.14})
        # Must serialize cleanly to JSON without custom encoders
        decoded = json.loads(json.dumps(payload))
        self.assertEqual(decoded["status"], "FAIL")

    def test_check_result_accepts_string_status_and_validates_inputs(self):
        from caliper.results import CheckResult, CheckStatus

        ok = CheckResult(check_id="group_leakage", status="PASS", message="No shared groups.")
        self.assertIs(ok.status, CheckStatus.PASS)

        for status in ("PASS", "WARN", "FAIL", "SKIPPED", "NOT_APPLICABLE", "ERROR"):
            res = CheckResult(check_id="c1", status=status, message="m")
            self.assertEqual(res.status.value, status)

        with self.assertRaises(ValueError):
            CheckResult(check_id="", status="PASS", message="empty id")

        with self.assertRaises(ValueError):
            CheckResult(check_id="c1", status="UNKNOWN", message="bad status")  # type: ignore[arg-type]

    def test_utils_shim_reexports_check_result(self):
        from caliper.results import CheckResult as CoreCheckResult
        from caliper.results import CheckStatus as CoreCheckStatus
        from utils.checks import CheckResult as UtilsCheckResult
        from utils.checks import CheckStatus as UtilsCheckStatus

        self.assertIs(UtilsCheckResult, CoreCheckResult)
        self.assertIs(UtilsCheckStatus, CoreCheckStatus)

    def test_dataframe_and_schema_fingerprint_are_cross_platform_canonical(self):
        import os
        from unittest import mock

        import numpy as np
        import pandas as pd

        from caliper.fingerprint import dataframe_fingerprint, schema_fingerprint

        df_pos_zero = pd.DataFrame(
            {
                "i": [1, 2],
                "f": [0.0, np.nan],
                "s": ["alpha", "beta"],
                "ts": pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-02T12:30:00Z"]),
            }
        )
        df_neg_zero = pd.DataFrame(
            {
                "i": [1, 2],
                "f": [-0.0, float("nan")],
                "s": pd.Series(["alpha", "beta"], dtype="object"),
                "ts": pd.to_datetime(["2025-01-01T00:00:00+00:00", "2025-01-02T12:30:00+00:00"]),
            }
        )
        with mock.patch.object(os, "linesep", "\r\n"):
            fp_win = dataframe_fingerprint(df_pos_zero)
            sf_win = schema_fingerprint(df_pos_zero)
        with mock.patch.object(os, "linesep", "\n"):
            fp_nix = dataframe_fingerprint(df_pos_zero)
            sf_nix = schema_fingerprint(df_pos_zero)

        self.assertEqual(fp_win, fp_nix)
        self.assertEqual(sf_win, sf_nix)
        self.assertEqual(
            dataframe_fingerprint(df_pos_zero),
            dataframe_fingerprint(df_neg_zero),
            "-0.0 vs 0.0 and pandas object vs str string dtypes must match canonically",
        )
        # Strict distinction across int64 vs float64 and bool vs int64
        df_float = pd.DataFrame({"i": [1.0, 2.0], "f": [0.0, np.nan], "s": ["alpha", "beta"], "ts": df_pos_zero["ts"]})
        self.assertNotEqual(dataframe_fingerprint(df_pos_zero), dataframe_fingerprint(df_float))

    def test_parse_min_time_gap_does_not_emit_pandas_deprecation_warnings(self):
        import warnings

        import pandas as pd

        from caliper.policy import parse_min_time_gap

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            td_days = parse_min_time_gap("7d")
            td_hours = parse_min_time_gap("12h")
        self.assertEqual(td_days, pd.Timedelta(days=7))
        self.assertEqual(td_hours, pd.Timedelta(hours=12))
        self.assertEqual(caught, [], f"Unexpected warnings: {[str(w.message) for w in caught]}")


if __name__ == "__main__":
    unittest.main()
