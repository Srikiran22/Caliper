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


if __name__ == "__main__":
    unittest.main()
