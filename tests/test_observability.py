"""Tests for structured observability, correlation context, and secret/PII redaction."""

from __future__ import annotations

import io
import json
import logging
import os
import unittest
from unittest.mock import patch

import workbench.config.logging as logsys


class StructuredObservabilityTests(unittest.TestCase):
    """Verify structured JSON logging, run context propagation, timing, and redaction."""

    def tearDown(self) -> None:
        logsys._configured = False
        logsys.bind_run_context("unknown", "-")

    def _capture_json_logs(self, level: str = "INFO", log_format: str = "json") -> tuple[io.StringIO, logging.Logger]:
        stream = io.StringIO()
        logsys._configured = False
        with (
            patch.dict(os.environ, {"CALIPER_LOG_LEVEL": level, "CALIPER_LOG_FORMAT": log_format}),
            patch("sys.stderr", stream),
        ):
            logger = logsys.get_logger("ObservabilityTest")
        return stream, logger

    def test_json_event_includes_run_context_and_sanitizes_sensitive_fields(self) -> None:
        stream, logger = self._capture_json_logs(level="INFO", log_format="json")
        with logsys.run_context("cli_verify", run_id="run-abc123"):
            logsys.log_event(
                logger,
                logging.INFO,
                "model_signature_verified",
                model_file="rf.joblib",
                hmac_verified=True,
                signing_key="top-secret-bytes",
                user_email="alice@example.com",
                api_token="tok-123",
            )
        lines = [line for line in stream.getvalue().strip().splitlines() if line]
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["event"], "model_signature_verified")
        self.assertEqual(record["entry_point"], "cli_verify")
        self.assertEqual(record["run_id"], "run-abc123")
        self.assertEqual(record["level"], "INFO")
        self.assertEqual(record["fields"]["model_file"], "rf.joblib")
        self.assertIs(record["fields"]["hmac_verified"], True)
        self.assertEqual(record["fields"]["signing_key"], "[REDACTED]")
        self.assertEqual(record["fields"]["user_email"], "[REDACTED]")
        self.assertEqual(record["fields"]["api_token"], "[REDACTED]")

    def test_run_context_restores_previous_values_on_exit(self) -> None:
        outer_id = logsys.bind_run_context("streamlit_ui", run_id="outer-1")
        self.assertEqual(outer_id, "outer-1")
        self.assertEqual(logsys.get_run_context(), ("streamlit_ui", "outer-1"))
        with logsys.run_context("cli_benchmark", run_id="inner-2"):
            self.assertEqual(logsys.get_run_context(), ("cli_benchmark", "inner-2"))
        self.assertEqual(logsys.get_run_context(), ("streamlit_ui", "outer-1"))

    def test_timed_operation_logs_completion_and_failure(self) -> None:
        stream, logger = self._capture_json_logs(level="INFO", log_format="json")
        with logsys.run_context("cli_demo", run_id="demo-9"):
            with logsys.timed_operation(logger, "dataset_ingest", extension=".csv") as fields:
                fields["row_count"] = 250
            with self.assertRaises(ValueError), logsys.timed_operation(logger, "model_training", algorithm="Ridge"):
                raise ValueError("bad target")

        records = [json.loads(line) for line in stream.getvalue().strip().splitlines() if line]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["event"], "dataset_ingest_completed")
        self.assertEqual(records[0]["fields"]["row_count"], 250)
        self.assertGreaterEqual(records[0]["fields"]["duration_ms"], 0.0)
        self.assertEqual(records[1]["event"], "model_training_failed")
        self.assertEqual(records[1]["level"], "ERROR")
        self.assertEqual(records[1]["fields"]["error_type"], "ValueError")

    def test_text_format_mode_includes_entry_point_and_run_id(self) -> None:
        stream, logger = self._capture_json_logs(level="INFO", log_format="text")
        with logsys.run_context("cli_verify", run_id="txt-42"):
            logsys.log_event(logger, "INFO", "verify_check", status="ok")
        line = stream.getvalue().strip()
        self.assertIn("[cli_verify:txt-42]", line)
        self.assertIn("verify_check", line)
        self.assertIn('"status":"ok"', line)

    def test_json_event_preserves_scalar_lists_and_sanitizes_non_finite_floats(self) -> None:
        stream, logger = self._capture_json_logs(level="INFO", log_format="json")
        with logsys.run_context("cli_verify", run_id="list-1"):
            logsys.log_event(
                logger,
                "WARNING",
                "inference_category_drift",
                drifted_columns=["city", "segment"],
                bad_nan=float("nan"),
                bad_inf=float("inf"),
            )
        raw_line = stream.getvalue().strip()

        def _reject_nan_constant(token: str) -> None:
            raise ValueError(f"Invalid JSON constant: {token}")

        record = json.loads(raw_line, parse_constant=_reject_nan_constant)
        self.assertEqual(record["fields"]["drifted_columns"], ["city", "segment"])
        self.assertIsNone(record["fields"]["bad_nan"])
        self.assertIsNone(record["fields"]["bad_inf"])


if __name__ == "__main__":
    unittest.main()
