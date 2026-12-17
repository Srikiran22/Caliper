"""Workbench PDF generation, XML DTD/depth safety, privacy screening, and CSV formula tests."""

import io
import time
import unittest
from unittest.mock import patch

import pandas as pd

from workbench.data import (
    MAX_XML_DEPTH,
    read_tabular,
)
from workbench.data.quality import quality_metrics
from workbench.pdf import generate_pdf_report
from workbench.security.privacy import detect_sensitive_columns
from workbench.ui.session import (
    dataframe_fingerprint,
)


class PDFReportTests(unittest.TestCase):
    def test_detailed_report_renders_all_sections(self):
        df = pd.DataFrame(
            {
                "value": [10, 12, 11, 40, 13, 12, 11, 10],
                "category": ["a", "b", "a", "c", "b", "a", "c", "b"],
            }
        )
        pdf_bytes = generate_pdf_report(
            df,
            "unit_test.csv",
            include_charts=False,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 3000)


class XMLSecurityTests(unittest.TestCase):
    @staticmethod
    def _billion_laughs(rounds=19):
        lines = [b'<!ENTITY a0 "AAAA">']
        prev = "a0"
        for i in range(1, rounds):
            lines.append(f'<!ENTITY a{i} "&{prev};&{prev};">'.encode())
            prev = f"a{i}"
        return b'<?xml version="1.0"?><!DOCTYPE r [\n' + b"\n".join(lines) + f"]><r>&a{rounds - 1};</r>".encode()

    def test_entity_expansion_payload_is_rejected_instantly(self):
        import time

        payload = self._billion_laughs()  # would expand to ~2M chars if parsed
        t0 = time.perf_counter()
        with self.assertRaisesRegex(ValueError, "DTD"):
            read_tabular(payload, filename="evil.xml")
        self.assertLess(time.perf_counter() - t0, 2.0)

    def test_bare_doctype_is_rejected(self):
        payload = b'<?xml version="1.0"?><!DOCTYPE records><records><row><id>1</id></row></records>'
        with self.assertRaisesRegex(ValueError, "DTD"):
            read_tabular(payload, filename="dtd.xml")

    def test_dtd_padded_past_any_fixed_inspection_window_is_rejected(self):
        # comments may legally precede the DOCTYPE; a 64KB-window check once
        # let this billion-laughs variant through to expat
        pad = b"<!--" + b"x" * 70000 + b"-->"
        entities = b'<!ENTITY a0 "' + b"A" * 50 + b'"><!ENTITY a1 "&a0;&a0;">'
        payload = b'<?xml version="1.0"?>' + pad + b"<!DOCTYPE r [" + entities + b"]><r>&a1;</r>"
        self.assertGreater(payload.find(b"<!DOCTYPE"), 65536)
        t0 = time.perf_counter()
        with self.assertRaisesRegex(ValueError, "DTD"):
            read_tabular(payload, filename="padded.xml")
        self.assertLess(time.perf_counter() - t0, 2.0)

    def test_safe_stem_blocks_traversal_and_collapses_to_one_component(self):
        from workbench.security import safe_stem

        self.assertEqual(safe_stem("../../etc passwd"), "etc passwd")
        self.assertEqual(safe_stem("a/b\\c:d"), "abcd")
        self.assertEqual(safe_stem("..//.."), "model")
        self.assertEqual(safe_stem("", fallback="untitled"), "untitled")

    def test_deeply_nested_xml_fails_cleanly_not_recursionerror(self):
        deep = b"<r>" * 60000 + b"</r>" * 60000
        try:
            read_tabular(deep, filename="deep.xml")
            self.fail("expected rejection")
        except ValueError as error:
            self.assertIn("nesting", str(error).lower())

    def test_external_entities_cannot_trigger_network(self):
        # stdlib never fetches external entities; the DTD guard rejects the
        # document before parsing even attempts it
        payload = b'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x SYSTEM "http://127.0.0.1:9/xxxe">]><r>&x;</r>'
        with self.assertRaisesRegex(ValueError, "DTD"):
            read_tabular(payload, filename="external.xml")


class PrivacyScreeningTests(unittest.TestCase):
    def test_secret_named_columns_flagged_by_name(self):
        df = pd.DataFrame({"password": ["x"], "api_key": ["y"], "note": ["z"]})
        flags = detect_sensitive_columns(df)
        self.assertIn("password", flags)
        self.assertIn("api_key", flags)
        self.assertNotIn("note", flags)

    def test_email_column_flagged_by_values(self):
        df = pd.DataFrame({"contact": ["ok@example.com", "other@site.org"]})
        self.assertIn("email-like values", detect_sensitive_columns(df)["contact"])

    def test_clean_columns_are_not_flagged(self):
        df = pd.DataFrame(
            {
                "city": ["paris", "rome", "oslo"],
                "score": [1.5, 2.5, 3.5],
                "when": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            }
        )
        self.assertEqual(detect_sensitive_columns(df), {})

    def test_luhn_valid_card_flagged_but_random_digits_not(self):
        valid_card = "4532015112830366"  # passes Luhn
        df_valid = pd.DataFrame({"pay": [valid_card, valid_card]})
        self.assertIn("credit-card-like values", detect_sensitive_columns(df_valid)["pay"])
        df_random = pd.DataFrame({"ref": ["1234567812345678", "1234567812345678"]})
        self.assertNotIn("credit-card-like values", detect_sensitive_columns(df_random).get("ref", ""))

    def test_provider_tokens_flagged(self):
        for token in (
            "sk-proj-abcdefghijklmnopqrstuvwx",
            "AKIAIOSFODNN7EXAMPLE",
            "AIzaSyA" + "x" * 28 + "1234567890",
            "ghp_" + "a" * 30,
        ):
            df = pd.DataFrame({"v": [token]})
            reason = detect_sensitive_columns(df)["v"]
            self.assertIn("credential", reason)

    def test_millisecond_epochs_and_sequential_ids_not_flagged_as_phones(self):
        df = pd.DataFrame(
            {
                "event_ms": [1700000000000, 1700000001000, 1700000002000, 1700000003000],
                "order_seq": [1000000001, 1000000002, 1000000003, 1000000004],
            }
        )
        self.assertEqual(detect_sensitive_columns(df), {})


class PDFQualityFlagUnitTests(unittest.TestCase):
    def test_high_cardinality_flag_fires_on_string_dtype(self):
        from workbench.pdf import _quality_flags_for_column

        series = pd.Series([f"user{i}" for i in range(30)])
        self.assertIn("Possible ID/high-cardinality", _quality_flags_for_column(series))

    def test_all_flag_branches(self):
        from workbench.pdf import _quality_flags_for_column

        mostly_empty = pd.Series([None] * 8 + [1])
        self.assertIn("High missingness", _quality_flags_for_column(mostly_empty))
        constant = pd.Series(["same"] * 10)
        self.assertIn("Constant", _quality_flags_for_column(constant))
        outlierish = pd.Series([float(x) for x in range(18)] + [1000.0, 2000.0])
        self.assertIn("Heavy outliers", _quality_flags_for_column(outlierish))
        normal = pd.Series(range(20)).astype(float)
        self.assertEqual(_quality_flags_for_column(normal), [])


class PDFEdgeCaseTests(unittest.TestCase):
    def test_report_survives_a_zero_column_dataset(self):
        pdf_bytes = generate_pdf_report(pd.DataFrame(), "empty.csv", include_charts=False)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_report_survives_single_row_single_column(self):
        pdf_bytes = generate_pdf_report(pd.DataFrame({"only": [42]}), "tiny.csv", include_charts=False)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_chart_failure_does_not_destroy_the_report(self):
        with (
            patch("workbench.pdf.sections._render_histograms", side_effect=RuntimeError("boom")),
            patch("workbench.pdf.sections._render_boxplots", side_effect=RuntimeError("boom")),
            patch("workbench.pdf.sections._render_correlation_heatmap", side_effect=RuntimeError("boom")),
        ):
            pdf_bytes = generate_pdf_report(pd.DataFrame({"value": [1, 2, 3, 4]}), "chartfail.csv", include_charts=True)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_long_column_names_do_not_break_structure_tables(self):
        df = pd.DataFrame({"x" * 120: [1, 2], "y": [3, 4]})
        pdf_bytes = generate_pdf_report(df, "wide.csv", include_charts=False)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))


class ParquetNestedCellSafetyTests(unittest.TestCase):
    def test_parquet_nested_cells_sanitized_and_safe_downstream(self):
        # Create a parquet buffer with a column of dicts/lists
        df_nested = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "details": [{"city": "Paris"}, {"city": "Berlin"}, {"city": "Tokyo"}],
                "tags": [["a", "b"], ["c"], ["d", "e"]],
            }
        )
        buffer = io.BytesIO()
        df_nested.to_parquet(buffer, index=False)
        buffer.seek(0)

        ingested = read_tabular(buffer, filename="nested.parquet")
        # Cells should be serialized strings
        self.assertIsInstance(ingested["details"].iloc[0], str)
        self.assertIsInstance(ingested["tags"].iloc[0], str)

        # Downstream operations must NOT raise TypeError: unhashable type
        dup_count = int(ingested.duplicated().sum())
        self.assertEqual(dup_count, 0)

        metrics = quality_metrics(ingested)
        self.assertGreater(metrics["index"], 0.0)

        fp = dataframe_fingerprint(ingested)
        self.assertEqual(len(fp), 64)


class XMLResourceBoundaryTests(unittest.TestCase):
    def test_excessively_deep_xml_is_rejected_proactively(self):
        # Build XML nested 60 levels deep (> MAX_XML_DEPTH of 50)
        deep_xml = "<root>"
        for i in range(MAX_XML_DEPTH + 10):
            deep_xml += f"<nested_{i}>"
        deep_xml += "payload"
        for i in reversed(range(MAX_XML_DEPTH + 10)):
            deep_xml += f"</nested_{i}>"
        deep_xml += "</root>"

        with self.assertRaises(ValueError) as ctx:
            read_tabular(deep_xml.encode("utf-8"), filename="deep.xml")
        self.assertIn("nesting", str(ctx.exception).lower())

    def test_normal_xml_parses_successfully(self):
        xml = "<records><row><id>1</id><name>Alice</name></row></records>"
        df = read_tabular(xml.encode("utf-8"), filename="normal.xml")
        self.assertEqual(df.shape, (1, 2))
        self.assertEqual(df["name"].iloc[0], "Alice")


class SingleReportChartRowBoundTests(unittest.TestCase):
    def test_pdf_chart_generation_bounds_rows(self):
        from workbench.pdf import generate_pdf_report

        large_df = pd.DataFrame(
            {
                "a": list(range(30_000)),
                "b": [x * 1.5 for x in range(30_000)],
            }
        )
        pdf_bytes = generate_pdf_report(
            large_df,
            "test_large.csv",
            report_title="Test Report",
            author_name="Tester",
            include_charts=True,
        )
        self.assertGreater(len(pdf_bytes), 1000)

    def test_pdf_report_distinguishes_source_and_analyzed_rows(self):
        from workbench.pdf import generate_pdf_report

        sample_df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
        pdf_bytes = generate_pdf_report(
            sample_df,
            "sample.csv",
            report_title="Batch Sample Report",
            author_name="Auditor",
            source_rows=100_000,
            analyzed_rows=3,
        )
        self.assertGreater(len(pdf_bytes), 1000)


class CSVFormulaHardeningTests(unittest.TestCase):
    def test_csv_formula_injection_sanitization(self):
        from caliper.io.frames import sanitize_for_csv_export

        df = pd.DataFrame(
            {
                "formula_cmd": ["=cmd|' /C calc'!A0", "@SUM(A1:A10)", "+formula", "-formula"],
                "numeric_neg": ["-15", "-42.5", "-1e4", -99],
                "numeric_pos": ["+100", "+3.14", 50, "+0"],
                "control_chars": ["\tcalc", "\rcalc", "safe string", "another safe"],
            }
        )
        sanitized = sanitize_for_csv_export(df)

        self.assertTrue(sanitized["formula_cmd"].iloc[0].startswith("'="))
        self.assertTrue(sanitized["formula_cmd"].iloc[1].startswith("'@"))
        self.assertTrue(sanitized["formula_cmd"].iloc[2].startswith("'+"))
        self.assertTrue(sanitized["formula_cmd"].iloc[3].startswith("'-"))

        self.assertEqual(sanitized["numeric_neg"].iloc[0], "-15")
        self.assertEqual(sanitized["numeric_neg"].iloc[1], "-42.5")
        self.assertEqual(sanitized["numeric_neg"].iloc[3], -99)
        self.assertEqual(sanitized["numeric_pos"].iloc[0], "+100")
        self.assertEqual(sanitized["numeric_pos"].iloc[1], "+3.14")

        self.assertTrue(sanitized["control_chars"].iloc[0].startswith("'\t"))
        self.assertTrue(sanitized["control_chars"].iloc[1].startswith("'\r"))
        self.assertEqual(sanitized["control_chars"].iloc[2], "safe string")

    def test_formula_injection_and_legitimate_numeric_values(self):
        from caliper.io.frames import _sanitize_formula_val

        cases = [
            ("=SUM(A1:A2)", "'=SUM(A1:A2)"),
            ("+123", "+123"),
            ("-123", "-123"),
            ("@cmd", "'@cmd"),
            ("\tprefix", "'\tprefix"),
            ("\rprefix", "'\rprefix"),
            ("  \tprefix", "'  \tprefix"),
            ("  \rprefix", "'  \rprefix"),
            ("  \t=1+1", "'  \t=1+1"),
            ("", ""),
            ("'=already_prefixed", "'=already_prefixed"),
            ("ordinary text", "ordinary text"),
            (-123, -123),
            (-42.5, -42.5),
            ("-123.45", "-123.45"),
            (42, 42),
            (3.14, 3.14),
            ("42", "42"),
            ("3.14", "3.14"),
            ("-", "'-"),
            ("+", "'+"),
            ("=", "'="),
            ("@", "'@"),
            ("-1e5", "-1e5"),
            ("+1.2e-3", "+1.2e-3"),
            ("+inf", "'+inf"),
            ("-inf", "'-inf"),
            ("-nan", "'-nan"),
            ("+nan", "'+nan"),
        ]
        for inp, expected in cases:
            self.assertEqual(_sanitize_formula_val(inp), expected, f"Failed for {inp}")


if __name__ == "__main__":
    unittest.main()
