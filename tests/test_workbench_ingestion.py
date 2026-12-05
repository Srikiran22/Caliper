"""Workbench ingestion, fingerprinting, cache isolation, and session tests."""

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from workbench.config import (
    UnstructuredInputError,
    get_unique_filename,
)
from workbench.data import (
    MAX_TEXT_EXTRACT_CHARS,
    get_dataset_row_count,
    read_tabular,
)
from workbench.data.batch import merge_frames
from workbench.ui.session import (
    dataframe_fingerprint,
    select_working_dataset,
)


class UniversalIngestionTests(unittest.TestCase):
    def test_jsonl_lines_become_rows(self):
        payload = b'{"name": "a", "value": 1}\n{"name": "b", "value": 2}\n'
        df = read_tabular(payload, filename="events.jsonl")
        self.assertEqual(list(df.columns), ["name", "value"])
        self.assertEqual(len(df), 2)

    def test_nested_json_is_flattened(self):
        payload = b'[{"user": {"name": "ann", "age": 30}, "score": 9}]'
        df = read_tabular(payload, filename="users.json")
        self.assertIn("user.name", df.columns)
        self.assertEqual(df.iloc[0]["score"], 9)

    def test_tsv_is_parsed_with_tab_separator(self):
        payload = b"a\tb\n1\t2\n3\t4\n"
        df = read_tabular(payload, filename="table.tsv")
        self.assertEqual(df.shape, (2, 2))

    def test_xml_records_are_flattened(self):
        payload = (
            b"<records><record><id>1</id><name>alpha</name></record>"
            b"<record><id>2</id><name>beta</name></record></records>"
        )
        df = read_tabular(payload, filename="data.xml")
        self.assertEqual(len(df), 2)
        self.assertIn("id", df.columns)

    def test_html_table_is_extracted_without_external_parsers(self):
        payload = (
            b"<html><body><table>"
            b"<tr><th>city</th><th>pop</th></tr>"
            b"<tr><td>paris</td><td>11</td></tr>"
            b"<tr><td>rome</td><td>4</td></tr>"
            b"</table></body></html>"
        )
        df = read_tabular(payload, filename="page.html")
        self.assertEqual(list(df.columns), ["city", "pop"])
        self.assertEqual(len(df), 2)

    def test_delimited_plain_text_parses_natively(self):
        payload = b"x|y\n1|2\n3|4\n"
        df = read_tabular(payload, filename="pipe.txt")
        self.assertEqual(df.shape, (2, 2))

    def test_unstructured_text_raises_unstructured_input_error(self):
        payload = b"The quick brown fox jumps over the lazy dog.\n"
        with self.assertRaises(UnstructuredInputError) as ctx:
            read_tabular(payload, filename="notes.txt")
        self.assertIn("fox", ctx.exception.raw_text)


class TextIngestionPolicyTests(unittest.TestCase):
    """Whitespace must never act as a delimiter: prose raises UnstructuredInputError."""

    def _txt(self, text):
        return read_tabular(text.encode("utf-8"), filename="notes.txt")

    def test_multiline_prose_raises_unstructured_input_error(self):
        prose = (
            "totally unparseable narrative text without commas\n"
            "and more plain sentences follow here\n"
            "a third line of ordinary words\n"
        )
        with self.assertRaises(UnstructuredInputError) as ctx:
            self._txt(prose)
        self.assertIn("narrative", ctx.exception.raw_text)

    def test_prose_with_commas_still_raises_unstructured_input_error(self):
        prose = (
            "Dear reviewer, I write regarding the audit.\nFindings were many, varied, and occasionally, confusing.\n"
        )
        with self.assertRaises(UnstructuredInputError):
            self._txt(prose)

    def test_markdown_prose_is_not_a_table(self):
        markdown = "# Title, a subtitle\nSome sentence, with commas, galore.\n"
        with self.assertRaises(UnstructuredInputError):
            self._txt(markdown)

    def test_varied_sql_is_not_a_table(self):
        sql = "SELECT id, name FROM users;\nSELECT x FROM orders;\n"
        with self.assertRaises(UnstructuredInputError):
            self._txt(sql)

    def test_single_line_text_never_parses(self):
        with self.assertRaises(UnstructuredInputError):
            self._txt("just one line of plain text\n")

    def test_empty_text_raises_unstructured_input_error(self):
        with self.assertRaises(UnstructuredInputError):
            self._txt("")

    def test_comma_delimited_text_still_parses(self):
        df = self._txt("name,value\nalpha,1\nbeta,2\n")
        self.assertEqual(list(df.columns), ["name", "value"])
        self.assertEqual(len(df), 2)

    def test_tab_delimited_txt_still_parses(self):
        df = self._txt("x\ty\n1\t2\n3\t4\n")
        self.assertEqual(df.shape, (2, 2))

    def test_semicolon_delimited_txt_still_parses(self):
        df = self._txt("a;b\n1;2\n3;4\n")
        self.assertEqual(df.shape, (2, 2))

    def test_quoted_csv_with_embedded_commas_parses(self):
        # quote-aware sniffing: naive comma counting would reject this
        payload = 'name,quote\n"alice, primary",1\n"bob, secondary",2\n'
        df = self._txt(payload)
        self.assertEqual(list(df.columns), ["name", "quote"])
        self.assertEqual(len(df), 2)


class BatchMergeTests(unittest.TestCase):
    def test_merge_tracks_source_and_unions_schemas(self):
        frames = [
            ("2023.txt", pd.DataFrame({"question_text": ["q1"], "year": [2023]})),
            ("2024_converted.csv", pd.DataFrame({"question_text": ["q2"], "marks": [2]})),
        ]
        merged = merge_frames(frames)
        self.assertEqual(list(merged.columns)[0], "source_file")
        self.assertEqual(len(merged), 2)
        self.assertIn("year", merged.columns)
        self.assertIn("marks", merged.columns)
        self.assertTrue(merged["year"].isna().iloc[1])
        self.assertEqual(merged["source_file"].iloc[0], "2023.txt")

    def test_merge_rejects_empty_input(self):
        with self.assertRaisesRegex(ValueError, "No data"):
            merge_frames([])

    def test_merge_preserves_an_existing_source_file_column(self):
        merged = merge_frames(
            [
                ("first.csv", pd.DataFrame({"source_file": ["original"], "value": [1]})),
                ("second.csv", pd.DataFrame({"source_file": ["legacy"], "value": [2]})),
            ]
        )
        self.assertEqual(list(merged.columns)[:2], ["uploaded_file", "source_file"])
        self.assertEqual(merged["uploaded_file"].tolist(), ["first.csv", "second.csv"])
        self.assertEqual(merged["source_file"].tolist(), ["original", "legacy"])


class DatasetIdentityTests(unittest.TestCase):
    def test_fingerprint_changes_when_file_content_changes(self):
        import os
        import uuid

        from workbench.config import DATASETS_DIR
        from workbench.ui.session import dataset_fingerprint

        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        name = f"_fp_{uuid.uuid4().hex[:8]}.csv"
        path = DATASETS_DIR / name
        try:
            pd.DataFrame({"v": [1]}).to_csv(path, index=False)
            os.utime(path, ns=(time.time_ns(), time.time_ns()))  # pin lazy-flush mtimes
            fp1 = dataset_fingerprint(name)
            self.assertEqual(fp1, dataset_fingerprint(name))  # stable
            time.sleep(0.02)
            pd.DataFrame({"v": [2]}).to_csv(path, index=False)
            os.utime(path, ns=(time.time_ns() + 1_000_000_000, time.time_ns() + 1_000_000_000))
            fp2 = dataset_fingerprint(name)
            self.assertNotEqual(fp1, fp2)  # content-aware
        finally:
            path.unlink(missing_ok=True)

    def test_results_match_active_handles_legacy_and_stale(self):
        import os
        import time as _time
        import uuid

        from workbench.config import DATASETS_DIR
        from workbench.ui.session import dataset_fingerprint, results_match_active

        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        name = f"_match_{uuid.uuid4().hex[:8]}.csv"
        path = DATASETS_DIR / name
        try:
            pd.DataFrame({"v": [1]}).to_csv(path, index=False)
            fp = dataset_fingerprint(name)

            legacy = {"dataset_name": name}  # no fingerprint yet
            self.assertTrue(results_match_active(legacy, name))
            self.assertFalse(results_match_active(legacy, "unrelated.csv"))

            stale = {"dataset_name": name, "dataset_fingerprint": "deadbeef0000"}
            fresh = {"dataset_name": name, "dataset_fingerprint": fp}
            self.assertTrue(results_match_active(fresh, name))
            self.assertFalse(results_match_active(stale, name))

            _time.sleep(0.02)
            pd.DataFrame({"v": [2]}).to_csv(path, index=False)
            os.utime(path, ns=(time.time_ns() + 1_000_000, time.time_ns() + 1_000_000))
            self.assertFalse(results_match_active(fresh, name))  # file replaced
        finally:
            path.unlink(missing_ok=True)


class DatasetCacheBehaviorTests(unittest.TestCase):
    def test_row_limits_apply_without_breaking_full_load(self):
        import uuid

        from workbench.config import DATASETS_DIR
        from workbench.ui.session import load_dataset_cached

        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        name = f"_cache_probe_{uuid.uuid4().hex[:8]}.csv"
        path = DATASETS_DIR / name
        try:
            pd.DataFrame({"v": range(5)}).to_csv(path, index=False)
            limited = load_dataset_cached(name, max_rows=2)
            full = load_dataset_cached(name, max_rows=None)
            self.assertEqual(len(limited), 2)
            self.assertEqual(len(full), 5)
        finally:
            path.unlink(missing_ok=True)


class SessionStateContractTests(unittest.TestCase):
    def test_init_session_state_provides_safe_defaults(self):
        fake_st = SimpleNamespace(session_state={})
        with patch("workbench.ui.session.st", fake_st):
            from workbench.ui.session import init_session_state, set_active_dataset

            init_session_state()
            self.assertIsNone(fake_st.session_state["current_df"])
            self.assertIsNone(fake_st.session_state["dataset_name"])

            set_active_dataset(pd.DataFrame({"a": [1]}), "demo.csv")
            self.assertEqual(fake_st.session_state["dataset_name"], "demo.csv")

    def test_file_named_like_the_session_label_still_loads_as_a_file(self):
        # regression: startswith("Active Session") used to hijack a stored
        # file whose name begins with the session label and return no frame
        from workbench.ui import session as dataset_ui

        session_df = pd.DataFrame({"a": [1]})
        loaded = []
        colliding_file = "Active Session: x.csv"

        def fake_selectbox(label, options):
            return colliding_file

        fake_st = SimpleNamespace(
            session_state={"current_df": session_df, "dataset_name": "demo.csv"},
            selectbox=fake_selectbox,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
            stop=lambda: None,
        )

        with (
            patch.object(dataset_ui, "st", fake_st),
            patch.object(dataset_ui, "list_dataset_files", return_value=[colliding_file]),
            patch.object(
                dataset_ui,
                "load_dataset_cached",
                side_effect=lambda name, max_rows=None: (loaded.append(name), session_df)[1],
            ),
        ):
            df_out, name_out = dataset_ui.select_working_dataset("Pick:")

        self.assertEqual(name_out, colliding_file)
        self.assertEqual(loaded, [colliding_file])
        self.assertIs(df_out, session_df)


class UploadFilenameDisambiguationTests(unittest.TestCase):
    def test_filename_uniqueness_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            seen = set()

            # First upload of sales.csv -> natural name preserved
            f1 = get_unique_filename("sales.csv", directory=tmp_path, extra_names=seen)
            seen.add(f1)
            (tmp_path / f1).write_text("x", encoding="utf-8")
            self.assertEqual(f1, "sales.csv")

            # Second upload of same name -> sales_1.csv
            f2 = get_unique_filename("sales.csv", directory=tmp_path, extra_names=seen)
            seen.add(f2)
            (tmp_path / f2).write_text("x", encoding="utf-8")
            self.assertEqual(f2, "sales_1.csv")

            # Third upload of same name -> sales_2.csv (NOT sales_2_1.csv)
            f3 = get_unique_filename("sales.csv", directory=tmp_path, extra_names=seen)
            seen.add(f3)
            (tmp_path / f3).write_text("x", encoding="utf-8")
            self.assertEqual(f3, "sales_2.csv")


class DataFrameFingerprintTests(unittest.TestCase):
    def test_equal_dataframes_produce_identical_fingerprint(self):
        df1 = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        df2 = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        self.assertEqual(dataframe_fingerprint(df1), dataframe_fingerprint(df2))
        self.assertEqual(len(dataframe_fingerprint(df1)), 64)

    def test_row_beyond_50_changes_fingerprint(self):
        # 100 rows; modify row index 75
        df1 = pd.DataFrame({"val": list(range(100))})
        df2 = pd.DataFrame({"val": list(range(100))})
        df2.iloc[75, 0] = 999999
        self.assertNotEqual(dataframe_fingerprint(df1), dataframe_fingerprint(df2))

    def test_column_rename_changes_fingerprint(self):
        df1 = pd.DataFrame({"col_a": [1, 2]})
        df2 = pd.DataFrame({"col_b": [1, 2]})
        self.assertNotEqual(dataframe_fingerprint(df1), dataframe_fingerprint(df2))

    def test_dtype_change_changes_fingerprint(self):
        df1 = pd.DataFrame({"a": [1, 2]})
        df2 = pd.DataFrame({"a": [1.0, 2.0]})
        self.assertNotEqual(dataframe_fingerprint(df1), dataframe_fingerprint(df2))

    def test_handles_nested_unhashable_cells_without_error(self):
        df = pd.DataFrame({"nested": [{"key": "val"}, {"key": "val2"}]})
        fp = dataframe_fingerprint(df)
        self.assertEqual(len(fp), 64)


class PreserveUnsavedWorkingDataTests(unittest.TestCase):
    def test_browsing_stored_file_preserves_active_session_dataset(self):
        session_df = pd.DataFrame({"active_data": [10, 20]})
        stored_df = pd.DataFrame({"stored_data": [1, 2]})

        fake_session_state = {
            "current_df": session_df,
            "dataset_name": "working_clean.csv",
            "session_fingerprint": "fake_fp",
        }

        fake_st = SimpleNamespace(
            session_state=fake_session_state,
            selectbox=lambda label, options: "stored.csv",
            warning=lambda *a, **k: None,
            info=lambda *a, **k: None,
            button=lambda *a, **k: False,
            stop=lambda: None,
        )

        with (
            patch("workbench.ui.session.st", fake_st),
            patch("workbench.ui.session.list_dataset_files", return_value=["stored.csv"]),
            patch("workbench.ui.session.load_dataset_cached", return_value=stored_df),
        ):
            loaded_df, chosen_name = select_working_dataset("Choose:")

            # The page receives the stored dataset to view
            self.assertIs(loaded_df, stored_df)
            self.assertEqual(chosen_name, "stored.csv")

            # Crucial: the active session DataFrame was NOT clobbered!
            self.assertIs(fake_session_state["current_df"], session_df)
            self.assertEqual(fake_session_state["dataset_name"], "working_clean.csv")


class BoundedBatchReportTests(unittest.TestCase):
    def test_get_dataset_row_count_and_bounded_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "large.csv"
            # Write 500 rows
            lines = ["id,val\n"] + [f"{i},{i * 2}\n" for i in range(500)]
            csv_path.write_text("".join(lines), encoding="utf-8")

            with patch("workbench.config.limits.DATASETS_DIR", tmp_path):
                total_rows = get_dataset_row_count("large.csv")
                self.assertEqual(total_rows, 500)

                bounded_df = read_tabular(tmp_path / "large.csv", max_rows=100)
                self.assertEqual(len(bounded_df), 100)


class BoundedTextReadingTests(unittest.TestCase):
    def test_unstructured_text_bounded_to_max_chars(self):
        huge_text = "This is non-tabular prose narrative. " * 3000
        payload = huge_text.encode("utf-8")
        self.assertGreater(len(huge_text), MAX_TEXT_EXTRACT_CHARS)

        with self.assertRaises(UnstructuredInputError) as ctx:
            read_tabular(payload, filename="big_prose.txt")

        extracted = ctx.exception.raw_text
        self.assertLessEqual(len(extracted), MAX_TEXT_EXTRACT_CHARS)


class RowCountEdgeCaseTests(unittest.TestCase):
    def test_csv_without_trailing_newline_returns_correct_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "single_row.csv"
            csv_path.write_text("col_a,col_b\nval1,val2", encoding="utf-8")
            with patch("workbench.config.limits.DATASETS_DIR", tmp_path):
                self.assertEqual(get_dataset_row_count("single_row.csv"), 1)

    def test_csv_header_only_without_newline_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "header_only.csv"
            csv_path.write_text("col_a,col_b", encoding="utf-8")
            with patch("workbench.config.limits.DATASETS_DIR", tmp_path):
                self.assertEqual(get_dataset_row_count("header_only.csv"), 0)

    def test_csv_with_multiline_quoted_fields_counts_logical_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "multiline.csv"
            content = 'id,comment\n1,"first line\nsecond line\nthird line"\n2,"single line"'
            csv_path.write_text(content, encoding="utf-8")
            with patch("workbench.config.limits.DATASETS_DIR", tmp_path):
                self.assertEqual(get_dataset_row_count("multiline.csv"), 2)

    def test_jsonl_without_trailing_newline_returns_correct_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jsonl_path = tmp_path / "data.jsonl"
            content = '{"id": 1, "name": "a"}\n{"id": 2, "name": "b"}'
            jsonl_path.write_text(content, encoding="utf-8")
            with patch("workbench.config.limits.DATASETS_DIR", tmp_path):
                self.assertEqual(get_dataset_row_count("data.jsonl"), 2)


class FingerprintCacheRealLookupTests(unittest.TestCase):
    def test_real_cache_hit_does_not_reread_unchanged_file(self):
        from workbench.ui.session import dataset_fingerprint, invalidate_dataset_cache

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fpath = tmp_path / "probe.csv"
            fpath.write_text("a,b\n1,2", encoding="utf-8")

            with patch("workbench.config.limits.DATASETS_DIR", tmp_path):
                invalidate_dataset_cache("probe.csv")
                fp1 = dataset_fingerprint("probe.csv")

                def boom_open(*args, **kwargs):
                    raise RuntimeError("File was reread despite being in cache!")

                with patch.object(Path, "open", boom_open):
                    fp2 = dataset_fingerprint("probe.csv")
                    self.assertEqual(fp1, fp2)

    def test_cache_misses_and_recomputes_after_file_modification(self):
        from workbench.ui.session import dataset_fingerprint, invalidate_dataset_cache

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fpath = tmp_path / "probe_mod.csv"
            fpath.write_text("a,b\n1,2", encoding="utf-8")

            with patch("workbench.config.limits.DATASETS_DIR", tmp_path):
                invalidate_dataset_cache("probe_mod.csv")
                fp1 = dataset_fingerprint("probe_mod.csv")

                fpath.write_text("a,b\n1,2\n3,4", encoding="utf-8")
                fp2 = dataset_fingerprint("probe_mod.csv")
                self.assertNotEqual(fp1, fp2)

    def test_same_size_same_mtime_invalidation_and_force_refresh(self):
        from workbench.ui.session import dataset_fingerprint, invalidate_dataset_cache

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fpath = tmp_path / "probe_same.csv"
            fpath.write_text("a,b\n1,2", encoding="utf-8")
            orig_stat = fpath.stat()

            with patch("workbench.config.limits.DATASETS_DIR", tmp_path):
                invalidate_dataset_cache("probe_same.csv")
                fp1 = dataset_fingerprint("probe_same.csv")
                self.assertEqual(len(fp1), 64)

                # Overwrite with same byte length and preserve mtime
                fpath.write_text("a,b\n3,4", encoding="utf-8")
                import os

                os.utime(fpath, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))

                # Normal call with force_refresh=False hits stat cache
                cached_fp = dataset_fingerprint("probe_same.csv")
                self.assertEqual(cached_fp, fp1)

                # force_refresh=True bypasses cache and hashes full content
                fresh_fp = dataset_fingerprint("probe_same.csv", force_refresh=True)
                self.assertNotEqual(fresh_fp, fp1)
                self.assertEqual(len(fresh_fp), 64)

                # explicit invalidate_dataset_cache evicts the cache entry
                invalidate_dataset_cache("probe_same.csv")
                recomputed_fp = dataset_fingerprint("probe_same.csv")
                self.assertEqual(recomputed_fp, fresh_fp)


class CleaningUploadDiskCollisionTests(unittest.TestCase):
    def test_upload_with_same_name_as_disk_file_uses_dataframe_fingerprint(self):
        from workbench.ui.session import dataframe_fingerprint, dataset_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            disk_file = tmp_path / "data.csv"
            disk_file.write_text("a,b\n1,2", encoding="utf-8")

            uploaded_df = pd.DataFrame({"a": [99, 100], "b": [200, 300]})

            with patch("workbench.config.limits.DATASETS_DIR", tmp_path):
                disk_fp = dataset_fingerprint("data.csv")
                upload_fp = dataframe_fingerprint(uploaded_df)
                self.assertNotEqual(disk_fp, upload_fp)


class HTMLSpanHandlingTests(unittest.TestCase):
    def test_html_colspan_expands_columns(self):
        html = """
        <table>
          <tr><th>Name</th><th colspan="2">Details</th></tr>
          <tr><td>Alice</td><td>Developer</td><td>London</td></tr>
        </table>
        """
        df = read_tabular(html.encode("utf-8"), filename="table.html")
        self.assertEqual(df.shape[1], 3)
        self.assertEqual(list(df.columns[:2]), ["Name", "Details"])

    def test_html_rowspan_triggers_ai_conversion(self):
        html = """
        <table>
          <tr><th>Name</th><th>Quarter</th><th>Revenue</th></tr>
          <tr><td rowspan="2">Acme</td><td>Q1</td><td>100</td></tr>
          <tr><td>Q2</td><td>120</td></tr>
        </table>
        """
        with self.assertRaises(UnstructuredInputError):
            read_tabular(html.encode("utf-8"), filename="complex_table.html")


if __name__ == "__main__":
    unittest.main()
