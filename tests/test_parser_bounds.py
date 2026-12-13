"""Parser limits, multi-encoding XML DTD/entity guards, streaming bounds, and concurrency tests."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from caliper.io.delimited import _read_delimited_text
from caliper.io.structured import _read_json_from_buffer, _read_parquet_from_buffer
from workbench.config import (
    MAX_INGESTION_COLUMNS,
    MAX_INGESTION_ROWS,
    UnstructuredInputError,
    atomic_write,
    list_dataset_files,
)
from workbench.data import (
    MAX_TEXT_EXTRACT_CHARS,
    _read_html_from_buffer,
    _read_xml_from_buffer,
    read_tabular,
)
from workbench.data.drift import column_drift_rows
from workbench.security import _check_zip_bomb, save_trained_model


class PathsHardeningTests(unittest.TestCase):
    """Universal ingestion row limits, column limits, atomic writes, and format safety."""

    def test_json_column_explosion_rejected(self):
        """JSON records with > MAX_INGESTION_COLUMNS unique keys must be rejected before normalization."""
        # Create a JSON with 250 unique keys across records
        records = [{f"key_{i}": i} for i in range(MAX_INGESTION_COLUMNS + 50)]
        payload = json.dumps(records).encode("utf-8")
        buf = io.BytesIO(payload)
        with self.assertRaises(ValueError) as ctx:
            _read_json_from_buffer(buf)
        self.assertIn("exceeding the maximum limit", str(ctx.exception))

    def test_xml_column_explosion_rejected(self):
        """XML with > MAX_INGESTION_COLUMNS unique child tags must be rejected before normalization."""
        elements = "".join(f"<attr_{i}>{i}</attr_{i}>" for i in range(MAX_INGESTION_COLUMNS + 50))
        xml_content = f"<root><record>{elements}</record></root>".encode()
        buf = io.BytesIO(xml_content)
        with self.assertRaises(ValueError) as ctx:
            _read_xml_from_buffer(buf)
        self.assertIn("exceeds the maximum supported limit", str(ctx.exception))

    def test_max_ingestion_columns_enforced_in_read_tabular(self):
        """read_tabular must reject any file producing > MAX_INGESTION_COLUMNS."""
        header = ",".join(f"col_{i}" for i in range(MAX_INGESTION_COLUMNS + 10))
        row = ",".join("1" for _ in range(MAX_INGESTION_COLUMNS + 10))
        csv_data = f"{header}\n{row}\n".encode()
        with self.assertRaises(ValueError) as ctx:
            read_tabular(io.BytesIO(csv_data), filename="too_wide.csv")
        self.assertIn("exceeds the maximum supported limit", str(ctx.exception))

    def test_max_ingestion_rows_enforced_in_read_tabular(self):
        """read_tabular must reject datasets exceeding MAX_INGESTION_ROWS."""
        # Mock underlying parser returning MAX_INGESTION_ROWS + 1
        with patch("caliper.io.readers._read_csv_from_buffer") as mock_csv:
            mock_csv.return_value = pd.DataFrame({"a": range(MAX_INGESTION_ROWS + 1)})
            with self.assertRaises(ValueError) as ctx:
                read_tabular(b"a\n1", filename="oversized.csv")
            self.assertIn("exceeds the maximum supported limit", str(ctx.exception))

    def test_parquet_fails_closed_without_unsafe_fallback(self):
        """Corrupt or unsupported Parquet buffer fails closed without unconstrained fallback."""
        buf = io.BytesIO(b"PAR1invalidbytesPAR1")
        with self.assertRaises(ValueError):
            _read_parquet_from_buffer(buf)

    def test_bounded_html_text_extraction(self):
        """HTML without tables raises UnstructuredInputError with text capped at MAX_TEXT_EXTRACT_CHARS."""
        huge_html = "<html><body>" + ("<p>Text segment </p>" * 10000) + "</body></html>"
        buf = io.BytesIO(huge_html.encode("utf-8"))
        with self.assertRaises(UnstructuredInputError) as ctx:
            _read_html_from_buffer(buf)
        self.assertLessEqual(len(ctx.exception.raw_text), MAX_TEXT_EXTRACT_CHARS)

    def test_excel_zip_bomb_check_catches_suspicious_archive(self):
        """_check_zip_bomb rejects zip files with excessive uncompressed size or expansion ratio."""
        import zipfile

        # 1. Assert uncompressed size limit (e.g. 100 MB ceiling)
        buf_size = io.BytesIO()
        with zipfile.ZipFile(buf_size, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/worksheets/sheet1.xml", b"0" * (105 * 1024 * 1024))
        buf_size.seek(0)
        with self.assertRaises(ValueError) as ctx_size:
            _check_zip_bomb(buf_size, max_uncompressed_bytes=100 * 1024 * 1024)
        self.assertIn("exceeds safety limit of 100 mb", str(ctx_size.exception).lower())

        # 2. Assert expansion ratio limit (>100:1 ratio and >50 MB uncompressed)
        buf_ratio = io.BytesIO()
        with zipfile.ZipFile(buf_ratio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/worksheets/sheet1.xml", b"0" * (55 * 1024 * 1024))
        buf_ratio.seek(0)
        with self.assertRaises(ValueError) as ctx_ratio:
            _check_zip_bomb(buf_ratio, max_uncompressed_bytes=100 * 1024 * 1024, max_ratio=100.0)
        self.assertIn("expansion ratio", str(ctx_ratio.exception).lower())

        # 3. Control case: small repetitive archive (< 50 MB) passes without false positive
        buf_control = io.BytesIO()
        with zipfile.ZipFile(buf_control, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/worksheets/sheet1.xml", b"0" * (200 * 1024))
        buf_control.seek(0)
        _check_zip_bomb(buf_control, max_uncompressed_bytes=100 * 1024 * 1024, max_ratio=100.0)

        # 4. Spoofed ZipInfo headers must not defeat streaming decompression cap
        buf_spoof = io.BytesIO()
        with zipfile.ZipFile(buf_spoof, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/worksheets/sheet1.xml", b"A" * (600 * 1024))
        raw = bytearray(buf_spoof.getvalue())
        orig_len = (600 * 1024).to_bytes(4, "little")
        spoof_len = (16).to_bytes(4, "little")
        raw = raw.replace(orig_len, spoof_len)
        with self.assertRaises(ValueError):
            _check_zip_bomb(io.BytesIO(bytes(raw)), max_uncompressed_bytes=200 * 1024)

    def test_zip_bomb_rejects_excessive_tiny_members(self):
        """_check_zip_bomb rejects archives exceeding MAX_ZIP_MEMBERS even if uncompressed size is tiny."""
        import zipfile

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            for i in range(10_001):
                zf.writestr(f"empty_{i}.txt", b"")
        buf.seek(0)
        with self.assertRaisesRegex(ValueError, "member limit"):
            _check_zip_bomb(buf)

    def test_get_dataset_row_count_checks_zip_bomb_before_openpyxl(self):
        import zipfile
        from unittest.mock import patch

        from workbench.data import get_dataset_row_count

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            xlsx_path = tmp_p / "bomb.xlsx"
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("xl/worksheets/sheet1.xml", b"0" * (55 * 1024 * 1024))
            xlsx_path.write_bytes(buf.getvalue())

            with (
                patch("workbench.config.limits.DATASETS_DIR", tmp_p),
                patch("openpyxl.load_workbook", side_effect=AssertionError("openpyxl should not open flagged xlsx")),
            ):
                with self.assertRaises(ValueError):
                    get_dataset_row_count("bomb.xlsx")

    def test_atomic_write_success_and_cleanup(self):
        """atomic_write safely writes files and cleans up temp files upon failure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "test_file.txt"
            atomic_write(target, "hello atomic world", mode="w", encoding="utf-8")
            self.assertTrue(target.is_file())
            self.assertEqual(target.read_text(encoding="utf-8"), "hello atomic world")

            # Binary mode
            target_bin = Path(tmpdir) / "test_file.bin"
            atomic_write(target_bin, b"\x00\x01\x02", mode="wb")
            self.assertTrue(target_bin.is_file())
            self.assertEqual(target_bin.read_bytes(), b"\x00\x01\x02")

            # Replacement + file fsync called before os.replace + cleanup after replace failure
            fsync_order: list[str] = []
            orig_fsync = os.fsync
            orig_replace = os.replace

            def _track_fsync(fd):
                fsync_order.append("fsync")
                return orig_fsync(fd)

            def _track_replace(src, dst):
                fsync_order.append("replace")
                return orig_replace(src, dst)

            with patch("os.fsync", side_effect=_track_fsync), patch("os.replace", side_effect=_track_replace):
                atomic_write(target, "replaced content", mode="w", encoding="utf-8")
            self.assertGreaterEqual(fsync_order.count("fsync"), 1)
            self.assertEqual(fsync_order[0], "fsync")
            self.assertIn("replace", fsync_order)
            self.assertEqual(target.read_text(encoding="utf-8"), "replaced content")

            with patch("os.replace", side_effect=OSError("disk replace failure")):
                with self.assertRaises(OSError):
                    atomic_write(target, "should not overwrite", mode="w", encoding="utf-8")
            self.assertEqual(target.read_text(encoding="utf-8"), "replaced content")
            leftover_temps = [p for p in Path(tmpdir).iterdir() if ".tmp." in p.name]
            self.assertEqual(leftover_temps, [])

    def test_atomic_write_concurrency_no_collision(self):
        """Concurrent atomic writes cannot collide on temporary file names or leave orphans."""
        import concurrent.futures

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "concurrent_test.txt"
            num_threads = 20

            def worker(idx):
                payload = f"content_from_worker_{idx:03d}\n"
                atomic_write(target, payload, mode="w", encoding="utf-8")
                return idx

            with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
                futures = [executor.submit(worker, i) for i in range(num_threads)]
                results = [f.result() for f in concurrent.futures.as_completed(futures)]

            self.assertEqual(len(results), num_threads)
            self.assertTrue(target.is_file())
            # Final file must be valid content from one of the workers (not truncated or interleaved)
            content = target.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("content_from_worker_"))
            self.assertTrue(content.endswith("\n"))

            # No lingering temporary files in directory
            all_files = list(Path(tmpdir).iterdir())
            self.assertEqual(len(all_files), 1)
            self.assertEqual(all_files[0].name, "concurrent_test.txt")

    def test_save_trained_model_concurrency_no_collision(self):
        """Concurrent save_trained_model writes use unique temporary files and succeed."""
        import concurrent.futures

        with tempfile.TemporaryDirectory() as tmpdir:
            from sklearn.dummy import DummyClassifier

            clf = DummyClassifier(strategy="most_frequent")
            clf.fit([[0], [1]], [0, 1])
            model_dir = Path(tmpdir) / "models"
            num_threads = 10
            res = {
                "pipeline": clf,
                "problem_type": "Classification",
                "target_col": "target",
                "accuracy": 0.95,
            }

            def worker(idx):
                return save_trained_model(res, f"model_{idx}", directory=model_dir)

            with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
                futures = [executor.submit(worker, i) for i in range(num_threads)]
                saved_paths = [f.result() for f in concurrent.futures.as_completed(futures)]

            self.assertEqual(len(saved_paths), num_threads)
            for p in saved_paths:
                self.assertTrue(p.is_file())

            # No lingering temporary files
            lingering = [f for f in model_dir.iterdir() if ".tmp." in f.name]
            self.assertEqual(len(lingering), 0)

    def test_utf8_bom_encoding_cleanly_handled(self):
        """CSV with UTF-8 BOM must parse first column header without leading BOM token."""
        bom_csv = b"\xef\xbb\xbfid,name\n1,Alice\n2,Bob\n"
        df = read_tabular(io.BytesIO(bom_csv), filename="bom.csv")
        self.assertIn("id", df.columns)
        self.assertNotIn("\ufeffid", df.columns)

    def test_delimited_text_ignores_colons_in_timestamps(self):
        """Plain text delimited reader does not split on ':' (preserves timestamps/log headers)."""
        log_content = (
            "timestamp,level,message\n"
            "2026-10-01 12:00:01,INFO,Service started\n"
            "2026-10-01 12:00:02,INFO,Task running\n"
            "2026-10-01 12:00:03,ERROR,Timeout occurred\n"
        )
        df = _read_delimited_text(log_content)
        self.assertIsNotNone(df)
        self.assertEqual(df.shape[1], 3)
        self.assertIn("2026-10-01 12:00:01", df.iloc[0, 0])

    def test_list_dataset_files_rejects_symlink_escaping_root(self):
        """list_dataset_files ignores symlinks that resolve outside the datasets directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ds_root = Path(tmpdir) / "Datasets"
            outside = Path(tmpdir) / "Outside"
            ds_root.mkdir()
            outside.mkdir()

            (outside / "secret.csv").write_text("a,b\n1,2", encoding="utf-8")
            (ds_root / "legit.csv").write_text("x,y\n3,4", encoding="utf-8")

            symlink = ds_root / "link_to_outside.csv"
            try:
                os.symlink(outside / "secret.csv", symlink)
            except OSError:
                return  # Skip if symlink permissions not granted on current OS

            files = list_dataset_files(directory=ds_root)
            self.assertIn("legit.csv", files)
            self.assertNotIn("link_to_outside.csv", files)


class XMLMultiEncodingHardeningTests(unittest.TestCase):
    def test_utf16_internal_entity_rejected(self):
        payload = """<?xml version="1.0" encoding="utf-16"?>
<!DOCTYPE lolz [
  <!ENTITY a "EXPANDED_ENTITY">
]>
<root><row><val>&a;</val></row></root>""".encode("utf-16")
        with self.assertRaisesRegex(ValueError, "DTD/entity"):
            read_tabular(payload, filename="exploit.xml")

    def test_utf16le_doctype_rejected(self):
        payload = """<?xml version="1.0" encoding="utf-16"?>
<!DOCTYPE root SYSTEM "evil.dtd">
<root><row><val>1</val></row></root>""".encode("utf-16le")
        with self.assertRaisesRegex(ValueError, "DTD/entity"):
            read_tabular(payload, filename="exploit_le.xml")

    def test_utf16be_doctype_rejected(self):
        payload = """<?xml version="1.0" encoding="utf-16"?>
<!DOCTYPE root [ <!ENTITY test "x"> ]>
<root><row><val>1</val></row></root>""".encode("utf-16be")
        with self.assertRaisesRegex(ValueError, "DTD/entity"):
            read_tabular(payload, filename="exploit_be.xml")

    def test_utf32_doctype_rejected(self):
        payload = """<?xml version="1.0" encoding="utf-32"?>
<!DOCTYPE root [ <!ENTITY x "32bit"> ]>
<root><row><val>&x;</val></row></root>""".encode("utf-32")
        with self.assertRaisesRegex(ValueError, "DTD/entity"):
            read_tabular(payload, filename="exploit_32.xml")

    def test_padded_utf16_doctype_rejected(self):
        pad = "<!--" + "A" * 70000 + "-->"
        payload = f"""<?xml version="1.0" encoding="utf-16"?>{pad}<!DOCTYPE root><root><row><val>1</val></row></root>""".encode(
            "utf-16"
        )
        with self.assertRaisesRegex(ValueError, "DTD/entity"):
            read_tabular(payload, filename="padded_utf16.xml")

    def test_valid_utf16_xml_parses_successfully(self):
        payload = """<?xml version="1.0" encoding="utf-16"?>
<root>
  <row><id>1</id><name>Alice</name></row>
  <row><id>2</id><name>Bob</name></row>
</root>""".encode("utf-16")
        df = read_tabular(payload, filename="valid_utf16.xml")
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df.columns), ["id", "name"])
        self.assertEqual(df["name"].tolist(), ["Alice", "Bob"])


class IngestionBoundingTests(unittest.TestCase):
    def test_parquet_row_bounding(self):
        df_large = pd.DataFrame({"id": range(100), "val": [f"val_{i}" for i in range(100)]})
        buf = io.BytesIO()
        df_large.to_parquet(buf, index=False)
        buf.seek(0)
        bounded = read_tabular(buf, filename="data.parquet", max_rows=7)
        self.assertEqual(len(bounded), 7)
        self.assertEqual(bounded["id"].tolist(), list(range(7)))

    def test_json_row_bounding(self):
        records = [{"a": i, "b": f"str_{i}"} for i in range(50)]
        import json

        payload = json.dumps(records).encode("utf-8")
        bounded = read_tabular(payload, filename="data.json", max_rows=4)
        self.assertEqual(len(bounded), 4)
        self.assertEqual(bounded["a"].tolist(), [0, 1, 2, 3])

    def test_xml_row_bounding(self):
        rows = "".join(f"<row><id>{i}</id><val>{i * 2}</val></row>" for i in range(50))
        payload = f"<root>{rows}</root>".encode()
        bounded = read_tabular(payload, filename="data.xml", max_rows=5)
        self.assertEqual(len(bounded), 5)
        self.assertEqual(bounded["id"].tolist(), ["0", "1", "2", "3", "4"])

    def test_html_row_bounding(self):
        rows = "".join(f"<tr><td>{i}</td><td>val_{i}</td></tr>" for i in range(50))
        payload = f"<table><tr><th>ID</th><th>Val</th></tr>{rows}</table>".encode()
        bounded = read_tabular(payload, filename="data.html", max_rows=6)
        self.assertEqual(len(bounded), 6)

    def test_json_streaming_bounds_materialization(self):
        # Items beyond max_rows contain invalid JSON syntax. Incremental streaming must
        # succeed and materialize only the requested rows without parsing trailing invalid syntax.
        payload = b'[{"id": 1, "name": "A"}, {"id": 2, "name": "B"}, INVALID_TRAILING_PAYLOAD'
        bounded = read_tabular(payload, filename="stream.json", max_rows=2)
        self.assertEqual(len(bounded), 2)
        self.assertEqual(bounded["id"].tolist(), [1, 2])
        self.assertEqual(bounded["name"].tolist(), ["A", "B"])
        with self.assertRaises(ValueError):
            read_tabular(payload, filename="stream.json", max_rows=5)

    def test_xml_streaming_bounds_materialization(self):
        # Elements beyond max_rows contain malformed XML syntax. iterparse early-stop must
        # succeed and materialize only the requested rows without parsing trailing broken elements.
        payload = b"<root><row><id>1</id><name>A</name></row><row><id>2</id><name>B</name></row><unclosed_tag>"
        bounded = read_tabular(payload, filename="stream.xml", max_rows=2)
        self.assertEqual(len(bounded), 2)
        self.assertEqual(bounded["id"].tolist(), ["1", "2"])
        self.assertEqual(bounded["name"].tolist(), ["A", "B"])
        with self.assertRaises(ValueError):
            read_tabular(payload, filename="stream.xml", max_rows=5)


class AdversarialIngestionTests(unittest.TestCase):
    def test_json_scalar_array_without_max_rows(self):
        # JSON arrays of scalar primitives (ints, strings, floats)
        df_int = read_tabular(b"[1, 2, 3]", filename="ints.json")
        self.assertEqual(len(df_int), 3)
        self.assertEqual(list(df_int.columns), ["0"])
        self.assertEqual(df_int["0"].tolist(), [1, 2, 3])

        df_str = read_tabular(b'["alpha", "beta", "gamma"]', filename="strings.json")
        self.assertEqual(len(df_str), 3)
        self.assertEqual(list(df_str.columns), ["0"])
        self.assertEqual(df_str["0"].tolist(), ["alpha", "beta", "gamma"])

    def test_json_scalar_array_with_max_rows(self):
        # Scalar primitives with max_rows streaming early stop
        df_bounded = read_tabular(b"[10, 20, 30, 40, 50]", filename="ints_stream.json", max_rows=3)
        self.assertEqual(len(df_bounded), 3)
        self.assertEqual(list(df_bounded.columns), ["0"])
        self.assertEqual(df_bounded["0"].tolist(), [10, 20, 30])

    def test_html_multi_table_with_max_rows_selects_main_table(self):
        # Nav table has 3 rows; main data table has 10 rows.
        # With max_rows=2, the main table must be selected (not hijacked by nav table)
        # and bounded to 2 data rows.
        html_payload = (
            b"<html><body>"
            b"<table><tr><td>Nav 1</td></tr><tr><td>Nav 2</td></tr><tr><td>Nav 3</td></tr></table>"
            b"<table><tr><th>ID</th><th>Name</th><th>Score</th></tr>"
            + b"".join(f"<tr><td>{i}</td><td>User_{i}</td><td>{i * 10}</td></tr>".encode() for i in range(1, 11))
            + b"</table></body></html>"
        )
        df = read_tabular(html_payload, filename="report.html", max_rows=2)
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df.columns), ["ID", "Name", "Score"])
        self.assertEqual(df["ID"].tolist(), ["1", "2"])

    def test_html_multi_table_without_max_rows_selects_main_table(self):
        html_payload = (
            b"<html><body>"
            b"<table><tr><td>Nav 1</td></tr><tr><td>Nav 2</td></tr></table>"
            b"<table><tr><th>ID</th><th>Name</th></tr>"
            b"<tr><td>1</td><td>Alice</td></tr><tr><td>2</td><td>Bob</td></tr><tr><td>3</td><td>Charlie</td></tr>"
            b"</table></body></html>"
        )
        df = read_tabular(html_payload, filename="report.html")
        self.assertEqual(len(df), 3)
        self.assertEqual(list(df.columns), ["ID", "Name"])

    def test_column_drift_rows_unhashable_cells_accurate_uniqueness(self):
        # In-memory DataFrames with unhashable structures (lists, dicts, arrays)
        df_a = pd.DataFrame(
            {
                "lists": [[1, 2], [1, 2], [3, 4], None],
                "dicts": [{"a": 1, "b": 2}, {"b": 2, "a": 1}, {"a": 2}, None],
                "arrays": [np.array([1, 2]), np.array([1, 2]), np.array([3, 4]), None],
            }
        )
        df_b = pd.DataFrame(
            {
                "lists": [[1, 2], [5, 6], [7, 8], [9, 10]],
                "dicts": [{"x": 1}, {"x": 2}, {"x": 3}, {"x": 4}],
                "arrays": [np.array([1, 2]), np.array([5, 6]), np.array([7, 8]), np.array([9, 10])],
            }
        )
        rows = column_drift_rows(df_a, df_b)
        self.assertEqual(len(rows), 3)
        row_map = {r["Column"]: r for r in rows}

        # Accurate uniqueness counts: [1, 2] duplicated in A -> 2 unique; 4 distinct in B -> 4 unique
        self.assertEqual(row_map["lists"]["Unique A"], 2)
        self.assertEqual(row_map["lists"]["Unique B"], 4)

        # Dict key order normalization: {"a": 1, "b": 2} == {"b": 2, "a": 1} -> 2 unique in A; 4 in B
        self.assertEqual(row_map["dicts"]["Unique A"], 2)
        self.assertEqual(row_map["dicts"]["Unique B"], 4)

        # NumPy arrays: [1, 2] duplicated in A -> 2 unique; 4 in B
        self.assertEqual(row_map["arrays"]["Unique A"], 2)
        self.assertEqual(row_map["arrays"]["Unique B"], 4)


class ConcurrencyAndManifestHardeningTests(unittest.TestCase):
    def test_concurrent_get_unique_filename_reservations(self):
        import concurrent.futures
        import tempfile
        from pathlib import Path

        from workbench.config import get_unique_filename

        with tempfile.TemporaryDirectory() as tmpdir:
            target_dir = Path(tmpdir)
            num_threads = 10
            names = []

            def worker():
                return get_unique_filename("data.csv", directory=target_dir)

            with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
                futures = [executor.submit(worker) for _ in range(num_threads)]
                for f in concurrent.futures.as_completed(futures):
                    names.append(f.result())

            self.assertEqual(len(names), num_threads)
            self.assertEqual(len(set(names)), num_threads, "Concurrent reservations produced duplicate names!")


class DatasetDeletionTests(unittest.TestCase):
    def test_delete_dataset_traversal_protection(self):
        from workbench.config import delete_dataset

        with self.assertRaises(ValueError):
            delete_dataset("../../etc/passwd")

    def test_delete_dataset_refuses_symlinks_without_deleting_target(self):
        from workbench.config import delete_dataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ds_dir = root / "Datasets"
            ds_dir.mkdir()
            victim = ds_dir / "victim.csv"
            victim.write_text("a,b\n1,2\n", encoding="utf-8")
            link = ds_dir / "evil_link.csv"
            try:
                os.symlink(victim, link)
            except OSError:
                # Non-elevated Windows fallback: simulate link resolving to victim cleanly
                link.write_text("placeholder", encoding="utf-8")
                orig_is_symlink = Path.is_symlink

                def _fake_is_symlink(self_path: Path) -> bool:
                    if self_path.name == "evil_link.csv":
                        return True
                    return orig_is_symlink(self_path)

                with patch.object(Path, "is_symlink", _fake_is_symlink):
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        delete_dataset("evil_link.csv", directory=ds_dir)
                self.assertTrue(victim.is_file())
                return

            with self.assertRaisesRegex(ValueError, "symlink"):
                delete_dataset("evil_link.csv", directory=ds_dir)
            self.assertTrue(victim.is_file(), "Symlink target must NEVER be deleted!")


class QuickPasteStreamingBoundaryTests(unittest.TestCase):
    """Regression tests for Feature F3.2: quick paste streaming boundary enforcement and custom delimiter support."""

    def test_read_tabular_custom_delimiter_pipe_and_semicolon(self):
        pipe_data = b"col_a|col_b|col_c\n1|2|3\n4|5|6\n"
        df_pipe = read_tabular(io.BytesIO(pipe_data), filename="pasted.csv", sep="|")
        self.assertEqual(df_pipe.shape, (2, 3))
        self.assertListEqual(list(df_pipe.columns), ["col_a", "col_b", "col_c"])

        semi_data = b"id;score;label\n10;99.5;Alpha\n20;88.0;Beta\n"
        df_semi = read_tabular(io.BytesIO(semi_data), filename="pasted.csv", sep=";")
        self.assertEqual(df_semi.shape, (2, 3))
        self.assertListEqual(list(df_semi.columns), ["id", "score", "label"])

    def test_read_tabular_accepts_raw_string_and_stringio(self):
        raw_str = "x,y\n10,20\n30,40\n"
        df_str = read_tabular(raw_str, filename="test_str.csv", sep=",")
        self.assertEqual(df_str.shape, (2, 2))

        str_io = io.StringIO(raw_str)
        df_io = read_tabular(str_io, filename="test_io.csv", sep=",")
        self.assertEqual(df_io.shape, (2, 2))

    def test_quick_paste_streaming_row_limit_enforced(self):
        with patch("caliper.io.bounds.pd.read_csv") as mock_read:
            mock_chunk = pd.DataFrame({"a": range(1_000_001)})
            mock_read.return_value = [mock_chunk]
            with self.assertRaises(ValueError) as ctx:
                read_tabular(io.BytesIO(b"a\n1"), filename="pasted.csv", sep=",")
            self.assertIn("exceeds the maximum supported limit", str(ctx.exception).lower())

    def test_quick_paste_column_limit_enforced_on_header(self):
        wide_header = "|".join(f"c_{i}" for i in range(250)) + "\n"
        wide_row = "|".join("1" for _ in range(250)) + "\n"
        payload = (wide_header + wide_row).encode("utf-8")
        with self.assertRaises(ValueError) as ctx:
            read_tabular(io.BytesIO(payload), filename="pasted.csv", sep="|")
        self.assertIn("exceeds the maximum supported limit of 200 columns", str(ctx.exception))

    def test_quick_paste_cell_limit_enforced(self):
        buf = io.BytesIO(b"a|b|c\n1|2|3\n")
        with patch("workbench.config.limits.MAX_INGESTION_CELLS", 2):
            with self.assertRaises(ValueError) as ctx:
                read_tabular(buf, filename="pasted.csv", sep="|")
            self.assertIn("exceeds the maximum supported limit", str(ctx.exception).lower())

    def test_quick_paste_memory_ceiling_enforced(self):
        buf = io.BytesIO(b"a,b\n1,2\n")
        with patch("workbench.config.limits.ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES", 10):
            with self.assertRaises(ValueError) as ctx:
                read_tabular(buf, filename="pasted.csv", sep=",")
            self.assertIn("exceeds the maximum allowed memory budget", str(ctx.exception).lower())


class MarkupAndParquetHardeningTests(unittest.TestCase):
    def test_nested_html_table_preserves_outer_table(self):
        html = """
        <table>
          <tr><th>Name</th><th>Nested</th></tr>
          <tr><td>Alice</td><td><table><tr><th>K</th></tr><tr><td>V</td></tr></table></td></tr>
          <tr><td>Bob</td><td>Plain</td></tr>
        </table>
        """
        df = read_tabular(html.encode("utf-8"), filename="nested.html")
        self.assertEqual(list(df.columns), ["Name", "Nested"])
        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[0]["Name"], "Alice")

    def test_xml_cdata_containing_doctype_text_is_not_rejected(self):
        xml = b"<records><record><id>1</id><note><![CDATA[example <!DOCTYPE html> snippet]]></note></record></records>"
        df = read_tabular(xml, filename="cdata.xml")
        self.assertEqual(len(df), 1)
        self.assertIn("<!DOCTYPE html>", df.iloc[0]["note"])

    def test_parquet_reader_aborts_early_on_batch_memory_limit(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        tbl = pa.table({"a": list(range(5000)), "b": ["x" * 20] * 5000})
        buf = io.BytesIO()
        pq.write_table(tbl, buf, row_group_size=1000)
        buf.seek(0)
        with patch("workbench.config.limits.ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES", 1024):
            with self.assertRaisesRegex(ValueError, "memory"):
                read_tabular(buf, filename="big.parquet")


class JSONAndJSONLStreamingHardeningTests(unittest.TestCase):
    """Regression tests for BOM decoding, JSON-aware streaming scanner, and multi-line JSONL bounds."""

    def test_json_bom_encodings_utf8_utf16_utf32_supported(self):
        import codecs

        rows_json = json.dumps([{"id": 1, "label": "café"}, {"id": 2, "label": "naïve"}])
        encodings = [
            ("utf-8", rows_json.encode("utf-8")),
            ("utf-8-sig", codecs.BOM_UTF8 + rows_json.encode("utf-8")),
            ("utf-16-le", codecs.BOM_UTF16_LE + rows_json.encode("utf-16-le")),
            ("utf-16-be", codecs.BOM_UTF16_BE + rows_json.encode("utf-16-be")),
            ("utf-32-le", codecs.BOM_UTF32_LE + rows_json.encode("utf-32-le")),
            ("utf-32-be", codecs.BOM_UTF32_BE + rows_json.encode("utf-32-be")),
        ]
        for label, payload in encodings:
            with self.subTest(encoding=label):
                df = read_tabular(io.BytesIO(payload), filename="bom.json", max_rows=2)
                self.assertEqual(len(df), 2)
                self.assertEqual(df["id"].tolist(), [1, 2])
                self.assertEqual(df["label"].tolist(), ["café", "naïve"])

    def test_large_columnar_json_with_quoted_keys_and_escapes_streams(self):
        # Exceeds 2 MiB unstreamable ceiling; strings contain '"enabled": true' and escaped quotes/brackets.
        filler = 'prefix "enabled": true, "arr": [1, 2], tail \\ ' + ("x" * 240)
        n_rows = 9000
        payload = json.dumps({"id": list(range(n_rows)), "note": [filler] * n_rows}).encode("utf-8")
        self.assertGreater(len(payload), 2 * 1024 * 1024)

        df = read_tabular(io.BytesIO(payload), filename="large_columnar.json", max_rows=5)
        self.assertEqual(len(df), 5)
        self.assertEqual(list(df.columns), ["id", "note"])
        self.assertEqual(df["id"].tolist(), [0, 1, 2, 3, 4])
        self.assertIn('"enabled": true', df["note"].iloc[0])

    def test_json_chunk_boundaries_inside_escaped_strings_and_unicode(self):
        # Construct record-array JSON with escaped quotes and 4-byte UTF-8 emoji straddling 64 KiB read boundaries
        pad_str = ("a" * 65500) + '"🚀"\\' + ("b" * 200)
        records = [{"idx": 0, "txt": pad_str}, {"idx": 1, "txt": "next"}, {"idx": 2, "txt": "third"}]
        payload = json.dumps({"meta": {"text": '"scalar": 1'}, "rows": records}, ensure_ascii=False).encode("utf-8")

        df = read_tabular(io.BytesIO(payload), filename="boundary.json", max_rows=2)
        self.assertEqual(len(df), 2)
        self.assertEqual(df["idx"].tolist(), [0, 1])
        self.assertEqual(df["txt"].iloc[0], pad_str)

    def test_json_streaming_drops_consumed_prefix_in_record_array(self):
        from caliper.io.json_stream import _JsonStreamCursor, _stream_root_object

        records = [{"idx": i, "txt": "z" * 4096} for i in range(60)]
        payload = json.dumps({"meta": {"source": "huge"}, "records": records}).encode("utf-8")
        self.assertGreater(len(payload), 240_000)

        max_buf_seen = 0
        orig_compact = _JsonStreamCursor.compact

        def _spy_compact(cursor_self: _JsonStreamCursor) -> None:
            nonlocal max_buf_seen
            orig_compact(cursor_self)
            max_buf_seen = max(max_buf_seen, len(cursor_self.buf))

        with patch.object(_JsonStreamCursor, "compact", _spy_compact):
            cursor = _JsonStreamCursor(io.BytesIO(payload), "utf-8")
            cursor.skip_ws()
            parsed = _stream_root_object(cursor, nrows=50)
        self.assertEqual(len(parsed), 50)
        self.assertLess(max_buf_seen, 150_000, "Record-array scanner retained consumed buffer without compacting.")

    def test_jsonl_line_size_and_multiline_width_limits_with_cp1252_fallback(self):
        # 1. Line 2 exceeding MAX_INGESTION_COLUMNS must fail pre-parse even when line 1 has 1 column
        wide_line2 = json.dumps({f"k_{i}": i for i in range(MAX_INGESTION_COLUMNS + 5)})
        payload_wide2 = f'{{"a": 1}}\n{wide_line2}\n'.encode()
        with patch("pandas.read_json", side_effect=AssertionError("pd.read_json should not run on wide JSONL")):
            with self.assertRaisesRegex(ValueError, "columns"):
                read_tabular(io.BytesIO(payload_wide2), filename="wide_line2.jsonl")

        # 2. Oversized single JSONL line (> MAX_JSONL_LINE_BYTES) must fail pre-parse
        huge_line = (json.dumps({"a": "z" * 2048}) + "\n").encode("utf-8")
        with (
            patch("workbench.config.limits.MAX_JSONL_LINE_BYTES", 1024),
            patch(
                "pandas.read_json", side_effect=AssertionError("pd.read_json should not run on oversized JSONL line")
            ),
        ):
            with self.assertRaisesRegex(ValueError, "line"):
                read_tabular(io.BytesIO(huge_line), filename="huge_line.jsonl")

        # 3. Working CP1252 JSONL fallback must remain intact
        cp1252_payload = '{"id": 1, "city": "München"}\n{"id": 2, "city": "Café"}\n'.encode("cp1252")
        df_cp = read_tabular(io.BytesIO(cp1252_payload), filename="cp1252.jsonl")
        self.assertEqual(df_cp["city"].tolist(), ["München", "Café"])

    def test_multichunk_delimited_reader_reserves_concat_headroom(self):
        from caliper.io.bounds import _read_chunked_delimited_buffer

        rows = "\n".join(f"{i},val_{i}" for i in range(6))
        payload = f"a,b\n{rows}\n".encode()
        orig_read_csv = pd.read_csv

        def _small_chunks(*args, **kwargs):
            if "chunksize" in kwargs:
                kwargs["chunksize"] = 2
            return orig_read_csv(*args, **kwargs)

        single_chunk_df = orig_read_csv(io.BytesIO(payload))
        total_bytes = int(single_chunk_df.memory_usage(index=True, deep=True).sum())
        # Cap just above total_bytes (1.1x) passes single-chunk, but multi-chunk (2x concat) must reject.
        with (
            patch("caliper.io.bounds.pd.read_csv", side_effect=_small_chunks),
            patch("workbench.config.limits.ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES", int(total_bytes * 1.1)),
        ):
            with self.assertRaisesRegex(ValueError, "concatenation headroom"):
                _read_chunked_delimited_buffer(
                    io.BytesIO(payload),
                    limits_mod=__import__("workbench.config.limits", fromlist=["ResourcePolicy"]),
                )


if __name__ == "__main__":
    unittest.main()
