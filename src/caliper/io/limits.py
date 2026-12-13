"""Shared ingestion resource limits, format extensions, and error contracts."""

from __future__ import annotations

CSV_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin1")

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_INGESTION_ROWS = 1_000_000
MAX_INGESTION_COLUMNS = 200
MAX_INGESTION_CELLS = 20_000_000
MAX_UPLOAD_FILES = 20
MAX_AGGREGATE_UPLOAD_BYTES = 250 * 1024 * 1024
MAX_COMBINED_ROWS = 1_000_000
MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000
ML_MAX_TRAIN_CELLS = 5_000_000
MAX_JSONL_LINE_BYTES = 10 * 1024 * 1024
MAX_ZIP_MEMBERS = 10_000


class ResourcePolicy:
    """Centralized upload, ingestion, memory, and model artifact bounds for Caliper.

    Attributes:
        MAX_UPLOAD_BYTES: Per-file byte ceiling (200 MB).
        MAX_INGESTION_ROWS: Per-dataset row ceiling (1,000,000 rows).
        MAX_INGESTION_COLUMNS: Column width ceiling (200 columns).
        MAX_INGESTION_CELLS: Total cell budget (20,000,000 cells).
        MAX_UPLOAD_FILES: Batch upload file count ceiling (20 files).
        MAX_AGGREGATE_UPLOAD_BYTES: Batch aggregate byte ceiling (250 MB).
        MAX_COMBINED_ROWS: Merged dataset row ceiling (1,000,000 rows).
        MAX_VISUALIZATION_ROWS: Interactive plotting downsample cap (25,000 rows).
        MAX_ANALYSIS_ROWS: Statistical analysis deterministic sample cap (50,000 rows).
        MAX_MODEL_FILE_SIZE: Maximum serialized model file size (100 MB).
        MAX_DATAFRAME_MEMORY_BYTES: Deep DataFrame footprint ceiling (400 MB), including
            concatenation headroom for multi-chunk CSV reads.
        MAX_HIGH_CARDINALITY_STRING_CELLS: Object/string heap safety cap (5,000,000 cells).
        ML_MAX_TRAIN_CELLS: Dense one-hot encoded training matrix cell budget (5,000,000 cells).
        MAX_JSONL_LINE_BYTES: Maximum single JSONL line size (10 MB).
        MAX_ZIP_MEMBERS: Maximum ZIP archive member entries (10,000).
    """

    MAX_UPLOAD_BYTES = MAX_UPLOAD_BYTES
    MAX_INGESTION_ROWS = MAX_INGESTION_ROWS
    MAX_INGESTION_COLUMNS = MAX_INGESTION_COLUMNS
    MAX_INGESTION_CELLS = MAX_INGESTION_CELLS
    MAX_UPLOAD_FILES = MAX_UPLOAD_FILES
    MAX_AGGREGATE_UPLOAD_BYTES = MAX_AGGREGATE_UPLOAD_BYTES
    MAX_COMBINED_ROWS = MAX_COMBINED_ROWS
    MAX_VISUALIZATION_ROWS = 25_000
    MAX_ANALYSIS_ROWS = 50_000
    MAX_MODEL_FILE_SIZE = 100 * 1024 * 1024
    MAX_DATAFRAME_MEMORY_BYTES = 400 * 1024 * 1024
    MAX_HIGH_CARDINALITY_STRING_CELLS = MAX_HIGH_CARDINALITY_STRING_CELLS
    ML_MAX_TRAIN_CELLS = ML_MAX_TRAIN_CELLS
    MAX_JSONL_LINE_BYTES = MAX_JSONL_LINE_BYTES
    MAX_ZIP_MEMBERS = MAX_ZIP_MEMBERS


TABULAR_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".xlsx",
    ".xls",
    ".json",
    ".jsonl",
    ".ndjson",
    ".parquet",
    ".xml",
    ".html",
    ".htm",
}
TEXT_EXTENSIONS = {".txt", ".log", ".md", ".rst", ".sql"}
DOCUMENT_EXTENSIONS = {".pdf"}

SUPPORTED_DATASET_EXTENSIONS = TABULAR_EXTENSIONS | TEXT_EXTENSIONS | DOCUMENT_EXTENSIONS


class UnstructuredInputError(ValueError):
    """Raised when an uploaded or local file lacks tabular structure.

    Attributes:
        raw_text: Bounded extracted text preview suitable for diagnostic display.
        filename: Sanitized source filename associated with the failed parse.
    """

    def __init__(self, message: str, raw_text: str = "", filename: str = "") -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.filename = filename


class MissingOptionalDependencyError(ValueError):
    """Raised when reading a format whose optional dependency extra is not installed.

    Note:
        Parquet and Excel readers require ``pip install "caliper[data]"``.
    """
