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


class ResourcePolicy:
    """Centralized resource boundaries and memory multipliers for Caliper."""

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
    MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000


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
    """Raised when an uploaded or local file has no native tabular structure."""

    def __init__(self, message: str, raw_text: str = "", filename: str = "") -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.filename = filename


class MissingOptionalDependencyError(ValueError):
    """Raised when reading a format whose optional extra is not installed."""
