"""Shared resource limits, storage roots, and the supported-format contract.

Re-exports canonical limits, ``ResourcePolicy``, and error types from
``caliper.io.limits`` while defining workspace directory roots for the
workbench application.
"""

from __future__ import annotations

from pathlib import Path

from caliper.io.limits import (
    CSV_ENCODINGS,
    DOCUMENT_EXTENSIONS,
    MAX_AGGREGATE_UPLOAD_BYTES,
    MAX_COMBINED_ROWS,
    MAX_INGESTION_CELLS,
    MAX_INGESTION_COLUMNS,
    MAX_INGESTION_ROWS,
    MAX_JSONL_LINE_BYTES,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_FILES,
    MAX_ZIP_MEMBERS,
    SUPPORTED_DATASET_EXTENSIONS,
    TABULAR_EXTENSIONS,
    TEXT_EXTENSIONS,
    MissingOptionalDependencyError,
    ResourcePolicy,
    UnstructuredInputError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
REPORTS_DIR = PROJECT_ROOT / "Reports"
MODELS_DIR = PROJECT_ROOT / "Models"
REPORT_TEMPLATES_DIR = REPORTS_DIR / "templates"

WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "COM1",
        "COM2",
        "COM3",
        "COM4",
        "COM5",
        "COM6",
        "COM7",
        "COM8",
        "COM9",
        "LPT1",
        "LPT2",
        "LPT3",
        "LPT4",
        "LPT5",
        "LPT6",
        "LPT7",
        "LPT8",
        "LPT9",
    }
)

__all__ = [
    "CSV_ENCODINGS",
    "DATASETS_DIR",
    "DOCUMENT_EXTENSIONS",
    "MAX_AGGREGATE_UPLOAD_BYTES",
    "MAX_COMBINED_ROWS",
    "MAX_INGESTION_CELLS",
    "MAX_INGESTION_COLUMNS",
    "MAX_INGESTION_ROWS",
    "MAX_JSONL_LINE_BYTES",
    "MAX_UPLOAD_BYTES",
    "MAX_UPLOAD_FILES",
    "MAX_ZIP_MEMBERS",
    "MODELS_DIR",
    "PROJECT_ROOT",
    "REPORTS_DIR",
    "REPORT_TEMPLATES_DIR",
    "MissingOptionalDependencyError",
    "ResourcePolicy",
    "SUPPORTED_DATASET_EXTENSIONS",
    "TABULAR_EXTENSIONS",
    "TEXT_EXTENSIONS",
    "WINDOWS_RESERVED_NAMES",
    "UnstructuredInputError",
]
