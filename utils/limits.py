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
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_FILES,
    SUPPORTED_DATASET_EXTENSIONS,
    TABULAR_EXTENSIONS,
    TEXT_EXTENSIONS,
    MissingOptionalDependencyError,
    ResourcePolicy,
    UnstructuredInputError,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "Datasets"
REPORTS_DIR = PROJECT_ROOT / "Reports"
MODELS_DIR = PROJECT_ROOT / "Models"
REPORT_TEMPLATES_DIR = REPORTS_DIR / "templates"

__all__ = [
    "CSV_ENCODINGS",
    "DATASETS_DIR",
    "DOCUMENT_EXTENSIONS",
    "MAX_AGGREGATE_UPLOAD_BYTES",
    "MAX_COMBINED_ROWS",
    "MAX_INGESTION_CELLS",
    "MAX_INGESTION_COLUMNS",
    "MAX_INGESTION_ROWS",
    "MAX_UPLOAD_BYTES",
    "MAX_UPLOAD_FILES",
    "MODELS_DIR",
    "PROJECT_ROOT",
    "REPORTS_DIR",
    "REPORT_TEMPLATES_DIR",
    "MissingOptionalDependencyError",
    "ResourcePolicy",
    "SUPPORTED_DATASET_EXTENSIONS",
    "TABULAR_EXTENSIONS",
    "TEXT_EXTENSIONS",
    "UnstructuredInputError",
]
