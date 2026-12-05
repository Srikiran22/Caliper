"""Headless bounded I/O and resource limits for Caliper."""

from __future__ import annotations

from caliper.io.limits import (
    CSV_ENCODINGS,
    MAX_AGGREGATE_UPLOAD_BYTES,
    MAX_COMBINED_ROWS,
    MAX_INGESTION_CELLS,
    MAX_INGESTION_COLUMNS,
    MAX_INGESTION_ROWS,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_FILES,
    SUPPORTED_DATASET_EXTENSIONS,
    TABULAR_EXTENSIONS,
    MissingOptionalDependencyError,
    ResourcePolicy,
    UnstructuredInputError,
)
from caliper.io.readers import read_tabular

__all__ = [
    "CSV_ENCODINGS",
    "MAX_AGGREGATE_UPLOAD_BYTES",
    "MAX_COMBINED_ROWS",
    "MAX_INGESTION_CELLS",
    "MAX_INGESTION_COLUMNS",
    "MAX_INGESTION_ROWS",
    "MAX_UPLOAD_BYTES",
    "MAX_UPLOAD_FILES",
    "MissingOptionalDependencyError",
    "ResourcePolicy",
    "SUPPORTED_DATASET_EXTENSIONS",
    "TABULAR_EXTENSIONS",
    "UnstructuredInputError",
    "read_tabular",
]
