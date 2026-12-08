"""Headless bounded I/O and resource limits for Caliper."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from caliper.io.limits import (
    CSV_ENCODINGS,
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
    MissingOptionalDependencyError,
    ResourcePolicy,
    UnstructuredInputError,
)

if TYPE_CHECKING:
    from caliper.io.readers import read_tabular
else:

    def __getattr__(name: str) -> Any:
        if name == "read_tabular":
            value = importlib.import_module("caliper.io.readers").read_tabular
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CSV_ENCODINGS",
    "MAX_AGGREGATE_UPLOAD_BYTES",
    "MAX_COMBINED_ROWS",
    "MAX_INGESTION_CELLS",
    "MAX_INGESTION_COLUMNS",
    "MAX_INGESTION_ROWS",
    "MAX_JSONL_LINE_BYTES",
    "MAX_UPLOAD_BYTES",
    "MAX_UPLOAD_FILES",
    "MAX_ZIP_MEMBERS",
    "MissingOptionalDependencyError",
    "ResourcePolicy",
    "SUPPORTED_DATASET_EXTENSIONS",
    "TABULAR_EXTENSIONS",
    "UnstructuredInputError",
    "read_tabular",
]
