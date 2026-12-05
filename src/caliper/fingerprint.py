"""Deterministic dataset, schema, policy, and environment fingerprinting."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

import pandas as pd


def get_caliper_version() -> str:
    """Resolve Caliper version from installed metadata or local pyproject.toml in a source checkout."""
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if pyproject_path.is_file():
        import tomllib

        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        version = data.get("project", {}).get("version")
        if isinstance(version, str) and version.strip():
            return version.strip()
    try:
        return importlib.metadata.version("caliper")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


def _package_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using bounded 64 KB chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def schema_fingerprint(df: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 fingerprint of column names and dtypes."""
    schema_pairs = [[str(col), str(df[col].dtype)] for col in df.columns]
    encoded = json.dumps(schema_pairs, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 fingerprint of a DataFrame's schema and contents."""
    hasher = hashlib.sha256()
    hasher.update(schema_fingerprint(df).encode("ascii"))
    hasher.update(f"|rows={len(df)}|cols={df.shape[1]}|".encode("ascii"))
    for start in range(0, len(df), 10_000):
        chunk = df.iloc[start : start + 10_000]
        csv_bytes = chunk.to_csv(index=False).encode("utf-8", errors="replace")
        hasher.update(csv_bytes)
    return hasher.hexdigest()


def input_metadata(df: pd.DataFrame, *, path: Path | None = None) -> dict[str, Any]:
    """Build standardized input dataset metadata block for Caliper envelopes."""
    digest = sha256_file(path) if path is not None and path.is_file() else dataframe_fingerprint(df)
    return {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "sha256": digest,
        "schema_fingerprint": schema_fingerprint(df),
    }


def policy_metadata(policy_path: Path | None) -> dict[str, str | None]:
    """Build policy path and SHA-256 digest metadata."""
    if policy_path is None or not policy_path.is_file():
        return {"path": None, "sha256": None}
    return {"path": str(policy_path), "sha256": sha256_file(policy_path)}


def tool_metadata() -> dict[str, str]:
    """Return tool identity and version block."""
    return {"name": "caliper", "version": get_caliper_version()}


def environment_metadata() -> dict[str, str]:
    """Return runtime Python and core ML library versions."""
    return {
        "python": platform.python_version(),
        "pandas": str(pd.__version__),
        "scikit-learn": _package_version("scikit-learn"),
    }
