"""Deterministic dataset, schema, policy, and environment fingerprinting."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


def get_caliper_version() -> str:
    """Resolve Caliper version from installed metadata or local pyproject.toml in a source checkout."""
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if pyproject_path.is_file():
        import tomllib

        try:
            data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            data = {}
        project_meta = data.get("project", {}) if isinstance(data, dict) else {}
        version = project_meta.get("version")
        if project_meta.get("name") == "caliper" and isinstance(version, str) and version.strip():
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


def _canonical_dtype_label(series: pd.Series) -> str:
    """Return a cross-OS, cross-pandas-version dtype tag (e.g. pandas 2 object vs pandas 3 str)."""
    from pandas.api.types import (
        is_bool_dtype,
        is_datetime64_any_dtype,
        is_float_dtype,
        is_integer_dtype,
        is_string_dtype,
    )

    if is_bool_dtype(series):
        return "bool"
    if is_integer_dtype(series):
        return str(series.dtype)
    if is_float_dtype(series):
        return str(series.dtype)
    if is_datetime64_any_dtype(series):
        tz = getattr(series.dtype, "tz", None)
        return "datetime[utc]" if tz is not None else "datetime"
    if str(series.dtype) in {"str", "string"} or (series.dtype == object and is_string_dtype(series)):
        return "string"
    return str(series.dtype)


def schema_fingerprint(df: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 fingerprint of column names and canonicalized dtypes."""
    schema_pairs = [[str(col), _canonical_dtype_label(df[col])] for col in df.columns]
    encoded = json.dumps(schema_pairs, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _update_series_canonical_hash(hasher: Any, series: pd.Series) -> None:
    """Feed one column chunk into ``hasher`` using OS- and version-independent encoding."""
    import pandas as pd
    from pandas.api.types import (
        is_bool_dtype,
        is_datetime64_any_dtype,
        is_float_dtype,
        is_integer_dtype,
    )

    if is_bool_dtype(series):
        for v in series.tolist():
            if pd.isna(v):
                hasher.update(b"\x00NA")
            else:
                hasher.update(b"\x01B1" if bool(v) else b"\x01B0")
        return
    if is_integer_dtype(series):
        for v in series.tolist():
            if pd.isna(v):
                hasher.update(b"\x00NA")
            else:
                enc = str(int(v)).encode("ascii")
                hasher.update(b"\x02I" + len(enc).to_bytes(4, "big") + enc)
        return
    if is_float_dtype(series):
        for v in series.tolist():
            if pd.isna(v):
                hasher.update(b"\x00NA")
            else:
                fval = float(v)
                if math.isnan(fval):
                    hasher.update(b"\x00NA")
                elif math.isinf(fval):
                    hasher.update(b"\x02+INF" if fval > 0 else b"\x02-INF")
                else:
                    norm = 0.0 if fval == 0.0 else fval
                    hasher.update(b"\x02F" + struct.pack("!d", norm))
        return
    if is_datetime64_any_dtype(series):
        ts = pd.to_datetime(series, errors="coerce")
        if getattr(ts.dtype, "tz", None) is not None:
            ts = ts.dt.tz_convert("UTC")
        formatted = ts.dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
        for is_na, s_val in zip(ts.isna().tolist(), formatted.tolist()):
            if is_na:
                hasher.update(b"\x00NA")
            else:
                enc = str(s_val).encode("ascii")
                hasher.update(b"\x04T" + len(enc).to_bytes(4, "big") + enc)
        return

    for v in series.tolist():
        try:
            is_na = bool(pd.isna(v))
        except (TypeError, ValueError):
            is_na = False
        if is_na:
            hasher.update(b"\x00NA")
        elif isinstance(v, float):
            if math.isnan(v):
                hasher.update(b"\x00NA")
            elif math.isinf(v):
                hasher.update(b"\x02+INF" if v > 0 else b"\x02-INF")
            else:
                norm = 0.0 if v == 0.0 else v
                hasher.update(b"\x02F" + struct.pack("!d", norm))
        elif isinstance(v, (pd.Timestamp,)):
            t_utc = v.tz_convert("UTC") if v.tzinfo is not None else v
            enc = t_utc.strftime("%Y-%m-%dT%H:%M:%S.%f").encode("ascii")
            hasher.update(b"\x04T" + len(enc).to_bytes(4, "big") + enc)
        else:
            enc = str(v).encode("utf-8", errors="surrogatepass")
            hasher.update(b"\x03S" + len(enc).to_bytes(4, "big") + enc)


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Compute cross-platform deterministic SHA-256 fingerprint of schema and values."""
    hasher = hashlib.sha256()
    hasher.update(schema_fingerprint(df).encode("ascii"))
    hasher.update(f"|rows={len(df)}|cols={df.shape[1]}|\n".encode("ascii"))
    for start in range(0, len(df), 10_000):
        chunk = df.iloc[start : start + 10_000]
        for col in chunk.columns:
            col_bytes = str(col).encode("utf-8", errors="replace")
            hasher.update(len(col_bytes).to_bytes(4, "big") + col_bytes)
            _update_series_canonical_hash(hasher, chunk[col])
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
        "pandas": _package_version("pandas"),
        "scikit-learn": _package_version("scikit-learn"),
    }
