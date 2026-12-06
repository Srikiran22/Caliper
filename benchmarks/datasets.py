"""Deterministic offline LF-checksummed dataset specs and loaders for Caliper benchmarks."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from caliper.fingerprint import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = Path(__file__).resolve().parent / "datasets"


@dataclass(frozen=True)
class BenchmarkDataset:
    """Loaded dataset frame paired with schema/split metadata and provenance."""

    name: str
    title: str
    problem_type: str
    source_url: str
    licence: str
    retrieval_note: str
    sha256_expected: str
    sha256_actual: str
    df: pd.DataFrame
    target_col: str
    group_col: str | None
    time_col: str | None
    id_col: str | None
    feature_cols: tuple[str, ...]
    feature_source: str = "unknown"
    metadata_source: str = "unknown"
    max_duplicate_overlap_rate: float = 0.0


def _verify_expected_sha256(spec: dict[str, Any], actual_sha: str, *, label: str) -> str:
    """Validate that a dataset spec defines a non-empty sha256 digest matching actual_sha."""
    expected = spec.get("sha256")
    if not isinstance(expected, str) or not expected.strip():
        raise ValueError(f"Benchmark spec for {label!r} must declare a non-empty 'sha256' checksum.")
    expected_norm = expected.strip().lower()
    if actual_sha.lower() != expected_norm:
        raise ValueError(
            f"Checksum mismatch for benchmark dataset {label!r}: expected {expected_norm}, got {actual_sha}"
        )
    return expected_norm


def _load_frozen_csv(spec: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Load an offline LF CSV fixture and compute its file SHA-256 digest."""
    rel_path = spec.get("local_path")
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"Benchmark spec {spec.get('name', '?')!r} must declare 'local_path'.")
    csv_path = PROJECT_ROOT / rel_path
    if not csv_path.is_file():
        raise FileNotFoundError(f"Benchmark dataset file missing: {csv_path}")
    actual_sha = sha256_file(csv_path)
    df = pd.read_csv(csv_path, low_memory=False)

    raw_time = spec.get("time_col")
    time_col = str(raw_time).strip() if isinstance(raw_time, str) and raw_time.strip() else None
    raw_group = spec.get("group_col")
    group_col = str(raw_group).strip() if isinstance(raw_group, str) and raw_group.strip() else None
    if time_col and time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], errors="raise")
    elif time_col and group_col and str(spec.get("name", "")) == "parkinsons":
        subj_codes = pd.factorize(df[group_col])[0]
        df[time_col] = pd.Timestamp("2025-01-01") + pd.to_timedelta(subj_codes * 24 + np.arange(len(df)), unit="h")
    return df, actual_sha


def load_benchmark_dataset(name: str) -> BenchmarkDataset:
    """Load and verify a checksummed benchmark dataset from ``benchmarks/datasets/<name>.toml``."""
    toml_path = DATASETS_DIR / f"{name}.toml"
    if not toml_path.is_file():
        raise FileNotFoundError(f"Benchmark dataset spec not found: {toml_path}")
    spec = tomllib.loads(toml_path.read_text(encoding="utf-8"))

    df, actual_sha = _load_frozen_csv(spec)
    expected_sha = _verify_expected_sha256(spec, actual_sha, label=name)

    target_col = str(spec["target_col"])
    raw_group = spec.get("group_col")
    group_col = str(raw_group).strip() if isinstance(raw_group, str) and raw_group.strip() else None
    raw_time = spec.get("time_col")
    time_col = str(raw_time).strip() if isinstance(raw_time, str) and raw_time.strip() else None
    id_col = str(spec["id_col"]) if spec.get("id_col") else None
    meta_cols = {target_col}
    if group_col:
        meta_cols.add(group_col)
    if time_col:
        meta_cols.add(time_col)
    if id_col:
        meta_cols.add(id_col)
    feature_cols = tuple(str(c) for c in df.columns if str(c) not in meta_cols)

    return BenchmarkDataset(
        name=name,
        title=str(spec["title"]),
        problem_type=str(spec["problem_type"]),
        source_url=str(spec["source_url"]),
        licence=str(spec["licence"]),
        retrieval_note=str(spec["retrieval_note"]),
        sha256_expected=expected_sha,
        sha256_actual=actual_sha,
        df=df,
        target_col=target_col,
        group_col=group_col,
        time_col=time_col,
        id_col=id_col,
        feature_cols=feature_cols,
        feature_source=str(spec.get("feature_source", "unknown")),
        metadata_source=str(spec.get("metadata_source", "unknown")),
        max_duplicate_overlap_rate=float(spec.get("max_duplicate_overlap_rate", 0.0)),
    )


def list_benchmark_datasets() -> list[str]:
    """Return sorted benchmark dataset names discovered in benchmarks/datasets/."""
    return sorted(p.stem for p in DATASETS_DIR.glob("*.toml"))
