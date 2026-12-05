"""Deterministic offline/checksummed dataset specs and loaders for Caliper benchmarks."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes

from caliper.fingerprint import dataframe_fingerprint, sha256_file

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
    group_col: str
    time_col: str
    id_col: str | None
    feature_cols: tuple[str, ...]
    feature_source: str = "unknown"
    metadata_source: str = "unknown"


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


def _load_parkinsons(spec: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    rel_path = str(spec["local_path"])
    csv_path = PROJECT_ROOT / rel_path
    if not csv_path.is_file():
        raise FileNotFoundError(f"Benchmark dataset file missing: {csv_path}")
    actual_sha = sha256_file(csv_path)
    df = pd.read_csv(csv_path)
    # Attach deterministic monotonic timestamp per subject cohort for unified temporal/group testing
    subj_codes = pd.factorize(df["subject_id"])[0]
    df["recorded_at"] = (
        pd.Timestamp("2025-01-01") + pd.to_timedelta(subj_codes * 24 + np.arange(len(df)), unit="h")
    )
    return df, actual_sha


def _load_breast_cancer(spec: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    rng = np.random.default_rng(42)
    # Assign deterministic clinic/patient cohort groups (32 groups stratified across outcome)
    df["clinic_group"] = [f"clinic_{i % 32}" for i in rng.permutation(len(df))]
    df["visit_time"] = pd.date_range("2025-01-01", periods=len(df), freq="6h")
    df["sample_id"] = [f"bc_{i:04d}" for i in range(len(df))]
    actual_sha = dataframe_fingerprint(df)
    return df, actual_sha


def _load_diabetes(spec: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    bunch = load_diabetes(as_frame=True)
    df = bunch.frame.copy()
    df["patient_cohort"] = [f"cohort_{i // 10}" for i in range(len(df))]
    df["recorded_at"] = pd.date_range("2025-01-01", periods=len(df), freq="12h")
    df["record_id"] = [f"diab_{i:04d}" for i in range(len(df))]
    actual_sha = dataframe_fingerprint(df)
    return df, actual_sha


def _load_bank_marketing_temporal(spec: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(2026)
    n = 600
    age = rng.integers(20, 72, size=n)
    balance = np.round(rng.normal(1400.0, 950.0, size=n), 2)
    campaign = rng.integers(1, 8, size=n)
    previous = rng.poisson(0.8, size=n)
    euribor3m = np.round(1.5 + 0.004 * np.arange(n) + rng.normal(0.0, 0.15, size=n), 3)
    channel = rng.choice(["cellular", "telephone", "email"], size=n, p=[0.65, 0.25, 0.10])

    logits = -1.1 + 0.015 * (age - 38) + 0.0005 * balance - 0.18 * campaign + 0.35 * previous
    probs = 1.0 / (1.0 + np.exp(-logits))
    subscribed = (rng.random(n) < probs).astype(int)

    df = pd.DataFrame(
        {
            "account_id": [f"acct_{i // 3:03d}" for i in range(n)],
            "contact_time": pd.date_range("2025-01-01", periods=n, freq="2h"),
            "record_id": [f"bm_{i:04d}" for i in range(n)],
            "age": age,
            "balance": balance,
            "campaign": campaign,
            "previous": previous,
            "euribor3m": euribor3m,
            "channel": channel,
            "subscribed": subscribed,
        }
    )
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    return df, actual_sha


_LOADERS = {
    "parkinsons": _load_parkinsons,
    "breast_cancer": _load_breast_cancer,
    "diabetes": _load_diabetes,
    "bank_marketing_temporal": _load_bank_marketing_temporal,
}


def load_benchmark_dataset(name: str) -> BenchmarkDataset:
    """Load and verify a checksummed benchmark dataset from ``benchmarks/datasets/<name>.toml``."""
    toml_path = DATASETS_DIR / f"{name}.toml"
    if not toml_path.is_file():
        raise FileNotFoundError(f"Benchmark dataset spec not found: {toml_path}")
    spec = tomllib.loads(toml_path.read_text(encoding="utf-8"))

    loader = _LOADERS.get(name)
    if loader is None:
        raise ValueError(f"No offline loader registered for benchmark dataset {name!r}.")
    df, actual_sha = loader(spec)
    expected_sha = _verify_expected_sha256(spec, actual_sha, label=name)

    target_col = str(spec["target_col"])
    group_col = str(spec["group_col"])
    time_col = str(spec["time_col"])
    id_col = str(spec["id_col"]) if spec.get("id_col") else None
    meta_cols = {target_col, group_col, time_col}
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
    )


def list_benchmark_datasets() -> list[str]:
    """Return sorted benchmark dataset names discovered in benchmarks/datasets/."""
    return sorted(p.stem for p in DATASETS_DIR.glob("*.toml"))
