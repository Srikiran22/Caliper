"""Chunked BLAKE2b duplicate overlap and conflicting-label audit checks."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype, is_integer_dtype, is_string_dtype

from caliper.audit.validation import _validate_non_negative_int, _validate_split_frames, _validate_unit_float
from caliper.results import CheckResult, CheckStatus

FINGERPRINT_VERSION = "1"
_CHUNK_ROWS = 25_000
_NAN_SENTINEL = object()


def _freeze_value(val: Any, *, normalize_strings: bool = False) -> Any:
    """Reference recursive canonicalizer used for verification and target keys."""
    if isinstance(val, np.ndarray):
        return ("ndarray", _freeze_value(val.tolist(), normalize_strings=normalize_strings))
    if isinstance(val, dict):
        items = sorted(
            (
                str(_freeze_value(k, normalize_strings=normalize_strings)),
                _freeze_value(k, normalize_strings=normalize_strings),
                _freeze_value(v, normalize_strings=normalize_strings),
            )
            for k, v in val.items()
        )
        return ("dict", tuple((k, v) for _, k, v in items))
    if isinstance(val, list):
        return ("list", tuple(_freeze_value(item, normalize_strings=normalize_strings) for item in val))
    if isinstance(val, tuple):
        return ("tuple", tuple(_freeze_value(item, normalize_strings=normalize_strings) for item in val))
    if isinstance(val, set):
        frozen_items = sorted(
            (repr(x), x) for x in (_freeze_value(item, normalize_strings=normalize_strings) for item in val)
        )
        return ("set", tuple(x for _, x in frozen_items))

    try:
        is_na = bool(pd.isna(val))
    except (TypeError, ValueError):
        is_na = False
    if is_na:
        return _NAN_SENTINEL

    if isinstance(val, (bool, np.bool_)):
        return ("bool", bool(val))
    if isinstance(val, (int, np.integer)):
        return ("num", int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if fval == 0.0:
            fval = 0.0
        return ("num", fval)
    if isinstance(val, str):
        return ("str", val.strip() if normalize_strings else val)
    if isinstance(val, bytes):
        return ("bytes", val)
    return ("obj", type(val).__qualname__, repr(val))


def _canonical_row(row: tuple[Any, ...], *, normalize_strings: bool = False) -> tuple[Any, ...]:
    """Reference row canonicalizer preserving exact type-tagged equality."""
    return tuple(_freeze_value(val, normalize_strings=normalize_strings) for val in row)


def _encode_canonical_bytes(val: Any, *, normalize_strings: bool = False) -> bytes:
    """Encode any Python/NumPy/pandas value into canonical type-tagged bytes."""
    if isinstance(val, np.ndarray):
        return b"A" + _encode_canonical_bytes(val.tolist(), normalize_strings=normalize_strings)
    if isinstance(val, dict):
        encoded_pairs: list[tuple[bytes, bytes]] = []
        for k, v in val.items():
            kb = _encode_canonical_bytes(k, normalize_strings=normalize_strings)
            vb = _encode_canonical_bytes(v, normalize_strings=normalize_strings)
            encoded_pairs.append((kb, vb))
        encoded_pairs.sort(key=lambda pair: pair[0])
        out = [b"D", len(encoded_pairs).to_bytes(4, "big")]
        for kb, vb in encoded_pairs:
            out.append(len(kb).to_bytes(4, "big"))
            out.append(kb)
            out.append(len(vb).to_bytes(4, "big"))
            out.append(vb)
        return b"".join(out)
    if isinstance(val, list):
        parts = [b"L", len(val).to_bytes(4, "big")]
        for item in val:
            ib = _encode_canonical_bytes(item, normalize_strings=normalize_strings)
            parts.append(len(ib).to_bytes(4, "big"))
            parts.append(ib)
        return b"".join(parts)
    if isinstance(val, tuple):
        parts = [b"P", len(val).to_bytes(4, "big")]
        for item in val:
            ib = _encode_canonical_bytes(item, normalize_strings=normalize_strings)
            parts.append(len(ib).to_bytes(4, "big"))
            parts.append(ib)
        return b"".join(parts)
    if isinstance(val, set):
        encoded_items = sorted(_encode_canonical_bytes(item, normalize_strings=normalize_strings) for item in val)
        parts = [b"E", len(encoded_items).to_bytes(4, "big")]
        for ib in encoded_items:
            parts.append(len(ib).to_bytes(4, "big"))
            parts.append(ib)
        return b"".join(parts)

    try:
        is_na = bool(pd.isna(val))
    except (TypeError, ValueError):
        is_na = False
    if is_na:
        return b"\x00N"

    if isinstance(val, (bool, np.bool_)):
        return b"\x01B1" if bool(val) else b"\x01B0"
    if isinstance(val, (int, np.integer)):
        return b"\x02I" + str(int(val)).encode("ascii")
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isfinite(fval) and fval.is_integer():
            return b"\x02I" + str(int(fval)).encode("ascii")
        return b"\x02F" + struct.pack("!d", fval)
    if isinstance(val, str):
        sval = (val.strip() if normalize_strings else val).encode("utf-8", errors="surrogatepass")
        return b"\x03S" + len(sval).to_bytes(4, "big") + sval
    if isinstance(val, bytes):
        return b"\x04Y" + len(val).to_bytes(4, "big") + val
    obj_bytes = f"{type(val).__qualname__}:{val!r}".encode("utf-8", errors="replace")
    return b"\x05O" + len(obj_bytes).to_bytes(4, "big") + obj_bytes


def _encode_column_bytes(series: pd.Series, *, normalize_strings: bool = False) -> list[bytes]:
    """Encode an entire column chunk into canonical bytes with vectorized fast paths."""
    if is_bool_dtype(series) and not series.isna().any():
        return [b"\x01B1" if v else b"\x01B0" for v in series.to_numpy(dtype=bool).tolist()]
    if is_integer_dtype(series) and not series.isna().any():
        return [b"\x02I" + str(v).encode("ascii") for v in series.tolist()]
    if is_float_dtype(series):
        arr = series.to_numpy(dtype=np.float64, copy=False)
        isnan_list = np.isnan(arr).tolist()
        isint_list = (np.isfinite(arr) & (arr == np.trunc(arr))).tolist()
        vals = arr.tolist()
        out: list[bytes] = []
        for is_na, is_int, fval in zip(isnan_list, isint_list, vals):
            if is_na:
                out.append(b"\x00N")
            elif is_int:
                out.append(b"\x02I" + str(int(fval)).encode("ascii"))
            else:
                out.append(b"\x02F" + struct.pack("!d", fval))
        return out
    if is_string_dtype(series) and series.dtype != object and not series.isna().any():
        if normalize_strings:
            return [
                b"\x03S" + len(b := v.strip().encode("utf-8", errors="surrogatepass")).to_bytes(4, "big") + b
                for v in series.tolist()
            ]
        return [
            b"\x03S" + len(b := v.encode("utf-8", errors="surrogatepass")).to_bytes(4, "big") + b
            for v in series.tolist()
        ]
    return [_encode_canonical_bytes(v, normalize_strings=normalize_strings) for v in series.tolist()]


def _iter_row_fingerprints(
    df: pd.DataFrame,
    cols: Sequence[str],
    *,
    normalize_strings: bool = False,
) -> Iterator[bytes]:
    """Yield 16-byte BLAKE2b canonical row digests in bounded 25k-row chunks."""
    ordered_cols = sorted(cols)
    col_prefixes = [len(nb := str(c).encode("utf-8", errors="replace")).to_bytes(4, "big") + nb for c in ordered_cols]
    blake2b = hashlib.blake2b
    for start in range(0, len(df), _CHUNK_ROWS):
        chunk = df.iloc[start : start + _CHUNK_ROWS][ordered_cols]
        encoded_cols = [
            [
                pref + len(vb).to_bytes(4, "big") + vb
                for vb in _encode_column_bytes(chunk[col], normalize_strings=normalize_strings)
            ]
            for pref, col in zip(col_prefixes, ordered_cols)
        ]
        for row_parts in zip(*encoded_cols):
            yield blake2b(b"".join(row_parts), digest_size=16).digest()


def _resolve_compare_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    common_cols: list[str],
    feature_cols: Sequence[str] | None,
    target_col: str | None,
    id_col: str | None,
) -> list[str]:
    if id_col is not None and (id_col not in train_df.columns or id_col not in test_df.columns):
        raise ValueError(f"ID column {id_col!r} not found in both train and test datasets.")

    if feature_cols is not None:
        compare_cols = [c for c in feature_cols if c != id_col]
        missing_train = [c for c in feature_cols if c not in train_df.columns]
        missing_test = [c for c in feature_cols if c not in test_df.columns]
        if missing_train or missing_test:
            raise ValueError(f"Feature columns missing in split(s): train={missing_train}, test={missing_test}")
    else:
        excluded = {c for c in (target_col, id_col) if c is not None}
        non_excluded = [c for c in common_cols if c not in excluded]
        compare_cols = non_excluded if non_excluded else [c for c in common_cols if c != id_col]

    if not compare_cols:
        raise ValueError("No comparable columns available for duplicate overlap check.")
    return compare_cols


def check_exact_duplicate_overlap(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
    target_col: str | None = None,
    id_col: str | None = None,
    max_overlap_rate: float = 0.0,
    normalize_strings: bool = False,
) -> CheckResult:
    """Detect canonical BLAKE2b duplicate feature rows shared between train and test splits.

    Normalizes numeric equivalents (``int``/``float``), ``-0.0``, booleans, timestamps, and
    null tokens before hashing so type-cast duplicates are caught without retaining raw rows.
    Does not detect noisy near-duplicates within continuous tolerances.

    Args:
        train_df: Training partition DataFrame.
        test_df: Test partition DataFrame.
        feature_cols: Explicit feature columns hashed; defaults to shared non-target/non-ID columns.
        target_col: Optional target column excluded from feature hashing.
        id_col: Optional row ID column excluded from hashing and sampled in diagnostics.
        max_overlap_rate: Allowed overlapping fraction in ``[0.0, 1.0]``.
        normalize_strings: Strip leading and trailing whitespace from string cells prior to hashing.

    Returns:
        :class:`~caliper.results.CheckResult` with ``check_id="exact_duplicate_overlap"``.

    Raises:
        ValueError: If ``max_overlap_rate`` is out of bounds or no comparable columns exist.
    """
    max_overlap_rate = _validate_unit_float(max_overlap_rate, "max_overlap_rate")
    common_cols = _validate_split_frames(train_df, test_df, target_col=target_col)
    compare_cols = _resolve_compare_columns(
        train_df,
        test_df,
        common_cols=common_cols,
        feature_cols=feature_cols,
        target_col=target_col,
        id_col=id_col,
    )

    train_keys = set(_iter_row_fingerprints(train_df, compare_cols, normalize_strings=normalize_strings))
    test_ids = test_df[id_col].tolist() if id_col is not None else list(test_df.index)

    overlap_rows = 0
    sample_overlap_ids: list[str] = []
    for pos, digest in enumerate(_iter_row_fingerprints(test_df, compare_cols, normalize_strings=normalize_strings)):
        if digest in train_keys:
            overlap_rows += 1
            if len(sample_overlap_ids) < 10:
                sample_overlap_ids.append(str(test_ids[pos]))

    test_rows = len(test_df)
    overlap_rate = overlap_rows / test_rows
    failed = overlap_rows > 0 if max_overlap_rate == 0.0 else overlap_rate > max_overlap_rate

    status = CheckStatus.FAIL if failed else CheckStatus.PASS
    metric_val = round(overlap_rate, 6)
    message = (
        f"Found {overlap_rows}/{test_rows} exact duplicate test row(s) matching training rows "
        f"({overlap_rate:.2%} overlap, max allowed {max_overlap_rate:.2%})."
        if failed
        else f"Zero disallowed duplicate overlap ({overlap_rows}/{test_rows} matching rows)."
    )
    details_dict: dict[str, Any] = {
        "overlap_rows": overlap_rows,
        "test_rows": test_rows,
        "overlap_rate": metric_val,
        "affected_rows": overlap_rows,
        "affected_rate": metric_val,
        "train_rows": len(train_df),
        "columns_checked": len(compare_cols),
        "fingerprint_version": FINGERPRINT_VERSION,
        "id_col": id_col,
        "normalize_strings": normalize_strings,
        "sample_overlap_ids": sample_overlap_ids,
    }
    if failed:
        details_dict["recommended_action"] = (
            "Deduplicate overlapping feature rows or split after deduplication so exact test rows do not appear in train."
        )
    return CheckResult(
        check_id="exact_duplicate_overlap",
        status=status,
        message=message,
        metric=metric_val,
        threshold=max_overlap_rate,
        sufficient_evidence=True,
        evidence={
            "train_rows": len(train_df),
            "test_rows": test_rows,
            "columns_checked": len(compare_cols),
            "fingerprint_version": FINGERPRINT_VERSION,
        },
        details=details_dict,
    )


def check_conflicting_labels(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    id_col: str | None = None,
    max_conflicting_label_rows: int | None = None,
    normalize_strings: bool = False,
) -> CheckResult:
    """Detect identical feature vectors assigned conflicting target labels."""
    if max_conflicting_label_rows is not None:
        max_conflicting_label_rows = _validate_non_negative_int(
            max_conflicting_label_rows, "max_conflicting_label_rows"
        )

    common_cols = _validate_split_frames(train_df, test_df, target_col=target_col)
    if target_col is None:
        return CheckResult(
            check_id="conflicting_labels",
            status=CheckStatus.NOT_APPLICABLE,
            message="Conflicting-label check not applicable: no --target-col supplied.",
            metric=None,
            threshold=max_conflicting_label_rows,
            sufficient_evidence=True,
            evidence={"train_rows": len(train_df), "test_rows": len(test_df)},
        )

    compare_cols = _resolve_compare_columns(
        train_df,
        test_df,
        common_cols=common_cols,
        feature_cols=feature_cols,
        target_col=target_col,
        id_col=id_col,
    )

    train_targets = [
        _encode_canonical_bytes(v, normalize_strings=normalize_strings) for v in train_df[target_col].tolist()
    ]
    test_targets = [
        _encode_canonical_bytes(v, normalize_strings=normalize_strings) for v in test_df[target_col].tolist()
    ]
    train_ids = train_df[id_col].tolist() if id_col is not None else list(train_df.index)
    test_ids = test_df[id_col].tolist() if id_col is not None else list(test_df.index)

    train_label_map: dict[bytes, set[bytes]] = {}
    train_count_map: dict[bytes, int] = {}
    train_id_map: dict[bytes, str] = {}
    for pos, digest in enumerate(_iter_row_fingerprints(train_df, compare_cols, normalize_strings=normalize_strings)):
        train_label_map.setdefault(digest, set()).add(train_targets[pos])
        train_count_map[digest] = train_count_map.get(digest, 0) + 1
        train_id_map.setdefault(digest, str(train_ids[pos]))

    train_internal_conflicts = sum(
        train_count_map[digest] for digest, labels in train_label_map.items() if len(labels) > 1
    )
    cross_split_conflict_rows = 0
    sample_conflict_ids: list[str] = []

    for digest, labels in train_label_map.items():
        if len(labels) > 1 and len(sample_conflict_ids) < 10:
            sample_conflict_ids.append(train_id_map[digest])

    for pos, digest in enumerate(_iter_row_fingerprints(test_df, compare_cols, normalize_strings=normalize_strings)):
        seen = train_label_map.get(digest)
        if seen is not None and (len(seen) > 1 or test_targets[pos] not in seen):
            cross_split_conflict_rows += 1
            if len(sample_conflict_ids) < 10:
                sample_conflict_ids.append(str(test_ids[pos]))

    total_conflicting = cross_split_conflict_rows + train_internal_conflicts
    if max_conflicting_label_rows is not None and total_conflicting > max_conflicting_label_rows:
        status = CheckStatus.FAIL
        message = (
            f"Detected {total_conflicting} conflicting-label occurrence(s) "
            f"(cross_split={cross_split_conflict_rows}, train_internal={train_internal_conflicts}; "
            f"max allowed {max_conflicting_label_rows})."
        )
    elif total_conflicting > 0:
        status = CheckStatus.WARN
        message = (
            f"Detected {total_conflicting} conflicting-label occurrence(s) on identical features "
            f"(cross_split={cross_split_conflict_rows}, train_internal={train_internal_conflicts})."
        )
    else:
        status = CheckStatus.PASS
        message = "Zero conflicting labels detected on identical feature rows."

    conflict_details: dict[str, Any] = {
        "conflicting_rows": total_conflicting,
        "affected_rows": total_conflicting,
        "cross_split_conflict_rows": cross_split_conflict_rows,
        "train_internal_conflict_keys": train_internal_conflicts,
        "sample_conflict_ids": sample_conflict_ids,
        "fingerprint_version": FINGERPRINT_VERSION,
    }
    if total_conflicting > 0:
        conflict_details["recommended_action"] = (
            "Inspect sampled conflicting row IDs to confirm whether identical features reflect label noise or missing distinguishing covariates."
        )
    return CheckResult(
        check_id="conflicting_labels",
        status=status,
        message=message,
        metric=total_conflicting,
        threshold=max_conflicting_label_rows,
        sufficient_evidence=True,
        evidence={
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "columns_checked": len(compare_cols),
            "fingerprint_version": FINGERPRINT_VERSION,
        },
        details=conflict_details,
    )
