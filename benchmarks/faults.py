"""Pre-declared fault catalogue and negative controls for Caliper benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from benchmarks.datasets import BenchmarkDataset
from caliper import AuditPolicy, CheckStatus, compute_exit_code, run_audit, run_drift


@dataclass(frozen=True)
class FaultSpec:
    """Fault injection definition with pre-declared expectation before execution."""

    fault_id: str
    title: str
    expected_outcome: str  # "should_detect" | "may_detect" | "out_of_scope" | "negative_control"
    target_check: str
    description: str


FAULT_CATALOGUE: tuple[FaultSpec, ...] = (
    FaultSpec(
        fault_id="F1_exact_duplicate_overlap",
        title="Exact duplicate feature rows",
        expected_outcome="should_detect",
        target_check="exact_duplicate_overlap",
        description="Copies training rows (excluding id/target) into the test split.",
    ),
    FaultSpec(
        fault_id="F2_type_normalized_duplicate",
        title="Duplicates across numeric dtype cast + new IDs",
        expected_outcome="should_detect",
        target_check="exact_duplicate_overlap",
        description="Copies training rows with int->float64 cast and fresh id_col values into test.",
    ),
    FaultSpec(
        fault_id="F3_group_leakage",
        title="Shared group/entity across random split",
        expected_outcome="should_detect",
        target_check="group_leakage",
        description="Splits at row level instead of group level, leaking entities into both train and test.",
    ),
    FaultSpec(
        fault_id="F4_temporal_lookahead",
        title="Future-dated non-duplicate rows in training",
        expected_outcome="should_detect",
        target_check="temporal_leakage",
        description="Moves distinct future rows into the training split without duplicating features.",
    ),
    FaultSpec(
        fault_id="F5_label_window_overlap",
        title="Label observation window extends past test start",
        expected_outcome="should_detect",
        target_check="temporal_leakage",
        description="Sets training label_end_col timestamps after test window start.",
    ),
    FaultSpec(
        fault_id="F6_target_proxy_feature",
        title="Derived post-outcome target-proxy column",
        expected_outcome="should_detect",
        target_check="target_proxy",
        description="Injects a derived column strongly correlated with the target (WARN/FAIL).",
    ),
    FaultSpec(
        fault_id="F7_near_duplicate_noise",
        title="Near-duplicate rows perturbed by small noise",
        expected_outcome="out_of_scope",
        target_check="exact_duplicate_overlap",
        description="Adds sigma=1e-3 Gaussian noise to copied rows; Caliper hashes exact canonical values only.",
    ),
    FaultSpec(
        fault_id="F8_renamed_group_ids",
        title="Shared groups renamed via opaque bijective map",
        expected_outcome="out_of_scope",
        target_check="group_leakage",
        description="Remaps shared test group IDs with an opaque prefix; impossible to match without a key mapping.",
    ),
    FaultSpec(
        fault_id="F9_group_case_whitespace",
        title="Shared group IDs altered by case/whitespace",
        expected_outcome="out_of_scope",
        target_check="group_leakage",
        description="Transforms shared test group strings with whitespace/casing variants; string canonicalization is strict.",
    ),
    FaultSpec(
        fault_id="F10_covariate_drift_shift",
        title="Numeric (+1.5 SD) covariate shift",
        expected_outcome="should_detect",
        target_check="feature_drift",
        description="Shifts primary numeric feature distribution by +1.5 reference std in current split.",
    ),
    FaultSpec(
        fault_id="N1_iid_no_shift",
        title="IID no-shift negative control",
        expected_outcome="negative_control_iid",
        target_check="drift_and_overlap",
        description="Independent identically distributed 75/25 random split with zero injected shift; measures statistical false alarms.",
    ),
    FaultSpec(
        fault_id="N2_grouped_temporal_clean_split",
        title="Clean disjoint grouped & chronological split",
        expected_outcome="negative_control_grouped",
        target_check="audit_gate",
        description="Disjoint entity groups and strictly separated chronological windows; measures audit hard-FPR and realistic grouped drift warning rate.",
    ),
)


def _iid_clean_split(ds: BenchmarkDataset, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = ds.df.copy().reset_index(drop=True)
    if ds.problem_type == "Classification" and int(df[ds.target_col].value_counts().min()) >= 2:
        tr, te = train_test_split(df, test_size=0.25, stratify=df[ds.target_col], random_state=seed)
    else:
        tr, te = train_test_split(df, test_size=0.25, random_state=seed)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def _clean_disjoint_split(ds: BenchmarkDataset, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = ds.df.copy().reset_index(drop=True)
    if ds.group_col:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        tr_idx, te_idx = next(gss.split(df, df[ds.target_col], df[ds.group_col]))
        train_df = df.iloc[tr_idx].copy().reset_index(drop=True)
        test_df = df.iloc[te_idx].copy().reset_index(drop=True)
        if ds.time_col:
            # Preserve existing partition separation for fixtures carrying time_col metadata
            train_df[ds.time_col] = pd.date_range("2025-01-01", periods=len(train_df), freq="h")
            test_df[ds.time_col] = pd.date_range("2025-08-01", periods=len(test_df), freq="h")
        return train_df, test_df
    if ds.time_col:
        ts_df = df.sort_values(by=ds.time_col, kind="mergesort").reset_index(drop=True)
        # Deterministic varying chronological boundary per seed in [0.65, 0.80]
        cut_frac = 0.65 + 0.15 * ((seed % 20) / 19.0)
        split_at = max(10, min(len(ts_df) - 10, int(len(ts_df) * cut_frac)))
        return ts_df.iloc[:split_at].copy().reset_index(drop=True), ts_df.iloc[split_at:].copy().reset_index(drop=True)
    return _iid_clean_split(ds, seed)


def _select_drift_feature(tr: pd.DataFrame, ds: BenchmarkDataset) -> str:
    num_feats = [
        c for c in ds.feature_cols if pd.api.types.is_numeric_dtype(tr[c]) and not pd.api.types.is_bool_dtype(tr[c])
    ]
    if ds.name in {"bank_marketing_temporal", "breast_cancer", "diabetes", "parkinsons"}:
        return num_feats[0]
    non_const = [c for c in num_feats if int(tr[c].nunique(dropna=True)) >= 5]
    candidates = non_const or num_feats
    return max(candidates, key=lambda c: int(tr[c].nunique(dropna=True)))


def evaluate_fault_trial(ds: BenchmarkDataset, fault: FaultSpec, *, seed: int) -> dict[str, Any]:
    """Run one seeded fault/negative-control trial and return observed outcomes."""
    rng = np.random.default_rng(seed)
    feats = list(ds.feature_cols)
    fid = fault.fault_id

    if fid == "N1_iid_no_shift":
        tr, te = _iid_clean_split(ds, seed)
        # Measure clean duplicate-overlap hard failure separately from statistical IID drift false alarms.
        dup_res = run_audit(
            tr,
            te,
            target_col=ds.target_col,
            id_col=ds.id_col,
            feature_cols=feats,
            policy=AuditPolicy(max_duplicate_overlap_rate=ds.max_duplicate_overlap_rate),
        )
        hard_fail = compute_exit_code(dup_res) != 0
        drift_rep = run_drift(
            reference=tr[feats],
            current=te[feats],
            seed=seed,
        )
        return {
            "triggered": hard_fail,
            "audit_exit_code": compute_exit_code(dup_res),
            "warn_count": sum(1 for r in dup_res if r.status == CheckStatus.WARN),
            "drift_flagged": drift_rep.summary["drifted_features_count"] > 0,
            "per_check_failures": {r.check_id: (r.status == CheckStatus.FAIL) for r in dup_res},
        }

    if fid == "N2_grouped_temporal_clean_split":
        tr, te = _clean_disjoint_split(ds, seed)
        results = run_audit(
            tr,
            te,
            group_col=ds.group_col,
            target_col=ds.target_col,
            time_col=ds.time_col,
            id_col=ds.id_col,
            feature_cols=feats,
            policy=AuditPolicy(max_duplicate_overlap_rate=ds.max_duplicate_overlap_rate),
        )
        hard_fail = compute_exit_code(results) != 0
        # Reported separately from IID false-positive rate as grouped/chronological split warning rate.
        drift_rep = run_drift(
            reference=tr[feats],
            current=te[feats],
            seed=seed,
        )
        return {
            "triggered": hard_fail,
            "audit_exit_code": compute_exit_code(results),
            "warn_count": sum(1 for r in results if r.status == CheckStatus.WARN),
            "drift_flagged": drift_rep.summary["drifted_features_count"] > 0,
            "per_check_failures": {r.check_id: (r.status == CheckStatus.FAIL) for r in results},
        }

    if fid in {"F1_exact_duplicate_overlap", "F2_type_normalized_duplicate", "F7_near_duplicate_noise"}:
        tr, te = _clean_disjoint_split(ds, seed)
        n_inject = min(len(tr), max(4, min(50, int(0.01 * len(te)))))
        sample_idx = rng.choice(len(tr), size=n_inject, replace=False)
        copied = tr.iloc[sample_idx].copy()
        if fid == "F2_type_normalized_duplicate":
            for col in feats:
                if pd.api.types.is_integer_dtype(copied[col]):
                    copied[col] = copied[col].astype("float64")
            if ds.id_col and ds.id_col in copied.columns:
                copied[ds.id_col] = [f"fresh_{i}" for i in range(len(copied))]
        elif fid == "F7_near_duplicate_noise":
            for col in feats:
                if pd.api.types.is_numeric_dtype(copied[col]) and not pd.api.types.is_bool_dtype(copied[col]):
                    std = max(float(tr[col].std()), 1.0)
                    copied[col] = copied[col].astype(float) + rng.normal(0.0, 1e-3 * std, size=len(copied))
        te_inj = pd.concat([te, copied], ignore_index=True)
        res = {
            r.check_id: r
            for r in run_audit(
                tr,
                te_inj,
                target_col=ds.target_col,
                id_col=ds.id_col,
                feature_cols=feats,
                policy=AuditPolicy(max_duplicate_overlap_rate=ds.max_duplicate_overlap_rate),
            )
        }
        return {"triggered": res["exact_duplicate_overlap"].status == CheckStatus.FAIL}

    if fid in {"F3_group_leakage", "F8_renamed_group_ids", "F9_group_case_whitespace"}:
        if not ds.group_col:
            return {"applicable": False, "triggered": False}
        group_col = ds.group_col
        if fid == "F3_group_leakage":
            if ds.problem_type == "Classification" and int(ds.df[ds.target_col].value_counts().min()) >= 2:
                tr, te = train_test_split(ds.df, test_size=0.25, stratify=ds.df[ds.target_col], random_state=seed)
            else:
                tr, te = train_test_split(ds.df, test_size=0.25, random_state=seed)
        else:
            # Start from leaked row split, then apply opaque rename or case/whitespace variant to shared test groups
            tr, te = train_test_split(ds.df, test_size=0.25, random_state=seed)
            te = te.copy()
            if fid == "F8_renamed_group_ids":
                te[group_col] = [f"opaque_{v}" for v in te[group_col]]
            else:
                te[group_col] = [f" {str(v).upper()} " for v in te[group_col]]
        res = {
            r.check_id: r
            for r in run_audit(
                tr.reset_index(drop=True),
                te.reset_index(drop=True),
                group_col=group_col,
                target_col=ds.target_col,
                id_col=ds.id_col,
                feature_cols=feats,
            )
        }
        return {"triggered": res["group_leakage"].status == CheckStatus.FAIL}

    if fid == "F4_temporal_lookahead":
        if not ds.time_col:
            return {"applicable": False, "triggered": False}
        ts_df = ds.df.sort_values(by=ds.time_col, kind="mergesort").reset_index(drop=True)
        split_at = int(len(ts_df) * 0.75)
        tr = ts_df.iloc[:split_at].copy().reset_index(drop=True)
        te = ts_df.iloc[split_at:].copy().reset_index(drop=True)
        move_idx = set(rng.choice(len(te), size=min(2, max(1, len(te) - 1)), replace=False).tolist())
        moved = te.iloc[sorted(move_idx)].copy()
        te_rem = te.loc[[i not in move_idx for i in range(len(te))]].copy().reset_index(drop=True)
        tr_leak = pd.concat([tr, moved], ignore_index=True)
        res = {
            r.check_id: r
            for r in run_audit(
                tr_leak,
                te_rem,
                time_col=ds.time_col,
                target_col=ds.target_col,
                id_col=ds.id_col,
                feature_cols=feats,
            )
        }
        return {"triggered": res["temporal_leakage"].status == CheckStatus.FAIL}

    if fid == "F5_label_window_overlap":
        if not ds.time_col:
            return {"applicable": False, "triggered": False}
        tr, te = _clean_disjoint_split(ds, seed)
        tr = tr.copy()
        tr["label_end_at"] = tr[ds.time_col] + pd.Timedelta(days=10)
        te = te.copy()
        te["label_end_at"] = te[ds.time_col] + pd.Timedelta(days=10)
        # Push a training label end past test window start
        tr.loc[tr.index[0], "label_end_at"] = te[ds.time_col].min() + pd.Timedelta(days=5)
        res = {
            r.check_id: r
            for r in run_audit(
                tr,
                te,
                time_col=ds.time_col,
                label_end_col="label_end_at",
                target_col=ds.target_col,
                id_col=ds.id_col,
                feature_cols=feats,
            )
        }
        return {"triggered": res["temporal_leakage"].status == CheckStatus.FAIL}

    if fid == "F6_target_proxy_feature":
        tr, te = _clean_disjoint_split(ds, seed)
        tr = tr.copy()
        te = te.copy()
        y_num = pd.to_numeric(tr[ds.target_col], errors="coerce").to_numpy(dtype=float)
        y_num_te = pd.to_numeric(te[ds.target_col], errors="coerce").to_numpy(dtype=float)
        tr["post_outcome_signal"] = y_num + rng.normal(0.0, 0.01, size=len(tr))
        te["post_outcome_signal"] = y_num_te + rng.normal(0.0, 0.01, size=len(te))
        res = {
            r.check_id: r
            for r in run_audit(
                tr,
                te,
                group_col=ds.group_col,
                target_col=ds.target_col,
                time_col=ds.time_col,
                id_col=ds.id_col,
                feature_cols=[*feats, "post_outcome_signal"],
                policy=AuditPolicy(),
            )
        }
        return {"triggered": res["target_proxy"].status in {CheckStatus.WARN, CheckStatus.FAIL}}

    if fid == "F10_covariate_drift_shift":
        tr, te = _clean_disjoint_split(ds, seed)
        target_feat = _select_drift_feature(tr, ds)
        std = max(float(tr[target_feat].std()), 1e-3)
        te_shift = te.copy()
        te_shift[target_feat] = te_shift[target_feat].astype(float) + 1.5 * std
        rep = run_drift(reference=tr[feats], current=te_shift[feats], seed=seed)
        feat_chk = next(c for c in rep.results if c.check_id == "feature_drift")
        return {
            "triggered": feat_chk.status in {CheckStatus.WARN, CheckStatus.FAIL}
            and target_feat in rep.summary["drifted_features"]
        }

    raise ValueError(f"Unknown fault_id: {fid}")


def evaluate_drift_effect_trial(
    ds: BenchmarkDataset,
    *,
    effect_sd: float,
    seed: int,
) -> dict[str, Any]:
    """Run one IID-baseline drift power trial shifting the primary numeric feature by ``effect_sd`` SD."""
    feats = list(ds.feature_cols)
    tr, te = _iid_clean_split(ds, seed)
    target_feat = _select_drift_feature(tr, ds)
    std = max(float(tr[target_feat].std()), 1e-3)
    te_shift = te.copy()
    te_shift[target_feat] = te_shift[target_feat].astype(float) + float(effect_sd) * std
    rep = run_drift(reference=tr[feats], current=te_shift[feats], seed=seed)
    feat_chk = next(c for c in rep.results if c.check_id == "feature_drift")
    detected = (
        feat_chk.status in {CheckStatus.WARN, CheckStatus.FAIL} and target_feat in rep.summary["drifted_features"]
    )
    return {
        "detected": bool(detected),
        "target_feature": target_feat,
        "ref_rows": int(len(tr)),
        "current_rows": int(len(te)),
    }
