"""60-second hero demo: catching repeated-subject leakage on real UCI Parkinsons data."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from caliper.cli import main as caliper_cli_main

DATA_PATH = Path(__file__).resolve().parent / "data" / "parkinsons.csv"


def _evaluate_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> tuple[float, float]:
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(train_df[feature_cols], train_df[target_col])
    probs = clf.predict_proba(test_df[feature_cols])[:, 1]
    preds = clf.predict(test_df[feature_cols])
    return float(roc_auc_score(test_df[target_col], probs)), float(accuracy_score(test_df[target_col], preds))


def main() -> int:
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c not in {"name", "subject_id", "status"}]

    rand_train, rand_test = train_test_split(
        df,
        test_size=0.25,
        stratify=df["status"],
        random_state=7,
    )
    rand_auc, rand_acc = _evaluate_split(rand_train, rand_test, feature_cols, "status")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)
    g_train_idx, g_test_idx = next(gss.split(df[feature_cols], df["status"], df["subject_id"]))
    grp_train = df.iloc[g_train_idx].reset_index(drop=True)
    grp_test = df.iloc[g_test_idx].reset_index(drop=True)
    grp_auc, grp_acc = _evaluate_split(grp_train, grp_test, feature_cols, "status")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        rand_train_p = tmp_dir / "train_random.csv"
        rand_test_p = tmp_dir / "test_random.csv"
        grp_train_p = tmp_dir / "train_grouped.csv"
        grp_test_p = tmp_dir / "test_grouped.csv"
        rand_train.to_csv(rand_train_p, index=False)
        rand_test.to_csv(rand_test_p, index=False)
        grp_train.to_csv(grp_train_p, index=False)
        grp_test.to_csv(grp_test_p, index=False)

        print("Dataset: UCI Oxford Parkinsons (195 voice recordings, 32 subjects)")
        print()
        print(f"1) Naive random split  -> ROC-AUC: {rand_auc:.3f}, Accuracy: {rand_acc:.3f}")
        rand_exit = caliper_cli_main(
            [
                "audit",
                "--train",
                str(rand_train_p),
                "--test",
                str(rand_test_p),
                "--group-col",
                "subject_id",
                "--target-col",
                "status",
            ]
        )
        print(f"   caliper audit exit code: {rand_exit}")
        print()
        print(f"2) Grouped split       -> ROC-AUC: {grp_auc:.3f}, Accuracy: {grp_acc:.3f}")
        grp_exit = caliper_cli_main(
            [
                "audit",
                "--train",
                str(grp_train_p),
                "--test",
                str(grp_test_p),
                "--group-col",
                "subject_id",
                "--target-col",
                "status",
            ]
        )
        print(f"   caliper audit exit code: {grp_exit}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
