"""Thin UI client for `caliper.audit` and `caliper.compare_splits`."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from caliper import audit, compare_splits, render_audit_html
from caliper.io.readers import read_tabular
from workbench.config import (
    list_ready_datasets,
    resolve_dataset_path,
)
from workbench.ui.session import render_sidebar
from workbench.ui.theme import metric_card, page_header, sanitize_error_message, section_card_header

page_header(
    "Split Audit & Optimism Gap",
    "Run Caliper leakage audits (duplicates, groups, timestamps, target proxies) and quantify naive-vs-safe optimism gaps.",
    badge="SDK GATE",
)
render_sidebar()

ready_files = list_ready_datasets()

tab_audit, tab_compare = st.tabs(["Train / Test Split Audit", "Optimism Gap (Compare Splits)"])

with tab_audit:
    with st.container(border=True):
        section_card_header(
            "1. Select Train & Test Splits", "Upload CSV/Parquet files or pick datasets from `Datasets/`."
        )
        c1, c2 = st.columns(2)
        with c1:
            up_train = st.file_uploader(
                "Upload training split", type=["csv", "tsv", "parquet", "xlsx"], key="audit_up_tr"
            )
            sel_train = st.selectbox("Or select workspace train file", ["(none)", *ready_files], key="audit_sel_tr")
        with c2:
            up_test = st.file_uploader("Upload test split", type=["csv", "tsv", "parquet", "xlsx"], key="audit_up_te")
            sel_test = st.selectbox("Or select workspace test file", ["(none)", *ready_files], key="audit_sel_te")

    train_df: pd.DataFrame | None = None
    test_df: pd.DataFrame | None = None
    try:
        if up_train is not None:
            train_df = read_tabular(up_train, filename=up_train.name)
        elif sel_train != "(none)":
            with resolve_dataset_path(sel_train).open("rb") as fh:
                train_df = read_tabular(fh, filename=sel_train)

        if up_test is not None:
            test_df = read_tabular(up_test, filename=up_test.name)
        elif sel_test != "(none)":
            with resolve_dataset_path(sel_test).open("rb") as fh:
                test_df = read_tabular(fh, filename=sel_test)
    except Exception as exc:
        st.error(sanitize_error_message(str(exc)))

    if train_df is not None and test_df is not None:
        common_cols = sorted(set(map(str, train_df.columns)) & set(map(str, test_df.columns)))
        with st.container(border=True):
            section_card_header("2. Configure Audit Columns", "Map optional group, time, target, and ID columns.")
            col1, col2, col3, col4 = st.columns(4)
            group_col = col1.selectbox("Group / Entity column", ["(none)", *common_cols], key="aud_grp")
            time_col = col2.selectbox("Timestamp column", ["(none)", *common_cols], key="aud_time")
            target_col = col3.selectbox("Target column", ["(none)", *common_cols], key="aud_tgt")
            id_col = col4.selectbox("Row ID column", ["(none)", *common_cols], key="aud_id")

            if st.button("Run Split Audit", type="primary", key="run_split_audit_btn"):
                try:
                    report = audit(
                        train_df,
                        test_df,
                        group_col=None if group_col == "(none)" else group_col,
                        time_col=None if time_col == "(none)" else time_col,
                        target_col=None if target_col == "(none)" else target_col,
                        id_col=None if id_col == "(none)" else id_col,
                    )
                    st.session_state["last_audit_report"] = report.to_dict()
                except Exception as exc:
                    st.error(sanitize_error_message(str(exc)))

    last_audit = st.session_state.get("last_audit_report")
    if isinstance(last_audit, dict):
        with st.container(border=True):
            section_card_header("Audit Decision & Checks", "Structured CheckResult summary from `caliper.audit`.")
            m1, m2, m3 = st.columns(3)
            with m1:
                metric_card("Decision", str(last_audit.get("decision", "UNKNOWN")))
            with m2:
                metric_card("Exit Code", str(last_audit.get("exit_code", "-")))
            with m3:
                metric_card("Checks Executed", str(len(last_audit.get("checks", []))))

            table_rows = [
                {
                    "Check": c.get("check_id"),
                    "Status": c.get("status"),
                    "Metric": c.get("metric"),
                    "Threshold": c.get("threshold"),
                    "Sufficient": c.get("sufficient_evidence"),
                    "Message": c.get("message"),
                }
                for c in last_audit.get("checks", [])
            ]
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
            d1, d2 = st.columns(2)
            d1.download_button(
                "Download audit.json",
                data=json.dumps(last_audit, indent=2),
                file_name="audit.json",
                mime="application/json",
            )
            d2.download_button(
                "Download audit.html",
                data=render_audit_html(last_audit),
                file_name="audit.html",
                mime="text/html",
            )
    else:
        st.info("Provide both a training split and a test split above to run `caliper.audit`.")

with tab_compare:
    with st.container(border=True):
        section_card_header(
            "Measure Optimism Gap", "Compare naive random splits against group or chronological splits."
        )
        if not ready_files:
            st.info("Add a dataset to `Datasets/` (or load sample datasets on Home) to run `caliper.compare_splits`.")
        else:
            ds_choice = st.selectbox("Dataset", ready_files, key="cmp_ds_choice")
            try:
                with resolve_dataset_path(ds_choice).open("rb") as fh:
                    cmp_df = read_tabular(fh, filename=ds_choice)
            except Exception as exc:
                st.error(sanitize_error_message(str(exc)))
                cmp_df = None
            if cmp_df is not None:
                cols = [str(c) for c in cmp_df.columns]
                a1, a2, a3, a4 = st.columns(4)
                cmp_target = a1.selectbox("Target", cols, index=max(0, len(cols) - 1), key="cmp_tgt")
                cmp_group = a2.selectbox("Group column", ["(none)", *cols], key="cmp_grp")
                cmp_time = a3.selectbox("Time column", ["(none)", *cols], key="cmp_time")
                cmp_repeats = int(a4.number_input("Paired repeats", min_value=2, max_value=20, value=5, key="cmp_rep"))

                if st.button("Compare Splits", type="primary", key="run_cmp_btn"):
                    if cmp_group == "(none)" and cmp_time == "(none)":
                        st.warning("Select at least a group column or time column for the safe split.")
                    else:
                        try:
                            cmp_rep = compare_splits(
                                cmp_df,
                                target_col=cmp_target,
                                group_col=None if cmp_group == "(none)" else cmp_group,
                                time_col=None if cmp_time == "(none)" else cmp_time,
                                n_repeats=cmp_repeats,
                            )
                            st.session_state["last_compare_report"] = cmp_rep.to_dict()
                        except Exception as exc:
                            st.error(sanitize_error_message(str(exc)))

                last_cmp = st.session_state.get("last_compare_report")
                if isinstance(last_cmp, dict):
                    st.success(str(last_cmp.get("summary", "")))
                    st.json(last_cmp.get("optimism_gap", {}))
