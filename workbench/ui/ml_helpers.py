"""UI rendering helpers for the Caliper Model Training page."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from workbench.config.logging import get_logger
from workbench.ml import evaluate_threshold_metrics, generate_standalone_inference_code
from workbench.security import save_trained_model
from workbench.ui.session import results_match_active
from workbench.ui.theme import (
    chart_palette,
    plot_template,
    section_card_header,
    style_plotly_fig,
    trust_pill,
)

logger = get_logger("ML_UI")


def render_feature_importance_chart(fi_dict: dict[str, float], title: str, imp_metric: str) -> None:
    """Render a horizontal bar chart of model feature importances."""
    fi_df = pd.DataFrame(list(fi_dict.items()), columns=["Feature", imp_metric]).sort_values(
        by=imp_metric, ascending=True
    )
    fig_fi = px.bar(
        fi_df,
        x=imp_metric,
        y="Feature",
        orientation="h",
        color=imp_metric,
        color_continuous_scale="Blues",
        template=plot_template(),
        title=title,
    )
    style_plotly_fig(fig_fi)
    st.plotly_chart(fig_fi, width="stretch", theme="streamlit")


def _render_feature_importance_tabs(results: dict[str, Any]) -> None:
    raw_fi = results.get("feature_importances")
    grouped_fi = results.get("grouped_feature_importances")
    if not (raw_fi or grouped_fi):
        st.info("Feature importance is not available for this model type.")
        return

    imp_metric = results.get("importance_type", "Feature Importance / Relative Weight")
    st.caption(f"**Metric:** {imp_metric}. Values reflect model associations, not causal effect.")
    if grouped_fi and raw_fi and grouped_fi != raw_fi:
        tab_orig, tab_encoded = st.tabs(["Original features (aggregated)", "Encoded levels"])
        with tab_orig:
            render_feature_importance_chart(grouped_fi, "Feature Importance (Aggregated)", imp_metric)
        with tab_encoded:
            render_feature_importance_chart(raw_fi, "Feature Importance (Encoded Levels)", imp_metric)
    else:
        fi_map = grouped_fi or raw_fi
        if isinstance(fi_map, dict):
            render_feature_importance_chart(fi_map, "Feature Importance", imp_metric)


def _render_cv_baseline_row(
    folds: int,
    primary_label: str,
    primary_value: str,
    primary_help: str,
    primary_range: str,
    secondary_label: str,
    secondary_value: str,
    secondary_help: str,
    secondary_range: str,
    baseline_label: str,
    baseline_value: str,
    baseline_help: str,
    baseline_caption: str,
) -> None:
    """Render the 3-column cross-validation and dummy-baseline benchmark strip."""
    st.markdown("##### Cross-Validation & Baseline Benchmark")
    cv1, cv2, cv3 = st.columns(3)
    with cv1:
        st.metric(f"{folds}-Fold {primary_label}", primary_value, help=primary_help)
        st.caption(primary_range)
    with cv2:
        st.metric(f"{folds}-Fold {secondary_label}", secondary_value, help=secondary_help)
        st.caption(secondary_range)
    with cv3:
        st.metric(baseline_label, baseline_value, help=baseline_help)
        st.caption(baseline_caption)


def render_classification_evaluation(results: dict[str, Any]) -> None:
    """Render classification holdout metrics, threshold tuner, CV summary, CM, and FI."""
    if results.get("stratified_warning"):
        st.info(results["stratified_warning"])

    acc_pct = results["accuracy"] * 100
    prec_pct = results.get("precision", 0) * 100
    base_pct = results.get("baseline_accuracy", 0) * 100
    model_disp_name = results.get("model_name", "model")

    if acc_pct < base_pct:
        diff = base_pct - acc_pct
        st.warning(
            f"**Model Verdict: Below baseline performance.** This {model_disp_name} achieved "
            f"**{acc_pct:.1f}% accuracy** on holdout test data, underperforming the majority-class "
            f"baseline ({base_pct:.1f}%) by **{diff:.1f} percentage points**. "
            "Address feature representation or class imbalance before relying on these predictions."
        )
    elif abs(acc_pct - base_pct) <= 3.0 and base_pct > 70.0:
        st.info(
            f"**Model Verdict: Baseline parity.** Achieved **{acc_pct:.1f}% accuracy** and "
            f"**{prec_pct:.1f}% weighted precision** on unseen test data (majority baseline: {base_pct:.1f}%)."
        )
    else:
        gain = acc_pct - base_pct
        st.success(
            f"**Model Verdict: Above baseline.** This {model_disp_name} achieved **{acc_pct:.1f}% accuracy** "
            f"(weighted precision: **{prec_pct:.1f}%**) on holdout test data, beating the "
            f"majority baseline ({base_pct:.1f}%) by **+{gain:.1f} percentage points**."
        )

    cols = st.columns(5 if results.get("f1_macro") is not None else 4)
    cols[0].metric("Accuracy", f"{results['accuracy'] * 100:.2f}%")
    cols[1].metric("Precision (Weighted)", f"{results['precision'] * 100:.2f}%")
    cols[2].metric("Recall (Weighted)", f"{results['recall'] * 100:.2f}%")
    cols[3].metric("F1 (Weighted)", f"{results['f1_score'] * 100:.2f}%")
    if results.get("f1_macro") is not None:
        cols[4].metric("F1 (Macro)", f"{results['f1_macro'] * 100:.2f}%")

    if results.get("positive_class") is not None:
        st.markdown(
            f'<div style="font-size: 0.84rem; color: var(--ci-text-2); margin: 0.6rem 0 0.85rem 0; '
            f"padding: 8px 14px; background: var(--ci-tint); border-radius: var(--ci-radius-sm); "
            f'border: 1px solid var(--ci-border); font-variant-numeric: tabular-nums;">'
            f"<strong>Positive class {escape(str(results['positive_class']))}</strong> &nbsp;|&nbsp; "
            f"Precision <strong>{results['positive_precision'] * 100:.2f}%</strong> &nbsp;|&nbsp; "
            f"Recall <strong>{results['positive_recall'] * 100:.2f}%</strong> &nbsp;|&nbsp; "
            f"F1 <strong>{results['positive_f1'] * 100:.2f}%</strong> &nbsp;|&nbsp; "
            f"Support <strong>{results['positive_support']}</strong>"
            f"</div>",
            unsafe_allow_html=True,
        )

        if results.get("y_test_proba") is not None and len(results.get("classes", [])) == 2:
            st.markdown("##### Decision Cutoff Threshold Tuning (OOF Validation)")
            if results.get("y_val_proba") is None or results.get("y_val") is None:
                st.warning(
                    results.get("oof_warning")
                    or (
                        "Out-of-fold validation probabilities are unavailable for this split strategy. "
                        "Cutoff tuning is disabled here to keep the holdout test set isolated; "
                        "override `--threshold` during inference on unseen data if needed."
                    )
                )
            else:
                if results.get("oof_warning"):
                    st.warning(results["oof_warning"])
                col_th1, col_th2 = st.columns([2, 3])
                raw_thresh = results.get("decision_threshold")
                current_thresh = (
                    float(raw_thresh)
                    if isinstance(raw_thresh, (int, float)) and not isinstance(raw_thresh, bool)
                    else 0.50
                )
                slider_thresh = round(round(min(0.95, max(0.05, current_thresh)) / 0.05) * 0.05, 2)
                with col_th1:
                    new_thresh = st.slider(
                        "Decision Cutoff Threshold",
                        min_value=0.05,
                        max_value=0.95,
                        value=slider_thresh,
                        step=0.05,
                        key="ml_decision_threshold_slider",
                        help="Probability cutoff evaluated strictly on out-of-fold validation predictions.",
                    )
                val_metrics = results.get("val_metrics") or {}
                with col_th2:
                    val_mcc_str = f" | Val MCC: **{val_metrics['mcc']:.3f}**" if "mcc" in val_metrics else ""
                    val_f1_str = (
                        f" | Val F1: **{val_metrics['f1_score'] * 100:.2f}%**" if "f1_score" in val_metrics else ""
                    )
                    st.caption(
                        f"Positive class: **{escape(str(results['positive_class']))}** "
                        f"(cutoff: **{current_thresh:.2f}**{val_mcc_str}{val_f1_str}). "
                        "Tuned strictly on out-of-fold validation predictions to keep holdout isolated."
                    )
                    if st.button("Apply Cutoff to Holdout Test Set", key="btn_apply_threshold_holdout"):
                        updated_test_metrics = evaluate_threshold_metrics(
                            results["y_test"],
                            results["y_test_proba"],
                            results["classes"],
                            threshold=new_thresh,
                            positive_class=results["positive_class"],
                        )
                        results.update(updated_test_metrics)
                        st.session_state["ml_results"] = results
                        st.rerun()
                if abs(new_thresh - current_thresh) > 1e-4:
                    results["val_metrics"] = evaluate_threshold_metrics(
                        results["y_val"],
                        results["y_val_proba"],
                        results["classes"],
                        threshold=new_thresh,
                        positive_class=results["positive_class"],
                    )
                    results["decision_threshold"] = float(new_thresh)
                    st.session_state["ml_results"] = results
                    st.session_state.pop("last_saved_model_path", None)
                    st.rerun()

    if results.get("cv_folds"):
        _render_cv_baseline_row(
            results["cv_folds"],
            "CV Accuracy",
            f"{results['cv_accuracy_mean'] * 100:.2f}%",
            f"Mean across {results['cv_folds']} folds (±{results['cv_accuracy_std'] * 100:.2f}% std).",
            f"Range: {(results['cv_accuracy_mean'] - results['cv_accuracy_std']) * 100:.1f}% to "
            f"{(results['cv_accuracy_mean'] + results['cv_accuracy_std']) * 100:.1f}%",
            "CV Macro F1",
            f"{results['cv_f1_macro_mean'] * 100:.2f}%",
            f"Mean Macro F1 across {results['cv_folds']} folds (±{results['cv_f1_macro_std'] * 100:.2f}% std).",
            f"Range: {(results['cv_f1_macro_mean'] - results['cv_f1_macro_std']) * 100:.1f}% to "
            f"{(results['cv_f1_macro_mean'] + results['cv_f1_macro_std']) * 100:.1f}%",
            "Dummy Baseline Accuracy",
            f"{results.get('baseline_accuracy', 0) * 100:.2f}%",
            "Majority-class baseline without feature learning.",
            f"Baseline Macro F1: {results.get('baseline_f1_macro', 0) * 100:.1f}%",
        )

    tab_cm, tab_fi = st.tabs(["Confusion Matrix", "Feature Importance"])
    with tab_cm:
        cm = results["confusion_matrix"]
        classes = results["classes"]
        fig_cm = px.imshow(
            cm,
            labels={"x": "Predicted Class", "y": "Actual Class", "color": "Count"},
            x=[str(c) for c in classes],
            y=[str(c) for c in classes],
            text_auto=True,
            color_continuous_scale="Blues",
            template=plot_template(),
        )
        fig_cm.update_layout(title="Confusion Matrix")
        style_plotly_fig(fig_cm)
        st.plotly_chart(fig_cm, width="stretch", theme="streamlit")

    with tab_fi:
        _render_feature_importance_tabs(results)


def render_regression_evaluation(results: dict[str, Any], target_column: str) -> None:
    """Render regression holdout metrics, CV summary, residual scatter, and FI."""
    r2_score = float(results["r2_score"])
    mae = results["mae"]
    target_name = results.get("target_column") or target_column
    if r2_score < 0:
        verdict_detail = f"performs worse than a constant mean baseline (R² = **{r2_score:.4f}**)"
    else:
        verdict_detail = f"explains **{r2_score * 100:.1f}% of variance**"
    st.info(
        f"**Model Verdict:** {results.get('model_name', 'Model')} {verdict_detail} "
        f"in **{target_name}** (MAE ±{mae:.2f})."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² Score", f"{results['r2_score']:.4f}")
    m2.metric("RMSE", f"{results['rmse']:.4f}")
    m3.metric("MAE", f"{results['mae']:.4f}")
    m4.metric("MSE", f"{results['mse']:.4f}")

    if results.get("cv_folds"):
        _render_cv_baseline_row(
            results["cv_folds"],
            "CV R²",
            f"{results['cv_r2_mean']:.4f}",
            f"Mean across {results['cv_folds']} folds (±{results['cv_r2_std']:.4f} std).",
            f"Range: {results['cv_r2_mean'] - results['cv_r2_std']:.4f} to "
            f"{results['cv_r2_mean'] + results['cv_r2_std']:.4f}",
            "CV RMSE",
            f"{results['cv_rmse_mean']:.4f}",
            f"Mean across {results['cv_folds']} folds (±{results['cv_rmse_std']:.4f} std).",
            f"Range: {results['cv_rmse_mean'] - results['cv_rmse_std']:.4f} to "
            f"{results['cv_rmse_mean'] + results['cv_rmse_std']:.4f}",
            "Dummy Baseline R²",
            f"{results.get('baseline_r2', 0):.4f}",
            "Mean-target baseline without feature learning.",
            f"Baseline RMSE: {results.get('baseline_rmse', 0):.4f}",
        )

    tab_res, tab_fi_reg = st.tabs(["Actual vs Predicted", "Feature Importance"])
    with tab_res:
        pred_df = pd.DataFrame(
            {
                "Actual": results["y_test"],
                "Predicted": results["y_pred"],
                "Residual": results["residuals"],
            }
        )
        plot_pred_df = pred_df.sample(25_000, random_state=42) if len(pred_df) > 25_000 else pred_df
        fig_pred = px.scatter(
            plot_pred_df,
            x="Actual",
            y="Predicted",
            color_discrete_sequence=[chart_palette()[0]],
            template=plot_template(),
            opacity=0.75,
            title="Actual vs Predicted" + (" (sampled 25k)" if len(pred_df) > 25_000 else ""),
        )
        finite_actual = pred_df["Actual"].dropna()
        finite_actual = finite_actual[np.isfinite(finite_actual)]
        finite_pred = pred_df["Predicted"].dropna()
        finite_pred = finite_pred[np.isfinite(finite_pred)]
        if not finite_actual.empty and not finite_pred.empty:
            min_val = min(float(finite_actual.min()), float(finite_pred.min()))
            max_val = max(float(finite_actual.max()), float(finite_pred.max()))
            fig_pred.add_trace(
                go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode="lines",
                    name="Ideal y = x",
                    line={"color": "#EF4444", "dash": "dash"},
                )
            )
        style_plotly_fig(fig_pred)
        st.plotly_chart(fig_pred, width="stretch", theme="streamlit")

    with tab_fi_reg:
        _render_feature_importance_tabs(results)


def render_model_export_section(selected_file: str, df: pd.DataFrame) -> None:
    """Render HMAC-SHA256 artifact export and standalone inference script generator."""
    with st.container(border=True):
        section_card_header(
            "Signed Model Export & Batch Scoring",
            "Export HMAC-SHA256 signed model bundles and standalone Python inference scripts",
        )

        current_results = st.session_state.get("ml_results")
        if not isinstance(current_results, dict) or not results_match_active(current_results, selected_file, df=df):
            st.info("Train a model above first, then export or score it here.")
            return

        col_save_left, col_save_right = st.columns([1.5, 1])
        with col_save_left:
            last_saved = st.session_state.get("last_saved_model_path")
            if last_saved and Path(last_saved).is_file():
                st.markdown(
                    f'<div class="ci-trust-row">{trust_pill("HMAC-SHA256 Signed", "ok")}'
                    f"{trust_pill(Path(last_saved).name, 'info')}</div>",
                    unsafe_allow_html=True,
                )
                st.success(f"Model saved and HMAC-signed as `{Path(last_saved).name}` in `Models/`.")

            default_save_name = (
                (
                    f"{current_results.get('model_name', 'model')}_"
                    f"{current_results.get('target_col', current_results.get('target_column', 'model'))}"
                )
                .replace(" ", "_")
                .lower()
            )
            save_name = st.text_input("Save copy with custom name", value=default_save_name, key="ml_save_model_name")
            if st.button("Save named copy", key="btn_save_model_explicit"):
                try:
                    path = save_trained_model(current_results, save_name)
                    st.success(f"Model saved and HMAC-signed as `{path.name}` in `Models/`.")
                except Exception as e:
                    st.error(f"Save failed: {e}")

        with col_save_right:
            st.markdown(
                '<div class="ci-side-label" style="margin-top:0.3rem;">Batch Scoring</div>', unsafe_allow_html=True
            )
            try:
                st.page_link(
                    "pages/predict.py",
                    label="Open Batch Prediction",
                    icon=":material/batch_prediction:",
                    help="Score new datasets with HMAC verification and drift warnings",
                )
            except Exception as exc:
                logger.debug("suppressed error in %s: %s", "open_batch_scoring_link", exc)
            st.caption("Score unseen datasets with HMAC signature checks and CSV export.")

        with st.expander("Standalone Python Inference Script", expanded=False):
            st.caption("Self-contained CLI script for offline batch scoring with HMAC verification.")
            script_code = generate_standalone_inference_code(
                current_results,
                model_rel_path=f"Models/{save_name}.joblib",
            )
            st.code(script_code, language="python")
            st.download_button(
                "Download Inference Script (.py)",
                data=script_code,
                file_name=f"predict_{save_name}.py",
                mime="text/x-python",
                key="btn_download_standalone_script_ml",
            )
