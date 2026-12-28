import json
from pathlib import Path

import plotly.express as px
import streamlit as st

from caliper.io.frames import sanitize_for_csv_export
from workbench.config import (
    MODELS_DIR,
    SUPPORTED_DATASET_EXTENSIONS,
)
from workbench.config.logging import get_logger
from workbench.data import read_tabular
from workbench.ml import (
    coerce_and_validate_inference_features,
    generate_standalone_inference_code,
    predict_with_model,
    resolve_positive_class,
)
from workbench.security import (
    list_saved_models,
    load_trained_model,
)
from workbench.ui.session import (
    dataframe_fingerprint,
    render_sidebar,
    select_working_dataset,
)
from workbench.ui.theme import page_header, plot_template, section_card_header, style_plotly_fig, trust_pill

logger = get_logger("Predict")


def _model_fingerprint(model_name: str | None) -> str:
    """Derive a lightweight cache fingerprint for a model file."""
    if not model_name:
        return "none"
    model_path = MODELS_DIR / model_name
    sig_path = model_path.with_suffix(".joblib.sig")
    if sig_path.is_file():
        try:
            sig_data = json.loads(sig_path.read_text(encoding="utf-8"))
            return f"hmac:{sig_data.get('signature', '')}"
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
    if model_path.is_file():
        stat = model_path.stat()
        return f"stat:{stat.st_mtime_ns}:{stat.st_size}"
    return "missing"


def _build_scoring_cache_id(
    model_name: str | None,
    model_fp: str,
    source_name: str,
    data_fp: str,
    threshold_override: float | None = None,
) -> str:
    """Build a cache key capturing model, dataset, and decision cutoff identity."""
    return f"{model_name}:{model_fp}::{source_name}:{data_fp}:{threshold_override}"


page_header(
    "Batch Scoring & Simulation",
    "Verify HMAC-signed model artifacts, inspect metadata, and score new tabular datasets.",
    badge="HMAC VERIFIED INFERENCE",
)

render_sidebar()

with st.container(border=True):
    section_card_header("Select Trained Model", "Cryptographically verified model artifacts signed with HMAC-SHA256")

    chosen_model_file = None
    bundle = None
    models_with_status = list_saved_models(include_trust_status=True)
    if not models_with_status:
        st.info("No saved models found in `Models/`. Train and save a model on the **Model Training** page first.")
        st.stop()
    else:
        display_map = {f"{name} [{status}]": (name, status) for name, status in models_with_status}
        display_keys = list(display_map.keys())
        chosen_display = st.selectbox("Model artifact", display_keys, key="predict_model_selector")
        if not chosen_display and display_keys:
            chosen_display = display_keys[0]

        chosen_model_file, chosen_status = display_map.get(chosen_display, (None, None))
        if not chosen_model_file:
            st.stop()
        else:
            if chosen_status != "Trusted":
                st.warning(
                    f"Artifact trust status: **{chosen_status}**. Untrusted or unsigned models will be blocked from loading to prevent code execution."
                )
            else:
                st.markdown(
                    f'<div class="ci-trust-row">{trust_pill("HMAC-SHA256 Verified", "ok")}'
                    f"{trust_pill(chosen_model_file, 'info')}</div>",
                    unsafe_allow_html=True,
                )

            try:
                bundle = load_trained_model(MODELS_DIR / chosen_model_file)
                if bundle.get("sklearn_version_mismatch"):
                    st.warning(
                        "This model was saved with a different scikit-learn version; execution may behave unexpectedly."
                    )
            except Exception as e:
                logger.warning("failed to load model %s: %s", chosen_model_file, e)
                st.error(f"Could not load model artifact: {e}")
                st.stop()

    if bundle:
        meta_c1, meta_c2, meta_c3, meta_c4 = st.columns(4)
        with meta_c1:
            st.metric("Algorithm", bundle.get("algorithm") or bundle.get("model_name", "Model"))
        with meta_c2:
            st.metric("Problem Type", bundle.get("problem_type", "Unknown"))
        with meta_c3:
            target_name = bundle.get("target_column") or bundle.get("target_col") or "Target"
            st.metric("Target Variable", target_name)
        with meta_c4:
            primary_metric = "accuracy" if bundle.get("problem_type") == "Classification" else "r2_score"
            metric_val = bundle.get("metrics", {}).get(primary_metric)
            if isinstance(metric_val, (int, float)):
                lbl = "Test Accuracy" if primary_metric == "accuracy" else "Test R²"
                metric_num = float(metric_val)
                st.metric(lbl, f"{metric_num * 100:.1f}%" if primary_metric == "accuracy" else f"{metric_num:.3f}")
            else:
                st.metric("Trained Date", str(bundle.get("created_at") or "Saved")[:10])

        req_features = bundle.get("feature_cols", [])
        if req_features:
            st.caption(
                f"Required predictor features ({len(req_features)}): {', '.join(f'`{f}`' for f in req_features)}"
            )

        with st.expander("Export Standalone Python Inference Script", expanded=False):
            st.caption("Generate a self-contained Python script to score datasets offline using this model artifact.")
            script_code = generate_standalone_inference_code(bundle, model_rel_path=chosen_model_file)
            st.code(script_code, language="python")
            st.download_button(
                "Download Inference Script (.py)",
                data=script_code,
                file_name=f"predict_{Path(chosen_model_file).stem}.py",
                mime="text/x-python",
                key="btn_download_standalone_script_predict",
            )

score_df = None
score_source_name = "active_dataset"
threshold_override: float | None = None

if bundle is not None:
    with st.container(border=True):
        section_card_header("Select Scoring Dataset", "Choose an existing dataset or upload a new file to score")

        data_source_mode = st.radio(
            "Scoring data source",
            ["Active workspace dataset", "Upload new scoring file"],
            horizontal=True,
            key="predict_data_source_mode",
        )

        if data_source_mode == "Active workspace dataset":
            active_df, active_name = select_working_dataset("Dataset to score")
            if active_df is not None and not active_df.empty:
                score_df = active_df
                score_source_name = active_name
        else:
            accepted_exts = sorted(ext.lstrip(".") for ext in SUPPORTED_DATASET_EXTENSIONS)
            scoring_file = st.file_uploader(
                "Upload file for inference", type=accepted_exts, key="predict_file_uploader"
            )
            if scoring_file:
                score_source_name = scoring_file.name
                try:
                    score_df = read_tabular(scoring_file, filename=scoring_file.name)
                except Exception as e:
                    st.error(f"Failed to read scoring file: {e}")

    if score_df is not None and not score_df.empty and bundle is not None:
        model_disp_name = bundle.get("algorithm") or bundle.get("model_name", chosen_model_file)
        train_ds_name = bundle.get("dataset_name")
        train_ds_fp = bundle.get("dataset_fingerprint")
        score_df_fp = dataframe_fingerprint(score_df)

        is_exact_overlap = bool(train_ds_fp and score_df_fp and train_ds_fp == score_df_fp)
        is_name_overlap = bool(train_ds_name and score_source_name and train_ds_name == score_source_name)

        if is_exact_overlap:
            st.warning(
                "**Training-data overlap detected.** The selected scoring dataset matches the data "
                "associated with this model's training run. These batch predictions are not an independent "
                "evaluation of performance on unseen data. Consult **Model Training** for the model's holdout evaluation results."
            )
        elif is_name_overlap and not train_ds_fp:
            st.warning(
                f"**Possible training-data overlap.** The scoring dataset name (`{score_source_name}`) matches "
                "the model's recorded training source. Because cryptographic fingerprint evidence is unavailable "
                "for this model, content equality cannot be verified. Batch scoring may not reflect independent "
                "performance on unseen data."
            )
        elif is_name_overlap and train_ds_fp and train_ds_fp != score_df_fp:
            st.info(
                f"**Dataset version note:** The scoring file name (`{score_source_name}`) matches the model's training "
                "source name, but content fingerprint analysis confirms this dataset has different records or values. "
                "Batch predictions will score this modified dataset version."
            )
        elif not train_ds_fp and not train_ds_name:
            st.caption(
                "Model provenance metadata (training source and fingerprint) is unavailable for this artifact. "
                "Overlap verification cannot be performed."
            )

        with st.container(border=True):
            section_card_header(
                "Run Prediction", f"Generate batch predictions for {len(score_df):,} records using `{model_disp_name}`"
            )
            st.caption(
                "Batch prediction applies the selected model to the chosen records. "
                "Model evaluation metrics are calculated separately in Model Training."
            )

            binary_classes = bundle.get("classes") or []
            if bundle.get("problem_type") == "Classification" and len(binary_classes) == 2:
                raw_th = bundle.get("decision_threshold")
                saved_th = float(raw_th) if isinstance(raw_th, (int, float)) and not isinstance(raw_th, bool) else 0.50
                slider_th = round(min(0.95, max(0.05, saved_th)) / 0.05) * 0.05
                pos_cls = resolve_positive_class(binary_classes, bundle.get("positive_class"))
                threshold_override = st.slider(
                    "Inference Decision Cutoff",
                    min_value=0.05,
                    max_value=0.95,
                    value=round(slider_th, 2),
                    step=0.05,
                    key="predict_threshold_slider",
                    help=f"Decision threshold for positive class '{pos_cls}'. Saved model default is {saved_th:.2f}.",
                )

            if st.button("Generate predictions", type="primary", key="btn_run_predictions"):
                st.session_state.pop("predict_last_preds", None)
                st.session_state.pop("predict_last_scoring_id", None)
                st.session_state.pop("predict_last_source", None)
                st.session_state.pop("predict_last_model", None)
                try:
                    with st.spinner("Executing batch inference pipeline across records..."):
                        preds_df = predict_with_model(bundle, score_df, threshold_override=threshold_override)

                        if "category_drift" in preds_df.attrs:
                            drift_info = preds_df.attrs["category_drift"]
                            drift_desc = ", ".join(f"`{col}` ({len(vals)} unseen)" for col, vals in drift_info.items())
                            st.warning(
                                f"Category drift detected during scoring: {drift_desc}. Unseen categories were mapped to unknown per pipeline policy."
                            )

                        model_fp = _model_fingerprint(chosen_model_file)
                        data_fp = dataframe_fingerprint(score_df)
                        current_scoring_id = _build_scoring_cache_id(
                            chosen_model_file, model_fp, score_source_name, data_fp, threshold_override
                        )
                        st.session_state["predict_last_preds"] = preds_df
                        st.session_state["predict_last_source"] = score_source_name
                        st.session_state["predict_last_model"] = chosen_model_file
                        st.session_state["predict_last_scoring_id"] = current_scoring_id
                        st.success(f"Generated predictions for {len(preds_df):,} records.")
                except ValueError as ve:
                    st.session_state.pop("predict_last_preds", None)
                    st.session_state.pop("predict_last_scoring_id", None)
                    st.error(f"Prediction validation error: {ve}")
                except Exception as e:
                    st.session_state.pop("predict_last_preds", None)
                    st.session_state.pop("predict_last_scoring_id", None)
                    logger.error("prediction error: %s", e, exc_info=True)
                    st.error(f"Prediction failed: {e}")

model_fp = _model_fingerprint(chosen_model_file) if chosen_model_file else "none"
data_fp = dataframe_fingerprint(score_df) if score_df is not None and not score_df.empty else "none"
current_scoring_id = _build_scoring_cache_id(
    chosen_model_file, model_fp, score_source_name, data_fp, threshold_override
)
scored_results = st.session_state.get("predict_last_preds")
last_scoring_id = st.session_state.get("predict_last_scoring_id")

if chosen_model_file and scored_results is not None and not scored_results.empty:
    if last_scoring_id == current_scoring_id:
        with st.container(border=True):
            section_card_header("Predictions Preview & Export", "Inspect scored dataset and export results")
            st.caption(
                f"**Artifact:** `{st.session_state.get('predict_last_model', chosen_model_file)}` | "
                f"**Source:** `{st.session_state.get('predict_last_source', score_source_name)}` "
                f"({len(scored_results):,} records)"
            )

            pred_cols = [c for c in scored_results.columns if c.startswith("prediction")]
            target_name = bundle.get("target_column") or bundle.get("target_col") or "Target"
            if target_name in scored_results.columns:
                st.info(
                    f"**Observed vs. Predicted:** `{target_name}` contains observed target values from the source dataset. "
                    f"{', '.join(f'`{c}`' for c in pred_cols)} contains values generated by `{model_disp_name}`. "
                    "Batch predictions should not be confused with ground truth or independent evaluation metrics."
                )

            st.dataframe(scored_results.head(15), width="stretch", hide_index=True)

            pipe = bundle.get("pipeline")
            req_features = bundle.get("feature_cols", []) if bundle is not None else []
            if (
                pipe is not None
                and hasattr(pipe, "predict_proba")
                and req_features
                and score_df is not None
                and bundle is not None
            ):
                try:
                    prob_features_df = coerce_and_validate_inference_features(score_df, bundle, req_features)
                    probs = pipe.predict_proba(prob_features_df)
                    if probs.ndim == 2 and probs.shape[1] > 1:
                        est_classes = list(getattr(pipe, "classes_", []))
                        raw_classes = bundle.get("classes")
                        classes_list = (
                            est_classes if est_classes else (list(raw_classes) if raw_classes is not None else [])
                        )
                        if len(classes_list) >= 2:
                            pos_cls = resolve_positive_class(classes_list, bundle.get("positive_class"))
                            pos_idx = classes_list.index(pos_cls)
                        else:
                            pos_idx = 1
                        pos_probs = probs[:, pos_idx]
                        fig_prob = px.histogram(
                            x=pos_probs,
                            nbins=25,
                            labels={"x": f"Predicted Probability of Positive Class ({target_name})"},
                            title=f"Inference Probability Distribution ({target_name})",
                            color_discrete_sequence=["#38bdf8"],
                        )
                        fig_prob.update_layout(
                            height=250,
                            margin={"l": 20, "r": 20, "t": 35, "b": 20},
                            xaxis_title="Confidence / Probability Score",
                            yaxis_title="Record Count",
                            template=plot_template(),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        style_plotly_fig(fig_prob)
                        st.plotly_chart(fig_prob, width="stretch", theme="streamlit")
                except Exception as pe:
                    logger.debug("predict_proba chart notice: %s", pe)

            csv_bytes = sanitize_for_csv_export(scored_results).to_csv(index=False).encode("utf-8")
            src_stem = Path(st.session_state.get("predict_last_source", "dataset")).stem
            st.download_button(
                label="Download scored predictions (CSV)",
                data=csv_bytes,
                file_name=f"scored_predictions_{src_stem}.csv",
                mime="text/csv",
                key="download_dedicated_predictions",
            )
            st.caption(f"Appended prediction column(s): {', '.join(f'`{c}`' for c in pred_cols)}")
    elif score_df is not None and not score_df.empty:
        st.info(
            "The selected model or scoring dataset has changed. Click **Generate predictions** above to score the updated dataset."
        )
