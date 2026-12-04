from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.dataset_ui import (
    dataframe_fingerprint,
    dataset_fingerprint,
    render_sidebar,
    results_match_active,
    select_working_dataset,
)
from utils.logsys import get_logger
from utils.ml import (
    detect_problem_type,
    is_likely_id_column,
    save_trained_model,
    train_and_evaluate_model,
)
from utils.paths import resolve_dataset_path
from utils.theme import (
    page_header,
    sanitize_error_message,
    section_card_header,
    trust_pill,
)
from utils.ui_ml_helpers import (
    render_classification_evaluation,
    render_model_export_section,
    render_regression_evaluation,
)

logger = get_logger("ML_Page")

page_header(
    "Model Training",
    "Leak-free scikit-learn pipelines with fold-isolated preprocessing, OOF threshold tuning, and HMAC-signed export.",
    badge="LEAK-FREE PIPELINE",
)

df, selected_file = select_working_dataset("Active dataset")
render_sidebar()

if df.empty or len(df.columns) < 2 or len(df) < 2:
    st.warning("The selected dataset must contain at least 2 columns and at least 2 rows to train machine learning models.")
    st.stop()

with st.container(border=True):
    section_card_header(
        "Model Configuration",
        f"Configure target, task framing, and predictors for {selected_file}",
    )
    col1, col2 = st.columns(2)

    with col1:
        target_column = st.selectbox(
            "Target variable",
            df.columns.tolist(),
            index=len(df.columns) - 1,
        )

    if not target_column:
        st.warning("Select a target variable to continue.")
        st.stop()

    auto_type = detect_problem_type(df, target_column)

    with col2:
        problem_type = st.radio(
            "Problem type",
            ["Classification", "Regression"],
            index=0 if auto_type == "Classification" else 1,
            horizontal=True,
            help=f"Auto-detected as: {auto_type}",
        )

    available_features = [col for col in df.columns if col != target_column]
    if not available_features:
        st.warning("No input features available to predict the selected target. At least one predictor feature is required.")
        st.stop()

    id_cols = [c for c in available_features if is_likely_id_column(df, c)]
    default_features = [c for c in available_features if c not in id_cols] or available_features

    col_feat1, col_feat2 = st.columns([3, 2])
    with col_feat1:
        selected_features = st.multiselect(
            "Predictor features",
            available_features,
            default=default_features,
        )
        if id_cols:
            st.caption(f"Auto-excluded identifier column(s): {', '.join(f'`{c}`' for c in id_cols)}")

    with col_feat2:
        algorithms = (
            ["Random Forest", "Gradient Boosting", "Decision Tree", "Logistic Regression"]
            if problem_type == "Classification"
            else ["Random Forest", "Gradient Boosting", "Linear Regression", "Ridge Regression"]
        )
        chosen_algo = st.selectbox("Algorithm", algorithms)

    col_split1, col_split2 = st.columns(2)
    with col_split1:
        test_pct = st.slider("Holdout test split (%)", min_value=10, max_value=40, value=20, step=5)
    with col_split2:
        random_seed = st.number_input("Random seed", min_value=0, max_value=999, value=42)

    has_temporal_col = any(pd.api.types.is_datetime64_any_dtype(df[c]) for c in df.columns) or isinstance(
        df.index, pd.DatetimeIndex
    )
    use_time_series_cv = False
    if has_temporal_col:
        use_time_series_cv = st.checkbox(
            "Use TimeSeriesSplit cross-validation",
            value=False,
            help="Evaluates folds forward in time without shuffling to prevent lookahead leakage.",
        )

    if not selected_features:
        st.warning("Select at least one feature to train the model.")
        st.stop()

    train_clicked = st.button("Train & evaluate", type="primary")

if train_clicked:
    with st.spinner(f"Fitting {chosen_algo} pipeline ({problem_type})..."):
        try:
            results = train_and_evaluate_model(
                df=df,
                target_col=target_column,
                feature_cols=selected_features,
                model_name=chosen_algo,
                problem_type=problem_type,
                test_size=test_pct / 100.0,
                random_state=int(random_seed),
                time_series_cv=use_time_series_cv,
            )
            results["dataset_name"] = selected_file
            is_file_backed = False
            try:
                is_file_backed = resolve_dataset_path(selected_file).is_file()
            except Exception:
                is_file_backed = False
            results["dataset_fingerprint"] = (
                dataset_fingerprint(selected_file) if is_file_backed else dataframe_fingerprint(df)
            )
            results["target_col"] = target_column
            results["feature_cols"] = list(selected_features)
            st.session_state["ml_results"] = results
            try:
                auto_name = f"{chosen_algo}_{target_column}_model".replace(" ", "_").lower()
                auto_path = save_trained_model(results, auto_name)
                st.session_state["last_saved_model_path"] = str(auto_path)
            except Exception as auto_save_err:
                logger.warning("Auto-save model notice: %s", auto_save_err)
            st.success(
                f"Trained **{chosen_algo}** on {results['train_size']:,} rows; "
                f"evaluated on {results['test_size']:,} holdout rows."
            )
        except ValueError as e:
            logger.warning("ML training validation error: %s", e)
            st.error(f"Training could not proceed: {sanitize_error_message(e)}")
        except Exception as e:
            logger.error("ML training unexpected error: %s", e, exc_info=True)
            st.error(f"Training failed: {type(e).__name__}. Check application logs for details.")

raw_results = st.session_state.get("ml_results")
if isinstance(raw_results, dict) and results_match_active(raw_results, selected_file, df=df):
    results = raw_results
    st.markdown("---")
    with st.container(border=True):
        section_card_header(
            "Evaluation Diagnostics",
            f"{results.get('model_name', 'Model')} ({results.get('problem_type', '')}) on {results.get('test_size', 0):,} holdout rows",
        )
        st.markdown(
            f'<div class="ci-trust-row">'
            f'{trust_pill("Fold-Isolated Preprocessing", "ok")}'
            f'{trust_pill("Dummy Baseline Checked", "info")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        if results.get("temporal_warning"):
            st.warning(results["temporal_warning"])

        if results["problem_type"] == "Classification":
            render_classification_evaluation(results)
        else:
            render_regression_evaluation(results, target_column)

st.markdown("---")
render_model_export_section(selected_file, df)
