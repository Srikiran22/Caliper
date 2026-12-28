from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import streamlit as st

from workbench.ml import is_likely_id_column
from workbench.ui.charts import (
    create_bar_count_plot,
    create_box_violin_plot,
    create_correlation_heatmap,
    create_histogram_plot,
    create_line_chart,
    create_pie_treemap_plot,
    create_scatter_plot,
    downsample_timeseries,
)
from workbench.ui.session import render_sidebar, select_working_dataset
from workbench.ui.theme import page_header, section_card_header

page_header(
    "Interactive Visual Analytics",
    "Distributions, bivariate relationships, category composition, and correlation heatmaps.",
    badge="VISUAL ANALYTICS",
)

df, selected_file = select_working_dataset("Active dataset")
render_sidebar()

all_cols = df.columns.tolist()
numeric_cols = df.select_dtypes(include="number").columns.tolist()


def rank_categorical_candidates(data: pd.DataFrame, cols: list[str] | Sequence[str]) -> list[str]:
    """Sort candidate columns prioritizing low-to-medium cardinality business dimensions (2 <= nunique <= 30)
    and deprioritizing ID-like or high-cardinality features. String and categorical columns are prioritized
    ahead of numeric binary columns.
    """

    def _score(col: str) -> tuple[int, ...]:
        n = data[col].nunique()
        is_id = is_likely_id_column(data, col)
        if is_id:
            return (4, n)
        is_str = not pd.api.types.is_numeric_dtype(data[col])
        dtype_pref = 0 if is_str else 1
        if 2 <= n <= 30:
            return (0, dtype_pref, n)
        if 31 <= n <= 100:
            return (1, dtype_pref, n)
        return (2, dtype_pref, n)

    return sorted(cols, key=_score)


cat_ranked_cols = rank_categorical_candidates(df, all_cols) if not df.empty else all_cols

tab_dist, tab_rel, tab_cat, tab_corr = st.tabs(
    ["Distributions", "Relational & trends", "Categorical & composition", "Correlation heatmap"]
)

with tab_dist:
    if not numeric_cols:
        st.info("No numeric columns available for distribution plots.")
    else:
        with st.container(border=True):
            section_card_header("Distribution Controls", "Select feature, binning strategy, and group dimension")
            c1, c2, c3 = st.columns(3)
            with c1:
                plot_kind = st.selectbox("Plot type", ["Histogram", "Box Plot", "Violin Plot"])
            with c2:
                target_col = st.selectbox("Feature to inspect", numeric_cols, key="dist_target")
            with c3:
                hue_choice = st.selectbox("Group by (hue)", ["None", *cat_ranked_cols], key="dist_hue")
                hue = None if hue_choice == "None" else hue_choice

            marginal: str | None = None
            points_opt: bool | str = "outliers"
            group_col: str | None = None
            bins = 30
            if plot_kind == "Histogram":
                c_bins, c_marg = st.columns(2)
                with c_bins:
                    bins = st.slider("Number of bins", min_value=5, max_value=100, value=30)
                with c_marg:
                    marginal_choice = st.selectbox("Marginal plot", ["box", "violin", "rug", "none"])
                    marginal = None if marginal_choice == "none" else marginal_choice
            else:
                c_pts, c_grp = st.columns(2)
                with c_pts:
                    points_choice = st.selectbox("Points display", ["outliers", "all", "suspectedoutliers", "none"])
                    points_opt = False if points_choice == "none" else points_choice
                    if points_opt == "all" and len(df) > 10_000:
                        st.info("Displaying outliers only for large dataset (>10,000 rows) to keep browser responsive.")
                        points_opt = "outliers"
                with c_grp:
                    group_choice = st.selectbox(
                        "Categorical axis (optional)", ["None", *cat_ranked_cols], key="box_group"
                    )
                    group_col = None if group_choice == "None" else group_choice

        with st.container(border=True):
            if plot_kind == "Histogram":
                fig = create_histogram_plot(df, x_col=target_col, hue_col=hue, nbins=bins, marginal=marginal)
            else:
                fig = create_box_violin_plot(
                    df,
                    y_col=target_col,
                    x_col=group_col,
                    hue_col=hue,
                    plot_type="Violin" if plot_kind == "Violin Plot" else "Box",
                    points=points_opt,
                )
            st.plotly_chart(fig, width="stretch", theme="streamlit")

with tab_rel:
    if len(numeric_cols) < 2:
        st.info("At least 2 numeric columns are required for relational scatter plots.")
    else:
        with st.container(border=True):
            section_card_header(
                "Relational & Trend Controls", "Select coordinate mapping, color encoding, and trendlines"
            )
            rel_type = st.radio("Chart style", ["Scatter / Bubble Plot", "Line / Trend Plot"], horizontal=True)

            r1, r2, r3, r4 = st.columns(4)
            with r1:
                x_options = numeric_cols if rel_type == "Scatter / Bubble Plot" else all_cols
                x_key = "rel_x_scatter" if rel_type == "Scatter / Bubble Plot" else "rel_x_line"
                x_axis = st.selectbox("X-axis feature", x_options, index=0, key=x_key)
            with r2:
                y_axis = st.selectbox("Y-axis feature", numeric_cols, index=min(1, len(numeric_cols) - 1), key="rel_y")
            with r3:
                color_by = st.selectbox("Color by (hue)", ["None", *cat_ranked_cols], key="rel_color")
                color_by = None if color_by == "None" else color_by
            with r4:
                size_by = None
                if rel_type == "Scatter / Bubble Plot":
                    size_by = st.selectbox("Size by (bubble)", ["None", *numeric_cols], key="rel_size")
                    size_by = None if size_by == "None" else size_by

            if rel_type == "Scatter / Bubble Plot":
                add_trend = st.checkbox("Add OLS Trendline (Linear Regression)", value=False)
                if size_by and (df[size_by].dropna() < 0).any():
                    st.warning(f"`{size_by}` contains negative values and cannot be used for bubble sizes.")
                    size_by = None
            else:
                show_markers = st.checkbox("Show Data Markers", value=True)

        if rel_type == "Scatter / Bubble Plot":
            scatter_df = df
            if len(df) > 25_000:
                st.info(f"Plotting a random sample of 25,000 of {len(df):,} rows.")
                scatter_df = df.sample(n=25_000, random_state=42)
            fig = create_scatter_plot(
                scatter_df, x_col=x_axis, y_col=y_axis, hue_col=color_by, size_col=size_by, add_trendline=add_trend
            )
        else:
            line_df = df
            if len(df) > 25_000:
                st.info(f"Downsampled {len(df):,} rows to 25,000 points (bucket min, max, and endpoints preserved).")
                line_df = downsample_timeseries(df, x_col=x_axis, y_col=y_axis, max_points=25_000, hue_col=color_by)
            fig = create_line_chart(line_df, x_col=x_axis, y_col=y_axis, hue_col=color_by, markers=show_markers)
        with st.container(border=True):
            st.plotly_chart(fig, width="stretch", theme="streamlit")

with tab_cat:
    with st.container(border=True):
        section_card_header(
            "Categorical & Composition Controls",
            "Inspect distribution of discrete categories and part-to-whole proportions",
        )
        cat_type = st.radio("Chart type", ["Bar / Count Chart", "Pie Chart", "Donut Chart", "Treemap"], horizontal=True)

        if cat_type == "Bar / Count Chart":
            agg_options = ["Count"]
            if numeric_cols:
                agg_options.extend(["Sum", "Mean", "Median", "Max", "Min"])

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                cat_x = st.selectbox("Category (x-axis)", cat_ranked_cols, index=0, key="bar_x")
            with b2:
                agg_type = st.selectbox("Aggregation", agg_options, key="bar_agg")
            with b3:
                val_y = None
                if agg_type != "Count":
                    val_y = st.selectbox("Value column (y-axis)", numeric_cols, key="bar_y")
            with b4:
                orient = st.selectbox("Orientation", ["Vertical", "Horizontal"], key="bar_orient")

        else:
            p1, p2 = st.columns(2)
            with p1:
                cat_name = st.selectbox("Category / labels column", cat_ranked_cols, index=0, key="pie_labels")
            with p2:
                val_choice = st.selectbox(
                    "Value column (optional)", ["Count (Frequency)", *numeric_cols], key="pie_vals"
                )
                val_col = None if val_choice == "Count (Frequency)" else val_choice

    with st.container(border=True):
        if cat_type == "Bar / Count Chart":
            fig = create_bar_count_plot(
                df, x_col=cat_x, y_col=val_y, agg_func=agg_type, orientation="v" if orient == "Vertical" else "h"
            )
            st.plotly_chart(fig, width="stretch", theme="streamlit")
        else:
            plot_kind_pie = "Donut" if cat_type == "Donut Chart" else ("Treemap" if cat_type == "Treemap" else "Pie")
            try:
                if not cat_name:
                    raise ValueError("No categorical columns available for this chart.")
                fig = create_pie_treemap_plot(df, names_col=cat_name, values_col=val_col, plot_type=plot_kind_pie)
                st.plotly_chart(fig, width="stretch", theme="streamlit")
            except (ValueError, KeyError) as err:
                st.error(str(err))

with tab_corr:
    if len(numeric_cols) < 2:
        st.info("At least 2 numeric columns are required to generate a correlation heatmap.")
    else:
        with st.container(border=True):
            section_card_header(
                "Correlation Controls", "Compute Pearson pairwise correlation matrix across numerical features"
            )
            c_theme = st.selectbox(
                "Heatmap color palette", ["RdBu_r", "Viridis", "Plasma", "Cividis", "Spectral", "Blues"]
            )
        fig = create_correlation_heatmap(df, colorscale=c_theme)
        if fig:
            with st.container(border=True):
                st.plotly_chart(fig, width="stretch", theme="streamlit")
