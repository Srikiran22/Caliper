import tomllib
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from workbench.config import (
    DATASETS_DIR,
    atomic_write,
    list_ready_datasets,
)
from workbench.config.limits import ResourcePolicy
from workbench.config.logging import bind_run_context, get_logger, log_event
from workbench.security import list_saved_models
from workbench.ui.session import init_session_state, invalidate_dataset_cache, render_sidebar, set_active_dataset
from workbench.ui.theme import apply_theme, brand_logo_svg, metric_card, section_card_header

logger = get_logger("App")


def _get_version() -> str:
    """Resolve package version from distribution metadata or pyproject.toml."""
    try:
        return metadata.version("caliper")
    except metadata.PackageNotFoundError:
        pyproject_path = Path(__file__).resolve().parent / "pyproject.toml"
        if pyproject_path.is_file():
            with open(pyproject_path, "rb") as fp:
                data = tomllib.load(fp)
                version = data.get("project", {}).get("version")
                if version:
                    return str(version)
        raise RuntimeError("Could not resolve package version from distribution metadata or pyproject.toml") from None


app_version = _get_version()

st.set_page_config(
    page_title="Caliper",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
st.logo(brand_logo_svg(), size="large")
init_session_state()
if "_caliper_run_id" not in st.session_state:
    st.session_state["_caliper_run_id"] = bind_run_context("streamlit_ui")
    log_event(logger, "INFO", "ui_session_started", app_version=app_version)
else:
    bind_run_context("streamlit_ui", st.session_state["_caliper_run_id"])


def _generate_synthetic_benchmarks() -> None:
    """Generate deterministic domain datasets for baseline modeling and drift inspection."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. SaaS Churn Pair (Q1 baseline & Q2 drifted)
    n_saas = 600
    plan_tier_q1 = rng.choice(["Starter", "Pro", "Enterprise"], size=n_saas, p=[0.5, 0.35, 0.15])
    spend_q1 = np.round(rng.normal(120.0, 35.0, size=n_saas).clip(20.0, 500.0), 2)
    tickets_q1 = rng.poisson(2.0, size=n_saas)
    usage_q1 = np.round(rng.normal(45.0, 15.0, size=n_saas).clip(1.0, 160.0), 1)
    logit_q1 = -1.0 + 1.2 * tickets_q1 - 0.08 * usage_q1
    prob_q1 = 1 / (1 + np.exp(-logit_q1))
    churned_q1 = (prob_q1 > 0.5).astype(int)

    q1_df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:04d}" for i in range(1, n_saas + 1)],
            "plan_tier": plan_tier_q1,
            "monthly_spend_usd": spend_q1,
            "support_tickets": tickets_q1,
            "usage_hours": usage_q1,
            "churned": churned_q1,
        }
    )
    q1_df.loc[rng.choice(n_saas, 18, replace=False), "usage_hours"] = np.nan
    q1_df = pd.concat([q1_df, q1_df.iloc[:5]], ignore_index=True)

    plan_tier_q2 = rng.choice(["Starter", "Pro", "Enterprise"], size=n_saas, p=[0.25, 0.45, 0.30])
    spend_q2 = np.round(rng.normal(165.0, 50.0, size=n_saas).clip(20.0, 600.0), 2)
    tickets_q2 = rng.poisson(3.2, size=n_saas)
    usage_q2 = np.round(rng.normal(38.0, 18.0, size=n_saas).clip(1.0, 160.0), 1)
    logit_q2 = -0.5 + 1.1 * tickets_q2 - 0.07 * usage_q2
    prob_q2 = 1 / (1 + np.exp(-logit_q2))
    churned_q2 = (prob_q2 > 0.5).astype(int)

    q2_df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:04d}" for i in range(1001, 1001 + n_saas)],
            "plan_tier": plan_tier_q2,
            "monthly_spend_usd": spend_q2,
            "support_tickets": tickets_q2,
            "usage_hours": usage_q2,
            "churned": churned_q2,
        }
    )

    # 2. Housing Market Benchmark (Regression)
    n_house = 500
    sqft = rng.normal(1850, 450, n_house).clip(600, 4500)
    beds = rng.choice([1, 2, 3, 4, 5], size=n_house, p=[0.1, 0.25, 0.4, 0.2, 0.05])
    baths = np.round(beds * 0.75 + rng.normal(0, 0.3, n_house)).clip(1, 4)
    age = rng.integers(1, 55, size=n_house)
    price = np.round(
        85000 + (sqft * 195) + (beds * 18000) + (baths * 24000) - (age * 1200) + rng.normal(0, 28000, n_house),
        -2,
    )
    house_df = pd.DataFrame(
        {
            "property_id": [f"PROP-{i:04d}" for i in range(1, n_house + 1)],
            "square_feet": np.round(sqft, 0),
            "bedrooms": beds,
            "bathrooms": baths,
            "property_age_years": age,
            "neighborhood_grade": rng.choice(["A", "B", "C", "D"], size=n_house, p=[0.2, 0.45, 0.25, 0.1]),
            "sale_price_usd": price,
        }
    )

    datasets = [
        ("saas_customers_q1.csv", q1_df),
        ("saas_customers_q2_drifted.csv", q2_df),
        ("housing_market_prices.csv", house_df),
    ]
    for fname, frame in datasets:
        dest = DATASETS_DIR / fname
        atomic_write(dest, frame.to_csv(index=False), mode="w", encoding="utf-8")
        invalidate_dataset_cache(fname)

    set_active_dataset(q1_df, "saas_customers_q1.csv")


def render_home() -> None:
    render_sidebar()
    if st.session_state.pop("sample_loaded_notification", False):
        st.success(
            "Sample datasets written to `Datasets/`: `saas_customers_q1.csv`, "
            "`saas_customers_q2_drifted.csv`, `housing_market_prices.csv`."
        )

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; margin-bottom: 0.25rem;">
              <h1 style="margin: 0; font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em;">
                Caliper <span style="color: var(--ci-accent); font-weight: 600;">Tabular ML</span>
              </h1>
              <span class="ci-pill ci-pill-info" style="font-family: ui-monospace, SFMono-Regular, Menlo, monospace;">v{app_version}</span>
            </div>
            <p style="margin: 0.2rem 0 0 0; color: var(--ci-text-2); font-size: 0.92rem; line-height: 1.5; max-width: 72ch;">
              Local tabular ML app with bounded ingestion, fold-isolated scikit-learn pipelines,
              statistical drift checks, and HMAC-verified model artifacts.
            </p>
            """,
            unsafe_allow_html=True,
        )

    max_mem_mb = ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES // (1024 * 1024)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Validation", "5-Fold CV", subtext="Pipeline-isolated + OOF threshold")
    with m2:
        metric_card("Drift Control", "KS + BH-FDR", subtext="Q = 0.05 numeric; TVD >= 0.20 cat")
    with m3:
        metric_card("Artifact Gate", "HMAC-SHA256", subtext="Verified prior to joblib.load")
    with m4:
        metric_card(
            "Memory Ceiling",
            f"{max_mem_mb} MB",
            subtext=f"Max {ResourcePolicy.MAX_INGESTION_ROWS:,} rows / {ResourcePolicy.MAX_INGESTION_COLUMNS} cols",
        )

    left, right = st.columns([1.15, 1])
    with left, st.container(border=True):
        section_card_header(
            "Quick-Start Benchmarks",
            "Generate deterministic datasets to inspect drift detection, threshold tuning, and signed model export.",
        )
        if st.button(
            "Load sample datasets (SaaS Churn, Drift & Housing)",
            type="primary",
            width="stretch",
            help="Write deterministic benchmark CSVs into Datasets/. Overwrites existing sample CSVs with the same names; other files are preserved.",
        ):
            _generate_synthetic_benchmarks()
            st.session_state["sample_loaded_notification"] = True
            st.rerun()

        st.markdown(
            """
            - `saas_customers_q1.csv`: 605 rows, binary churn target, missing values and duplicates
            - `saas_customers_q2_drifted.csv`: 600 rows with shifted spend, tickets, and plan tier mix
            - `housing_market_prices.csv`: 500 rows for continuous price regression
            """
        )

        st.markdown('<div class="ci-side-label" style="margin-top: 0.5rem;">Quick Links</div>', unsafe_allow_html=True)
        nav_c1, nav_c2 = st.columns(2)
        with nav_c1:
            st.page_link("pages/upload.py", label="Data Upload", icon=":material/folder_open:")
            st.page_link("pages/compare.py", label="Dataset Comparison", icon=":material/compare_arrows:")
        with nav_c2:
            st.page_link("pages/ml.py", label="Model Training", icon=":material/precision_manufacturing:")
            st.page_link("pages/predict.py", label="Batch Prediction", icon=":material/batch_prediction:")

    with right, st.container(border=True):
        section_card_header(
            "Local Workspace Inventory",
            "Files in Datasets/ and model artifacts in Models/.",
        )
        ready_files = list_ready_datasets()
        saved_models = list_saved_models(include_trust_status=True)

        inv1, inv2 = st.columns(2)
        with inv1:
            st.metric("Ready Datasets", len(ready_files))
        with inv2:
            trusted_count = sum(1 for _, status in saved_models if status == "Trusted")
            st.metric("Signed Models", f"{trusted_count}/{len(saved_models)}")

        if ready_files:
            ds_rows = []
            for fname in ready_files[:6]:
                fpath = DATASETS_DIR / fname
                size_kb = fpath.stat().st_size / 1024 if fpath.is_file() else 0.0
                ds_rows.append({"Dataset": fname, "Size": f"{size_kb:.1f} KB"})
            st.dataframe(pd.DataFrame(ds_rows), width="stretch", hide_index=True)
        else:
            st.info("No tabular datasets in `Datasets/`. Load sample datasets on the left or open **Data Upload**.")

        if saved_models:
            mdl_rows = [{"Artifact": name, "HMAC Status": status} for name, status in saved_models[:6]]
            st.dataframe(pd.DataFrame(mdl_rows), width="stretch", hide_index=True)
        else:
            st.caption("No saved model artifacts in `Models/`. Train a model in **Model Training** to export one.")


pg = st.navigation(
    {
        "Overview": [
            st.Page(render_home, title="Home", icon=":material/home:", default=True),
            st.Page("pages/dashboard.py", title="Data Overview", icon=":material/speed:"),
        ],
        "Data Management": [
            st.Page("pages/upload.py", title="Data Upload", icon=":material/folder_open:"),
            st.Page("pages/cleaning.py", title="Data Cleaning", icon=":material/healing:"),
            st.Page("pages/feature_engineering.py", title="Feature Engineering", icon=":material/tune:"),
        ],
        "Exploratory Analysis": [
            st.Page("pages/eda.py", title="Statistical Diagnostics", icon=":material/analytics:"),
            st.Page("pages/visualization.py", title="Visualizations", icon=":material/bar_chart:"),
            st.Page("pages/compare.py", title="Dataset Comparison", icon=":material/compare_arrows:"),
        ],
        "Machine Learning": [
            st.Page("pages/ml.py", title="Model Training", icon=":material/precision_manufacturing:"),
            st.Page("pages/predict.py", title="Batch Prediction", icon=":material/batch_prediction:"),
        ],
        "Audit & Reports": [
            st.Page("pages/audit.py", title="Split Audit & Optimism Gap", icon=":material/fact_check:"),
            st.Page("pages/release.py", title="Release Bundle Gate", icon=":material/verified_user:"),
            st.Page("pages/report.py", title="PDF Report", icon=":material/description:"),
        ],
    },
    expanded=True,
)
pg.run()
