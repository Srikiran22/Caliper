from __future__ import annotations

import datetime
import json
import os

import pandas as pd
import streamlit as st

from workbench.config import (
    REPORT_TEMPLATES_DIR,
    REPORTS_DIR,
    atomic_write,
    get_unique_filename,
    list_ready_datasets,
    resolve_dataset_path,
)
from workbench.data import get_dataset_row_count
from workbench.security import safe_stem
from workbench.security.privacy import detect_sensitive_columns
from workbench.ui.session import (
    dataframe_fingerprint,
    dataset_fingerprint,
    load_dataset_cached,
    render_sidebar,
    results_match_active,
    select_working_dataset,
)
from workbench.ui.theme import page_header, section_card_header

page_header(
    "Audit Report",
    "Compile PDF data audit reports with PII column redaction, embedded diagnostics, and saved presets.",
    badge="PDF EXPORT",
)

try:
    from workbench.pdf import generate_pdf_report, parse_bool, validate_report_template
except ImportError:
    render_sidebar()
    st.warning('PDF report generation requires the optional report extra: `pip install "caliper[report]"`.')
    st.stop()

df, selected_file = select_working_dataset("Dataset to report")
render_sidebar()


def _list_templates() -> list[str]:
    if not REPORT_TEMPLATES_DIR.exists():
        return []
    return sorted(p.stem for p in REPORT_TEMPLATES_DIR.glob("*.json"))


saved_templates = _list_templates()

is_file_backed = False
try:
    is_file_backed = resolve_dataset_path(selected_file).is_file()
except Exception:
    is_file_backed = False
source_type = "disk" if is_file_backed else "session"
curr_fp = dataset_fingerprint(selected_file) if is_file_backed else dataframe_fingerprint(df)

col_left, col_right = st.columns([1.1, 0.9])

with col_right, st.container(border=True):
    section_card_header("Template Presets", "Load pre-configured report styling and metadata")
    applied_template = None
    if saved_templates:
        chosen_template = st.selectbox(
            "Load template", ["(none)", *saved_templates], help="Templates store title, author, and chart settings."
        )
        if chosen_template != "(none)":
            try:
                raw_tpl = json.loads((REPORT_TEMPLATES_DIR / f"{chosen_template}.json").read_text(encoding="utf-8"))
                applied_template = validate_report_template(raw_tpl)
            except Exception as e:
                st.error(f"Could not read template: {e}")
    else:
        st.info("No saved templates yet. Configure and save one below.")

with col_left, st.container(border=True):
    section_card_header("Report Configuration", f"Metadata and analytical sections for {selected_file}")
    default_title = str((applied_template or {}).get("title") or "Caliper Data Report")
    default_author = str((applied_template or {}).get("author") or "Caliper")
    default_charts = parse_bool((applied_template or {}).get("include_charts"), default=True)

    rep_title = st.text_input("Report title", value=default_title)
    author = st.text_input("Prepared by", value=default_author)

    include_charts = st.checkbox(
        "Include charts: histograms, box plots, and correlation heatmap",
        value=default_charts,
        help="Embeds Matplotlib distribution and correlation plots in the PDF.",
    )

    sensitive_detected = list(detect_sensitive_columns(df).keys())
    excluded_cols = st.multiselect(
        "Exclude columns from PDF statistics, correlations & charts (PII/confidential)",
        options=list(df.columns),
        default=[c for c in sensitive_detected if c in df.columns],
        help="Omitted from summary tables, correlations, and charts.",
    )


def _build_report(
    dataset_name: str,
    dataframe: pd.DataFrame,
    title: str,
    prepared_by: str,
    with_charts: bool,
    source_rows: int | None = None,
    analyzed_rows: int | None = None,
    excluded_columns: list[str] | None = None,
) -> tuple[str, bytes]:
    pdf_bytes = generate_pdf_report(
        df=dataframe,
        dataset_name=dataset_name,
        report_title=title,
        author_name=prepared_by,
        include_charts=with_charts,
        source_rows=source_rows,
        analyzed_rows=analyzed_rows,
        excluded_columns=excluded_columns,
    )
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name, _ = os.path.splitext(dataset_name)
    target_name = f"Report_{base_name}_{timestamp}.pdf"
    pdf_filename = get_unique_filename(target_name, directory=REPORTS_DIR)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write(REPORTS_DIR / pdf_filename, pdf_bytes, mode="wb")
    return pdf_filename, pdf_bytes


with col_right, st.container(border=True):
    section_card_header("PDF Export", "Compile active dataset report to PDF")
    if st.button("Generate PDF report", type="primary"):
        with st.spinner("Compiling PDF tables, statistics, and metadata..."):
            try:
                total_source = None
                if is_file_backed:
                    try:
                        total_source = get_dataset_row_count(selected_file)
                    except Exception:
                        total_source = None
                pdf_filename, pdf_bytes = _build_report(
                    selected_file,
                    df,
                    rep_title,
                    author,
                    include_charts,
                    source_rows=total_source or df.shape[0],
                    analyzed_rows=df.shape[0],
                    excluded_columns=excluded_cols,
                )
                st.session_state["last_pdf_report"] = {
                    "dataset_name": selected_file,
                    "source_type": source_type,
                    "dataset_fingerprint": curr_fp,
                    "filename": pdf_filename,
                    "bytes": pdf_bytes,
                }
                st.success("PDF report generated.")
                st.code(f"Reports/{pdf_filename}", language=None)
            except Exception as e:
                st.error(f"PDF generation failed: {e!s}")

    pdf_result = st.session_state.get("last_pdf_report")
    if pdf_result and results_match_active(
        pdf_result,
        selected_file,
        df=df,
    ):
        st.download_button(
            label="Download PDF report",
            data=pdf_result["bytes"],
            file_name=pdf_result["filename"],
            mime="application/pdf",
        )

    st.markdown("---")
    section_card_header("Save Preset", "Save current form values as a new reusable template")
    template_name = st.text_input("Template name", value="")
    overwrite_template = st.checkbox("Overwrite existing template with same name", value=False)
    save_template_clicked = st.button(
        "Save template",
        disabled=not template_name.strip(),
        help="Enter a name above to enable saving.",
    )
    if save_template_clicked:
        try:
            safe_template = safe_stem(template_name, fallback="")
            if not safe_template:
                raise ValueError("Template name must contain letters, numbers, spaces, '-' or '_'.")
            template_file = REPORT_TEMPLATES_DIR / f"{safe_template}.json"
            if template_file.exists() and not overwrite_template:
                raise ValueError(
                    f"Template `{safe_template}` already exists. Check 'Overwrite existing template' to replace it."
                )
            REPORT_TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
            config = {
                "title": str(rep_title).strip() or default_title,
                "author": str(author).strip() or default_author,
                "include_charts": bool(include_charts),
                "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            atomic_write(template_file, json.dumps(config, indent=2), mode="w", encoding="utf-8")
            st.success(f"Template `{safe_template}` saved.")
        except Exception as e:
            st.error(f"Template save failed: {e!s}")

st.markdown("---")
with st.container(border=True):
    section_card_header("Batch Export", "Compile PDF reports across all datasets in Datasets/")
    ready_files = list_ready_datasets()
    st.caption(
        f"Generates a PDF report for each of the {len(ready_files)} tabular datasets in Datasets/ using active configuration."
    )

    max_batch = st.number_input(
        "Row limit per dataset in batch mode",
        min_value=100,
        max_value=500000,
        value=20000,
        step=1000,
        help="Caps rows loaded per dataset to keep batch runs fast.",
    )

    if st.button("Generate reports for all datasets"):
        all_files = list_ready_datasets()
        progress = st.progress(0.0)
        generated, failures = [], []

        for index, file_name in enumerate(all_files):
            try:
                batch_cap = int(max_batch)
                total_source_rows = get_dataset_row_count(file_name)
                batch_df = load_dataset_cached(file_name, max_rows=batch_cap)
                analyzed_rows = len(batch_df)
                if total_source_rows is None:
                    total_source_rows = analyzed_rows

                batch_excluded = [c for c in excluded_cols if c in batch_df.columns]
                batch_sensitive = list(detect_sensitive_columns(batch_df).keys())
                for sc in batch_sensitive:
                    if sc not in batch_excluded:
                        batch_excluded.append(sc)

                filename_out, _ = _build_report(
                    file_name,
                    batch_df,
                    rep_title,
                    author,
                    include_charts,
                    source_rows=total_source_rows,
                    analyzed_rows=analyzed_rows,
                    excluded_columns=batch_excluded,
                )
                generated.append(filename_out)
            except Exception as e:
                failures.append(f"{file_name}: {e!s}")
            progress.progress((index + 1) / max(len(all_files), 1))

        progress.empty()
        if generated:
            st.success(f"Generated {len(generated)} report(s) in `Reports/`.")
            with st.expander("View generated files"):
                st.write("\n".join(f"- `{name}`" for name in generated))
        if failures:
            st.error(f"{len(failures)} dataset(s) failed:")
            with st.expander("View failures"):
                st.write("\n".join(f"- {item}" for item in failures))
        if not generated and not failures:
            st.info("No datasets found to process.")
