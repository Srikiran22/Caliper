"""Tabular statistics and data-quality section builders for PDF reports."""

from __future__ import annotations

from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

from workbench.data.quality import quality_metrics
from workbench.pdf.fonts import _resolve_pdf_fonts
from workbench.pdf.formatting import (
    SECTION_COLORS,
    USABLE_WIDTH,
    _fmt,
    _quality_flags_for_column,
    _style_table,
    select_top_variance_numeric,
)


def append_summary_section(
    story: list[Any],
    df: pd.DataFrame,
    num_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    source_rows: int | None,
    analyzed_rows: int | None,
    styles: dict[str, Any],
) -> None:
    rows, cols = df.shape
    quality = quality_metrics(df)
    dup_count = quality["duplicate_rows"]
    missing_count = quality["missing_cells"]
    quality_index = quality["index"]
    memory_mb = df.memory_usage(deep=True).sum() / (1024**2)

    story.append(Paragraph("1. High-Level Dataset Summary", styles["heading2"]))
    if source_rows is not None and analyzed_rows is not None and source_rows != analyzed_rows:
        summary_data = [
            ["Source Records (Total)", f"{source_rows:,}", "Records Analyzed (Sample)", f"{analyzed_rows:,}"],
            ["Total Features (Cols)", f"{cols}", "Data Hygiene Index", f"{quality_index:.1f} / 100"],
            ["Duplicate Rows (Sample)", f"{dup_count:,}", "Missing Cells (Sample)", f"{missing_count:,}"],
            ["Numeric Columns", f"{len(num_df.columns)}", "Categorical Columns", f"{len(cat_df.columns)}"],
        ]
    else:
        summary_data = [
            ["Total Records (Rows)", f"{rows:,}", "Total Features (Cols)", f"{cols}"],
            ["Duplicate Rows", f"{dup_count:,}", "Total Missing Cells", f"{missing_count:,}"],
            ["Numeric Columns", f"{len(num_df.columns)}", "Categorical Columns", f"{len(cat_df.columns)}"],
            ["Memory Footprint", f"{memory_mb:.2f} MB", "Data Hygiene Index", f"{quality_index:.1f} / 100"],
        ]
    _, font_bold = _resolve_pdf_fonts()
    summary_table = Table(summary_data, colWidths=[150, 120, 150, 120])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F4F6")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#111827")),
                ("FONTNAME", (0, 0), (-1, -1), font_bold),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_table)
    story.append(Paragraph("Quality Index blends column completeness and row uniqueness equally.", styles["note"]))
    story.append(Spacer(1, 10))


def append_column_structure_section(story: list[Any], df: pd.DataFrame, styles: dict[str, Any]) -> None:
    rows = len(df)
    story.append(Paragraph("2. Column Structure & Missing Value Breakdown", styles["heading2"]))
    col_table_data = [["#", "Column Name", "Data Type", "Non-Null", "Missing", "Missing %", "Unique"]]
    for position, col in enumerate(df.columns, start=1):
        m_cnt = int(df[col].isnull().sum())
        m_pct = m_cnt / max(rows, 1) * 100
        col_table_data.append(
            [
                str(position),
                Paragraph(escape(str(col)), styles["cell"]),
                escape(str(df[col].dtype)),
                f"{int(df[col].notnull().sum()):,}",
                f"{m_cnt:,}",
                f"{m_pct:.1f}%",
                f"{int(df[col].nunique(dropna=True)):,}",
            ]
        )
    story.append(_style_table(col_table_data, SECTION_COLORS["blue"], col_widths=[22, 168, 70, 70, 60, 65, 85]))
    story.append(Spacer(1, 12))


def append_numeric_sections(
    story: list[Any],
    df: pd.DataFrame,
    num_df: pd.DataFrame,
    sensitive_cols: set[str],
    styles: dict[str, Any],
) -> None:
    if num_df.empty:
        return

    display_num_cols = list(num_df.columns[:100])
    num_capped_note = f" (First 100 of {len(num_df.columns)} Columns)" if len(num_df.columns) > 100 else ""
    story.append(Paragraph(f"3. Numerical Descriptive Statistics{num_capped_note}", styles["heading2"]))
    stats_table_data = [
        [
            "Feature",
            "Count",
            "Mean",
            "Std Dev",
            "Min",
            "Q1 (25%)",
            "Median",
            "Q3 (75%)",
            "Max",
            "Skew",
            "Kurtosis",
        ]
    ]
    for col in display_num_cols:
        s = pd.to_numeric(df[col], errors="coerce").replace([float("inf"), float("-inf")], float("nan")).dropna()
        if s.empty:
            continue
        if col in sensitive_cols:
            stats_table_data.append(
                [
                    Paragraph(escape(str(col)), styles["cell"]),
                    _fmt(s.count(), 0),
                    "[REDACTED]",
                    "[REDACTED]",
                    "[REDACTED]",
                    "[REDACTED]",
                    "[REDACTED]",
                    "[REDACTED]",
                    "[REDACTED]",
                    "-",
                    "-",
                ]
            )
        else:
            stats_table_data.append(
                [
                    Paragraph(escape(str(col)), styles["cell"]),
                    _fmt(s.count(), 0),
                    _fmt(s.mean()),
                    _fmt(s.std()),
                    _fmt(s.min()),
                    _fmt(s.quantile(0.25)),
                    _fmt(s.median()),
                    _fmt(s.quantile(0.75)),
                    _fmt(s.max()),
                    _fmt(s.skew()),
                    _fmt(s.kurtosis()),
                ]
            )
    story.append(
        _style_table(
            stats_table_data,
            SECTION_COLORS["teal"],
            col_widths=[90, 40, 48, 48, 46, 46, 46, 46, 46, 36, 48],
        )
    )
    story.append(Spacer(1, 12))

    story.append(Paragraph(f"4. Outlier Analysis (Tukey IQR Method){num_capped_note}", styles["heading2"]))
    outlier_data = [["Column", "Q1 (25%)", "Q3 (75%)", "IQR", "Lower Bound", "Upper Bound", "Outliers", "Outlier %"]]
    for col in display_num_cols:
        s = pd.to_numeric(df[col], errors="coerce").replace([float("inf"), float("-inf")], float("nan")).dropna()
        if s.empty:
            continue
        if col in sensitive_cols:
            outlier_data.append(
                [
                    Paragraph(escape(str(col)), styles["cell"]),
                    "[REDACTED]",
                    "[REDACTED]",
                    "[REDACTED]",
                    "[REDACTED]",
                    "[REDACTED]",
                    "-",
                    "-",
                ]
            )
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lb = q1 - 1.5 * iqr
        ub = q3 + 1.5 * iqr
        o_cnt = int(((s < lb) | (s > ub)).sum()) if iqr > 0 else 0
        pct = o_cnt / len(s) * 100
        outlier_data.append(
            [
                Paragraph(escape(str(col)), styles["cell"]),
                _fmt(q1),
                _fmt(q3),
                _fmt(iqr),
                _fmt(lb),
                _fmt(ub),
                f"{o_cnt:,}",
                f"{pct:.1f}%",
            ]
        )
    story.append(_style_table(outlier_data, SECTION_COLORS["purple"], col_widths=[130, 55, 55, 55, 62, 62, 58, 63]))
    story.append(Spacer(1, 12))


def append_categorical_and_correlation_sections(
    story: list[Any],
    df: pd.DataFrame,
    num_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    sensitive_cols: set[str],
    styles: dict[str, Any],
) -> None:
    if not cat_df.empty:
        display_cat_cols = list(cat_df.columns[:100])
        cat_capped_note = f" (First 100 of {len(cat_df.columns)} Columns)" if len(cat_df.columns) > 100 else ""
        story.append(Paragraph(f"5. Categorical Column Analysis{cat_capped_note}", styles["heading2"]))
        cat_data = [["Column", "Unique", "Top Value", "Top Frequency", "Top Share", "Missing"]]
        for col in display_cat_cols:
            s = df[col].dropna()
            unique_n = int(s.nunique())
            if s.empty:
                top_value, top_freq, top_share = "-", 0, 0.0
            else:
                top_value = "[REDACTED SENSITIVE]" if col in sensitive_cols else str(s.mode().iloc[0])[:38]
                top_freq = int(s.value_counts().iloc[0])
                top_share = top_freq / len(s) * 100
            cat_data.append(
                [
                    Paragraph(escape(str(col)), styles["cell"]),
                    f"{unique_n:,}",
                    Paragraph(escape(top_value), styles["cell"]),
                    f"{top_freq:,}",
                    f"{top_share:.1f}%",
                    f"{int(df[col].isnull().sum()):,}",
                ]
            )
        story.append(_style_table(cat_data, SECTION_COLORS["orange"], col_widths=[140, 60, 160, 75, 60, 45]))
        story.append(Spacer(1, 12))

    safe_corr_cols = [c for c in num_df.columns if c not in sensitive_cols]
    if len(safe_corr_cols) < 2:
        return

    corr_num_df, was_capped = select_top_variance_numeric(num_df[safe_corr_cols], 50)
    capped_note = " (Top 50 non-sensitive columns by variance)" if was_capped else ""
    corr_matrix = corr_num_df.corr(numeric_only=True)
    pairs = []
    columns = list(corr_matrix.columns)
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            r = corr_matrix.iloc[i, j]
            if pd.notna(r) and abs(r) >= 0.3:
                pairs.append((columns[i], columns[j], float(r)))
    pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    if not pairs:
        return

    story.append(Paragraph(f"6. Correlation Insights (|r| >= 0.30){capped_note}", styles["heading2"]))
    corr_data = [["Feature A", "Feature B", "Pearson r", "Strength", "Direction"]]
    for name_a, name_b, r in pairs[:12]:
        strength = "Strong" if abs(r) >= 0.7 else ("Moderate" if abs(r) >= 0.4 else "Weak")
        direction = "Positive" if r > 0 else "Negative"
        corr_data.append(
            [
                Paragraph(escape(str(name_a)), styles["cell"]),
                Paragraph(escape(str(name_b)), styles["cell"]),
                f"{r:+.3f}",
                strength,
                direction,
            ]
        )
    story.append(_style_table(corr_data, SECTION_COLORS["rose"], col_widths=[165, 165, 70, 70, 70]))
    story.append(Spacer(1, 12))


def append_quality_and_sample_sections(
    story: list[Any],
    df: pd.DataFrame,
    sensitive_cols: set[str],
    is_sampled: bool,
    source_rows: int | None,
    analyzed_rows: int | None,
    styles: dict[str, Any],
) -> None:
    cols = df.shape[1]
    display_quality_cols = list(df.columns[:100])
    qual_capped_note = f" (First 100 of {len(df.columns)} Columns)" if len(df.columns) > 100 else ""
    story.append(Paragraph(f"7. Data Quality Assessment{qual_capped_note}", styles["heading2"]))
    quality_data = [["Column", "Completeness %", "Uniqueness %", "Flags"]]
    flags_by_column = {}
    for col in display_quality_cols:
        s = df[col]
        flags = _quality_flags_for_column(s)
        col_missing_pct = s.isnull().mean() * 100
        flags_by_column[col] = ", ".join(flags) if flags else "OK"
        completeness_col = 100 - col_missing_pct
        uniqueness_col = s.nunique(dropna=True) / max(len(s.dropna()), 1) * 100
        quality_data.append(
            [
                Paragraph(escape(str(col)), styles["cell"]),
                f"{completeness_col:.1f}%",
                f"{uniqueness_col:.1f}%",
                Paragraph(escape(flags_by_column[col]), styles["cell"]),
            ]
        )
    story.append(_style_table(quality_data, SECTION_COLORS["indigo"], col_widths=[150, 90, 90, 210]))
    flagged = [c for c, f in flags_by_column.items() if f != "OK"]
    if flagged:
        story.append(
            Paragraph(
                f"Columns needing review: {escape(', '.join(str(c) for c in flagged[:15]))}"
                + (" ..." if len(flagged) > 15 else ""),
                styles["note"],
            )
        )
    story.append(Spacer(1, 12))

    if cols == 0:
        story.append(Paragraph("8. Sample Records", styles["heading2"]))
        story.append(Paragraph("The dataset has no columns, so no sample records can be shown.", styles["note"]))
        story.append(Spacer(1, 12))
        return

    is_subset = is_sampled or (source_rows is not None and analyzed_rows is not None and source_rows != analyzed_rows)
    sample_title = "8. Sample Records (First 8 Rows of Sample)" if is_subset else "8. Sample Records (First 8 Rows)"
    story.append(Paragraph(sample_title, styles["heading2"]))
    sample_cols = list(df.columns[:8])
    sample_data = [[escape(str(c)) for c in sample_cols]]
    for _, row in df[sample_cols].head(8).iterrows():
        row_cells = []
        for c in sample_cols:
            v = row[c]
            if c in sensitive_cols and pd.notna(v):
                row_cells.append(Paragraph("●●●●●●", styles["cell"]))
            else:
                row_cells.append(Paragraph(escape(str(v)[:28] if pd.notna(v) else "-"), styles["cell"]))
        sample_data.append(row_cells)
    sample_width = USABLE_WIDTH / len(sample_cols)
    story.append(_style_table(sample_data, SECTION_COLORS["slate"], col_widths=[sample_width] * len(sample_cols)))
    if cols > len(sample_cols):
        story.append(Paragraph(f"Showing first {len(sample_cols)} of {cols} columns.", styles["note"]))
    story.append(Spacer(1, 12))
