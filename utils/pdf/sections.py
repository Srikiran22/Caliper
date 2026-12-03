"""Charts and AI insights section builders for PDF reports."""

from __future__ import annotations

from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.platypus import Image, Paragraph, Spacer, Table, TableStyle

from utils.pdf.charts import (
    _render_boxplots,
    _render_correlation_heatmap,
    _render_histograms,
    _safe_chart,
)
from utils.pdf.formatting import _pdf_pkg_attr
from utils.sampling import sample_for_visualization


def append_charts_section(
    story: list[Any],
    df: pd.DataFrame,
    num_df: pd.DataFrame,
    sensitive_cols: set[str],
    styles: dict[str, Any],
) -> bool:
    safe_chart_cols = [c for c in num_df.columns if c not in sensitive_cols]
    if not safe_chart_cols:
        return False

    chart_df, chart_sampled, _ = sample_for_visualization(df[safe_chart_cols], max_rows=25_000, random_state=42)
    if chart_df is None:
        return False
    render_hist = _pdf_pkg_attr("_render_histograms", _render_histograms)
    render_heat = _pdf_pkg_attr("_render_correlation_heatmap", _render_correlation_heatmap)
    render_box = _pdf_pkg_attr("_render_boxplots", _render_boxplots)

    chart_images = _safe_chart(render_hist, chart_df, max_charts=4, default=[])
    heatmap_buffer = _safe_chart(render_heat, chart_df) if len(safe_chart_cols) >= 2 else None
    box_images = _safe_chart(render_box, chart_df, max_charts=4, default=[])

    if not (chart_images or heatmap_buffer or box_images):
        return False

    story.append(Paragraph("9. Distribution & Relationship Charts", styles["heading2"]))
    if chart_sampled:
        story.append(Paragraph(
            f"<i>Note: Charts are rendered using a representative sample of {len(chart_df):,} rows "
            f"(out of {len(df):,} analyzed rows) for performance and visual clarity.</i>",
            styles["note"],
        ))

    def _image_grid(images: list[tuple[str, Any]], image_width: int = 260, image_height: int = 150) -> None:
        grid_rows = []
        current_row: list[Any] = []
        for _, img_buffer in images:
            current_row.append(Image(img_buffer, width=image_width, height=image_height))
            if len(current_row) == 2:
                grid_rows.append(current_row)
                current_row = []
        if current_row:
            current_row.extend([None] * (2 - len(current_row)))
            grid_rows.append(current_row)
        for row_cells in grid_rows:
            cells = [cell if cell is not None else "" for cell in row_cells]
            row_table = Table([cells], colWidths=[270] * len(cells))
            row_table.setStyle(TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(row_table)

    if chart_images:
        story.append(Paragraph("Distributions", styles["body"]))
        _image_grid(chart_images)
    if box_images:
        story.append(Spacer(1, 6))
        story.append(Paragraph("Box Plots (Outlier View)", styles["body"]))
        _image_grid(box_images, image_width=250, image_height=130)
    if heatmap_buffer is not None:
        story.append(Spacer(1, 6))
        story.append(Paragraph("Correlation Heatmap (Top Columns by Variance)", styles["body"]))
        heat_table = Table([[Image(heatmap_buffer, width=330, height=280)]], colWidths=[540])
        heat_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(heat_table)
    story.append(Spacer(1, 10))
    return True


def append_ai_insights_section(
    story: list[Any],
    include_ai_insights: str,
    charts_shown: bool,
    styles: dict[str, Any],
) -> None:
    section_no = "10" if charts_shown else "9"
    story.append(Paragraph(f"{section_no}. AI Executive Insights & Strategy", styles["heading2"]))
    for line in include_ai_insights.split("\n"):
        clean_line = line.strip()
        if not clean_line:
            continue
        stripped = clean_line.lstrip("#").strip()
        bold_match = stripped.startswith("**") and "**" in stripped[2:]
        if clean_line.startswith("#") or bold_match:
            text = stripped.replace("**", "").replace("#", "").strip()
            story.append(Paragraph(escape(text), styles["ai_heading"]))
        elif stripped.startswith(("-", "*")):
            story.append(Paragraph(f"• {escape(stripped[1:].strip())}", styles["body"]))
            story.append(Spacer(1, 2))
        else:
            story.append(Paragraph(escape(stripped.replace("*", "")), styles["body"]))
            story.append(Spacer(1, 3))
