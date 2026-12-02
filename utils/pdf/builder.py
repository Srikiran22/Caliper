"""PDF report assembly orchestrator."""

from __future__ import annotations

import datetime
import io
import sys
from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

from utils.logsys import get_logger, timed_operation
from utils.pdf.fonts import _resolve_pdf_fonts
from utils.pdf.sections import append_ai_insights_section, append_charts_section
from utils.pdf.tables import (
    append_categorical_and_correlation_sections,
    append_column_structure_section,
    append_numeric_sections,
    append_quality_and_sample_sections,
    append_summary_section,
)
from utils.privacy import detect_sensitive_columns
from utils.sampling import sample_for_analysis

logger = get_logger("PDF")


def _build_styles(font_reg: str, font_bold: str) -> dict[str, Any]:
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle", parent=styles["Heading1"],
            fontName=font_bold, fontSize=22, leading=26,
            textColor=colors.HexColor("#1E3A8A"), spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle", parent=styles["Normal"],
            fontName=font_reg, fontSize=10,
            textColor=colors.HexColor("#6B7280"), spaceAfter=14,
        ),
        "heading2": ParagraphStyle(
            "SectionHeading", parent=styles["Heading2"],
            fontName=font_bold, fontSize=13, leading=17,
            textColor=colors.HexColor("#1E40AF"), spaceBefore=14, spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "Body", parent=styles["Normal"],
            fontName=font_reg, fontSize=9, leading=13,
            textColor=colors.HexColor("#1F2937"),
        ),
        "ai_heading": ParagraphStyle(
            "AIHeading", parent=styles["Heading3"],
            fontName=font_bold, fontSize=11, leading=15,
            textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=4,
        ),
        "cell": ParagraphStyle(
            "Cell", parent=styles["Normal"],
            fontName=font_reg, fontSize=7.5, leading=9.5,
            textColor=colors.HexColor("#1F2937"),
        ),
        "note": ParagraphStyle(
            "Note", parent=styles["Normal"],
            fontName=font_reg, fontSize=8, leading=11,
            textColor=colors.HexColor("#6B7280"), spaceBefore=4,
        ),
    }


def generate_pdf_report(
    df: pd.DataFrame,
    dataset_name: str,
    report_title: str = "Executive Data Analytics Report",
    author_name: str = "Caliper",
    include_ai_insights: str | None = None,
    include_charts: bool = True,
    source_rows: int | None = None,
    analyzed_rows: int | None = None,
    excluded_columns: list[str] | None = None,
) -> bytes:
    """Build a multi-section executive PDF audit report and return raw PDF bytes."""
    with timed_operation(
        logger,
        "pdf_report_build",
        dataset_name=dataset_name,
        include_charts=include_charts,
        input_rows=len(df),
    ) as op_fields:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=48,
            title=str(report_title),
            author=str(author_name),
        )

        pkg = sys.modules.get("utils.pdf")
        resolve_fonts = getattr(pkg, "_resolve_pdf_fonts", _resolve_pdf_fonts) if pkg is not None else _resolve_pdf_fonts
        font_reg, font_bold = resolve_fonts()
        styles = _build_styles(font_reg, font_bold)

        def footer(canvas: Any, doc_ref: Any) -> None:
            canvas.saveState()
            canvas.setFont(font_reg, 8)
            canvas.setFillColor(colors.HexColor("#9CA3AF"))
            canvas.drawString(36, 24, f"{dataset_name} | {report_title}"[:110])
            canvas.drawRightString(576, 24, f"Page {doc_ref.page}")
            canvas.setStrokeColor(colors.HexColor("#E5E7EB"))
            canvas.line(36, 34, 576, 34)
            canvas.restoreState()

        now_str = datetime.datetime.now().strftime("%B %d, %Y - %H:%M:%S")
        story: list[Any] = [
            Paragraph(escape(str(report_title)), styles["title"]),
            Paragraph(
                f"<b>Dataset:</b> {escape(str(dataset_name))} | "
                f"<b>Generated:</b> {now_str} | "
                f"<b>Prepared by:</b> {escape(str(author_name))}",
                styles["subtitle"],
            ),
        ]

        total_input_rows = len(df)
        if source_rows is None:
            source_rows = total_input_rows
        df, is_sampled, _ = sample_for_analysis(df, max_rows=50_000, random_state=42)
        if is_sampled:
            analyzed_rows = len(df)
            if source_rows is None or source_rows < total_input_rows:
                source_rows = total_input_rows
        elif analyzed_rows is None:
            analyzed_rows = len(df)

        num_df = df.select_dtypes(include="number")
        cat_df = df.select_dtypes(exclude="number")
        sensitive_cols = set(detect_sensitive_columns(df).keys())
        if excluded_columns:
            sensitive_cols.update(c for c in excluded_columns if c in df.columns)

        append_summary_section(story, df, num_df, cat_df, source_rows, analyzed_rows, styles)
        append_column_structure_section(story, df, styles)
        append_numeric_sections(story, df, num_df, sensitive_cols, styles)
        append_categorical_and_correlation_sections(story, df, num_df, cat_df, sensitive_cols, styles)
        append_quality_and_sample_sections(story, df, sensitive_cols, is_sampled, source_rows, analyzed_rows, styles)

        charts_shown = False
        if include_charts:
            charts_shown = append_charts_section(story, df, num_df, sensitive_cols, styles)

        if include_ai_insights:
            append_ai_insights_section(story, include_ai_insights, charts_shown, styles)

        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        buffer.seek(0)
        payload = buffer.getvalue()
        op_fields["analyzed_rows"] = analyzed_rows
        op_fields["pdf_bytes"] = len(payload)
        return payload
