"""PDF audit report generation package for Caliper."""

from __future__ import annotations

from utils.pdf.builder import generate_pdf_report
from utils.pdf.charts import (
    _matplotlib,
    _render_boxplots,
    _render_correlation_heatmap,
    _render_histograms,
    _safe_chart,
)
from utils.pdf.fonts import _resolve_pdf_fonts
from utils.pdf.formatting import (
    SECTION_COLORS,
    USABLE_WIDTH,
    _fmt,
    _quality_flags_for_column,
    _style_table,
    parse_bool,
    select_top_variance_numeric,
    validate_report_template,
)

__all__ = [
    "SECTION_COLORS",
    "USABLE_WIDTH",
    "_fmt",
    "_matplotlib",
    "_quality_flags_for_column",
    "_render_boxplots",
    "_render_correlation_heatmap",
    "_render_histograms",
    "_resolve_pdf_fonts",
    "_safe_chart",
    "_style_table",
    "generate_pdf_report",
    "parse_bool",
    "select_top_variance_numeric",
    "validate_report_template",
]
