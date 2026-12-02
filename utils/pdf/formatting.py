"""Report template validation, number formatting, table styling, and column quality flags."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.platypus import Table, TableStyle

from utils.pdf.fonts import _resolve_pdf_fonts

USABLE_WIDTH = 540  # letter minus 36pt margins

SECTION_COLORS = {
    "blue": "#2563EB",
    "teal": "#0D9488",
    "purple": "#7C3AED",
    "orange": "#EA580C",
    "rose": "#E11D48",
    "indigo": "#4F46E5",
    "slate": "#475569",
}


def _pdf_pkg_attr(name: str, fallback: Any) -> Any:
    pkg = sys.modules.get("utils.pdf")
    return getattr(pkg, name, fallback) if pkg is not None else fallback


def _fmt(value: Any, decimals: int = 2) -> str:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "-"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def parse_bool(val: Any, default: bool = True) -> bool:
    """Coerce booleans, numbers, and common string flags to a boolean value."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        v = val.strip().lower()
        if v in ("true", "1", "yes", "on"):
            return True
        if v in ("false", "0", "no", "off"):
            return False
    return default


def select_top_variance_numeric(num_df: pd.DataFrame, max_cols: int) -> tuple[pd.DataFrame, bool]:
    """Cap numeric columns by descending variance for bounded correlation reporting."""
    if len(num_df.columns) <= max_cols:
        return num_df, False
    variances = num_df.var().sort_values(ascending=False)
    return num_df[variances.head(max_cols).index], True


def validate_report_template(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a report template configuration dictionary."""
    if not isinstance(config, dict):
        raise ValueError("Report template must be a valid dictionary/JSON object.")

    title = str(config.get("title") or "Caliper Executive Analytics Report").strip()[:200]
    author = str(config.get("author") or "Caliper Platform").strip()[:200]

    return {
        "template_version": 1,
        "title": title or "Caliper Executive Analytics Report",
        "author": author or "Caliper Platform",
        "include_charts": parse_bool(config.get("include_charts"), default=True),
        "include_ai": parse_bool(config.get("include_ai"), default=True),
        "saved_at": config.get("saved_at"),
    }


def _style_table(data: list[list[Any]], header_color: str, col_widths: list[float] | None = None) -> Table:
    resolve_fonts = _pdf_pkg_attr("_resolve_pdf_fonts", _resolve_pdf_fonts)
    font_reg, font_bold = resolve_fonts()
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, 0), font_bold),
        ("FONTNAME", (0, 1), (-1, -1), font_reg),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def _quality_flags_for_column(series: pd.Series) -> list[str]:
    """Return data-quality flags for a single column (dtype-agnostic for pandas >= 3)."""
    flags = []
    if series.isnull().mean() * 100 >= 40:
        flags.append("High missingness")
    n_unique = series.nunique(dropna=True)
    if n_unique <= 1:
        flags.append("Constant")
    if (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)) and (
        n_unique / max(len(series.dropna()), 1) > 0.95 and n_unique > 20
    ):
        flags.append("Possible ID/high-cardinality")
    if (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
        and not series.dropna().empty
    ):
        clean = series.dropna()
        q1, q3 = clean.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            outlier_pct = (((clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)).mean()) * 100
            if outlier_pct >= 10:
                flags.append("Heavy outliers")
    return flags
