"""Matplotlib chart renderers embedded into PDF reports."""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any

import pandas as pd

from workbench.config.logging import get_logger
from workbench.pdf.formatting import select_top_variance_numeric

matplotlib: Any = None
plt: Any = None
try:
    import matplotlib as _mpl

    _mpl.use("Agg")
    import matplotlib.pyplot as _plt

    matplotlib = _mpl
    plt = _plt
except ImportError:
    pass

logger = get_logger("PDF")


def _matplotlib() -> Any:
    return plt


def _figure_to_png_buffer(fig: Any, mpl_plt: Any) -> io.BytesIO:
    """Save a Matplotlib figure to an in-memory PNG buffer and close the figure."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    mpl_plt.close(fig)
    buffer.seek(0)
    return buffer


def _safe_chart(render: Callable[..., Any], *args: Any, default: Any = None, **kwargs: Any) -> Any:
    """Run one chart renderer; a single failure skips that chart without failing the report."""
    try:
        return render(*args, **kwargs)
    except Exception as error:
        logger.warning("report chart skipped (%s): %s", getattr(render, "__name__", "chart"), error)
        return default


def _render_histograms(df: pd.DataFrame, max_charts: int = 4) -> list[tuple[str, io.BytesIO]]:
    mpl_plt = _matplotlib()
    if mpl_plt is None:
        return []

    numeric_cols = df.select_dtypes(include="number").columns[:max_charts]
    images = []
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue
        fig, ax = mpl_plt.subplots(figsize=(4, 2.6), dpi=100)
        ax.hist(series, bins=24, color="#2563EB", edgecolor="white", linewidth=0.4)
        ax.set_title(str(col)[:40], fontsize=9)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        images.append((str(col), _figure_to_png_buffer(fig, mpl_plt)))
    return images


def _render_correlation_heatmap(df: pd.DataFrame) -> io.BytesIO | None:
    mpl_plt = _matplotlib()
    if mpl_plt is None:
        return None

    num_df = df.select_dtypes(include="number")
    if len(num_df.columns) < 2:
        return None
    num_df, _ = select_top_variance_numeric(num_df, 10)
    corr = num_df.corr(numeric_only=True)
    if corr.dropna(how="all").empty:
        return None

    fig, ax = mpl_plt.subplots(figsize=(5.2, 4.4), dpi=100)
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels([str(c)[:18] for c in corr.columns], rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels([str(c)[:18] for c in corr.columns], fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return _figure_to_png_buffer(fig, mpl_plt)


def _render_boxplots(df: pd.DataFrame, max_charts: int = 4) -> list[tuple[str, io.BytesIO]]:
    mpl_plt = _matplotlib()
    if mpl_plt is None:
        return []

    numeric_cols = df.select_dtypes(include="number").columns[:max_charts]
    images = []
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue
        fig, ax = mpl_plt.subplots(figsize=(4, 2.2), dpi=100)
        try:
            ax.boxplot(
                series,
                orientation="horizontal",
                widths=0.55,
                flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "#E11D48"},
            )
        except TypeError:
            ax.boxplot(
                series,
                vert=False,
                widths=0.55,
                flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "#E11D48"},
            )
        ax.set_title(str(col)[:40], fontsize=9)
        ax.tick_params(labelsize=7, left=False, labelleft=False)
        ax.spines[["top", "right"]].set_visible(False)
        images.append((str(col), _figure_to_png_buffer(fig, mpl_plt)))
    return images
