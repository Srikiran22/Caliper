"""Caliper UI styling and theme utilities.

Provides geometric brand elements, semantic design tokens, Plotly figure
styling, and sanitized error boundaries without brittle DOM overrides.
"""

from __future__ import annotations

import contextlib
import html
import re

import streamlit as st

from utils.logsys import get_logger

logger = get_logger("theme")

SEMANTIC_TOKENS = {
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "accent_text": "#FFFFFF",
    "primary": "#2563EB",
    "success": "#16A34A",
    "warning": "#D97706",
    "danger": "#DC2626",
    "info": "#0284C7",
    "text": "#0F172A",
    "muted": "#64748B",
    "background": "#FFFFFF",
    "surface": "#F8FAFC",
    "border": "#E2E8F0",
}

DARK_SEMANTIC_TOKENS = {
    "accent": "#3B82F6",
    "accent_hover": "#60A5FA",
    "accent_text": "#0B0F19",
    "primary": "#3B82F6",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "info": "#38BDF8",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "background": "#0B0F19",
    "surface": "#111827",
    "border": "#263042",
}

CHART_PALETTE = [
    "#2563EB",  # Primary Blue
    "#10B981",  # Emerald Green
    "#F59E0B",  # Amber Gold
    "#8B5CF6",  # Violet Purple
    "#EC4899",  # Pink
    "#06B6D4",  # Cyan
    "#F97316",  # Orange
    "#64748B",  # Slate
]


def sanitize_error_message(raw_msg: object) -> str:
    """Redact internal file system paths (Windows and Unix-style) from error messages."""
    sanitized = re.sub(r"[A-Za-z]:[\\/][^:\s]+", "[path redacted]", str(raw_msg))
    sanitized = re.sub(r"/(?:usr|home|etc|var|tmp|app)[^\s]*", "[path redacted]", sanitized)
    if not sanitized.strip():
        sanitized = "An unexpected error occurred."
    return sanitized


@contextlib.contextmanager
def safe_error_boundary(title="An error occurred", handler=None):
    """Context manager to intercept exceptions and display sanitized user-facing alerts."""
    try:
        yield
    except Exception as exc:
        raw_msg = str(exc)
        sanitized = sanitize_error_message(raw_msg)
        display_msg = f"**{title}**: {sanitized}"
        logger.error(f"UI error boundary caught: {raw_msg}", exc_info=True)
        if handler is not None:
            handler(display_msg)
        else:
            with contextlib.suppress(Exception):
                st.error(display_msg)


def get_semantic_tokens(dark: bool = False) -> dict:
    """Return dictionary of semantic color tokens based on active mode."""
    return DARK_SEMANTIC_TOKENS.copy() if dark else SEMANTIC_TOKENS.copy()


def chart_palette() -> list[str]:
    """The categorical palette every figure in the app should share."""
    return list(CHART_PALETTE)


def brand_logo_svg() -> str:
    """Two-tone geometric Caliper wordmark for `st.logo`."""
    dark = is_dark()
    tokens = get_semantic_tokens(dark)
    accent = tokens["accent"]
    text = tokens["text"]
    sub = tokens["muted"]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="210" height="30" viewBox="0 0 210 30">
  <rect y="2" width="26" height="26" rx="6" fill="{accent}"/>
  <path d="M7 8 V22 M7 10 H19 M13 10 V17 M10 15 H16 M19 8 V16" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
  <text x="34" y="20" font-family="'Inter', -apple-system, 'Segoe UI', sans-serif" font-size="15.5"
        font-weight="700" letter-spacing="-0.02em" fill="{text}">Caliper <tspan font-size="9.5" font-weight="600" fill="{sub}" letter-spacing="0.09em">WORKBENCH</tspan></text>
</svg>"""


def trust_pill(label: str, state: str = "neutral") -> str:
    """Render an inline HTML status pill for pipeline, drift, or signature verification."""
    state_cls = {
        "ok": "ci-pill-ok",
        "warn": "ci-pill-warn",
        "bad": "ci-pill-bad",
        "info": "ci-pill-info",
    }.get(state, "")
    cls = f"ci-pill {state_cls}".strip()
    return f'<span class="{cls}">{html.escape(label)}</span>'


def page_header(title: str, subtitle: str, badge: str | None = None):
    """Render a clean Operate-mode page header row with optional surface tag."""
    badge_html = (
        f'<span class="ci-pill ci-pill-info" style="font-family: ui-monospace, SFMono-Regular, Menlo, monospace; '
        f'letter-spacing: 0.05em;">{html.escape(badge)}</span>'
        if badge
        else ""
    )
    st.markdown(
        f"""
        <div style="display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; margin-bottom: 0.25rem;">
          <h1 style="margin: 0; padding: 0; font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2;">{html.escape(title)}</h1>
          {badge_html}
        </div>
        <p style="margin-top: 0.2rem; margin-bottom: 1.15rem; color: var(--ci-text-2); font-size: 0.92rem; line-height: 1.5; max-width: 72ch;">{html.escape(subtitle)}</p>
        """,
        unsafe_allow_html=True,
    )


def section_card_header(title: str, subtitle: str | None = None):
    """Render a compact section header inside bordered containers."""
    if subtitle:
        escaped_sub = html.escape(subtitle)
        formatted_sub = re.sub(
            r"`([^`]+)`",
            r'<code style="font-size:0.8em; padding:1px 5px; border-radius:4px; background:var(--ci-tint); color:var(--ci-text);">\1</code>',
            escaped_sub,
        )
        sub_html = (
            f'<p style="margin: 0.2rem 0 0.75rem 0; color: var(--ci-text-2); font-size: 0.84rem; '
            f'line-height: 1.45; max-width: 72ch;">{formatted_sub}</p>'
        )
    else:
        sub_html = ""
    st.markdown(
        f"""
        <div style="margin-bottom: 0.55rem;">
          <h3 style="margin: 0; font-size: 1.02rem; font-weight: 650; letter-spacing: -0.01em;">{html.escape(title)}</h3>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str | int | float, subtext: str | None = None, badge: str | None = None) -> None:
    """Render a structured KPI card with tabular-numerals alignment."""
    badge_html = (
        f'<span class="ci-pill ci-pill-info" style="font-size: 0.7rem; padding: 1px 6px;">{html.escape(badge)}</span>'
        if badge
        else ""
    )
    sub_html = (
        f'<div style="font-size: 0.78rem; color: var(--ci-muted); margin-top: 0.22rem; line-height: 1.35;">{html.escape(subtext)}</div>'
        if subtext
        else ""
    )
    st.markdown(
        f"""
        <div style="border: 1px solid var(--ci-border); background: var(--ci-surface); border-radius: 8px; padding: 0.85rem 1rem; margin-bottom: 0.5rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; gap: 0.5rem;">
            <span style="font-size: 0.72rem; text-transform: uppercase; font-weight: 650; letter-spacing: 0.05em; color: var(--ci-muted);">{html.escape(label)}</span>
            {badge_html}
          </div>
          <div style="font-size: 1.42rem; font-weight: 700; margin-top: 0.22rem; color: var(--ci-text); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums;">{html.escape(str(value))}</div>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def current_theme_base() -> str:
    """The configured base theme ("light" or "dark")."""
    try:
        return (st.get_option("theme.base") or "dark").lower()
    except Exception:
        return "dark"


def resolved_theme_type() -> str | None:
    """The theme the client is actively rendering, or None when unavailable."""
    try:
        value = getattr(st.context.theme, "type", None)
    except Exception:
        return None
    return value.lower() if isinstance(value, str) and value else None


def is_dark() -> bool:
    """True when rendering in dark mode."""
    resolved = resolved_theme_type()
    if resolved in {"light", "dark"}:
        return resolved == "dark"
    return current_theme_base() == "dark"


def plot_template():
    """Plotly template matching the active theme."""
    return "plotly_dark" if is_dark() else "plotly_white"


def style_plotly_fig(fig):
    """Apply consistent styling across Plotly figures."""
    dark = is_dark()
    tokens = get_semantic_tokens(dark)
    tpl = "plotly_dark" if dark else "plotly_white"
    bg_color = "rgba(0,0,0,0)"
    text_color = tokens["text"]
    grid_color = "rgba(148, 163, 184, 0.14)" if dark else "rgba(100, 116, 139, 0.14)"

    fig.update_layout(
        template=tpl,
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        font={"color": text_color, "family": '"Inter", "Segoe UI", system-ui, sans-serif', "size": 12},
        hoverlabel={
            "bgcolor": tokens["surface"],
            "bordercolor": tokens["border"],
            "font": {"color": text_color, "size": 12},
        },
    )
    with contextlib.suppress(Exception):
        fig.update_xaxes(gridcolor=grid_color, zerolinecolor=grid_color)
        fig.update_yaxes(gridcolor=grid_color, zerolinecolor=grid_color)
    return fig


def apply_theme() -> None:
    """Inject semantic CSS tokens and restrained Operate-mode styling."""
    dark = is_dark()
    tokens = get_semantic_tokens(dark)
    text_2 = "#CBD5E1" if dark else "#334155"
    tint = "rgba(59, 130, 246, 0.12)" if dark else "rgba(37, 99, 235, 0.08)"
    ok_bg = "rgba(34, 197, 94, 0.14)" if dark else "rgba(22, 163, 74, 0.10)"
    ok_bd = "rgba(34, 197, 94, 0.35)" if dark else "rgba(22, 163, 74, 0.30)"
    warn_bg = "rgba(245, 158, 11, 0.14)" if dark else "rgba(217, 119, 6, 0.10)"
    warn_bd = "rgba(245, 158, 11, 0.35)" if dark else "rgba(217, 119, 6, 0.30)"
    bad_bg = "rgba(239, 68, 68, 0.14)" if dark else "rgba(220, 38, 38, 0.10)"
    bad_bd = "rgba(239, 68, 68, 0.35)" if dark else "rgba(220, 38, 38, 0.30)"
    info_bd = "rgba(59, 130, 246, 0.32)" if dark else "rgba(37, 99, 235, 0.28)"

    css = f"""
    <style>
      :root {{
        --ci-accent: {tokens["accent"]};
        --ci-accent-hover: {tokens["accent_hover"]};
        --ci-accent-text: {tokens["accent_text"]};
        --ci-success: {tokens["success"]};
        --ci-warning: {tokens["warning"]};
        --ci-danger: {tokens["danger"]};
        --ci-info: {tokens["info"]};
        --ci-text: {tokens["text"]};
        --ci-text-2: {text_2};
        --ci-muted: {tokens["muted"]};
        --ci-bg: {tokens["background"]};
        --ci-surface: {tokens["surface"]};
        --ci-border: {tokens["border"]};
        --ci-tint: {tint};
        --ci-radius-sm: 6px;
        --ci-radius-md: 8px;
      }}
      .block-container {{
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
      }}
      [data-testid="stSidebar"] {{
        padding-top: 0.75rem;
      }}
      [data-testid="stMetricValue"],
      .stDataFrame {{
        font-variant-numeric: tabular-nums;
      }}
      .ci-side-label {{
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 650;
        color: var(--ci-muted);
        margin-bottom: 0.35rem;
      }}
      .ci-dataset {{
        border: 1px solid var(--ci-border);
        background: var(--ci-surface);
        border-radius: var(--ci-radius-md);
        padding: 0.65rem 0.8rem;
        margin-bottom: 0.75rem;
      }}
      .ci-dataset-name {{
        font-size: 0.86rem;
        font-weight: 650;
        color: var(--ci-text);
        word-break: break-word;
        line-height: 1.35;
      }}
      .ci-dataset-meta {{
        font-size: 0.76rem;
        color: var(--ci-muted);
        margin-top: 0.22rem;
        font-variant-numeric: tabular-nums;
        line-height: 1.4;
      }}
      .ci-trust-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
        margin: 0.35rem 0 0.75rem 0;
      }}
      .ci-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        font-size: 0.73rem;
        font-weight: 600;
        padding: 0.18rem 0.55rem;
        border-radius: var(--ci-radius-sm);
        border: 1px solid var(--ci-border);
        background: var(--ci-surface);
        color: var(--ci-text-2);
        font-variant-numeric: tabular-nums;
        line-height: 1.3;
      }}
      .ci-pill-ok {{
        background: {ok_bg};
        border-color: {ok_bd};
        color: var(--ci-success);
      }}
      .ci-pill-warn {{
        background: {warn_bg};
        border-color: {warn_bd};
        color: var(--ci-warning);
      }}
      .ci-pill-bad {{
        background: {bad_bg};
        border-color: {bad_bd};
        color: var(--ci-danger);
      }}
      .ci-pill-info {{
        background: var(--ci-tint);
        border-color: {info_bd};
        color: var(--ci-accent);
      }}
      ::selection {{
        background: var(--ci-tint);
        color: var(--ci-text);
      }}
      button:focus-visible,
      a:focus-visible,
      input:focus-visible,
      select:focus-visible,
      textarea:focus-visible {{
        outline: 2px solid var(--ci-accent);
        outline-offset: 2px;
      }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_appearance_note() -> None:
    """Sidebar appearance note."""
    st.caption("Theme follows browser preference; switch via Settings -> Theme.")
