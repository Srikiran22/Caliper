import unittest
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go

from workbench.ui.theme import (
    CHART_PALETTE,
    SEMANTIC_TOKENS,
    brand_logo_svg,
    current_theme_base,
    get_semantic_tokens,
    is_dark,
    sanitize_error_message,
    style_plotly_fig,
)


class TestThemeAndBoundaries(unittest.TestCase):
    def test_semantic_tokens_and_palette(self):
        self.assertIn("primary", SEMANTIC_TOKENS)
        self.assertIn("success", SEMANTIC_TOKENS)
        self.assertIsInstance(CHART_PALETTE, list)
        self.assertTrue(len(CHART_PALETTE) >= 4)
        tokens_light = get_semantic_tokens(dark=False)
        self.assertEqual(tokens_light, SEMANTIC_TOKENS)
        tokens_dark = get_semantic_tokens(dark=True)
        self.assertIn("accent", tokens_dark)

    def test_sanitize_error_message(self):
        raw = "Error at C:\\Users\\secret\\project\\data.csv: failed"
        clean = sanitize_error_message(raw)
        self.assertNotIn("Users", clean)
        self.assertIn("[path redacted]", clean)

    def test_style_plotly_fig(self):
        fig = go.Figure(data=go.Scatter(x=[1, 2], y=[3, 4]))
        styled = style_plotly_fig(fig)
        self.assertIsNotNone(styled)
        self.assertEqual(styled.layout.paper_bgcolor, "rgba(0,0,0,0)")

    def test_theme_helpers(self):
        self.assertIn("<svg", brand_logo_svg())
        self.assertTrue(is_dark())
        self.assertEqual(current_theme_base(), "dark")

    def test_style_plotly_fig_dark_theme(self):
        fig = px.scatter(x=[1, 2], y=[3, 4])
        styled = style_plotly_fig(fig)
        self.assertEqual(styled.layout.paper_bgcolor, "rgba(0,0,0,0)")
        self.assertEqual(styled.layout.plot_bgcolor, "rgba(0,0,0,0)")
        self.assertIsNotNone(styled.layout.template)

    def test_theme_defaults_to_dark_base(self):
        self.assertEqual(current_theme_base(), "dark")
        self.assertTrue(is_dark())

    def test_semantic_alert_styling_rules(self):
        p = Path(__file__).resolve().parent.parent / "workbench" / "ui" / "theme.py"
        content = p.read_text(encoding="utf-8")
        self.assertIn("SEMANTIC_TOKENS", content)

    def test_pages_do_not_import_sklearn_or_scipy(self):
        pages_dir = Path(__file__).resolve().parent.parent / "pages"
        for py_file in sorted(pages_dir.glob("*.py")):
            lines = py_file.read_text(encoding="utf-8").splitlines()
            for line in lines:
                stripped = line.strip()
                if stripped.startswith(("import ", "from ")):
                    self.assertNotIn("sklearn", stripped, f"{py_file.name} imports sklearn directly: {stripped}")
                    self.assertNotIn("scipy", stripped, f"{py_file.name} imports scipy directly: {stripped}")
