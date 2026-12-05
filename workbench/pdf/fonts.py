"""TrueType and Unicode font resolution for ReportLab PDF output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from workbench.config.logging import get_logger

matplotlib: Any = None
fm: Any = None
try:
    import matplotlib as _matplotlib

    _matplotlib.use("Agg")
    import matplotlib.font_manager as _fm

    matplotlib = _matplotlib
    fm = _fm
except ImportError:
    pass

logger = get_logger("PDF")

_UNICODE_FONTS_RESOLVED = False
_PDF_FONT_REGULAR = "Helvetica"
_PDF_FONT_BOLD = "Helvetica-Bold"


def _resolve_pdf_fonts() -> tuple[str, str]:
    """Register a Unicode-capable TrueType font with ReportLab once per process."""
    global _UNICODE_FONTS_RESOLVED, _PDF_FONT_REGULAR, _PDF_FONT_BOLD
    if _UNICODE_FONTS_RESOLVED:
        return _PDF_FONT_REGULAR, _PDF_FONT_BOLD

    if fm is not None:
        cjk_families = [
            "Microsoft YaHei",
            "SimSun",
            "SimHei",
            "Malgun Gothic",
            "MS Gothic",
            "Arial Unicode MS",
            "Noto Sans CJK SC",
            "Noto Sans CJK",
        ]
        for fam in cjk_families:
            try:
                fpath = fm.findfont(fam, fallback_to_default=False)
                if fpath and Path(fpath).exists():
                    pdfmetrics.registerFont(TTFont("AppUnicodeFont", fpath))
                    _PDF_FONT_REGULAR = "AppUnicodeFont"
                    _PDF_FONT_BOLD = "AppUnicodeFont"
                    _UNICODE_FONTS_RESOLVED = True
                    logger.info("Registered CJK Unicode font '%s' (%s) for PDF export", fam, fpath)
                    return _PDF_FONT_REGULAR, _PDF_FONT_BOLD
            except Exception:
                continue

    if matplotlib is not None:
        try:
            data_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
            reg_ttf = data_dir / "DejaVuSans.ttf"
            bold_ttf = data_dir / "DejaVuSans-Bold.ttf"
            if reg_ttf.exists() and bold_ttf.exists():
                pdfmetrics.registerFont(TTFont("AppDejaVu", str(reg_ttf)))
                pdfmetrics.registerFont(TTFont("AppDejaVu-Bold", str(bold_ttf)))
                _PDF_FONT_REGULAR = "AppDejaVu"
                _PDF_FONT_BOLD = "AppDejaVu-Bold"
                _UNICODE_FONTS_RESOLVED = True
                logger.info("Registered bundled DejaVuSans TrueType fonts for PDF export")
                return _PDF_FONT_REGULAR, _PDF_FONT_BOLD
        except Exception as exc:
            logger.debug("DejaVu font registration failed: %s", exc)

    _UNICODE_FONTS_RESOLVED = True
    return _PDF_FONT_REGULAR, _PDF_FONT_BOLD
