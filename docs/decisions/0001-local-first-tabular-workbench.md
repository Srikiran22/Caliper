# ADR-001: Local tabular workflow over cloud GenAI assistant

## Status
Accepted

## Date
2026-11-16

## Context
Earlier versions included `google-genai` integration, LLM-based unstructured-to-CSV conversion, and an in-process AST execution sandbox (`utils/gemini.py`, `utils/ai_sandbox.py`, `pages/aichat.py`, `pages/aiconverter.py`). Those dependencies required API keys, introduced network failures and nondeterministic output, and exposed code-execution risks inside Streamlit.

Caliper focuses on deterministic local tabular analysis: multi-format ingestion, hygiene checks, statistical diagnostics, drift checks, scikit-learn training, and batch inference.

## Decision
Remove all external LLM API dependencies (`google-genai`), `pypdf` conversion flows, and the AST execution sandbox (`dd76917`). Standardize the application as Caliper (`pyproject.toml`, `app.py`, `pages/`, `utils/`), an offline local app built on Python, Streamlit, pandas, SciPy, scikit-learn, Plotly, and ReportLab.

Compatibility shims (`AIConversionRequired` in `utils/limits.py`, `.conversions.json` helpers in `utils/paths/conversions.py`, and the optional `include_ai_insights` parameter in `utils/pdf/builder.py`) stay in place where existing helpers and tests rely on them. All live UI pages operate strictly on structured local files.

## Alternatives considered

### Keep Gemini API chat and AST code sandbox
Conversational exploration and unstructured PDF/text conversion would remain possible, but external LLM calls break offline use, require credentials, send local files off the workstation, and leave `exec()` sandbox risks. Rejected because local privacy and determinism take priority.

### Separate React frontend and FastAPI backend
Splitting the UI and backend would support async job queues and independent scaling, at the cost of extra build setup and duplicate state/chart code for a single-user tool where Streamlit and Plotly already suffice. Rejected as excessive for this scope.

## Consequences
- Every workflow in `app.py` and `pages/*.py` runs locally with no internet access or API keys.
- Non-tabular text and PDF uploads show a raw text preview through `AIConversionRequired` instead of converting automatically.
- `generate_pdf_report` keeps `include_ai_insights: str | None = None` for signature compatibility while `pages/report.py` passes `None`.

## Verification
- Modules: [app.py](../../app.py), [utils/limits.py](../../utils/limits.py), [requirements.txt](../../requirements.txt)
- Tests: [tests/test_offline_integrity.py](../../tests/test_offline_integrity.py), [tests/test_page_smoke.py](../../tests/test_page_smoke.py), [tests/test_package_structure.py](../../tests/test_package_structure.py)
