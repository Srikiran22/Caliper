# ADR-001: Local-First Tabular Workbench Over Cloud GenAI Assistant

## Status
Accepted

## Date
2026-11-16

## Context
Earlier versions included `google-genai` integration, LLM-driven unstructured-to-CSV conversion, and an in-process AST execution sandbox (`utils/gemini.py`, `utils/ai_sandbox.py`, `pages/aichat.py`, `pages/aiconverter.py`), adding API key requirements, network failure modes, nondeterministic outputs, and code-execution risk inside Streamlit.

The product focus is deterministic local tabular analysis: multi-format ingestion, hygiene checks, statistical diagnostics, drift auditing, scikit-learn modeling, and portable batch inference.

## Decision
Remove all external LLM API dependencies (`google-genai`), `pypdf` runtime conversion workflows, and the AST execution sandbox (`dd76917`). Standardize the application as **Caliper** (`pyproject.toml`, `app.py`, `pages/`, `utils/`), an offline-capable local tabular workbench built on Python, Streamlit, pandas, SciPy, scikit-learn, Plotly, and ReportLab.

Compatibility shims (`AIConversionRequired` in `utils/limits.py`, `.conversions.json` provenance helpers in `utils/paths/conversions.py`, and the optional `include_ai_insights` argument in `utils/pdf/builder.py`) remain where utilities and tests rely on them; live UI pages operate exclusively on structured local data.

## Alternatives Considered

### Keep Gemini API Chat and AST Code Sandbox
- Pros: Conversational exploration and unstructured PDF/text parsing via external LLMs.
- Cons: Breaks offline execution, requires API credentials, sends local data to external endpoints, and exposes `exec()` sandboxing risks.
- Rejected: Conflicts with local-first privacy and determinism.

### Separate React Frontend + FastAPI Backend
- Pros: Decoupled frontend/backend deployment and async job queues.
- Cons: High boilerplate overhead for a single-user workstation tool; duplicates state and charting that Streamlit + Plotly handle directly.
- Rejected: Disproportionate to a single-user local workbench.

## Consequences
- Every workflow in `app.py` and `pages/*.py` runs locally with zero internet access or API keys.
- Non-tabular text and PDF uploads surface a raw text preview via `AIConversionRequired` instead of converting automatically.
- `generate_pdf_report` retains `include_ai_insights: str | None = None` for API compatibility while `pages/report.py` passes `None`.

## Verification
- **Implementing modules:** [app.py](../../app.py), [utils/limits.py](../../utils/limits.py), [requirements.txt](../../requirements.txt)
- **Enforcing tests:** [tests/test_offline_integrity.py](../../tests/test_offline_integrity.py) (verifies `google-genai`, `pypdf`, and legacy AI modules stay absent), [tests/test_page_smoke.py](../../tests/test_page_smoke.py), [tests/test_package_structure.py](../../tests/test_package_structure.py)
