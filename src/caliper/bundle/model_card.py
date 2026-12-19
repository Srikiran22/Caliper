"""Versioned Model Card (`model_card.json`) builder for Caliper release bundles."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

from caliper.fingerprint import get_caliper_version


def _read_git_revision(start_dir: Path) -> str | None:
    """Resolve current git commit SHA from local `.git` metadata without invoking git."""
    for candidate in (start_dir, *start_dir.parents):
        git_dir = candidate / ".git"
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            continue
        head_text = head_file.read_text(encoding="utf-8", errors="ignore").strip()
        if head_text.startswith("ref: "):
            ref_rel = head_text[5:].strip()
            ref_path = git_dir / ref_rel
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8", errors="ignore").strip()
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.startswith("#"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1] == ref_rel:
                            return parts[0]
            return None
        if len(head_text) >= 7:
            return head_text
    return None


def build_model_card(
    *,
    audit_doc: dict[str, Any],
    eval_doc: dict[str, Any],
    drift_doc: dict[str, Any] | None,
    feature_schema: dict[str, Any],
    artifact_filename: str,
    artifact_format: str,
    key_id: str | None,
    policy_sha256: str | None,
    environment_doc: dict[str, Any],
    intended_use: str | None = None,
    unsupported_use: str | None = None,
    include_timestamp: bool = True,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Assemble a versioned `model_card.json` payload from verified gate evidence."""
    limitations: list[str] = []
    for src_name, doc in (("audit", audit_doc), ("evaluation", eval_doc), ("drift", drift_doc)):
        if doc is None:
            continue
        for chk in doc.get("checks", []):
            status = chk.get("status")
            cid = chk.get("check_id")
            if status in {"WARN", "FAIL", "SKIPPED", "ERROR"} or not chk.get("sufficient_evidence", True):
                limitations.append(f"[{src_name}:{cid}] {status}: {chk.get('message', '')}")

    if drift_doc is None:
        limitations.append("No post-training drift evidence was packaged in this release bundle.")
    elif not drift_doc.get("labels_available", False):
        note = drift_doc.get("performance_impact_note")
        if isinstance(note, str) and note:
            limitations.append(note)

    if artifact_format == "joblib":
        limitations.append(
            "Model uses joblib/pickle serialization; load only after verifying the Ed25519 manifest signature against a trusted keyring."
        )

    card: dict[str, Any] = {
        "schema_version": "1.0",
        "identity": {
            "name": str(eval_doc.get("model", "unknown")),
            "problem_type": str(eval_doc.get("problem_type", "unknown")),
            "artifact_file": artifact_filename,
            "artifact_format": artifact_format,
            "caliper_version": get_caliper_version(),
        },
        "intended_use": intended_use
        or "Offline and batch tabular prediction within verified feature schemas and split assumptions.",
        "unsupported_use": unsupported_use
        or "Causal inference, unmonitored out-of-domain extrapolation, or deployment without signature verification.",
        "dataset": {
            "audit_inputs": audit_doc.get("inputs", {}),
            "evaluation_inputs": eval_doc.get("inputs", {}),
            "feature_count": len(feature_schema.get("feature_columns", [])),
        },
        "split_protocol": eval_doc.get("splits", {}),
        "performance": {
            "primary_metric": eval_doc.get("metric"),
            "metric_source": eval_doc.get("metric_source"),
            "metrics": eval_doc.get("metrics", {}),
            "baseline": eval_doc.get("baseline", {}),
        },
        "calibration": eval_doc.get("calibration", {}),
        "slices": eval_doc.get("slices", {}),
        "threshold_and_objective": eval_doc.get("threshold"),
        "reproducibility": {
            "environment": environment_doc,
            "policy_sha256": policy_sha256,
            "source_revision": _read_git_revision(Path.cwd()),
        },
        "artifact_trust": {
            "serialization_format": artifact_format,
            "manifest_canonicalization": "RFC8785",
            "hash_algorithm": "sha256",
            "signature_algorithm": "ed25519" if key_id else None,
            "key_id": key_id,
            "signed": key_id is not None,
        },
        "limitations": limitations,
    }
    if include_timestamp:
        card["generated_at"] = generated_at or datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return card
