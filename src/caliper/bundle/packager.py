"""Release bundle packager combining evidence, model card, canonical manifest, and signature."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import joblib

from caliper.bundle.manifest import build_manifest_payload, write_canonical_manifest
from caliper.bundle.model_card import build_model_card
from caliper.bundle.signing import load_private_signing_key, sign_manifest_bytes
from caliper.bundle.verify import MAX_BUNDLE_FILE_BYTES
from caliper.fingerprint import environment_metadata, sha256_file


def _load_required_json(path: Path | str, *, expected_command: str, label: str) -> tuple[dict[str, Any], Path]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Required {label} evidence file not found: {p}")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {label} evidence file {p}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("command") != expected_command:
        raise ValueError(f"Expected command={expected_command!r} envelope in {p}.")
    return doc, p


def package_bundle(
    output_dir: Path | str,
    *,
    audit_path: Path | str,
    evaluation_path: Path | str,
    model: Path | str | Any,
    drift_path: Path | str | None = None,
    policy_path: Path | str | None = None,
    feature_schema_path: Path | str | None = None,
    private_key_path: Path | str | None = None,
    key_id: str | None = None,
    allow_unsigned: bool = False,
    intended_use: str | None = None,
    unsupported_use: str | None = None,
    include_timestamp: bool = True,
    signed_at: str | None = None,
) -> Path:
    """Assemble and sign a verifiable Caliper release bundle directory.

    Copies ``audit.json``, ``evaluation.json``, optional ``drift.json`` and ``policy.toml``,
    and ``model.joblib`` into ``output_dir``, generates ``model_card.json``, writes an
    RFC 8785 canonical ``manifest.json`` with SHA-256 hashes and exact byte sizes, and
    signs the canonical manifest bytes with an external Ed25519 private key (``manifest.sig``).

    Args:
        output_dir: Target empty or non-existent release bundle directory.
        audit_path: Path to a valid ``caliper audit`` JSON envelope.
        evaluation_path: Path to a valid ``caliper evaluate`` JSON envelope.
        model: Path to a trained ``.joblib`` file (<= 100 MB) or an in-memory estimator to serialize.
        drift_path: Optional path to a ``caliper drift`` JSON envelope.
        policy_path: Optional ``caliper.toml`` snapshot bundled into the release.
        feature_schema_path: Optional JSON feature schema included for provenance.
        private_key_path: External Ed25519 PEM file path (falls back to signing env vars).
        key_id: Trusted key identifier matching the pinned keyring (required unless unsigned).
        allow_unsigned: Permit creating a hash-only bundle without ``manifest.sig``.
        intended_use: Optional intended deployment statement written into ``model_card.json``.
        unsupported_use: Optional unsupported-use statement written into ``model_card.json``.
        include_timestamp: Include UTC timestamp fields in manifest and model card.
        signed_at: Optional explicit ISO-8601 UTC timestamp for deterministic test builds.

    Returns:
        Resolved ``Path`` to the created release bundle directory.

    Raises:
        FileNotFoundError: If required evidence or model paths do not exist.
        ValueError: If ``output_dir`` is non-empty, signing key configuration is invalid or
            co-located inside ``output_dir``, or artifact sizes exceed limits.
    """
    out_dir = Path(output_dir)
    audit_doc, audit_src = _load_required_json(audit_path, expected_command="audit", label="audit")
    eval_doc, eval_src = _load_required_json(evaluation_path, expected_command="evaluate", label="evaluation")

    drift_doc: dict[str, Any] | None = None
    drift_src: Path | None = None
    if drift_path is not None:
        drift_doc, drift_src = _load_required_json(drift_path, expected_command="drift", label="drift")

    if isinstance(model, (str, Path)):
        src_path = Path(model)
        if not src_path.is_file():
            raise FileNotFoundError(f"Model artifact file not found: {src_path}")
        if src_path.stat().st_size > MAX_BUNDLE_FILE_BYTES:
            raise ValueError(f"Model artifact {src_path} exceeds {MAX_BUNDLE_FILE_BYTES} bytes limit.")
        model_src: Path | None = src_path
    else:
        model_src = None

    if not allow_unsigned:
        if not key_id or not str(key_id).strip():
            raise ValueError("Signing requires --key-id (unless --allow-unsigned is explicitly set).")
        priv_key = load_private_signing_key(private_key_path, bundle_dir=out_dir)
        resolved_key_id: str | None = str(key_id).strip()
    else:
        priv_key = None
        resolved_key_id = None

    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"Bundle output directory {out_dir} already exists and is not empty.")
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact_filename = "model.joblib"
    artifact_dst = out_dir / artifact_filename
    if model_src is not None:
        shutil.copy2(model_src, artifact_dst)
    else:
        joblib.dump(model, artifact_dst)
        if artifact_dst.stat().st_size > MAX_BUNDLE_FILE_BYTES:
            artifact_dst.unlink(missing_ok=True)
            raise ValueError(f"Serialized model artifact exceeds {MAX_BUNDLE_FILE_BYTES} bytes limit.")

    # Evidence files
    (out_dir / "audit.json").write_bytes(audit_src.read_bytes())
    (out_dir / "evaluation.json").write_bytes(eval_src.read_bytes())
    if drift_src is not None:
        (out_dir / "drift.json").write_bytes(drift_src.read_bytes())

    policy_sha: str | None = None
    if policy_path is not None:
        pol_src = Path(policy_path)
        if not pol_src.is_file():
            raise FileNotFoundError(f"Policy file not found: {pol_src}")
        pol_dst = out_dir / "policy.toml"
        pol_dst.write_bytes(pol_src.read_bytes())
        policy_sha = sha256_file(pol_dst)
    elif isinstance(eval_doc.get("policy"), dict) and eval_doc["policy"].get("path"):
        pol_candidate = Path(str(eval_doc["policy"]["path"]))
        if pol_candidate.is_file():
            pol_dst = out_dir / "policy.toml"
            pol_dst.write_bytes(pol_candidate.read_bytes())
            policy_sha = sha256_file(pol_dst)

    if feature_schema_path is not None:
        fs_src = Path(feature_schema_path)
        if not fs_src.is_file():
            raise FileNotFoundError(f"Feature schema file not found: {fs_src}")
        feature_schema_doc = json.loads(fs_src.read_text(encoding="utf-8"))
    else:
        feat_names: list[str] = []
        if drift_doc is not None and isinstance(drift_doc.get("features"), list):
            feat_names = [str(f["feature"]) for f in drift_doc["features"] if isinstance(f, dict) and "feature" in f]
        feature_schema_doc = {
            "schema_version": "1.0",
            "problem_type": eval_doc.get("problem_type"),
            "feature_count": eval_doc.get("splits", {}).get("feature_count", len(feat_names)),
            "feature_columns": feat_names,
            "data_schema_fingerprint": eval_doc.get("inputs", {}).get("data", {}).get("schema_fingerprint"),
        }
    (out_dir / "feature_schema.json").write_text(
        json.dumps(feature_schema_doc, indent=2) + "\n",
        encoding="utf-8",
    )

    env_doc = environment_metadata()
    (out_dir / "environment.json").write_text(
        json.dumps(env_doc, indent=2) + "\n",
        encoding="utf-8",
    )

    card_doc = build_model_card(
        audit_doc=audit_doc,
        eval_doc=eval_doc,
        drift_doc=drift_doc,
        feature_schema=feature_schema_doc,
        artifact_filename=artifact_filename,
        artifact_format="joblib",
        key_id=resolved_key_id,
        policy_sha256=policy_sha,
        environment_doc=env_doc,
        intended_use=intended_use,
        unsupported_use=unsupported_use,
        include_timestamp=include_timestamp,
        generated_at=signed_at,
    )
    (out_dir / "model_card.json").write_text(
        json.dumps(card_doc, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest_payload = build_manifest_payload(
        out_dir,
        key_id=resolved_key_id,
        include_timestamp=include_timestamp,
        signed_at=signed_at,
    )
    _, manifest_bytes = write_canonical_manifest(out_dir, manifest_payload)

    if priv_key is not None and resolved_key_id is not None:
        sig_bytes = sign_manifest_bytes(manifest_bytes, priv_key, key_id=resolved_key_id)
        (out_dir / "manifest.sig").write_bytes(sig_bytes)

    return out_dir
