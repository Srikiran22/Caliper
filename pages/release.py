"""Thin UI client for `caliper.verify_bundle` and `caliper.release_check`."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from caliper import release_check, verify_bundle
from workbench.ui.session import render_sidebar
from workbench.ui.theme import metric_card, page_header, sanitize_error_message, section_card_header

page_header(
    "Release Bundle Gate",
    "Verify signed Ed25519 manifests offline and evaluate `[release]` policy into APPROVED, REJECTED, or INCONCLUSIVE.",
    badge="RELEASE CHECK",
)
render_sidebar()

with st.container(border=True):
    section_card_header(
        "Verify & Evaluate Release Bundle",
        "Provide local paths to a packaged bundle directory and trusted keyring JSON.",
    )
    c1, c2 = st.columns(2)
    bundle_input = c1.text_input("Release bundle directory", value="", placeholder="path/to/release_bundle")
    keyring_input = c2.text_input(
        "Keyring JSON file (trusted-keys.json)", value="", placeholder="path/to/trusted-keys.json"
    )
    policy_input = st.text_input(
        "Optional caliper.toml policy file",
        value="",
        placeholder="(optional; defaults to built-in strict ReleasePolicy rules)",
    )

    b1, b2 = st.columns(2)
    run_ver = b1.button("Verify Manifest & Signatures", key="btn_verify_bundle")
    run_rel = b2.button("Run Release Check", type="primary", key="btn_release_check")

    if run_ver or run_rel:
        b_path = Path(bundle_input.strip()) if bundle_input.strip() else None
        k_path = Path(keyring_input.strip()) if keyring_input.strip() else None
        p_path = Path(policy_input.strip()) if policy_input.strip() else None

        if b_path is None:
            st.warning("Enter a release bundle directory path.")
        else:
            try:
                if run_ver:
                    ver_rep = verify_bundle(
                        b_path,
                        keyring_path=k_path,
                        require_signature=k_path is not None,
                    )
                    st.session_state["last_release_ui"] = ver_rep.to_dict()
                else:
                    rel_rep = release_check(b_path, policy=p_path, keyring=k_path)
                    st.session_state["last_release_ui"] = rel_rep.to_dict()
            except Exception as exc:
                st.error(sanitize_error_message(str(exc)))

last_rel = st.session_state.get("last_release_ui")
if isinstance(last_rel, dict):
    with st.container(border=True):
        section_card_header("Verification & Release Verdict", f"Command: `{last_rel.get('command', '')}`")
        m1, m2, m3 = st.columns(3)
        with m1:
            metric_card("Decision", str(last_rel.get("decision", "UNKNOWN")))
        with m2:
            metric_card("Exit Code", str(last_rel.get("exit_code", "-")))
        with m3:
            metric_card("Verified Key", str(last_rel.get("verified_key_id") or "unsigned/none"))

        policy_meta = last_rel.get("policy") or {}
        policy_label = policy_meta.get("path") or "built-in strict defaults"
        policy_sha = policy_meta.get("sha256")
        sha_suffix = f" (`sha256:{str(policy_sha)[:12]}`)" if policy_sha else ""
        st.caption(f"Policy source: `{policy_label}`{sha_suffix}")

        if last_rel.get("reasons"):
            for r in last_rel["reasons"]:
                st.write(f"- {r}")

        rows = [
            {
                "Check": c.get("check_id"),
                "Status": c.get("status"),
                "Sufficient Evidence": c.get("sufficient_evidence"),
                "Message": c.get("message"),
            }
            for c in last_rel.get("checks", [])
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.download_button(
            "Download decision JSON",
            data=json.dumps(last_rel, indent=2),
            file_name="release_decision.json",
            mime="application/json",
        )
else:
    st.info(
        "Enter a packaged bundle directory above to inspect manifest hashes, Ed25519 signatures, and gate decisions."
    )
