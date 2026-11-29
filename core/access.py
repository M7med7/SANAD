"""
Optional access gate for public deployments.

If APP_PASSWORD is set (.env locally, or a root-level Streamlit secret), visitors must enter it
before the app runs, so a public URL cannot spend the owner's Gemini quota.
When it is not set, the gate is disabled (local development).
"""
from __future__ import annotations

import hmac
import os
from typing import Optional

import streamlit as st


def _configured_password() -> Optional[str]:
    # Streamlit Cloud exposes root-level secrets as environment variables, so
    # reading the env var covers both .env (local) and secrets (cloud) without
    # touching st.secrets, which renders an error banner when no file exists.
    return os.getenv("APP_PASSWORD") or None


def require_access() -> None:
    """Stop the script until the correct password is entered (no-op if unset)."""
    expected = _configured_password()
    if not expected or st.session_state.get("access_granted"):
        return

    st.markdown("### 🔒 SANAD access")
    attempt = st.text_input("Access code", type="password", key="access_code")
    if attempt:
        if hmac.compare_digest(attempt.encode(), expected.encode()):
            st.session_state["access_granted"] = True
            st.rerun()
        st.error("Incorrect access code.")
    st.stop()
