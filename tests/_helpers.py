"""Shared skip markers / credential probes for the test suite.

Kept in its own importable module (rather than ``conftest.py``) so the test
files can ``from _helpers import requires_daytona, requires_openai`` explicitly.
``conftest.py`` may have loaded a ``.env`` (if present) by the time these probes
run; otherwise the env vars are simply absent and the live tests self-skip.
"""
from __future__ import annotations

import os

import pytest


def have_daytona_creds() -> bool:
    return bool(os.environ.get("DAYTONA_API_KEY"))


def have_openai_creds() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


# Skip (don't error) live tests when creds are absent, so a credential-less
# checkout can still run the deterministic/stub tests.
requires_daytona = pytest.mark.skipif(
    not have_daytona_creds(),
    reason="DAYTONA_API_KEY not set; skipping real-sandbox test",
)
requires_openai = pytest.mark.skipif(
    not have_openai_creds(),
    reason="OPENAI_API_KEY not set; skipping real-LLM test",
)
