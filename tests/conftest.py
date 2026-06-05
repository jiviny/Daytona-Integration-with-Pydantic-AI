"""Shared pytest configuration for the pydantic-ai-daytona test suite.

The tests import the integration through the installed/importable package
``pydantic_ai_daytona`` — there is no path munging here, because (unlike the
original dev layout) the package is meant to be installed (e.g. ``uv pip install``
the built wheel, or ``pip install -e .``).

The library does NOT load a ``.env`` file. For *live* tests we opportunistically
load one if ``python-dotenv`` is available and a ``.env`` exists, so a developer
with creds on disk can exercise the real-sandbox paths; absent that, the live
tests self-skip (see ``_helpers``) and the offline tests still run.
"""
from __future__ import annotations

try:  # optional convenience for local live runs; never required.
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass
