"""Adversarial ("breaker") tests for the Daytona execution spine + tool wrapper.

These tests deliberately try to break the integration and assert it degrades
*gracefully* instead of crashing or leaking resources. They map to the
breaker-lane goal:

  (1) Python that raises at runtime  -> surfaced cleanly (ExecResult.ok False,
      traceback in stdout, no Python-level crash).
  (2) Syntax error                   -> handled gracefully (same contract).
  (3) Large stdout                   -> returned intact (no truncation).
  (4) Sandbox ALWAYS deleted         -> even when the with-block raises, the
      executor's try/finally still deletes the sandbox (no leak).
  (5) Missing DAYTONA_API_KEY        -> a CLEAR error is raised (we simulate the
      missing credential *in-process* and never touch any real secret).
  (6) Two concurrent run_python_ephemeral calls both succeed.

Live tests (1, 2, 3, 4, 6) create REAL Daytona sandboxes and are guarded by
``requires_daytona`` so a credential-less checkout skips them cleanly. Test (5)
needs NO credentials and always runs.

IMPORTANT for test (5): the Daytona SDK's env reader falls back to reading a
``.env``/``.env.local`` file from the *current working directory*. So merely
popping ``DAYTONA_API_KEY`` from ``os.environ`` is not enough if pytest runs
from a folder that happens to contain a ``.env`` — the SDK would read the key
back from that file. We therefore also ``chdir`` into an empty temp dir for the
duration of that test so the credential is genuinely absent.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from daytona import Daytona, DaytonaAuthenticationError, DaytonaError

from pydantic_ai_daytona import DaytonaSession, ExecResult, run_python_ephemeral
from pydantic_ai_daytona import run_python as tool_run_python

from _helpers import requires_daytona


# --------------------------------------------------------------------------- #
# (1) Runtime error is surfaced cleanly, no crash.
# --------------------------------------------------------------------------- #
@requires_daytona
@pytest.mark.real_sandbox
def test_runtime_error_surfaces_cleanly_without_crashing():
    result = run_python_ephemeral('raise ValueError("boom-xyz")')

    assert isinstance(result, ExecResult)
    assert result.ok is False
    assert result.exit_code != 0
    assert "Traceback (most recent call last):" in result.stdout
    assert "ValueError: boom-xyz" in result.stdout

    text = tool_run_python('raise ValueError("boom-xyz")')
    assert text.startswith("ERROR: python execution failed in the Daytona sandbox")
    assert "ValueError: boom-xyz" in text


# --------------------------------------------------------------------------- #
# (2) Syntax error is handled gracefully (same contract as a runtime error).
# --------------------------------------------------------------------------- #
@requires_daytona
@pytest.mark.real_sandbox
def test_syntax_error_is_handled_gracefully():
    result = run_python_ephemeral("def (:")  # invalid syntax

    assert isinstance(result, ExecResult)
    assert result.ok is False
    assert result.exit_code != 0
    assert "SyntaxError" in result.stdout

    text = tool_run_python("def (:")
    assert text.startswith("ERROR: python execution failed in the Daytona sandbox")
    assert "SyntaxError" in text


# --------------------------------------------------------------------------- #
# (3) Large stdout is returned intact (no truncation / corruption).
# --------------------------------------------------------------------------- #
@requires_daytona
@pytest.mark.real_sandbox
def test_large_stdout_is_returned_intact():
    n = 5000
    result = run_python_ephemeral(f'for i in range({n}): print("L%d" % i)')

    assert result.ok is True
    lines = result.stdout.splitlines()
    assert len(lines) == n, f"expected {n} lines, got {len(lines)}"
    assert lines[0] == "L0"
    assert lines[-1] == f"L{n - 1}"
    assert lines[2500] == "L2500"


# --------------------------------------------------------------------------- #
# (4) The sandbox is ALWAYS deleted, even when the with-block raises.
# --------------------------------------------------------------------------- #
@requires_daytona
@pytest.mark.real_sandbox
def test_sandbox_is_deleted_even_when_block_raises(monkeypatch):
    created_ids: list[str] = []
    deleted_ids: list[str] = []

    real_create = Daytona.create
    real_delete = Daytona.delete

    def spy_create(self, *args, **kwargs):
        sb = real_create(self, *args, **kwargs)
        created_ids.append(getattr(sb, "id", None))
        return sb

    def spy_delete(self, sandbox, *args, **kwargs):
        deleted_ids.append(getattr(sandbox, "id", None))
        return real_delete(self, sandbox, *args, **kwargs)

    monkeypatch.setattr(Daytona, "create", spy_create)
    monkeypatch.setattr(Daytona, "delete", spy_delete)

    sentinel = RuntimeError("simulated failure inside the sandbox session")
    with pytest.raises(RuntimeError, match="simulated failure"):
        with DaytonaSession():
            raise sentinel

    assert len(created_ids) == 1, "expected exactly one sandbox to be created"
    assert created_ids == deleted_ids, (
        f"sandbox leak: created {created_ids} but deleted {deleted_ids}"
    )


# --------------------------------------------------------------------------- #
# (5) Missing DAYTONA_API_KEY produces a CLEAR error. Simulated in-process: we
#     pop the credential env vars AND chdir into an empty temp dir so the SDK's
#     .env-file fallback cannot read a key back. No real secret is touched.
# --------------------------------------------------------------------------- #
def test_missing_api_key_raises_clear_error(monkeypatch, tmp_path):
    for var in (
        "DAYTONA_API_KEY",
        "DAYTONA_JWT_TOKEN",
        "DAYTONA_ORGANIZATION_ID",
        "DAYTONA_SERVER_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.chdir(tmp_path)
    assert not (tmp_path / ".env").exists()  # guard: temp dir really is empty

    with pytest.raises(DaytonaError) as excinfo:
        run_python_ephemeral("print('should never run')")

    assert isinstance(excinfo.value, DaytonaAuthenticationError)
    msg = str(excinfo.value)
    assert "Authentication credentials not found" in msg
    assert "DAYTONA_API_KEY" in msg


# --------------------------------------------------------------------------- #
# (6) Two concurrent run_python_ephemeral calls both succeed (each isolated).
# --------------------------------------------------------------------------- #
@requires_daytona
@pytest.mark.real_sandbox
def test_two_concurrent_ephemeral_runs_both_succeed():
    def work(n: int) -> ExecResult:
        return run_python_ephemeral(f"print({n} * {n})")

    inputs = (6, 7)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(work, inputs))

    assert all(r.ok for r in results), [(r.exit_code, r.stdout) for r in results]
    got = sorted(int(r.stdout.strip()) for r in results)
    assert got == sorted(n * n for n in inputs)  # {36, 49}
