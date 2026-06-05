"""Behavioral tests against a REAL Daytona sandbox (no faking).

These cover the two foundational guarantees the integration rests on:

  (a) the execution spine can run trivial Python in a real sandbox and return
      the correct, captured stdout; and
  (b) a ``DaytonaSession`` is genuinely *stateful* — state set up in one
      ``run_python`` call (written to the filesystem) is observable from a
      second call against the SAME sandbox (Daytona's stateful-sandbox
      differentiator).

Each test creates and (via the context manager / ephemeral helpers) deletes its
own real sandbox, so there is nothing to clean up manually. Guarded by
``requires_daytona`` so a credential-less checkout skips them cleanly.
"""
from __future__ import annotations

import pytest

from _helpers import requires_daytona

from pydantic_ai_daytona import DaytonaSession, run_python_ephemeral, run_shell_ephemeral

pytestmark = [requires_daytona, pytest.mark.real_sandbox]


def test_trivial_python_runs_in_real_sandbox():
    result = run_python_ephemeral("print(2 + 2)")
    assert result.ok is True
    assert result.exit_code == 0
    assert result.stdout.strip() == "4"


def test_real_computation_returns_correct_value():
    result = run_python_ephemeral("print(sum(i * i for i in range(1, 11)))")
    # 1^2 + 2^2 + ... + 10^2 == 385
    assert result.ok is True
    assert result.stdout.strip() == "385"


def test_shell_command_runs_in_real_sandbox():
    result = run_shell_ephemeral("echo hi")
    assert result.ok is True
    assert result.stdout.strip() == "hi"


def test_session_persists_state_across_two_run_python_calls():
    with DaytonaSession() as session:
        first_id = session.sandbox_id

        setup = session.run_python(
            "with open('/tmp/state.txt', 'w') as f:\n"
            "    f.write('41')\n"
            "print('stored')\n"
        )
        assert setup.ok is True
        assert setup.stdout.strip() == "stored"

        followup = session.run_python(
            "with open('/tmp/state.txt') as f:\n"
            "    value = int(f.read())\n"
            "print(value + 1)\n"
        )
        assert followup.ok is True
        assert followup.stdout.strip() == "42"

        assert session.sandbox_id == first_id
