"""Pure-offline unit tests for the tool result formatter and toolset shape.

No credentials, no network, no sandbox — these exercise the deterministic
rendering logic and the public toolset/agent construction so they always run.
"""
from __future__ import annotations

import pydantic_ai_daytona as m
from pydantic_ai_daytona import DaytonaToolset, ExecResult
from pydantic_ai_daytona.tools import _format_result


def test_public_api_surface_is_exported():
    """Every documented public name is importable from the top-level package."""
    for name in (
        "run_python",
        "run_shell",
        "DaytonaToolset",
        "build_agent",
        "DaytonaSession",
        "run_python_ephemeral",
        "run_shell_ephemeral",
        "ExecResult",
    ):
        assert hasattr(m, name), f"missing public export: {name}"


def test_format_result_success_returns_stdout_verbatim():
    out = _format_result("python execution", ExecResult(ok=True, exit_code=0, stdout="42\n"))
    assert out == "42"


def test_format_result_success_empty_is_marked_no_output():
    out = _format_result("python execution", ExecResult(ok=True, exit_code=0, stdout="  "))
    assert out == "(no output)"


def test_format_result_failure_renders_error_line_with_exit_code():
    out = _format_result(
        "python execution",
        ExecResult(ok=False, exit_code=1, stdout="Traceback ...\nValueError: boom"),
    )
    assert out.startswith("ERROR: python execution failed in the Daytona sandbox (exit code 1).")
    assert "ValueError: boom" in out


def test_execresult_str_is_stdout():
    assert str(ExecResult(ok=True, exit_code=0, stdout="hi\n")) == "hi\n"


def test_toolset_default_has_both_tools():
    ts = DaytonaToolset()
    assert sorted(ts.tools) == ["run_python", "run_shell"]


def test_toolset_without_shell_has_only_run_python():
    ts = DaytonaToolset(include_shell=False)
    assert sorted(ts.tools) == ["run_python"]
