"""Pydantic AI tools that execute code inside a real Daytona sandbox.

This module bridges Pydantic AI's tool-calling and the verified
:mod:`pydantic_ai_daytona.executor` spine. Each tool spins up an *ephemeral*
Daytona sandbox (isolated, auto-cleaned), runs the requested code/command, and
returns the captured stdout as a string the model can read. When the sandbox
process exits non-zero, the failure is surfaced in the returned text (rather
than raising) so the agent can see what went wrong and self-correct.

The public surface is :func:`run_python`, :func:`run_shell`, and
:class:`DaytonaToolset` — a Pydantic AI ``FunctionToolset`` you pass to an
``Agent`` via ``toolsets=[...]``::

    from pydantic_ai import Agent
    from pydantic_ai_daytona import DaytonaToolset

    agent = Agent("openai-chat:gpt-4o-mini", toolsets=[DaytonaToolset()])

Each tool call is a *fresh, stateless* sandbox: state does not persist across
calls (see :class:`pydantic_ai_daytona.executor.DaytonaSession` if you need a
persistent sandbox).
"""
from __future__ import annotations

from pydantic_ai.toolsets.function import FunctionToolset

from .executor import ExecResult, run_python_ephemeral, run_shell_ephemeral


def _format_result(kind: str, result: ExecResult) -> str:
    """Render an :class:`ExecResult` as model-readable text.

    On success we return stdout verbatim. On failure we keep stdout but append
    a clear marker with the exit code so the agent can diagnose and retry.
    """
    stdout = result.stdout.strip()
    if result.ok:
        return stdout if stdout else "(no output)"
    detail = stdout if stdout else "(no output)"
    return (
        f"ERROR: {kind} failed in the Daytona sandbox "
        f"(exit code {result.exit_code}).\n{detail}"
    )


def run_python(code: str) -> str:
    """Run a Python snippet inside a fresh, isolated Daytona sandbox.

    Use this to actually *compute* answers — execute code rather than guessing.
    ``print(...)`` whatever you want returned; the captured stdout is the result.
    Each call gets its own ephemeral sandbox that is deleted afterwards.

    Args:
        code: Python source to execute. Print the value(s) you need back.

    Returns:
        The sandbox stdout, or an ERROR line with the exit code on failure.
    """
    return _format_result("python execution", run_python_ephemeral(code))


def run_shell(command: str) -> str:
    """Run a shell command inside a fresh, isolated Daytona sandbox.

    Useful for environment inspection, package installs, or file operations.
    Each call gets its own ephemeral sandbox that is deleted afterwards.

    Note: only **stdout** is captured. A command that writes its result solely
    to stderr will return an empty (``"(no output)"``) result even on success;
    redirect with ``2>&1`` (or print to stdout) if you need that text back.

    Args:
        command: The shell command to execute.

    Returns:
        The command stdout, or an ERROR line with the exit code on failure.
    """
    return _format_result("shell command", run_shell_ephemeral(command))


class DaytonaToolset(FunctionToolset):
    """A Pydantic AI ``FunctionToolset`` exposing the Daytona execution tools.

    Pass it to an ``Agent`` via ``toolsets=[DaytonaToolset()]``. By default it
    registers both :func:`run_python` and :func:`run_shell`; set
    ``include_shell=False`` to register only :func:`run_python`.

    Every tool call runs in a *fresh, ephemeral* sandbox that is deleted
    afterwards — there is no shared state between calls.
    """

    def __init__(self, *, include_shell: bool = True, **kwargs) -> None:
        tools = [run_python]
        if include_shell:
            tools.append(run_shell)
        super().__init__(tools, **kwargs)
