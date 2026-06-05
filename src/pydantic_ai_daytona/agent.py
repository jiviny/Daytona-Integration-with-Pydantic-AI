"""A Pydantic AI agent wired to execute code in a real Daytona sandbox.

:func:`build_agent` returns an ``Agent`` configured with an OpenAI model and a
:class:`pydantic_ai_daytona.tools.DaytonaToolset`. The system prompt instructs
the model to *solve computational tasks by writing and running Python in the
sandbox* instead of answering from memory — so numeric/algorithmic answers are
grounded in real execution.

The OpenAI client reads ``OPENAI_API_KEY`` from the ambient environment, and the
Daytona SDK reads ``DAYTONA_API_KEY`` (and friends). Set these before running.
"""
from __future__ import annotations

from pydantic_ai import Agent

from .tools import DaytonaToolset

SYSTEM_PROMPT = (
    "You are a precise computational assistant with access to a real, isolated "
    "Daytona sandbox.\n"
    "When a task requires any calculation, data processing, algorithm, or "
    "verification, you MUST solve it by WRITING AND RUNNING Python with the "
    "`run_python` tool (or `run_shell` for shell tasks) rather than answering "
    "from memory or doing arithmetic in your head.\n"
    "Always `print(...)` the value you need so it is captured as the tool "
    "output, then base your final answer on what the sandbox actually returned. "
    "If a tool returns an ERROR, read it, fix the code, and try again. "
    "Keep code minimal and give a short, direct final answer."
)


def build_agent(model: str = "openai-chat:gpt-4o-mini") -> Agent:
    """Build a Daytona-backed Pydantic AI agent.

    Args:
        model: A Pydantic AI model identifier. Defaults to
            ``openai-chat:gpt-4o-mini`` — the explicit Chat Completions prefix
            (plain ``openai:`` will resolve to the Responses API in v2.0).

    Returns:
        A configured ``Agent`` with the Daytona execution toolset registered.
    """
    return Agent(model, system_prompt=SYSTEM_PROMPT, toolsets=[DaytonaToolset()])
