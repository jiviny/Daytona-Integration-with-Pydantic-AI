"""End-to-end agent test with a REAL OpenAI model and a REAL Daytona sandbox.

This is the most realistic path: a live LLM (gpt-4o-mini) decides to call the
``run_python`` tool, that tool runs Python in a real Daytona sandbox, and the
agent's final answer must contain the exact number the sandbox computed.

We pick a task whose answer the model is unlikely to produce reliably from
memory (the sum of the first 50 primes == 5117), so a correct final number is
strong evidence the agent actually executed code rather than guessing.

Guarded by ``requires_daytona`` + ``requires_openai`` so it self-skips without
credentials.
"""
from __future__ import annotations

import pytest

from _helpers import requires_daytona, requires_openai

from pydantic_ai_daytona import build_agent

pytestmark = [requires_daytona, requires_openai, pytest.mark.real_sandbox, pytest.mark.real_llm]


def test_agent_solves_real_computation_end_to_end():
    agent = build_agent()  # real OpenAI model + Daytona tools
    task = (
        "Using the run_python tool, compute the sum of the first 50 prime "
        "numbers and report the exact integer."
    )
    result = agent.run_sync(task)

    # Sum of the first 50 primes is 5117 — must appear in the grounded answer.
    assert "5117" in result.output

    tool_called = False
    for message in result.all_messages():
        for part in getattr(message, "parts", []):
            if getattr(part, "part_kind", None) == "tool-call" and getattr(
                part, "tool_name", None
            ) == "run_python":
                tool_called = True
    assert tool_called, "agent did not invoke the run_python sandbox tool"
