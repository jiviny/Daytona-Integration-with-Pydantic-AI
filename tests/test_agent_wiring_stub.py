"""Fast, deterministic agent-wiring tests with a STUBBED LLM (no network).

These prove the Pydantic AI wiring without spending OpenAI tokens or paying the
~13s Daytona cold start, using ``FunctionModel`` to script the model's
behaviour deterministically:

  * ``build_agent`` exposes the Daytona tools (``run_python``/``run_shell``) to
    the model via the ``DaytonaToolset``.
  * ``DaytonaToolset(include_shell=False)`` drops the shell tool.
  * The model -> tool -> model loop works: a scripted tool call is executed,
    its result is fed back, and the agent's final answer reflects that result.

The real-sandbox and real-LLM paths are covered by the other test modules; here
we isolate the framework wiring so it is fast and never flaky.
"""
from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart

from pydantic_ai_daytona import DaytonaToolset, build_agent


def _saw_tool_return(messages: list[ModelMessage]) -> bool:
    return any(
        getattr(part, "part_kind", None) == "tool-return"
        for message in messages
        for part in getattr(message, "parts", [])
    )


def _last_tool_return_content(messages: list[ModelMessage]):
    content = None
    for message in messages:
        for part in getattr(message, "parts", []):
            if getattr(part, "part_kind", None) == "tool-return":
                content = part.content
    return content


def test_build_agent_exposes_both_tools_to_model(monkeypatch):
    """The model is offered exactly the Daytona tools we registered.

    We capture ``AgentInfo.function_tools`` inside a ``FunctionModel`` (no real
    sandbox is hit because the model never emits a tool call here). A dummy
    ``OPENAI_API_KEY`` is set only so the default model's client can be
    constructed; the real model is overridden, so no network call is made.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-not-used")

    seen: dict[str, list[str]] = {}

    def capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen["tools"] = sorted(t.name for t in info.function_tools)
        return ModelResponse(parts=[TextPart("done")])

    agent = build_agent()
    with agent.override(model=FunctionModel(capture)):
        agent.run_sync("noop")

    assert seen["tools"] == ["run_python", "run_shell"]


def test_include_shell_false_registers_only_run_python():
    """``DaytonaToolset(include_shell=False)`` drops the shell tool."""
    seen: dict[str, list[str]] = {}

    def capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen["tools"] = sorted(t.name for t in info.function_tools)
        return ModelResponse(parts=[TextPart("done")])

    agent = Agent(
        FunctionModel(capture),
        system_prompt="x",
        toolsets=[DaytonaToolset(include_shell=False)],
    )
    agent.run_sync("noop")

    assert seen["tools"] == ["run_python"]


def test_model_tool_model_loop_feeds_result_back_deterministically():
    """The agent runs the scripted tool call and bases its answer on the result.

    The ``run_python`` tool is replaced with a deterministic stub so the test
    is fast and offline; what we are verifying is the *wiring* — that Pydantic
    AI dispatches the model's ToolCallPart to our tool, captures its return, and
    lets the model produce a final answer from that return.
    """
    call_count = {"n": 0}

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        call_count["n"] += 1
        if _saw_tool_return(messages):
            result = _last_tool_return_content(messages)
            return ModelResponse(parts=[TextPart(f"The answer is {result}.")])
        # First turn: ask the sandbox tool to compute something.
        return ModelResponse(
            parts=[ToolCallPart("run_python", {"code": "print(6 * 7)"})]
        )

    agent = Agent(FunctionModel(script), system_prompt="compute things via tools")

    @agent.tool_plain
    def run_python(code: str) -> str:  # deterministic stand-in for the sandbox
        return "42"

    result = agent.run_sync("compute 6 times 7")

    assert call_count["n"] == 2  # tool-call turn, then final-answer turn
    assert "42" in result.output
    assert result.output == "The answer is 42."

    # The history records exactly one run_python tool call.
    tool_calls = [
        part
        for message in result.all_messages()
        for part in getattr(message, "parts", [])
        if getattr(part, "part_kind", None) == "tool-call"
    ]
    assert len(tool_calls) == 1
    assert tool_calls[0].tool_name == "run_python"
