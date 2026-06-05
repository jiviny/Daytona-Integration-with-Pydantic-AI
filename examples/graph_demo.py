"""Runnable demo: an explicit pydantic_graph pipeline over a Daytona sandbox.

This shows the *graph* style of orchestration (versus the autonomous agent in
``agent_demo.py``). Three nodes form a fixed pipeline:

  * ``Plan``             — read the task and pick the Fibonacci index to compute.
  * ``ExecuteInDaytona`` — compute it in a REAL, *persistent* Daytona sandbox.
  * ``Summarize``        — format the final, sandbox-grounded answer.

The execute step runs two snippets in the SAME sandbox: the first computes the
answer and writes it to a file, the second reads that file back. Because each
``code_run`` is a fresh Python interpreter, the only thing that carries state
between the two is the sandbox **filesystem** — exactly what makes a persistent
``DaytonaSession`` useful.

Requires ``DAYTONA_API_KEY`` (no LLM needed for the graph path). Also requires
``pydantic-graph`` (a sibling of ``pydantic-ai``; install it if missing).

Run with::

    python examples/graph_demo.py
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from dotenv import load_dotenv
from pydantic_graph import BaseNode, End, GraphRunContext, PydanticGraphDeprecationWarning

with warnings.catch_warnings():
    warnings.simplefilter("ignore", PydanticGraphDeprecationWarning)
    from pydantic_graph import Graph

from pydantic_ai_daytona import DaytonaSession


@dataclass
class GraphState:
    """State threaded through the graph nodes."""

    task: str
    n: int = 20
    answer: str = ""
    sandbox_id: str | None = None


def _fib_index(task: str) -> int:
    """Pull the requested Fibonacci index out of the task text (default 20)."""
    match = re.search(r"\d+", task)
    return int(match.group()) if match else 20


def _compute_and_save(n: int) -> str:
    """Snippet #1: compute fib(n) and save the result to a file in the sandbox."""
    return (
        "def fib(n):\n"
        "    a, b = 0, 1\n"
        "    for _ in range(n):\n"
        "        a, b = b, a + b\n"
        "    return a\n"
        "with open('/tmp/answer.txt', 'w') as f:\n"
        f"    f.write(str(fib({n})))\n"
    )


# Snippet #2: a second, fresh interpreter reads back what the first one wrote.
_READ_BACK = "print(open('/tmp/answer.txt').read())"


@dataclass
class Plan(BaseNode[GraphState]):
    """Read the task and decide which Fibonacci number to compute."""

    async def run(self, ctx: GraphRunContext[GraphState]) -> "ExecuteInDaytona":
        ctx.state.n = _fib_index(ctx.state.task)
        return ExecuteInDaytona()


@dataclass
class ExecuteInDaytona(BaseNode[GraphState]):
    """Compute fib(n) in a real, persistent Daytona sandbox.

    Snippet #1 computes the answer and writes it to ``/tmp/answer.txt``; snippet
    #2 reads it back from the SAME sandbox. The file survives between the two
    fresh interpreters — the persistent-sandbox guarantee in action.
    """

    async def run(self, ctx: GraphRunContext[GraphState]) -> "Summarize":
        with DaytonaSession() as session:
            ctx.state.sandbox_id = session.sandbox_id
            session.run_python(_compute_and_save(ctx.state.n))  # interpreter #1: write
            result = session.run_python(_READ_BACK)             # interpreter #2: read
        ctx.state.answer = result.stdout.strip()
        return Summarize()


@dataclass
class Summarize(BaseNode[GraphState, None, str]):
    """Format the final answer and end the graph."""

    async def run(self, ctx: GraphRunContext[GraphState]) -> End[str]:
        return End(
            f"Task: {ctx.state.task}\n"
            f"Result (computed in Daytona sandbox {ctx.state.sandbox_id}): "
            f"{ctx.state.answer}"
        )


daytona_graph = Graph(nodes=[Plan, ExecuteInDaytona, Summarize], name="daytona_pipeline")


def run_graph(task: str) -> str:
    """Run the Plan -> ExecuteInDaytona -> Summarize graph on ``task``."""
    result = daytona_graph.run_sync(Plan(), state=GraphState(task=task))
    return result.output


def main() -> None:
    load_dotenv()  # examples may load .env; the library does not
    print(run_graph("compute the 20th Fibonacci number"))


if __name__ == "__main__":
    main()
