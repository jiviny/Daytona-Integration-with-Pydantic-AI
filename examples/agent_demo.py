"""Runnable demo: an autonomous Pydantic AI agent that runs code in Daytona.

The agent decides to write and run Python in a real Daytona sandbox via the
``run_python`` tool, then answers from what the sandbox actually computed.

Requires ``DAYTONA_API_KEY`` and ``OPENAI_API_KEY`` in the environment. This
example loads a local ``.env`` (if present) for convenience — the library
itself never does this.

Run with::

    python examples/agent_demo.py
"""
from __future__ import annotations

from dotenv import load_dotenv

from pydantic_ai_daytona import build_agent

TASK = "Using the run_python tool, compute the 20th Fibonacci number."


def main() -> None:
    load_dotenv()  # examples may load .env; the library does not
    agent = build_agent()
    result = agent.run_sync(TASK)
    print(f"Task  : {TASK}")
    print(f"Answer: {result.output}")


if __name__ == "__main__":
    main()
