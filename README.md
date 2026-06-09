# pydantic-ai-daytona

A [Pydantic AI](https://ai.pydantic.dev/) toolset that runs the code an agent writes inside an isolated [Daytona](https://www.daytona.io/) sandbox.

## Install

```bash
pip install pydantic-ai-daytona
```

## Configure

Read from the environment (the package does not load a `.env`):

- `DAYTONA_API_KEY` — required ([dashboard](https://app.daytona.io/))
- `OPENAI_API_KEY` — required for the model
- `DAYTONA_API_URL`, `DAYTONA_TARGET` — optional

## Use

```python
from pydantic_ai import Agent
from pydantic_ai_daytona import DaytonaToolset

agent = Agent("openai-chat:gpt-4o-mini", toolsets=[DaytonaToolset()])
print(agent.run_sync("Compute the 50th Fibonacci number.").output)
```

- `build_agent()` returns an agent preconfigured with the toolset and a code-first prompt.
- `DaytonaToolset(include_shell=False)` registers only `run_python`.

## Notes

- Each tool call runs in a fresh sandbox; state does not carry between calls.
- A trailing bare expression is printed, like a REPL.
- For state across calls, reuse a `DaytonaSession` and write to its filesystem.
- Only stdout is captured; redirect with `2>&1` if a command writes to stderr.

## License

Apache-2.0
