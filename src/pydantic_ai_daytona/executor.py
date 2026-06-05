"""Daytona code-execution spine — the trusted, tested core of this package.

This module exposes a tiny, well-behaved API for running code inside a *real*
Daytona sandbox. It relies entirely on **ambient environment variables**: the
``daytona`` SDK reads ``DAYTONA_API_KEY`` / ``DAYTONA_API_URL`` / ``DAYTONA_TARGET``
from the process environment. This module never loads a ``.env`` file — set the
variables in your shell, your deployment, or call ``dotenv.load_dotenv()`` in your
own entrypoint before importing this package.

Verified call shape (smoke-tested against daytona 0.149-0.184):
    from daytona import Daytona
    d = Daytona()                       # auto-reads DAYTONA_API_KEY/_API_URL/_TARGET
    sb = d.create(timeout=180)
    r = sb.process.code_run("print(2+2)")   # r.exit_code == 0, r.result == "4"
    r2 = sb.process.exec("echo hi")          # r2.result == "hi"
    d.delete(sb)

Do not change the Daytona call shape below without re-running the smoke test.

Statefulness semantics (important): each ``code_run`` is a *fresh* Python
interpreter, so in-memory Python state does NOT persist across calls. What
persists within a :class:`DaytonaSession` is the sandbox **filesystem** — write
to a file in one call to read it back in the next.

For convenience, ``run_python`` auto-echoes a trailing bare expression
(REPL-style): a snippet ending in ``result`` prints its value without an
explicit ``print(...)``.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

from daytona import Daytona


@dataclass
class ExecResult:
    """Normalized result of a sandbox execution."""

    ok: bool
    exit_code: int
    stdout: str

    def __str__(self) -> str:  # so tools can return the object directly
        return self.stdout


def _normalize(resp) -> ExecResult:
    stdout = resp.result
    if stdout is None and getattr(resp, "artifacts", None) is not None:
        stdout = resp.artifacts.stdout
    exit_code = resp.exit_code if resp.exit_code is not None else 0
    return ExecResult(ok=(exit_code == 0), exit_code=exit_code, stdout=stdout or "")


def _echo_last_expression(code: str) -> str:
    """Make a trailing bare expression print its value, REPL-style.

    Daytona's ``code_run`` runs the snippet as a *script*, so a final bare
    expression (e.g. ``result`` instead of ``print(result)``) produces no
    output — and an agent that wrote REPL-style code may then hallucinate a
    value. We mirror a REPL: if the last top-level statement is a bare
    expression, echo its value when it is not ``None``. An explicit
    ``print(...)`` is unaffected (its value is ``None``, so it is not echoed
    twice). Unparseable code is returned untouched so the real ``SyntaxError``
    surfaces in the sandbox.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    head = ast.unparse(ast.Module(body=tree.body[:-1], type_ignores=[]))
    echo = (
        f"_daytona_last = ({ast.unparse(tree.body[-1].value)})\n"
        "if _daytona_last is not None:\n"
        "    print(repr(_daytona_last))"
    )
    return f"{head}\n{echo}" if head else echo


def _client() -> Daytona:
    # Daytona() with no args auto-reads DAYTONA_API_KEY / DAYTONA_API_URL /
    # DAYTONA_TARGET from the ambient environment.
    return Daytona()


class DaytonaSession:
    """A reused sandbox for running several snippets without paying the
    cold-start cost each time.

    What persists across calls is the sandbox **filesystem** (and anything you
    install in it) — NOT in-memory Python state. Each ``run_python`` is a fresh
    interpreter (Daytona's stateless ``code_run``), so to carry data from one
    snippet to the next, write it to a file. Always use as a context manager so
    the sandbox is deleted even on error::

        with DaytonaSession() as s:
            s.run_python("open('/tmp/v', 'w').write('41')")                     # interpreter #1
            print(s.run_python("print(int(open('/tmp/v').read()) + 1)").stdout)  # -> "42"
    """

    def __init__(self, create_timeout: int = 180) -> None:
        self._create_timeout = create_timeout
        self._client = _client()
        self._sandbox = None

    def __enter__(self) -> "DaytonaSession":
        self._sandbox = self._client.create(timeout=self._create_timeout)
        return self

    def run_python(self, code: str, timeout: int = 120) -> ExecResult:
        # Auto-echo a trailing bare expression (REPL-style) so a snippet ending
        # in `result` instead of `print(result)` still returns its value.
        code = _echo_last_expression(code)
        return _normalize(self._sandbox.process.code_run(code, timeout=timeout))

    def run_shell(self, command: str, timeout: int = 120) -> ExecResult:
        return _normalize(self._sandbox.process.exec(command, timeout=timeout))

    @property
    def sandbox_id(self):
        return getattr(self._sandbox, "id", None) or getattr(self._sandbox, "sandbox_id", None)

    def __exit__(self, *exc) -> None:
        if self._sandbox is not None:
            try:
                self._client.delete(self._sandbox)
            finally:
                self._sandbox = None


def run_python_ephemeral(code: str, timeout: int = 120) -> ExecResult:
    """Create a fresh sandbox, run one Python snippet, then delete it.

    Stateless and safe — the default for agent *tools*, where each tool call
    should be isolated. Cleanup happens even if execution raises.
    """
    with DaytonaSession() as session:
        return session.run_python(code, timeout=timeout)


def run_shell_ephemeral(command: str, timeout: int = 120) -> ExecResult:
    with DaytonaSession() as session:
        return session.run_shell(command, timeout=timeout)
