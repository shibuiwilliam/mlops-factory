"""Environment markers of an agent session: with one set, a person's operations and decisions are refused.

A person's decision must never come from an agent session (it would let the agent drive its own approvals):
the operations of `approval.tokens`, the development loop's `human-resume` / `abandon`, `ops resolve` and the
factory loop's promotion refuse. Running the development loop is not refused (G05, the human's decision of
2026-12-01); its Claude child carries the markers. The markers:

- `FACTORY_AGENT_SESSION`: the agent-neutral marker (G05, ADR-0080). Every agent process the factory starts
  has to carry it, and an adapter for another agent sets it too.
- `FACTORY_CLAUDE_CHILD`: a process the factory started for Claude.
- `CLAUDECODE`: a Claude Code session.

A marker is a cooperative signal, not a boundary: a process of the same OS user can remove it. Kept apart from
`loops.dev` so product modules (operations, experiment, approval, the case driver) do not depend on the
development loop (K02).
"""

from __future__ import annotations

import os
from collections.abc import Mapping

AGENT_SESSION_ENV = "FACTORY_AGENT_SESSION"

ENV_REFUSALS: tuple[tuple[str, str], ...] = (
    (AGENT_SESSION_ENV, "1"),
    ("FACTORY_CLAUDE_CHILD", "1"),
    ("CLAUDECODE", "1"),
)

# the actor names the loops record themselves under: never the name of a person who decides (self-approval)
LOOP_ACTORS: tuple[str, ...] = ("dev-loop", "claude-loop", "experiment-loop", "ops-loop", "factory-loop")


def agent_session_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The markers set in `environ` (default: this process's), to hand on to a child process so that the child
    keeps refusing even when its environment is otherwise filtered."""
    env = os.environ if environ is None else environ
    return {var: value for var, value in ENV_REFUSALS if env.get(var) == value}


def agent_session_marker(environ: Mapping[str, str] | None = None) -> str | None:
    """The name of the first marker that is set in `environ` (default: this process's), else None."""
    return next(iter(agent_session_env(environ)), None)
