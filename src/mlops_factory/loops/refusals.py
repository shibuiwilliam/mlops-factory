"""Environment markers that make a loop refuse to run (shared by the development loop and the product loops).

A loop must never run inside a Claude session (it would let the agent drive its own approvals):
`FACTORY_CLAUDE_CHILD` marks a process the factory started for Claude, `CLAUDECODE` marks a Claude Code
session. Kept apart from `loops.dev` so product loops (operations, experiment) do not depend on the
development loop (K02).
"""

from __future__ import annotations

ENV_REFUSALS: tuple[tuple[str, str], ...] = (("FACTORY_CLAUDE_CHILD", "1"), ("CLAUDECODE", "1"))
