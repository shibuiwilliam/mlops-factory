"""Agent-neutral operation surface (M15, ADR-0080, design 20).

- `guard`: the `factory.guard/v1` decision on one tool call of any coding agent;
- `claude_code`: Claude Code's hook input and output, translated to and from the guard.

Guarantees are what the controller or an OS boundary enforces; a guard is an early notice (design 20 §1). This
package is protected (the dev loop pins it) and shared (only the orchestrator edits it): G06.
"""
