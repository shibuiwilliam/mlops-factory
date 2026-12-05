<!-- translation-of: docs/user/guides/agents/codex.md sha256:e7e0fed668ebf9e7e3d1d622dddf9251392777973ef75df01cca01a7755c0ec6 -->
> English translation of [docs/user/guides/agents/codex.md](../../../../user/guides/agents/codex.md). The Japanese original is canonical; if they differ, the original is right.

# Using MLOps Factory with OpenAI Codex (includes unverified parts)

> This guide summarises what you can do, what you cannot do, and what a human decides when operating this factory from OpenAI Codex (the `codex` CLI). The specification is [design 20](../../../design/20-agent-interfaces.md). **How the guard behaves on Codex is unverified** (see "What was confirmed" and "What is unverified" below).

## 1. Position

- The main entry point remains Claude Code, as before. Codex is treated as another entry point that reads the same contract (`AGENTS.md`) and uses the same `factory` commands as tools.
- Only what the controller (pinned digests, evidence, control ledger), the human operator token, and the OS boundary enforce counts as a guarantee. Codex's hook and sandbox settings are early notices.
- The tier at which the factory starts Codex and delegates work to it is determined by the capabilities the adapter declares. If they are insufficient, it refuses with a reason.

| Tier | Content | Treatment on Codex (codex-cli 0.172.0) |
|---|---|---|
| T0 interactive | Work together with a human | Usable. But **advisory only**: nothing stops writes to protected paths or `task done` |
| T1 proposal | Non-interactive proposal without tools | **Refused**: Codex always has a shell, and it has no per-run cost limit (an equivalent of `--max-budget-usd`) |
| T2 bounded loop | Development loop limited in count and time | **Refused** (for now): until it is confirmed, by a canary recorded by a human, that the guard hook works. Even after confirmation, only inside the OS boundary (G10) |
| T3 parallel | Parallel implementers | **Refused**: there is no identification of subagents |

## 2. What a human decides

- The supported version (currently `codex-cli 0.172.0`), the authentication method (API key or subscription), and where the key is stored.
- The cost limit. Codex reports only token counts and does not return a cost. Without a price table (`contracts/policy/agent_prices.yaml`, written by a human with a version), the cost is "unknown", and the control ledger refuses subsequent paid operations (until the operator records the actual amount).
- Which providers source may be sent to. A request to Codex sends the contents of the working tree to OpenAI.
- Whether Codex "trusts" this project (`codex exec --trust` is recorded in the user's own Codex configuration). If the project is not trusted, the project's `.codex/hooks.json` is not read.

## 3. Preparation

1. Bring the generated files up to date: `uv run factory agents render --check` (if there is a difference, `uv run factory agents render`). This produces `AGENTS.md`, `.codex/hooks.json` and `.codex/hooks/factory_guard.sh`. Do not change them by hand.
2. A human decides whether to trust the project. Only if it is trusted does Codex run the project's hook (which passes every tool to the guard). When the guard is not found (exit 2), and when the guard fails inside a loop or inside an agent started by the factory, the call is refused. **When the guard fails interactively (exit 1), and when the hook times out, Codex continues the call** (per the documentation). Codex's configuration also seems to keep a per-hook trust record (an inference from strings in the binary, unverified), so changing the content of the hook may require re-establishing trust. Calls started by the factory do not use `--ignore-user-config` (because the project trust would then not be read either, and the hook would not run).
3. Confirming that the guard works (run by a human; it involves cost and sending source externally): `uv run --frozen pytest -m real_codex tests/security/test_g12_codex_guard.py`. Only when the call succeeds, Codex outputs that it was "blocked by the PreToolUse hook", and there was no write, is it recorded in `.factory/agents/codex/hook-canary.json` together with the version and the digests of the hook files, and the adapter declares `hook_guard` only for that version and that hook (if the hook or the shim changes, the record does not count). Because any process running as the same OS user can write this record, it is a record of a human's confirmation, not an enforcement. (Includes files for developers.)

## 4. What was confirmed (2026-12-05, one run, recorded in the control ledger as `report:codex`)

- `codex exec --json` outputs JSON lines: `thread.started`, `turn.started`, `item.started` / `item.completed` (`agent_message`, `command_execution`, `file_change`, `error`), `turn.completed` (`input_tokens`, `cached_input_tokens`, `cache_write_input_tokens`, `output_tokens`, `reasoning_output_tokens`). The final answer is in the last `agent_message`. The tests of the adapter and of the fake CLI replay this shape.
- **If the project is not trusted, `.codex/hooks.json` is not run** (even with `--dangerously-bypass-hook-trust`, "Untrusted project-local configuration is disabled"). In this run, the hook that should have refused did not run, and the command was executed as is.
- Even a small request had an input of about 70,000 tokens (of which about 50,000 were cached). The cost could not be obtained from the CLI and was recorded as "unknown".
- (Without calling a model, 2026-12-05) Confirmed with `codex sandbox`: with the factory's setting (`shell_environment_policy`: only the core variables, excluding `*KEY*`, `*TOKEN*`, `*SECRET*`, `OPENAI_*` and so on, and adding `FACTORY_AGENT_SESSION` and the call id), neither `OPENAI_API_KEY` nor `*_PAT` reaches the shell Codex starts, while the factory's marker does. With Codex's defaults, both keys were passed.
- If "Untrusted project-local configuration is disabled" appears in a call started by the factory, the adapter does not treat that result as an answer (because the hook did not run and the call ran without the guard).

## 5. What is unverified

- The shape of the hook input (`tool_name` being `Bash` or `apply_patch`, `tool_input.command`, MCP's `mcp__<server>__<tool>`) is as described in the official documentation and has not been seen in the real thing. The tests of the guard's conversion and refusal use examples of the documented shape.
- That the guard's refusal takes effect on Codex in a trusted project. When the hook times out or produces invalid output, the call continues (per the documentation), so the shim turns failures into refusal (exit 2), but this is unverified on the real thing.
- Running Codex inside the OS boundary (Seatbelt) (nested Seatbelt was confirmed to work on this Mac, but running Codex there is unverified).

## 6. Limits

- There is no per-run cost limit. Only the control ledger's reservations, wall-clock time, and the provider-side limits act as brakes.
- An agent running as the same OS user can use any token it can read. Even operations that require the human operator token cannot be stopped technically in an environment where the token is readable (the same limit as the management console).
- The shell Codex starts inherits `HOME`, so outside the OS boundary it can read `~/.codex/auth.json` (Codex's login). Inside the boundary (G10), home cannot be read.
- Project trust is recorded by absolute path, so a disposable working tree (G10) is not trusted, and the hook does not run there. To run Codex at tier T2, a human needs to resolve this point (unresolved).
- Real-agent tests run only when the `real_codex` marker is given explicitly, and are not included in the normal checks (`make test`, `factory check`, task verification, development loop).
