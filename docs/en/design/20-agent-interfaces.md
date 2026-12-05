<!-- translation-of: docs/design/20-agent-interfaces.md sha256:b92d23fd41d06dc03305eacdb1f5d063326361690d0fd4a5603b0a61d35149da -->
> English translation of [docs/design/20-agent-interfaces.md](../../design/20-agent-interfaces.md). The Japanese original is canonical; if they differ, the original is right.

# 20. An agent-neutral operating surface (Claude Code, OpenAI Codex, OpenCode)

> **This document is a specification and does not claim an implemented state.** Written on 2026-11-30 based on [ADR-0080](../../dev/adr/0080-agent-neutral-operation.md). The canonical source of the implementation status is `tasks/<ID>.yaml` and `tasks/evidence/<ID>.json`. The features of the other agents come from a survey of their official documentation and were not confirmed by running them.

## 1. Principles

1. Only what the controller (control ledger, policy, verification) or an OS boundary enforces counts as a guarantee. Hooks and an agent's permission settings are early notifications.
2. When an agent's capability is insufficient, it is not silently run with a weaker guarantee; it is refused and the reason is shown.
3. Past evidence and saved names are not rewritten.

## 2. Current guarantees and what they depend on

| Guarantee | What is enforced independently of the agent | What depends on Claude Code |
|---|---|---|
| Edit scope of a subagent | Exclusive, non-overlapping claims. Before `task done`, the files changed since the time of the claim are matched against the claim (G15; changes outside it are refused, or acknowledged with a record) | Restriction of writes (hook; the shell can bypass it) |
| `verify` and `done` only by the main session | the evidence passing and the source matching | restriction of who can call them (hook) |
| Writes to protected paths (interactive) | none (detected afterwards by digests and git) | only some, such as `.factory` |
| Protected paths (development loop) | pinned digests and diff checks (detection) | prevention (hook, sandbox) |
| Refusing reads of the operator's area and the holdout | none for the same OS user | the settings' deny and the hook (file tools) |
| permit | token and role | independent. `permit actor-add` is authenticated with a human token except for the first registration (G05) |
| Clearing the CLI kill switch, acceptance evaluation, human judgements in the development loop | the human operator token (G05; a token the same user can read can be used; the console does not authenticate) | refused when the child-process mark is present |
| `task done` | **no authentication** | only an operational promise |
| Budget, time and stopping (loop) | the control ledger's reservations and stopping processes | the per-call cost limit and the cost values come from the CLI |

## 3. Layers

```text
指示の正本 ──生成──▶ CLAUDE.md / AGENTS.md / .claude / .codex / .opencode
agent の tool 呼び出し ──translator──▶ factory.guard/v1 ──▶ allow | deny(理由)
controller ──▶ adapter(probe・build・parse) ──▶ supervisor(process・時間・停止) ──▶ agent CLI
                        └──▶ UsageRecord ──▶ 台帳の予算
```

### 3.1 The canonical instructions and generation

- There is one agent-neutral contract, and `factory agents render` generates the files for each agent. `--check` fails if there is a diff.
- AGENTS.md is kept well below Codex's total limit of 32 KiB (target: under 16 KiB). The 120-line limit of `CLAUDE.md` is kept.
- The generated files and settings (`AGENTS.md`, `.codex/`, `.opencode/`, `.agents/`, `opencode.json`) and the code of the guard and plugins (`src/mlops_factory/agents/`, `plugins/`) are put in the protected paths and shared paths.

### 3.2 The guard protocol (`factory.guard/v1`)

Input (proposal): `{agent, event, tool_kind: read|write|patch|shell|network|mcp|unknown, paths[], command, session_id, subagent_id}`. Output: `allow` or `deny(reason)`.

- The hook settings pass every tool (including unknown ones such as MCP) to the guard. The current Claude Code settings target only some tools (the change is made by a person).
- A translator per agent turns tool names and inputs into a common shape (Codex's `apply_patch` reads paths from the patch body; OpenCode calls Python from a plugin and raises an exception on refusal and on failure).
- **Inside the loop, unknown tools, unreadable inputs and guard failures are refused.** In interactive use, it is stated explicitly that it is only advisory.
- At start-up, an operation that should be refused (a canary) is tried, to confirm that the hook actually works. If it does not, that tier is not allowed.

### 3.3 Adapter and supervisor

- `probe() -> Capabilities`, `build(request) -> argv・env・stdin・config`, `parse(output) -> 構造化した結果・使用量・費用・費用の出所・失敗の分類`.
- Capabilities: result schema, running without tools, a cost limit, usage reporting, read refusal, write confinement, network blocking, hooks and their behaviour on failure, subagent identification, and settings separation. If they are insufficient for the request, it is not called.
- The supervisor (stopping the process group, call id, remaining processes, time limit) is extracted from the current `claude_adapter` and made common (the module path is kept).
- The child's environment variables are an allow-list. An agent's key is passed only to calls of that agent.

### 3.4 Usage and budget

`UsageRecord {input, cached_input, output, reasoning, usd, source: cli_estimate | price_table | unknown}`. The price table is a versioned file held by a person. When the cost is unknown, the next paid operation is refused as before. There is a budget per agent and an overall limit.

### 3.5 Isolation

- A disposable worktree per run (not containing the operator's area or data). The controller takes in the diff only when it is within the permission and outside the protected paths.
- An OS boundary (the agent's sandbox, or a container/VM held by the Factory) makes the main `.factory`, the holdout and credentials unreadable, and refuses network other than the route to the model API. **For OpenCode, wrapping the whole process is mandatory.**
- The agent is not allowed to write the control ledger directly. It goes through typed operations (a broker; MCP or a socket). Human operations are not included.

## 4. Tiers

| Tier | What it can do | Required conditions |
|---|---|---|
| T0 interactive | working together with a person | generating the instructions. Stated explicitly that the guarantee is advisory only |
| T1 proposal | non-interactive, no tools, an empty directory | the adapter's capabilities (schema, usage), a cost limit |
| T2 limited loop | a development loop limited in count and time | authentication of human operations, the guard, a worktree, an OS boundary |
| T3 parity with parallel and interactive use | parallel implementers | a broker of typed operations, subagent identification |

## 5. Checks

- `real_codex` and `real_opencode` are registered as markers for explicit runs, and added to every exclusion condition of the normal checks, verify, and the development loop's checks.
- A fake CLI per agent (replaying versioned event fixtures), and one parametrized conformance test (normal, broken JSON, schema violation, no usage, timeout, child and resident processes, missing flags, hook disabled).
- The guard's decisions are confirmed from golden fixtures of hook inputs. Tests of diffs of the generated files. A sandbox canary that does not call a model has an explicit marker.
- Real agents run only when `real_codex` or `real_opencode` is specified explicitly, with the cost limit in the control ledger. They are not included in the normal checks.

## 6. Unverified

The shape of Codex's and OpenCode's hook inputs, part of their behaviour on failure, nested sandboxes, loopback inside the sandbox and the cache of `uv`, non-interactive exit codes, and OpenCode's stable release series are unverified (to be confirmed first in G07 and G10).

## 7. Implementation record (M15, 2026-12-05)

This section records where the implementation is and what was changed from §1 to §6. The canonical source of the state is `tasks/<ID>.yaml`, and the results are in [m15-results.md](../../dev/report/m15-results.md).

- Location: `src/mlops_factory/agents/` (`guard.py`, `claude_code.py`, `claude_code_adapter.py`, `adapter.py`, `supervisor.py`, `usage.py`, `worktree.py`, `render.py`, `codex.py`, `opencode.py`, `broker.py`, `mcp_broker.py`), `src/mlops_factory/isolation/agent_boundary.py`, `src/mlops_factory/loops/dev.py` (`--agent`, `--isolation`).
- Tier requirements (`TIER_REQUIRES` in `agents/adapter.py`): T1 needs a structured answer, no tools, usage and a per-call cost limit. T2 needs a structured answer, usage and the guard, plus read refusal, write confinement and network blocking added by the OS boundary. T3 needs T2 and subagent identification. Boundary capabilities are added only by a boundary whose canary passed (not by the agent's hooks or settings).
- Confirmation that the guard hook works (the canary of §3.2) was made the record of a person's run of `real_codex` and `real_opencode` (bound to the version and the digest of the hook file). An automatic canary at every start-up is not done, because it involves cost and external transmission.
- "A sandbox canary that does not call a model has an explicit marker" in §5 was not adopted. The boundary canary uses only loopback and local files, with no cost and no external transmission, so it runs in the normal checks and is not skipped.
- Isolation in §3.5: `.claude`, `.codex`, `.opencode` and `.venv` inside the working tree are read-only inside the boundary. The agent's state is in a dedicated dir per call (`CLAUDE_CONFIG_DIR`, OpenCode's XDG). The fast checks and scenarios after taking in run outside the boundary (a limit).
