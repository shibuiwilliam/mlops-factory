<!-- translation-of: docs/user/guides/agents/opencode.md sha256:4505a82d846bc8f42a9743252de5799454ddd954fdba18eba9d2159a15cd75eb -->
> English translation of [docs/user/guides/agents/opencode.md](../../../../user/guides/agents/opencode.md). The Japanese original is canonical; if they differ, the original is right.

# Using MLOps Factory with OpenCode (unverified)

> This guide summarises what you can do, what you cannot do, and what a human decides when operating this factory from OpenCode (the `opencode` CLI). The specification is [design 20](../../../design/20-agent-interfaces.md). **OpenCode was not installed in this work** (the requester's decision, 2026-12-05). Everything written here about how things behave on OpenCode is **unverified**.

## 1. Position

- **OpenCode is not a sandbox.** The official documentation states that the shell "runs with the user's file, process and network permissions", and the default permissions allow almost everything. The factory therefore starts OpenCode **only inside a verified OS boundary (the G10 Seatbelt)**. If there is no boundary, or the boundary's canary does not pass, every tier is refused (the adapter always requires `read_deny`, `write_confinement` and `network_block`).
- Only what the controller (pinned digests, evidence, control ledger), the human operator token, and the OS boundary enforce counts as a guarantee. The guard via a plugin is an early notice.
- OpenCode reads the same contract (`AGENTS.md`). If a directory has `AGENTS.md`, it takes precedence over `CLAUDE.md`. When the factory starts it, `OPENCODE_DISABLE_CLAUDE_CODE=1` keeps it from reading the skills in `.claude`. (Includes files for developers.)

| Tier | Treatment on OpenCode, including differences from Codex |
|---|---|
| T0 interactive | Usable. But **advisory only**: nothing stops writes to protected paths or `task done` (OpenCode is not a sandbox) |
| T1 proposal | **Refused**: there is no tool-less run and no per-run cost limit, and the OS boundary is also required |
| T2 bounded loop | **Refused** (for now): until it is confirmed, by a canary recorded by a human, that the plugin guard works. Even after confirmation, only inside the OS boundary |
| T3 parallel | **Refused**: there is no identification of subagents |

## 2. What a human decides

- Whether to install it, and the supported version (the shape of the configuration and plugins differs between version series: 1.x uses `filePath`, `bash`, `permission`; 2.x uses `path`, `shell`, `permissions`). This factory's plugin and conversion accept both sets of names, but behaviour is unverified on either series.
- Which provider keys to pass (by default the adapter passes no keys; it passes only the ones a human chose with `key_env`), the cost limit, and which providers source may be sent to. For calls started by the factory, the locations of OpenCode's configuration and data (saved login) are set to an empty directory per call, so it reads neither plugins or MCP servers from the global configuration nor the saved login (unverified).
- `share` (the feature that turns a session into a public link) is set to `"disabled"` in `opencode.json`. Do not change it.

## 3. Preparation

1. Bring the generated files up to date: check with `uv run factory agents render --check`, and if there is a difference, run `uv run factory agents render`. This produces `AGENTS.md`, `opencode.json` (`share: "disabled"`) and `.opencode/plugins/factory-guard.js`. Do not change them by hand.
2. Before a tool call, the plugin asks the factory's guard (`python -I -m mlops_factory.agents.opencode`), and throws an exception to stop the call in any of these cases: refusal, the guard does not run, the answer cannot be read, or the guard is not found. This behaviour is tested with Node, but is unverified inside OpenCode.
3. Confirming that the guard works (run by a human after choosing a version and installing it): `uv run --frozen pytest -m real_opencode tests/security/test_g13_opencode_guard.py`. Right now OpenCode is not installed, so this test is written to fail with "not run". Only a version whose refusal was confirmed is recorded in `.factory/agents/opencode/plugin-canary.json`, and the adapter declares `hook_guard` only for that version. (Includes files for developers.)

## 4. What is unverified

- The input of the plugin's `tool.execute.before` (`input.tool`, `output.args`), and refusal by exception. The page on how to write plugins could not be fetched (2026-12-05).
- How OpenCode behaves when **loading a plugin fails** (not in the documentation). If the failure is silently ignored, it is the same as having no guard. Therefore `hook_guard` is not declared unless there is a canary record.
- The shape of the output of `opencode run --format json` (the `text` and `step_finish` parts, tokens and cost). The adapter reads it defensively and treats the cost as "unknown" if it is absent.
- How OpenCode behaves inside a nested sandbox.
- Whether calls to MCP tools and subagents (`task`) reach `tool.execute.before`. Whether other plugins can change the arguments after this factory's plugin has checked them (the plugin order is not in the documentation).
- Whether `opencode run` treats what follows `--` as the body of the request. Whether the `share` key is effective in 2.x configuration, and whether OpenCode refuses to start when there is an unknown key.
- Whether OpenCode writes plugin dependencies (`.opencode/package.json`, `node_modules` and so on) at startup. If it writes them in the working tree, the whole import is refused as a change to a protected path.
- The body of the request is passed as an argument, so it is visible from `ps` by the same user, and requests over 128 KiB are refused.

## 5. Limits

- The cost OpenCode reports is an estimate from the provider's price table. When there is no report, it is "unknown", and the control ledger refuses subsequent paid operations.
- An agent running as the same OS user can use any token it can read (the same limit as the management console).
- Real-agent tests run only when the `real_opencode` marker is given explicitly, and are not included in the normal checks.
