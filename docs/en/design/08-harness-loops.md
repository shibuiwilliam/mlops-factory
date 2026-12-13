<!-- translation-of: docs/design/08-harness-loops.md sha256:526fccd71a52d456eea21045d9891064e38159598edd221c69fa9bb047951e7a -->
> English translation of [docs/design/08-harness-loops.md](../../design/08-harness-loops.md). The Japanese original is canonical; if they differ, the original is right.

# Harness engineering and loop engineering

> Split out of CLAUDE.md §9 (2026-11-14). Part of the canonical source of the purpose and constraints; the summary is in CLAUDE.md.

The harness is the execution platform outside Claude Code, including documents, the environment, typed operations, constraints, checks, observability and failure replay. A loop is a mechanism that chooses the next action from observations, returns the result to the state, and stops. Prompts alone are not regarded as the implementation of either.

| Loop | Input → action → evidence | Conditions to end or return to a person |
|---|---|---|
| Development | task → implementation → fast checks, target scenarios, diff checks → fix | DoD met, at most 3 fixes, the same failure twice, time/cost limit, waiting for a specification decision |
| Experiment | hypothesis → budget reservation → training → dev evaluation → next hypothesis / freeze candidate | the profile's trial limit, 3 times without improvement, training impossible, acceptance application limit |
| Operation | replay events, drift, matured labels → diagnosis → repair/review/retraining proposal | unknown cause, insufficient labels, operation outside permissions, stop, improvement item already issued |
| Factory improvement | failure trace → harness change candidate → comparison on fixed regression tasks | worse checks, cost overrun, insufficient regression tasks. Promoted as a version separate from the product evaluator |

In principle Claude Code runs one task at a time, sequentially. Long-running state is kept in SQLite and does not depend on the conversation history or on whether automatic continuation is used. `planned → reserved → running → succeeded/failed/cancelled/lost` is the job state; the states of experiments, evaluations and deployments are managed separately.

Budget reservations and state transitions are committed with short SQLite transactions and unique keys, and inconsistencies with process start-up and MLflow records are recovered by an outbox and reconciliation. A retransmission with the same content for an idempotency key returns the same job ID; different content gives 409. Leases, heartbeats and PID start times are recorded, so that unknown processes are not killed by mistake after the Mac restarts. Losing the response after execution does not cause training to be started twice automatically.

Stopping an experiment does not wait for an LLM's judgement. A supervising process checks wall time, the RSS of the child processes, storage and cancellation, and performs SIGTERM, a grace period, SIGKILL, isolation of artifacts and budget settlement. Because the memory check is polling, it cannot fully prevent a momentary excess over the limit or an OOM stop by the OS. CPU time, wall time and external LLM cost are distinguished.

Claude Code is called from an adapter that specifies print mode, structured output, permitted tools, and limits on turns, time and cost. At start-up the version/help of the real CLI is checked. `--max-budget-usd` is the client's estimate and not a strict limit on the billed amount, so the parent controller also has a cross-session budget and a margin. [CLI reference](https://code.claude.com/docs/en/cli-reference)

`SessionStart` restores the task and remaining budget, `PreToolUse` checks the operation, path and contract, `PostToolUse` records result references, `PostToolUseFailure` records execution failures, and `Stop` reconciles the completion evidence. Results these hooks cannot capture, such as input refusal before execution or interruption, are captured on the adapter/controller side. Hooks are short, and hooks do not recursively start training or Claude. `stop_hook_active` is taken into account to prevent infinite continuation. Hooks are auxiliary, and important constraints are also checked on the execution controller side. [Hooks reference](https://code.claude.com/docs/en/hooks)

**Changes to the experiment loop added in M7 (implemented)**: trials of the experiment loop are run one at a time as a pipeline workflow (Temporal). Parameter search (Optuna) is for anomaly_demo and forecast_demo only, and Optuna chooses the point within the range (N02). Stopping (3 times without improvement, the profile limit, cancellation) and the budget are decided by the existing controller. Details are in [15-orchestration-and-tuning](15-orchestration-and-tuning.md).


**M15: choosing and isolating the agent (G10, G14)**

- The development loop chooses the agent and the isolation with `factory loop run <ID> --agent claude|codex|opencode --isolation none|worktree`. The defaults are `claude` and `none`, which behave the same as up to M14.
- With `--isolation worktree`, a disposable working tree (a copy of the source only) is created for each call, and the agent runs inside an OS boundary (macOS Seatbelt; only when the canary passed). The controller takes in the verified bytes in two stages only when the diff is within the permission and outside the protected paths (if even one falls outside, nothing is taken in and it waits for a person). If any process remains, nothing is taken in.
- Agents other than Claude Code run only with `--isolation worktree`, and only when the adapter's capability reaches tier T2 ([design 20](20-agent-interfaces.md) §4). If it does not, it does not start, as `agent_refused` with a reason. The call records (`claude_started`, `claude_result`; the names are not changed) keep `agent` and `agent_version`. Records from before G14 do not have them and are read as Claude Code.
- Codex and OpenCode cannot be chosen as the proposer of the experiment loop (proposing is tier T1, and requires a run without tools and a per-call cost limit). The comparison in the factory-improvement loop is only of Claude Code arms.
- Limit: the fast checks and scenarios after taking in run outside the boundary, so tests written by the agent run during that time in an environment with permissions.
