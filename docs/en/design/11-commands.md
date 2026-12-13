<!-- translation-of: docs/design/11-commands.md sha256:f632f5274ef6eed413f60d8466aca807bbe9cf1479347cc544c1cbec80c51453 -->
> English translation of [docs/design/11-commands.md](../../design/11-commands.md). The Japanese original is canonical; if they differ, the original is right.

# Command contract and handoff

> Split out of CLAUDE.md §12 (2026-11-14). Part of the canonical source of the purpose and constraints; the summary is in CLAUDE.md.

The following are public interfaces implemented by the tasks in `docs/dev/PLAN.md`, and they do not exist at present.

| Command | Promised behaviour |
|---|---|
| `make setup PROFILE=lite` | Builds the environment from this project's lock. Network use is explicit |
| `make doctor PROFILE=lite` | Diagnoses the machine model, dependencies, capacity, ports, device and the Claude CLI. Does not output secrets |
| `make check` | format/lint/type/schema/short unit and property checks. No network needed |
| `make fetch CASE=anomaly_demo` | Fetches only permitted public assets and turns them into a manifest |
| `make smoke CASE=anomaly_demo PROFILE=lite` | End-to-end check on a small fixture. Normally Claude is not needed |
| `make demo CASE=anomaly_demo PROFILE=lite` | Practises everything from training to local start-up on fetched real data / synthetic data |
| `make verify TASK=H01` | Checks the task's DoD and target scenarios and outputs evidence |
| `make loop TASK=U02` | Runs one bounded Claude development loop |
| `make stop` | Stops only the processes this Factory owns and saves the state |
| `make acceptance CASE=anomaly_demo` | Acceptance evaluation of a frozen candidate. A release permit is needed separately |

`CASE` and `--case` accept only the ids of the form `<case>_demo` (the default of `CASE` is anomaly_demo). An old name is refused with a message that names the new id (only `factory evaluation refreeze` reads both the old and the new names).

If there is a wait for human approval, `make demo` outputs the review URL and how to resume, and transitions to `waiting_human`. Waiting is not treated as a successful deployment. Running all six cases and acceptance by real human operation are done in the final task.

A handoff keeps the task ID, changes, commands run, exit codes, evidence references, unresolved issues and the next operation. The canonical sources of the implementation plan and acceptance scenarios are [PLAN.md](../../dev/PLAN.md) and `docs/dev/plan/`; the canonical source of task state is `tasks/<ID>.yaml`.

**Entry points added in M7 (implemented)**: `factory temporal start｜stop｜status｜worker｜run｜reconcile｜workflow` (`workflow` has `status` and `cancel`), `factory pipeline init｜run` (the execution platform is Temporal; `pipeline status` and `cancel` were not built), `factory tune run｜status｜records｜report` (`anomaly_demo` and forecast_demo only), `factory console serve｜openapi`, `factory console-check` and `factory console-e2e` (for development; `make console-check` and `make console-e2e` are the same), `factory batch submit｜purge-inputs` (run as a workflow). The asynchronous inference API (`/v1/jobs`) is provided only by a serving worker (`python -m mlops_factory.serving.worker`) started with `--jobs on`, and cannot be specified from `factory serve`. Entry points that are not implemented return an explicit nonzero. Details are in [m7-results](../../dev/report/m7-results.md) and [m7.md](../../dev/plan/m7.md).

**Entry points added in M11 (code exists; the verification record is `tasks/evidence/A06.json`)**: `factory quick run｜list｜show｜report`. Only dev evaluation of tabular data; not connected to acceptance evaluation, permits or deployment ([design 18](18-quick-modeling.md)). Exit codes: 0 success (including when `--resume` returns the result of a run that already succeeded), 1 input refused or run failed (with a `reason`; `not_ready` when `report` is run before the final evaluation), 3 outside the project (`outside_project`), 64 usage error (missing required option, out of range, missing column, combination, no such run), 73 the training lock cannot be taken (another training is running; the run location is not created), 75 stopped by the kill switch (state `stopped`; can be continued with `--resume`). The user's procedure is in [the quick guide](../user/guides/quick-modeling.md).


**Commands added in M15**

| Command | Content |
|---|---|
| `factory agents render [--check] [--force]` | Generates `CLAUDE.md`, `AGENTS.md`, the Codex hook, the OpenCode plugin and `opencode.json` from one canonical source (`src/mlops_factory/agents/instructions/contract.md`). `--check` fails on a diff and writes nothing. Generated files changed by hand are not overwritten without `--force` |
| `factory agents broker [--agent <名前>]` | Serves the broker's typed operations as MCP tools on stdio (G15). No person's operation is offered. `--agent` is the agent's name and is kept in the records |
| `factory loop run <ID> --agent claude\|codex\|opencode --isolation none\|worktree` | Chooses the agent and isolation of the development loop (defaults `claude` and `none`). Agents other than Claude Code need isolation and tier T2 capability |

**Entry points added in M17 and M18**

| Entry point | Content |
|---|---|
| `python -m mlops_factory.adapters.container.image build\|status\|remove [--group G]` | The image of the container ComputeRunner (V09). `build` builds it from the Linux arm64 resolution of `uv.lock` with hash checking (it uses the network for pulling the base image and for pip; a person runs it). `status` shows the ref and the digest, and `remove` deletes only objects that carry both this factory's label and its name prefix. There is no operation allowed to run in a container yet |
| `uv run python scripts/dev/doc_i18n.py status [--strict]` | For development (M18, K16). Lists the English editions and their state (`fresh`, `stale`, a problem), and checks that code blocks, inline code and URLs match the original and that links resolve. `--strict` also fails on `stale` and on missing English editions |

The S3-compatible ObjectStore (V07) and the remote and container ComputeRunners (V09, V12) have no commands; they are chosen in the composition root's settings that a person writes (`.factory/operator/object_store.yaml`, `.factory/operator/compute_runner.yaml`) (without the settings, the local ones as before). The re-pin of the evaluator and the independent recomputation (V11) are also Python functions; there is no `factory` command for them ([design 19](19-ports-and-plugins.md), [design 06](06-evaluation.md)).
