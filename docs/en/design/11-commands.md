<!-- translation-of: docs/design/11-commands.md sha256:81ea2baf36a455045c7e81ecefa37560debce1bdf55210ca76652438890ffd22 -->
> English translation of [docs/design/11-commands.md](../../design/11-commands.md). The Japanese original is canonical; if they differ, the original is right.

# Command contract and handoff

> Split out of CLAUDE.md §12 (2026-11-14). Part of the canonical source of the purpose and constraints; the summary is in CLAUDE.md.

The following are public interfaces implemented by the tasks in `docs/dev/PLAN.md`, and they do not exist at present.

| Command | Promised behaviour |
|---|---|
| `make setup PROFILE=lite` | Builds the environment from this project's lock. Network use is explicit |
| `make doctor PROFILE=lite` | Diagnoses the machine model, dependencies, capacity, ports, device and the Claude CLI. Does not output secrets |
| `make check` | format/lint/type/schema/short unit and property checks. No network needed |
| `make fetch CASE=anomaly` | Fetches only permitted public assets and turns them into a manifest |
| `make smoke CASE=anomaly PROFILE=lite` | End-to-end check on a small fixture. Normally Claude is not needed |
| `make demo CASE=anomaly PROFILE=lite` | Practises everything from training to local start-up on fetched real data / synthetic data |
| `make verify TASK=H01` | Checks the task's DoD and target scenarios and outputs evidence |
| `make loop TASK=U02` | Runs one bounded Claude development loop |
| `make stop` | Stops only the processes this Factory owns and saves the state |
| `make acceptance CASE=anomaly` | Acceptance evaluation of a frozen candidate. A release permit is needed separately |

If there is a wait for human approval, `make demo` outputs the review URL and how to resume, and transitions to `waiting_human`. Waiting is not treated as a successful deployment. Running all six cases and acceptance by real human operation are done in the final task.

A handoff keeps the task ID, changes, commands run, exit codes, evidence references, unresolved issues and the next operation. The canonical sources of the implementation plan and acceptance scenarios are [PLAN.md](../../dev/PLAN.md) and `docs/dev/plan/`; the canonical source of task state is `tasks/<ID>.yaml`.

**Entry points added in M7 (implemented)**: `factory temporal start｜stop｜status｜worker｜run｜reconcile｜workflow` (`workflow` has `status` and `cancel`), `factory pipeline init｜run` (the execution platform is Temporal; `pipeline status` and `cancel` were not built), `factory tune run｜status｜records｜report` (anomaly and forecast only), `factory console serve｜openapi`, `factory console-check` and `factory console-e2e` (for development; `make console-check` and `make console-e2e` are the same), `factory batch submit｜purge-inputs` (run as a workflow). The asynchronous inference API (`/v1/jobs`) is provided only by a serving worker (`python -m mlops_factory.serving.worker`) started with `--jobs on`, and cannot be specified from `factory serve`. Entry points that are not implemented return an explicit nonzero. Details are in [m7-results](../../dev/report/m7-results.md) and [m7.md](../../dev/plan/m7.md).

**Entry points added in M11 (code exists; the verification record is `tasks/evidence/A06.json`)**: `factory quick run｜list｜show｜report`. Only dev evaluation of tabular data; not connected to acceptance evaluation, permits or deployment ([design 18](18-quick-modeling.md)). Exit codes: 0 success (including when `--resume` returns the result of a run that already succeeded), 1 input refused or run failed (with a `reason`; `not_ready` when `report` is run before the final evaluation), 3 outside the project (`outside_project`), 64 usage error (missing required option, out of range, missing column, combination, no such run), 73 the training lock cannot be taken (another training is running; the run location is not created), 75 stopped by the kill switch (state `stopped`; can be continued with `--resume`). The user's procedure is in [the quick guide](../user/guides/quick-modeling.md).


**Commands added in M15**

| Command | Content |
|---|---|
| `factory agents render [--check] [--force]` | Generates `CLAUDE.md`, `AGENTS.md`, the Codex hook, the OpenCode plugin and `opencode.json` from one canonical source (`src/mlops_factory/agents/instructions/contract.md`). `--check` fails on a diff and writes nothing. Generated files changed by hand are not overwritten without `--force` |
| `factory loop run <ID> --agent claude\|codex\|opencode --isolation none\|worktree` | Chooses the agent and isolation of the development loop (defaults `claude` and `none`). Agents other than Claude Code need isolation and tier T2 capability |
