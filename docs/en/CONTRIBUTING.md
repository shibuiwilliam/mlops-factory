<!-- derived-from: DEVELOPMENT.md sha256:6f1e3184fce39c6f812b3af66c088801c8799593b65786151b6cdf12358e82ec -->
> Derived from [DEVELOPMENT.md](../../DEVELOPMENT.md) (Japanese, canonical).

# Contributing to MLOps Factory

This is a short guide for people (and Claude Code) who change MLOps Factory itself. It is derived from the developer README ([English edition](DEVELOPMENT.md)) and §2 of the development contract [CLAUDE.md](../../CLAUDE.md). Where this guide and those documents differ, they are right. If you only want to *use* MLOps Factory, start from the [README](../../README.en.md) instead.

## Work is task-driven

- Every unit of work is a task defined in `tasks/<ID>.yaml`: its inputs, completion conditions (definition of done), verification commands, the paths it may edit (`allowed_paths`) and its `status`.
- The canonical state of a task is the `status` field of `tasks/<ID>.yaml`, and its evidence of completion is `tasks/evidence/<ID>.json`. "Done" in a conversation is not grounds for anything. Do not report anything unimplemented as implemented or measured.
- Before starting, read CLAUDE.md, [docs/dev/PLAN.md](../dev/PLAN.md), the latest handoff in [docs/dev/handoff/](../dev/handoff/), the target task (`tasks/<ID>.yaml` and the milestone plan in [docs/dev/plan/](../dev/plan/)) and the target code. Choose one unfinished task whose dependencies are satisfied.
- Only this directory is subject to change; do not revert uncommitted changes of other projects ([ADR-0001](../dev/adr/0001-project-boundary-and-storage.md)).

## The steps of one task

1. Make the inputs, outputs, invariants and verification method clear first, and implement the smallest end-to-end path. Check the data and the split before training.
2. Run the checks for your change and keep machine-readable evidence: `make verify TASK=<ID>` runs only the acceptance scenarios and the task's own tests, and saves the evidence. Do not treat failures, things not run, or skips as success. Do not read its exit code through a pipe such as `| tail`; a pipe hides the exit code.
3. Turn a failure into a reproduction case, cause, fix and regression check. Do not retry the same failure endlessly ([failure-regression](../dev/runbooks/failure-regression.md)).
4. Record completion only after the acceptance conditions and the evidence agree: `uv run factory task done <ID>` refuses when the evidence is missing.
5. Before moving to the next task, leave a handoff in `docs/dev/handoff/`: task ID, changes, commands run, exit codes, evidence references, open issues and next actions.

## Parallel work: claim and allowed paths

- `uv run factory task plan` builds batches of tasks whose dependencies and `allowed_paths` do not collide. One implementer subagent ([factory-implementer](../../.claude/agents/factory-implementer.md)) runs per task.
- An implementer first runs `factory task claim <ID>`. A claim is exclusive per task. The hook then refuses writes outside the task's scope and to shared files (task definitions, CLI, lock, contracts, interfaces), as well as `verify` and `done`.
- The main session integrates shared files and runs `verify` → `done` one task at a time, while editing has stopped. Details: [ADR-0014](../dev/adr/0014-parallel-subagents.md) and the [parallel development runbook](../dev/runbooks/parallel-development.md).
- The hook is auxiliary; important constraints are also checked on the controller side.

## Test tiers

| Tier | Location |
|---|---|
| fast | `tests/unit`, `tests/property` (included in `make check`) |
| process | `tests/integration` |
| scenario | `tests/scenarios` (fault injection) |
| security | `tests/security` |

- A task's verify runs only its acceptance scenarios and its own tests; the full run belongs to the milestone's regression task T0n ([ADR-0033](../dev/adr/0033-task-scoped-verification.md)).
- Real network (`network`), real Claude (`real_claude`, which costs money), real Codex and OpenCode (`real_codex`, `real_opencode`, which cost money and send source) and Docker (`isolated`) run only when given explicitly with `-m`.
- `isolated` covers the isolated profile and the container ComputeRunner; it needs Docker Desktop and the image built from the Linux arm64 resolution of `uv.lock` (`uv run python -m mlops_factory.adapters.container.image build`). Without them those tests fail; they do not skip.
- The real S3 and real remote round trips are `network`-only: a person sets the `FACTORY_S3_TEST_*` or `FACTORY_REMOTE_TEST_*` variables (secret names, never credentials) and selects `-m network`.
- Run the regression task alone, while editing has stopped, on a quiet machine. Its verify deadline is 3600 seconds (1800 seconds for other tasks; [ADR-0075](../dev/adr/0075-regression-verify-deadline.md)). Editing files outside `tasks/**`, `docs/dev/plan/status.md`, `docs/dev/handoff/**` and `docs/dev/report/**` after it has passed requires re-running it ([ADR-0064](../dev/adr/0064-final-acceptance-tooling.md)). Finalise a milestone's documents, and their English editions, before its regression task.

## Agent instructions

- `CLAUDE.md` and `AGENTS.md` are generated: change `src/mlops_factory/agents/instructions/contract.md` and run `uv run factory agents render` (`--check` confirms they agree). Do not edit `CLAUDE.md` directly.
- The hook's decisions come from one guard, `factory.guard/v1` (`src/mlops_factory/agents/guard.py`). It is strict inside the development loop and in agents the factory started, and advice elsewhere; it is not a guarantee. `uv run factory agents broker` serves typed operations as MCP tools, never a person's operation ([ADR-0080](../dev/adr/0080-agent-neutral-operation.md)).

## Protected paths

- `tasks/`, `contracts/`, `.claude/`, `src/mlops_factory/{evaluation,policy,harness,control}/` and `assets/audit-exceptions.yaml` are protected paths. Do not move them.
- Evaluation criteria, approval policies, protected evaluators and budget limits must not be changed to make an experiment candidate pass. A development task that changes them creates a new version and an independent acceptance check, and does not retroactively rewrite the evidence of existing experiments. Record changes to the detailed design in [docs/dev/adr/](../dev/adr/) with the reason and verification.
- Some files are pinned by the digest of their bytes. A pinned file may change only after a recorded human decision: the main session adds its exact sha256, its `task` and its `decision` to `contracts/pins/accepted-changes.yaml`, and `tests/unit/test_accepted_pins.py` checks the table (a stale entry fails).

## Documents and their English editions

- The Japanese documents are canonical; the English editions are in `README.en.md` and `docs/en/` ([ADR-0081](../dev/adr/0081-english-documents-and-comments.md)).
- When you change a Japanese document, change its English edition and update the sha256 in its first line (`shasum -a 256 <original>`). A change to `DEVELOPMENT.md` also updates the digest of this guide.
- `uv run --frozen python scripts/dev/doc_i18n.py status` lists every edition and its state; `--strict` also fails on stale and missing editions.

## Human decisions

- A human settles the objective, loss assumptions, data rights, criteria changes and deployment permission. An agent's self-approval is refused.
- Installing Node and npm, Homebrew's libomp and the Playwright Chromium, and running `make console-setup` and `make console-browser`, are done by a human.
- Committing is listed as a human decision in CLAUDE.md.

## Other constraints

The constraints to keep at all times are summarised in §3 of CLAUDE.md and in the "Constraints to keep" section of the [developer README](DEVELOPMENT.md#constraints-to-keep). Among them: no raw SMS, images, customer histories or evaluation labels in prompts or tool output; no arbitrary pickle / joblib or `trust_remote_code`; no secrets in Git, MLflow, manifests or transcripts.
