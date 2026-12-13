<!-- translation-of: docs/user/guides/advanced.md sha256:cb43bda7b8f22146a79e969e8954a0f93d5e769fa3eaeb18adff7bd99615c8a6 -->
> English translation of [docs/user/guides/advanced.md](../../../user/guides/advanced.md). The Japanese original is canonical; if they differ, the original is right.

# Advanced use (Temporal, search, tabular models, batch, asynchronous inference, management console, deployment, operations)

These are procedures for people who have gone through the basic procedure ([Getting started](getting-started.md)) and the [samples](samples.md), and want to use individual features in depth. Each section is written in the order "purpose, prerequisites, commands, expected results, pitfalls".

> [!IMPORTANT]
> These are procedures for verification. Do not use them for production transactions, equipment, medical care, or actions against individuals. The deployment permit, the thresholds of acceptance evaluation, and the loss assumptions are **decided by a human**. Claude Code does not act on their behalf.

## 0. Marks and the scope of the records

The marks are the same as in the guides for the [management console](console.md), [search](tuning.md) and [Temporal](../runbooks/temporal.md).

| Mark | Meaning |
|---|---|
| ◎ | A repository test, or the result of a recorded check, actually ran that command or the same path |
| ○ | A hands-on check for users, or an earlier record (such as the M2–M5 records), states that the command was actually run. It has not been re-run by repository tests. The source of the record is shown in the table. The hands-on check was done on 2026-11-22 (for developers: [M7 hands-on check](../../../dev/report/m7-usage-check.md)) |
| △ | Described only from the code and `--help`; there is no record of running it. Cases where only a check of the mechanism (a test) exists are also included here. The reason is given alongside (needs the network, needs acceptance evaluation or deployment, costs money, and so on) |

The scope of the records (an important premise):

- The ○ records were made with a **fixture project of synthetic data** (a small synthetic project). `pipeline run` on real data obtained with `make fetch`, acceptance evaluation, successful deployment, rollback, A/B and drift check are **unverified** (△).
- Commands that use the network, such as `make setup` and `make fetch`, are outside the scope of these records.
- Time values are rough figures on a shared Mac (Apple M5 Max, 128 GiB).
- The case IDs are anomaly_demo and so on. The old names (such as `anomaly`) are refused as input ([per-case guides](cases/README.md)). The ○ records include runs made under the old names before the rename. The case names in the commands and in the output were rewritten to the new IDs, but these are not records of runs under the new IDs.

## Usable agents and tiers

The work the factory starts and delegates is divided into tiers (T0 interactive, T1 proposal, T2 bounded loop, T3 parallel), and which tier can be delegated is determined by the agent's capabilities (structured answers, usage reporting, guard, OS boundary and so on). If they are insufficient, it refuses with a reason ([design 20](../../design/20-agent-interfaces.md)).

| agent | Tiers that can be delegated | Guide |
|---|---|---|
| Claude Code | T0–T3 (the main entry point. T1 proposals are made by the current proposer and are outside the judgement of the adapter's capabilities (tool-less run). The T2 and T3 judgements pass inside the OS boundary) | This document |
| OpenAI Codex | T0 only (advisory. How the guard behaves is unverified) | [codex.md](agents/codex.md) |
| OpenCode | T0 only (advisory. Not a sandbox. Not installed in this factory) | [opencode.md](agents/opencode.md) |

What you cannot do: proposals (T1), bounded loops (T2) and parallel work (T3) cannot be delegated to Codex or OpenCode. Until a human decides the version, confirms by running it that the guard works, and records that, the factory refuses them on the grounds of insufficient capabilities. When Codex or OpenCode is used interactively, `AGENTS.md` is the contract, and nothing stops writes to protected paths (advisory only).

Choosing the agent in a development loop: `uv run factory loop run <ID> --agent codex --isolation worktree`. Agents other than Claude Code run only inside a disposable working tree and the OS boundary, and only when the tier T2 capabilities are all present. If they are not, it does not start and shows the missing capabilities.

## 1. Running training with Temporal (resident, resume, check)

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record with real Claude)**

Template: "Keep the workflow engine (Temporal) resident, train the equipment anomaly detection case, and report whether it ran to the end and which steps ran and which were reused. When stopping, stop the side that executes work first, then the engine itself."

**Purpose**: `pipeline run` and `temporal run` run training as a Temporal workflow. If the server and worker are kept resident, you can start and check the same request any number of times, and if it stops midway it can resume from where it left off.

**Prerequisites**:

- The `temporal` CLI (confirmed with Homebrew's 1.6.1; `brew install temporal`) is on PATH. Without it, it stops with `temporal_missing`. The Factory neither fetches nor installs it.
- Free ports (by default gRPC 17233, UI 17234). The defaults 7233 and 8233 are not used, because Docker and others often use them.

### 1.1 Training with resident processes

```bash
uv run factory temporal start
uv run factory temporal worker --detach
uv run factory temporal status
uv run factory temporal run anomaly_demo
```

| Command | Mark | Basis and notes |
|---|---|---|
| `uv run factory temporal start` | ◎ | Starts on 17233 and 17234. If it is already running, it does nothing and succeeds |
| `uv run factory temporal worker --detach` | ◎ | Starts the worker in a separate session. The log is `worker.log` |
| `uv run factory temporal status` | ◎ | Shows running, stopped, stale or unknown, the pid, the ports and the RSS |
| `uv run factory temporal run anomaly_demo` | ◎ | Starts the workflow of one case and waits for the result. Needs a worker. Without a worker it is refused without waiting (exit 1, `worker_not_running`) |
| `uv run factory pipeline run --case anomaly_demo` | ○ | Starts the server and worker automatically and stops them when finished (exit 0 on the fixture, about 13 seconds) |

**Expected results**: `temporal run` and `pipeline run` output JSON. The first time, it becomes `state: succeeded`, `ran` lists validate, split, features, train and predict_dev, and `cache_hits` is empty. If re-run with the same input, it becomes `disposition: revalidated`, `ran` is empty, and all 5 stages are in `cache_hits` (about 2.5–4 seconds; ○).

**Pitfalls**:

- `pipeline run` starts the server and worker only for that run, and stops them when finished. To keep them resident, use `temporal start` and `temporal worker --detach`.
- Without a worker, `temporal run` is refused without starting training (exit 1, `[worker_not_running]`. ◎: J03's test confirms it. It does not keep waiting). Run `temporal worker --detach` first.
- `--case all` cannot be used. One `pipeline run` covers only one case.
- The first `pipeline run` after M7 re-runs all stages (○).

### 1.2 Stopping (cleanup)

```bash
uv run factory temporal worker --stop
uv run factory temporal stop
```

These two stop only the worker and server that the factory recorded (◎ integration check). The DB (`.factory/temporal/temporal.db`) remains.

**Pitfall**: `make stop` and `factory stop` do **not stop** the resident Temporal server and worker (○: even after stopping, `temporal status` remained running). To stop the resident Temporal, always use the two commands above.

### 1.3 Resuming after a stop

The following is the behaviour confirmed by the fault injection in section 5 of the [Temporal operations guide](../runbooks/temporal.md) (◎: confirmed by automated tests. Reproduction by hand by a user is unverified).

| How it stopped | What happens | What to do next |
|---|---|---|
| Training was started while the server was stopped | `temporal run` is refused with `temporal_not_running` and does not keep waiting. The control ledger is intact | `temporal start` with the same DB and the same ports. The same request runs to completion, and training happens only once |
| The server was killed (in the middle of training) | The start in progress is returned as a failure. When restarted with the same DB, the workflow remains and the worker reconnects | After `temporal start`, just wait. Training is not duplicated |
| Training finished while the server was stopped, and delivery of the result was lost | The workflow ends as `failed` (`worker_lost`) after the heartbeat timeout (60 seconds). It is not retried automatically | `uv run factory temporal run anomaly_demo` (without `--retry-failed`). Completed stages become cache hits |
| The worker was killed (the child stage process remained) | `uv run factory reconcile` supervises the orphan. On lite it may stall up to the 10-minute limit | A human stops the orphan. `--retry-failed` is refused while the mark that the worker died (owner_dead) remains. There is no CLI to clear the mark |
| Training failed | The cause of the failure is classified and recorded | Fix the cause, then `uv run factory temporal run anomaly_demo --retry-failed`. Do not re-run blindly |

**Pitfall**: sending a request with different content to the same workflow id is refused with `request_conflict` (equivalent to 409). Nothing is started.

### 1.4 Reading pipeline-run.json

The result of the last `pipeline run` is written to `.factory/work/<case>/pipeline-run.json` (overwritten on every run). The per-stage cache records are in `.factory/work/<case>/.stage-cache/<stage>.json`.

| Key | Meaning |
|---|---|
| `exit_code` | 0 is success. 1 is failure (the reason is in `stderr_tail`) |
| `state`, `disposition` | The state of the workflow, and how this run was received (`revalidated` is re-confirmation only, `existing_finished` is a run that had already finished) |
| `ran` | The stages run this time |
| `cache_hits` | The stages reused because they had not changed |
| `stale_before` | The stages that were stale before the run |
| `stage_cache_keys` | The cache key per stage |
| `training_runs` | The number of times training was run (cache hits are not counted) |
| `workflow_id`, `attempt` | The identifier of the workflow and the attempt number |
| `wall_seconds` | Execution time |
| `stderr_tail` | The tail on failure (up to 1500 characters). Contains the error text. Check it with your own eyes before sharing |

**Pitfall**: if you delete the stage cache (e.g. `rm -rf .factory/work/<case>`), the next `pipeline run` re-runs the stages (△: description). Before deleting, check what you are deleting ([Retention and deletion](../runbooks/retention.md)).

**More detail**: [Design of Temporal and search](../../design/15-orchestration-and-tuning.md).

## 2. Parameter search (Optuna; anomaly_demo and forecast_demo only)

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record with real Claude)**

Template: "Run the equipment anomaly detection search with a trial limit of 1, and report the final outcome and whether the dev values were labelled 'optimistic'."

**Purpose**: choose parameter points from within the range allowed by the contract, and compare them by dev evaluation. The result of the search is **neither a candidate nor an acceptance evaluation**.

**Prerequisites**:

- Only `anomaly_demo` and forecast_demo are covered. Other cases are refused with exit 64.
- `pipeline run` has succeeded for the target case (○: fixture).
- The default proposer (`deterministic`) costs nothing. `--proposer claude` costs money (§8).

| Command | Mark | Basis and notes |
|---|---|---|
| `uv run factory tune run anomaly_demo --request <request-id> --max-trials 1 --trials-per-range 1` | ○ | Exit 0 on the fixture (about 29 seconds). `final.outcome: incumbent_kept`, `reason: trial_cap` |
| `uv run factory tune run anomaly_demo --request <request-id>` | ○ | Exit 0 on the fixture (about 51 seconds). Improvement stopped, `reason: stagnation`. All 3 trials `failed` (`evidence_insufficient`) |
| `uv run factory tune run fraud_demo --request <request-id>` | ○ | Exit 64 (`case_not_supported`). As specified |
| `uv run factory tune status --request <request-id>` | ◎ | Check of the latest loop and study |
| `uv run factory tune records --request <request-id>` | ◎ | Typed trial records (from the control ledger; the study is a working copy) |
| `uv run factory tune report --request <request-id>` | ○ | JSON. Confirmed `dev_values_are_optimistic_after_selection: true` and the display "values chosen by search, and optimistic" |
| `uv run factory tune report --request <request-id> --reproduce` | ◎ | The rules for exit 0 (match), 1 (mismatch) and 2 (cannot reproduce) are confirmed by tests (N03, Q05, at function level). A path that produces exit 0 through the CLI is not in the hands-on records (see the note below) |

**Expected results**: `tune run` returns the result of the loop as JSON. If `final.outcome` is `incumbent_kept` (the incumbent is kept; no improvement), nothing is frozen. If there is an improvement, at most one candidate is frozen (not yet evaluated).

**Pitfalls**:

- In the record of a run with `--max-trials 1`, zero trials completed, so `tune report --reproduce` always ended with exit 2 (○: `no trial was told a value: there is nothing to reproduce from`). When you need the reproduction check, increase the trials without `--max-trials`.
- The reproduction check (`--reproduce`) needs **at least one** trial that completed after receiving a dev value. If zero trials completed (including when all trials are `failed`), it ends with exit 2 (○). The fixture has 11 dev positives, below the contract's minimum of 50, so all 3 trials became `failed` (○). Behaviour on real data is unverified (△).
- Dev values are **optimistic**. Choosing the best out of many trials makes it look better than it really is. Do not report a dev value on its own as an achievement.
- Even if stopped midway, running `tune run` with the same `--request` resumes from where it left off.
- The search range is fixed by the contract. Do not change ranges or thresholds after looking at the search results.

Note (exit 0 of `--reproduce`): exit 0 of this check was confirmed by tests through function calls (N03, Q05). In the hands-on records, a path that produces exit 0 through the CLI has not been confirmed.

**More detail**: [Search guide](tuning.md).

## 3. Tabular models (XGBoost, LightGBM; fraud_demo and forecast_demo)

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record with real Claude)**

Template: "Train the transaction fraud detection case and report the list of trained candidates. Check and report whether the operation that freezes a gradient-boosting (booster) candidate is refused. Freezing a booster is done by a human after checking the procedure in §3, so you do not do it."

**Purpose**: for fraud_demo and forecast_demo, XGBoost and LightGBM candidates can be trained. `pipeline run` trains them. With the current CLI, freezing a candidate is refused only for XGBoost and LightGBM of fraud_demo (see below).

**Prerequisites**: `pipeline run --case fraud_demo` has succeeded. `libomp` is required (check with `make doctor`).

| Command | Mark | Basis and notes |
|---|---|---|
| `uv run factory pipeline run --case fraud_demo` | ○ | About 16 seconds. `baseline`, `hgb`, `logreg`, `lightgbm` and `xgboost` were trained |
| `uv run factory candidate freeze --case fraud_demo --model xgboost --request-id <request-id> --reservation-id <reservation-id>` | ○ | Refused: exit 1, `provenance_missing`. The CLI does not pass the pipeline's provenance |
| `uv run factory candidate freeze --case fraud_demo --model hgb --request-id <request-id> --reservation-id <reservation-id>` | ○ | Exit 0. A v1 candidate (not a booster) can be frozen with the CLI |
| `uv run factory candidate verify <digest>` | ○ | Checks the candidate's bundle (confirmed with an `anomaly_demo` candidate; booster candidates unverified) |
| `uv run factory explain local --candidate <digest> --input <record.json>` (a candidate.v2 candidate) | △ | Not run. The code refuses explanations of candidate.v2 (`explanations of a candidate.v2 are not supported yet`) |

**How to freeze an XGBoost or LightGBM candidate**: currently, the only way to obtain a booster candidate is a Python function call. In the project directory, run the following script.

Example script (save it outside the project, e.g. `~/factory-scripts/freeze_booster.py`):

```python
from mlops_factory.cases.fraud_demo.candidate import freeze_candidate
from mlops_factory.lineage.freeze import pipeline_provenance
from mlops_factory.paths import FactoryPaths, find_project_root
from mlops_factory.tracking.mlflow_adapter import MlflowTracking

# root は、プロジェクトのルート（pathlib.Path）。カレントディレクトリから上へ探す
root = find_project_root()
tracking = MlflowTracking.local(FactoryPaths(root).mlflow)
fc = freeze_candidate(
    root,
    "xgboost",  # または "lightgbm"
    tracking,
    request_id="<request-id>",
    budget_reservation_id="<reservation-id>",
    pipeline=pipeline_provenance(root, "fraud_demo"),  # pipeline run が作った由来を、事実から読む
)
print(fc.digest)
```

Run it in the project directory as follows.

```bash
cd <プロジェクトのディレクトリ>
uv run --frozen python -I ~/factory-scripts/freeze_booster.py
```

(△: running this snippet is unverified. The M7 record (C22) obtained the candidate `sha256:78df...` with a script made for the record, using the same function and the same shape of arguments. The body of that script is not included in the record. `-I` is the option that keeps the directory where the script is placed out of the `import` search.)

**Expected results**: the digest of a `candidate.v2` candidate (`sha256:...`) is shown (△).

**Pitfalls**:

- `pipeline_provenance` is refused unless the result of `pipeline run` and the stage cache records are all present (`provenance_missing`). Redo `pipeline run` first.
- For `forecast_demo` boosters, the M7 records contain no run of freezing (△).
- candidate.v2 candidates are not subject to explanation (`explain`).
- The smoke test (`make smoke`) does not include XGBoost or LightGBM (○). Check boosters via `pipeline run`.

**More detail**: [Design of the inference backends](../../design/16-serving-backends.md).

## 4. Batch inference and asynchronous inference (/v1/jobs)

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record with real Claude)**

Template: "Run batch inference on the equipment anomaly detection input (Parquet), waiting until it finishes, and report the number of chunks processed and the share of the input that could be predicted. Authentication for the asynchronous job is done by a human, so you do not handle it."

**Purpose**: run inference on a large amount of input at once (batch), or create an inference job and fetch the result later (asynchronous). Both go through the same Predictor, release and records as online inference.

### 4.1 Batch inference

**Prerequisites**: the input is Parquet and has `row_id` and the input columns. Use the candidate digest from the output of `candidate freeze`.

| Command | Mark | Basis and notes |
|---|---|---|
| `uv run factory batch submit --case anomaly_demo --candidate <digest> --input <parquet> --wait` | ◎ | Returns the result as JSON: `chunks_run`, `coverage`, `failed_rows`, `job_key` (in the record, 20 rows, `coverage` 1.0, `failed_rows` 0) |
| `uv run factory batch status <job_key>` | ○ | The state and history of the job and chunks. Row values are not shown |
| `uv run factory batch cancel <job_key>` | △ | Not run. With `cancel_requested`, the running job ends without producing results |
| `uv run factory batch purge-inputs` | △ | Not run. Removes the copies of the inputs (`--dry-run` shows only the list) |

**Pitfall**: `batch submit` leaves a **copy** of the input in `.factory/batch-inputs/`. The copy remains until it is removed with `purge-inputs`. Remove the copies of finished jobs with `batch purge-inputs` (△: description).

### 4.2 Asynchronous inference (/v1/jobs)

**Prerequisites**:

- Start a serving worker with `--jobs on` (record ○). The Temporal dev server is running.
- To get results, a **released router** is required. Without a router, the job ends as `failed` (`upstream_unavailable`, 503) (○). The router is started by the release after the permit and acceptance evaluation, so it has not been confirmed in the M7 records (△).
- An actor token (created with `permit actor-add`; used as the Bearer for asynchronous jobs. The [management console](console.md) does not use tokens).

| Command | Mark | Basis and notes |
|---|---|---|
| `uv run python -m mlops_factory.serving.worker --candidate <digest> --port 8101 --jobs on` | ○ | Confirmed up to accepting a job (202) and failure when there is no router (503) |
| `curl -X POST http://127.0.0.1:8101/v1/jobs -H "Authorization: Bearer <actor token>" -H "Content-Type: application/json" -d @<request.json>` | ○ | 202. Returns `job_id`, `state: queued`, `status_url: /v1/jobs/<job_id>`. It also passed with the agent's token |
| `curl http://127.0.0.1:8101/v1/jobs/<job_id> -H "Authorization: Bearer <actor token>"` | ○ | Reads the job's state. In the record without a router, `failed`, `upstream_unavailable`, 503 |
| `curl -X DELETE http://127.0.0.1:8101/v1/jobs/<job_id> -H "Authorization: Bearer <actor token>"` | △ | Not run. An unfinished job becomes `cancelled`, a successful job has its result removed and becomes `deleted`, and a failed or expired one gives 409 `job_final` |

The content of `<request.json>` has the shape `{"records": [<record>, <record>]}` (the same as `/v1/predict`).

**Idempotency-Key**: if you attach `Idempotency-Key` to a `POST` to `/v1/jobs`, the same key with the same input returns the same job (a resend to a finished job gives 200). The same key with a different input gives `409 idempotency_key_reused`. Without a key, duplicates are not removed. A key consists only of 1–128 alphanumeric characters and `._:-` (anything else gives 400).

**Pitfalls**:

- Every path of `/v1/jobs` requires `Authorization: Bearer <actor token>`. Without it, `401 unauthorized` (○).
- Because the same inference records (`.factory/control.sqlite`) are kept, job results are also subject to the retention period ([Retention and deletion](../runbooks/retention.md)).
- Do not show tokens on screen, in logs or in prompts.

**More detail**: [Design of the inference backends](../../design/16-serving-backends.md).

## 5. Management console

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record with real Claude)**

Template: "The management console keeps running, so I will start it in a separate terminal and stop it myself. You only check the operating subject shown on the start line, or the read-only display."

**Purpose**: view Getting Started, models, candidates, deployment, inference, monitoring, the control ledger, pipelines and search in a browser. You can also read quick runs, MLflow records, evaluation reports, data and records, and the timeline of runs (these are read-only). Stop, release, cancel and review operations can be performed with the permissions of the operating subject decided at start. Issuing and revoking permits is done not in the console but with the CLI and the review screen (:8200). **The source of truth for state is the control ledger and evidence; the console is only an entry point for display and operations.**

> [!CAUTION]
> **There is no login. Both viewing and operating are unauthenticated.** Any process on this Mac that can reach `127.0.0.1:8300` (including an agent's `curl`) can operate it. This is not a safe mechanism but an accepted limit (section 3 (limits of operations) of the [management console guide](console.md)). Do not forward the port outward. (For developers: decision record D-3 of [ADR-0073](../../../dev/adr/0073-console-usability.md))

**Prerequisites**:

- Node 22.13 or later and earlier than 25 (installed by a human). A build of `console/dist` (table below).
- `make setup` has been done (the control ledger `.factory/control.sqlite` exists).
- For viewing only, registering an actor is **not needed**. To **operate**, there must be one actor with a human role, or the actor specified with `--as <actor-id>` (register with `uv run factory permit actor-add --actor-id <id> --role <role>`, run in an interactive terminal). Registrations are read at start, so restart the console after registering.

`console serve` does not start, and stops with an exit code, if there is no control ledger, the actor registration file is broken (for example its permissions are not 0600), or `--as` points to an unregistered actor or to an agent or service. If there is merely no human actor, or more than one, it starts in read-only mode, and operations are disabled with the reason and how to fix it (section 2 of the [management console guide](console.md)).

| Command | Mark | Basis and notes |
|---|---|---|
| `make console-setup` | △ | Fetches dependencies (network; `npm ci --ignore-scripts`). Done by a human |
| `make console-build` | △ | Creates `console/dist` (needs Node). There is no record of running it. Without dist, the screens do not appear (see the notes below) |
| `uv run factory console serve` | ◎ | Starts at `http://127.0.0.1:8300/` (loopback only). If there is no control ledger or the registration file is broken, it does not start and stops with exit 4. When there is no human actor, or more than one, it starts read-only (△ from the description in the code; the table in section 2) |
| `uv run factory console serve --as <actor-id>` | △ | Fixes the operating subject. An unregistered, agent or service id is refused at start (exit 4). There is no hands-on record (for developers: `tests/integration/test_y20_console_open.py`) |
| `uv run factory console serve --port 8310` | ○ | Starts on another port. If the same port is in use, it changes nothing and exits with 5 (`port_busy`) (record C19) |
| `uv run factory permit actor-add --actor-id <actor-id> --role business_owner` | ○ | A non-interactive run is refused with exit 64 (record). If a human actor is already registered, it authenticates with a registered human's operator token (the very first one needs only the confirmation of an interactive terminal). The token is shown only once, and can be created only in an interactive terminal. If the same actor already has a token, it asks `create a new token for <id> (<role>)? an existing one stops working [y/N]`. Answering yes makes the existing token unusable (the displayed text in the record; ○). The console does not use this token |

**Expected results**: when opened in a browser, Getting Started and the overview screen appear without login. The band at the top of the screen shows the operating subject ("Operations are open: they run as …", or "Read-only" with the reason and how to fix it).

**Notes**:

- Without `console/dist` (the built screens), `http://127.0.0.1:8300/` returns not HTML but a 404 (JSON) `{"error":"not_found","reasons":["no such resource"]}`, and no screen appears. Create it first with `make console-build` (△: there is no record of running it).
- **Agent and service roles cannot be the subject** (start is refused). However, any local process, including an agent's `curl`, can operate as the resolved subject (section 3 of the [management console guide](console.md)).
- History (M7 records; results from the era of logging in with a token, abolished in M9, so not the current behaviour): sending a kill switch stop with an agent's token gave 403 `read_only_role`.
- Roles of the operating subject: stop, release and cancel need `model_operator` or `factory_admin`; holding and rejecting reviews need `reviewer`. The role table (`contracts/policy/operations.yaml`) has not been changed.
- **An actor registered with `--role business_owner` is resolved as the console's subject, but all 5 operations give 403** (`business_owner` is the role for reviewing permits). To operate in the console, register a human actor with `model_operator` or `factory_admin` (stop, release, cancel) or `reviewer` (review).

**Screens**: in nav order, the 18 screens are Getting Started, Overview, Cases, Models (models/candidates), Release (release/deployment), Inference, Monitoring and review, Ledger, Operations, Pipelines, Search, Development, Inference jobs (asynchronous jobs), Quick, Tracking, Evaluations, Data & Reports, and Activity. Operations exist only on the Operations screen. The Project (case) and Model selection is at the top of the screen and is saved only in the URL query. How to use the 5 screens from Quick to Activity is in [4.9 of the management console guide](console.md#49-reading-the-records-of-development-experiments-and-inference).

**What is shown and what is not shown**:

| Shown | Not shown |
|---|---|
| States, counts, digests, times, RSS, reason codes for stops and refusals | SMS bodies, images, customer histories, evaluation labels |
| Unmeasured values (with a reason). Unmeasured is not shown as 0 | Secrets, tokens |
| Dev values of search (always labelled "optimistic") | Acceptance data (holdout) |
| Quick verdicts and values, recorded evaluation verdicts, manifest SHA-256 and counts | Data rows and feature values, hypothesis sentences, card bodies, per-request inference records |

**Operations**: stopping and releasing the kill switch, cancelling a job, cancelling a workflow, holding and rejecting a review. There is a confirmation step before an operation, and the explanation of the confirmation step can be read in each operation's chip. Issuing and revoking permits is not in the console; it is done with `uv run factory permit issue` and `uv run factory permit revoke` (CLI), and the review screen of `uv run factory permit serve` (:8200).

**More detail**: [Management console guide](console.md), [Design of the management console](../../design/17-management-console.md).

## 6. Deployment (release) and the kill switch

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record with real Claude)**

Template: "I will start the demo entry point for the equipment anomaly detection case in a separate terminal. You only check that, because no deployment permission exists, it is stopped in the state of waiting for a human's approval. Issuing the deployment permission and switching the deployment are done by a human, so they are not requested."

**Purpose**: deploy a candidate for which a human has issued a permit to the inference route (router). It can also be stopped in an emergency.

**Prerequisites**: a human has read the result of acceptance evaluation (△: acceptance evaluation was not run in M7). Only a human issues permits.

| Command | Mark | Basis and notes |
|---|---|---|
| `make demo CASE=anomaly_demo PROFILE=lite` | ○ | With no permit, it does not deploy and stops at `waiting_human` (exit 75). Review starts on 8200 and MLflow on 5001. The router (8000) does not start |
| `uv run factory release status --case anomaly_demo` | ○ | Before deployment, `deployed: null`, `consistent: false` |
| `uv run factory release deploy --case anomaly_demo --candidate <digest> --permit <permit-id> --shadow-input <parquet>` | ○ | Run before the first deployment, it is refused with exit 64 (the first deployment is `make demo`). Switching from the second time on is △ |
| `uv run factory permit show --report <digest> --card <path>` | △ | Shows the review materials (the digests of the evaluation report and the candidate, the Model Card). Not run |
| `uv run factory permit issue --report <digest> --review <digest>` | △ | A human issues the permit with the operator token. Not run. How to pass the token is in section 4.3 of the [case guides](cases/README.md) |
| `uv run factory permit verify` | ○ | Checks the audit chain of approvals and each permit (ok in the record) |
| `uv run factory permit revoke <permit-id> --reason "<理由>"` | △ | Revokes a permit. Not run |
| `uv run factory release rollback --case anomaly_demo --reason "<理由>"` | △ | Returns to the release before the replacement (Blue-Green switching unverified) |
| `uv run factory release reconcile --case anomaly_demo` | △ | Finishes operations that stopped midway, and aligns the route with the recorded release |
| `uv run factory stop --reason "<理由>"` | ○ | Sets the kill switch. Stops owned processes and inference jobs, and refuses new reservations |
| `uv run factory resume --reason "<理由>"` | ○ | Releases the kill switch (kept in the audit). Done by a human after checking the cause. Requires a human operator token, and is refused inside an agent's session |

**Order of the procedure**:

1. Acceptance evaluation is run by a human after a human has decided the thresholds and loss assumptions. Claude Code does not run it (△: there is no record in M7 of a human running it).
   - The command is `uv run factory acceptance --case <case> --candidate <digest> --request-id <id> [--baseline <digest>]`. It authenticates with a human operator token (`model_operator` or `evaluation_owner`), and the executor in the record is the id of the authenticated human. `make acceptance` authenticates in the same way.
   - Use candidates frozen **with the current code**. M5 candidates are pinned to their code. Because the code was changed in M7, current acceptance evaluation is expected to refuse M5 candidates with `candidate_code_changed` (△: from the description in the code; acceptance evaluation was not run in M7). Whether to re-freeze (new candidates; about 8 slots of each case's holdout remain) or to restore the pinned code is decided by a human ([Acceptance evaluation walkthrough](../runbooks/acceptance-walkthrough.md)).
   - Do not change the evaluation thresholds or loss assumptions to fit the evaluation's results.
2. Read the evaluation report and the Model Card, and a human issues the permit (`permit show` → `permit issue`).
3. The first deployment is `make demo CASE=<case>`. The supervisor finds the permit and deploys.
4. From the second time on, switch with `release deploy` and check with `release status`. To go back, `release rollback`.

**Expected results**: without a permit, `make demo` outputs the following JSON reason and waits (○): `no release permit for anomaly_demo yet`. Then it shows `waiting_human: no servable release for anomaly_demo; review at http://127.0.0.1:8200/`.

**Pitfalls**:

- `waiting_human` is not a fault. It shows that nothing is deployed until a permit is issued.
- `consistent: false` in `release status` is the correct display in a state where nothing is deployed (○: a record from before deployment; per the definition in the code).
- Exit 75 is the same value for the stop of `make demo` (`waiting_human`) and for `factory serve` with its port in use.
- While stopped (kill switch), it stops without starting the next step. The exit code is 75 for search (the `tune` and `experiment` loops) and 77 for `report case`. Release it after checking the cause.
- `make stop` does not stop the resident Temporal (§1.2).

**More detail**: [Operations guide](../runbooks/operations.md), [Human review guide](../runbooks/human-review.md).

## 7. Explanations, drift, dashboard, threshold proposals

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record with real Claude)**

Template: "Get the explanation of one record, and report whether 'not causal' was shown. Do not use the explanation as grounds for pass or fail."

**Purpose**: produce material for checking how a candidate behaves. None of it is grounds for pass/fail or for deployment.

| Command | Mark | Basis and notes |
|---|---|---|
| `uv run factory explain local --candidate <digest> --input <record.json>` | ○ | Returns the explanation of one record (not stored). `method: exact_shapley`, `stored: false`, shown as "not causal" |
| `uv run factory explain report --candidate <digest>` | △ | Creates and attaches an overall explanation (on a dev sample). Not run |
| `uv run factory drift init --case anomaly_demo --reference <parquet> --split dev` | ○ | Creates the drift reference (in the record, created from a dev sample) |
| `uv run factory drift check --case anomaly_demo` | △ | Needs online records of a deployed release. Not run |
| `uv run factory dashboard build` | ○ | Creates HTML and CSV/JSON in `.factory/reports/dashboard/` |
| `uv run factory eval propose-thresholds --case anomaly_demo` | ○ | Creates a draft of thresholds from dev predictions only (`status: draft`). The evaluation_owner decides |
| `uv run factory feedback submit --file <json>` | △ | Enters labels that arrived late. Needs prediction records and authentication. Not run |
| `uv run factory review request --case anomaly_demo --kind random_audit --ids <ids.txt> --reason label_shortage` | △ | A request for human review. Not run |
| `uv run factory ops run --case anomaly_demo --stream <stream> --observations <observations.jsonl>` | △ | The operations loop (processing observations). Not run |

**Pitfalls**:

- The result of `explain` is not grounds for causation, pass/fail, or actions against individuals. candidate.v2 (boosters) are outside the scope of explanation (§3).
- Drift is a starting point for diagnosis. Drift alone does not trigger retraining or promotion.
- A draft of thresholds does not rewrite the contracts (`contracts/`). Deciding the values and making them a new contract version is a human decision.

## 8. Experiment loop (deterministic proposer and Claude)

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record with real Claude)**

Template: "Run an improvement experiment for the equipment anomaly detection case with the deterministic proposer for up to 1 trial, and report the final outcome and the estimated cost. When having Claude propose, check the cost estimate first."

**Purpose**: try parameter candidates a finite number of times. The proposer is chosen from a deterministic one (no cost) and Claude (costs money).

| Command | Mark | Basis and notes |
|---|---|---|
| `uv run factory experiment run anomaly_demo --request <request-id> --proposer deterministic --max-trials 1` | ○ | About 25 seconds on the fixture. `incumbent_kept` (`trial_cap`) |
| `uv run factory experiment status --request <request-id>` | ○ | The latest experiment loop |
| `uv run factory experiment search --case anomaly_demo --outcome kept` | ○ | Searches records (`--outcome` is `adopted`, `kept`, `failed`, `refused`, `frozen`, `halted` and so on) |
| `uv run factory experiment clean --request <request-id>` | ○ | Removes the working area of a finished loop. Outputs, logs and control-ledger records remain |
| `uv run factory experiment run anomaly_demo --request <request-id> --proposer claude --max-trials 1` | △ | Calls the Claude CLI, so it costs money (an estimate; the limit is an estimated 2 USD and 15 minutes per request). Not run in M7 |

**Pitfalls**:

- With `--proposer claude`, Claude proposes only the hypothesis (the parameter to adjust and the expectation). Training and judgement are done by the Factory.
- The cost is an estimate, not the billed amount. When using it for the first time, start with `--max-trials 1`.
- `experiment run` is refused for cases outside its scope, such as `fraud_demo` (`case_not_supported`, exit 64).

## 9. Retention and deletion (retention)

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record with real Claude)**

Template: "Audit the expired records and report the number remaining. Deletion is done by a human after judging it, so you do not delete."

**Purpose**: delete records past their period (inference records 30 days, input payloads 7 days), and keep a record that they were deleted.

| Command | Mark | Basis and notes |
|---|---|---|
| `uv run --frozen python -m mlops_factory.lifecycle ttl` | ○ | Shows the number of expired items and deletes them. The second time it does nothing (tombstone 0 in the record) |
| `uv run --frozen python -m mlops_factory.lifecycle audit` | ○ | Looks for expired records that are still reachable (exit 1 if any. In the record, 0 remaining, exit 0) |
| `uv run --frozen python -m mlops_factory.lifecycle restore <backup.sqlite>` | △ | Restores the control ledger from a backup. A human operation. Not run |
| `uv run factory db verify` | ○ | Checks the audit chain of the control ledger (ok in the record) |
| `uv run factory db backup` | △ | Creates an online copy of the control ledger in `.factory/backups/`. Not run |
| `uv run factory events export` | ○ | Exports prediction records to JSONL. Re-running does not output duplicates (3 items in the record) |

**Pitfalls**:

- Stage outputs and caches created via the Temporal path are not subject to `ttl` ([Retention and deletion](../runbooks/retention.md)). To delete them, a human runs `rm -rf .factory/work/<case>`.
- Deletion does not reach copies outside `.factory/`, such as Time Machine, or the overwriting of SSD blocks.
- Trained models and evaluations made from deleted predictions are recorded as **invalidated**, not deleted. The models themselves do not disappear.

## 10. Resource guide (lite)

The following is the record of the M7 measurements (○; fixture scale).

| Item | Value | Meaning |
|---|---|---|
| Sum of the peak RSS of the Temporal server, pipeline worker, console and inference worker | About 883 MiB (0.862 GiB) | About 43% of lite's target of 2 GiB |
| Total peak while all 4 are alive at the same time | About 767 MiB | A guide for the simultaneous value |
| Peak of the training stage of the 6 cases (fixture) | The maximum is minilm of nlp_demo at about 713 MiB (about 857 MiB together with the server) | May become larger at the volume of real data (unmeasured) |
| Derived estimate (not a measurement) | About 1.44 GiB during training | MLflow, the router and the supervisor were not measured, so whether it fits in the target is unknown |
| Size of `.factory` (fixture, after one pipeline run) | About 1.45 MiB | The guide for the limit is 3 GiB on lite |

**Limits**: MLflow, the router and the supervisor were not started. x86_64 (Intel Mac) and MPS are unmeasured. Growth over long periods (hours) is unmeasured.

**More detail**: [Design of the Mac runtime environment](../../design/02-mac-runtime.md). (For developers: [M7 measurements](../../../dev/report/m7-measurements.md))

## 11. When in trouble (messages that actually appeared)

The following messages and exit codes either actually appeared (○: M7 hands-on check), were confirmed by tests (◎), or are from the description in the code (△). They are distinguished by the mark at the end of the row.

| Situation | Run | Exit | Message that appeared | Remedy |
|---|---|---|---|---|
| uv is missing | `make doctor PROFILE=lite` | 2 | `/bin/bash: uv: command not found`, `make: *** [doctor] Error 127` | Install uv. `make doctor` also uses uv |
| temporal is missing | `uv run factory temporal start` | 1 | Starts with `[temporal_missing] no temporal binary on PATH` (abbreviated). The Factory does not install it | `brew install temporal` |
| The Temporal port is in use | `uv run factory temporal start --port 8105` | 1 | `[port_in_use] gRPC port 127.0.0.1:8105 is already in use; not starting` | Use another port. The defaults 7233 and 8233 are often used by Docker |
| Training started with no worker | `uv run factory temporal run anomaly_demo` | 1 | `[worker_not_running] no worker is running; factory temporal worker --detach` (◎) | `uv run factory temporal worker --detach` (§1.1) |
| The serve port is in use | `uv run factory serve --candidate <digest> --port 8105` | 75 | `serving: refused to start: port 8105 on 127.0.0.1 is already in use` | Another `--port`. 75 is the same value as `waiting_human` |
| The console port is in use | `uv run factory console serve` (a second one) | 5 | `console refused: reason=port_busy: 127.0.0.1:8300 is already in use; nothing was changed` | `--port 8310` |
| The console has no human actor | `uv run factory console serve` | 0 (starts read-only) | `READ-ONLY: no operating subject` appears on the start line. The parts of the operations screen are disabled, and the reason and how to fix it are shown | If you want to operate, run `uv run factory permit actor-add --actor-id <id> --role <role>` (in an interactive terminal), and restart with `uv run factory console serve --as <id>` |
| The console's `--as` is unregistered (or an agent) | `uv run factory console serve --as <id>` | 4 | `subject_unknown` (or `subject_not_human`). Start is refused | Specify the id of a registered human actor |
| The console has no control ledger | `uv run factory console serve` | 4 | `ledger_missing` (no control ledger) (△: description in the code) | Run `make setup PROFILE=lite`, then try again |
| Data not fetched | `uv run factory pipeline run --case nlp_demo` | 1 | `pipeline request invalid: PipelineSpecError: .factory/data/manifests/model-all-minilm-l6-v2.manifest.json does not exist` | `make fetch CASE=nlp_demo` (network), then `uv run factory data split --case nlp_demo` |
| `--case all` | Pass `--case all` to `uv run factory pipeline run` | 1 | `pipeline request invalid: PipelineSpecError: case 'all' has no default params; give a params file` | Run one case at a time (the notation `all` in `--help` is misleading) |
| Freezing a booster with the CLI | `uv run factory candidate freeze --case fraud_demo --model xgboost --request-id <request-id> --reservation-id <reservation-id>` | 1 | `{"refused": "provenance_missing", ...}` | The Python call in §3 |
| A misspelling | `make smoke CASE=foo` | 2 | `factory smoke --case foo is not implemented yet (planned in task U02–U06)` (says not implemented even though the case is unknown) | Fix the spelling of the case |
| `smoke --case all` | `uv run factory smoke --case all` | 69 | `not implemented yet` | Run one case at a time |
| An alias instead of a digest | `uv run factory serve --candidate anomaly-latest --port 8101` | 65 | `refused to start: 'anomaly-latest' is not a candidate digest (sha256:<64 hex>); aliases and paths are not resolved` | Use the `sha256:...` from the output of `candidate freeze` |
| Search on a case outside the scope | `uv run factory tune run fraud_demo --request r1` | 64 | `{"detail": "no dev comparison for fraud_demo yet", "reason": "case_not_supported", "state": "refused"}` | Only `anomaly_demo` and `forecast_demo` |
| Doing the first deployment with `release deploy` | `uv run factory release deploy --case anomaly_demo --candidate <digest> --permit <permit-id> --shadow-input <parquet>` | 64 | `anomaly_demo has no recorded release: the first release is served by the supervisor` | `make demo CASE=<case>` (after the permit) |
| demo without a permit | `make demo CASE=anomaly_demo` | 75 | `waiting_human: no servable release for anomaly_demo; review at http://127.0.0.1:8200/` | As specified. A human issues the permit |
| Creating an actor non-interactively | `uv run factory permit actor-add --actor-id <actor-id> --role business_owner` (through a pipe, etc.) | 64 | `actor-add shows a token once and needs an interactive terminal` | Run it in your own terminal |
| No token for `/v1/jobs` | `curl -X POST http://127.0.0.1:8101/v1/jobs` | 401 | `{"error":"unauthorized","detail":"a valid actor token is required (Authorization: Bearer ...)"}` | Attach `Authorization: Bearer <actor token>` |
| Getting a job's result with no router | `curl http://127.0.0.1:8101/v1/jobs/<job_id>` | 200 (state is failed) | `failed`, `upstream_unavailable`, HTTP 503 | A released router is required (§4.2) |
| The console screens do not appear | `http://127.0.0.1:8300/` in a browser | 404 | `{"error": "not_found", "reasons": ["no such resource"]}` (no `console/dist`) | Create `console/dist` (`make console-build`, §5) |
| Search reproduction does not hold | `uv run factory tune report --request <request-id> --reproduce` | 2 | `not_reproducible`, `no trial was told a value: there is nothing to reproduce from` | Make at least one completed trial. With `--max-trials 1` it is always 2 (§2) |
| The resident Temporal remains | After `uv run factory stop --reason "<理由>"` | 0 | `temporal status` stays running | `uv run factory temporal worker --stop` and `uv run factory temporal stop` (§1.2) |

## 12. What not to do

- **Do not leave acceptance evaluation and permits to Claude Code or an agent.** Thresholds and loss assumptions are decided by a human. A permit is issued by a human with a human's token.
- **Do not paste raw data into Claude's prompts or tool output.** Keep SMS bodies, images, customer histories and evaluation labels out of the conversation.
- **Do not load pickle or joblib files received from outside.** The factory's candidates are stored in native formats (checked formats inside the bundle).
- **Do not edit or delete `.factory/` by hand.** The control ledger and the audit chain break and can no longer be verified later. To delete, follow the procedure in [Retention and deletion](../runbooks/retention.md).
- **Do not release the kill switch without checking the cause.** `resume` is kept in the audit.
- **Do not report a dev value of search on its own as an achievement.** It is an optimistic value.
- **Do not assume `make stop` alone has stopped everything.** The resident Temporal remains (§1.2).
- **Do not run `--proposer claude` without checking the cost estimate.**
- **Do not resend with the same request id and changed content.** It is refused with 409. Use a new request id.

## 13. What to read next

- [Getting started](getting-started.md) and [samples](samples.md) (basics).
- [Case guides](cases/README.md) (from building to deletion).
- [Search guide](tuning.md), [management console guide](console.md), [Temporal operations guide](../runbooks/temporal.md).
- [Operations guide](../runbooks/operations.md), [human review](../runbooks/human-review.md), [acceptance evaluation walkthrough](../runbooks/acceptance-walkthrough.md).
- More detail: [record of the M7 hands-on check](../../../dev/report/m7-usage-check.md), [M7 measurements](../../../dev/report/m7-measurements.md), [M7 results](../../../dev/report/m7-results.md). (For developers)
