<!-- translation-of: docs/user/runbooks/temporal.md sha256:2c9db2380d5d49a512e2a0ab3005e72427e7abf7b4de60128bd994f15e3f6df7 -->
> English translation of [docs/user/runbooks/temporal.md](../../../user/runbooks/temporal.md). The Japanese original is canonical; if they differ, the original is right.

# Runbook: operating, stopping and recovering Temporal (pipeline execution)

Scope: **the Temporal dev server (for verification)** running on loopback on a single Mac. `factory pipeline run`, `factory temporal run`, batch inference (`factory batch submit`) and asynchronous inference jobs (`/v1/jobs`) run as these workflows. It is not for HA, multiple hosts or production.

**Division of the source of truth**: budgets, approvals, permits and state transitions have **the control ledger (`.factory/control.sqlite`) as their source of truth**. The Temporal history is a record of execution, not the source of truth for audit. Stage results are written to the ledger idempotently (outbox).

The verification status is [at the end](#8-verification-status) (◎ run by a test or a record, ○ confirmed by a manual record (M7), △ description only).

## 1. Start, stop, status

```bash
uv run factory temporal start                 # dev server を起動（loopback。既定 gRPC 17233、UI 17234。永続 DB は .factory/temporal/temporal.db）
uv run factory temporal status                # running / stopped / stale / unknown、pid、port、RSS、gRPC の応答
uv run factory temporal stop                  # 自分が起動したものだけを止める（pid と開始時刻と token が一致したときだけ。DB は残る）
```

- The default ports (7233, 8233) are often used by Docker and others, so they are not used by default. If you really need them, `--allow-default-ports`.
- If a port is in use, it fails without touching that process.
- The `temporal` CLI must be the Homebrew version (1.6.1 has been measured) on the PATH (or, if not, a `.factory/tools/temporal` placed by a human). If it is missing, too old or unreadable, it is refused with a reason code (it does not silently switch to another tool. It does not download anything either).
- If it is already running, `start` does nothing and succeeds (idempotent).
- **`factory stop` and `make stop` do not stop this server and worker** (record ○: after the stop, `temporal status` stayed running). They are stopped with `uv run factory temporal worker --stop` and `uv run factory temporal stop`.

Verification: ◎ integration checks of `start`, `status`, `stop` (evidence pass of J01). (For developers: `tests/integration/test_j01_temporal_runtime.py`)

## 2. worker (the executor of training)

The worker runs the training steps one at a time.

```bash
uv run factory temporal worker --detach       # 別のセッションで起動し、ログは worker.log（場所は --status が示す）
uv run factory temporal worker --status       # 記録された worker の状態
uv run factory temporal worker --stop         # 記録された worker だけを止める（猶予 90 秒）
```

- Without a worker, `factory temporal run` is refused without waiting (exit 1, `[worker_not_running]`). Start the worker first.
- If there is no server and worker, `factory pipeline run` starts both for that run and stops them when it ends. If you want them resident, use `temporal start` and `temporal worker --detach`.

Verification: ◎ `temporal worker --detach` and `temporal run` (the refusal when there is no worker is confirmed in the same test). (For developers: `tests/integration/test_j03_pipeline_workflow.py`)

## 3. Run training

```bash
uv run factory pipeline run --case anomaly_demo            # 1 ケース（validate → split → features → train → predict_dev）
# `--case all` は使えません（pipeline run は 1 回に 1 ケース。6 ケースは 1 ケースずつ実行する）
uv run factory temporal run anomaly_demo                   # 常駐の server と worker がある場合：workflow を開始して結果を待つ
```

- Stages that have not changed are recorded as a **cache hit**, and their training is not rerun. A cache hit is not counted as "new training".
- To resume a failed run as a new attempt, add `--retry-failed`. This retry is done after classifying the cause of the failure (training is not rerun blindly).
- **The first `pipeline run` after M7 reruns all stages** (because the cache scheme changed).

Verification: ◎ `temporal run` (J03), the `pipeline run` runner (J04, Q05). ○ the `pipeline run` CLI run on a fixture project (records C1, C1b: the first run exit 0, about 13 seconds; rerunning with the same input was a cache hit, about 4 seconds). Running on real data is unverified (△).

## 4. State and reconciliation (reconcile)

```bash
uv run factory temporal reconcile             # 台帳と workflow を突き合わせて、食い違いを分類する（報告のみ。何も再開しない・取り消さない）
uv run factory reconcile                      # 台帳の job・プロセス・成果物・予算の保留を、クラッシュ後に整える
uv run factory temporal workflow status <workflow_id>
```

`temporal reconcile` returns exit 1 if there is even one discrepancy. Classifications and examples of causes:

| Classification (`kind`) | Meaning | Next operation |
|---|---|---|
| `consistent` | The ledger and the workflow agree | None |
| `worker_lost` | There is no worker, or its heartbeat is old. The stage has stopped part way | A human checks the cause (later sections) |
| `ledger_ahead` | The ledger is ahead of the workflow (for example, the workflow history was lost) | A human decides. Rerunning the same request makes every stage a cache hit, and no training is done (5.8) |
| `workflow_ahead` | The workflow finished, but the ledger has no record (a lost response and so on) | A human checks |
| `orphan_workflow` | A workflow with no trace in the ledger | A human decides |
| `workflow_task_failing` | A workflow task keeps failing (an error in the code or the payload) | A human terminates the workflow |

Verification: ◎ checks of each classification (X23 to X29 of Q05). (For developers: `tests/integration/test_j03_pipeline_workflow.py`)

## 5. Procedures per failure (actually confirmed in Q05)

The results below were confirmed in tests (a real Temporal server, a real worker) (2026-11-22). (For developers: `tests/scenarios/test_q05_m7_failures.py`)

### 5.1 Training was started while the server was stopped (X23a)

- `temporal run` is refused with the reason `temporal_not_running` (exit 1. It does not keep waiting). `temporal reconcile` refuses, and `factory reconcile` shows "not checked" and does not report `consistent`.
- Neither a job nor a pipeline record remains in the ledger (the ledger is intact).
- **If the server is started with the same DB and the same port, the same request runs to completion.** Training happens only once.

### 5.2 The server was killed during training (X23b)

- The start in progress fails with `RPCError` and does not count as a success.
- If the server is restarted with the same DB, the workflow remains `RUNNING` with its history, and the worker reconnects by itself. The training of `train` happens only once. The ledger is consistent (`consistent`).

### 5.3 Training finished, but the delivery of the result was lost (X23c)

- If training finishes while the server is stopped and the worker gives up delivering the completion, the workflow ends as `failed/worker_lost` after the heartbeat timeout (60 seconds). It is not retried automatically.
- `temporal reconcile` reports `worker_lost`.
- **Resume with `factory temporal run <case>`** (in this case without `--retry-failed`. It runs as a new attempt). Completed stages become cache hits, and training is not duplicated (`training_runs` does not increase).

### 5.4 The worker was killed (its child process remained) (X24)

- Temporal does not retry a training stage (`maximum_attempts=1`).
- `factory reconcile` marks the orphan process `adopted` and supervises it until it ends (**this wait can last up to the profile's limit (10 minutes with lite)**. Open finding F2).
- A human stops the orphan. `--retry-failed` is refused when there is an `owner_dead` mark (the record that the worker was killed), even after the orphan is stopped (confirmed by X24 of Q05).
- **Note: there is no CLI to clear the `owner_dead` mark of the stage cache.** Only the controller of the experiment loop clears it, together with an audit record (normal runs of `factory pipeline run` do not clear it). Therefore, recovering from this state requires a human to stop once and decide (unresolved).

### 5.5 The worker and all child processes were killed (X25)

- `factory reconcile` marks the job `lost`. **The budget hold (reserved) remains as it is.** The operation to release it exists only in the API, not in the CLI (F1).
- The partial output (`model.json.partial`) is not quarantined and remains, but it does not enter the cache records.
- On resume, validate, split and features are not rerun, and only `train` runs one more time (the ledger has 2 jobs: `lost` and `succeeded`).

### 5.6 The training result was delivered, but the run was recorded as failed (X26a)

- When resumed with `--retry-failed`, `train` becomes a cache hit (`training_runs` does not increase).
- Even when the response to a write to the ledger is lost (X26b), the same activity is not recorded twice (an idempotent outbox).

### 5.7 The same request was sent twice (X27)

- The same content returns the same workflow (even if the request id and attempt differ).
- **Sending different content with the same workflow id is refused with `request_conflict`, the equivalent of 409** (nothing is started).

### 5.8 The Temporal DB was corrupted or lost (X28a)

- **Corrupted DB**: the server fails to start (`server_exited` or `start_timeout`. The reason cannot be told apart until `server.log` is read. F9). The DB is neither overwritten nor repaired. **A human restores the backup.** Then check with `factory temporal reconcile`.
- **Lost (finished runs)**: an empty server starts, and `workflow status` returns `workflow_not_found`. `reconcile` reports no difference (F3).
- **Lost (a running run)**: `reconcile` reports `ledger_ahead` (`workflow_missing`). Rerunning the same request completes with every stage a cache hit (training is not rerun). The lost Temporal history itself does not come back.

### 5.9 An attempt was made to pass a huge payload or raw text to a workflow (X29)

- It is refused with `PayloadRefused` before sending (a reason code). No workflow is created.
- The text does not appear in the exceptions, the worker and server logs, or the ledger.
- If an external client sends raw text, the worker refuses to decode it and starts nothing. That text remains in the Temporal history, so a human terminates the workflow.

### 5.10 The DB of a search study was corrupted (X28b)

- When the search in progress is resumed, the loop ends as `halted` (exit 1). The number of trials in the ledger does not change, and no new trial starts.
- The reason code is `step_error` (`corrupt_db` in `errors.log`). For a request with no trials, `study_refused` and `corrupt_db`.
- A human restores the study DB. The trial limit is enforced by the count in the ledger, and is not exceeded even if the count in the study goes back to 0.

### 5.11 kill switch (emergency stop)

- `factory stop --reason "<理由>"` cancels the workflows in progress and saves the state (`stopped`). However, it does not stop the server and worker made resident with `temporal start` and `temporal worker --detach` (record ○: C34). Those are stopped with `temporal worker --stop` and `temporal stop`.
- To resume, after a human runs `factory resume --reason "<理由>"` (an operator token is required), run `temporal run` with the same request (stages that are cache hits are not rerun).

Verification: 5.1 to 5.10 are ◎ (13 cases, evidence Q05 S1 13/13 of 2026-11-22). 5.11 is ◎ (S2 of J03). (For developers: `tests/scenarios/test_q05_m7_failures.py`)

## 6. When it does not progress or does not stop

| Symptom | Check | Action |
|---|---|---|
| `temporal run` is refused with `worker_not_running` (exit 1) | `factory temporal worker --status`, `factory temporal status` | Start the worker (`temporal worker --detach`). Training is refused without waiting, so it never appears to be stuck |
| `temporal run` is refused with `temporal_not_running` (no server). `pipeline run` starts the server and worker by itself, so it does not stop for this reason | `factory temporal status` | `factory temporal start` |
| Orphan processes remain | `ps`, the output of `factory reconcile` | A human checks and stops them. Stop only what the factory owns, with `factory temporal worker --stop` and `factory temporal stop` (`factory stop` does not stop the resident server and worker) |
| The training hold (budget) does not come back | The output of `factory reconcile` | Release is only through the API (F1). A human decides |
| The server does not start | The output of `factory temporal status` and the log in `.factory/temporal/` | Check for a port conflict, a corrupted DB (restore the backup), a version mismatch |

## 7. Limits of this dev server

- It is a single process for verification. It has neither HA nor fault tolerance, and is not for production.
- It does not progress while the Mac is asleep.
- `pipeline run` on real data (after `make fetch`) was not confirmed in M7. It was confirmed only with synthetic fixtures.
- The history SQLite can be rewritten by the same OS user (a limit of `native`. [10-security](../../design/10-security.md)).
- x86_64 (Intel Mac), and the growth of RSS and the DB over long periods (hours), have not been measured.

## 8. Verification status

Meaning of the marks: ◎ run, ○ record, △ description (the definitions are in "Marks of the verification status" in the README).

| Step | Mark | Basis |
|---|---|---|
| `temporal start`, `status`, `stop` | ◎ | Integration checks of J01 |
| `temporal worker --detach`, `temporal run`, `temporal reconcile`, `temporal workflow status` | ◎ | Integration checks of J03, fault injection of Q05 |
| Refusal of `temporal run` when there is no worker (exit 1, `worker_not_running`) | ◎ | Integration checks of J03 (`test_j03_pipeline_workflow.py`) |
| `temporal workflow cancel` | △ | Description (there is no direct check of this CLI. The cancellation itself is confirmed by the J03 test with the Temporal client) |
| `temporal worker --status`, `--stop` | ◎ | Integration checks of J03 (`test_j03_pipeline_workflow.py` runs them through the CLI) |
| `factory pipeline run --case anomaly_demo` (fixture) | ○ | Record on the real machine (C1, C1b): exit 0. Running on real data is unverified (△) |
| `factory stop` does not stop the resident Temporal | ○ | Records on the real machine (C33, C34) |
| `temporal worker --stop` and `temporal stop` (cleaning up the resident ones) | ◎ | Integration checks of J01 and J03. The record on the real machine (C13) is also exit 0 |
| Failures 5.1 to 5.10 | ◎ | Evidence of Q05 (13 cases, 2026-11-22) |
| `factory reconcile` (tidying the ledger) | ◎ | Checks of Q05 and J03 |
| Long-running operation on the real machine | — | Not measured |
