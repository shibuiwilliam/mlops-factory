<!-- translation-of: docs/user/runbooks/operations.md sha256:4df1de1c749e24b955a92e0db9521a2a892ff5a42290e15559b4c55c53aba901 -->
> English translation of [docs/user/runbooks/operations.md](../../../user/runbooks/operations.md). The Japanese original is canonical; if they differ, the original is right.

# Runbook: operations (start, stop, resume, rollback, human approval, kill switch, recovery)

Scope: the Factory on loopback on a single Mac (not HA). This document is a procedure, and **there is no record yet of a human carrying it out** (fill in the table at the end when it is carried out). The individual details are in [control-ledger](control-ledger.md), [human-review](human-review.md) and [mlflow](mlflow.md) (for developers: the design rationale is in [ADR-0052](../../../dev/adr/0052-runtime-release-integration.md) and [ADR-0064](../../../dev/adr/0064-final-acceptance-tooling.md)).

## Start

```bash
make doctor PROFILE=lite                  # 機種・容量・port・Claude CLIの診断（setup前でも動く）
make setup PROFILE=lite                   # ネットワーク：lockからの環境構築
make demo CASE=<case> PROFILE=lite        # MLflow → review → worker → routerの順に起動（常駐）
```

- If there is no release to deploy (or no valid permit), it stops at `waiting_human` and prints the review URL and how to resume. Waiting is not deployment.
- One start at a time (one case). If a port is in use, it does not start (it does not touch other processes).
- To go through the per-case procedure while recording its state, use `uv run factory report case --case <case>`. The state is kept in `.factory/control.sqlite`, and if it stops part way, it resumes from where it left off. `--status` only shows the recorded state (it does not run anything). The acceptance evaluation is done by a human ([acceptance evaluation procedure](acceptance-walkthrough.md)). Do not let Claude Code pass `--candidate` or `--request-id` (if they are passed, the acceptance step tries to run the acceptance evaluation (`make acceptance`). This step needs a [human operator token](#authentication-of-human-operations), and inside an agent's session it does not run and stops at `waiting_human`).

## Operations of M7 (Temporal, search, batch, asynchronous, console)

- **Running a pipeline** is a Temporal workflow. `factory pipeline run` starts a dev server and a worker for this run and stops them when it ends. The procedure for when it stops during training (the worker dies, the server stops) is in the [Temporal operations procedure](temporal.md). It does not retrain automatically.
- **Search** (`factory tune run`, only for `anomaly_demo` and `forecast_demo`) follows the [search guide](../guides/tuning.md). The dev values of the search are optimistic.
- **Batch inference** (`factory batch submit`) and **asynchronous inference jobs** (`/v1/jobs`, provided only by a serving worker with `--jobs on`) run as Temporal workflows. Every route of `/v1/jobs` needs `Authorization: Bearer <actor token>` (without it, 401 `unauthorized`. Record ○). The result of a job is obtained through the released router, so without a router the job ends as `failed` (`upstream_unavailable`, 503) (record ○). A job is cancelled with `DELETE /v1/jobs/<job_id>` (it cancels a running job). DELETE on a succeeded job deletes its result, and failed or expired jobs cannot be cancelled (409).
- The **management console** (`factory console serve`, `127.0.0.1:8300`) is a separate entry point for viewing all screens in a browser. **There is no login. Both viewing and operations are unauthenticated.** Any process on this Mac that can reach `127.0.0.1:8300` (including an agent's `curl`) can perform the stop, clear, cancel and review operations. This is not a safe mechanism; it is a limit the user accepted. Do not forward the port outside. Operations are performed with the authority of the operating actor determined at startup (an actor that has the role of a registered human; it can be specified with `--as <actor-id>`), and the existing policy decides. When no actor can be determined, it starts view-only and operations are disabled. Starting it needs `make setup`. Registering an actor is not needed for viewing only. After registering, the console needs a restart (because the actor is determined at startup). **Issuing and revoking permits cannot be done in the console.** They are done with `factory permit issue` and `factory permit revoke` (CLI) and on the review screen of `factory permit serve` (:8200). An actor with the agent role cannot be the operating actor (startup is refused). However, any local process, including an agent's `curl`, can operate as the resolved actor. The procedure is in the [management console guide](../guides/console.md) (for developers: decision record D-3 of [ADR-0073](../../../dev/adr/0073-console-usability.md)).
- `make stop` and `factory stop` stop the runtime of `make demo` (supervisor, review, MLflow) and the inference jobs in progress, and save the state. Cancelling a pipeline workflow in progress is 5.11 of the [Temporal operations procedure](temporal.md). **The resident Temporal server and worker are not stopped** (those started with `temporal start` and `temporal worker --detach`. Record ○). To stop them, use the following two.

## Stop

```bash
make stop                                 # Ctrl-Cでも同じ。所有するprocessだけを停止し状態を保存（常駐のTemporalは対象外）
uv run factory temporal worker --stop     # 常駐の worker を止める（記録されたものだけ）
uv run factory temporal stop              # 常駐の Temporal server を止める（DB は残る）
```

Stopping sends SIGTERM to the whole process group, then a grace period, then SIGKILL. It does not touch processes whose pid, start time and token do not match the ledger (it shows them as `not_owned`). The DB, the artifacts and the MLflow storage remain.

## Resume

- Run `make demo CASE=<case>` again: it deploys the recorded release again (no new permit is needed. If the permit has expired or been withdrawn, it refuses).
- After a crash or restart, first run `uv run factory reconcile` (the table in [control-ledger](control-ledger.md)).
- The per-case procedure continues from the ledger: `uv run factory report case --case <case>`. Finished steps are not repeated, and a step that ended part way is redone from that step. For a failed step, fix the cause and then use `--retry` (at most 3 attempts). If `--candidate` and `--request-id` are passed, the acceptance step runs `make acceptance`. This step runs only when the environment variable `FACTORY_OPERATOR_TOKEN` holds a human operator token (the driver does not ask for the token. The token is passed only to this step). When there is no token, it cannot be authenticated, or it lacks the acceptance evaluation role, or inside an agent's session, it stops at `waiting_human` without starting the step. In that case the attempt is not counted (only a `not_started` record remains in the ledger), and `--approve` is not needed either. A human passes the token outside the agent's session and runs the same command. Do not let Claude Code pass these two; the acceptance evaluation is run by a human.

## Authentication of human operations

The following operations are human operations. They are authenticated with the **operator token** of a registered human actor, and calls that cannot be authenticated are refused with a reason.

| Operation | Command | Roles that can run it |
|---|---|---|
| Registering an actor, reissuing a token | `uv run factory permit actor-add --actor-id <id> --role <role>` (interactive terminal only) | A registered human actor (any role. The approval policy has no rule for this operation. [Limits](#limits-of-this-authentication)) |
| Clearing the kill switch | `uv run factory resume --reason "<理由>"` | A registered human actor (any role. The approval policy has no rule for this operation. Broader than clearing from the console: [limits](#limits-of-this-authentication)) |
| A human's decision in the development loop (development of this project itself) (resume, abandon) | `uv run --frozen python -m mlops_factory.loops.dev human-resume <TASK> --reason "<理由>"` (abandon is `abandon`) | A registered human actor (the approval policy has no rule for this operation) |
| Acceptance evaluation | `uv run factory acceptance …`, `make acceptance …` | `model_operator`, `evaluation_owner` (the human roles of `evaluate` in the approval policy) |

- A **human role** is anything other than `agent` and `service`. Tokens of `agent` and `service`, and actors with loop names (`dev-loop`, `ops-loop` and so on), are refused. A loop name cannot be registered with a human role (`loop_actor_name`), and it is not counted as a human either.
- **How to pass the token**: the environment variable `FACTORY_OPERATOR_TOKEN`, or hidden input on an interactive terminal (`operator token:`). On a terminal that cannot hide input, it refuses without reading. It cannot be passed as a command argument. The token is never displayed or recorded. After authentication, the command removes this variable from its own environment (it is not passed to later processing or child processes. A variable set in the terminal remains, so `unset` it after your work).
- **Records**: the ledger and the audit keep the id of the authenticated actor. `--actor` and `--role` can be omitted. If given, they are refused unless they match the authenticated actor (`actor_mismatch`, `role_mismatch`). Earlier records are not rewritten.
- **Exit codes**: a refusal is 1 (the reason code is shown); when the token cannot be passed (no environment variable and not an interactive terminal), 64.
- **Agent sessions**: in an environment where any of the environment variables `FACTORY_AGENT_SESSION`, `FACTORY_CLAUDE_CHILD`, `CLAUDECODE` is `1`, the human operations above are refused (reason code `inside_agent_session`). It refuses before asking for the token. Resolving an incident (`ops resolve`) and promotion in the factory loop are refused by the same marker. Running the development loop (`make loop`) is not refused. Claude child processes started by the loop carry the marker, so the human operations above are refused from those processes.

### The first registration (when there is no operator yet)

1. On your own terminal (an interactive terminal, outside an agent's session), run `uv run factory permit actor-add --actor-id <自分のid> --role model_operator`. `model_operator` is a role that can both issue permits and run the acceptance evaluation.
2. Only when no token has been registered yet, it registers with just a confirmation (`y`). If the first actor does not have a human role, it is refused. If you do not answer `y` to the confirmation, nothing is registered and the refusal is kept in the audit (`not_confirmed`).
3. The registration is kept in the approval audit (`actor_registration_intent`, `actor_registered`, `bootstrap: true`. The operating actor is empty). `uv run factory permit verify` checks the integrity of the audit. If `actor_registered` cannot be written after the registration, it prints a warning and shows the token (the preceding `actor_registration_intent` remains).
4. The displayed token is shown only once. Keep it outside the project. From the second person onwards, a registered human's token is required.

When the registration file (`.factory/operator/tokens/actors.json`) cannot be read, is corrupted, has permissions looser than `0600`, or is not a regular file (including a link with no destination), it is not treated as "there is no operator"; everything is refused (`actor_registry_unreadable`). A human fixes the cause (for permissions, `chmod 600`). When it cannot be fixed, or when the registry has come to contain no human actor at all, a human moves the file somewhere else and then redoes the first registration (all tokens up to then become unusable).

### Limits of this authentication

- **Operations in the management console are not authenticated** ([management console guide](../guides/console.md)). Any local process that can reach `127.0.0.1:8300` (including an agent's `curl`) can, without a token, perform stop, **clearing the kill switch**, cancel, and holding and rejecting reviews, as the actor determined at startup. The authentication of `resume` in the table above is about the CLI; it does not prevent clearing from the console.
- **An agent running as the same macOS user can use tokens it can read.** A token left in an environment variable, or saved in a file or a note, can be used for authentication if the agent can read it. Do not set `FACTORY_OPERATOR_TOKEN` in a terminal that starts agents.
- The agent session marker is a cooperative signal. A process of the same user can remove the marker. A pseudo-terminal passes the interactive-terminal check. Deleting the registration file and redoing the first registration, calling the Python API directly, and rewriting the ledger directly are not prevented by this authentication. This is not a permission boundary.
- **Any registered human (for example a `reviewer`) can register or reissue any actor, including `model_operator`.** That is, a person with a `reviewer` token can create a `model_operator` actor and use its token to run the acceptance evaluation or issue permits. Reissuing another person's actor makes the previous token unusable, and operations with the new token are recorded under that actor's id (the reissue itself is kept in the audit under the id of the person who ran it).
- **The CLI `resume` can be used by a broader range of people than clearing from the console.** The CLI lets any registered human clear it regardless of role. Clearing from the console is possible only when the role of the actor determined at startup is included in `stop` of the approval policy (for humans, `model_operator` and `factory_admin`). However, the console does not authenticate the caller.
- The Python entry point `isolation.evaluate.evaluate_isolated` that goes through the acceptance intake ([isolated profile](isolated-profile.md); it can be called from a script) does not authenticate the caller and does not look at the agent session marker. It uses the same quota as acceptance (the number of holdout uses).
- The child processes in which the development loop runs checks (verify and so on) do not inherit the agent session marker. No operator token is passed to them, but the limits below apply as they are to the code that runs there.
- `permit issue`, `permit revoke` and `permit settings` decide by the token and the role in the approval policy, but do not look at the agent session marker. `report case --approve` does not use a token and does not authenticate the caller.

## Human approval

1. Check the reason for `waiting_human` and the review URL (`factory report case --case <case> --status`, or the output of `make demo`).
2. For the review, start `uv run factory permit serve` (127.0.0.1:8200. The port is free after the case driver stops `demo`) in another terminal, read the evaluation report and the Model Card, and issue a release permit with the token of a human authority (`business_owner` and so on) (`factory permit show` → `factory permit issue --report <digest> --review <digest>`). **Tokens of agent and service are refused.** For how to pass the token, see 4.5 of the [per-case guides](../guides/cases/README.md).
3. Record it to the driver: `uv run factory report case --case <case> --approve demo --by <自分のid> --role <role>`, then `uv run factory report case --case <case>`. `--role agent|service` is refused.
4. This approval record is only permission for the driver to continue, not a deployment permit (without a permit, demo does not deploy).

## Switching deployments and rollback

```bash
uv run factory release status --case <case>
uv run factory release deploy --case <case> --candidate <digest> --permit <permit-id> --shadow-input <parquet>
uv run factory release rollback --case <case> --reason "<理由>"      # 置き換えた前のreleaseへ
```

A switch starts Green and checks it, atomically switches the route under the permit, and drains Blue. A rollback returns to the previous release (the reason is kept in the operation record). If an operation stopped part way, use `factory release reconcile`.

## kill switch

```bash
uv run factory stop --reason "<理由>"      # flagを立て、所有jobを止める。新しい予約は拒否される
uv run factory resume --reason "<理由>"   # 原因を確認してから人が解除（人の操作者 token が要る。監査に残る）
```

Clearing goes through the [authentication of human operations](#authentication-of-human-operations) (clearing from the console is not authenticated). While the kill switch is set, the per-case procedure (`report case`) does not start the next step and ends with `stopped` (exit 77), and reservations of real Claude costs are refused as well. The search and experiment loops (`tune`, `experiment`) stop with exit code 75, as the equivalent of `stopped`.

## Recovery

| Symptom | Check | Action |
|---|---|---|
| A process remains, a port is blocked | The output of `factory stop`, `ps` | Do not touch `not_owned`. `make stop` only your own |
| A step stays `running` (the driver died) | `running`/`incomplete` in `factory report case --case <case> --status` | The next `factory report case` marks it `lost` and continues from that step |
| The same step keeps failing | The `exit_code` of the job in the ledger, the logs in `.factory/reports/case-runs/<case>/` | Fix the cause. It stops after 3 attempts. Do not rerun blindly |
| The audit chain is broken | `factory db verify` | [control-ledger](control-ledger.md) |
| The verdict is `inconclusive` or fail | "Adoption and current state" in the Model Card | **Keeping the status quo** is the normal result. Do not make it a reason to retry |

## Record of execution

| Date and time | Person in charge (id, role) | Operation | Result, notes |
|---|---|---|---|
| (not carried out) | | | |
