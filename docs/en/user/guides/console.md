<!-- translation-of: docs/user/guides/console.md sha256:a8947e84234d9abe9df6516299562fe4329285d25d7a438fcdab67a9d67f2336 -->
> English translation of [docs/user/guides/console.md](../../../user/guides/console.md). The Japanese original is canonical; if they differ, the original is right.

# Management console guide (starting, viewing, operating, checking)

In a browser, you see the progress of Getting Started, the overview, cases, models, releases, inference, monitoring, the ledger, operations, pipelines, search (parameter search), development and asynchronous jobs. You can also read quick runs, MLflow experiments, evaluation reports, data and records, and the timeline of runs ([4.9](#49-reading-the-records-of-development-experiments-and-inference)). **There is no login. Both viewing and operating need no authentication.** Stop, resume, cancel and review operations run with the authority of the "operating subject" decided at start (an actor with a registered human role). **The source of truth for state is the ledger and the evidence; the console is only an entry point for display and operations.** The existing dashboard (`factory dashboard build`), the review screen (`factory permit serve`, :8200) and the CLI remain, and all of them use the same source data.

The management console is a set of **screens for looking at state** and an entry point for a small number of **open operations**. The main entry point for machine learning work is Claude Code; the console is a screen that supports it. The screen language can be switched between English and Japanese ([4.7](#47-display-language-english-and-japanese)).

> [!CAUTION]
> **Any process on this Mac that can reach `127.0.0.1:8300` can operate it.** This includes processes of other users and `curl` run by Claude Code (an agent). Whether it is a person is not distinguished. This is not a secure mechanism. It is an entry point for verification that the users of this Mac use while accepting that limit ([Chapter 3](#3-limits-of-operations-must-read)).
>
> A single user uses it on this Mac only. Do not use it in setups that forward the port outside, connect remotely, or are used by several users.

The verification status is at the [end](#9-verification-status) (◎ a test or a record was run, ○ confirmed by a manual record, △ description only).

## Using the console screen by screen (quick tour)

The images in this section were taken of the console running on the e2e fixture (a small project of **synthetic data**). **They are neither real data nor the results of real training.** The values in the images (for example `0.4 usd`, `0.64`) are fixture values. The dates in the images are the times the images were taken. The Japanese and English wording on the screens is wording the console displays itself (it is not a translation made by this document).

**Some screens have no image.** The images were taken before the Quick, Tracking, Evaluations, Data & Reports and Activity screens were added, so these 5 screens do not appear in the list on the left (the nav). There are no images of these 5 screens, of the experiment loop detail, or of the inference breakdown. How to use them is explained in the text of [4.9](#49-reading-the-records-of-development-experiments-and-inference).

Read this first (details in [Chapter 3](#3-limits-of-operations-must-read)).

- **The images were taken before the case names were changed.** The case names in the images are the old names (such as `anomaly`), and the current screens show the new IDs (such as `anomaly_demo`). Records written under an old name are shown together under the same case.
- **This console has no login.** Both viewing and operating need no authentication.
- **Any process that reaches `127.0.0.1:8300` can operate it, whoever it is.** This includes other processes on the same Mac and `curl` run by a Claude Code agent. Whether it is a person is not distinguished.
- **Issuing and revoking a permit (deployment permit) are not in this console.** Do them with the CLI's `factory permit issue` and `factory permit revoke`, or on the review screen (`factory permit serve`, :8200).

1. **Start it and open it in a browser.** Start it with the following command and open `http://127.0.0.1:8300/` in a browser. To stop it, press Ctrl-C ([Chapter 2](#2-starting)).

   ```bash
   uv run factory console serve
   ```

   The images were taken of a console started with the operating subject given by `--as <actor-id>` (a registered human actor). When there is no registered human actor (or there are several and no `--as`), the console starts read-only, and the band at the top reads "閲覧のみ" (`Read-only.` in the English display) instead of "Operations are open" (the reason and how to fix it are in [2.1](#21-the-operating-subject-decided-at-start)).

2. **Read Getting Started.** It is the first item in the list on the left. It describes what you can do, what you cannot do, a 3-minute walkthrough and how to operate.

   ![The Getting Started screen. At the top is the "Operations are open" band, Getting Started is first in the list on the left, and the body has bullet lists "What you can do" and "What you cannot do"](../../../user/guides/images/console/01-getting-started.png)

   What to look at: "What you cannot do". It says that acceptance evaluation cannot be run, and that models cannot be promoted or deployed (Blue/Green switching). The `factory permit issue` and `factory permit revoke` in the image's line "Issuing and revoking a deployment permit (permit) cannot be done in this console" are CLI commands, not console operations. Issuing and revoking a permit are done with the CLI (that CLI needs the operator token) and on the review screen (:8200). The console does not use a token and has no field to enter one.

3. **See the whole picture in the Overview.** It shows the operating subject, the state of the kill switch, the profile and the budget. Values carry a "measured" or "not measured" mark.

   ![The Overview screen. The operating subject operator, the role model_operator, a "measured" mark in the state field and a "not measured" mark in the budget field are visible](../../../user/guides/images/console/02-overview.png)

   What to look at: the meaning of the marks. "not measured" means it was not measured; it is not 0.

4. **Choose a Project and a Model.** Choose a case from the "Project" drop-down at the top. When you choose a project, a "Model" drop-down also appears next to it (on a narrow screen it wraps below. In the images of steps 1 to 3 no project is chosen yet, so "Model" does not appear). The chosen values stay only in the URL query and are not saved on the server ([4.1](#41-project-and-model-filtering-by-case)).

   ![The Models and candidates screen. The project is anomaly and the model is "All models of anomaly". A "Global" note says that the kill switch is not filtered by project](../../../user/guides/images/console/04-models-project-selected.png)

   What to look at: information that does not belong to a case is marked "Global". Something that cannot be filtered is never made to look filtered.

5. **Open an explanation chip ⓘ.** Move with Tab to the small ⓘ next to a heading or an item name and press Enter or Space to open the explanation. Esc closes it ([4.2](#42-explanation-chips--reading-what-the-words-on-a-screen-mean)).

   ![The Operations screen with an explanation chip open. The explanation of the stop ⓘ is shown, its heading is Stop (kill switch), and its items appear in the order meaning, how to read, caution, what happens, who can run it](../../../user/guides/images/console/05-explanation-chip-open.png)

   What to look at: an explanation is a description. It is not a basis for pass/fail or deployment decisions.

6. **Switch the language.** Choose from the drop-down in the "Language / 言語" field at the top (English and 日本語). The chosen language goes only into the URL's `lang` and is not saved ([4.7](#47-display-language-english-and-japanese)).

   ![A screen in English. The language in the header is English, the band reads "Operations are open: they run as operator (model_operator)" in English, and the list on the left is also in English](../../../user/guides/images/console/06-language-select-en.png)

   What to look at: ledger and API values (state names, digests, commands) stay in English when you change the language.

7. **Switch a chart to "Show as table".** Press "Show as table" under a chart's heading and the same values appear as a table. Press "Show as chart" to return to the chart.

   ![A chart of the number of candidates per case. Under the chart's heading is a "Show as table" button; the bar for anomaly reads 6 and fraud and others read 0](../../../user/guides/images/console/03-cases.png)

   ![A screen showing the values of search trials as a table. The columns are value (dev value, dev_metric), the lower and upper ends of the 95% interval, and adopted or kept. The interval reads "no interval recorded", and there is a "Show as chart" button](../../../user/guides/images/console/14-chart-as-table.png)

8. **On the Operations screen, go as far as the confirmation step of stopping the kill switch.** Open "Operations", enter a single line of 3 to 200 characters as the stop "reason", and press "Review and confirm". The confirmation step shows what happens, who runs it, whether it can be undone and what is left in the audit. **Nothing is sent until you press "Stop everything".** To give up, press "Back".

   ![The stop field of the Operations screen. There is an input field for the reason, and the "Review and confirm" button below it looks grey while the reason is empty](../../../user/guides/images/console/07-operations-open.png)

   ![The stop confirmation step. The explanation that the kill switch is set immediately and that running jobs are stopped, the one-line reason, and the "Back" and "Stop everything" buttons are visible](../../../user/guides/images/console/08-operations-confirm.png)

   This image was taken at the confirmation step. "Stop everything" was **not pressed**. A stop affects the whole factory and refuses new work until someone resumes it. Resuming needs a reason, and stopped jobs are not restarted by resuming. It is not an operation to press as a try.

9. **Look at the Ledger, Pipelines, Search and Inference.** The Ledger shows budget reservations and limits, Pipelines the state of workflows, Search the Optuna trials, and Inference aggregates of calls.

   **Ledger**: see budget reservations and limits, and the value of claude cost.

   ![The Ledger screen. The budget table has a row with limit 10, committed 0.4, held 0, remaining 9.6, and the value of claude cost held usd is shown as "not measured"](../../../user/guides/images/console/09-ledger.png)

   **Pipelines**: see the state of the Temporal server and the list of workflows. In the fixture that was photographed, the server is stopped, and a note says so.

   ![The Pipelines screen. The Temporal server is shown as stopped, with the note "Workflow states below come from the ledger's record of each workflow, not from Temporal's own history"](../../../user/guides/images/console/10-pipelines.png)

   **Search**: "Search" in the nav (the screen's heading is "Parameter search"). These are Optuna trials, and dev values are shown as "optimistic". They are not results of acceptance evaluation.

   ![The Parameter search screen. At the top is the caution "The value chosen by the search is optimistic", and the number of searches 1 and the information of the search for case forecast are visible](../../../user/guides/images/console/12-search.png)

   **Inference**: aggregates of counts, latency and errors. The request inputs and predicted values are not shown. Below this follow a breakdown by candidate, release and backend, the counts of job results, and the state of explanations (not visible in the image below).

   ![The Inference screen. It reads "Aggregates only: no request input and no prediction is shown", and a bar chart of response latency (p50 and p95) is visible](../../../user/guides/images/console/13-inference.png)

10. **How to read a screen with no data.** "No data" means there is no record to draw in that chart. "not measured" means it was not measured. Neither is 0. A value that was not measured is never shown as 0 or as a blank ([Chapter 4](#4-screens)).

    ![The Monitoring and review screen. The chart frame reads "No data", and the verdict value in the table is "未測定" (not measured)](../../../user/guides/images/console/15-empty-state-monitoring.png)

### When something does not work

- The screen is blank, or a 404 `not_found` appears → `console/dist` may not exist yet. Build it with `make console-build` ([Chapter 1](#1-preparation)).
- The band at the top reads "閲覧のみ" (`Read-only.` in the English display) → the operating subject was not decided. The reason and how to fix it are in [2.1](#21-the-operating-subject-decided-at-start).
- Right after you open the stop confirmation step, the confirm button cannot be pressed (for 600 ms after it opens). Wait a moment, then press it ([Chapter 5](#5-operations)).
- An operation returns 403 → the role of the operating subject does not match that operation's table (see the warning in [2.1](#21-the-operating-subject-decided-at-start)). `business_owner` is a review role, not a role for console operations.
- The Overview, Cases, Release, Monitoring, Ledger and other screens do not load and the API returns 503 (`dashboard_unavailable`) → check whether the control ledger, or `runtime/`, `events/predictions/`, `reports/` (the output of evaluation, drift and batch) or `replays/` under `.factory`, contain symbolic links or things that are not regular files (such as FIFOs). Also check that the locations of `contracts/cases/<case>/data.yaml` and `evaluation.yaml` are regular files (or links pointing to them). The console does not open such files. The screen does not show which file is the cause. Once you turn them back into ordinary directories and files, they are shown from the next load.
- A route, the Temporal state or a case contract is shown as "unreadable" → check whether `.factory/runtime/routes/`, `.factory/temporal/server.json` or `contracts/cases/` contain things that are not regular files (under `.factory`, symbolic links are not read either).
- The whole screen or the stop operation stops responding → if a request that tried to read something that is not a regular file (such as a FIFO) remains, the whole console can stop. In particular, operations read `contracts/policy/operations.yaml`, the files next to the control ledger and `.factory/temporal/server.json` (for cancelling a workflow) without checking their type. Turn the offending file back into an ordinary file and restart the console.

## 1. Preparation

| Item | Content | Check |
|---|---|---|
| Node | 22.13 or later and earlier than 25 (`engines` in `package.json`; check with `node -v`). **A person installs it** (`setup` does not install it) | ◎ (this environment has Node 22.14.0) |
| npm | 10 or later (comes with Node) | ◎ (11.4.2) |
| Fetching dependencies | `make console-setup` (uses the network; `npm ci --ignore-scripts`, exactly as in the lockfile) | △ (a step a person runs) |
| The screen body (`console/dist`) | Build it with `make console-build` (`npm run build`). `console/dist` is gitignored and is not in the repo. Without it, the screen (HTML) does not appear (Chapter 2) | △ (there is no record of running `make console-build`) |
| Chromium | Needed only for real-browser checks. `npx playwright install chromium` (uses the network; once only) | ◎ (this environment uses r1254) |
| Ledger and initial setup | `make setup PROFILE=lite` has been run (the control ledger `.factory/control.sqlite` exists) | △ (without the ledger, `console serve` stops with exit 4) |
| Operating subject (actor) | **No registration is needed just for viewing.** To operate, there must be exactly one actor with a **human role**, or an actor that can be given with `--as` (Chapter 2). Register with `uv run factory permit actor-add --actor-id <id> --role <role>` (run in an interactive terminal; the token is shown only once). **Registrations are read at start, so the console must be restarted after registering** | △ (there is no record of running `permit actor-add` in an interactive terminal). Resolving the subject itself (reading the registrations, `--as`, starting read-only) is ◎ (for developers: `tests/integration/test_y11_open_start.py`, `tests/integration/test_y20_console_open.py`; these tests register with `register_actor`) |
| Actor token | Used by `/v1/jobs` (asynchronous inference) and others. **The console does not use a token** (and has no field for it) | △ (the console's tests check that it does not use a token. Checking the `/v1/jobs` path is in another guide) |

When dependencies are missing, the console checks stop with a reason (they do not pretend to succeed). For example: `console_deps_missing` (run `make console-setup`), `node_missing` (a person installs Node).

## 2. Starting

```bash
uv run factory console serve                      # 既定：127.0.0.1:8300。閲覧も操作も認証なし（操作の主体は起動時に決まる）
uv run factory console serve --as <actor-id>      # 操作の主体を、登録済みの人の actor に指定する
uv run factory console serve --port 8310          # 別の port（使用中なら他のプロセスには触れず失敗する）
```

(The comments in the block above say: the default is 127.0.0.1:8300, with no authentication for viewing or operating, and the operating subject is decided at start; the second line sets the operating subject to a registered human actor; the third line uses another port, and if it is in use the start fails without touching other processes.)

- Open `http://127.0.0.1:8300/` in a browser. There is no login screen. To stop it, press Ctrl-C.
- `--host` accepts only loopback values (`127.0.0.1`, `localhost`, `::1`). Anything else is refused (exit 64).
- It runs as a separate process on a separate port from the inference API (the router on `:8000`, the workers on `:8101` and `:8102`).
- The start line shows the current operating subject (as written in the code). For example: `console listening on http://127.0.0.1:8300 (loopback only; no login; operations run as <actor-id> (<role>); anyone who reaches this port can operate)`. When there is no subject, `READ-ONLY: no operating subject` and how to fix it are shown.

### 2.1 The operating subject (decided at start)

The subject is decided once, at start; after that, every write re-reads the registrations to check it.

| Situation | Start | Operations |
|---|---|---|
| `--as <actor-id>` names a registered human actor | Starts | Operates with that actor's role |
| `--as` is omitted and there is exactly one registered human actor | Starts. Shows that it was chosen automatically (`auto_selected`; it can be pinned with `--as`) | Operates as that actor |
| There is no registration at all (no file, or an empty one) | Starts **read-only** | Disabled. Reason `no_actor_registered`, remedy `factory permit actor-add` |
| There are registrations but no human actor (only agents and services) | Starts read-only | Disabled. Reason `no_human_actor` |
| There are several human actors and no `--as` | Starts read-only | Disabled. Reason `several_human_actors`, remedy `--as <actor-id>` |
| `--as` points to an unregistered actor | **Start refused** (exit 4, `subject_unknown`) | — |
| `--as` points to an agent or service actor | **Start refused** (exit 4, `subject_not_human`) | — |
| The registration file is broken, or its permissions are not 0600 | **Start refused** (exit 4) | — |
| After the start, that actor disappeared from the registrations, or its role or token changed | Writes get 403 `subject_changed`. The code re-reads the registrations on every write and compares them with the values at start, so if you put the registrations back as they were at start, writes go through again | Put the registrations back as they were at start. To change the subject, restart the console and decide again with `--as` or otherwise (the remedy wording on the screen is "restart the console") |

`GET /api/me` returns `can_operate`, the subject's `actor_id` and `role`, the reason it cannot operate (`reason`) and how to fix it (`remedies`).

> [!WARNING]
> **If you register exactly one `business_owner` actor, it is resolved as the subject and the screen shows "Operations are open". However, all 5 operations get 403 from the role table.** `business_owner` is the role for reviewing (approving) permits, not a role for console operations (`contracts/policy/operations.yaml`: stop, resume and cancel are `model_operator` and `factory_admin`; review is `reviewer`). To operate from the console, register a human actor with `model_operator` or `factory_admin` (stop, resume, cancel), or a human actor with `reviewer` (review). The band at the top of the screen ("Operations are open" or "Read-only") gives the same answer.

### 2.2 Exit codes (when the start is refused)

| Exit | reason | Meaning | Remedy |
|---|---|---|---|
| 64 | `host_not_loopback`, `bad_port` | `--host` is not loopback, or the port is out of range | Give a loopback value and a port from 1 to 65535 |
| 3 | `no_project_root` | This directory is not the project root | Run it in the project directory |
| 4 | `actor_registry_permissions` | The permissions of the registration file are not 0600 | Set the file's permissions to 0600 (its location is `.factory/operator/tokens/actors.json`) |
| 4 | `actor_registry_invalid` | The registration file exists but is broken (not JSON, wrong shape, invalid role, a directory, a broken symlink, and so on) | Check the registration file. If there is none, create it again (`factory permit actor-add`) |
| 4 | `subject_unknown`, `subject_not_human` | `--as` is unregistered, or points to an agent or service | Give a registered human actor with `--as` |
| 4 | `ledger_missing` | There is no control ledger | Run `make setup PROFILE=lite` |
| 4 | `ledger_unavailable`, `ledger_invalid`, `ledger_audit_broken` | The control ledger cannot be opened, has the wrong shape, or its approval audit chain cannot be verified | Check the ledger file (`uv run factory db verify`, `uv run factory permit verify`) |
| 5 | `port_busy` | The port is in use | Give another port with `--port` (it ends without changing anything) |
| 6 | `bind_failed` | The port cannot be opened (for a reason other than being in use) | Give another port |

## 3. Limits of operations (must read)

- **There is no login.** Whoever operates, it is recorded under the name of the operating subject (the actor decided at start). The console does not check whether it is a person.
- **Any process on this Mac can operate it.** If it can connect to `127.0.0.1:8300`, a process of another user, or `curl` run by a Claude Code agent, can stop and resume the kill switch, cancel jobs and workflows, and hold or reject reviews. HTTP alone cannot tell a person from an agent.
- The Claude Code hook (`console_write_attempt`) refuses, as a supplement, direct POSTs from an agent to the console's write API. It can be bypassed with `bash -c` and the like, and it has false positives. **It is not a guarantee.**
- The operating subject is decided from the registration file (`.factory/operator/tokens/actors.json`). Processes of the same user can edit this file.
- **What it prevents**: operations from pages of other sites (Origin, CSRF, no CORS), DNS rebinding (the Host check), permit writes (not in the console), display of raw data, missing audit entries (if the audit intent row cannot be written, the operation is not run; except `stop`).
- **What it does not prevent**: operations by processes on this Mac that reach the same loopback. Self-approval by an agent's `curl` (the policy requires a human role, but the console does not authenticate the caller. What can be run from the console is only stop, resume, cancel, and holding or rejecting a review; approving a permit or running an evaluation is not possible). Port forwarding (it would allow operation from outside as well. The console binds only to loopback and forwarding is prohibited. At start, only the binding can be checked; whether to forward is the user's responsibility).
- This limit was accepted by a person in decision record **D-3** (2026-11-23) (for developers: ADR-0073).

## 4. Screens

The nav has 18 items (Getting Started is first).

| Screen | What you see | Operations |
|---|---|---|
| Getting Started (`/getting-started`) | What this console can and cannot do. A 3-minute walkthrough, a map of the screens, how to read them, how to operate, and an entry to the glossary | None |
| Overview | State, budget, kill switch, running processes. The number of quick runs created in the last 7 days and the number of MLflow experiments (including deleted and default experiments; the same count as the Tracking screen). When something cannot be measured, it shows "not measured" with the reason, and does not show 0 (when the directory of quick runs does not exist, it is a measured 0) | None (kill switch operations are on the "Operations" screen) |
| Cases | The contracts and current candidates of the 6 cases. The case detail (`/cases/:case`) shows the pipeline stages and links to the candidates. If there is a candidate document that cannot be read (was refused), it is not known which case it belongs to, so the number of candidates and the latest candidate of every case are shown as "refused". Counts on a screen filtered by Model are "not measured", and an empty list is not written as "none" | None |
| Models / candidates (Models) | The list of candidates. The detail (`/models/:digest`) shows the digest, the registry version, a summary of the Model Card, a summary of explanations, the inference backend, a lineage diagram and the recorded dev metrics (optimistic; when there is no record, the reason). If there is an explanation report that cannot be read, it is not known which candidate it belongs to, so the number of explanations becomes "refused". The state is shown only when a readable report is unfaithful; otherwise it is "refused", with the state of the readable reports noted | None |
| Release / deployment (Release) | Blue/Green, A/B, permits, route generations. The detail (`/releases/:release`) shows the history of operations | None |
| Inference | Aggregates of counts, latency and errors and, below them, a breakdown of answered attempts by candidate, release and backend (counts of attempts, successful responses, errors, timeouts and refusals, and the latency of successful responses; live and simulated are separate rows), the results of batch and asynchronous inference jobs (only counts per storage location, case and state), and the state of explanations per candidate (the worst state of the attached explanation reports; unfaithful is shown as unfaithful) with the number of online explanation requests. Per-request records, inputs and predictions are not shown. The backend is not in the attempt records; what is shown is what the candidate document records. Requests refused before reservation have no record and are not counted. An explanation is a diagnosis, not a basis for causes or for adoption decisions. When a storage location cannot be read, it is shown as "unreadable" or "refused", not as "none" or 0. When there are records that cannot be assigned, counts are shown as lower bounds, and rates and latency may be left out. When there are too many records, no part of the breakdown is shown, and that is stated | None |
| Monitoring and review | drift, feedback, the review queue (only counts and states; inputs and labels are not shown) | None |
| Ledger | Jobs, budget reservations, events | None |
| Operations | The state of the kill switch. Stop and resume, cancelling a job, cancelling a workflow, holding or rejecting a review. The list of permits (view only) | §5 |
| pipeline (Pipelines) | The state of each stage of a Temporal workflow, cache hits, duration, RSS. The detail is `/pipelines/:workflow` | None |
| Search (the screen's heading is "Parameter search") | Optuna studies (trial table, progression of the objective value, ranges, best trial). The experiment detail is `/experiments/:request` | None |
| Development | Progress of experiment loops and development loops (hypotheses, trials, budget, stop reason). The experiment loop detail (`/development/:loop`) shows the result of each proposal (adopted, kept, failed, refused and so on) with refusal reason codes, dev values and intervals (optimistic), the stop reason, and the parameter search trials and progression. The hypothesis sentence is free text, so it is not shown; only a content marker and the number of characters are shown. Parameter values are shown only when they are inside the range the loop may tune. An item that is stored but cannot be read is shown as "unreadable", distinguished from "not recorded", and that event is counted. When there are unusable events, the counts that depend on them are refused, and proposals without a result are shown as "unknown". A value that cannot be held as a hypothesis is shown as "invalid" and not displayed. The number of hidden values and of values left out by the list limit is also shown. When there is a loop for which it cannot be read whether it searches, or a decision that cannot be read, it does not show "no search" or "nothing adopted" but shows unknown | None |
| Inference jobs | The states of asynchronous jobs (`/v1/jobs`) and batch jobs. The detail is `/jobs/:job` | None |
| Quick | The list (`/quick`) and detail (`/quick/:run`) of runs of `factory quick run`. The states of the 10 steps, the counts of the split and the search, the verdicts of the comparison with the dummy and linear baselines (the 4 words better, worse, no_detectable_difference, inconclusive) with intervals, warnings, importances, the ledger's audit events and the run's command (only as a string; the console does not run it). Dev evaluation only; it does not connect to acceptance, permits, deployment or the Registry. If MLflow has an experiment with the same name, you can go from the detail to the Tracking experiment screen (when there is none or it cannot be read, that state is shown) | None |
| Tracking | The list of experiments recorded in MLflow and the Model Registry (`/tracking`), the runs of each experiment (`/tracking/:experiment`), and the run detail (`/tracking/runs/:run`; the latest values and recorded points of metrics, parameters, tags). Quick experiments link to the quick detail. Only known names and values are shown; paths and artifact locations are not (anything else is only a marker or a count). Dev and valid values are shown as "optimistic". It opens the MLflow store read-only and does not modify it | None |
| Evaluations | The evaluation reports in the evaluator's report store and the intake rows of acceptance evaluation (`/evaluations`), and the report detail (`/evaluations/:report`). It shows the recorded verdict word (pass, fail, inconclusive) and reason codes (each code once), metrics and intervals, slice verdicts, intake rows, and the permits that name the report. A report's content is shown only when its digest matches the content. However, a matching digest only checks the content; it does not tell who made it. Only reports whose intake rows all match and that have no test hook record are shown as values the evaluator computed on the acceptance split; the others get a warning. The reason text, slice values, stored predictions and evaluation labels are not shown. It neither runs acceptance evaluation nor issues or revokes permits | None |
| Data & Reports (`/data`) | Data manifests (source, license, SHA-256 of the files, counts), whether a Data Card and Model Card exist and their section headings, and the states of the steps recorded by `factory report case` and `factory report replay`. The manifest's SHA-256 is the recorded value; the console does not open the data files to check it. For the operator area, only the number of files recorded there is shown. The body of a card is not shown; only recognizable headings and the candidate digests the card names are shown. Running `factory smoke` and `factory demo` directly leaves no step record, so they do not appear here. A step's "completed" is a record of the command's success, not an evaluation verdict. Not generated, not run, not recorded and 0 are distinguished, and what cannot be read is shown as unreadable. It does not fetch, split, create cards or run anything; it only shows commands as strings | None |
| Timeline of runs (Activity, `/activity`) | Shows recorded runs in one list, newest first: quick runs, pipeline runs (one row per workflow run; the workflow screen the link goes to shows the latest run), tuning (experiment loops that recorded a parameter search), experiment loops, batch jobs, asynchronous jobs, attempts of the steps of a case run (one row is one attempt, not the whole run), and intake rows of acceptance evaluation (only the intake state; no verdict is shown). Each row has the time, kind, state and case, and a link to the detail screen (an intake row with no report has no link). Arguments, paths, values and event contents are not shown. Development loops, operations loops, factory loops, `factory smoke` and `factory demo` run directly, and acceptance evaluation requests refused before intake are not listed. For each source it shows whether it was read, does not exist, was refused or is unreadable, and the number of records, the number listed, the number not listed and the number of unreadable rows. An unreadable source is not shown as 0 but as "not measured" or "not read", and then it says the list is not complete. At most the newest 2000 records (500 for quick) are listed from one source. Rows with no usable time are listed last, and no time is invented. It does not start or stop anything | None |

Values carry a state (measured / not measured with its reason / refused) and a source. **A value that was not measured is never shown as 0 or as a blank.** All screens are scanned to confirm that there is no raw data ([Chapter 7](#7-checks-confirmations-by-developers-and-people)).

Examples of each screen are in steps 2, 3, 7, 9 and 10 of the [quick tour](#using-the-console-screen-by-screen-quick-tour).

### 4.1 Project and Model (filtering by case)

- At the top of the screen there are **Project** and **Model** selections. Project is **All projects** or one of the 6 cases. Model is a comparison model of the chosen case (for example, `robust-distance` and `iforest` for `anomaly_demo`; `amount-rule`, `logreg-weighted`, `hgb-weighted`, `xgboost` and `lightgbm` for `fraud_demo`).
- The selection is held only in the **URL query** (for example `?project=anomaly_demo&model=iforest`). It is kept when you share, reload or go back. It is not saved on the server. The only thing saved in the browser is the fact that the first-visit band was closed.
- Information that does not belong to a case (the kill switch, the overall budget and so on) is not filtered. Such screens and items show **"Global: not filtered by Project"**. It never silently leaves something unfiltered when it could filter it, and never makes something look filtered when it cannot be.
- An unknown case, a model the case does not have, and duplicated values are reset to **All projects**, and this is stated (it is not changed silently).
- Project is not a new entity in the ledger. It is a filter by case. There is no unit that groups several cases.

An example screen is in step 4 of the [quick tour](#using-the-console-screen-by-screen-quick-tour).

### 4.2 Explanation chips (ⓘ): reading what the words on a screen mean

The small **ⓘ** buttons next to headings, table column names, item names, form names and operations are explanation chips. Pressing one opens the explanation of that word. Explanations are shown in English or Japanese according to the screen language (4.7). Resource names, column keys and metric names stay in English regardless of the language (to match the names in the CLI and the API).

- **Open**: move to ⓘ with Tab and press **Enter** or **Space**. Hovering alone does not open it.
- **Close**: any of **Esc** (focus returns to ⓘ), pressing ⓘ again, pressing outside the explanation, or moving focus out with Tab. Only one is open at a time.
- **Screen readers**: the name of ⓘ is "Explain: term name". When it opens, the explanation appears right after ⓘ and is tied to ⓘ with `aria-describedby`.
- **Content of an explanation**: **meaning** (what the word is), **how to read** (how to read it), **caution** (points that are easy to misread), **source** (the design document and its section). Chips on operations also show "what happens", "who can run it", "whether it can be undone" and "what is left in the audit".
- **One "term legend" per table**: state words and metric names in the rows of a table do not get a chip per row. Pressing the **"Terms in this table" ⓘ** above the table lists, with explanations, **only the terms that actually appear in that table**.
- **Words without an explanation are not hidden**: a word that has no explanation in the glossary shows "The glossary has no explanation for this term yet."
- **An explanation is a description.** It is not a basis for pass/fail, for whether to deploy, or for causes.

An example screen is in step 5 of the [quick tour](#using-the-console-screen-by-screen-quick-tour).

The wording of the explanations is in one place, and each entry points to a section of a design document. The Japanese explanations need confirmation by a person ([Chapter 8](#8-limits)) (for developers: `console/src/glossary/entries/*.json`).

### 4.3 Display of numbers and dates

- **Numbers**: a number with **4 or more** decimal digits is shown **rounded to the 3rd decimal place** (halves away from 0; rounded on the decimal string). Trailing zeros are removed. For example: `0.16569` becomes `0.166`, `1.0005` becomes `1.001`, `-0.1255` becomes `-0.126`, `0.100` becomes `0.1`.
- A non-zero value that would round to 0 is shown as **`<0.001`** (it is not made to look like 0). `0.0004` is `<0.001`.
- Integers, IDs, digests, versions, counts and byte counts are not changed. Search parameters are shown as they are, even very small values.
- The **exact value** remains in the title shown when you hover over the display (`exact value: …`) and in the `data-raw` attribute. Only the display changes; storage, comparisons and threshold decisions use the original value.
- **Dates and times**: `yyyy-mm-dd hh:mm:ss (timezone)`, for example `2026-11-23 16:02:04 (JST)`. The timezone is **the browser's timezone**. If no abbreviation is available it is in the form `UTC+09:00`, and UTC is shown as `UTC`.
- A date-only value (for example `2026-11-15`) is shown as a date, without inventing a time. A value that cannot be interpreted is shown as `invalid date: <元の文字列>` (with the original string in place of 元の文字列), not left blank.
- Elapsed times and durations (seconds) are not dates, so they are not put in this form.

### 4.4 Charts (graphs and diagrams)

- Charts are hand-written SVG (no external charting library is used). There are bars (with confidence-interval whiskers), trial progressions, meters (budget, allocation), stage flows, lineage diagrams (candidates, permits, releases), Blue/Green diagrams and state timelines.
- **Every chart has a "Show as table" switch.** It shows a table of the same values. They can be read by shape and label, without relying on colour alone.
- **Values that were not measured are not drawn as 0.** They are shown as gaps.
- Where a chart cannot be drawn, the screen says so. For example:
  - The dev metric bars in the candidate detail: not drawn, because the candidate's record has no dev metric, no confidence interval and no experiment id. If the tracking run the candidate names has recorded dev metrics, they are put in a table (optimistic values, not acceptance evaluation values). A link to the search screen (trial progression) is placed there.
  - The Evaluations screen: no chart is drawn. Recorded values of different cases, metrics and units are put in a table.
  - The A/B split of a release: not in the record, so it is not drawn.
  - The model list, operations, permits, job detail, kill switch: there is no numeric series, or there is a single mark, so it says there is no chart.
  - The Tracking screen: no chart is drawn. When a metric has 2 or more recorded points, they are listed in a table in step order.
- The progression of search trials keeps showing **optimistic values**. With fewer than 2 trials, it is not called a progression.

Chart examples are in step 7 (switching to a table) and step 10 (no data) of the [quick tour](#using-the-console-screen-by-screen-quick-tour).

### 4.5 Links and detail screens

- IDs, digests, case names, model names, requests, workflows, permits and jobs are links to the corresponding detail screens. The detail screens are `/cases/:case`, `/models/:digest`, `/releases/:release`, `/permits/:permit`, `/pipelines/:workflow`, `/experiments/:request`, `/jobs/:job`, `/quick/:run`, `/tracking/:experiment`, `/tracking/runs/:run`, `/evaluations/:report` and `/development/:loop`.
- The breadcrumbs of a detail screen take you back to the list above it. Links keep `?project=`.
- Something whose destination does not exist or cannot be read is not made a link, and the reason is shown.

Example: the detail of a pipeline workflow (values from the photographed fixture; the Temporal server is shown as stopped).

![The detail of a pipeline workflow. The note that the Temporal server is stopped, state failed, case anomaly, reason other, attempts 1, new training 0 and cache hits 0 are visible](../../../user/guides/images/console/11-pipeline-detail.png)

### 4.6 Colour scheme

**Light colour scheme only** (`color-scheme: light`). Even when the OS is in dark mode, the background does not become black. State bands such as the kill switch use strong colours, but the state is always given in words as well.

### 4.7 Display language (English and Japanese)

- **Switching**: in the **Language / 言語** pull-down at the top of the screen, choose **English** or **日本語**. When you choose, the display language changes; values, comparisons and verdicts do not change.
- **Kept in the URL**: the chosen language goes only into the URL query, in the form `lang=ja` or `lang=en` (for example `http://127.0.0.1:8300/#/models?lang=ja`. The console works on the route after `#`, so `lang` is a query after it). Reloading, going back and a shared URL give the same language. When there are two or more `lang` (for example `lang=ja&lang=en`), and for values that do not exactly match `en` or `ja` (uppercase `JA`, `ja-JP` and so on), they are ignored. When ignored, it falls back to the default based on the browser's language.
- **Default**: when the URL has no `lang`, it is `ja` if the browser's language (the first in its list) starts with `ja`, `ja-…` or `ja_…`, and `en` otherwise (case-insensitive).
- **Internal links**: when a link takes you to another screen and the URL you move to has no `lang`, the previous `lang` is added again (the browser history's back and forward keep the address as it is).
- **Not saved**: the language is saved neither on the server nor in the browser's storage. The only thing saved in the browser is the mark that the Getting Started band was closed. Requests to the backend do not include `lang` either.
- **What is translated**: the text the console writes itself (headings, item names, hints, empty states, buttons, chart titles and legends, Getting Started, explanations (ⓘ) and the glossary) exists in both English and Japanese.
- **What is not translated**: ledger and API values and identifiers (state names, resource names, digests, reason codes, CLI commands, file paths) are not translated. The error `message` the backend returns is also shown in the backend's own wording. So when you change the language, the same values look the same.
- The form of numbers and dates (4.3) does not depend on the language.

An example screen is in step 6 of the [quick tour](#using-the-console-screen-by-screen-quick-tour).

### 4.8 Map of the screens (nav order)

The list on the left (the nav) is in the following order. The map of the screens in Getting Started also lists the same 18 items in the same order.

| Order | Nav label (Japanese) | Nav label (English) | Route |
|---|---|---|---|
| 1 | はじめに | Getting Started | `/getting-started` |
| 2 | 概要 | Overview | `/` |
| 3 | ケース | Cases | `/cases` |
| 4 | モデル | Models | `/models` |
| 5 | リリース | Release | `/release` |
| 6 | 推論 | Inference | `/inference` |
| 7 | 監視とレビュー | Monitoring and review | `/monitoring` |
| 8 | 台帳 | Ledger | `/ledger` |
| 9 | 操作 | Operations | `/operations` |
| 10 | パイプライン | Pipelines | `/pipelines` |
| 11 | 検索 | Search | `/search` |
| 12 | 開発 | Development | `/development` |
| 13 | 推論ジョブ | Inference jobs | `/async-jobs` |
| 14 | クイック | Quick | `/quick` |
| 15 | トラッキング | Tracking | `/tracking` |
| 16 | 評価 | Evaluations | `/evaluations` |
| 17 | データとレポート | Data & Reports | `/data` |
| 18 | 活動 | Activity | `/activity` |

The controls for operations (stop, resume, cancel, review) are only on the "Operations" screen ([Chapter 5](#5-operations)).

### 4.9 Reading the records of development, experiments and inference

How to use the screens and fields that read quick runs, MLflow records, evaluation reports, data and records, the contents of experiment loops, the inference breakdown and the timeline of runs. **All of them are read-only.** Training, search, quick and batch cannot be started from the console. Runs are done in a terminal or with Claude Code. Commands shown on the screen are strings; the console does not run them.

The common way of reading them is as follows.

- A record store that does not exist, was refused, or cannot be read is shown distinctly. What cannot be read is not turned into 0 or an empty list. A count that cannot be counted is "not measured".
- Names and values are shown only when they have a fixed shape or are fixed words; others become a marker starting with `text-sha256`. This is a check of shape; meaning is not checked. Do not use data values as column names or class names.
- The Project (case) selection does not filter the lists of Quick, Tracking, Data & Reports and Activity (they are global information). The Evaluations list and the inference breakdown are filtered.
- Lists have limits. For what exceeds a limit, the number not listed is shown, or it is stated that only part is shown.

#### Quick (`/quick`, `/quick/:run`)

1. In a terminal, run `uv run factory quick run --data <CSV または Parquet> --target <列>` (the [quick guide](quick-modeling.md)).
2. Open the list (run id, state, task, primary metric, test value, verdicts against dummy and linear, creation time) from "Quick" in the nav, and go from a run id to its detail.
3. In the detail, read the states of the 10 steps, the counts of the split and the search, the verdicts and intervals, warnings, feature importances (values of the model at the search stage), the model family and digest, the location of the report, the ledger's audit events and the run's command. If MLflow has an experiment with the same name, you can go to the Tracking screen.

- The verdict is one of the 4 words `better`, `worse`, `no_detectable_difference` and `inconclusive`. Dev evaluation only; it does not connect to acceptance evaluation, permits, deployment or the Registry. With small samples, a false `better` can appear.
- Data rows and feature values, the report body, the files for each request and step, and the contents of the saved model are not shown. Class names of the target variable are shown, with counts, only when they meet fixed conditions. To read the report, open the file at the location shown on the screen.

#### Tracking (`/tracking`, `/tracking/:experiment`, `/tracking/runs/:run`)

1. Open the list of MLflow experiments and the Model Registry from "Tracking" in the nav.
2. Opening an experiment shows the list of runs; opening a run shows the latest values and recorded points of metrics, parameters and tags. From a quick experiment you can go back to the quick detail.

- It reads the dedicated store (`.factory/mlflow/mlflow.db`) directly and read-only, so it can be read without starting the MLflow server. During a write, it may show "unreadable".
- Dev and valid metrics are shown as "optimistic". Artifact names and locations and paths are not shown. Registering, promoting and deleting are not possible.

#### Evaluations (`/evaluations`, `/evaluations/:report`)

1. A person runs acceptance evaluation ([acceptance evaluation steps](../runbooks/acceptance-walkthrough.md)). Opening this screen does not start an evaluation.
2. Open the list of evaluation reports and the intake rows from "Evaluations" in the nav, and in a report's detail read the verdict word (`pass`, `fail`, `inconclusive`), reason codes, metrics and intervals, slice verdicts, intake rows, and the permits that name the report.

- A report the ledger does not back, and a report with a test hook record, get a warning. For the values of a report without backing, it is not known who computed them.
- This screen does not check whether a report is still valid evidence. The reason text, slice values, stored predictions and evaluation labels are not shown.
- A candidate's dev metrics appear as "optimistic" values in the model detail (`/models/:digest`). They are not acceptance evaluation values.

#### Data & Reports (`/data`)

1. Data manifests are written by `make fetch CASE=<case>` and `uv run factory data split --case <case>`. Data Cards are written by `uv run factory data split --case <case>` and `uv run factory data eda --case <case>`.
2. Records of case runs are left by `uv run factory report case` and `uv run factory report replay`.
3. From "Data & Reports" in the nav, read the manifest (source, license, SHA-256, counts), whether the cards exist and their section headings, and the states of the steps.

- The cards the console reads are only the files in fixed locations. It reads the default output location of `uv run factory report cards`, but cards written elsewhere with `--out` are not listed.
- The SHA-256 is the value recorded in the manifest; the data files are not opened to check it. The body of the cards and the data rows are not shown.
- Running `factory smoke` and `factory demo` directly leaves no step record, so they do not appear in this screen's table of runs.

#### Experiment loop detail (`/development/:loop`)

1. In the list under "Development" in the nav, or in the detail of an improvement request (`/experiments/:request`), press the id of an experiment loop.
2. Read the result of each proposal, refusal reason codes, dev values and intervals (optimistic), the stop reason, and the parameter search trials and progression.

- The hypothesis sentence is not shown; only a marker and the number of characters are. There is no detail screen for development loops (ids starting with `devloop-`).

#### Inference breakdown (`/inference`)

1. Under "Inference" in the nav, read below the aggregates of counts, latency and errors.
2. Next come the breakdown by candidate, release and backend (live and simulated are separate rows), the counts of batch and asynchronous inference jobs, and the state of explanations per candidate.

- Per-request records are not shown. The backend is not in the attempt records; it is what the candidate document records. When there are too many records, no part of the breakdown is shown.
- An explanation is a diagnosis. It is not a basis for causes or for adoption decisions.

#### Timeline of runs (shown as "Activity" in the nav, `/activity`)

1. Opening "Activity" in the nav shows the recorded runs in one list, newest first. The kinds are quick runs, pipeline workflows, tuning (experiment loops that recorded a parameter search), experiment loops, batch jobs, asynchronous jobs, the steps of a case run, and the intake of acceptance evaluation.
2. From a row, go to its detail screen.

- Development loops, operations loops, factory loops, `factory smoke` and `factory demo` run directly, and acceptance evaluation requests refused before intake are not listed.
- An acceptance evaluation row shows only the intake state; no verdict is shown. When there is a source that cannot be read, or a source that could not all be listed, it says the list is not complete.
- The Overview screen shows the number of quick runs created in the last 7 days and the number of MLflow experiments.

### 4.10 The activity pane and links to the MLflow and Temporal screens

**Both are read-only displays and links.** Nothing can be started or stopped from the pane. The Japanese wording was written by Claude and needs a person's review.

#### The activity pane (under the header)

1. On every screen there is a "Run status (from records)" pane under the header. It lists what is recorded as running (quick runs, pipelines, experiment loops, batch jobs, asynchronous inference jobs, ledger jobs, acceptance-evaluation intakes, release operations) with kind, state and start time.
2. When nothing is running it shows the latest failure and the latest completion. Each row leads to its detail screen (a kind with no detail screen shows its id as text).
3. "Hide details" folds the details and "Show details" opens them. The one-line headline stays when folded. The folded state is not remembered (a reload shows it open).
4. While the tab is visible it is read again automatically (normally every few seconds; the interval grows after a failed read).

- **It is based on records.** It reads the ledger and the per-run folders; it is not a direct check of live processes. Temporal is not asked, so it can lag behind what is really happening.
- **"None" and "unknown" are different.** The flat sentence "Nothing is recorded as running" appears only when every record could be read and nothing was cut. Even when nothing is running, if a source could not be read or was refused, if a source was cut (running rows may lie beyond what was read), or if there is a stale row (see the next item), it says "cannot be established" and lists the sources that were not read. **If there are only rows that could not be read, or a source whose newer failures or completions may lie beyond what was read, the sentence is hedged ("no running run was found in the records that could be read") and a notice says that some records could not be read** (it does not flatly say there is none). If the read itself fails, it says "could not be read" and says nothing else (this is not "nothing is running").
- A row recorded as running whose own deadline or heartbeat says nobody holds it (a stale row) is not counted as running and is listed apart. While such a row exists, whether anything is running is treated as not established.
- At most 20 running items are listed at a time. Beyond that it shows the count, or says that only part is shown.
- It is not filtered by the Project selection (it is the whole picture). It does not show reason texts, arguments or values.

#### Links to MLflow

- **Where they appear**: Tracking (the list, experiment and run details), the Quick detail, the candidate detail and the evaluation detail. They open the MLflow home, an experiment, a run or a registered model version in a new tab.
- The link on an evaluation screen leads only to the **candidate's training record**. The acceptance record is not in MLflow; the report, intakes and permits are records of the console and the ledger (the screen says so too).
- If the candidate's record has no MLflow run, or the run is not found in the tracking store, a note says so instead of a link for that run. **The registry version is made a link after only its shape is checked from the candidate's record. MLflow's registry is not asked, so the link can point to a version MLflow does not have and show "not found" (404).**

#### Links to Temporal

- **Where they appear**: Pipelines (the list and the detail), the trials of tuning on the Development screen, and asynchronous inference jobs. They open the page of one workflow in a new tab.
- **Where they do not appear**: quick runs, case-run steps, acceptance evaluations and batch jobs get no link (the record has no workflow id, or does not show that the job ran in Temporal).
- When the record has no run id for the workflow, the address points to the workflow, not to a run. **That this address is the page of the latest run has not been confirmed in a real browser.**

#### When no link is shown

A sentence gives the reason instead of a link. Once the server's record is in order, the link should appear after the screen's next re-read or a reload (switching after a server restart has not been confirmed in a browser).

| Sentence shown (gist) | Meaning | What to do |
|---|---|---|
| It is not running | there is no server record | `uv run factory mlflow start`, or `uv run factory temporal start` ([MLflow runbook](../runbooks/mlflow.md), [Temporal runbook](../runbooks/temporal.md)) |
| The record is stale and its process is gone | the record exists but its process does not | the same: start it again |
| The record cannot be read | the record is broken or its port is out of scope | check the record |
| It cannot be shown to be this project's server | a process is visible but cannot be shown to be this project's (its environment or sockets cannot be read; the environment is readable but the marker or HOME differs; or nothing is listening on the port, for example while it is still starting) | wait for it to start and let the screen read again; check that it is not another project's server |
| Where it is could not be read | the console's read failed | wait; if it continues, check the console's log |

- Links are **loopback addresses of this machine only (127.0.0.1 and so on)**. An address of another host is not made into a link, and the screen says so.
- A link is shown not because the server was checked to be alive but because the server's record and its process were shown to be this project's. The server is not asked. If it has stopped when you click, the browser shows the error.

#### Please read: there is no authentication behind the links, and they can write

- **The MLflow screen and the Temporal screen can be written to by anyone who opens them, without authentication.** MLflow can delete runs and experiments, and Temporal can terminate (force-stop) or delete workflows.
- **The console's "read only" does not extend beyond the link.** The console does not see, record or stop what is done there. Before clicking, remember that the screen is a separate tool and that a deletion or termination there cannot be undone.
- Other processes on the same Mac can also open these screens. Do not use this on a shared Mac or with ports forwarded outside.
- Wherever a link or its reason is shown, a note says that the tool is separate and can be changed without authentication. Where there is no usable link at all, where the candidate has no recorded link or it could not be read, and on a quick detail whose experiment was not found, this note is not shown either (**it is not on every screen**).

## 5. Operations

Operations call the existing processing (`policy.decide` and each module). The console holds no decisions.

An example of the Operations screen is in step 8 of the [quick tour](#using-the-console-screen-by-screen-quick-tour).

- When the operating subject is resolved, the operation controls are **always enabled**. When it is not resolved, they are **disabled**, and the reason and how to fix it are shown (2.1). The opening sentence of the Operations screen is "Operations are open: anyone who can reach this port can run them." when resolved, and "Operations are not available on this console: it has no operating actor, so every control is disabled." when not resolved (when started read-only).
- When the subject is resolved, the band at the top of the screen shows, in a form that **cannot be closed**, "Operations are open: they run as <actor> (<role>). Anyone who can reach this port can operate."
- Before an operation there is a **confirmation step**. Check what happens and the reason (reason), then press confirm. For 600 ms after the confirmation step opens, the confirm button is disabled (to prevent double submission by a mistaken press). The chip's explanation is also shown at the confirmation step.
- The result of an operation (completed, cancelled, reason for refusal) stays on the screen (even after the kill switch is toggled, it stays in the field of the previous operation).

| Operation | Required role (role of the operating subject) | Notes |
|---|---|---|
| Stopping the kill switch (stop) | `model_operator` or `factory_admin` | A reason (reason) is required. Affects the whole factory. It stops even if the audit row cannot be written (only this operation is fail-open) |
| Resuming the kill switch (resume) | `model_operator` or `factory_admin` | A reason is required. Stopped jobs are not restarted by resuming. It is left in the audit |
| Cancelling a job (cancel_job) | `model_operator` or `factory_admin` | One job, by id. A running job is stopped only when the ledger shows it is its own process. A completed job cannot be cancelled |
| Cancelling a workflow (cancel_workflow) | `model_operator` or `factory_admin` | Asks Temporal to cancel one workflow. After cancellation, the output of the running stage is quarantined. There is no operation to undo a cancellation |
| Holding or rejecting a review (review_decide) | `reviewer` | Only hold (hold) or reject (reject). Choose a reason code. Correcting or adding labels is done on the review screen (`factory permit serve`, :8200) |
| Issuing and revoking permits | **Not in the console** | The list and detail of permits are view-only. Issue with `factory permit issue` and revoke with `factory permit revoke` (CLI), or on the review screen (:8200), each keeping its own authentication |

- **The role table has not been changed** (`contracts/policy/operations.yaml`). `policy.decide` decides with the role of the operating subject. If the role does not match, 403 and the policy's answer are returned (that refusal is also left in the audit).
- One actor has one role, so the same subject cannot do both a stop (`model_operator`) and a review (`reviewer`).
- **Agent and service roles cannot be the subject** (the start is refused). However, any local process, including an agent's `curl`, can operate as the resolved subject (Chapter 3). The 403 `read_only_role` is a defence for the case where a subject with a read-only role is passed directly; it does not occur with the resolution at start.
- **A second submission with the same request id is run only once** (idempotent). The result is returned as `replayed`.
- **Audit**: every operation is left in the approval audit chain with the subject's actor id, role, time, reason and the digest of the target (`via=console_open`; two rows, an intent row and an outcome row). Check it with `uv run factory permit verify`. Viewing is not audited.

## 6. Safety mechanisms (what they prevent and what they do not)

| What it prevents | Mechanism | What it does not prevent |
|---|---|---|
| Operations from pages of other sites (CSRF) | Origin check, `Sec-Fetch-Site` check, CSRF double submission (a random value created at each start is sent in both a cookie and a header) | Processes on the same Mac (the value can be obtained with `GET /api/csrf`; CSRF is not authentication) |
| Reads from other sites | No CORS is sent (pages of other sites cannot even read) | — |
| DNS rebinding | Checks Host. Only loopback names and the bound port pass. Both reads and writes get 403 `bad_host` | — |
| Injection into the screen (XSS) | Display is always escaped. There is no component that shows bodies or images. CSP is `default-src 'self'` | — |
| Display of raw data and secrets | Responses are of types with only permitted fields (unknown fields are refused). SMS bodies, images, customer histories, evaluation labels, secrets and tokens appear neither on the screen nor in logs | — |
| Permit writes | Not in the console (view only) | — |
| Actors with an agent role | Cannot be the subject (the start is refused). However, an agent's `curl` passes as the resolved subject | The hook is a supplement (Chapter 3). It can be bypassed with `bash -c` and the like. It is not a guarantee |
| Missing audit entries | If the audit intent row cannot be written, the operation is not run (except `stop`) | — |
| Requests that are too large | Requests over 16 KiB get 413 | — |
| Double submission of the same operation | Idempotency by request id | — |
| Operations by processes on this Mac that reach the same loopback | **Not prevented** (an accepted limit; Chapter 3) | Cannot be prevented |

## 7. Checks (confirmations by developers and people)

| Command | Content | Network |
|---|---|---|
| `uv run factory console-check` (`make console-check`) | Type checking (tsc), lint, unit tests (vitest), build, a drift check of the API, a check of the delivered files | Not needed |
| `uv run factory console-e2e` (`make console-e2e`) | Checks the screens and operations in a real browser (Chromium, headless) against real loopback HTTP. Fetches nothing | Not needed |

- Exit codes of `console-check`: 0 means everything passed. 1 is a stage failure. 10 means Node is missing. 11 means the Node version is out of range. 12 means npm is missing. 13 means dependencies are missing (`make console-setup`). 14 means dependencies differ from the lockfile. 15 means npm is too old.
- **The real-browser check at the time of M9 (Y23)**: `factory console-e2e` reached exit 0 in verify. 26 checks (7 spec files: `m9.spec.ts` 8, `m9-self.spec.ts` 5, `open.spec.ts` 4, `attack.spec.ts` 3, `agent.spec.ts` 2, `flow.spec.ts` 2, `scan.spec.ts` 2) passed on chromium r1254 (macOS arm64). The "12 spec" record at the time of Y22 was replaced by the count of this check (it is not the current count) (for developers: `tasks/evidence/Y23.json`).
- After screens were added, the specs have also increased. This guide does not state the current content and number of checks (for developers: `console/e2e/`, `tasks/evidence/`).
- What the Y23 check does not confirm: for Release (Blue/Green), Monitoring and review, asynchronous jobs (Inference jobs) and the charts of the release detail, the fixture has no series, so only the "no data" display was confirmed (chart rendering was not confirmed). A chip that opens on hover more than 2 frames late cannot be detected. Firefox, WebKit and environments other than macOS were not checked.
- Exit codes of `console-e2e`: 0 means everything passed. 1 means a spec or the scan failed. 16 means `@playwright/test` is missing. **17 means Chromium is missing** (a person fetches it with `npx playwright install chromium`). 18 is a failure to build the fixture. 19 means the console process did not start. Skips are not counted as successes.
- The fixture uses only synthetic data. Raw SMS, images and customer histories are put in as canaries (fake strings) for the check, and it is confirmed that they do not appear on the screen or in logs.
- `uv run factory console openapi` writes out the OpenAPI document (no project or ledger is needed).

## 8. Limits

- **There is no login, and operations need no authentication.** Any process on this Mac can operate it (Chapter 3).
- Not checked on Firefox or WebKit. Chromium (headless) only. Not checked on Intel Macs or other OSes either (macOS arm64 only).
- Setups that forward the port outside loopback, connect remotely, or are used by several users are out of scope.
- Viewing is not recorded in the audit (only operations and refusals). There is no rate limit on anonymous reads.
- Pages in other tabs or of other sites can neither read nor write (no CORS is sent, and Host is checked).
- Language switching is English and Japanese only (4.7). There are no other languages. Ledger and API values and identifiers stay in English regardless of the language.
- The Japanese of the explanations (glossary) was checked against the design documents, but needs confirmation by a person. Among the sources, design documents 05 to 11 are pointed to only down to their headings.
- Some APIs accept `limit` and `offset` but ignore them (known: `/api/cases`, `/api/overview`, `/api/ledger/budget`, `/api/kill-switch`).
- The Temporal UI and the MLflow UI are not embedded. They open by link (loopback only, in a new tab) (4.10). **Those two screens can be written to without authentication, and the console's "read only" does not extend to them.**
- "Running" in the run-status pane is based on records. Temporal is not asked (4.10).
- "Running" in Y05 is based on the ledger's record. Temporal is not queried, so it is not known whether the process is alive.
- A `native` run is only a logical separation within the same UID. Processes of the same user can read and edit the registration file ([10-security](../../design/10-security.md)).
- The audit record is append-only at the application level; it is not an external WORM.
- The npm audit record is from 2026-11-20. The Playwright packages added afterwards have not been audited. Re-creating it is done by a person with `make console-audit` (uses the network) (for developers: `console/AUDIT.md`).
- Usability with real users has not been checked.
- The display of the Quick, Tracking, Evaluations, Data & Reports and Activity screens, the experiment loop detail and the inference breakdown has not been checked with users' real data. There are no images of them either.
- The authenticity of records is not checked. Processes of the same user can write records such as the ledger, reports and manifests. The check of names and values is a check of shape; meaning is not checked (4.9).
- The screen images were taken of the fixture's synthetic data. The images can be re-created with the screenshot tool for developers (for developers: `docs/dev/runbooks/console-screenshots.md`, `scripts/dev/capture_console_screenshots.py`).

## 9. Verification status

Meaning of the marks: ◎ run, ○ recorded, △ described (the definition is "確認状況の印" (verification status marks) in the README. ◎ is a check that was run (a test or evidence), ○ is a manual record, △ is description only, — is unverified). The basis is what this document refers to (for developers: `tasks/evidence/<ID>.json`).

| Step / claim | Mark | Basis |
|---|---|---|
| Viewing without authentication, and the absence of a login path (no `/api/session`, no `--require-login`) | ◎ | Y20's verify (S1 17/17, S2 46/46, S3 73/73; `tasks/evidence/Y20.json`). `tests/integration/test_y20_console_open.py::test_there_is_no_login_route_session_cookie_or_me_authentication` (for developers) |
| Starting the console (`uv run factory console serve`; `--as`, starting read-only) | ◎ | `tests/integration/test_y01_console_app.py`, `tests/integration/test_y11_open_start.py`, `tests/integration/test_y20_console_open.py` (for developers) |
| Resolving the operating subject (default, `--as`, starting read-only, refusing agents) | ◎ | `tests/integration/test_y20_console_open.py`, `tests/unit/test_y20_console_open.py` (for developers) |
| The 5 operations (without a token, as the subject), the audit's intent and outcome rows | ◎ | `tests/integration/test_y20_console_open.py::test_the_five_operations_run_without_a_token_as_the_subject_and_leave_intent_and_outcome_rows` (for developers) |
| There is no path for writing permits | ◎ | `tests/integration/test_y20_console_open.py::test_there_is_no_permit_write_route_and_nothing_acts_on_a_permit` (for developers) |
| Refusals by Host, Origin, CSRF and CORS (security checks) | ◎ | `tests/security/test_y20_console_open.py` (included in Y20's verify) (for developers) |
| When an agent or service subject is passed directly, stop and resume get 403 `read_only_role` (a defence that does not occur with the resolution at start) | ◎ | `tests/security/test_y20_console_open.py::test_an_agent_or_service_subject_is_refused_by_the_operations_themselves` (a test that creates the subject directly and calls it). The refusal of the start is `tests/integration/test_y20_console_open.py::test_as_an_agent_a_service_or_an_unregistered_actor_refuses_the_start` (for developers) |
| Rendering of the Operations screen (a screen with no login, the warning band, the confirmation step) | ◎ | Y22's verify (S1 22/22, S2 26/26, S3 22/22; `factory console-check` exit 0). That Y22 was re-verified after the wording of the Operations screen in the read-only case was fixed cannot be confirmed from the evidence (for developers: `tasks/evidence/Y22.json`, `tasks/evidence/Y23.json`) |
| Confirmation of the Operations screen in a real browser (operations are enabled without login; the confirm button becomes enabled after a wait once the confirmation step opens; Y23's measurement is 500 ms or more on the page's clock) | ◎ | Y23's verify (`factory console-e2e` exit 0). The local "12 spec" record at the time of Y22 is not the current count. (For developers: `open.spec.ts`, (9) of `m9.spec.ts`, `tasks/evidence/Y23.json`) |
| Numbers (4 or more digits rounded at the 3rd place, `<0.001`), dates (`yyyy-mm-dd hh:mm:ss (tz)`) and the light colour scheme | ◎ | Y12's verify (S1 27/27, S2 27/27, S3 39/39) |
| Coverage of explanation chips; the glossary points to sections of the design documents | ◎ | Y13's verify (S1 40/40, S2 49/49, S3 51/51) |
| Opening and closing explanation chips (Enter, Space, Esc) without relying on hover | ◎ | Y13's verify (unit and integration). The real-browser confirmation was done as the repository's e2e in Y23's verify (`factory console-e2e` exit 0) (for developers: (1) of `console/e2e/m9.spec.ts`, `tasks/evidence/Y23.json`) |
| Choosing Project and Model (saved only in the URL; handling of invalid values), notes on information that cannot be filtered | ◎ (unit and integration) | Y14 (S1 405/405, S2 445/445, S3 40/40), Y15 (S1 46/46, S2 37/37, S3 37/37) |
| In a real browser, choosing Project and Model changes the screens (kept on reload, back and a shared URL; invalid values are reset to All projects and this is said) | ◎ | Y23's verify ((2) of `m9.spec.ts`, `tests/integration/test_y23_console_m9_e2e.py::test_the_project_selection_changes_what_the_screens_show_and_says_when_it_cannot`) (for developers) |
| Chart components, applying charts to each screen, switching to a table | ◎ | Y16 (S1 69/69, S2 69/69, S3 48/48), Y17 (S1 59/59, S2 12/12, S3 47/47) |
| Detail screens and cross-links, the check for broken links | ◎ | Y18 (S1 25/25, S2 26/26, S3 26/26) |
| Getting Started (first in the nav; operation roles matched against the policy) | ◎ | Y19 (S1 43/43, S2 61/61, S3 43/43) |
| Final real-browser check (Y23) | ◎ | Y23 is done (`tasks/Y23.yaml`, `tasks/evidence/Y23.json`: S1 10/10, S2 21/21; `console-check` and `console-e2e` exit 0) (for developers) |
| Full regression (T09) | — | This guide does not claim the result. The source of truth for the state is `tasks/T09.yaml`, and the result is `tasks/evidence/T09.json` (for developers) |
| The Quick, Tracking, Evaluations, Data & Reports and Activity screens, the experiment loop detail, the inference breakdown (reading) | — | This guide does not claim the result. The source of truth for the state is `tasks/<ID>.yaml`, and the result is `tasks/evidence/<ID>.json` (Y31 to Y38; for developers) |
| The run-status pane and the links to MLflow and Temporal (4.10) | — | This guide does not claim the result. The source of truth for status is `tasks/<ID>.yaml` and the result is `tasks/evidence/<ID>.json` (Y39 to Y43; for developers). Starting a real server and confirming that a link opens has not been done. That the Temporal address without a run id is the latest run has not been confirmed either. What was opened in the browser is the Tracking, Pipelines, candidate, workflow and Inference jobs screens only; the links on the Quick detail, evaluation detail, run detail and experiment-loop detail were not opened |
| Charts: Release (Blue/Green), Monitoring and review, asynchronous jobs, release detail | — | The fixture has no series, so only the "no data" display was confirmed. Chart rendering was not confirmed |
| Firefox, WebKit, Intel Mac, other than macOS | — | Unverified |
| `make console-build` (builds dist) | △ | Description. There is no record of running it (a step that uses the network and Node) |
