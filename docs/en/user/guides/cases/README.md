<!-- translation-of: docs/user/guides/cases/README.md sha256:46692e9baf7658315a6cf1ef48bcf6241e2951f736073dc2357f74549b6c7472 -->
> English translation of [docs/user/guides/cases/README.md](../../../../user/guides/cases/README.md). The Japanese original is canonical; if they differ, the original is right.

# Per-case guides: setup, run, stop, delete (with Claude Code)

These guides take the six cases through **setup → training and evaluation → running → operation → stopping → deletion**, working together with Claude Code. Case-specific content is in the individual documents; this document holds the prerequisites and steps common to all six cases. The overall picture is in the [README](../../../../../README.en.md), and the design rationale is in [docs/design/](../../../design/).

Each stage first shows a template for a request to Claude Code (an example of how to write it), followed by the CLI (auxiliary) commands. Claude Code is the main entry point; the CLI is the auxiliary entry point.

| Case | Subject | Guide | Experiment loop Claude Code can run |
|---|---|---|---|
| anomaly_demo | Extracting anomaly candidates from equipment | [anomaly.md](anomaly.md) | Yes |
| `fraud_demo` | Detecting transactions that need review | [fraud.md](fraud.md) | No |
| `forecast_demo` | Demand forecast for the next hour | [forecast.md](forecast.md) | Yes |
| `recommendation_demo` | Next-basket recommendation | [recommendation.md](recommendation.md) | No |
| `vision_demo` | 10-class classification of clothing images | [vision.md](vision.md) | No |
| `nlp_demo` | Spam detection for English SMS | [nlp.md](nlp.md) | No |

> [!IMPORTANT]
> These are guides for verification. They are not used for production transactions, equipment, medical decisions, or actions against individuals. "Keeping the status quo" when accuracy does not improve is a normal result. **Deployment permission (permit) and the decision on evaluation thresholds are made by a human.** Acceptance evaluation is also run by a human. Claude Code does not do these on anyone's behalf.

> [!NOTE]
> **Case names**: the IDs of the 6 cases are the `<case>_demo` names in the table above. Pass this ID to `--case`, to `CASE=` of `make`, and to `scripts/user/case_sample_request.py`. The old names (`anomaly`, `fraud`, `forecast`, `recommendation`, `vision`, `nlp`) are refused as input, with a message that names the new ID. Past records written under an old name (candidates, ledger, lineage and so on) are not rewritten; when they are read, they appear under the new case.
>
> **Candidates and holdouts frozen under an old name (such as the M5 candidates) cannot be used with the new ID.** Freeze them again under the new ID. Re-freezing a holdout (`factory evaluation refreeze`) is an operation of a person (the evaluation_owner), and nothing is frozen unless the independent recomputation matches. The cumulative count of acceptances on the same holdout (limit 10 candidates) is not restarted by the rename.
>
> The file names of the guides (such as `anomaly.md`) keep the old names. In a request to Claude Code you can call a case by a natural name (for example, equipment anomaly detection); Claude Code turns it into the ID in the table above and runs it.

## 1. How to read the verification status

At the end of each guide, a table shows the verification status of each step. **Steps that were not run are not written as if they had been run.** The marks mean the same as the [verification status marks in the README](../../../../../README.en.md#verification-status-marks).

| Mark | Meaning |
|---|---|
| ◎ | A repository test, or the result of a recorded check, actually ran that command or the same path |
| ○ | A user-facing check on a real machine, or an earlier record (such as the M2–M5 records), states that the command was actually run. It was not re-run by the repository tests. The evidence column of the table shows which record it is (the M7 real-machine check, 2026-11-22, or M5). **A record from before the rename (`<case>_demo`) is a run under the old name. Even where the command was rewritten with the new ID, it is not a re-run under the new ID** |
| △ | Described only from the code and `--help`; there is no record of it being run. Cases where only a test of the mechanism exists are included here too (in particular, deletion and deployment have no record of being run) |

The only environment checked is the `lite` profile on an Apple M5 Max (RAM 128 GiB, macOS 27.0.1).

## 2. Overall flow

The flow runs from ① to ⑨. The arrows show the order in which you move to the next stage. The boxes separate who does each step (automatic, requested from Claude Code, done by a human).

```mermaid
flowchart TB
    subgraph CCASK["Claude Code に依頼"]
        S1["① 構築（診断・環境の構築・データの取得）"]
        S2["② 学習と候補の固定（工程は自動で動く）"]
        S4["④ 試す（1 候補を起動。permit は不要）"]
        S8["⑧ 停止（make stop か Ctrl-C）"]
    end
    subgraph AUTO["自動"]
        S6["⑥ 配備（permit があるときだけ）"]
        S7["⑦ 運用（診断は自動）"]
    end
    subgraph HUMAN["人が実施"]
        S3["③ 受入評価（人が実行）"]
        S5["⑤ 承認（人が permit を発行）"]
        S9["⑨ 削除（人が自分の端末で）"]
    end
    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9
```

(The review in ⑦ and the decisions on delayed labels are made by a human.)

| Stage | Main commands | Network | Human involvement |
|---|---|---|---|
| ① Setup | `make doctor` / `setup` / `fetch` / `check` / `smoke` | `setup`・`fetch` only | Not needed |
| ② Training and candidate freeze | `factory pipeline run` / `factory candidate freeze` | Not needed | Not needed |
| ③ Acceptance evaluation | `factory acceptance` (run by a human) | Not needed | **Run by a human** (an operator token is required). Only after a human has decided the thresholds and loss assumptions (if undecided, `inconclusive`) |
| ④ Try it out | `factory serve` (start one candidate directly) | Not needed | Not needed (can be tried without a permit) |
| ⑤ Approval | `factory permit show` / `issue` | Not needed | **Done by a human** |
| ⑥ Deployment | `make demo` / `factory release deploy` | Not needed | A permit is required |
| ⑦ Operation | `drift` / `feedback` / `review` / `ops` / `dashboard` | Not needed | Review is done by a human |
| ⑧ Stop | `make stop` / Ctrl-C | Not needed | Not needed |
| ⑨ Deletion | Following chapters | Only when re-fetching | **Done by a human** |

## 3. Common prerequisites

| Item | Details |
|---|---|
| Machine | An Apple Silicon Mac. `make doctor PROFILE=lite` must pass (it works even before setup) |
| Tools | [uv](https://docs.astral.sh/uv/), git. Python 3.12 is provided by uv |
| Free space | The storage limit for `lite` is 3 GiB in `.factory`. See each guide for per-case estimates |
| Claude Code | The `claude` CLI must be installed and logged in (`claude --version`). The party you make requests to is Claude Code (the main entry point). The CLI (auxiliary) can be run directly without going through Claude Code. `make doctor` shows whether the Claude CLI is present as `claude_cli` |
| Concurrency | One training run at a time. At most 2 models started (Blue / Green). **Do not train cases in parallel** |
| Ports | 8000 router, 8101 Blue, 8102 Green, 8200 review, 5001 MLflow. If a port is in use, startup is refused (other processes are not touched) |

All work is done in this project's directory. The commands below are relative to it.

## 4. Using Claude Code (common)

### 4.1 Three ways to use it

| Way | What it does | Scope |
|---|---|---|
| **A. Interactive session** | Start `claude` in the project and request the steps in natural language. Claude Code runs the commands and reports the exit codes and a summary | All six cases |
| **B. Experiment loop** | `factory experiment run <case> --proposer claude`. Claude proposes **only hypotheses (which parameters to adjust and what it expects)**, and the Factory does the training, the comparison on dev, and the stop decision | `anomaly_demo`, `forecast_demo` only |
| **C. Development loop** | `factory loop <TASK>`. Has Claude work through a repository task (a code change) | **Development of this factory itself**, not the operation of a case. Not covered in these guides |

Running B on `fraud_demo`・`recommendation_demo`・`vision_demo`・`nlp_demo` is refused (`reason: case_not_supported`, exit code 64). The refusal for `fraud_demo` is confirmed by a real-machine record (the `tune run fraud_demo` record; ○). `experiment run` makes the same decision in the code (△). The parameters are in `pipelines/<case>/params.yaml`, but for these cases, changes are considered in an interactive session (A) or by a human.

### 4.2 Starting an interactive session (A)

```bash
cd <このプロジェクト>
claude                      # 起動時にフックが、作業ルールと対象タスクを読むよう促す
```

This is the template for the first request (replace only the case name). **Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Following this project's working rules, set up the (case name) case with the small resource setting (lite). Run the diagnosis, the environment setup, the data fetch, the data check and split, the fast check and the small end-to-end check in that order, one at a time, and report whether each step succeeded or failed, with the elapsed time, in a table. Do not write a failure as a success; show the cause and the steps to reproduce it. Do not put raw data rows, SMS, images or labels into the conversation. Ask me before running a step that uses the network.

Tips for making requests:

- **Have it report one command at a time, with its exit code.** Do not rely only on a summary saying "it worked". Judge by the command output and the evidence of completion (for developers: `tasks/`).
- **For commands that use the network (`make setup`・`make fetch`), ask it to confirm before running them.** Look at the content in Claude Code's permission prompt before allowing it.
- **Let it read only aggregate values.** For evaluation results, let it read only the evaluation report of the acceptance evaluation run by a human (metrics, confidence intervals, reasons for the verdict). For data, use only the EDA report and the manifest.
- **Turn a failure into a reproduction case.** Do not let it retry the same failure endlessly (the design stops at a maximum of 3 fixes, or 2 occurrences of the same failure).

### 4.3 What Claude Code can and cannot do

| Operation | Claude Code | Reason |
|---|---|---|
| Running `doctor`・`setup`・`fetch`・`check`・`smoke` | Can | Within the blanket permission for development operations |
| Running `pipeline run`, `candidate freeze` | Can | Same as above (including `freeze`) |
| Running `acceptance` (acceptance evaluation) | **Cannot (done by a human)** | A human decides the thresholds and loss assumptions first, and then a human runs it with an operator token (see ③). It is refused inside an agent's session |
| `permit actor-add`, `resume` (clearing the kill switch) | **Cannot (done by a human)** | A human does these on their own terminal, authenticating with the operator token (only the very first registration is confirmed on an interactive terminal instead). They are refused inside an agent's session ([limits](../../runbooks/operations.md#limits-of-this-authentication)) |
| Starting `serve` / `demo`, checking with sample input | Can | Local only (127.0.0.1) |
| Proposals in experiment loop B | Can (`anomaly_demo`・`forecast_demo`) | With a prompt that has no tools and only aggregate values, it just returns a hypothesis JSON |
| Settling evaluation thresholds, loss assumptions, data rights | **Cannot** | Items for a human to decide. Claude's self-approval is refused |
| Issuing a permit, recording an approval (`report case --approve`) | **Cannot** | A human issues the permit, using an operator token with a human's authority. Recording an approval (`--approve`) is a human operation; it is merely refused when the role name is `agent`・`service`. It uses no token and does not authenticate the caller (which is why it is not left to Claude Code) |
| `ops resolve` (resolving an incident) | **Cannot** | Refused from inside a Claude session (an environment with an agent-session marker such as `CLAUDECODE=1`) |
| Changing evaluation criteria, budgets, or the protected evaluator | **Cannot** | A change needs a new version and an independent check. They are not changed to make a candidate pass |
| Editing or deleting `.factory/**`, reading `.factory/operator/**` | **Cannot** | Refused. The agent has no permission to delete either (for developers: `.claude/settings.json`) |
| Viewing the acceptance data (holdout) | **Cannot** | Only the evaluator reads it |

Run human operations (permit, approval, deletion) **on your own terminal**. Do not use commands starting with `!` inside a Claude Code session, because their output goes into the session's record.

### 4.4 Using the experiment loop (B) and its cost

Only `anomaly_demo` and `forecast_demo` are covered.

```bash
uv run factory experiment run anomaly_demo --request req-001 --proposer claude --max-trials 1
uv run factory experiment status --request req-001
uv run factory experiment search --case anomaly_demo --outcome kept
```

- Before running, check `make doctor` and that `claude` is available.
- The cost is an **estimate**, not the billed amount. The default limit is an estimated 2 USD and 15 minutes per request. When using it for the first time, start with `--max-trials 1` and check the cost estimate in `budget.used.llm_usd_estimated` in the output.
- `final.outcome` in the output is, for example, `incumbent_kept` (status quo kept). **Keeping the status quo is not a failure.** An improvement here is a search result on dev, not a pass in acceptance evaluation.
- Even if you stop a run partway, you can resume it with the same `--request` (it continues from the control ledger).
- The workspace of a finished loop can be removed with `factory experiment clean [--request <id>]` (outputs, logs, the frozen spec, the control ledger records and the MLflow records remain).

`--proposer deterministic` (the default) does not use Claude; it tries a grid of parameters, or a fixed list from `--hypotheses <json>`, in order. It costs nothing.

### 4.5 Human operations and the operator token

Some operations done by a human — issuing and revoking permits, registering actors, clearing the kill switch (`resume`), acceptance evaluation, writing out reviews, and so on — require an **operator token**.

- Acceptance evaluation requires the role `model_operator` or `evaluation_owner`, and issuing a permit requires the role `model_operator` or `business_owner` (approval policy). If one person does both, register `model_operator`.
- Registering an actor (`permit actor-add`) requires the token of a registered human. Only when there is no registration at all yet can the first person be registered with a confirmation on an interactive terminal ([first registration](../../runbooks/operations.md#first-registration-when-there-is-no-operator-yet)).
- Inside an agent's session, registering an actor, `resume` and acceptance evaluation are refused even with a token. However, operations in the management console (including clearing the kill switch) are not authenticated, and an agent running as the same macOS user can use any token it can read ([limits](../../runbooks/operations.md#limits-of-this-authentication)).

- The token cannot be passed as a command argument. Pass it in one of the following ways.
  1. **Recommended**: run it on your own terminal without setting the environment variable `FACTORY_OPERATOR_TOKEN`. The command asks `operator token:`, and the input is entered without being shown.
  2. If you pass it in an environment variable, set it in a way that does not stay in the shell history (△: unverified). Example: enter it hidden with `read -rs FACTORY_OPERATOR_TOKEN`, pass it with `export FACTORY_OPERATOR_TOKEN`, and remove it after the work with `unset FACTORY_OPERATOR_TOKEN`.
- Keep the token **outside the project** (the same as the guidance shown when `permit actor-add` displays the token).
- Do not write the token directly in a command string, leave it in the shell history in the form `FACTORY_OPERATOR_TOKEN=<token> factory ...`, or paste it into a Claude Code conversation or a document.

## 5. Common steps (what the commands in each guide mean)

Replace `<case>` with each case's ID.

### ① Setup

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Set up (case name) with the small resource setting. Run each step one at a time and report whether each succeeded or failed in a table.

```bash
make doctor PROFILE=lite          # 診断（setup 前でも動く）
make setup PROFILE=lite           # ネットワーク：uv.lock どおりに依存を入れる
make fetch CASE=<case>            # ネットワーク：許可リストの公開データ・固定モデルを取得して SHA-256 を検査
uv run factory data split --case <case>   # offline：分割して manifest を書く（学習に必要）
make check                        # 静的検査＋速いテスト（offline。先に make console-setup が要る）
make smoke CASE=<case>            # 小さな縦断確認
```

With `--offline`, `fetch` only checks the files already fetched (`uv run factory fetch --case <case> --offline`).

### ② Training and candidate freeze

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Train (case name), freeze the baseline and the comparison candidate, and note down each identifier (digest). Acceptance evaluation is done by a human, so do not run it.
> Template: Read the results of training and freezing, and report whether each step ran to the end and whether the origin of each frozen candidate can be traced without gaps. Do not mention a verdict or a pass.

```bash
uv run factory pipeline run --case <case>        # Temporal の workflow（validate→split→features→train→predict_dev。変わらない stage は cache hit）
uv run factory candidate freeze --case <case> --model <model> \
    --request-id req-<case>-1 --reservation-id res-<case>-1
```

- `pipeline run` reports the stages it ran and the cache hits. If the input is the same, the second run is a cache hit and finishes in about 2.5–4 seconds (measured on the fixture; times on real data are not recorded). Starting Temporal and starting the worker are done automatically for this run ([Temporal runbook](../../runbooks/temporal.md)).
- `freeze` turns the trained model into a **candidate that cannot be changed**. Note down `candidate` (`sha256:...`) in the output. **The same content gives the same digest** (`created: false`. △: re-freezing has not been confirmed on a real machine. The check of the mechanism is in the repository's tests).
- `--request-id` is the identifier of the improvement request, and `--reservation-id` is the identifier of the budget reservation. When you freeze manually, pass unique strings that you choose yourself (this command does not check whether they exist in the control ledger).
- Freeze **both** the baseline candidate and the candidate you want to compare. They are used to see the difference in acceptance evaluation.

### ③ Acceptance evaluation (run by a human)

Acceptance evaluation is run **by a human**. Claude Code does not run it. Before running it, a human decides the thresholds and the loss assumptions and reflects them in the contract. The full procedure and cautions are in the [acceptance evaluation walkthrough](../../runbooks/acceptance-walkthrough.md).

The verdict flow is shown below. A pass is not permission to deploy. Refusal and inconclusive are the cases where no verdict is produced, or where the evidence is insufficient.

```mermaid
flowchart TB
    A["受入評価（人が実行。操作者 token で認証）"]
    V["判定"]
    P["pass：合格（配備の許可ではない）"]
    F["fail：基準を満たさない"]
    I["inconclusive：判定に必要な根拠が足りない"]
    RC["拒否：candidate_code_changed（固定の後にコードが変わった）"]
    RL["拒否：試行の上限（1 候補 1 回・1 要求 2 候補・累計 10 候補）"]
    H1["人が判断：評価報告と Model Card を読んでから permit を出すか決める"]
    H2["人が決める：閾値（threshold_pending のときは未決。閾値を合格のために変えない）"]
    H3["人が決める：再固定（新しい候補）か、固定したコードの復元か"]
    KEEP["現状維持（permit を出さない。正常な結果）"]
    A --> V
    A -->|"今のコードで固定されていない"| RC
    A -->|"上限に達している"| RL
    V --> P
    V --> F
    V --> I
    P --> H1
    I --> H2
    RC --> H3
    F --> KEEP
```

The diagram shows the key points of the verdict flow. Thresholds, loss assumptions and re-freezing are decided by a human.
```bash
# まず基準を（baseline なしで）。operator token を尋ねます
uv run factory acceptance --case <case> --candidate <基準のdigest> --request-id req-<case>-1 --actor <自分のid>
# 次に比較候補を、基準を指定して
uv run factory acceptance --case <case> --candidate <候補のdigest> --request-id req-<case>-1 --baseline <基準のdigest> --actor <自分のid>
```

- **You need your own operator token** ([4.5](#45-human-operations-and-the-operator-token); the role is `model_operator` or `evaluation_owner`). The performer in the record is the id of the authenticated actor. `--actor` can be omitted (if given, it is refused unless it matches the authenticated id). `make acceptance` authenticates in the same way.
- **Only candidates frozen with the current code can be evaluated.** Because the code was changed in M7, candidates frozen in M5 are expected to be refused by the current acceptance evaluation with `candidate_code_changed` (△: based on what the code says. Acceptance evaluation was not run in M7). Whether to re-freeze (a new candidate; about 8 slots remain in each case's holdout) or to restore the frozen code is decided by a human.
- The output is only `verdict` (`pass` / `fail` / `inconclusive`), `reason_codes` and aggregate metrics (no rows or labels are output).
- **Acceptance is once per candidate, at most 2 candidates per request, and at most 10 candidates in total on the same holdout.** Once the number of attempts is used up, no further evaluation is possible. Do not run it casually many times.
- `threshold_pending` means that a human has not decided the evaluation threshold. **Until the threshold is decided, most cases end up `inconclusive`.** Do not change the threshold to make a candidate pass.
- A pass is not deployment permission.

### ④ Try it out (run one candidate without a permit)

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: I want to try the frozen candidate by starting it. Starting it keeps running, and stopping it too, so I will do both in a separate terminal. You only check the response after it starts (that it is ready, and the shape of the prediction response to a synthetic input). Add that the content of the response is not evidence of quality.

```bash
uv run factory serve --candidate <digest> --port 8101       # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz                          # {"status":"ready",...}
uv run --frozen python scripts/user/case_sample_request.py <case> > /tmp/req.json   # 合成のサンプル入力
curl -s -X POST http://127.0.0.1:8101/v1/predict -H 'content-type: application/json' -d @/tmp/req.json
```

- The input has the form `{"records": [ {...}, ... ]}`. The response is `{"candidate": ..., "predictions": [...]}`.
- The sample input is **entirely synthetic values** and only shows that the model responds. **The content of the response (scores or classes) is not evidence of the model's quality.**
- An inference is recorded in `.factory/control.sqlite` before the response is returned (if it cannot be recorded, 503). The records of inferences tried here are also subject to the retention period (30 days).
- Resending with the same `Idempotency-Key` header returns the same result. Reusing it with a different input gives 409.
- Explanation (for diagnosis): `POST /v1/explain` (the same body), or the command `uv run factory explain local --candidate <digest> --input record.json` (a JSON of one record, not the body). An explanation is not grounds for causation or for pass/fail.

### ⑤ Human approval (permit)

A human does this in a separate terminal. See [4.5](#45-human-operations-and-the-operator-token) for how to pass the token.

```bash
uv run factory permit actor-add --actor-id <自分のid> --role model_operator   # token は1回だけ表示。対話端末のみ
uv run factory permit serve                                                  # 127.0.0.1:8200 の review 画面とAPI
uv run factory permit show --report <評価報告のdigest> --card model-card.md   # 審査資料。--review に渡す digest も表示
uv run factory permit issue --report <評価報告のdigest> --review <showのdigest>   # operator token が要る
```

| Command | Mark | Notes |
|---|---|---|
| `uv run factory permit actor-add --actor-id <自分のid> --role model_operator` | ○ | The token is shown only once, and it can be created only on an interactive terminal. Running it non-interactively is refused with exit 64 (M7 record). If the same actor already has a token, it asks `create a new token for <id> (<role>)? an existing one stops working [y/N]`, and answering yes makes the existing token unusable (the wording shown in the record). When registered actors exist, it also asks for a human's operator token (△: the record predates the addition of authentication) |
| `uv run factory permit serve` | △ | The review screen and API on 127.0.0.1:8200. In M7, only that `make demo` started the review on 8200 was confirmed (○). `permit serve` itself has not been run directly |
| `uv run factory permit show --report <評価報告のdigest> --card <file.md>` | △ | Not run. Shows the review materials and the digest to pass to `--review` |
| `uv run factory permit issue --report <評価報告のdigest> --review <showのdigest>` | △ | Not run. An operator token is required |

Read the metrics, confidence intervals and verdict reasons in the evaluation report, and the Model Card. **If performance has not improved, or the result is `inconclusive`, do not issue a permit; keep the status quo.** For details of the procedure, see [operations](../../runbooks/operations.md#human-approval)・[acceptance-walkthrough](../../runbooks/acceptance-walkthrough.md).

### ⑥ Deployment

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: The entry point of the demo keeps running, so I will start it in a separate terminal. While no deployment permission exists, it should be stopped in the state of waiting for a human's approval; you only check that state and the reason it is waiting. Do not touch the deployment permission.

**The first deployment is not `release deploy` but `make demo` (done by the supervisor).** After issuing a permit, do it in this order.

```bash
make demo CASE=<case> PROFILE=lite                  # 最初の配備：MLflow→review→worker→router の順に起動（常駐）。permit が無いと waiting_human で待機
uv run factory release deploy --case <case> --candidate <digest> --permit <permit-id> --shadow-input <parquet>   # 2 回目以降の切替（記録された release がある場合）
uv run factory release status --case <case>
uv run factory release rollback --case <case> --reason "<理由>"      # 前のリリースへ戻す
```

Without a permit, `make demo` **does not deploy** and stops at `waiting_human` (exit code 75). This is not a fault. `--shadow-input` is a Parquet file of input records.

- Real-machine record (○): running the first `release deploy` without a permit was refused with exit code 64 and `anomaly_demo has no recorded release: the first release is served by the supervisor`.
- Real-machine record (○): `release status` before deployment returns `deployed: null`, `consistent: false`. In the code, `consistent` becomes `true` only when the deployment record and the router's route point to the same release (△: description. The display after deployment is not in the M7 record).
- `release deploy` starts and checks Green, switches the route under the permit, and drains Blue (△: running the switch is not in the M7 record).

### ⑦ Operation

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Build the dashboard that summarizes the operation of (case name) and report where the output is. Decisions on human review and delayed labels are made by a human, so you do not decide them.

| Purpose | Command | Mark | Notes |
|---|---|---|---|
| Create the drift detection reference | `uv run factory drift init --case <case> --reference <parquet> --split dev` | ○ | M7 record: created the reference from a dev sample for `anomaly_demo` (exit 0) |
| Check for drift | `uv run factory drift check --case <case>` | △ | Needs online records of a deployed release. Not run |
| Submit labels that arrived late | `uv run factory feedback submit --file <json>` | △ | Not run. Needs prediction records and authentication |
| Request a human review | `uv run factory review request --case <case> --kind random_audit --ids <ids.txt> --reason label_shortage` | △ | Not run. `--kind` is one of `uncertainty`・`high_risk`・`random_audit` |
| Handle observations and incidents (operations loop) | `uv run factory ops run --case <case> --stream <name> --observations <observations.jsonl>` | △ | Not run |
| Dashboard | `uv run factory dashboard build` | ○ | M7 record: created HTML, CSV and JSON in `.factory/reports/dashboard/` (exit 0) |
| Trace one inference to its release, candidate, run and data | `uv run factory dashboard trace <prediction_id>` | △ | Not run |

(The marks are read as described in § 1. The ○ marks in this table come from the records of the M7 real-machine check and were run on the fixture project.)

Drift is a starting point for diagnosis; on its own it does not trigger retraining or promotion.

### ⑧ Stop

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Stop all operations of the factory and report that the stop record (the kill switch) has been set. Clearing it is decided by a human after the cause is confirmed, so you do not clear it.

| Purpose | Operation | Cleanup |
|---|---|---|
| Stop `make demo` / `factory serve` | Ctrl-C in that terminal | None |
| Stop the whole factory (emergency stop) | `make stop` (`uv run factory stop --reason "<理由>"`) | Stops only the processes it owns; the state remains. **The kill switch remains set**, so before resuming, a human runs `uv run factory resume --reason "<理由>"` (an operator token is required). The resident Temporal server and worker are not stopped. To stop them, use `uv run factory temporal worker --stop` and `uv run factory temporal stop` (confirmed by a real-machine record) |
| After a crash or restart | `uv run factory reconcile` | Tidies interrupted jobs, reservations and artifacts to match the control ledger |

While stopped (kill switch), the next step is not started. The exit code is 77 for case procedures (`report case`) and 75 for the search and experiment loops (`tune`・`experiment`). Clearing is done by a human with `uv run factory resume --reason "..."` (an operator token is required) after checking the cause.

## 6. Deletion (common)

**Deletion is done by a human on their own terminal.** Do not ask Claude Code to do it (editing `.factory/**` is refused, and the agent has no permission to delete either). Before deleting, always check the following.

1. **Stop the services** (`make stop`, or Ctrl-C). Make sure no `factory` processes remain in `ps`.
2. **Look at what you are deleting.** Check the size of the location to delete with `du -sh .factory/*` before deleting it.
3. **Separate what may be deleted from what must not be deleted** (table below).

### 6.1 Deletion stages

Ordered from lightest. **Stage 2 and later cannot be undone** (what re-fetching or retraining can restore is only derived artifacts; records do not come back).
The deletion stages are shown in order from lightest. Stage 2 and later cannot be undone. What can be restored is only the derived artifacts that re-fetching or retraining can rebuild. The "Can it be restored" column in the table below is the authoritative source.

```mermaid
flowchart TB
    S0["前に：サービスを止め、消す場所のサイズを確かめる"]
    S1["段階 1：実験の作業領域（台帳と MLflow の記録は残る）"]
    S2["段階 2：期限切れの記録（tombstone が残り、戻せない）"]
    S3["段階 3：ケースの学習結果（作り直せる。固定した候補は残る）"]
    S4["段階 4：取得データとモデル（make fetch で取り直せる）"]
    S5["段階 5：.factory 全体（戻らない。証拠も消える）"]
    S6["段階 6：.venv（make setup で作り直せる）"]
    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6
```


| Stage | What is deleted | Method | Can it be restored | Verification status |
|---|---|---|---|---|
| 1. Experiment workspace | The workspace of finished experiment loops (may include old DVC cache) | `uv run factory experiment clean [--request <id>]` | Outputs, logs, the control ledger and MLflow records remain | ○ (M7 record C28) |
| 2. Expired records | Inference and feedback records older than 30 days, input payloads older than 7 days | `uv run --frozen python -m mlops_factory.lifecycle ttl` (shows counts) → `... lifecycle audit` (audit of remaining items; exit 1 if any) | Cannot be restored (a tombstone remains) | ○ (`audit` only. M7 record C38: none remaining, exit 0) |
| 3. The case's training results | `.factory/work/<case>/` (working directory for training and prediction) | `rm -rf .factory/work/<case>` | Regenerated by `pipeline run`. A frozen candidate is in `.factory/objects` as a self-contained bundle, and `serve` checks and reads it (for `nlp_demo`・`vision_demo` the bundle also contains the embedding model and backbone) | △ |
| 4. The case's fetched data and models | `.factory/data/raw/<asset>`, `.factory/data/derived/`, `.factory/models/<model>` (per case, see each guide) | `rm -rf` | Re-fetched with `make fetch CASE=<case>` (designed to be checked against the pinned SHA-256). Check the result with `fetch --offline` | △ |
| 5. All runtime state | All of `.factory/` (including the control ledger, MLflow, candidates, evidence and audit records) | `rm -rf .factory` | **Cannot be restored.** The evidence of permits, evaluations and approvals is also lost. Only when discarding the verification environment | △ |
| 6. Environment | `.venv` (dependencies) | `rm -rf .venv`; rebuild with `make setup` | Can be rebuilt (network) | △ |

### 6.2 What must not be deleted

The following are the **evidence** of candidates, evaluations and approvals. No means of deleting them is provided, and deleting them makes later verification impossible. If you are only tidying up a case, keep them.

| Location | Contents |
|---|---|
| `.factory/control.sqlite` | Control ledger (budget, approvals, events, the audit chain) |
| `.factory/objects/sha256/` | Frozen candidates and evaluation reports (identified by content) |
| `.factory/evidence/`, `.factory/lineage/`, `.factory/reports/` | Evidence, lineage, reports |
| `.factory/mlflow/` | Records of experiments and model registration |
| `.factory/operator/` | Acceptance data (holdout) and keys. Not shown to the agent |
| `tasks/evidence/`, `docs/` | The project's completion evidence and documents (for developers) |

### 6.3 Checks after deletion

```bash
uv run factory fetch --case <case> --offline   # 取得データを消した場合：残りの検査（消したものは未取得と出る）
uv run --frozen python -m mlops_factory.lifecycle audit   # 期限切れの記録が残っていないか
make doctor PROFILE=lite                         # 環境の診断
```

### 6.4 Other remnants

- **Claude Code conversation records** are outside the project (in Claude Code's storage location under your home directory). These guides assume raw data is not put into conversations, but if you want to delete them, delete them yourself from there.
- Deletion does not reach **copies outside** `.factory/`, such as Time Machine, or the overwriting of SSD blocks.
- Trained models and evaluations made from deleted predictions or labels are recorded as **invalidated**, not deleted (the models themselves are not removed). For details, see [retention](../../runbooks/retention.md).

## 7. Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| `make demo` stops at `waiting_human` (exit 75) | There is no permit. This is by design. Try it with `factory serve`, or have a human do ⑤ in chapter 5 |
| `release deploy` is refused with `the first release is served by the supervisor` (exit 64) | Do the first deployment with `make demo` (⑥). Issue a permit, then run `make demo` |
| `factory serve` stops with exit 75 | The port is in use (`refused to start: port ... is already in use`). Change `--port`. Exit 75 is the same value as `waiting_human` |
| Temporal is still running after `make stop` | The resident server and worker are not stopped by `make stop`. Stop them with `uv run factory temporal worker --stop` and `uv run factory temporal stop` |
| Nothing proceeds because it is "stopped" (exit 77 for case procedures; 75 for the search and experiment loops) | The kill switch. Check the cause and run `uv run factory resume --reason "..."` |
| It does not start because a port is in use | It fails without stopping other processes. Check the owner with `lsof -nP -iTCP:8101 -sTCP:LISTEN`. Change it with `--port` / `--router-port` |
| `acceptance` gives `inconclusive` | The threshold is undecided (`threshold_pending`), the sample is too small (`slice_too_small`), and so on. Read the reason codes. Do not change the threshold to get it through |
| `acceptance` is refused with `candidate_code_changed` | The code changed after the candidate was frozen. M5 candidates are in this state. A human decides whether to re-freeze (a new candidate) or to restore the frozen code ([acceptance evaluation walkthrough](../../runbooks/acceptance-walkthrough.md)) |
| `acceptance` refuses (limit) | The limit on the number of attempts (once per candidate, 2 candidates per request, 10 in total on the same holdout) has been reached |
| `experiment run` is refused with `case_not_supported` (exit 64) | A case other than `anomaly_demo`・`forecast_demo`. Being out of scope is by design |
| `fetch` fails | The network and the allow-list. With `--offline`, only the check of already-fetched data is done |
| State is unclear after a crash | `uv run factory reconcile`. The procedure is in [control-ledger](../../runbooks/control-ledger.md) |
| A check failed (for developers) | Turn the failure into a reproduction case. [failure-regression](../../../../dev/runbooks/failure-regression.md) |

## 8. Limits of these guides

- The environment checked is a single Apple M5 Max (`lite`). Intel Macs, `standard`・`extended`, and MPS are unverified.
- Deployment (⑤⑥) and deletion (⑨) include descriptions of steps that were not run (△). **When running them for the first time, do so with only one case and proceed while checking the results.**
- In the M5 records, the acceptance evaluations of all six cases had undecided thresholds and were `inconclusive` (M5 records). Not a single permit has been issued. (For developers: [ADR-0065](../../../../dev/adr/0065-m5-results.md))
- In this repository's environment, acceptance evaluation was done in M5 on at least 2 candidates per case (the baseline and the comparison candidate). That many of the limit of 10 candidates in total on the same holdout have been used. In a new environment, counting starts from 0. Because of the code changes in M7, M5 candidates are refused by the current acceptance evaluation (see ③).
- The training time on real data has not been recorded. Measured on the fixture (synthetic data), the first `pipeline run` took about 13 seconds and a re-run with cache hits about 2.5–4 seconds (○). The first run takes that long for each case.

