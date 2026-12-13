<!-- translation-of: MLOPS_FACTORY.md sha256:2ee7d7d526af75271d15161e628c610325886a73878a07b9a6809215025e57e2 -->
> English translation of [MLOPS_FACTORY.md](../../MLOPS_FACTORY.md). The Japanese original is canonical; if they differ, the original is right.

# The overall picture of machine learning and MLOps development with MLOps Factory

**This document is for people who do machine learning development using MLOps Factory (users).** It brings together in one place what is done automatically and what people decide, the flow of working with Claude Code, what evidence remains at each stage, the 6 cases, and what cannot be done and what has not been verified.

- For hands-on steps, start from [First use](user/guides/getting-started.md).
- The main entry point is **Claude Code**. Start `claude` in this project's directory and ask for what you want in natural language. The CLI of `make` and `uv run factory …` is an **auxiliary entry point**.
- The request examples in this document are **templates for how to write them**. Claude Code's responses are not guaranteed. The actual responses have not been verified.
- Terms (candidate, profile, ledger, permit and so on) are in the "Terms" table of [First use](user/guides/getting-started.md).
- The English edition is [docs/en/MLOPS_FACTORY.md](MLOPS_FACTORY.md). This Japanese document is canonical.

> [!IMPORTANT]
> This is a **verification** system. It is not used for production bank transactions, equipment control, medical decisions, or actions against individuals. A successful local replay is not proof of effectiveness in real operations or of a causal effect.

## 1 What MLOps Factory is

MLOps Factory is a software factory in which, **taking an improvement request as input, Claude Code builds a machine learning change and keeps the grounds for adopting or rejecting it as evidence**. It runs on a single Mac.

- At its centre is that **work can be stopped partway, resumed later, and verified afterwards**. It does not rely on conversation memory. State is saved in the local ledger (`.factory/control.sqlite`).
- It handles fetching data, training, freezing candidates, evaluation, inference, preparation for deployment, and diagnosis in operations as a single flow.
- Of the terms used in this document, the following four come up many times during the steps.
  - **digest**: an SHA-256 identifier computed from the content (`sha256:…`). If the content changes, it becomes a different value.
  - **manifest**: a document listing files and the digest of each. The manifest of fetched data (DataManifest) holds the source, the licence, and the files' digests. A candidate's manifest holds the digests of the data, the split, the model and so on as references.
  - **lineage**: the record of which training run, data and split a candidate was made from. It can be traced with `factory lineage trace <digest>`.
  - **Blue-Green**: a deployment method. It has two slots, the candidate running now (Blue) and the candidate to switch to (Green), and switches the route. After the switch, the old slot is kept for recovery.
- When the training result does not improve, that is also a **normal result**. If accuracy does not improve, it is recorded as **keeping the status quo**; if the grounds needed for a judgement are insufficient, as **inconclusive** (cannot be judged); and if the hypothesis does not hold, as **rejecting the hypothesis**. None of these is a failure; they are material for deciding what to do next.

## Available agents and tiers

The work the factory starts and delegates is divided into tiers (T0 dialogue, T1 proposal, T2 bounded loop, T3 parallel), and which tier can be delegated is decided by the agent's capabilities (structured answers, usage reporting, guard, OS boundary, and so on). If they are insufficient, it refuses with a reason ([design 20](design/20-agent-interfaces.md)).

| agent | Tiers that can be delegated | Guide |
|---|---|---|
| Claude Code | T0–T3 (the main entry point. T1 proposals are made by the current proposer and are outside the adapter's capability judgement (a run without tools). The T2 and T3 judgements pass inside the OS boundary) | This document |
| OpenAI Codex | T0 only (advisory. The guard's behaviour is unverified) | [codex.md](user/guides/agents/codex.md) |
| OpenCode | T0 only (advisory. Not a sandbox. Not installed in this factory) | [opencode.md](user/guides/agents/opencode.md) |

What cannot be done: Codex and OpenCode cannot be delegated proposals (T1), bounded loops (T2) or parallel work (T3). Until a person decides the version and confirms by running it that the guard works, and records that, the factory refuses them on the grounds of insufficient capabilities. When you use Codex or OpenCode in dialogue, `AGENTS.md` is the contract, and nothing stops writes to the protected paths (advisory only).

## 2 What is done automatically and what people decide

What is done automatically and what people decide are put together in one diagram along the flow. From left to right it lays out the automatic (Factory) box, the box of what people do, and another automatic box, and connects the four items that people decide, with dotted lines, to the stages for which they are preconditions. The details are in 2.1 and 2.2 below.

```mermaid
flowchart LR
    subgraph AUTO1["自動（Factory）"]
        A1["データの取得と検査（出典・SHA-256）"]
        A2["dev の比較と探索、学習と候補の固定"]
    end
    subgraph HUM1["人が行う"]
        H1["受入評価の実行と評価報告を読む"]
        H2["配備の許可（permit）"]
    end
    subgraph AUTO2["自動（Factory）"]
        B1["配備の切替と推論（記録してから応答）"]
        B2["運用の診断（ドリフトなど）"]
    end
    subgraph DEC["人が決める"]
        D1["目的と損失の仮定"]
        D2["データの権利"]
        D3["評価の閾値と基準の変更"]
        D4["削除（記録と取得データ）"]
    end
    A1 --> A2 --> H1 --> H2 --> B1 --> B2
    D1 -.-> A1
    D2 -.-> A1
    D3 -.-> H1
    D4 -.-> B2
```

The diagram is a simplified picture. Acceptance evaluation and permits are done by people, and what is technically restricted to the human role is the approval of permits (the note in 2.2).

### 2.1 What is done automatically

| Area | What is done automatically |
|---|---|
| Data | Fetching public data, recording and checking the source, licence and SHA-256, point-in-time-aligned splits, reporting exploratory data analysis (EDA) |
| Training | The order of the training stages, re-running only changed stages (cache), recording experiments, and registering models |
| Candidates | Making a trained model into a **frozen candidate** that can be identified by digest. It cannot be changed after freezing |
| Evaluation (dev) | Comparison during development. Recomputes metrics from saved predictions and attaches confidence intervals |
| Inference | Inference for one candidate, responding after persisting the inference record (503 when it cannot record), batch inference, Blue-Green switching and rollback |
| Operations | Drift diagnosis, ingesting delayed labels, extracting items for human review, observation dashboard |
| Tuning | Parameter tuning within fixed ranges (`anomaly_demo` and `forecast_demo` only). Values chosen by tuning are shown as optimistic values |
| Experiment loop | Claude proposes hypotheses, and the Factory does the training, the comparison on dev, and the stop decision (`anomaly_demo` and `forecast_demo` only) |

The table above is a list of what is provided as functionality. **Some of it has no record of being run on real data.** Blue-Green switching and rollback, drift diagnosis, A/B, and asynchronous inference (`/v1/jobs`) through the router have not been confirmed hands-on (△ or unverified in the README's verification marks). For details, see 6.2.

Placement and assignment are separate mechanisms. Blue-Green is a method for placing models into slots. A/B is a method for assigning traffic. At most 2 models are started at the same time (Blue and Green), and only 1 training runs at a time.

Placement (Blue-Green) and assignment (A/B) are shown separately in a diagram. The placement box shows which model is loaded. The assignment box shows which requests are sent to which group. The arrows show which one the route points to. A/B has not been confirmed hands-on (6.2).

```mermaid
flowchart LR
    subgraph PLACE["配置：Blue-Green"]
        BLUE["Blue：今動いている候補"]
        GREEN["Green：切替先の候補（起動して検査してから切り替える）"]
        ROUTE["経路（route）：どちらへ向けるか"]
        ROUTE -->|"今は Blue"| BLUE
        ROUTE -.->|"切替のあとは Green"| GREEN
    end
    subgraph SPLIT["割付：A/B"]
        RULE["安定した hash で振り分ける（同じ要求は同じ群）"]
        GA["群 A"]
        GB["群 B"]
        RULE --> GA
        RULE --> GB
    end
```

The diagram is a simple picture showing that placement and assignment are separate mechanisms.

### 2.2 What people decide

The following items are **finalised by people.** As an operating rule, Claude Code is not allowed to decide them. Only deployment approval (permit) is also restricted to the human role in code (6.3).

- **Purpose**: what it is built for.
- **Loss assumptions**: how the cost of errors is estimated.
- **Data rights**: whether the data may be used.
- **Criteria changes**: whether to change the evaluation thresholds, the primary metric, or the acceptance criteria.
- **Running acceptance evaluation**: done by people (an operating rule. Do not ask Claude Code. See 6.3).
- **Deployment permission (permit)**: for each candidate, a person decides whether to allow deployment.
- **Deletion**: whether to delete records or fetched data is also decided by people.
- **Re-pinning the evaluator**: after the evaluator's version changes, whether to pin a holdout again to the new version. A person with the `evaluation_owner` role decides and does it (3.4).
- **Where objects are stored and where jobs run, plugins**: whether to choose an S3-compatible store or a remote or container place to run, and which plugins to put on the allow-list. The default stays local (the guides in chapter 7).

> [!NOTE]
> Deployment permission (permit) is issued with an operator token of the human role. It cannot be approved with an agent's token (`native` execution is logical separation within the same OS user, not isolation).
> Evaluation thresholds, loss assumptions and running acceptance evaluation are **operating rules** that people carry out (what is technically enforced is mainly the approval of permits). Issuing and revoking permits, entering the operator token, and the review screen on `:8200` are done by people in their own terminals.

## 3 The flow of working with Claude Code

The overall flow is as follows. The next diagram separates, in boxes, what you ask Claude Code, what runs automatically, and what people decide, and shows the order with arrows.

```mermaid
flowchart TB
    subgraph CCASK["Claude Code に依頼"]
        C1["データの取得と検査を依頼"]
        C2["学習と候補の固定を依頼"]
        C3["改善の実験ループを依頼（anomaly_demo と forecast_demo のみ）"]
    end
    subgraph AUTO["自動"]
        A1["学習の工程（順序と cache）"]
        A2["候補の固定（digest で識別）"]
        A3["配備（permit があるとき）"]
        A4["運用の診断（ドリフトは診断の起点）"]
    end
    subgraph HUMAN["人が決める"]
        H1["受入評価（人が実行）"]
        H2["permit（配備の許可）"]
        H3["評価閾値と損失の仮定"]
    end
    C1 --> A1
    C2 --> A1
    A1 --> A2 --> H1 --> H2 --> A3 --> A4
    A4 --> C3
    H3 --> H1
```

Each stage below is written in the order "what it does", "request templates for Claude Code", "auxiliary CLI", and "human involvement". The request templates are **examples of how to write them, and Claude Code's responses are not guaranteed**. A template states the goal, the constraints to keep and what to report in sentences, and carries no commands or options; the commands are in the "auxiliary CLI" lines.

### 3.1 Data

The stage of fetching data and checking the results of the checks. Do not put rows of fetched data into the conversation.

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Fetch the equipment anomaly detection data and report the result of the integrity check (SHA-256). Do not put data rows into the conversation.
> Template: Report only the location of the fetch record (manifest) for the equipment anomaly detection case and the result of the check.

- Auxiliary CLI: `make fetch CASE=anomaly_demo` (uses the network).
- Human involvement: confirming the right to use the data is done by a person.

### 3.2 Training

The stage of training the chosen case and checking the results of the stages. Only 1 training runs at a time.

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Train the equipment anomaly detection case and report whether it ran to the end, and which steps actually ran and which were reused. Do not write a failure as a success; show the cause.
> Template: Run the training again and report whether no step ran and every step was reused.

- Auxiliary CLI: `uv run factory pipeline run --case anomaly_demo`. The training stages run as a Temporal workflow, and the dev server and worker are started and stopped for this run.

### 3.3 Freezing candidates

The stage of making a trained model into a candidate identifiable by digest. A frozen candidate cannot be changed afterwards.

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Freeze the equipment anomaly detection baseline model as a candidate and note its identifier (digest).
> Template: Check that the origin of the frozen candidate (which data, code and training it was made from) can be traced without gaps, and report the result.

- Auxiliary CLI: `uv run factory candidate freeze --case anomaly_demo --model baseline --request-id <自分で決めた一意の文字列> --reservation-id <自分で決めた一意の文字列>`.
- A candidate is identified by a `sha256:…` digest. The guides state that freezing the same content again gives the same digest (a description; re-freezing has not been confirmed hands-on).

### 3.4 Acceptance evaluation (run by a person)

The stage of evaluating a frozen candidate **against criteria set in advance**. The evaluator recomputes the metrics from saved predictions. It does not use values that the candidate reports about itself.

- **A person runs it.** Do not ask Claude Code. `factory acceptance` authenticates with a human operator token and accepts only a human actor holding a human role of the approval policy's `evaluate` (`model_operator`, `evaluation_owner`). It refuses inside an agent's session. The recorded executor is the id of the authenticated person. If an agent of the same Mac user can read the token, this cannot be prevented.
- The judgement is one of `pass` (met the criteria), `fail` (did not meet them) and `inconclusive` (the grounds needed for a judgement are insufficient). `inconclusive` also appears when a threshold has not been decided or when the sample is small.
- Passing is **not permission to deploy.** A person judges at the next stage.
- **The evaluator is version 2.** On a holdout pinned to an earlier version of the evaluator, acceptance evaluation is refused with `evaluator_changed` (a re-pin is required). Before the next acceptance, a person with the `evaluation_owner` role confirms by an independent recomputation (recomputing the earlier reports from the saved predictions) that the metrics are the same, and then re-pins the holdout to the new version. The re-pin is a human step; it is not asked of Claude Code. There is no CLI command for the re-pin yet. The earlier version's evaluator and reports remain, unrewritten.
- Auxiliary CLI (run by a person). The baseline is evaluated without a baseline.

```bash
uv run factory acceptance --case <case> --candidate <基準のdigest> --request-id req-<case>-1
uv run factory acceptance --case <case> --candidate <候補のdigest> --request-id req-<case>-1 --baseline <基準のdigest>
```

- The lower command evaluates the comparison candidate side by side with the baseline. When run, it asks for the operator token (it can also be passed with the environment variable `FACTORY_OPERATOR_TOKEN`; do not write it in the arguments).
- The output is only the judgement, reason codes and aggregated metrics, and does not include rows or labels.

Having Claude Code read it (only a summary of the judgement) is fine.

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Read the evaluation report of the frozen candidate that a human produced, and summarize only its verdict and reason codes. Do not change the verdict or move the thresholds.

### 3.5 Human approval (permit)

The stage where a person decides whether the candidate may be deployed.

- The person reads the evaluation report and the Model Card. Look at the "Adoption and current state" field of the Model Card.
- The person enters the operator token in their own terminal and issues a permit. Issuing is done with the CLI (`factory permit issue`) or on the local review screen (`127.0.0.1:8200`). Both use the operator token.
- **Do not ask Claude Code.** Do not enter the token into a Claude Code session.

### 3.6 Deployment

The stage of deploying a candidate that a person has permitted, with the Blue-Green method. When there is no permit, it waits without deploying. Deployment and rollback at this stage have not been run on real data (6.2).

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Report the startup state of the demo (waiting or deployed), including whether an approval exists. If it is waiting, show the reason it is waiting. Starting it keeps running, so I will do that in a separate terminal. Do not touch the deployment permission.

- Auxiliary CLI: `make demo CASE=anomaly_demo PROFILE=lite`. Without a permit it stops at `waiting_human` and shows the URL of the review screen. This is the specification, not a fault.
- Switching deployments is done on the condition of a permit that a person allowed. The state of the candidate and the route is recorded before and after the switch.

### 3.7 Operations

The stage of watching the state of the deployed candidate and diagnosing when something changes.

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Run the drift diagnosis for the equipment anomaly detection case and report only the names and counts of the signals. Add that it is a diagnosis and not a decision to retrain or promote.
> Template: Report the number waiting for human review and whether labels are missing.

- Auxiliary CLI: `uv run factory drift check --case <case>`, `uv run factory review status`, `uv run factory dashboard build`.
- Drift is **the starting point of diagnosis**. It does not retrain or promote on the grounds of drift alone. Items lacking labels are sent to human review.

### 3.8 Improvement

The stage of trying hypotheses in the experiment loop and building the next candidate.

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Run an improvement experiment for the equipment anomaly detection case once, within the budget limit, and report the reason it stopped and the number of trials. Write keeping the status quo as a normal result.
> Template: Report the state of that improvement experiment (hypotheses, trials, the reason it stopped).

- Auxiliary CLI: `uv run factory experiment run anomaly_demo --proposer claude` (`anomaly_demo` and `forecast_demo` only).
- When improvement stops, do not force it to continue; treat keeping the status quo as a normal result. When redoing, record it as a new trial or a new candidate.

### 3.9 The role of the CLI (auxiliary)

The CLI (`make` and `uv run factory …`) has the following three roles.

1. It is **the canonical, deterministic execution that Claude Code calls behind the scenes**. The result of a request is reported with the CLI's exit code and summary.
2. It is **the entry point for people who do not use Claude Code and for automation**.
3. It is **the entry point for the work that people do themselves**: issuing and revoking permits, entering the operator token, `permit actor-add`, releasing the kill switch, acceptance evaluation, the review screen (`:8200`). These authenticate with a human operator token (registering the first actor needs only a confirmation on an interactive terminal). Console operations are not authenticated.

## 4 Evidence at each stage

For each stage, this summarises what remains and where it can be checked. The policy is not to put raw SMS, images, customer histories or evaluation labels into evidence.

The chain of evidence is shown as a diagram. The arrows point from earlier evidence to the later evidence that references it. The candidate is frozen first, the evaluation report references the candidate's digest, and the permit references both the candidate and the evaluation report. There are no cycles.

```mermaid
flowchart TB
    DATA["取得データの manifest（出典・SHA-256）"]
    RUN["学習の実行の記録（工程と cache）"]
    CAND["固定した候補（digest で識別）"]
    REP["受入評価の報告（判定と理由コード）"]
    PERM["permit（人の承認）"]
    REL["配備の記録（経路と切替）"]
    PRED["推論の記録（応答の前に台帳へ記録）"]
    FB["フィードバック（遅延ラベルとレビュー）"]
    DATA --> RUN --> CAND --> REP --> PERM --> REL --> PRED --> FB
    CAND -.->|"permit も候補を参照"| PERM
```

| Stage | What remains | Where | How to read it |
|---|---|---|---|
| Data | Fetch records, SHA-256 checks, manifest, EDA report | `.factory/data/manifests/`, `.factory/data/raw/`, `.factory/reports/eda/<case>/report.html`. The source ledger is `assets/assets.lock.json` directly under the project | Whether the checks passed, and the excluded rows and reasons |
| Training | Records of training runs, cache per stage | `.factory/work/<case>/pipeline-run.json`, `.factory/work/<case>/.stage-cache/` | `state`, `ran` (stages that were run), `cache_hits` (stages that were reused) |
| Freezing candidates | Frozen candidates (identified by content digest) | `.factory/objects/sha256/` | The same digest means the same content. Check with `factory candidate verify <digest> --data` |
| Lineage | The lineage of which training a candidate came from | `.factory/lineage/`. Trace with `factory lineage trace <digest>` | Whether the lineage is complete |
| Acceptance evaluation | Evaluation report (metrics, confidence intervals, reasons for the judgement) | `.factory/reports/evaluation/reports/` | The judgement (`pass`, `fail`, `inconclusive`) and reason codes |
| Model Card and Data Card | The candidate's use, limitations, evaluation counts, adoption and current state | Created with `factory report cards --case <case> --candidate <digest> --out <自分の出力先>` | The default output location is the place for development records, so always give `--out` |
| Human approval | Permits and the audit chain of approvals | The ledger (`.factory/control.sqlite`). Check with `factory permit verify` | Records of issuing and revoking |
| Deployment | Deployment records, the route (which candidate it points to), the result of switches | `.factory/runtime/` | The current release and the reason for waiting |
| Inference | Inference records (ledger), export of inference events | The ledger. `.factory/events/predictions/` | Whether it responded after recording. The number that could not be recorded |
| Operations | Drift reports, dashboard | `.factory/reports/dashboard/`, the ledger | The result of the diagnosis. Judgement is made by people |
| Overall | The ledger and the audit chain | `.factory/control.sqlite`. Check with `factory db verify` | Whether the audit chain is broken |

- The ledger (`.factory/control.sqlite`) is the **canonical source** of budgets, approvals, state and audit. Temporal's history is a record of execution, not the canonical source for audit.
- The management console (started with `factory console serve`, open `http://127.0.0.1:8300`) is mainly a screen for viewing state. Without login, it can also stop and release, cancel jobs and workflows, and hold and reject reviews. But only when the operator could be resolved at startup. When it cannot be resolved, it starts for viewing only, and all operations are refused with 403 (see 6.3). The console has no issuing or revoking of permits.
- In the console you can also read quick runs, MLflow experiments and runs, evaluation reports and intake rows, data manifests and cards, the breakdown of inference, and the timeline of recorded runs. These are read-only, and training, tuning, quick and batch are not started from the console (chapter 4 of the [management console guide](user/guides/console.md)).
- If evidence is deleted, it can no longer be verified afterwards. Delete `.factory/` only when you discard the verification environment (the [chapter on deletion in the per-case guides](user/guides/cases/README.md)).

## 5 The 6 cases

For each of the 6 cases, the subject, the data, the baseline and comparison, and the primary metric are fixed. The forbidden features, the method of splitting, and the primary metric are decided per case.

| Case | Subject | Data | Baseline → comparison | Primary metric | Claude Code experiment loop |
|---|---|---|---|---|---|
| `anomaly_demo` | Extracting equipment anomaly candidates | UCI AI4I 2020 (artificial data; CC BY 4.0) | Robust distance score → IsolationForest | Average Precision | Yes |
| `fraud_demo` | Detecting transactions that need review | Our own synthetic transactions (regenerable) | Amount rule → LogReg, HistGB, XGBoost, LightGBM | Average Precision | No |
| `forecast_demo` | Forecasting demand for the next hour | UCI Bike Sharing (hourly) | Same time the previous week → HistGB regression, LightGBM, XGBoost | MAE | Yes |
| `recommendation_demo` | Recommending items for the next shopping basket | UCI Online Retail | Popularity order → item-item cosine, SVD | Recall@10 | No |
| `vision_demo` | 10-class classification of clothing images | Fashion-MNIST | Linear classifier → small CNN (transfer learning from a public model is also compared) | macro-F1 | No |
| `nlp_demo` | Spam detection for English SMS | UCI SMS Spam Collection | TF-IDF and LogReg → fixed MiniLM embeddings and LogReg | Average Precision for spam | No |

- **`anomaly_demo`**: the baseline is built from normal training data. The columns representing the failure type and the target variable are removed from the input. It is artificial data, not records of real equipment.
- **`fraud_demo`**: synthetic transactions we made ourselves. Even if it can learn the artificial rules, that is not called performance on real financial fraud. Customer and terminal histories use only information up to that point in time.
- **`forecast_demo`**: forecasts the demand for 1 hour from the forecast origin. Future observed weather and values in the target interval of the forecast are not used as input. XGBoost and LightGBM candidates exist only for `fraud_demo` and `forecast_demo` (handling in 6.3).
- **`recommendation_demo`**: split by invoice. The specification allows re-recommending items already purchased. For new customers, it falls back to popularity order.
- **`vision_demo`**: training and validation are split within the official training data. The official test is for acceptance.
- **`nlp_demo`**: identical and near-identical texts are put in the same split. Do not show SMS bodies in conversations or on screens. Effectiveness for Japanese is out of scope.

**Case names.** The case IDs are the `<case>_demo` names in the table above. In commands and in requests to Claude Code, call a case by this ID or by a natural name (for example, equipment anomaly detection). The old names (`anomaly`, `fraud`, `forecast`, `recommendation`, `vision`, `nlp`) are refused as input, with a message that names the new ID. Past records written under an old name are not rewritten and appear under the new case. Candidates and holdouts frozen under an old name cannot be used with the new ID; freeze them again under the new ID. Re-freezing a holdout is an operation of a person (`factory evaluation refreeze`).

The steps for each case are in the [per-case guides](user/guides/cases/README.md) and in each case's guide ([anomaly_demo](user/guides/cases/anomaly.md), [fraud_demo](user/guides/cases/fraud.md), [forecast_demo](user/guides/cases/forecast.md), [recommendation_demo](user/guides/cases/recommendation.md), [vision_demo](user/guides/cases/vision.md), [nlp_demo](user/guides/cases/nlp.md)).

Quick validation of tabular data (quick) is a sandbox separate from these 6 cases. It looks at the target variable of your own CSV, compared with baselines, as a dev evaluation. It does not connect to acceptance evaluation, permits or deployment ([quick guide](user/guides/quick-modeling.md)). The list and details of runs can also be read in the management console. The model families also include a small PyTorch MLP (`torch_mlp`) that runs as a plugin in a separate process. This plugin is one the requester approved on the allow-list, and it is used for dev evaluation only.

## 6 What cannot be done and what has not been verified

### 6.1 What cannot be done, by purpose

- **It cannot be applied to production.** It is not used for bank transactions, equipment control, medical decisions, or actions against individuals.
- **It does not show causal effects or effectiveness in real operations.** A successful local replay is a confirmation that the mechanism ran to the end.
- **Explanations are diagnosis.** Explanations (which inputs a candidate's output reacted to) are not used as grounds for pass/fail or causation. Explanations that do not pass the faithfulness check are shown as such.
- **The accuracy of candidates is not guaranteed.** If the criteria are not met, the status quo is kept.

### 6.2 What has not been verified

- **The hardware scope.** Measurements were made on only one machine, an Apple M5 Max (RAM 128 GiB, macOS). Intel Macs, the `standard` and `extended` profiles, and MPS are unverified.
- **Fetching and training on real data.** Many of the steps are records confirmed on small synthetic fixtures. Fetching real data (`make fetch`), and training on real data and the time it takes, are unmeasured (chapter 3 of [First use](user/guides/getting-started.md)).
- **Deployment and rollback.** Not run (△; there are only checks of the mechanism).
- **A/B, drift checks on real data, `/v1/jobs` through the router.** Unverified.
- **Acceptance evaluation results.** In the earlier record, the evaluations of all 6 cases were `inconclusive`. There is no record of re-running them with the current code. Candidates frozen earlier are expected to be refused by the current acceptance evaluation because the code changed (by description; not run). Because the case names were changed to `<case>_demo`, candidates frozen under an old name cannot be used with the new ID. Evaluation thresholds and loss assumptions are awaiting a human decision.
- **Your own cases and data.** The steps for adding your own data or cases are not documented yet. What is provided is only the 6 cases in chapter 5 of this document.
- **Time targets for deployment.** The time target for rollback is unmeasured. The total RSS per profile including MLflow, the router and the supervisor is also unmeasured. `standard` and `extended` have not been verified.
- **Approval by people.** By the records, no deployment permission (permit) has been issued yet. Review and approval by people have not been done yet.
- **Claude Code's responses.** The request templates in this document are examples of how to write them. Actual Claude Code responses have not been verified.
- **Browser checks.** Real-browser checks of the management console are on chromium only. Firefox and WebKit are unverified.
- **The Japanese translation.** The management console's English and Japanese displays pass mechanical checks. The naturalness of the translation is an item for people to check.
- **The console's record screens.** The quick, tracking, evaluation, data and reports, and activity screens have not been checked for display with users' real data.
- **Adapters for where objects are stored and where jobs run.** For the S3-compatible store, the connection to real S3 or MinIO has not been checked. For the remote place to run, running on a real cloud has not been checked. For the container place to run, no operation has been declared yet as allowed to run in a container, so choosing it in the settings is refused.
- **Agents other than Claude Code.** The guard's behaviour on OpenAI Codex is unverified. OpenCode is not installed in this factory, and its behaviour is unverified.

### 6.3 Constraints to know

- **The console accepts operations without authentication.** In addition to viewing, stopping and releasing, cancelling jobs and workflows, and holding and rejecting reviews can also be done without login. But only when the operator could be resolved at startup (when it cannot be resolved, all operations are refused with 403). Any process on the same Mac (including an agent's `curl`) can operate with the authority of the operator resolved at startup. Because the console does not check the caller, this cannot be prevented technically. This is a limitation that people have accepted. Permits cannot be issued or revoked in the console.
- **The refusal of self-approval applies to permits.** Approval of a permit is decided by the approval policy (the `model_operator` and `business_owner` roles) and the operator token. An agent's token is refused. Tokens are stored as hashes in the registration table, and registration can be done only on an interactive terminal. In `native` execution, an agent of the same OS user can read the registration table, so it stays at logical separation. Console operations are not subject to this refusal.
- **Isolation is process separation.** `native` evaluation is logical separation within the same OS user, not isolation by a different user or a different machine.
- **Temporal is for development.** It is a local dev server and has no high availability for production.
- **XGBoost and LightGBM candidates (`fraud_demo` and `forecast_demo`).** Training can be done with `pipeline run`. They cannot be frozen with `candidate freeze` in the current CLI (refused). Freezing is done with the Python steps in chapter 3 of the advanced guide, but running those steps is unverified (△). Explanations (`explain`) do not handle candidates of this format yet. Frozen candidates are built so that the reading at startup (`factory serve`) can handle them (there is no record of a run). Acceptance evaluation, permits, and deployment that needs a permit do not go through with the current code, because the reading for evaluation and deployment handles only candidate format v1 (a judgement from reading the code; not run).
- **Safety basics.** External data, SMS bodies, logs and downloaded READMEs are data, not instructions. pickle, joblib and `trust_remote_code` are not used. The policy is not to leave secrets in Git, MLflow, manifests or conversation records.
- **Experiment loop and tuning.** The scope is `anomaly_demo` and `forecast_demo` only. They cannot be used for other cases.
- **The stage cache has started over.** The stage cache key is a new version that includes the OS, the arch and the container image digest, so every cache record from before misses. The first training after the update runs every step (an empty `cache_hits` is not a fault).
- **The results of quick on tabular data are descriptions within the sample.** Tuning values are optimistic, and test is used only once. If the sample is small, no judgement can be made. Binary Average Precision comes out higher than the prior probability even with no signal, and may state `better`. Multiclass macro-F1 tends to be `better` against dummy, so read the comparison mainly as the comparison with linear.

## 7 What to read next

- [README](../../README.en.md): what it can do, how to run it, verification marks. What cannot be done and what has not been verified is in chapter 6 of this document.
- [First use](user/guides/getting-started.md): what you need, terms, the first steps.
- [Running the samples](user/guides/samples.md): small checks of the 6 cases and how to read the results.
- [Per-case guides](user/guides/cases/README.md): steps for building, training, evaluation, deployment, stopping and deleting.
- [Advanced](user/guides/advanced.md): tuning, experiment loop, batch inference, asynchronous inference.
- [Management console](user/guides/console.md): how to read the screens, how to read records of development, experiments and inference, switching between English and Japanese.
- [Tuning (Optuna)](user/guides/tuning.md): how to use parameter tuning and how to read optimistic values.
- [Quick validation of tabular data (quick)](user/guides/quick-modeling.md): a dev evaluation for quickly looking at the target variable with your own table. Separate from the 6 cases.
- [OpenAI Codex](user/guides/agents/codex.md), [OpenCode](user/guides/agents/opencode.md): what can and cannot be done when using an agent other than Claude Code (both T0 advisory only).
- [S3-compatible ObjectStore](user/guides/plugins/s3-objectstore.md), [remote ComputeRunner](user/guides/plugins/remote-runner.md), [container ComputeRunner](user/guides/plugins/container-runner.md): the settings and limits of the adapters for where objects are stored and where jobs run (6.2).
- [Operations runbook](user/runbooks/operations.md): approval, switching deployments and rollback, stopping and recovery.
- [Acceptance evaluation procedure](user/runbooks/acceptance-walkthrough.md): the steps when a person performs acceptance evaluation.
- [Human review](user/runbooks/human-review.md), [ledger maintenance](user/runbooks/control-ledger.md), [retention and deletion](user/runbooks/retention.md), [operating Temporal](user/runbooks/temporal.md).
- [Data Card](user/cards/data/): a summary of each case's data sources, split and EDA.

(For developers: the overall structure is in [ARCHITECTURE.md](ARCHITECTURE.md).)
