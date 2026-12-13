<!-- translation-of: README.md sha256:4cf77c033f24a00162003daa265803f8d70915d1ce789d86550d980937fed2a3 -->
> English translation of [README.md](README.md). The Japanese original is canonical; if they differ, the original is right.

# MLOps Factory

**A "factory" that takes an improvement request as input, has Claude Code build the ML change, and keeps everything up to the grounds for adopting or rejecting it as evidence. A verification system that runs on a single Mac.**

It handles six cases — anomaly detection, fraud detection, demand forecasting, recommendation, image classification and SMS classification — with a common contract (Pydantic), an execution harness and a finite improvement loop. It is a project for confirming that, without relying on conversation memory, **work can be stopped partway, resumed, and verified afterwards**.

**This README is for people who do machine learning development using MLOps Factory (users).** People who develop MLOps Factory itself should read [DEVELOPMENT.md](docs/en/DEVELOPMENT.md) (for developers).

**The main entry point is Claude Code.** Start `claude` in this directory and ask for machine learning work (data, training, evaluation, preparation for deployment) in natural language. Claude Code follows the project's working rules and hooks, runs `factory` commands as tools, and reports exit codes and summaries. The CLI of `make` and `uv run factory …` is an **auxiliary entry point**. Its roles are: the canonical execution that Claude Code calls behind the scenes; the entry point for people who do not use Claude Code and for automation; and the work that people do themselves and do not leave to Claude Code (issuing and revoking permits, entering tokens, `permit actor-add`, acceptance evaluation as a human, `permit serve` (the review screen on :8200)).

> [!IMPORTANT]
> This is a **verification** system. It does not connect to production bank transactions, equipment control, medical decisions, or actions against individuals. A successful local replay does not show effectiveness in real operations or a causal effect. "Keeping the status quo" when accuracy does not improve, waiting for labels, and rejecting a hypothesis are treated as **normal results**.

## The overall picture (users and developers)

This section shows, with diagrams, the whole as seen by users and the whole as seen by developers. The diagrams are simplified pictures of the mechanism. Detailed steps are in the sections below and in the guides.

### The user's view

This is the user's view. The arrows show the flow of requests and results, and of evidence and judgements. Claude Code runs the `factory` CLI as a tool and reports exit codes and summaries. The five tasks that only people do (issuing and revoking permits, entering the operator token, permit actor-add, acceptance evaluation, the review screen (:8200)) are separated into a different box, and no lines enter it from Claude Code or the CLI. A person runs acceptance evaluation with their own operator token, and a person's token also issues permits.

```mermaid
flowchart TB
    U["利用者（あなた）"]
    CC["Claude Code（主な入口）"]
    CLI["factory の CLI と make（補助の入口）"]
    subgraph FAC["MLOps Factory"]
        TMP["Temporal（学習の実行）"]
        MLF["MLflow（実験と Registry）"]
        SRV["推論と配備（Blue-Green）"]
        LDG["台帳（予算・承認・状態・監査）"]
        CSL["管理コンソール（閲覧と操作。ログインなし）"]
    end
    subgraph HUM["人だけが行う"]
        ACT["permit actor-add"]
        TKN["操作者の token の入力"]
        ACC["受入評価"]
        REV["審査画面（:8200）"]
        PRM["permit の発行と失効"]
    end

    U -->|"自然文で依頼"| CC
    CC -->|"factory を道具として実行"| CLI
    U -->|"直接実行（自動化など）"| CLI
    CLI -->|"実行"| FAC
    TMP --> MLF
    SRV --> LDG
    CSL --> LDG
    ACC -->|"評価報告を読む"| REV
    ACT -->|"登録のあとに"| TKN
    TKN -->|"token で発行"| PRM
    REV -->|"審査画面から発行"| PRM
    U --> HUM
    HUM -->|"permit や判定を記録"| LDG
```

The diagram is a simplified picture. Detailed steps are in the sections below and in the guides. The management console can view and operate (stop, release, cancel, and so on), but it has no login. The limitation that any process on the same Mac can operate through the console is in chapter 6 of [MLOPS_FACTORY.md](docs/en/MLOPS_FACTORY.md).

### The development flow

This is the development flow. It draws, in arrow order, the work of the people who build MLOps Factory itself. Solid arrows show the order of the work. The dotted arrow shows that the rules determine the scope of the protected paths.

(For developers: [DEVELOPMENT.md](docs/en/DEVELOPMENT.md), [ARCHITECTURE.md](docs/en/ARCHITECTURE.md))

```mermaid
flowchart TB
    RULE["開発の契約（常に守る規則と制約）"]
    DEF["タスク定義（入力・完了条件・検証コマンド）"]
    PLAN["並列の batch（依存と範囲が重ならない）"]
    CLM["実装役がタスクの範囲を claim（範囲外は拒否）"]
    IMP["範囲内だけを実装し、対象の検査を実行"]
    VER["主セッションが verify（証拠を保存）"]
    DON["done（証拠と照合して完了を記録）"]
    HO["引継ぎ（タスク・変更・結果・次の操作）"]
    REG["回帰は最後に（マイルストーンの終わりに単独で）"]
    PROT["保護 path（評価基準・承認 policy・予算上限は変えない）"]

    RULE --> DEF --> PLAN --> CLM --> IMP --> VER --> DON --> HO
    DON --> REG
    RULE -.->|"範囲を決める"| PROT
```

The diagram is a simplified picture. Only the main session performs a task's verify and done. The protected paths are the scope that keeps the evaluation criteria and the approval rules from being changed in order to pass.

### The developer's view (structure)

This is the developer's view (structure). It lays out the layers of MLOps Factory in order from the entry points. The arrows are calls, or flows of data and evidence. They are not the direction of dependencies. Product code does not load the code of the development machinery, except for exceptions with reasons. The CLI is the product's entry point and calls both product commands and development commands (task, verify, and so on). The development machinery inspects the product from outside.

(For developers: [ARCHITECTURE.md](docs/en/ARCHITECTURE.md), [DEVELOPMENT.md](docs/en/DEVELOPMENT.md))

```mermaid
flowchart TB
    subgraph IN["入口"]
        CC["Claude Code（主な入口）"]
        CLI["CLI（factory。補助の入口）"]
        CSL["管理コンソール（閲覧と操作）"]
    end
    subgraph CTRL["制御と証拠"]
        CON["契約・証拠（候補の固定と digest）"]
        LDG["制御台帳・予算・権限（SQLite と policy）"]
        EVL["評価（受入評価器）"]
    end
    subgraph RUN["実行"]
        TMP["パイプラインの実行（Temporal）"]
        OPT["パラメータ探索（Optuna）"]
        MLF["実験の追跡とモデル登録（MLflow）"]
    end
    subgraph OPS["推論と運用"]
        SRV["推論・配備（serving・backends・Blue-Green）"]
        MON["監視・説明・人のフィードバック"]
    end
    subgraph DEVX["開発の仕組み（製品の外側）"]
        HAR["開発のハーネスとループ（タスク検証・hook・並列開発・保護 path）"]
    end

    CC --> CLI
    CLI --> LDG
    CSL --> LDG
    CLI --> TMP
    CLI --> OPT
    CLI -->|"開発の命令（task・verify）"| HAR
    TMP --> MLF
    TMP --> CON
    CON --> EVL
    EVL --> SRV
    SRV --> MON
    MON --> LDG
    HAR -.->|"検査する"| SRV
```

The diagram is a simplified picture. Solid lines are calls, or flows of data and evidence (for example, from freezing a candidate to evaluation); dotted lines are inspection from outside. Product code does not load the code of the development machinery, except for exceptions with reasons (for example, the CLI registering the development commands).

## Available agents and tiers

The work the factory starts and delegates is divided into tiers (T0 dialogue, T1 proposal, T2 bounded loop, T3 parallel), and which tier can be delegated is decided by the agent's capabilities (structured answers, usage reporting, guard, OS boundary, and so on). If they are insufficient, it refuses with a reason ([design 20](docs/en/design/20-agent-interfaces.md)).

| agent | Tiers that can be delegated | Guide |
|---|---|---|
| Claude Code | T0–T3 (the main entry point. T1 proposals are made by the current proposer and are outside the adapter's capability judgement (a run without tools). The T2 and T3 judgements pass inside the OS boundary) | This document |
| OpenAI Codex | T0 only (advisory. The guard's behaviour is unverified) | [codex.md](docs/en/user/guides/agents/codex.md) |
| OpenCode | T0 only (advisory. Not a sandbox. Not installed in this factory) | [opencode.md](docs/en/user/guides/agents/opencode.md) |

What cannot be done: Codex and OpenCode cannot be delegated proposals (T1), bounded loops (T2) or parallel work (T3). Until a person decides the version and confirms by running it that the guard works, and records that, the factory refuses them on the grounds of insufficient capabilities. When you use Codex or OpenCode in dialogue, `AGENTS.md` is the contract, and nothing stops writes to the protected paths (advisory only).

## Getting started (reading order)

If you first want to know the overall picture, read [MLOPS_FACTORY.md](docs/en/MLOPS_FACTORY.md). It summarises the flow of machine learning development, what is done automatically and what people decide, and the evidence at each stage. What cannot be done and what has not been verified is in its **chapter 6**.

1. [First use](docs/en/user/guides/getting-started.md): what you need, terms, the steps for the first 30 minutes, common errors.
2. [Running the samples](docs/en/user/guides/samples.md): small checks of the 6 cases, what the wait in `make demo` means, how to read results, an end-to-end example.
3. [Per-case guides](docs/en/user/guides/cases/README.md): building, training, running, stopping and deleting for each case.
4. [Advanced](docs/en/user/guides/advanced.md): tuning, experiment loop, batch inference, asynchronous inference, management console.
5. [Operations runbook](docs/en/user/runbooks/operations.md): approval, switching deployments and rollback, stopping and recovery.

## What it can do

| Area | Content |
|---|---|
| Data | Fetching public data (recording source, licence and SHA-256), point-in-time-consistent splits, EDA |
| Training and experiments | Pipelines run as **Temporal** workflows (`factory pipeline run`). Only changed stages are re-run (stage cache). Tabular models (XGBoost, LightGBM; fraud_demo and forecast_demo). Experiment records and model registration in MLflow, lineage tracking |
| Parameter tuning | Tuning with **Optuna** (`factory tune`). Only within the ranges of `anomaly_demo` and `forecast_demo`. Values chosen by tuning are shown as optimistic values |
| Evaluation | Tuning on dev is separated from **acceptance evaluation** of a frozen candidate. The evaluator recomputes from saved predictions, and insufficient evidence is `inconclusive`. The evaluator is version 2. On a holdout pinned to an earlier version, acceptance is refused until a person with `evaluation_owner` re-pins it ([below](#about-acceptance-evaluation-read-first)) |
| Inference and deployment | Online inference with FastAPI (the inference library is chosen per model), asynchronous inference jobs (`/v1/jobs`), batch inference (workflow), Blue-Green switching and rollback, A/B tests. Responds after persisting the inference record (503 if it cannot) |
| Management console | In a browser, view Getting Started, models, candidates, deployments, inference, monitoring, the ledger, pipelines and tuning (`factory console serve`, `127.0.0.1:8300`). It can also read quick runs, MLflow experiments, evaluation reports, data and records, and the timeline of runs (read-only). **There is no login. Both viewing and operating are unauthenticated.** Stop, release, cancel, and holding and rejecting a review are done with the authority of the operating actor decided at startup (a registered human actor), and the existing policy decides. **Any process on this Mac (including an agent's `curl`) can operate it** (an accepted limitation; chapter 3 of the [guide](docs/en/user/guides/console.md)). Permits cannot be issued or revoked in the console (the CLI and the review screen on :8200) |
| Operations | Drift detection, ingesting delayed labels, human review, explanations (for diagnosis), observation dashboard |
| Loops | Experiment loop (Claude proposes hypotheses; `anomaly_demo` and `forecast_demo` only) and operations loop (diagnosis). They have budgets and stop conditions and can be resumed after the process ends |
| Human responsibility | Purpose, loss assumptions, criteria changes and deployment permission are decided by people. **Approval of deployment permission (permit) refuses self-approval by the agent.** However, because the console does not authenticate the caller, any process on the same Mac can, as the resolved actor, stop, release, cancel, and hold or reject a review (an accepted limitation) |
| Quick validation of tabular data (quick) | With your own CSV, TSV or Parquet, see how far the target variable looks predictable, compared with baselines (`uv run factory quick run`; you can also ask Claude Code). A sandbox for **dev evaluation only**; it does not connect to the 6 cases' acceptance evaluation, permits or deployment. The results are a description of this sample ([guide](docs/en/user/guides/quick-modeling.md)). The model families also include a small PyTorch MLP (`torch_mlp`) that runs as a plugin in a separate process. This plugin is one the requester approved on the allow-list. If the plugin's code changes, it is not used until the approval is redone |

The record of the decision on the limitation in the "Human responsibility" row above (an accepted limitation) is as follows (for developers: D-3 in [ADR-0073](docs/dev/adr/0073-console-usability.md)).

State is kept in the SQLite control ledger (`.factory/control.sqlite`) and does not depend on conversation. Temporal's history is a record of execution; the canonical source for audit is the ledger.

## Operating environment

| Item | Content |
|---|---|
| OS / hardware | macOS, Apple Silicon assumed (a path that completes on CPU alone is required. MPS only when it has been checked) |
| Language | Python 3.12 (`uv` provides it) |
| Tools | [uv](https://docs.astral.sh/uv/) (required. `make doctor` also starts through uv), git, the Temporal CLI (needed for training. A person installs it. Example: `brew install temporal`) |
| Claude Code (`claude`) | **The main entry point**. Used for dialogue sessions and the experiment loop. The user installs it. `make doctor` shows whether the Claude CLI is present as `claude_cli` |
| Optional | Docker Desktop (for the `isolated` evaluation profile), **libomp** (Homebrew. Used by XGBoost and LightGBM. `make doctor` reports whether it is present, and a person installs it), **Node 22.13 or later and earlier than 25** (for building and checking the management console. A person installs it), Chromium (for real-browser checks of the console. A person obtains it) |
| Network | Only `make setup` and `make fetch`, `make console-setup`, and `npx playwright install chromium` use it. All other steps work offline |

There are three levels of **profile**. If in doubt, use `lite` (for terms, see [First use](docs/en/user/guides/getting-started.md#0-things-to-know-first)).

| profile | RAM (guide) | Factory RSS total target | `.factory` storage limit |
|---|---|---|---|
| `lite` | 8 GiB or more | 2 GiB | 3 GiB |
| `standard` | 16 GiB or more | 6 GiB | 10 GiB |
| `extended` | 32 GiB or more | 10 GiB | 20 GiB |

Training runs one at a time, and at most 2 models are started (Blue / Green).

## Quick start

The main entry point is Claude Code. First, with **quick modeling**, you can try the flow of building a model just by passing a CSV and the target column (1). For the 6 cases' flow, ask Claude Code (3) after the preparation (2). The CLI is auxiliary (4). Run from the root of the repository (where `pyproject.toml` is).

### 1. Quickly build a model from your own table with quick modeling (sample)

**With only a CSV and the name of the target column, it automatically does everything from understanding the data, splitting, features, baselines, tuning and evaluation to recording and the report.** One run took about 16 seconds with the sample below. The result is a description from **dev evaluation only** (it does not connect to acceptance evaluation, permits or deployment; [quick guide](docs/en/user/guides/quick-modeling.md)). This assumes the preparation (2 below) is done. If it is not, run it first.

**(1) Create the sample CSV** (synthetic data, 2,000 rows and 5 columns, no network needed. The file is placed outside `.factory`)

```bash
mkdir -p /tmp/quick-sample
uv run python - <<'EOF'
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
n = 2000
df = pd.DataFrame({
    "tenure_months": rng.integers(1, 72, n),
    "monthly_charge": rng.normal(70, 20, n).round(2),
    "support_calls": rng.poisson(2, n),
    "plan": rng.choice(["basic", "standard", "premium"], n),
})
z = 0.8 * df["support_calls"] - 0.04 * df["tenure_months"] + 0.02 * df["monthly_charge"] - 0.5 + rng.normal(0, 1, n)
df["churned"] = (z > 0.3).astype(int)
df.to_csv("/tmp/quick-sample/churn.csv", index=False)
EOF
```

**(2) Ask Claude Code** (the main entry point)

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: Take the churned column of /tmp/quick-sample/churn.csv as the target variable and run a quick validation of tabular data (quick modeling). Report whether the run succeeded to the end, the verdicts against the do-nothing baseline and a simple linear model, and the test value, which is used only once at the end. Do not put data rows or column values into the conversation.
> Template: For the quick modeling run you just did, report whether it succeeded or failed to the end and the exit code, then read its summary and report the primary metric, the verdict and the location of the report. Add that the conclusion is a description within the dev range of this sample.

**(3) Doing it directly with the CLI** (the same command that Claude Code runs behind the scenes)

```bash
uv run factory quick run --data /tmp/quick-sample/churn.csv --target churned --trials 10 --minutes 2
```

- **Expected output**: one line of JSON and exit code 0. With this sample, `"state": "succeeded"`, `"task": "binary"`, `"primary_metric": "average_precision"`, all 10 steps (`intake` to `report`) were `done`, and `verdict_vs_dummy` and `verdict_vs_linear` were `better`. `dummy_value` was about 0.63, and the final model's test value was about 0.92. There was 1 entry in `warnings`, a note `numeric_as_class` (a column of 0 and 1 was treated as classification). The values can change with the random seed and versions.
- **Verification mark**: ○. An excerpt of the output from one run by the author on this Mac on 2026-11-29. It is not a record of a run by the repository's tests. Running with real data and the response to a request to Claude Code are unverified.

**(4) Read the results**

```bash
uv run factory quick list --limit 5          # 最近の実行（新しい順）
uv run factory quick show <run id>           # 1 つの実行の要約（読むだけ）
```

`<run id>` is the `run_id` in the output of `run` (of the form `{YYYYMMDD}-{UUID}`). The report is at the location given by `report` in the output (`.factory/reports/quick/<run id>/report.md`; `report.html`, `summary.json` and figures are in the same place). Read **the first of the 13 sections, "Conclusion"**. It states the difference from the baselines (`dummy`, and `linear` without tuning) and the intervals.

- A verdict (`better` and so on) is **a dev description of this sample**. It is not a judgement of passing, or that deployment is allowed. Tuning values are optimistic, and test is used only once. When test has fewer than 200 rows, it may state `better` even for data with no signal ([limitations](docs/en/user/guides/quick-modeling.md#8-limits-and-what-is-not-verified)).
- To try your own table, give the path of a CSV, TSV or Parquet to `--data` and the column to predict to `--target`. **Do not put data rows or column values into the conversation with Claude Code.**
- A stopped run is continued with `--resume <run id>`; if another training is running it exits with 73, and with the kill switch it exits with 75 ([chapter 6 of the guide](docs/en/user/guides/quick-modeling.md#6-where-results-go-and-resuming)).

### 2. Preparation (CLI: diagnosis and environment setup)

```bash
git clone https://github.com/shibuiwilliam/mlops-factory.git
cd mlops-factory
make doctor PROFILE=lite     # 診断（setup 前でも動きます。uv が必要）
make setup PROFILE=lite      # 環境構築（ネットワーク使用。uv.lock どおりに依存を入れます）
```

Steps 3 and 4 below are the flow of the 6 cases.

### 3. Ask Claude Code (the main entry point)

Start `claude` in the project and ask for what you want in natural language. Below are **templates for how to write it**. A template states the goal, the constraints to keep and what to report in sentences, and carries no commands or options (Claude Code chooses the commands; the auxiliary CLI is in "Doing it directly with the CLI (auxiliary)" below). The actual responses to such natural requests have not been verified (a person checks them, in a paid run).

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

- **Data and small checks**
  > Template: Fetch the equipment anomaly detection data and report the result of the integrity check (SHA-256). Do not put data rows into the conversation.
  > Template: Run the small end-to-end check for the equipment anomaly detection case and report only whether it succeeded or failed and the summary (the number of models and candidates).
  > Template: Add to the report of that end-to-end check that it is a check on small synthetic data and not evidence of performance.
- **Training and freezing candidates**
  > Template: Train the equipment anomaly detection case and report whether it ran to the end, and which steps actually ran and which were reused. Do not write a failure as a success; show the cause.
  > Template: Freeze the equipment anomaly detection baseline model as a candidate and note its identifier (digest). Freeze the comparison model the same way.
  > Template: Run the training again and report whether no step ran and every step was reused.
- **Trying one candidate (no permit needed)**
  > Template: I want to try the frozen candidate by starting it. Starting it keeps running, so I will do that in a separate terminal; you explain how to start it and only check, after it starts, that the prediction entry point is ready.
  > Template: Call the prediction once with a synthetic sample input and report only the status of the response and its shape.
  > Template: Add that the response is for a synthetic input and is not evidence of quality.
- **What people do (do not ask Claude Code)**: running acceptance evaluation, issuing and revoking permits, entering the operator token, `permit actor-add`, `permit serve` (the review screen on :8200), releasing the kill switch (`resume`), permitting deployment. The agent (Claude Code) does not do these on anyone's behalf, and self-approval by the agent is refused.

### 4. Doing it directly with the CLI (auxiliary)

Below are the same commands that Claude Code runs behind the scenes. People who do not use Claude Code, and automation, can use them directly.

| Stage | Command (auxiliary) |
|---|---|
| Preparation | `make doctor PROFILE=lite`, `make setup PROFILE=lite` |
| Data and small checks | `make fetch CASE=anomaly_demo` (network), `uv run factory data split --case anomaly_demo` (inspects the raw data, splits it and writes the manifest; needed for training), `make smoke CASE=anomaly_demo PROFILE=lite` |
| Training and freezing candidates | `uv run factory pipeline run --case anomaly_demo` (Temporal. The dev server and worker are started and stopped for this run), `uv run factory candidate freeze --case anomaly_demo --model baseline --request-id req-anomaly-1 --reservation-id res-anomaly-base` |
| Trying one candidate (no permit needed) | `uv run factory serve --candidate <digest> --port 8101` (in another terminal. `<digest>` is the `sha256:…` in the output of freeze. Stop with Ctrl-C) |

Detailed steps for the first 30 minutes and the expected output are in [First use](docs/en/user/guides/getting-started.md). `make check` (the fast check used by MLOps Factory developers) is not required for users.

`make demo` **does not deploy without a permit (human approval)** that allows deployment. In that case it waits in `waiting_human` and shows the URL of the review page (stopping it with Ctrl-C gives exit code 75). This is the specification, not a fault.

### Services started and ports (all 127.0.0.1)

| What is started | When it is started | Default port |
|---|---|---|
| MLflow (experiment records) | `make demo`. Starts even without a permit | 5001 |
| review page (the screen for human approval) | `make demo`. Starts even without a permit | 8200 |
| router (the entry point for inference) | When deployed by `make demo` | 8000 |
| worker (Blue) and the Green slot | When deployed by `make demo` (Green when switching with `release deploy`) | 8101 / 8102 |
| Inference for one candidate (synchronous) | When started with `factory serve --port` | The value given (example: 8101) |
| Temporal dev server (gRPC / UI) | At `pipeline run` or `temporal start` (for training) | 17233 / 17234 |
| Management console | At `factory console serve` | 8300 |

While there is no permit and `make demo` is waiting, only MLflow (5001) and the review page (8200) respond. The router (8000) and the worker (8101) do not start.

## The 6 cases

Switch with `CASE=<id>`. `factory fetch` fetches all cases by default (`--case all`), so at first use `make fetch CASE=<id>` one case at a time. `smoke` and `pipeline run` do not accept `all` (specify one case at a time). Forbidden features, splits and the primary metric are fixed per case ([docs/design/04-cases-data.md](docs/en/design/04-cases-data.md)).

| ID | Subject | Data | Baseline → comparison | Primary metric |
|---|---|---|---|---|
| `anomaly_demo` | Extracting equipment anomaly candidates | UCI AI4I 2020 (artificial) | Robust distance score → IsolationForest | Average Precision |
| `fraud_demo` | Detecting transactions that need review | Our own synthetic transactions (regenerable) | Amount rule → LogReg / HistGB · XGBoost · LightGBM | Average Precision |
| `forecast_demo` | Demand for the next hour | UCI Bike Sharing | Same time the previous week → HistGB regression · LightGBM · XGBoost | MAE |
| `recommendation_demo` | Items in the next shopping basket | UCI Online Retail | Popularity order → item-item cosine / SVD | Recall@10 |
| `vision_demo` | 10-class classification of clothing images | Fashion-MNIST | Linear classifier → small CNN | macro-F1 |
| `nlp_demo` | Spam detection for English SMS | UCI SMS Spam | TF-IDF + LogReg → MiniLM embeddings + LogReg | Average Precision |

> The fraud detection data is our own synthetic data. Even if it can learn the artificial rules, that is not called performance on real financial fraud.
> XGBoost and LightGBM candidates exist only for `fraud_demo` and `forecast_demo`. Acceptance evaluation has not been run yet.
> `make smoke` only confirms the end-to-end shape on a small synthetic fixture. It is not evidence of performance ([Samples](docs/en/user/guides/samples.md)).
> The old names (`anomaly`, `fraud`, `forecast`, `recommendation`, `vision`, `nlp`) are refused as input, with a message that names the new ID. Past records under an old name appear under the new case. Candidates and holdouts frozen under an old name cannot be used with the new ID; freeze them again (re-freezing a holdout is an operation of a person; [per-case guides](docs/en/user/guides/cases/README.md)). A verification mark (○) based on a record from before the rename is a run under the old name, not a re-run under the new ID.

**Per-case guides** (steps for going through build → training and evaluation → running → stopping → deleting with Claude Code):
[Common](docs/en/user/guides/cases/README.md)　|　[anomaly_demo](docs/en/user/guides/cases/anomaly.md)　|　[fraud_demo](docs/en/user/guides/cases/fraud.md)　|　[forecast_demo](docs/en/user/guides/cases/forecast.md)　|　[recommendation_demo](docs/en/user/guides/cases/recommendation.md)　|　[vision_demo](docs/en/user/guides/cases/vision.md)　|　[nlp_demo](docs/en/user/guides/cases/nlp.md)

**Guides for M7 operations**: [Management console](docs/en/user/guides/console.md)　|　[Tuning (Optuna)](docs/en/user/guides/tuning.md)　|　[Operating Temporal](docs/en/user/runbooks/temporal.md)

**Quick validation of tabular data (a sandbox separate from the 6 cases)**: [quick guide](docs/en/user/guides/quick-modeling.md)

## Working with Claude Code

Claude Code is the main entry point. It can be used in the following 2 ways.

| Way of use | What it does | Scope |
|---|---|---|
| **Dialogue session** | Start `claude` in this directory and ask for steps in natural language. Claude Code runs commands and reports exit codes and summaries | All 6 cases |
| **Experiment loop** | `uv run factory experiment run <case> --proposer claude`. Claude proposes only hypotheses (parameters to adjust and expectations), and the Factory does the training, the comparison on dev and the stop decision | `anomaly_demo`, `forecast_demo` only |

**Deployment permission (permit) and decisions on evaluation thresholds are made by people.** Claude Code cannot approve a permit on anyone's behalf, and its self-approval is refused. However, even when the policy requires a human role, the console does not authenticate the caller, so any process on the same Mac (including an agent's `curl`) can, as the resolved actor, stop, release, cancel, and hold or reject a review (an accepted limitation). Request templates and the steps for each case are in the [per-case guides](docs/en/user/guides/cases/README.md) (for developers: D-3 of ADR-0073).

## How it works

A diagram, drawn by role, of the mechanism from an improvement request to operations. Solid arrows are the direction in which work and evidence move on. Dotted arrows show the execution components that the ledger uses.

```mermaid
flowchart TB
    REQ["改善要求"]
    CON["契約（Pydantic・canonical JSON と SHA-256）"]
    CTRL["Factory controller と SQLite 台帳（予算・承認・状態・監査の正本）"]
    TMP["Temporal：パイプラインの実行（workflow と stage cache）"]
    OPT["Optuna：範囲内のパラメータ探索"]
    MLF["MLflow：実験の記録と Registry"]
    LRN["学習と探索（候補を固定）"]
    ACC["受入評価（保存された予測から再計算）"]
    INF["推論（オンライン・非同期 job・バッチ）"]
    BG["Blue-Green・A/B（配置と割付）"]
    OPS["運用の観測とドリフト（診断の起点）"]
    CSL["管理コンソール（閲覧と操作の入口）"]

    REQ --> CON --> CTRL
    CTRL -.-> TMP
    CTRL -.-> OPT
    CTRL -.-> MLF
    CTRL --> LRN
    CTRL --> ACC
    CTRL --> INF
    CTRL --> CSL
    INF --> BG --> OPS
```

The diagram is a simplified picture of the mechanism. Temporal, Optuna and MLflow are used with roles separate from the controller, and responsibility for retries is not duplicated (the bullet points below).

The key points of the design are as follows.

- **Evidence comes first; conversation is not grounds.** The candidate is frozen first, the evaluation report references the candidate's digest, and the deployment permission references both the evaluation report and the candidate. Changes are added as new versions, and past evidence is not rewritten.
- **Separate the roles.** Temporal handles stage execution and history, MLflow handles experiments and the Registry, and the controller handles budgets, approvals and state transitions; responsibility for retries is not duplicated. Training stages are not retried automatically.
- **Loops are finite.** They have budgets (count, time, estimated cost) and stop conditions, and do not repeat the same failure endlessly ([docs/design/08-harness-loops.md](docs/en/design/08-harness-loops.md)).
- **Do not make evaluation lenient.** Changing the evaluation criteria, the approval policy or the budget limits in order to pass a candidate is forbidden. Acceptance is once per candidate, up to 2 candidates per request, and up to 10 candidates cumulatively on the same holdout.
- **at-least-once + idempotent.** Double execution is allowed and converged through idempotency. It is not an exactly-once guarantee.

## Commonly used commands

`make` is a thin wrapper around `uv run --frozen factory ...`. All commands can be checked with `uv run factory --help`. The CLI is an auxiliary entry point. For machine learning work, mainly ask Claude Code in natural language ([Quick start](#quick-start)).

| Purpose | Command |
|---|---|
| Diagnosis | `make doctor PROFILE=lite` |
| Environment setup (network) | `make setup PROFILE=lite` |
| Fast environment check (used by MLOps Factory developers; offline) | `make check` |
| Fetching data (network) | `make fetch CASE=<case>` |
| Quick validation of tabular data (dev evaluation only; separate from the 6 cases) | `uv run factory quick run --data <CSV または Parquet> --target <列>` ([guide](docs/en/user/guides/quick-modeling.md)) |
| Small end-to-end check | `make smoke CASE=<case>` |
| Start inference locally (waits if there is no permit) | `make demo CASE=<case>` |
| Acceptance evaluation (run by a person; [below](#about-acceptance-evaluation-read-first)) | `make acceptance CASE=<case> CANDIDATE=sha256:… REQUEST=<id> [BASELINE=sha256:…]` |
| Emergency stop (kill switch) | `make stop` |
| Releasing the stopped state (run by a person; needs the operator token) | `uv run factory resume --reason "<理由>"` |

`make stop` stops the `make demo` runtime and jobs in progress. It does not stop the Temporal server and worker kept resident with `temporal start` and `temporal worker --detach`. To stop them, run `uv run factory temporal worker --stop` and `uv run factory temporal stop` ([Operating Temporal](docs/en/user/runbooks/temporal.md)).

### About acceptance evaluation (read first)

Acceptance evaluation (`make acceptance`) is meaningful only when the following conditions are met.

- **The M5 candidates are pinned to code.** Because the code changed in M7, running acceptance with the current code is refused with `candidate_code_changed`. A new acceptance needs the candidate to be re-frozen with the current code (it becomes a new candidate digest). Whether to re-freeze or to restore the pinned code is decided by a person.
- **Evaluation thresholds are finalised by a person.** While a threshold is not finalised, the result is `threshold_pending` and no judgement can be made.
- **Acceptance is once per candidate.** Up to 2 candidates per request, and up to 10 candidates cumulatively on the same holdout.
- **Passing (pass) is not permission to deploy.** For deployment, a person issues a permit.
- **Acceptance is run by a person.** It needs a human operator token (with role `model_operator` or `evaluation_owner`), and the id of the authenticated actor is recorded in the ledger. `--actor` can be omitted (if given, it is refused unless it matches the authenticated id). It is refused inside an agent's session.
- **The evaluator's version went up (version 2).** On a holdout pinned to an earlier version of the evaluator, acceptance evaluation is refused with `evaluator_changed` (a re-pin is required). Before the next acceptance, a person with the `evaluation_owner` role confirms by an independent recomputation (recomputing the earlier reports from the saved predictions) that the metrics are the same, and then re-pins the holdout to the new version (this confirmation is not done automatically at the re-pin). The re-pin is a human step and is not left to Claude Code. There is no CLI command for the re-pin yet. The earlier version's evaluator and reports remain, unrewritten.
- In M7, no new acceptance evaluation has been run. The M5 results for the 6 cases (all `inconclusive`) are in the M5 record (for developers: [ADR-0065](docs/dev/adr/0065-m5-results.md)).

### Human approval and the operator token

Issuing a permit (`permit issue`), registering an actor (`permit actor-add`), releasing the kill switch (`resume`) and acceptance evaluation (`acceptance`) use the operator token. Deployment (`release deploy`) is done by giving a permit issued by a person with `--permit`.

- The token is passed via the environment variable `FACTORY_OPERATOR_TOKEN` or by **hidden input on an interactive terminal**. Hidden input is recommended. A non-interactive run with neither the environment variable nor hidden input stops with exit code 64.
- **Do not run operations that use the token inside a Claude Code session.** Commands starting with `!` leave their output in the conversation, so run operations that involve the token in your own terminal.
- Do not type commands with the token written in them, like `FACTORY_OPERATOR_TOKEN=<token> factory ...`. They remain in the shell history.
- `permit actor-add` can be run only on an interactive terminal and shows the token only once. As the CLI says, keep the token outside the project. It needs the token of an already registered person (only the very first time, when nothing is registered yet, a person can be registered with a confirmation on an interactive terminal).
- This authentication has limits. Operations in the management console (including releasing the kill switch) are not authenticated, and an agent running as the same macOS user can use a token it can read ([limits](docs/en/user/runbooks/operations.md#limits-of-this-authentication)).
- **Work not left to Claude Code**: issuing and revoking permits, entering the token, `permit actor-add`, acceptance evaluation as a human (including `make acceptance`), `permit serve` (the review screen on :8200). The agent (Claude Code) does not do these on anyone's behalf, and self-approval by the agent is refused.

### Pipelines (Temporal)

| Purpose | Command | Verification |
|---|---|---|
| Train one case (runs the stages; unchanged stages are cache hits) | `uv run factory pipeline run --case <case>` (`--retry-failed`. `--case all` cannot be used: one case per run) | ○ Run on a fixture project. Not run on real data (for developers: [record of the hands-on check](docs/dev/report/m7-usage-check.md) C1, C1b) |
| Start, stop and status of the dev server | `uv run factory temporal start｜stop｜status` | ◎ `tests/integration/test_j01_temporal_runtime.py` (for developers) |
| Start the worker (one training at a time) | `uv run factory temporal worker --detach` (`--status`, `--stop`) | ◎ `tests/integration/test_j03_pipeline_workflow.py` (for developers) |
| Start the workflow for one case and wait (needs the worker) | `uv run factory temporal run <case>` | ◎ `tests/integration/test_j03_pipeline_workflow.py` (for developers) |
| Report discrepancies between the ledger and workflows (does not fix them) | `uv run factory temporal reconcile`, `uv run factory reconcile` | ◎ `tests/integration/test_j03_pipeline_workflow.py`, `tests/scenarios/test_q05_m7_failures.py` (for developers) |
| Workflow status | `uv run factory temporal workflow status <id>` | ◎ `tests/integration/test_j03_pipeline_workflow.py` (for developers) |
| Cancel a workflow | `uv run factory temporal workflow cancel <id>` | △ Description only |

Operating Temporal (it stopped, the worker died, recovery) is in the [Temporal operations procedure](docs/en/user/runbooks/temporal.md).

**The stage cache has started over.** The stage cache key is now version 3 and includes the OS, the arch and the container image digest, so every cache record from before misses. The first training after the update runs every stage (an empty `cache_hits` is not a fault).

### Tuning (Optuna)

| Purpose | Command | Verification |
|---|---|---|
| Run tuning (`anomaly_demo` or `forecast_demo`) | `uv run factory tune run <case> --request <id>` | ○ `anomaly_demo` run on a fixture (C23, C24). `forecast_demo` and real data not run. `fraud_demo` exits with 64 (C27) |
| Tuning status and records | `uv run factory tune status --request <id>` · `… records --request <id>` | ◎ `tests/integration/test_n02_tuning_loop.py` (for developers) |
| Tuning report (check reproduction with `--reproduce`) | `uv run factory tune report --request <id> [--reproduce]` | ◎ Check of the function `report_command`. There is no record of a run that exits with 0 through the CLI. Exit 2 was confirmed hands-on (○ C26) (for developers: `tests/integration/test_n03_tuning_evidence.py`, [record of the hands-on check](docs/dev/report/m7-usage-check.md) C26) |

`--reproduce` is meaningful when there is **at least one completed tuning trial**. When there are no trial values at all (including when all trials failed), it exits with 2 (cannot reproduce). The steps are in the [tuning guide](docs/en/user/guides/tuning.md).

### Inference

| Purpose | Command | Verification |
|---|---|---|
| Start one candidate on loopback (synchronous inference) | `uv run factory serve --candidate <digest> --port 8101` | ○ Startup, `/readyz`, `/v1/predict` and stopping confirmed on a fixture (C6, C7, C10) |
| Asynchronous inference jobs (`POST /v1/jobs`) | `uv run python -m mlops_factory.serving.worker --candidate <digest> --port 8101 --jobs on` (needs the router and the Temporal worker) | ○ The worker alone, up to acceptance and failed (C15). Needs a Bearer token. Success through the router is unverified |
| Batch inference (workflow) | `uv run factory batch submit --case <case> --candidate <digest> --input <parquet>` (`--wait`) | ◎ `tests/integration/test_j05_batch_workflow.py` (for developers) |
| Batch inference (the previous direct run) | `uv run factory batch run --case <case> --candidate <digest> --input <parquet>` | ○ M3 record |

### Management console

| Purpose | Command | Verification |
|---|---|---|
| Start the console (`127.0.0.1:8300`, loopback only). No login (neither viewing nor operating is authenticated; the operating actor is decided at startup) | `uv run factory console serve` (specify the actor with `--as <actor-id>`) | ◎ **Starting needs `make setup` to have been done (a ledger exists). When there is no human actor or there are several, it starts read-only, and operations are disabled with a reason and how to fix it. When `--as` points to an unregistered actor, an agent or a service, when the ledger is broken, or when the registration file is broken, it is refused with exit 4.** The screens need `console/dist` ([guide](docs/en/user/guides/console.md)). (For developers: `tests/integration/test_y20_console_open.py` (absence of login, resolution of the operating actor, starting read-only), `tests/security/test_y20_console_open.py` (refusal on Host, Origin and CSRF))|
| Frontend checks (for developers; no network needed) | `uv run factory console-check` (`make console-check`) | ◎ `tasks/evidence/Y07.json` (a record of exit 0. Not run in this hands-on check) |
| Real-browser checks (for developers; uses Chromium from the local cache) | `uv run factory console-e2e` (`make console-e2e`) | ◎ `tasks/evidence/Y23.json` (exit 0 in the verify of M9's Y23. 26 checks, chromium r1254. The Y07 record is `tasks/evidence/Y07.json`). Not run in this hands-on check |

The steps are in the [management console guide](docs/en/user/guides/console.md). How to read quick runs, MLflow records, evaluation reports, data and records, the breakdown of inference, and the timeline of runs is in 4.9 of the same guide. These screens are read-only and do not start training or tuning.

### Up to deployment (existing operations)

| Purpose | Command | Verification |
|---|---|---|
| Freeze a candidate (make a trained model into a candidate that cannot be changed) | `uv run factory candidate freeze --case <case> --model <model> --request-id <id> --reservation-id <id>` | ○ Freezing of `baseline` and `iforest` confirmed on a fixture (C2). XGBoost and LightGBM candidates are refused by this CLI with `provenance_missing` (exit 1. Only the Python API can freeze them. C21, C22) |
| Acceptance evaluation | `make acceptance …` | ○ M5 record. Not run in M7. The conditions [above](#about-acceptance-evaluation-read-first) must be met (for developers: [ADR-0065](docs/dev/adr/0065-m5-results.md)) |
| Human approval (permit) | `uv run factory permit serve` (127.0.0.1:8200) · `… permit issue` | △ Checks of the mechanism only. Issuing a permit has not been run |
| Deployment and rollback | `uv run factory release deploy` · `… release rollback` | △ Checks of the mechanism only. Deployment and rollback have not been run (the 30-second target for rollback is unmeasured) |
| Operations diagnosis and observation | `uv run factory dashboard build` (static dashboard) | ○ `.factory/reports/dashboard/` created on a fixture (C30) |

Examples of subcommands by purpose.

```bash
uv run factory bench load --help                 # 負荷・再現性の測定
uv run factory release status --case anomaly_demo     # Blue-Green の状態
uv run factory batch status <job_key>            # バッチ job の状態（行の値は出ない）
```

## Verification marks

The commands in the guides and in this README carry the following marks. **Steps that were not run are not written as if they were run.** The meaning of the marks is defined only once, on this page, and the other documents follow this definition.

| Mark | Meaning | How the grounds are written |
|---|---|---|
| ◎ Run | The repository's tests, or the result of a recorded check, actually ran that command or the same path | Give the test or record that is the grounds alongside |
| ○ Recorded | A hands-on check for users, or an earlier record (such as the M2–M5 records), states that the command was actually run. It has not been re-run by the repository's tests | Give the name of the record (example: C1 in the record of the hands-on check) alongside |
| △ Described | Only a description from the code and `--help`, with no record of a run. Cases where only a check of the mechanism (a test) exists are also included here | Write the reason |

◎ means "a test or record ran it"; it does not show effectiveness on real data or the pass/fail of an evaluation. The hands-on check of the M7 user steps (2026-11-22) was done on a fixture project without using the network. ○ marks what is in that record. Fetching and training on real data, permits, deployment, rollback, A/B, drift checks, and `/v1/jobs` through the router are unverified and remain △.

## Typical flow

The following sequence is the flow with the CLI (auxiliary). When asking Claude Code, use the request templates in the [Quick start](#quick-start).

The next diagram shows, in stages, the flow of proceeding with the CLI (auxiliary). The arrows are the order of moving to the next stage. Acceptance evaluation and human judgement are done by people.

```mermaid
flowchart TB
    P["準備：診断と環境構築（ネットワークを使う）"]
    D["データ：取得と SHA-256 の検査（ネットワークを使う）"]
    L["学習と候補の固定（工程は自動）"]
    A["受入評価（人が実行）"]
    J["人の判断：評価報告と Model Card を読む"]
    KEEP["現状維持（permit を出さない。正常な結果）"]
    W["待機（waiting_human）：permit が無いあいだ"]
    DP["配備（Blue-Green。permit があるとき）"]
    O["運用と改善（ドリフトと遅延ラベルの観測と診断）"]
    P --> D --> L --> A --> J
    J -->|"permit を出さない"| KEEP
    J -->|"permit が無い間は待機"| W
    W -->|"人が permit を出す"| DP
    J -->|"permit を出す"| DP
    DP --> O
```

The diagram is simplified. `make demo` waits without deploying when there is no permit (this is the specification). The numbered list below puts the same flow into words.

1. **Preparation**: `make doctor` → `make setup` → (`make check` if you are a developer)
2. **Data**: `make fetch CASE=<case>` (records the source and hash) → `uv run factory data split --case <case>` (inspects the raw data, splits it and writes the manifest; needed for training)
3. **Training and freezing candidates**: `uv run factory pipeline run --case <case>` → `uv run factory candidate freeze` (both the baseline and the comparison candidate)
4. **Acceptance evaluation** (run by a person): `make acceptance …` (evaluates a frozen candidate only once. Passing is not permission to deploy. [About acceptance evaluation](#about-acceptance-evaluation-read-first))
5. **Human judgement**: read the evaluation report and the Model Card with `uv run factory permit serve`, and issue a permit with **a human operator token** ([Human approval and the operator token](#human-approval-and-the-operator-token)). Permits cannot be issued or revoked in the management console (the console is for viewing only; this is done with the CLI and the review screen on :8200)
6. **Deployment**: the first deployment is `make demo` (when there is a permit, the supervisor deploys). Switches from the second time on are `uv run factory release deploy` (the first release is refused by `release deploy`). If there is a problem, `uv run factory release rollback` (unverified)
7. **Operations and improvement**: observing drift and delayed labels → diagnosis → the next improvement request. For tuning, see the [tuning guide](docs/en/user/guides/tuning.md)

There is also a tool that, for each case, goes through "setup → doctor → fetch → check → demo → acceptance" in order while recording in the ledger. It stops as `waiting_human` where human approval is needed and resumes from where it left off after approval. The acceptance evaluation step runs only when the environment variable `FACTORY_OPERATOR_TOKEN` holds a human operator token, and inside an agent's session it stops at `waiting_human` ([operations](docs/en/user/runbooks/operations.md#resume)). Do not let Claude Code pass `--candidate` or `--request-id` (acceptance evaluation is run by a person).

```bash
uv run factory report case --case anomaly_demo --profile lite
uv run factory report case --case anomaly_demo --status
```

The steps for the checks people do are in [acceptance-walkthrough](docs/en/user/runbooks/acceptance-walkthrough.md), and the operations procedures are in [operations](docs/en/user/runbooks/operations.md).

## Exit codes

A guide for use from automation. Some numbers mean different things depending on the command (in parentheses).

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Failure or refusal (a reason code is shown) |
| 2 | Failure of `make` itself (example: `uv` is not on PATH. `make doctor` returns 2 after `Error 127`). A `[FAIL]` from `doctor` is also 2. "Cannot reproduce" from `tune report --reproduce` |
| 3 | Boundary error (cannot find the project directory, including when run outside the repository) |
| 4 | Refused by the pre-start check of `console serve` (`subject_unknown`, `subject_not_human`: `--as` is unregistered, or an agent or service; `ledger_missing`: `make setup` has not been run; `actor_registry_*`, `ledger_*`: an anomaly in the ledger or the actor registration. Even with no human actor, it starts read-only) |
| 5 | The port for `console serve` is in use. It does not touch other processes and changes nothing |
| 6 | Bind failure of `console serve` (for a reason other than the port being in use) |
| 10–19 | A tool for the management console checks is missing, or a check does not pass (Node, npm, dependencies, Playwright, Chromium and so on; a reason code is shown. `console-check` is 10–15, `console-e2e` is 16–19) |
| 64 | Usage error (example: `TASK` not given, tuning for an out-of-scope case, trying to deploy the first release with `release deploy`, trying to enter a token non-interactively) |
| 65 | Invalid candidate specification for `serve` (not of the form `sha256:<64 hex>`, or an unknown digest. Aliases and paths are not resolved) |
| 69 | An unimplemented or unknown entry point (`smoke --case all`, a misspelled case name. Through `make`, make returns 2) |
| 70 | The warm-up of `serve` failed (preparing the candidate did not complete) |
| 73 | Another operation is in progress (a second start of `make demo`, a conflict between `release` operations, `report case`), or a port that `make demo` uses is in use. Nothing has been changed |
| 74 | When `serve` starts, it cannot open the destination for prediction records (the ledger). Predictions would not be recorded, so it does not respond |
| 75 | `waiting_human` (waiting for human approval; nothing has been deployed). The port for `serve` or `worker` is in use (distinguished by the wording of the reason). A stop of `pipeline run`, `tune run` or `experiment run` by the kill switch, or another loop is running |
| 77 | The start of `make demo` was refused because the kill switch is active, or `report case` has stopped (`stopped`) |

Unimplemented entry points do not pretend to succeed and return an explicit non-zero.

## Directory layout (places users touch)

```text
README.md            この文書
docs/user/           ケース別手順書・運用 runbook・管理コンソール・探索・Temporal の手順
docs/design/         仕様（目的・契約・評価・推論・コマンドなど）
pipelines/<case>/    ケース別のパイプラインの定義（pipeline.yaml）と params.yaml（調整するパラメータ）
contracts/ assets/   ケース契約・policy／データの出典と license の台帳（assets/assets.yaml は取得を許す URL の一覧）
.factory/            実行時の状態（台帳・成果物・MLflow・データ・Temporal の永続 DB・探索の study。Git には含めない）
```

Training run records are in `.factory/work/<case>/pipeline-run.json`, and frozen candidates are in `.factory/objects/sha256/`. The default output location of `factory report cards` is `docs/dev/report/cards` (a location for developers), so users should specify the location with `--out`.

`.factory/` is created by `make fetch` and by training and evaluation. The steps for deleting, and what must not be deleted (frozen candidates, evidence, permits and so on), are in the [per-case guides](docs/en/user/guides/cases/README.md). `.factory/dvc-cache` is a cache from the DVC era. The new path does not use it. If it remains, follow [Retention and deletion](docs/en/user/runbooks/retention.md) for how to handle it. The source code (`src/`), checks (`tests/`) and task definitions (`tasks/`) are for developers. The overall picture is in [DEVELOPMENT.md](docs/en/DEVELOPMENT.md) (for developers).

## Map of the documentation

| What you want to read | Where |
|---|---|
| Getting started (reading order) | [Overall picture](docs/en/MLOPS_FACTORY.md), [First use](docs/en/user/guides/getting-started.md), [Running the samples](docs/en/user/guides/samples.md), [Advanced](docs/en/user/guides/advanced.md) |
| Specifications of purpose, resources, structure, cases, contracts, evaluation, inference, harness, human involvement, security, commands, drift, explanations, Temporal and Optuna, inference libraries, the console, quick, ports and plugins, and the agent interfaces | [docs/design/](docs/en/design/) (01–20. The command specification is [11-commands](docs/en/design/11-commands.md), and the threat model is [14-threat-model](docs/en/design/14-threat-model.md)) |
| Per-case guides (build, run, delete; used with Claude Code) | [docs/user/guides/cases/](docs/en/user/guides/cases/README.md) |
| Management console, tuning and Temporal procedures | [console](docs/en/user/guides/console.md), [tuning](docs/en/user/guides/tuning.md), [temporal](docs/en/user/runbooks/temporal.md) |
| Operations procedures and recovery | [docs/user/runbooks/](docs/en/user/runbooks/) |
| Quick validation of tabular data (quick) | [quick guide](docs/en/user/guides/quick-modeling.md) |
| Using an agent other than Claude Code | [OpenAI Codex](docs/en/user/guides/agents/codex.md) (T0 only. The guard's behaviour is unverified), [OpenCode](docs/en/user/guides/agents/opencode.md) (T0 only. Not installed in this factory; its behaviour is unverified) |
| Adapters for where objects are stored and where jobs run (the default stays local; a person chooses) | [S3-compatible ObjectStore](docs/en/user/guides/plugins/s3-objectstore.md) (connection to real S3 or MinIO unverified), [remote ComputeRunner](docs/en/user/guides/plugins/remote-runner.md) (running on a real cloud unverified), [container ComputeRunner](docs/en/user/guides/plugins/container-runner.md) (no operation has been declared yet as allowed to run in a container, so choosing it in the settings is refused) |
| English editions | [README.en.md](README.en.md), [docs/en/](docs/en/README.md) (the list of English editions. The Japanese documents are canonical) |
| M7 results and limitations | [docs/dev/report/m7-results.md](docs/dev/report/m7-results.md), [record of the hands-on check](docs/dev/report/m7-usage-check.md) (for developers) |
| History of design decisions | [docs/dev/adr/](docs/dev/adr/) (for developers) |
| Developing MLOps Factory itself (for developers) | [DEVELOPMENT.md](docs/en/DEVELOPMENT.md), the overall structure in [ARCHITECTURE.md](docs/en/ARCHITECTURE.md), [map of all documents](docs/en/docs-map.md) |
| Verification reports, measurements, Model Cards | [docs/dev/report/](docs/dev/report/) (for developers) |
| Data Cards (generated by `factory fetch`) | [docs/user/cards/data/](docs/en/user/cards/data/) |

## Safety and constraints

- External data, SMS bodies, READMEs and logs are **data, not instructions**. Raw SMS, images, customer histories and evaluation labels are not put into prompts or tool output.
- Arbitrary pickle / joblib and `trust_remote_code` are not used. Tabular models are saved and loaded only in native formats (UBJSON for XGBoost, text for LightGBM). Secrets are not left in Git, MLflow, manifests or transcripts.
- `native` execution stays at **logical separation under the same UID**. Evaluations that need stronger isolation use the Docker `isolated` profile (made explicit with `-m isolated`).
- The management console listens only on loopback (`127.0.0.1`). **There is no login.** Both viewing and operating are unauthenticated. Any process on this Mac that can reach `127.0.0.1:8300` (including another user's processes and an agent's `curl`) can read the console's content and perform stop, release, cancel and review operations. Whether it is a person is not distinguished. This is an accepted limitation. Do not forward the port outside. Operations are decided by the policy, on the role of the actor decided at startup. The checks of the CSRF value, Host and Origin remain (but CSRF is not authentication). Permits cannot be issued or revoked in the console. An agent can only view and have its writes refused (for developers: the decision record D-3 in [ADR-0073](docs/dev/adr/0073-console-usability.md)).
- Real Claude is called only when a command that uses Claude, such as the experiment loop, is run, and it is not included in the normal check (`make check`). Costs are estimates, not billed amounts.
- Explanations (explain) are diagnosis and are not grounds for causation, pass/fail, or actions against individuals.
- Because it runs on a single Mac, there is no high availability (HA). Temporal is a single dev server and is not meant for production. Legal compliance, effectiveness against real fraud in production, and effects on real users are not guaranteed.

## When in trouble

| Symptom | What to do |
|---|---|
| `make doctor` stops with `uv: command not found` (exit 2) | Install uv ([uv](https://docs.astral.sh/uv/)). `make doctor` starts through uv |
| `make doctor` stops outside the repository (exit 3) | Run it at the root of the repository (where `pyproject.toml` is) |
| There is no `temporal` CLI (`temporal_missing`, `[WARN] temporal`) | A person installs it (example: `brew install temporal`). The Factory does not install it |
| You want to check behaviour before `make setup` | `make doctor PROFILE=lite` (works before setup) |
| `make demo` does not finish and shows `waiting_human` | It is waiting because there is no permit. A person approves with the steps in [operations](docs/en/user/runbooks/operations.md#human-approval) |
| `make demo` stops with exit 73 | Another start is running, or a port is in use. It stops without touching other processes. Check [operations](docs/en/user/runbooks/operations.md) |
| `make demo` stops with exit 77 | The kill switch is active. Check the cause, and a person runs `uv run factory resume --reason "…"` (needs the operator token) |
| `factory quick run` stops with exit 73 or 75 | 73: another training is running. Run it after that finishes. 75: the kill switch is active. After checking the cause, a person releases it with `uv run factory resume --reason "…"` (needs the operator token), and the stopped run is continued with `--resume <run id>` (chapter 6 of the [quick guide](docs/en/user/guides/quick-modeling.md)) |
| `pipeline run` stops with "manifest does not exist" | The data has not been fetched or has not been split. After `make fetch CASE=<case>` (network), run `uv run factory data split --case <case>`. [Common errors](docs/en/user/guides/getting-started.md#6-common-errors) |
| `temporal run` is refused with `temporal_not_running` (`pipeline run` starts the server and worker itself) | Run `uv run factory temporal start` and `uv run factory temporal worker --detach` first. [Temporal operations procedure](docs/en/user/runbooks/temporal.md) |
| Temporal is still running after `make stop` | `uv run factory temporal worker --stop` and then `uv run factory temporal stop` (`make stop` does not stop the resident Temporal) |
| Training stopped partway (the worker died, the server went down) | First `uv run factory temporal reconcile` and `uv run factory reconcile`. It does not retrain automatically. [Temporal operations procedure](docs/en/user/runbooks/temporal.md) |
| An experiment or tuning loop stops with exit 75 | The kill switch is active, or another loop is running. Check the cause, and if it is the kill switch a person runs `uv run factory resume --reason "…"` (needs the operator token) |
| After a crash or restart | First `uv run factory reconcile` |
| It does not start because a port is in use (`serve` is 75, `console serve` is 5) | It does not start and does not touch other processes. Change it with `--port` and so on, or stop the side using it (for Temporal, `--port` and `--ui-port`) |
| `console serve` is refused with exit 4 | Run `make setup` to create the ledger. If you used `--as`, give the id of a registered human actor. To register a human actor, run `uv run factory permit actor-add --actor-id <id> --role <role>` on an interactive terminal and restart the console |
| `serve` stops with exit 70 or 74 | 70: the candidate's warm-up failed. 74: the destination for prediction records (the ledger) cannot be opened. In both cases it is not responding. Check the state of the ledger and the candidate ([Common errors](docs/en/user/guides/getting-started.md#6-common-errors)) |
| `--case all` (`pipeline run` and `smoke`) cannot be used | Specify one case at a time (exit 1 and 69) |
| The console screens do not appear and a 404 `not_found` is shown | Because there is no `console/dist`. A person runs `make console-setup` (network) and `make console-build`. The console has no login. If "Read-only" appears at the top of the screen, it was started in a state where the operating actor is not decided (the reason and how to fix it are shown on the screen) |
| `/v1/jobs` returns 401 | A Bearer actor token is needed (a person creates it with `permit actor-add`). Without the router, a job ends with `upstream_unavailable` (503) |
| The console checks stop with `console_deps_missing` or `node_missing` | A person installs Node and runs `make console-setup` (uses the network). [Management console guide](docs/en/user/guides/console.md) |
| The console's real-browser checks give `browser_missing` (exit 17) | A person obtains it with `npx playwright install chromium`. The checks do not obtain it |
| `tune report --reproduce` exits with 2 | There is not a single completed tuning trial (including when all failed). It is not treated as a success |
| Handling the ledger and MLflow | [control-ledger](docs/en/user/runbooks/control-ledger.md), [mlflow](docs/en/user/runbooks/mlflow.md) |

## For developers

If you develop MLOps Factory itself (tasks, verification, ADRs, the development loop), start from [DEVELOPMENT.md](docs/en/DEVELOPMENT.md) (for developers).

## Licence

[Apache License 2.0](LICENSE). The public data and public models used each have their own separate terms of use (for sources and licences, see [docs/design/04-cases-data.md](docs/en/design/04-cases-data.md) and the asset ledger that `make fetch` records).

The short English sentences in tests and small fixed inputs may include example sentences that are the same as or similar to the bodies of the UCI [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (T. A. Almeida, J. M. Gómez Hidalgo; CC BY 4.0). Inputs made by the synthetic generator are not evidence of performance.
