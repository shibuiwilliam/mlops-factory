<!-- translation-of: docs/user/guides/getting-started.md sha256:05756d69348fa226b1ae6ca26464336ae21016af6be9bd40a89caa8da85c3c17 -->
> English translation of [docs/user/guides/getting-started.md](../../../user/guides/getting-started.md). The Japanese original is canonical; if they differ, the original is right.

# Getting started (introduction)

These are the steps for people using MLOps Factory for the first time. On a Mac, you run one of the 6 cases through "diagnose → build → check → train → freeze a candidate → try it → stop", and confirm what each stage produces.

**The main entry point is Claude Code.** Start `claude` at the project root and make requests in natural language (the request templates are at the start of [chapter 4](#4-the-first-30-minutes)). The `make` and `uv run factory …` steps in this document are the **auxiliary entry point**. They are the same tools Claude Code runs behind the scenes, and they are also what people who do not use Claude Code, and automation, use directly.

- **Intended for**: people who want to try machine learning work (data, training, evaluation, approval, deployment) while keeping records. Working with Claude Code is the main way to use it.
- **Not intended for**: application to production work. People developing MLOps Factory itself should read [DEVELOPMENT.md](../../DEVELOPMENT.md) (for developers).

What to read next: [Running the samples](samples.md). Detailed per-case steps are in the [per-case guides](cases/README.md).

The marks on each step mean the following (◎ run, ○ recorded, △ described). The definitions are in [the README's verification status marks](../../../../README.en.md#verification-marks). ○ means it was run in the hands-on verification record (a fixture project, with a configuration that does not use the network). △ means unverified, and the reason is given (for developers: [hands-on verification record](../../../dev/report/m7-usage-check.md)).

## How to work through this document

Go through the steps in order from 1 to 11. Only steps 2 and 5 need the network. Figure 1 is the flow of the steps; figure 2 is the relationship between you, Claude Code, the CLI and the control ledger.

```mermaid
flowchart TB
    S1["1 診断（ネットワーク不要）"]
    S2["2 環境の構築（ネットワークが要る）"]
    S3["3 高速検査（開発者が使う。利用者は省略できる）"]
    S4["4 小さな縦断確認（合成の小さな fixture）"]
    S5["5 1 ケースのデータ取得（ネットワークが要る）"]
    S6["6 学習"]
    S7["7 候補の固定"]
    S8["8 候補の検査と由来"]
    S9["9 1 候補を起動（端末を 2 つ使う）"]
    S10["10 予測を送る（端末 B）"]
    S11["11 停止"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9 --> S10 --> S11
```

Figure 1 is the order of the steps. Only 2 and 5 use the network. Step 3 is a check used by MLOps Factory developers; users can skip it.

Figure 2 is the relationship between you, Claude Code, the CLI and the control ledger. Acceptance evaluation and issuing a permit are done in your own terminal; you do not ask Claude Code to do them.

```mermaid
sequenceDiagram
    participant U as あなた
    participant CC as Claude Code（主な入口）
    participant CLI as factory CLI（補助）
    participant LG as 台帳と .factory
    U->>CC: 型の依頼を自然文で出す
    CC->>CLI: 診断・検査・学習・候補の固定を実行
    CLI->>LG: 状態と証拠を記録
    CLI-->>CC: 終了コードと要約
    CC-->>U: 終了コードと要約を報告
    Note over U,LG: あなたの端末で行う（Claude Code には頼まない）
    U->>CLI: 受入評価（人の操作者 token で認証）
    U->>CLI: permit の発行（操作者の token を隠し入力）
    CLI->>LG: permit と監査の記録
```

## Available agents and tiers

The work that the factory starts and delegates is divided into tiers (T0 dialogue, T1 proposal, T2 bounded loop, T3 parallel), and which tier can be delegated is decided by the agent's capabilities (structured answers, usage reporting, guard, OS boundary, and so on). If they are insufficient, it refuses and gives the reason ([design 20](../../design/20-agent-interfaces.md)).

| agent | Tiers that can be delegated | Guide |
|---|---|---|
| Claude Code | T0–T3 (the main entry point. T1 proposals are made by the current proposer and are outside the adapter's capability check (a run without tools). The T2 and T3 checks pass inside the OS boundary) | This document |
| OpenAI Codex | T0 only (advice. The guard's behaviour is unverified) | [codex.md](agents/codex.md) |
| OpenCode | T0 only (advice. Not a sandbox. Not installed in this factory) | [opencode.md](agents/opencode.md) |

What cannot be done: Codex and OpenCode cannot be delegated proposals (T1), bounded loops (T2) or parallel work (T3). Until a human decides the version and confirms by running it that the guard works, and records that, the factory refuses those, giving the missing capabilities as the reason. When you use Codex or OpenCode in dialogue, `AGENTS.md` is the contract, and nothing stops writes to protected paths (advice only).

## 0. Things to know first

- **This is a system for verification.** It is not used for production banking transactions, equipment control, medical decisions, or actions against individuals.
- The data it handles is public data or synthetic data it creates. "It worked" here is confirmation that the mechanism ran to the end, not proof that it is effective in real work.
- Accuracy not improving, `inconclusive` (cannot be decided), and keeping the status quo are all **normal results**.
- **Deployment permission (the permit) is issued by a human.** Claude Code cannot do it on your behalf, and its self-approval is refused.
- Issuing and revoking permits, `permit actor-add`, releasing the kill switch (`factory resume`), acceptance evaluation as a human (including `make acceptance`), and `permit serve` (the review screen on :8200) are done by a human. You do not ask Claude Code to do them. These CLI operations are authenticated with a human operator token (registering the first actor only checks for an interactive terminal).
- Do not paste raw SMS, images, customer history or evaluation labels into the chat or prompts.
- Do not enter tokens into a Claude Code session. Pass the operator token through hidden input in your own terminal ([the README's human approval and the operator token](../../../../README.en.md#human-approval-and-the-operator-token)).

### Terms

| Term | Meaning |
|---|---|
| project root | The MLOps Factory directory. Determined by the environment variable `FACTORY_PROJECT_ROOT`, or by a `pyproject.toml` containing `[tool.mlops-factory] root = true`. If you work at the repository root, it is normally found automatically |
| case | The ID of one of the 6 cases (anomaly_demo, fraud_demo, forecast_demo, recommendation_demo, vision_demo, nlp_demo). The old names (such as `anomaly`) are refused as input ([per-case guides](cases/README.md)) |
| profile | The resource class (`lite`, `standard`, `extended`). If unsure, `lite`. [The README's operating environment](../../../../README.en.md#operating-environment) |
| candidate | A trained and frozen model. Identified by a `sha256:…` digest; cannot be changed after freezing |
| acceptance evaluation (acceptance) | An evaluation of a frozen candidate in which the evaluator recalculates from saved predictions. Passing is not deployment permission |
| permit | A record that a human allowed a candidate to be deployed. Issued with an operator token |
| release | A deployed candidate (deployed by `make demo` or `release deploy`) |
| control ledger (ledger) | `.factory/control.sqlite`. The source of truth for budget, approval, state and audit. Created by `make setup` |
| kill switch | A marker for stopping execution. Set with `make stop` or `factory stop`, released with `factory resume --reason "…"` (run by a human; needs an operator token) |

## 1. What you need

| Item | Required? | How to install and check |
|---|---|---|
| uv | Required | Install following the official instructions (<https://docs.astral.sh/uv/>). `uv --version`. uv provides Python 3.12 |
| git | Recommended | `git --version` |
| Temporal (the `temporal` command) | Required for training (`pipeline run`) | Installed by a human. Example: `brew install temporal`. `temporal --version` (the version checked was 1.6.1). If it is not found, `make doctor` prints `[WARN] temporal`. Factory does not install it |
| libomp | Optional. Needed for XGBoost and LightGBM (training for fraud_demo and `forecast_demo`) | Install with Homebrew (`brew install libomp`). Check on the `libomp` line of `make doctor` |
| Node 22.13 or later and below 25 | Optional. Used only to build and check the management console | Installed by a human. `node -v`. The error message says "^22.13 or ^24", but avoid 23.x |
| Claude Code (`claude`) | Main entry point | Installed by the user. `claude --version`. Used for interactive sessions and the experiment loop. `make doctor` shows whether the Claude CLI is present as `claude_cli` |

The first diagnosis (step 1) tells you what is missing.

## 2. Where the network is needed

| Step | Network | Reason |
|---|---|---|
| `make setup` | Needed | Installs dependencies from PyPI exactly as in `uv.lock` |
| `make fetch CASE=<case>` | Needed (fraud_demo is expected not to need it because it creates synthetic data locally; unverified) | Fetches public data and pinned models and checks their SHA-256 |
| `make console-setup`・`npx playwright install chromium` | Needed (only when using the management console) | npm dependencies, and Chromium for browser checks |
| Diagnosis, checks, smoke, training, freezing candidates, inference, stopping | Not needed | The hands-on verification in the record was done with a configuration that does not use the network (`FACTORY_NO_NETWORK=1`) |

Note: `make doctor` starts with `uv run --python 3.12`. On a new Mac that does not have Python 3.12, uv fetches Python, so the network may be needed (unverified).

## 3. Resource guidelines (Mac, profile `lite`)

- **Memory**: 8 GiB or more. One training at a time, and at most 2 models running (Blue and Green).
- **The target for the RSS (resident memory) of Factory's processes** is 2 GiB. We measured 4 processes — the Temporal server, the pipeline worker, the console and the inference worker — and the sum of their peaks was **883 MiB** (43% of the target). This was measured at **fixture scale** (a small synthetic project), not on real data. MLflow, the router and the supervisor were not measured, so whether the whole is within the target is not known.
- **The storage limit for `.factory`** is 3 GiB. You can check its size with `du -sh .factory`.
- **The size of the fetched data** ranges, depending on the case, from about 1 MB (`anomaly_demo`) to about 45 MB (`recommendation_demo`). nlp_demo and `vision_demo` add about 10–90 MB for an embedding model or backbone ([per-case guides](cases/README.md)).
- The time estimates are values on a heavily loaded Mac (load average about 22, 18 CPUs). Read them as upper bounds.

## 4. The first 30 minutes

First, put the repository on your machine and move to its root (where `pyproject.toml` is). If you run `make doctor` outside the repository, it stops with exit code 3.

```bash
git clone https://github.com/shibuiwilliam/mlops-factory.git
cd mlops-factory    # リポジトリのルート
```

Excluding steps 2 and 5, which use the network, and **training on real data** (when step 6 is done on real data after `make fetch`; unmeasured), steps 1 to 11 took about 3–4 minutes on the measured Mac (under heavy load). All of these measurements were done on a fixture project (a small synthetic end-to-end run).

### Asking Claude Code (main entry point)

**First, try building a model from a sample table with quick modeling (optional. Separate from the 6-case steps. Steps 1–2 below, diagnosis and environment setup, must be done)**

Quick modeling does everything from understanding the data, splitting, features, baselines, search, evaluation and recording to the report automatically, given only a CSV and the name of the target column. The sample run took about 16 seconds. The result is a description from **the dev evaluation only**, and it is not connected to acceptance evaluation, permits or deployment ([the quick guide](quick-modeling.md)).

1. Prepare the sample CSV (synthetic data. 2,000 rows, 5 columns. No network needed). How to create it is in "Doing quick modeling directly with the CLI (auxiliary)" below.

2. Ask Claude Code.

   **Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

   > Template: Take the churned column of /tmp/quick-sample/churn.csv as the target variable and run a quick validation of tabular data (quick modeling). Report whether the run succeeded to the end, the verdicts against the do-nothing baseline and a simple linear model, and the test value, which is used only once at the end. Do not put data rows or column values into the conversation.
   > Template: For the quick modeling run you just did, report whether it succeeded or failed to the end and the exit code, then read its summary and report the primary metric, the verdict and the location of the report. Add that the conclusion is a description within the dev range of this sample.

3. The result comes back as a report of what you asked for. How to read the output, and the expected output, are in "Doing quick modeling directly with the CLI (auxiliary)" below.

Next, the templates for asking Claude Code about the 6 cases are as follows, by stage. A template states the goal, the constraints to keep and what to report in sentences, and carries no commands or options. Claude Code runs the CLI of the steps below behind the scenes. You can call a case by a natural name (for example, equipment anomaly detection); Claude Code turns it into the ID (such as `anomaly_demo`) and runs it.

**Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

- **Preparation (steps 1–2)**
  > Template: Run the diagnosis of this project and, if there are failing lines, propose how to deal with them. Setting up the environment uses the network, so ask me before running it.
  > Template: From the diagnosis output, report only the lines for the workflow engine (Temporal) and memory.
  > Template: Before setting up the environment, list the steps that use the network.
- **Confirmation (steps 3–4)**
  > Template: Run the fast check and the small end-to-end check one at a time, and report only whether each succeeded or failed and the summary (the number of models).
  > Template: If the fast check fails, report the first stage that failed and the cause. Do not write it as a success.
  > Template: Add to the summary of the small end-to-end check that the data is synthetic and that accuracy is not looked at.
- **Fetching and training (steps 5–6)**
  > Template: Fetch the equipment anomaly detection data and report the result of the integrity check (SHA-256). Then train the equipment anomaly detection case and report whether it ran to the end, and which steps ran and which were reused.
  > Template: Report the place where the record of the fetch (manifest) is kept.
  > Template: Run the training again and report whether no step ran and every step was reused.
- **Candidates and startup (steps 7–10)**
  > Template: Freeze the equipment anomaly detection baseline model as a candidate and note its identifier (digest). Starting that candidate keeps running, so I will do that in a separate terminal; you only check, after it starts, the response (that it is ready and the shape of the prediction response).
  > Template: Check that the origin of the frozen candidate can be traced without gaps, and report the result.
  > Template: If the candidate is not ready within 3 seconds of starting, report whether the communication port it tried to use is already in use.
- **Stopping (step 11)**
  > Template: After I stop the candidate I started in a separate terminal, check that the port it used is free and report it.
  > Template: Check that the workflow engine (Temporal) started for training has stopped, and report it.

### Doing quick modeling directly with the CLI (auxiliary)

These are the same tools that Claude Code runs behind the scenes. People who do not use Claude Code can run them as is.

1. Create the sample CSV (put it outside `.factory`).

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

2. Run quick modeling and read the summary of the result.

   ```bash
   uv run factory quick run --data /tmp/quick-sample/churn.csv --target churned --trials 10 --minutes 2
   uv run factory quick show <run id>
   ```

3. Read the output. One line of JSON and exit code 0 are returned. With this sample, `"state": "succeeded"`, `"task": "binary"`, `"primary_metric": "average_precision"`, all 10 steps were `done`, and `verdict_vs_dummy` and `verdict_vs_linear` were `better`. `dummy_value` is about 0.63, and the final model's test value is about 0.92 (values may change with the seed and version). `<run id>` is the `run_id` in the output. Read the report from the "結論" (conclusion) section of `.factory/reports/quick/<run id>/report.md`. ○ (an excerpt of the output of one run by the author on this Mac on 2026-11-29. Not a record of a run by the repository's tests. Runs on real data and Claude Code's response are unverified).

The verdict `better` is **a dev description for this sample**, not a verdict that it passes or that it may be deployed. When you try it on your own table, change `--data` and `--target` (do not put values of data rows or columns into the conversation).

### Doing it directly with the CLI (auxiliary)

Each step below is the same CLI that Claude Code runs behind the scenes. People who do not use Claude Code can run it as is.

### Step 1: Diagnosis

```bash
make doctor PROFILE=lite
```

- **Time**: about 4 seconds. No network needed. ○
- **Expected output**: lines like the following, and exit code 0 (an excerpt from a real machine. Lines from 2 runs are shown together. Under heavy load, `host_load` becomes `[WARN]`).

  ```text
  [ok  ] platform         Apple Silicon arm64, macOS 27.0.1
  [ok  ] memory           RAM 128.0 GiB / liteは8 GiB以上が必要
  [ok  ] temporal         temporal version 1.6.1 (Server 1.30.1, UI 2.45.3)
  [info] device           MPS利用可（任意の別実験のみ）
  [WARN] host_load        load average 22.1 > CPU 18
  ```

- `[ok  ]` means no problem, `[info]` is information, and `[WARN]` is a warning. Even with warnings, the exit code stays 0. If `[FAIL]` appears, deal with that line first (the exit code is 2).

### Step 2: Environment setup (network)

```bash
make setup PROFILE=lite
```

- **Time**: unmeasured (depends on the network and the speed of PyPI). △ Because it needs the network, it was not run in the hands-on verification.
- **Expected output**: `uv sync --frozen` (installing dependencies exactly as in `uv.lock`) followed by the recording of the environment. The control ledger (`.factory/control.sqlite`) is also created at this point. The detailed shape of the output is unverified.

### Step 3: Fast check

```bash
make check
```

- **Time**: about 164 seconds (measured on the heavily loaded Mac above). ○ No network needed.
- **Expected output**: it goes through formatting, lint, type checking, schema checks and the fast tests in that order, and the exit code is 0.
- If the management console's dependencies (`make console-setup`, uses the network) are not installed, the tests that need them fail. Developers should run it first.
- This is a check used by MLOps Factory developers. Users can skip it. `make console-check` and `make console-e2e`, also used by developers, are likewise not required for users.

### Step 4: Small end-to-end check

```bash
make smoke CASE=anomaly_demo PROFILE=lite
```

- **Time**: about 16 seconds. ○
- **Expected output**: a JSON summary. `models` shows `baseline` and `iforest`, 2 candidate digests, the number of predictions, and so on. It builds a small synthetic fixture in a temporary folder and runs on it, so it does not use `.factory`. Because it is synthetic data, accuracy is not looked at ([samples](samples.md)).

### Step 5: Fetching the data for one case (network)

```bash
make fetch CASE=anomaly_demo
uv run factory data split --case anomaly_demo   # offline：生データを検査して分割し、manifest を書く（手順 6 に必要）
```

- **Time**: unmeasured (the fetched data is about 1 MB). △ Because it needs the network, it was not run in the hands-on verification.
- **Expected behaviour**: it fetches the public data and checks its SHA-256. The results are kept in the following places.
  - `assets/assets.lock.json`: the source and the pinned SHA-256 values (the pinned version of the asset ledger).
  - `.factory/data/manifests/`: the manifests of the fetched data.
  - `assets/assets.yaml` is the list of URLs and hosts allowed to be fetched (the allow-list). URLs not in it are not fetched.
  
  The detailed shape of the output is unverified.
- **Note**: if you run `uv run factory fetch` without arguments, it goes to fetch all 6 cases with the default `--case all`. At first, limit it to one case with `make fetch CASE=<case>`.

### Step 6: Training

```bash
uv run factory pipeline run --case anomaly_demo
```

- **Time**: the first run on the fixture took about 13 seconds (○). The second time, stages that did not change are cache hits, and it takes about 3–4 seconds. The time on real data is unmeasured (△).
- **Expected output**: JSON. You see `"state": "succeeded"` and `"ran": ["validate", "split", "features", "train", "predict_dev"]`. The second time, `ran` is empty and the stages are listed in `cache_hits`. The same content is also kept in `.factory/work/anomaly_demo/pipeline-run.json`.
- The Temporal dev server and worker are started for this run and stopped when it ends. You do not need to keep them running manually.
- `--case all` cannot be used (exit code 1). Run one case at a time.

### Step 7: Freezing a candidate

```bash
uv run factory candidate freeze --case anomaly_demo --model baseline \
    --request-id req-anomaly-1 --reservation-id res-anomaly-base
```

- **Time**: about 4 seconds. ○
- **Expected output**: `candidate: sha256:…` and `created: true`. This `sha256:…` is the candidate's digest. Keep a note of it.
- The guide states that freezing the same content again gives the same digest and `created: false` (described. Re-freezing was not confirmed on a real machine).
- `--request-id` and `--reservation-id` are unique strings you choose yourself. This command does not check whether they exist in the control ledger.
- Freeze the candidate for comparison the same way (example: `--model iforest --reservation-id res-anomaly-cand`). Acceptance evaluation needs both the baseline and the comparison candidate.

### Step 8: Checking the candidate and its lineage

```bash
uv run factory candidate verify <digest> --data
uv run factory lineage trace <digest>
```

- **Time**: the check takes about 2 seconds, and showing the lineage less than 1 second. ○
- **Expected output**: `verify` gives `ok: true`. With `--data` it also checks the lineage of the data, but the acceptance data (holdout) is not read and becomes `skipped`. `lineage trace` outputs the path from the candidate through the pipeline run to the data; if `complete: true`, the path is unbroken.

### Step 9: Starting one candidate (uses 2 terminals)

Start it in terminal A.

```bash
uv run factory serve --candidate <digest> --port 8101
```

In terminal B, check that it has started.

```bash
curl -s http://127.0.0.1:8101/readyz
```

- **Time**: within 3 seconds until startup. ○
- **Expected output**: `/readyz` returns `{"status":"ready",...}`.
- `serve` does not use a permit. You can try one candidate without human approval, but this is not deployment. It listens on `127.0.0.1` (this Mac only).
- If the port is in use, it does not start and stops with exit code 75. Change `--port` ([common errors](#6-common-errors)).

### Step 10: Sending predictions (terminal B)

```bash
uv run --frozen python scripts/user/case_sample_request.py anomaly_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

- **Time**: the response takes 0.02 seconds. ○
- **Expected output**: HTTP 200 and `{"candidate": "sha256:…", "predictions": [{"anomaly_score": …, "threshold": …, "review_recommended": …}]}`.
- The input is synthetic values. The numbers in the response are not evidence of the model's quality.
- Inference records to the control ledger before responding. If it cannot record, the response is 503.

### Step 11: Stopping

Press Ctrl-C in terminal A.

- **Expected output**: after `Application shutdown complete` is shown, the port becomes free (the `curl` in terminal B fails). ○
- The Temporal started automatically for training has stopped when `pipeline run` ends. To check, use `uv run factory temporal status` (in the record it was run without `--text`; `--text` was checked with `--help`). ○
- For how to stop when you used `make demo`, see [stopping and cleaning up](#8-stopping-and-cleaning-up).

## 5. The scope of acceptance evaluation and deployment permission

The steps so far go as far as trying a candidate. Acceptance evaluation (`make acceptance`) and deployment permission (the permit) only have meaning when the following conditions are met. For details, read [the README's about acceptance evaluation](../../../../README.en.md#about-acceptance-evaluation-read-first).

- M5 candidates are pinned to the code. Because the code was changed in M7, with the current code acceptance is refused with `candidate_code_changed`. A new acceptance needs the candidates to be frozen again (a human decides). Also, because the version of the evaluator was raised in M17, for a holdout pinned to an evaluator of the earlier version, acceptance is refused with `evaluator_changed`. Re-pinning the holdout to the current evaluator is done by a human (evaluation_owner) ([acceptance walkthrough](../runbooks/acceptance-walkthrough.md)).
- The evaluation thresholds are confirmed by a human. If they are not confirmed, it cannot be decided, with `threshold_pending`.
- Acceptance is once per candidate. Up to 2 candidates per request, and up to 10 candidates cumulatively for the same holdout.
- Acceptance is run by a human. It authenticates with a human operator token (`model_operator` or `evaluation_owner`), and the id of the authenticated person is kept in the record.
- Issuing a permit needs an operator token. Pass the token through hidden input in an interactive terminal, and do not handle it in a Claude Code session or inside a command with the token written in it ([human approval and the operator token](../../../../README.en.md#human-approval-and-the-operator-token) in the README).
- In the M7 record, neither acceptance evaluation nor permit issuance was run (△).

## 6. Common errors

Most of the messages are ones that actually appeared in the M7 hands-on verification. However, the rows for exit codes 70, 73 and 74, the console rows for 4 and 6, and the `permit issue` token row were written from the code's definitions and were not produced on a real machine (the messages are excerpts).

| Message shown (excerpt) | Exit code | Meaning and what to do |
|---|---|---|
| `/bin/bash: uv: command not found` (`make doctor`) | 2 | uv is not installed. Install uv, then run `make doctor` again |
| `make doctor` stops outside the repository | 3 | The project root is not found. Run it at the repository root |
| `temporal: [temporal_missing] no temporal binary on PATH` | 1 | There is no Temporal CLI. A human installs it (example: `brew install temporal`). Factory does not install it |
| `temporal: [port_in_use] gRPC port 127.0.0.1:8105 is already in use` | 1 | Another process is using it. It stops without touching the other process. Change `--port` and `--ui-port`, or stop the user of the port. Temporal's defaults 7233 and 8233 are often used by Docker and others, so Factory uses 17233 and 17234 |
| `serving: refused to start: port 8105 on 127.0.0.1 is already in use` | 75 | The `serve` port is in use. Change `--port`. Exit code 75 is the same value as `waiting_human`, so tell them apart by the message |
| `serving: ... warm-up` fails | 70 | The candidate's warm-up did not complete. Check the candidate and the control ledger, and start `serve` again |
| `serving: ... record store` cannot be opened | 74 | The prediction record store (`.factory/control.sqlite`) cannot be opened. Predictions would not be recorded, so it does not respond. Check the control ledger ([control-ledger](../runbooks/control-ledger.md)) |
| `console refused: reason=subject_unknown` (or `subject_not_human`) | 4 | The actor given with `--as` is not registered, or points to an agent or service actor. Register a human actor (`uv run factory permit actor-add --actor-id <id> --role <role>`, in an interactive terminal) and give that id with `--as`. If there are simply no actors at all, the console starts read-only (operations are disabled, and the reason is shown) |
| `console refused: reason=ledger_missing` | 4 | There is no control ledger. Run `make setup` |
| `console refused: reason=port_busy: 127.0.0.1:8300 is already in use` | 5 | The management console's port is in use. Start it with `--port 8310` or similar |
| `console refused: reason=bind_failed` | 6 | It cannot bind for a reason other than the port being in use. Check the address and port |
| `pipeline request invalid: PipelineSpecError: .factory/data/manifests/model-all-minilm-l6-v2.manifest.json does not exist` (the `nlp_demo` example) | 1 | The data has not been fetched. Run `make fetch CASE=<case>`. The manifest's name differs per case. When there is no split manifest, run `uv run factory data split --case <case>` |
| `pipeline request invalid: PipelineSpecError: case 'all' has no default params` | 1 | `pipeline run` takes only one case at a time. Specify the case name |
| `factory smoke --case all` shows `not implemented yet` | 69 | `smoke` is one case at a time. `all` is not implemented |
| `make smoke CASE=foo` (a misspelling) | 2 (make), 69 (factory) | Fix the spelling. The message says "not implemented", but it is actually an unknown case name |
| `serving: refused to start: 'anomaly-latest' is not a candidate digest` | 65 | Only a digest starting with `sha256:` can be passed to `serve`. Aliases and paths cannot be used. Use the digest from the output of `candidate freeze` |
| `candidate freeze --model xgboost` is refused with `provenance_missing` | 1 | XGBoost and LightGBM candidates cannot be frozen with this CLI (by design). `hgb` of `fraud_demo` can be frozen (confirmed in the record) |
| `make demo` shows `waiting_human: no servable release for anomaly_demo` | 75 (when stopped) | By design. There is no permit (human approval), so it does not deploy; it shows the review page and waits. Stop it with Ctrl-C |
| `make demo` stops with exit 73 | 73 | Another startup is running, or the `make demo` port is in use. Nothing was changed. Check the other process, then run it again |
| `make demo` stops with exit 77 | 77 | The kill switch is active. Check the cause, and a human releases it with `uv run factory resume --reason "<理由>"` (needs an operator token) |
| `release deploy` shows `the first release is served by the supervisor` | 64 | The first release is done with `make demo`. `release deploy` is used from the second time on |
| `POST /v1/jobs` gives `401 unauthorized` | 401 | Asynchronous jobs need a Bearer actor token (created by a human with `permit actor-add`) |
| `http://127.0.0.1:8300/` gives `{"error":"not_found"}` (no screen appears) | HTTP 404 | The console's screens (`console/dist`) have not been built. Build them with `make console-build`. The console has no login. See [the management console guide](console.md) |
| "Read-only" appears at the top of the screen and the operation buttons are disabled | — | It was started without the acting subject being decided (there is no human actor, or there are several). Register a human actor with `uv run factory permit actor-add --actor-id <id> --role <role>` and start it again with `uv run factory console serve --as <id>` ([2.1 of the guide](console.md#21-the-operating-subject-decided-at-start)) |
| `permit actor-add` shows `needs an interactive terminal` | 64 | Tokens can only be created in an interactive terminal. Run it in your own terminal |
| `permit issue` shows `set FACTORY_OPERATOR_TOKEN or run in a terminal` | 64 | Run it in a terminal where you can enter the operator token. The token is entered through hidden input |
| `tune report --reproduce` gives `not_reproducible` | 2 | There is not a single completed search trial (including when all of them failed). It is not treated as success |
| `tune run fraud_demo` gives `case_not_supported` | 64 | Search is only for `anomaly_demo` and `forecast_demo` |
| Exit code 77 (`stopped`) | 77 | The kill switch is active (at `make demo` startup). Check the cause, and a human releases it with `uv run factory resume --reason "<理由>"` (needs an operator token). A stop of the experiment or search loop by the kill switch is 75 |

## 7. What is kept where

This shows the contents of `.factory/`, divided into what you do not delete (evidence) and what can be rebuilt (derived artifacts). `assets/assets.lock.json` is outside `.factory/` (the repository's asset ledger), so it is not in the figure. This figure is a classification; there is no order or flow between the items. The details of the locations are in the table below.

```mermaid
flowchart LR
    subgraph KEEP["消さない（証拠）"]
        CTL["control.sqlite（台帳。予算・承認・監査）"]
        OBJ["objects の sha256（固定した候補と評価報告）"]
        MLF["mlflow と temporal（実験の記録と履歴）"]
    end
    subgraph REBUILD["作り直せる（派生物）"]
        WRK["work の各ケース（学習の作業場所）"]
        DAT["data の raw と manifests（make fetch で取り直す）"]
        REP["reports（dashboard などの出力）"]
    end
```

| Location | Contents | Note |
|---|---|---|
| `.factory/` | All runtime state (the default location) | Not put into Git |
| `.factory/control.sqlite` | The control ledger (budget, approvals, events, audit) | Evidence, so do not delete it |
| `.factory/data/raw/<asset>` | The fetched public data | Can be fetched again with `make fetch` |
| `.factory/data/manifests/` | Manifests of the fetched data | Can be rebuilt with `make fetch` |
| `.factory/work/<case>/` | The training work area. `pipeline-run.json` (the record of the training run) is also here | If deleted, it is rebuilt by the next `pipeline run` |
| `.factory/objects/sha256/` | Frozen candidates and evaluation reports (identified by content) | Evidence, so do not delete them |
| `.factory/reports/` | Output of `dashboard build` and others | Example: `.factory/reports/dashboard/` |
| `.factory/temporal/`, `.factory/mlflow/` | Temporal's history DB, MLflow's experiment records | Evidence, so do not delete them |
| `assets/assets.lock.json` | The source and the pinned SHA-256 values | The repository's asset ledger. Change it only as a result of `make fetch` |
| The output location of `report cards` | Model Card and Data Card | The default `docs/dev/report/cards` is a location for developers. Specify the location with `--out` |

Check the size with `du -sh .factory`. What may and may not be deleted is in [the deletion section of the per-case guides](cases/README.md#6-deletion-common).

## 8. Stopping and cleaning up

| Situation | Operation | Cleanup |
|---|---|---|
| Trying `serve` | Ctrl-C in that terminal | None |
| Running `make demo` | Ctrl-C, or `make stop` | `make stop` sets the kill switch. A human releases it with `uv run factory resume --reason "<理由>"` (needs an operator token) |
| You started a resident Temporal with `temporal start` or `temporal worker --detach` | `uv run factory temporal worker --stop` followed by `uv run factory temporal stop` | `factory stop` (`make stop`) does not stop the resident Temporal |
| It crashed partway, or you restarted | `uv run factory reconcile` | Tidies up the control ledger. Training is not redone automatically |

## 9. What to read next

- [Running the samples](samples.md): small checks of the 6 cases, `make demo`, how to read the results, a complete example.
- [Per-case guides](cases/README.md): building, training and running per case. There are also templates for requests to Claude Code.
- [Advanced](advanced.md): search, the experiment loop, batch inference, asynchronous inference, the management console.
- [Quick verification of tabular data (quick)](quick-modeling.md): quickly see, as a dev evaluation, how far the target looks predictable on a CSV you have. A sandbox separate from the 6 cases.
- [Management console](console.md): in addition to viewing state, read quick runs, MLflow records, evaluation reports, data and records, the inference breakdown and the execution timeline in the browser (these are read-only).
- [Operations runbook](../runbooks/operations.md): approval, switching deployments and rollback, stopping and recovery.
