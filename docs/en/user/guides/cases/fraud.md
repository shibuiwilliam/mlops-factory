<!-- translation-of: docs/user/guides/cases/fraud.md sha256:8ab6e6fd14bf84e1d6636edab2aa5bff20aef4d26b18141e8c518c9205f0d022 -->
> English translation of [docs/user/guides/cases/fraud.md](../../../../user/guides/cases/fraud.md). The Japanese original is canonical; if they differ, the original is right.

# fraud_demo: guide for detecting transactions that need review (setup → run → delete, with Claude Code)

The common prerequisites, the meaning of the commands and the approach to deletion are in the [README](README.md). This document holds the **values and cautions specific to the `fraud_demo` case**. The verification status is in the [table at the end](#9-verification-status) (◎ run this time, ○ earlier run record, △ description of a step not run).

## 0. Key points of this case

| Item | Details |
|---|---|
| Subject | From transactions, choose those worth a human review |
| Data | Self-made **synthetic transactions** (`fraud-transactions-v1-lite`, regenerable; they have customers, terminals, times and delayed labels). This is not performance on real financial fraud |
| Models (names passed to `--model`) | `baseline` (amount rule), `logreg`, `hgb` (HistGradientBoosting, default) |
| Primary metric | Average Precision. Recall within the daily review limit, assumed loss |
| Input → output | One transaction and the customer and terminal histories → `fraud_score`・`threshold`・`review_recommended`・`policy` |
| Claude Code experiment loop | **No** (`case_not_supported`) |
| Results in this environment (M5, `lite`) | Baseline AP 0.059, `hgb` 0.206 — signs of improvement, but `inconclusive` (threshold undecided). Load p95 33.2 ms, 5xx 0 |
| Awaiting human decision | Daily review limit (`review_share` 0.02 is a proposal), cost of a miss (20.0 is a synthetic assumption), evaluation threshold |

## 1. Setup

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=fraud_demo         # ネットワーク不要：生成器で合成データを作る（外部からは取得しない、約 3 MB）
uv run factory data split --case fraud_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=fraud_demo
```

- `fetch` generates the synthetic data and records the seed, the generator version and the distribution terms. It does not bring in upstream code or pickles.
- Storage location after fetching and approximate size (this environment): `.factory/data/raw/fraud-transactions-v1-lite` about 3 MB, `.factory/work/fraud_demo` about 1 MB
- `make smoke` is an end-to-end check on small fixed data; it does not look at model quality.

## 2. Asking Claude Code

Start `claude` in the project and make requests as follows (common cautions are in [README §4](README.md#4-using-claude-code-common)). Below are templates for how to write them; they carry no commands and state the goal, the constraints to keep and what to report in sentences (the commands are in the CLI (auxiliary) of § 3). **Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

**Setup**

> Template: Following this project's working rules, set up the transaction fraud detection case with the small resource setting (lite). Run the diagnosis, the environment setup, the data fetch, the data check and split, the fast check and the small end-to-end check one step at a time, and report whether each step succeeded or failed, with the elapsed time, in a table. Do not write a failure as a success; show the cause. Do not put transaction rows into the conversation; read only the EDA report and the manifest. Ask me before running a step that uses the network.

**From training to evaluation**

> Template: Train the amount-rule baseline and the gradient-boosting (HistGradientBoosting) comparison model for the transaction fraud detection case, freeze each as a candidate, and note its identifier (digest). Report the dev evaluation (the main metric values and the comparison with the baseline). Acceptance evaluation is done by a human, so do not run it. Acceptance is limited to 2 candidates per request, so do not redo it. Inconclusive and keeping the status quo are normal results, so do not change thresholds or contracts to make it pass.

**Checking the results**

> Template: Read the results of training and freezing the transaction fraud detection case, and report whether each step ran to the end, whether the lineage of each frozen candidate can be traced without gaps, and how the dev values of the main metrics (Average Precision and recall within the daily review limit) compare with the baseline. Add that dev values can be optimistic because they may include values chosen by a search. Do not write that it passed or that it may be deployed. If an evaluation report already exists, summarize its verdict and reason codes and do not change the verdict or the thresholds.

**The experiment loop cannot be used.** Running the experiment loop for fraud_demo is refused with `case_not_supported` (exit 64) because there is no comparison on dev yet. The candidate parameters that can be adjusted are `train.hgb.class_weight` and `train.logreg.class_weight` (the only implemented value is `balanced`). To try a change, either a human decides the values in `pipelines/fraud_demo/params.yaml`, or you have Claude Code produce a **proposed change and its reasons** in an interactive session and a human decides whether to adopt it (do not change evaluation criteria or contracts).

## 3. Training, candidate freeze, evaluation

The following commands show, as the CLI (auxiliary), what Claude Code runs for the requests above, excluding acceptance evaluation.

```bash
uv run factory pipeline run --case fraud_demo

uv run factory candidate freeze --case fraud_demo --model baseline \
    --request-id req-fraud-1 --reservation-id res-fraud-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case fraud_demo --model hgb \
    --request-id req-fraud-1 --reservation-id res-fraud-cand       # → CAND
```

`pipeline run` uses a point-in-time-consistent split that keeps customers, terminals and times. A burn-in period (`burn_in_days: 7`) is set.
In M7, XGBoost and LightGBM candidates are also trained (the `tabular` dependency group; OpenMP's libomp is required, a human installs it, and `make doctor` reports whether it is present). **However, the CLI `factory candidate freeze --model xgboost` refuses booster candidates with `provenance_missing`** (because the CLI does not pass the workflow's provenance; this was not wired up in M7). Booster candidates can be frozen as `candidate.v2` only through Python's `freeze_candidate(..., pipeline=pipeline_provenance(root, "fraud_demo"))` (confirmed by tests). Freezing makes it `candidate.v2`, and it carries provenance (the workflow and the stage cache key). Acceptance evaluation has not been run yet (only the dev Average Precision; the threshold is decided by a human). Candidates up to M5 (`hgb` and others) do not change. (For developers: `tests/integration/test_m02_fraud_boosters.py`)

How to read the output (the primary metrics of `fraud_demo` are AP and the recall within the daily review limit):

- Even if `verdict` is `pass`, it is not deployment permission. The main reason for `inconclusive` is `threshold_pending` (the threshold is awaiting a human decision).
- If the comparison candidate **does not beat the baseline, the status quo is kept**. In this environment, `hgb` (AP 0.206) was far above the baseline (0.059), but because the review limit and the loss are awaiting human decisions, the result is `inconclusive`, and no permit has been issued.

**Run by a human (do not ask Claude Code)**: acceptance evaluation is done by a human. You are asked for your own operator token (the role is `model_operator` or `evaluation_owner`). The performer in the record is the id of the authenticated actor, and `--actor` can be omitted (if given, make it match the authenticated id). For details, see [README §4.5](README.md#45-human-operations-and-the-operator-token).

```bash
uv run factory acceptance --case fraud_demo --candidate <基準のdigest> --request-id req-fraud-1 --actor <自分のid>
uv run factory acceptance --case fraud_demo --candidate <候補のdigest> --request-id req-fraud-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. Running

### 4.1 Start one candidate directly and try it (no permit needed)

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py fraud_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 Input and output

Input (1 or more items in `records`, at most 256):

```json
{"records":[{"tx_time":"2026-03-01T10:00:00Z","customer_id":"c-001","terminal_id":"t-001","amount":42.5,
             "customer_history":[],"terminal_history":[]}]}
```

`customer_history`・`terminal_history` are arrays of past transactions (each with `tx_time`・`amount`・`label` (may be null)・`label_observed_at`, at most 5000 items). Labels settled after `tx_time` must not be included in the input (point-in-time consistency).

Example response (for the **synthetic input** above; it is not evidence of quality):

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"fraud_score":0.9199,"threshold":0.8570,"review_recommended":true,"policy":"score_gte_threshold"}]}
```

Even with a synthetic input whose history is empty, the result was `review_recommended: true`. This is one example of behaviour caused by the input not being realistic; it is not a fraud verdict.

### 4.3 Explanation (for diagnosis)

```bash
uv run --frozen python -c "import json,sys; print(json.dumps(json.load(sys.stdin)['records'][0]))" \
    < /tmp/req.json > /tmp/record.json
uv run factory explain local --candidate <CAND> --input /tmp/record.json     # 保存しない。呼び出し側にだけ返す
curl -s -X POST http://127.0.0.1:8101/v1/explain -H 'content-type: application/json' -d @/tmp/req.json
```

An explanation is a diagnosis; it is not grounds for causation, pass/fail, or actions against individuals.

### 4.4 Deployment (human approval required)

```bash
make demo CASE=fraud_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

The procedure for issuing a permit and for `release deploy` is in [README §5 ⑤⑥](README.md#5-common-steps-what-the-commands-in-each-guide-mean). Because the review limit and the loss assumption are undecided, this environment is not in a state where a permit can be issued.

## 5. Cautions during operation

- Labels (whether a transaction is fraud) arrive **late**. Look at quality only with matured labels (`factory feedback cohorts --case fraud_demo`, `factory feedback snapshot --case fraud_demo`).
- Human review centres on `high_risk` transactions. Make requests so as not to exceed the daily review limit.
- Customer and terminal identifiers and histories can be personal information in real operation. This repository handles only synthetic data.

## 6. Stopping

- `make demo` / `factory serve`: Ctrl-C in that terminal.
- The whole factory: `make stop`. After that, a human clears the kill switch with `uv run factory resume --reason "<理由>"` (an operator token is required).
- After an abnormal termination: `uv run factory reconcile`.

## 7. Deletion

**Done by a human on their own terminal (do not ask Claude Code).** Stop the services first and check the sizes with `du -sh`. The common stage table and what must not be deleted are in [README §6](README.md#6-deletion-common).

| Stage | What is deleted (`fraud_demo`) | Command | How to restore |
|---|---|---|---|
| 1 | (Not applicable) | This case cannot use the experiment loop, so there is no workspace | — |
| 2 | Expired records | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | Cannot be restored |
| 3 | Training results `.factory/work/fraud_demo/` | `rm -rf .factory/work/fraud_demo` | Regenerated by `pipeline run` |
| 4 | `.factory/data/raw/fraud-transactions-v1-lite` (about 3 MB, regenerable) | `rm -rf .factory/data/raw/fraud-transactions-v1-lite` | `make fetch CASE=fraud_demo` |
| 5 | All of `.factory/` | `rm -rf .factory` | **Cannot be restored (the evidence is lost too)** |

The synthetic data is regenerated from the same seed and generator version. Do not delete the split manifest.

After deleting, do the checks in README §6.3 (`fetch --offline`, `lifecycle audit`, `make doctor`).

## 8. Pitfalls of this case

- Even if it can learn artificial rules, **do not call that performance on real financial fraud.**
- If you include labels in the history, include only those whose `label_observed_at` is at or before the time of the prediction. Including future labels invalidates the evaluation.
- The loss assumption (the cost per missed case) is a synthetic assumption. Do not make cost-optimal decisions with this value.

## 9. Verification status

| Step | Status | Evidence and notes |
|---|---|---|
| `make check` | ◎ | Exit 0 (content at the time of the check: ruff・mypy・schema・fast tests. Type checking was later replaced by ty, and this step with ty is unverified) |
| `fetch` / `smoke` | ○ | The fetched data exists in `.factory/data`; `smoke` is included in the full regression T05 |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | M5 run records (the DVC era). Not re-run this time. In M7, `pipeline run` switched to Temporal (on the fixtures of the six cases, the outputs matched the DVC records; J04). Not re-run on this case's real data (for developers: [ADR-0065](../../../../dev/adr/0065-m5-results.md)) |
| `serve` → `/readyz`・`/v1/predict`・`/v1/explain` | ◎ | All three returned 200 with the synthetic input from `scripts/user/case_sample_request.py` |
| `explain local` | △ | ◎ with `/v1/explain` (HTTP). `explain local` is ◎ only for `nlp_demo` |
| Experiment loop (Claude) | ◎ | `experiment run fraud_demo` was refused with `case_not_supported` (exit 64) |
| `make demo` (no permit) | ○ | Record of it stopping at `waiting_human` (exit 75) |
| Issuing a permit・`release deploy`・`rollback` | △ | **Not a single permit has been issued.** The procedure is described from `--help` and the runbooks |
| Deletion (stages 1–6) | △ | Not run. Only `lifecycle audit` is ◎ (none remaining, exit 0) |
