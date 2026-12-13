<!-- translation-of: docs/user/guides/cases/anomaly.md sha256:485ed4019781f508b0eb1dd6567b4f59f9ed700b587e9c8ae4232d37159d1474 -->
> English translation of [docs/user/guides/cases/anomaly.md](../../../../user/guides/cases/anomaly.md). The Japanese original is canonical; if they differ, the original is right.

# anomaly_demo: guide for extracting anomaly candidates from equipment (setup → run → delete, with Claude Code)

The common prerequisites, the meaning of the commands and the approach to deletion are in the [README](README.md). This document holds the **values and cautions specific to the `anomaly_demo` case**. The verification status is in the [table at the end](#9-verification-status) (◎ run this time, ○ earlier run record, △ description of a step not run).

## 0. Key points of this case

| Item | Details |
|---|---|
| Subject | Choose anomaly candidates to send for inspection from equipment measurements |
| Data | UCI AI4I 2020 (artificial data, 10,000 rows, CC BY 4.0). The failure-type columns and the target are excluded from the input |
| Models (names passed to `--model`) | `baseline` (robust distance score), `iforest` (IsolationForest, default) |
| Primary metric | Average Precision. Recall under an alert-rate limit of 5% |
| Input → output | `Type` (L/M/H) + 5 numeric columns → `anomaly_score`・`threshold`・`review_recommended` |
| Claude Code experiment loop | **Yes** (`anomaly_demo`). There is a record of running 1 trial with real Claude |
| Results in this environment (M5, `lite`) | Baseline AP 0.218 (pass by the floor check), `iforest` 0.172 and `inconclusive` → **status quo kept**. Load p95 24.1 ms, 5xx 0 |
| Awaiting human decision | Loss assumption (cost of a miss). The alert-rate limit of 5% was approved by the business owner (2026-11-15), but it is not the cost-optimal value |

## 1. Setup

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=anomaly_demo         # ネットワーク：UCI から取得（約 1 MB）
uv run factory data split --case anomaly_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=anomaly_demo
```

- What is fetched is recorded in the asset register together with its source, license and SHA-256 (`assets/assets.yaml`).
- Storage location after fetching and approximate size (this environment): `.factory/data/raw/ai4i2020` about 1 MB, `.factory/work/anomaly_demo` about 1 MB
- `make smoke` is an end-to-end check on small fixed data; it does not look at model quality.

## 2. Asking Claude Code

Start `claude` in the project and make requests as follows (common cautions are in [README §4](README.md#4-using-claude-code-common)). Below are templates for how to write them; they carry no commands and state the goal, the constraints to keep and what to report in sentences (the commands are in the CLI (auxiliary) of § 3). **Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

**Setup**

> Template: Following this project's working rules, set up the equipment anomaly detection case with the small resource setting (lite). Run the diagnosis, the environment setup, the data fetch, the data check and split, the fast check and the small end-to-end check one step at a time, and report whether each step succeeded or failed, with the elapsed time, in a table. Do not write a failure as a success; show the cause. Do not put data rows into the conversation; read only the EDA report and the manifest. Ask me before running a step that uses the network.

**From training to evaluation**

> Template: Train the baseline model and the isolation-forest comparison model for the equipment anomaly detection case, freeze each as a candidate, and note its identifier (digest). Report the dev evaluation (the main metric values and the comparison with the baseline). Acceptance evaluation is done by a human, so do not run it. Acceptance is limited to 2 candidates per request, so do not redo it. Inconclusive and keeping the status quo are normal results, so do not change thresholds or contracts to make it pass.

**Checking the results**

> Template: Read the results of training and freezing the equipment anomaly detection case, and report whether each step ran to the end, whether the lineage of each frozen candidate can be traced without gaps, and how the dev values of the main metrics (AP and recall at a 5% alert rate) compare with the baseline. Add that dev values can be optimistic because they may include values chosen by a search. Do not write that it passed or that it may be deployed. If an evaluation report already exists, summarize its verdict and reason codes and do not change the verdict or the thresholds.

**Experiment loop (Claude proposes hypotheses)**

> Template: Run the improvement experiment for the equipment anomaly detection case, with the method where Claude proposes hypotheses, for one trial only. When it finishes, report the final outcome, the estimated cost used, and the dev metrics and confidence intervals. Write keeping the incumbent as a normal result, and do not write it as a pass in acceptance evaluation.

Claude can propose only changes to the following parameters (it does not touch code): `train.iforest.n_estimators`・`max_samples`・`max_features`. The cost is an estimate, and the limit is an estimated 2 USD per request.

## 3. Training, candidate freeze, evaluation

The following commands show, as the CLI (auxiliary), what Claude Code runs for the requests above, excluding acceptance evaluation.

```bash
uv run factory pipeline run --case anomaly_demo

uv run factory candidate freeze --case anomaly_demo --model baseline \
    --request-id req-anomaly-1 --reservation-id res-anomaly-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case anomaly_demo --model iforest \
    --request-id req-anomaly-1 --reservation-id res-anomaly-cand       # → CAND
```

`pipeline run` runs validate → split → features → train → predict_dev. The fact that labels are used, and the limitation that the data is artificial, are stated in `docs/design/04-cases-data.md`.

How to read the output (the primary metrics of `anomaly_demo` are AP and the recall under an alert rate of 5%):

- Even if `verdict` is `pass`, it is not deployment permission. The main reason for `inconclusive` is `threshold_pending` (the threshold is awaiting a human decision).
- If the comparison candidate **does not beat the baseline, the status quo is kept**. In this environment, `iforest` (AP 0.172) did not beat the baseline (0.218), and the status quo was kept. On dev, there was a trial in the experiment loop where AP rose from 0.097 → 0.135, but that is a search result, not an acceptance result.

**Run by a human (do not ask Claude Code)**: acceptance evaluation is done by a human. You are asked for your own operator token (the role is `model_operator` or `evaluation_owner`). The performer in the record is the id of the authenticated actor, and `--actor` can be omitted (if given, make it match the authenticated id). For details, see [README §4.5](README.md#45-human-operations-and-the-operator-token).

```bash
uv run factory acceptance --case anomaly_demo --candidate <基準のdigest> --request-id req-anomaly-1 --actor <自分のid>
uv run factory acceptance --case anomaly_demo --candidate <候補のdigest> --request-id req-anomaly-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. Running

### 4.1 Start one candidate directly and try it (no permit needed)

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py anomaly_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 Input and output

Input (1 or more items in `records`, at most 256):

```json
{"records":[{"Type":"M","Air temperature [K]":300.1,"Process temperature [K]":310.2,
             "Rotational speed [rpm]":1500.0,"Torque [Nm]":40.0,"Tool wear [min]":100.0}]}
```

`Type` is `L`・`M`・`H`. Numbers are finite real numbers. Unknown fields are refused with 422.

Example response (for the **synthetic input** above; it is not evidence of quality):

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"anomaly_score":0.4457,"threshold":0.5879,"review_recommended":false}]}
```

`review_recommended` follows the rule `anomaly_score >= threshold`. The threshold is part of the frozen candidate and cannot be changed arbitrarily.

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
make demo CASE=anomaly_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

The procedure for issuing a permit and for `release deploy` is in [README §5 ⑤⑥](README.md#5-common-steps-what-the-commands-in-each-guide-mean). For this case, only the alert-rate limit has been approved; the evaluation threshold has not been decided.

## 5. Cautions during operation

- Anomaly labels arrive late. Drift is a starting point for diagnosis; on its own it does not trigger retraining (`factory drift init --case anomaly_demo --reference <parquet>`).
- For human review, you can request a review with the kinds `high_risk`・`uncertainty`・`random_audit` (`factory review request`).

## 6. Stopping

- `make demo` / `factory serve`: Ctrl-C in that terminal.
- The whole factory: `make stop`. After that, a human clears the kill switch with `uv run factory resume --reason "<理由>"` (an operator token is required).
- After an abnormal termination: `uv run factory reconcile`.

## 7. Deletion

**Done by a human on their own terminal (do not ask Claude Code).** Stop the services first and check the sizes with `du -sh`. The common stage table and what must not be deleted are in [README §6](README.md#6-deletion-common).

| Stage | What is deleted (`anomaly_demo`) | Command | How to restore |
|---|---|---|---|
| 1 | Experiment loop workspace | `uv run factory experiment clean` (can be narrowed with `--request <id>`) | Outputs, the control ledger and MLflow remain |
| 2 | Expired records | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | Cannot be restored |
| 3 | Training results `.factory/work/anomaly_demo/` | `rm -rf .factory/work/anomaly_demo` | Regenerated by `pipeline run` |
| 4 | `.factory/data/raw/ai4i2020` (about 1 MB) | `rm -rf .factory/data/raw/ai4i2020` | `make fetch CASE=anomaly_demo` |
| 5 | All of `.factory/` | `rm -rf .factory` | **Cannot be restored (the evidence is lost too)** |

Do not delete the split and the manifest (`.factory/data/manifests/ai4i2020.manifest.json` and so on), because frozen candidates refer to them.

After deleting, do the checks in README §6.3 (`fetch --offline`, `lifecycle audit`, `make doctor`).

## 8. Pitfalls of this case

- AI4I is **artificial data**; it has no continuous timestamps or per-unit histories of real equipment. Do not read success here as effectiveness on real equipment.
- The alert rate of 5% is a limit on the human reviewers' capacity, not a loss optimum.
- The acceptance data (holdout) is read only by the evaluator. Do not try to make Claude Code read it.

## 9. Verification status

| Step | Status | Evidence and notes |
|---|---|---|
| `make check` | ◎ | Exit 0 (content at the time of the check: ruff・mypy・schema・fast tests. Type checking was later replaced by ty, and this step with ty is unverified) |
| `fetch` / `smoke` | ○ | The fetched data exists in `.factory/data`; `smoke` is included in the full regression T05 |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | M5 run records (the DVC era). Not re-run this time. In M7, `pipeline run` switched to Temporal (on the fixtures of the six cases, the outputs matched the DVC records; J04). Not re-run on this case's real data (for developers: [ADR-0065](../../../../dev/adr/0065-m5-results.md)) |
| `serve` → `/readyz`・`/v1/predict`・`/v1/explain` | ◎ | All three returned 200 with the synthetic input from `scripts/user/case_sample_request.py` |
| `explain local` | ○ | ◎ for `nlp_demo`. For this case, `/v1/explain` (HTTP) returned 200 |
| Experiment loop (Claude) | ○ | 1 trial with real Claude, estimated 0.164 USD, `incumbent_kept` (for developers: ADR-0065) |
| `make demo` (no permit) | ○ | Record of it stopping at `waiting_human` (exit 75) |
| Issuing a permit・`release deploy`・`rollback` | △ | **Not a single permit has been issued.** The procedure is described from `--help` and the runbooks |
| Deletion (stages 1–6) | △ | Not run. Only `lifecycle audit` is ◎ (none remaining, exit 0) |
