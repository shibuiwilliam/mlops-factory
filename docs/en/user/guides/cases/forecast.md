<!-- translation-of: docs/user/guides/cases/forecast.md sha256:6c7cac5578f6efd041155dfd37ecafaee503a1892da0132ffe2a105781e143da -->
> English translation of [docs/user/guides/cases/forecast.md](../../../../user/guides/cases/forecast.md). The Japanese original is canonical; if they differ, the original is right.

# forecast_demo: guide for demand forecasting for the next hour (setup → run → delete, with Claude Code)

The common prerequisites, the meaning of the commands and the approach to deletion are in the [README](README.md). This document holds the **values and cautions specific to the `forecast_demo` case**. The verification status is in the [table at the end](#9-verification-status) (◎ run this time, ○ earlier run record, △ description of a step not run).

## 0. Key points of this case

| Item | Details |
|---|---|
| Subject | From the forecast origin `t`, forecast the demand for the next hour `[t, t+1h)` |
| Data | UCI Bike Sharing `hour.csv` (17,379 rows, CC BY 4.0). Actual weather, `casual`, `registered`, and the `cnt` of the forecast interval are not used as input |
| Models (names passed to `--model`) | `baseline` (seasonal naive, same hour one week earlier), `hgb` (HistGradientBoosting on past lags and calendar, default) |
| Primary metric | MAE (primary). RMSE and error by time of day (secondary) |
| Input → output | Origin `origin`, calendar, history of the past 336 hours → `target_time`・`prediction`・`fallback` |
| Claude Code experiment loop | **Yes** (`forecast_demo`). Supported in the code; no record of running it with real Claude |
| Results in this environment (M5, `lite`) | Baseline MAE 68.3, `hgb` 37.2 — signs of improvement, but `inconclusive` (threshold undecided). Load p95 33.6 ms, 5xx 0 |
| Awaiting human decision | Evaluation threshold (evaluation owner). Loss assumptions |

## 1. Setup

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=forecast_demo         # ネットワーク：UCI から取得（約 1 MB）
uv run factory data split --case forecast_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=forecast_demo
```

- The UCI page states 17,389 rows, but the actual file has 17,379 rows. (For developers: ADR-0010)
- Storage location after fetching and approximate size (this environment): `.factory/data/raw/bike-sharing` about 1 MB, `.factory/work/forecast_demo` about 1 MB
- `make smoke` is an end-to-end check on small fixed data; it does not look at model quality.

## 2. Asking Claude Code

Start `claude` in the project and make requests as follows (common cautions are in [README §4](README.md#4-using-claude-code-common)). Below are templates for how to write them; they carry no commands and state the goal, the constraints to keep and what to report in sentences (the commands are in the CLI (auxiliary) of § 3). **Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

**Setup**

> Template: Following this project's working rules, set up the demand forecasting case with the small resource setting (lite). Run the diagnosis, the environment setup, the data fetch, the data check and split, the fast check and the small end-to-end check one step at a time, and report whether each step succeeded or failed, with the elapsed time, in a table. Do not write a failure as a success; show the cause. Do not put series rows into the conversation; read only the EDA report and the manifest. Ask me before running a step that uses the network.

**From training to evaluation**

> Template: Train the baseline model and the gradient-boosting (HistGradientBoosting) comparison model for the demand forecasting case, freeze each as a candidate, and note its identifier (digest). Report the dev evaluation (the main metric values and the comparison with the baseline). Acceptance evaluation is done by a human, so do not run it. Acceptance is limited to 2 candidates per request, so do not redo it. Inconclusive and keeping the status quo are normal results, so do not change thresholds or contracts to make it pass.

**Checking the results**

> Template: Read the results of training and freezing the demand forecasting case, and report whether each step ran to the end, whether the lineage of each frozen candidate can be traced without gaps, and how the dev values of the main metric (the demand forecasting case error) compare with the baseline. Add that dev values can be optimistic because they may include values chosen by a search. Do not write that it passed or that it may be deployed. If an evaluation report already exists, summarize its verdict and reason codes and do not change the verdict or the thresholds.

**Experiment loop (Claude proposes hypotheses)**

> Template: Run the improvement experiment for the demand forecasting case, with the method where Claude proposes hypotheses, for one trial only. When it finishes, report the final outcome, the estimated cost used, and the dev metrics and confidence intervals. Write keeping the incumbent as a normal result, and do not write it as a pass in acceptance evaluation.

Claude can propose only changes to the following parameters (it does not touch code): `train.hgb.max_iter`・`learning_rate`・`max_leaf_nodes`・`min_samples_leaf`・`l2_regularization`・`loss`. The cost is an estimate, and the limit is an estimated 2 USD per request.

## 3. Training, candidate freeze, evaluation

The following commands show, as the CLI (auxiliary), what Claude Code runs for the requests above, excluding acceptance evaluation.

```bash
uv run factory pipeline run --case forecast_demo

uv run factory candidate freeze --case forecast_demo --model baseline \
    --request-id req-forecast-1 --reservation-id res-forecast-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case forecast_demo --model hgb \
    --request-id req-forecast-1 --reservation-id res-forecast-cand       # → CAND
```

`pipeline run` checks the time axis before creating lags. It does not treat a shift in row order as a time lag. Missing hours are indicated by the `target_missing` column.
In M7, LightGBM and XGBoost candidates are also trained (the `tabular` dependency group; libomp is required, and a human installs it). **However, the CLI `factory candidate freeze --model lightgbm` refuses booster candidates with `provenance_missing`** (because the CLI does not pass the workflow's provenance; this was not wired up in M7). Booster candidates can be frozen as `candidate.v2` only through Python's `freeze_candidate(..., pipeline=pipeline_provenance(root, "forecast_demo"))` (confirmed by tests). Freezing makes it `candidate.v2`, and it carries provenance. Acceptance evaluation has not been run yet (only the dev MAE). Candidates up to M5 (`hgb`) do not change. (For developers: `tests/integration/test_m03_forecast_boosters.py`)

How to read the output (the primary metric of `forecast_demo` is MAE):

- Even if `verdict` is `pass`, it is not deployment permission. The main reason for `inconclusive` is `threshold_pending` (the threshold is awaiting a human decision).
- If the comparison candidate **does not beat the baseline, the status quo is kept**. In this environment, `hgb` (MAE 37.2) was far below the baseline (68.3), but because the threshold is undecided, the result is `inconclusive`.

**Run by a human (do not ask Claude Code)**: acceptance evaluation is done by a human. You are asked for your own operator token (the role is `model_operator` or `evaluation_owner`). The performer in the record is the id of the authenticated actor, and `--actor` can be omitted (if given, make it match the authenticated id). For details, see [README §4.5](README.md#45-human-operations-and-the-operator-token).

```bash
uv run factory acceptance --case forecast_demo --candidate <基準のdigest> --request-id req-forecast-1 --actor <自分のid>
uv run factory acceptance --case forecast_demo --candidate <候補のdigest> --request-id req-forecast-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. Running

### 4.1 Start one candidate directly and try it (no permit needed)

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py forecast_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 Input and output

Input (1 or more items in `records`, at most 256):

`origin` must be **on the hour**, and `horizon_hours` can only be 1. `history` is the past observations **within the 336 hours immediately before** `origin` (at most 336 items); times outside the window are refused with 422.

```json
{"records":[{"origin":"2012-06-01T09:00:00Z","horizon_hours":1,
  "calendar":{"season":2,"yr":1,"mnth":6,"hr":9,"holiday":0,"weekday":5,"workingday":1},
  "history":[{"ts":"2012-05-18T09:00:00Z","cnt":95.0,"weathersit":1,"temp":0.5,"atemp":0.5,"hum":0.6,"windspeed":0.1},
             "…（336 件）"]}]}
```

Because the history has many items, generate it with `scripts/user/case_sample_request.py forecast_demo`. `cnt` may be missing (null).

Example response (for the **synthetic input** above; it is not evidence of quality):

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"target_time":"2012-06-01T09:00:00.000000Z","prediction":90.59,"fallback":false}]}
```

When `fallback` is `true`, the history was insufficient and the forecast is a substitute. `prediction` is 0 or greater.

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
make demo CASE=forecast_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

The procedure for issuing a permit and for `release deploy` is in [README §5 ⑤⑥](README.md#5-common-steps-what-the-commands-in-each-guide-mean). Because the evaluation threshold is undecided, this environment is not in a state where a permit can be issued.

## 5. Cautions during operation

- Seasonality is strong, so drift is compared against a **seasonal reference** (for example, the same period of the previous year; `docs/design/12-drift-detection.md`). Do not decide on retraining from a simple day-over-day comparison.
- Actual demand is settled one hour after the forecast. Look at quality after the labels have matured.
- Inputs that do not fill the history window (336 hours) are refused. Watch out for missing data upstream.

## 6. Stopping

- `make demo` / `factory serve`: Ctrl-C in that terminal.
- The whole factory: `make stop`. After that, a human clears the kill switch with `uv run factory resume --reason "<理由>"` (an operator token is required).
- After an abnormal termination: `uv run factory reconcile`.

## 7. Deletion

**Done by a human on their own terminal (do not ask Claude Code).** Stop the services first and check the sizes with `du -sh`. The common stage table and what must not be deleted are in [README §6](README.md#6-deletion-common).

| Stage | What is deleted (`forecast_demo`) | Command | How to restore |
|---|---|---|---|
| 1 | Experiment loop workspace | `uv run factory experiment clean` (can be narrowed with `--request <id>`) | Outputs, the control ledger and MLflow remain |
| 2 | Expired records | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | Cannot be restored |
| 3 | Training results `.factory/work/forecast_demo/` | `rm -rf .factory/work/forecast_demo` | Regenerated by `pipeline run` |
| 4 | `.factory/data/raw/bike-sharing` (about 1 MB) | `rm -rf .factory/data/raw/bike-sharing` | `make fetch CASE=forecast_demo` |
| 5 | All of `.factory/` | `rm -rf .factory` | **Cannot be restored (the evidence is lost too)** |

Do not delete the split manifest.

After deleting, do the checks in README §6.3 (`fetch --offline`, `lifecycle audit`, `make doctor`).

## 8. Pitfalls of this case

- Do not use as input the measured weather, `casual`, `registered`, or the `cnt` of the forecast interval from **after** the forecast origin (leakage from the future).
- The timestamps in the original data are treated as marking the **start** of the aggregation interval, and the replay assumes that the demand of `[t-1h, t)` is settled at `t`.
- Forecast values on the synthetic history (sample) have no meaning as demand forecasts.

## 9. Verification status

| Step | Status | Evidence and notes |
|---|---|---|
| `make check` | ◎ | Exit 0 (content at the time of the check: ruff・mypy・schema・fast tests. Type checking was later replaced by ty, and this step with ty is unverified) |
| `fetch` / `smoke` | ○ | The fetched data exists in `.factory/data`; `smoke` is included in the full regression T05 |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | M5 run records (the DVC era). Not re-run this time. In M7, `pipeline run` switched to Temporal (on the fixtures of the six cases, the outputs matched the DVC records; J04). Not re-run on this case's real data (for developers: [ADR-0065](../../../../dev/adr/0065-m5-results.md)) |
| `serve` → `/readyz`・`/v1/predict`・`/v1/explain` | ◎ | All three returned 200 with the synthetic input from `scripts/user/case_sample_request.py` |
| `explain local` | △ | ◎ with `/v1/explain` (HTTP). `explain local` is ◎ only for `nlp_demo` |
| Experiment loop (Claude) | △ | Supported in the code (`devcompare.SUPPORTED`). Not run with real Claude. The tests with the deterministic proposer pass |
| `make demo` (no permit) | ○ | Record of it stopping at `waiting_human` (exit 75) |
| Issuing a permit・`release deploy`・`rollback` | △ | **Not a single permit has been issued.** The procedure is described from `--help` and the runbooks |
| Deletion (stages 1–6) | △ | Not run. Only `lifecycle audit` is ◎ (none remaining, exit 0) |
