<!-- translation-of: docs/user/guides/samples.md sha256:7710a8fcad1a65cb1eab24f84ad1c307d387c4adb66934cf9b1b63f2e31fe2e3 -->
> English translation of [docs/user/guides/samples.md](../../../user/guides/samples.md). The Japanese original is canonical; if they differ, the original is right.

# Running the samples

These are the steps to run small samples of the 6 cases and learn how to read the results. The steps for the first 30 minutes are in [Getting started](getting-started.md). Read this document after that.

The marks on each step mean the following (◎ run, ○ recorded, △ described). The definitions are in [the README's verification status marks](../../../../README.en.md#verification-marks). ○ means it was run in the hands-on verification record (a fixture project, with a configuration that does not use the network). △ means unverified, and the reason is given (for developers: [hands-on verification record](../../../dev/report/m7-usage-check.md)).

## 0. The nature of the samples (read first)

- **They are all small synthetic fixtures.** They are made the same way as the development tests and are not real data.
- What the samples confirm is **that the end-to-end path works**. They check whether training, splitting, features, prediction, freezing candidates, loading, and the shape of inference go through to the end for each case.
- What the samples do not show is as follows.
  - The model's performance (accuracy, false positive rate, error).
  - Effectiveness on real data, or effect in real work.
  - Pass or fail in acceptance evaluation, or deployment decisions.
- The numbers that appear in the output (scores, counts) are confirmation that it ran. **Do not read them as evidence of performance.**
- The case IDs are anomaly_demo and so on. The old names (such as `anomaly`) are refused as input ([per-case guides](cases/README.md)). The marks and the times in the tables include records of runs made before the rename. The commands were rewritten to the new IDs, but these are not records of runs under the new IDs.

## 1. Small checks of the 6 cases (`make smoke`)

**Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

Template: "Check the small end-to-end run of each of the 6 cases, one case at a time and separately, and report in a table whether each case succeeded or failed and the summary (the number of models and the number of candidates). Do not run the 6 cases together in one go. Add that this is a check on small synthetic data and not evidence of performance."

For each case, run the following command one at a time.

```bash
make smoke CASE=<case> PROFILE=lite
```

| Case | Command | Time (recorded) | Key points in the output (synthetic. Not quality values) | What this sample shows | What it does not show | Check |
|---|---|---|---|---|---|---|
| anomaly_demo | `make smoke CASE=anomaly_demo PROFILE=lite` | 16 seconds | `models` has `baseline` and `iforest`. 2 candidate digests. 32 predictions | The flow of freezing 2 candidates, loading and predicting | How good the anomaly detection is | ○ |
| `fraud_demo` | `make smoke CASE=fraud_demo PROFILE=lite` | 26 seconds | `models` has `baseline`, `logreg` and `hgb`. `matches_dev_predictions: true` | That the frozen candidate's predictions match the saved dev predictions | XGBoost and LightGBM (not in smoke. They are trained by `pipeline run`) | ○ |
| `forecast_demo` | `make smoke CASE=forecast_demo PROFILE=lite` | 46 seconds | `models` has `baseline` and `hgb`. `fallback: 3`, `dev_mae_status: ok` | That the dev MAE is calculated and that the fallback path is taken | LightGBM and XGBoost (not in smoke) | ○ |
| `recommendation_demo` | `make smoke CASE=recommendation_demo PROFILE=lite` | 17 seconds | `fallbacks: {none: 30, no_usable_history: 10}` | That the recommendation flow works, including the fallback path when history cannot be used | Recommendation accuracy (the value of Recall@10) | ○ |
| `vision_demo` | `make smoke CASE=vision_demo PROFILE=lite` | 22 seconds | `matches_dev_predictions: true`. The backbone is a fixture, not a real model | The flow from image input to prediction | Real image classification accuracy. The performance of a real backbone | ○ |
| `nlp_demo` | `make smoke CASE=nlp_demo PROFILE=lite` | 17 seconds | `refused_invalid: 4`. `ham_fpr_cap_status: proposal_pending_business_owner` | The path that refuses invalid input. That the false positive cap is in the state "proposal only, waiting for the business owner's decision" | Spam classification accuracy | ○ |

- About 2.5 minutes in total for the 6 cases (in this environment).
- Specify `CASE` for `make smoke` one case at a time. `CASE=all` cannot be used (exit code 69).
- If you misspell it, `make` stops with 2 and `factory` with 69 ([Getting started](getting-started.md#6-common-errors)).

## 2. Trying the deployment entry point (`make demo`. It waits if there is no permit)

**Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

Template: "The entry point of the demo keeps running, so I will start it for the equipment anomaly detection case in a separate terminal. You only check that, because no deployment permission exists, it is stopped in the waiting state. After I stop it, check whether it is in a state that needs clearing, and report. Do not touch the deployment permission."

```bash
make demo CASE=anomaly_demo PROFILE=lite
```

- **Time**: it enters the waiting state in about 20 seconds. ○
- **Expected output**: after MLflow becomes ready and the review screen becomes ready, it stops at the following message.

  ```text
  waiting_human: no servable release for anomaly_demo; review at http://127.0.0.1:8200/
  ```

- While waiting, 8200 (the review screen) and 5001 (MLflow) respond. The router (8000) and the inference worker (8101) are not started.
- **This is by design, not a fault.** There is no permit (human approval), so it waits without deploying. Here you can confirm that nothing is deployed without approval.
- To stop it, press Ctrl-C (exit code 75). Or run `make stop` (the same call as `factory stop`. ○). After stopping it, a human releases the kill switch with `uv run factory resume --reason "<理由>"` (needs an operator token). ○
- The steps for human approval and deployment (`permit issue`, `release deploy`, `rollback`) are in the [operations runbook](../runbooks/operations.md). In the M7 record, they have not been run yet (△). For how to handle the operator token, see the [README](../../../../README.en.md#human-approval-and-the-operator-token).

## 3. How to read the results

### 3.1 The training record (`pipeline-run.json`)

- **Location**: `.factory/work/<case>/pipeline-run.json`. The same content as the JSON that `uv run factory pipeline run` prints to standard output.
- **Fields to look at**:
  - `state`: `succeeded` and so on.
  - `ran`: the stages run this time.
  - `cache_hits`: the stages reused because they did not change.
  - `disposition`: `revalidated` means a previously finished run was re-confirmed with the stage cache (training is not re-run).
  - `training_runs`: the number of trainings. It does not increase on a cache hit.
  - `exit_code`, `wall_seconds` (seconds taken), `stderr_tail` (the tail when it fails).
- **Example of how to read it**: if on the second run `ran` is empty and 5 stages are listed in `cache_hits`, training was not re-run. ○

### 3.2 Lineage (`lineage trace`)

```bash
uv run factory lineage trace <digest>
```

- It outputs the path from the candidate through the pipeline run to the data. If `complete: true`, the path is unbroken. ○

### 3.3 Model Card and Data Card (`report cards`)

```bash
uv run factory report cards --case anomaly_demo --candidate <digest> --out <folder>
```

- `outcome: not_evaluated` appears. It shows that acceptance evaluation has not been done yet. The locations of the Model Card and Data Card files are also shown. ○ (about 4 seconds)
- Always specify `--out`. The default location (`docs/dev/report/cards`) is a location for developers.

### 3.4 Explanation (`explain local`)

```bash
uv run factory explain local --candidate <digest> --input <record.json>
```

- `<record.json>` is the JSON of one record (one entry in `records`). A one-line example that extracts the first entry of `records` is in the [per-case guide](cases/anomaly.md#43-explanation-for-diagnosis) (this one-liner was not run individually in the hands-on verification. △).
- The output has `method: exact_shapley`, `stored: false` (not stored), and `basis` contains a statement to the effect that "it is not causal". ○
- An explanation is a diagnosis. Do not use it as grounds for pass/fail or causality, or as grounds for actions against individuals.

### 3.5 Acceptance evaluation results (`make acceptance`)

- `verdict` (`pass`, `fail`, `inconclusive`), `reason_codes`, and the metrics with confidence intervals are shown.
- `pass` is not deployment permission. `threshold_pending` shows that a human has not yet decided the evaluation threshold.
- The preconditions for acceptance evaluation (code pinning, thresholds, once per candidate, a human operator token) are summarised in [the README's about acceptance evaluation](../../../../README.en.md#about-acceptance-evaluation-read-first).
- △ In the M7 record, acceptance evaluation was not run. The steps are in "③ 受入評価" (③ acceptance evaluation) of the [per-case guides](cases/README.md).

### 3.6 Search report (`tune report`)

```bash
uv run factory tune report --request <id>
```

- The number of trials, the reason for stopping, and the dev values are shown. The dev values are labelled "a value chosen by search, and optimistic". ○
- Do not report search values on their own as an achievement.

## 4. A complete example: `anomaly_demo` from start to finish

**Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

Template: "Run the equipment anomaly detection case from building to stopping, one step at a time, and report in a table whether each step succeeded or failed. Acceptance evaluation is done by a human, so do not include it in the request. Steps that keep running are started by me in a separate terminal; you only check the responses after they start. Do not write a failure as a success; show the cause."

Do one case (`anomaly_demo`) in order from building to stopping. Steps 1 to 5 are the same as in [Getting started](getting-started.md).

| # | Step | Command | Time (recorded) | Check |
|---|---|---|---|---|
| 1 | Diagnosis | `make doctor PROFILE=lite` | about 4 seconds | ○ |
| 2 | Environment setup (network) | `make setup PROFILE=lite` | unmeasured | △ needs the network |
| 3 | Fetching data (network) | `make fetch CASE=anomaly_demo` | unmeasured (about 1 MB) | △ needs the network |
| 4 | Fast check (used by MLOps Factory developers. Users can skip it) | `make check` | about 164 seconds | ○ |
| 5 | Small end-to-end check | `make smoke CASE=anomaly_demo PROFILE=lite` | about 16 seconds | ○ |
| 6 | Training (real data) | `uv run factory pipeline run --case anomaly_demo` | about 13 seconds on the fixture. Unmeasured on real data | ○ (fixture), real data △ |
| 7 | Freeze the baseline candidate | `uv run factory candidate freeze --case anomaly_demo --model baseline --request-id req-anomaly-1 --reservation-id res-anomaly-base` | about 4 seconds | ○ |
| 8 | Freeze the comparison candidate | `uv run factory candidate freeze --case anomaly_demo --model iforest --request-id req-anomaly-1 --reservation-id res-anomaly-cand` | about 4 seconds | ○ |
| 9 | Check the candidate and its lineage | `uv run factory candidate verify <digest> --data`, `uv run factory lineage trace <digest>` | about 2 seconds, less than 1 second | ○ |
| 10 | Evaluation (baseline, then comparison. Run by a human) | `make acceptance CASE=anomaly_demo CANDIDATE=<digest> REQUEST=req-anomaly-1` (before running it, meet the conditions in [about acceptance evaluation](../../../../README.en.md#about-acceptance-evaluation-read-first)) | not run | △ needs human judgement |
| 11 | Model Card | `uv run factory report cards --case anomaly_demo --candidate <digest> --out <folder>` | about 4 seconds | ○ |
| 12 | Start one candidate (terminal A) | `uv run factory serve --candidate <digest> --port 8101` | startup within 3 seconds | ○ |
| 13 | Check startup (terminal B) | `curl -s http://127.0.0.1:8101/readyz` | — | ○ |
| 14 | Prediction (terminal B) | `curl -s -X POST http://127.0.0.1:8101/v1/predict -H 'content-type: application/json' -d @/tmp/req.json` | 0.02 seconds | ○ |
| 15 | Explanation (terminal B) | `curl -s -X POST http://127.0.0.1:8101/v1/explain -H 'content-type: application/json' -d @/tmp/req.json` | about 2 seconds | ○ |
| 16 | Deployment entry point (no permit) | `make demo CASE=anomaly_demo PROFILE=lite` | waiting after about 20 seconds | ○ |
| 17 | Stop | Ctrl-C in terminal A. If you were running `make demo`, `make stop` and a human's `uv run factory resume --reason "<理由>"` | 2 seconds | ○ |

- The `/tmp/req.json` in step 14 is created with `uv run --frozen python scripts/user/case_sample_request.py anomaly_demo > /tmp/req.json`.
- Step 10 was not run in this record. Acceptance evaluation needs human judgement (thresholds) and the candidate's code to be pinned, so the result may be `inconclusive` (an expected result).
- Step 15 is HTTP `POST /v1/explain`. In the hands-on verification, HTTP 200 was confirmed with the fixture `anomaly_demo`.

## 5. Next steps

- Detailed per-case steps (building, training, running, deleting): [per-case guides](cases/README.md).
- Search, the experiment loop, batch inference, asynchronous inference, the management console: [Advanced](advanced.md).
- Approval, switching deployments and rollback, stopping and recovery: [operations runbook](../runbooks/operations.md).
- More detailed design rationale: [design specification](../../design/11-commands.md) (the command specification).
