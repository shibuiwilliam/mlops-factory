<!-- translation-of: docs/user/guides/cases/recommendation.md sha256:8cbe2e068847b751526641da351ef85c8800ba7860d35a0ebcbe63bd14f8d3d8 -->
> English translation of [docs/user/guides/cases/recommendation.md](../../../../user/guides/cases/recommendation.md). The Japanese original is canonical; if they differ, the original is right.

# recommendation_demo: guide for next-basket recommendation (setup → run → delete, with Claude Code)

The common prerequisites, the meaning of the commands and the approach to deletion are in the [README](README.md). This document holds **the values and cautions specific to the `recommendation_demo` case**. The verification status is in the [table at the end](#9-verification-status) (◎ run this time, ○ record of an earlier run, △ description not run).

## 0. Key points of this case

| Item | Content |
|---|---|
| Subject | Recommend `k` products likely to go into the next shopping basket, from the customer's purchase history |
| Data | UCI Online Retail (541,909 rows, CC BY 4.0). `lite` narrows the customers used for training to at most 500 (a deterministic selection by SHA-256) |
| Models (names passed to `--model`) | `baseline` (past popularity order), `item-cosine` (sparse-matrix item-item cosine, the default), `svd-32` (TruncatedSVD with 32 dimensions) |
| Primary metric | Recall@10 (primary), NDCG@10, catalog coverage |
| Input → output | Customer, purchase history, `k` → `items`, `scores`, `fallback` |
| Claude Code experiment loop | **None** (`case_not_supported`) |
| Result in this environment (M5, `lite`) | Baseline recall@10 0.030, `item-cosine` 0.089: a sign of improvement, but `inconclusive` (threshold undecided). Load p95 20.2 ms, 5xx 0 |
| Waiting for a human decision | The evaluation threshold. The design values of the A/B test (MDE, guardrails) |

## 1. Setup

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=recommendation_demo         # ネットワーク：UCI から取得（約 45 MB の xlsx）
uv run factory data split --case recommendation_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=recommendation_demo
```

- It reads an xlsx, so the fetch and the first check take a little time. The rules for shaping the data are in the following record (for developers: [ADR-0038](../../../../dev/adr/0038-recommendation-adapter.md)).
- Where things are stored after fetching, with approximate sizes (in this environment): `.factory/data/raw/online-retail` about 45 MB, `.factory/data/derived/online-retail` about 6 MB, `.factory/work/recommendation_demo` about 9 MB
- `make smoke` is an end-to-end check on small fixed data; it does not look at model quality.

## 2. Asking Claude Code

Start `claude` in the project and ask as follows (the common cautions are in [README §4](README.md#4-using-claude-code-common)). Below are templates for how to write the request; they carry no commands and state the goal, the constraints to keep and what to report in sentences (the commands are in the CLI (auxiliary) of § 3). **Template (an example of how to write it) — the response of Claude Code is not guaranteed (unverified unless there is a record of a real Claude run)**

**Setup**

> Template: Following this project's working rules, set up the product recommendation case with the small resource setting (lite). Run the diagnosis, the environment setup, the data fetch, the data check and split, the fast check and the small end-to-end check one step at a time, and report whether each step succeeded or failed, with the elapsed time, in a table. Do not write a failure as a success; show the cause. Do not put rows of customers' purchase histories into the conversation. Ask me before running a step that uses the network.

**From training to evaluation**

> Template: Train the baseline model and the item-similarity (item-cosine) comparison model for the product recommendation case, freeze each as a candidate, and note its identifier (digest). Report the dev evaluation (the main metric values and the comparison with the baseline). Acceptance evaluation is done by a human, so do not run it. Acceptance is limited to 2 candidates per request, so do not redo it. Inconclusive and keeping the status quo are normal results, so do not change thresholds or contracts to make it pass.

**Checking the results**

> Template: Read the results of training and freezing the product recommendation case, and report whether each step ran to the end, whether the lineage of each frozen candidate can be traced without gaps, and how the dev values of the main metrics (such as Recall@10) compare with the baseline. Add that dev values can be optimistic because they may include values chosen by a search. Do not write that it passed or that it may be deployed. If an evaluation report already exists, summarize its verdict and reason codes and do not change the verdict or the thresholds.

**The experiment loop cannot be used.** Running the experiment loop for recommendation_demo is refused with `case_not_supported` (exit 64) because there is no dev comparison yet. The candidate parameters that can be tuned are ``train.item_cosine.neighbors`・`train.svd.n_components`・`train.svd.n_iter`・`train.repeat_weight``. To try a change, either a human decides the values in `pipelines/recommendation_demo/params.yaml`, or you have Claude Code produce a **proposed change and its reasons** in an interactive session and a human decides whether to adopt it (do not change the evaluation criteria or the contracts).

## 3. Training, candidate freeze, evaluation

The following commands show, as the CLI (auxiliary), what Claude Code runs for the request above, except the acceptance evaluation.

```bash
uv run factory pipeline run --case recommendation_demo

uv run factory candidate freeze --case recommendation_demo --model baseline \
    --request-id req-recommendation-1 --reservation-id res-recommendation-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case recommendation_demo --model item-cosine \
    --request-id req-recommendation-1 --reservation-id res-recommendation-cand       # → CAND
```

`pipeline run` handles implicit feedback and evaluates each customer's first dev basket. If you also want to compare `svd-32`, freeze it with `--model svd-32`.

How to read the output (the primary metric of `recommendation_demo` is Recall@10):

- Even if `verdict` is `pass`, it is not a deployment permit. The main reason for `inconclusive` is `threshold_pending` (the threshold is waiting for a human decision).
- If the comparison candidate **does not beat the baseline, the status quo is kept**. In this environment `item-cosine` (0.089) beat the baseline (0.030), but the threshold is undecided, so it is `inconclusive`. The A/B test only checks the mechanism with synthetic responses; it is not an effect on real users.

**A human runs this (do not ask Claude Code)**: the acceptance evaluation is done by a human. You are asked for your own operator token (role `model_operator` or `evaluation_owner`). The recorded executor is the id of the authenticated actor, and `--actor` can be omitted (if you give it, it must match the authenticated id). For details see [README §4.5](README.md#45-human-operations-and-the-operator-token).

```bash
uv run factory acceptance --case recommendation_demo --candidate <基準のdigest> --request-id req-recommendation-1 --actor <自分のid>
uv run factory acceptance --case recommendation_demo --candidate <候補のdigest> --request-id req-recommendation-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. Running

### 4.1 Start one candidate directly and try it (no permit needed)

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py recommendation_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 Input and output

Input (one or more items in `records`, at most 256):

```json
{"records":[{"customer_id":"c-demo","country":"United Kingdom","as_of":"2011-11-01T00:00:00Z","k":5,
  "history":[{"invoice_no":"600001","invoice_date":"2011-10-01T10:00:00Z","stock_code":"85123A","quantity":2,"unit_price":2.55},
             {"invoice_no":"600001","invoice_date":"2011-10-01T10:00:00Z","stock_code":"84029G","quantity":1,"unit_price":3.39}]}]}
```

`k` is 1 to 50. `customer_id` and `country` may be null. `history` is at most 5000 rows. History after `as_of` is not used.

An example response (for the **synthetic input** above; it is not evidence of quality):

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"items":["85123A","84029G","82482","84406B","15056N"],"scores":[0.693,0.693,0.529,0.499,0.485],"fallback":"none"}]}
```

`scores` are in non-increasing order. `fallback` is `none` / `unknown_customer` / `no_usable_history`. When the history cannot be used, a substitute such as the popularity order is returned.

### 4.3 Explanation (for diagnosis)

```bash
uv run --frozen python -c "import json,sys; print(json.dumps(json.load(sys.stdin)['records'][0]))" \
    < /tmp/req.json > /tmp/record.json
uv run factory explain local --candidate <CAND> --input /tmp/record.json     # 保存しない。呼び出し側にだけ返す
curl -s -X POST http://127.0.0.1:8101/v1/explain -H 'content-type: application/json' -d @/tmp/req.json
```

The local explanation is the change in rank and score when one basket of the history is removed (up to the latest 10 baskets). An explanation is a diagnosis and is not a basis for causation, pass/fail, or action against an individual.

### 4.4 Deployment (human approval required)

```bash
make demo CASE=recommendation_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

The steps for issuing a permit and `release deploy` are in [README §5 ⑤⑥](README.md#5-common-steps-what-the-commands-in-each-guide-mean). The assignment unit of the A/B test is the **customer**. Produce a skeleton of the plan with `factory abtest template --case recommendation_demo --experiment-id <id> --salt <salt> --starts-at <ISO8601> --ends-at <ISO8601>`, fill in the human values (MDE, guardrails and so on), and then run `factory abtest register <plan_file>` (while the values are undecided, it cannot `start`).

## 5. Cautions during operation

- A/B assignment uses a stable hash per customer, and the assignment, the exposure, the fallback and the outcome are recorded separately. The primary analysis follows the initial assignment (ITT).
- History replay cannot produce counterfactual rewards for policies that were not observed. Recommendation CTR and the like only check the mechanism with a **synthetic response model**, and are distinguished as `simulated`.
- Customer identifiers and purchase histories can be personal information in real operation.

## 6. Stopping

- `make demo` / `factory serve`: Ctrl-C in that terminal.
- The whole factory: `make stop`. After that a human clears the kill switch with `uv run factory resume --reason "<理由>"` (needs an operator token).
- After an abnormal exit: `uv run factory reconcile`.

## 7. Deletion

**A human does this on their own terminal (do not ask Claude Code).** Stop the services first and check the sizes with `du -sh`. The common table of stages and what must not be deleted are in [README §6](README.md#6-deletion-common).

| Stage | What to delete (`recommendation_demo`) | Command | How to restore |
|---|---|---|---|
| 1 | (not applicable) | This case cannot use the experiment loop, so it has no working area | — |
| 2 | Expired records | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | Cannot be restored |
| 3 | Training results `.factory/work/recommendation_demo/` | `rm -rf .factory/work/recommendation_demo` | Regenerate with `pipeline run` |
| 4 | `.factory/data/raw/online-retail` (about 45 MB) and `.factory/data/derived/online-retail` (about 6 MB) | `rm -rf .factory/data/raw/online-retail .factory/data/derived/online-retail` | `make fetch CASE=recommendation_demo` |
| 5 | All of `.factory/` | `rm -rf .factory` | **Cannot be restored (the evidence is lost too)** |

At 45 MB this is the largest fetched data set. Fetching it again needs the network.

After deleting, do the checks of README §6.3 (`fetch --offline`, `lifecycle audit`, `make doctor`).

## 8. Pitfalls of this case

- The customers used for training are at most 500 with `lite`. The catalog and the popularity-order baseline use the assortment of the whole train set.
- Do not include purchases after `as_of` in the history (future leakage).
- An improvement in offline recommendation metrics does not mean an improvement in the CTR or the sales with real users.

## 9. Verification status

| Step | Status | Basis / notes |
|---|---|---|
| `make check` | ◎ | Exit 0 (contents at the time of the check: ruff, mypy, schema, fast tests. Type checking was later replaced by ty, and this step with ty is unverified) |
| `fetch` / `smoke` | ○ | The fetched data exists in `.factory/data`; `smoke` is included in the full regression T05 |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | The M5 run record (the DVC era). Not rerun this time. In M7 `pipeline run` switched to Temporal (on the fixtures of the 6 cases, the output matched the DVC record. J04). Not rerun on this case's real data (for developers: [ADR-0065](../../../../dev/adr/0065-m5-results.md)) |
| `serve` → `/readyz`, `/v1/predict`, `/v1/explain` | ◎ | All three returned 200 with the synthetic input of `scripts/user/case_sample_request.py` |
| `explain local` | △ | ◎ via `/v1/explain` (HTTP). `explain local` is ◎ only for `nlp_demo` |
| Experiment loop (Claude) | △ | `devcompare.SUPPORTED` is only `anomaly_demo` and `forecast_demo` (the refusal was measured with `fraud_demo`; not run for this case) |
| `make demo` (no permit) | ○ | Record of stopping at `waiting_human` (exit 75) |
| Issuing a permit, `release deploy`, `rollback` | △ | **Not a single permit has been issued**. The steps are described from `--help` and the runbooks |
| Deletion (stages 1 to 6) | △ | Not run. Only `lifecycle audit` is ◎ (nothing left, exit 0) |
