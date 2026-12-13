<!-- translation-of: docs/user/guides/cases/vision.md sha256:41377c2db2b2686a246ce886d8f7ab79a2e806bec08b54c8587e7b1970078586 -->
> English translation of [docs/user/guides/cases/vision.md](../../../../user/guides/cases/vision.md). The Japanese original is canonical; if they differ, the original is right.

# vision_demo: guide for 10-class classification of clothing images (setup → run → delete, with Claude Code)

The common prerequisites, the meaning of the commands and the approach to deletion are in the [README](README.md). This document holds **the values and cautions specific to the `vision_demo` case**. The verification status is in the [table at the end](#9-verification-status) (◎ run this time, ○ record of an earlier run, △ description not run).

## 0. Key points of this case

| Item | Content |
|---|---|
| Subject | Classify a 28×28 grayscale image into 10 kinds of clothing |
| Data | Fashion-MNIST (train 60,000 / test 10,000, MIT). `lite` trains the 3 models on the same stratified subset of 2,000 images. The official test set is for acceptance |
| Models (names passed to `--model`) | `baseline` (linear classification of pixels), `cnn` (small CNN, the default), `mobilenet` (transfer learning from the public MobileNetV3) |
| Primary metric | macro-F1 (primary), accuracy and per-class Recall (secondary) |
| Input → output | PNG (base64, 16,384 bytes or less) → `label` (0 to 9), `score_0` to `score_9` |
| Claude Code experiment loop | **None** (`case_not_supported`) |
| Result in this environment (M5, `lite`) | Baseline macro-F1 0.798, `cnn` 0.630, so `inconclusive` (threshold undecided) → **keep the status quo**. Load p95 17.9 ms, 5xx 0 |
| Waiting for a human decision | The evaluation threshold |

## 1. Setup

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=vision_demo         # ネットワーク：画像は公開サイトから（約 29 MB）、backbone は Hugging Face の `timm/mobilenetv3_small_100.lamb_in1k` から（約 10 MB）
uv run factory data split --case vision_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=vision_demo
```

- The MobileNetV3 weights are fetched at a pinned revision and digest, and their manifest is checked before use (`trust_remote_code` is not used).
- Where things are stored after fetching, with approximate sizes (in this environment): `.factory/data/raw/fashion-mnist` about 29 MB, `.factory/models/mobilenetv3_small_100` about 10 MB, `.factory/work/vision_demo` about 108 MB
- `make smoke` is an end-to-end check on small fixed data; it does not look at model quality.

## 2. Asking Claude Code

Start `claude` in the project and ask as follows (the common cautions are in [README §4](README.md#4-using-claude-code-common)). Below are templates for how to write the request; they carry no commands and state the goal, the constraints to keep and what to report in sentences (the commands are in the CLI (auxiliary) of § 3). **Template (an example of how to write it) — the response of Claude Code is not guaranteed (unverified unless there is a record of a real Claude run)**

**Setup**

> Template: Following this project's working rules, set up the clothing image classification case with the small resource setting (lite). Run the diagnosis, the environment setup, the data fetch, the data check and split, the fast check and the small end-to-end check one step at a time, and report whether each step succeeded or failed, with the elapsed time, in a table. Do not write a failure as a success; show the cause. Do not put image bytes or base64 into the conversation (only aggregate values). Ask me before running a step that uses the network.

**From training to evaluation**

> Template: Train the pixel linear-classification baseline and the small CNN comparison model for the clothing image classification case, freeze each as a candidate, and note its identifier (digest). Report the dev evaluation (the main metric values and the comparison with the baseline). Acceptance evaluation is done by a human, so do not run it. Acceptance is limited to 2 candidates per request, so do not redo it. Inconclusive and keeping the status quo are normal results, so do not change thresholds or contracts to make it pass.

**Checking the results**

> Template: Read the results of training and freezing the clothing image classification case, and report whether each step ran to the end, whether the lineage of each frozen candidate can be traced without gaps, and how the dev values of the main metric (macro-F1) compare with the baseline. Add that dev values can be optimistic because they may include values chosen by a search. Do not write that it passed or that it may be deployed. If an evaluation report already exists, summarize its verdict and reason codes and do not change the verdict or the thresholds.

**The experiment loop cannot be used.** Running the experiment loop for vision_demo is refused with `case_not_supported` (exit 64) because there is no dev comparison yet. The candidate parameters that can be tuned are ``train.cnn.epochs`・`batch_size`・`lr`・`hflip_p`、`train.mobilenet.epochs`・`lr`・`weight_decay``. To try a change, either a human decides the values in `pipelines/vision_demo/params.yaml`, or you have Claude Code produce a **proposed change and its reasons** in an interactive session and a human decides whether to adopt it (do not change the evaluation criteria or the contracts).

## 3. Training, candidate freeze, evaluation

The following commands show, as the CLI (auxiliary), what Claude Code runs for the request above, except the acceptance evaluation.

```bash
uv run factory pipeline run --case vision_demo

uv run factory candidate freeze --case vision_demo --model baseline \
    --request-id req-vision-1 --reservation-id res-vision-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case vision_demo --model cnn \
    --request-id req-vision-1 --reservation-id res-vision-cand       # → CAND
```

`pipeline run` trains all 3 models (CPU training with `torch`, `torch_threads: 2`). This case has the heaviest training, so **do not run it in parallel with other cases**. If you want to freeze and compare `mobilenet` (30 epochs), use `--model mobilenet`.

How to read the output (the primary metric of `vision_demo` is macro-F1):

- Even if `verdict` is `pass`, it is not a deployment permit. The main reason for `inconclusive` is `threshold_pending` (the threshold is waiting for a human decision).
- If the comparison candidate **does not beat the baseline, the status quo is kept**. In this environment `cnn` (0.630) was below the baseline (0.798) (`cnn` is the 1-epoch `lite` setting). Keeping the status quo is a normal result.

**A human runs this (do not ask Claude Code)**: the acceptance evaluation is done by a human. You are asked for your own operator token (role `model_operator` or `evaluation_owner`). The recorded executor is the id of the authenticated actor, and `--actor` can be omitted (if you give it, it must match the authenticated id). For details see [README §4.5](README.md#45-human-operations-and-the-operator-token).

```bash
uv run factory acceptance --case vision_demo --candidate <基準のdigest> --request-id req-vision-1 --actor <自分のid>
uv run factory acceptance --case vision_demo --candidate <候補のdigest> --request-id req-vision-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. Running

### 4.1 Start one candidate directly and try it (no permit needed)

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py vision_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 Input and output

Input (one or more items in `records`, at most 256):

```json
{"records":[{"image_png":"<28x28 グレースケール PNG の base64>"}]}
```

The PNG is a 28×28 8-bit grayscale image, 16,384 bytes or less after base64 decoding. `scripts/user/case_sample_request.py vision_demo` generates a synthetic PNG.

An example response (for the **synthetic input** above; it is not evidence of quality):

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"label":8,"score_0":0.220,"score_1":0.0006,"…":"score_9 まで"}]}
```

`label` is the Fashion-MNIST class number: 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot. The sample is **a generated stripe pattern**, not a real clothing image, so `label` has no meaning.

### 4.3 Explanation (for diagnosis)

```bash
uv run --frozen python -c "import json,sys; print(json.dumps(json.load(sys.stdin)['records'][0]))" \
    < /tmp/req.json > /tmp/record.json
uv run factory explain local --candidate <CAND> --input /tmp/record.json     # 保存しない。呼び出し側にだけ返す
curl -s -X POST http://127.0.0.1:8101/v1/explain -H 'content-type: application/json' -d @/tmp/req.json
```

The local explanation is the drop in the probability of the predicted class when a 4×4-pixel patch (49 of them) is set to 0. The image itself is not stored; the record keeps only the patch positions, the scores and the digest. An explanation is a diagnosis and is not a basis for causation, pass/fail, or action against an individual.

### 4.4 Deployment (human approval required)

```bash
make demo CASE=vision_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

The steps for issuing a permit and `release deploy` are in [README §5 ⑤⑥](README.md#5-common-steps-what-the-commands-in-each-guide-mean). The evaluation threshold is undecided, and the candidate does not beat the baseline, so in this environment this is not a situation in which to issue a permit.

## 5. Cautions during operation

- Input images are not stored as content in the service record either (only an access-restricted input reference and a summary of the features).
- On the human review screen, the image itself is shown **only to the reviewer**. Do not save or copy the screen.
- The input distribution (pixel statistics) is watched by drift detection.

## 6. Stopping

- `make demo` / `factory serve`: Ctrl-C in that terminal.
- The whole factory: `make stop`. After that a human clears the kill switch with `uv run factory resume --reason "<理由>"` (needs an operator token).
- After an abnormal exit: `uv run factory reconcile`.

## 7. Deletion

**A human does this on their own terminal (do not ask Claude Code).** Stop the services first and check the sizes with `du -sh`. The common table of stages and what must not be deleted are in [README §6](README.md#6-deletion-common).

| Stage | What to delete (`vision_demo`) | Command | How to restore |
|---|---|---|---|
| 1 | (not applicable) | This case cannot use the experiment loop, so it has no working area | — |
| 2 | Expired records | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | Cannot be restored |
| 3 | Training results `.factory/work/vision_demo/` | `rm -rf .factory/work/vision_demo` | Regenerate with `pipeline run` |
| 4 | `.factory/data/raw/fashion-mnist` (about 29 MB) and `.factory/models/mobilenetv3_small_100` (about 10 MB) | `rm -rf .factory/data/raw/fashion-mnist .factory/models/mobilenetv3_small_100` | `make fetch CASE=vision_demo` |
| 5 | All of `.factory/` | `rm -rf .factory` | **Cannot be restored (the evidence is lost too)** |

`.factory/work/vision_demo`, at about 108 MB, is the largest working area (stage 3). The bundle of a frozen candidate includes the backbone, so `serve` still works after the model is deleted. Creating a new candidate (training, freeze) requires fetching it again.

After deleting, do the checks of README §6.3 (`fetch --offline`, `lifecycle audit`, `make doctor`).

## 8. Pitfalls of this case

- The official test set is **for acceptance**. Do not use it for training or tuning (only the evaluator reads it).
- The 1-epoch `cnn` is the `lite` setting and does not show the upper limit of accuracy.
- An image with a different input size or format is refused with 422.

## 9. Verification status

| Step | Status | Basis / notes |
|---|---|---|
| `make check` | ◎ | Exit 0 (contents at the time of the check: ruff, mypy, schema, fast tests. Type checking was later replaced by ty, and this step with ty is unverified) |
| `fetch` / `smoke` | ○ | The fetched data exists in `.factory/data`; `smoke` is included in the full regression T05 |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | The M5 run record (the DVC era). Not rerun this time. In M7 `pipeline run` switched to Temporal (on the fixtures of the 6 cases, the output matched the DVC record. J04). Not rerun on this case's real data (for developers: [ADR-0065](../../../../dev/adr/0065-m5-results.md)) |
| `serve` → `/readyz`, `/v1/predict`, `/v1/explain` | ◎ | All three returned 200 with the synthetic input of `scripts/user/case_sample_request.py` |
| `explain local` | △ | ◎ via `/v1/explain` (HTTP). `explain local` is ◎ only for `nlp_demo` |
| Experiment loop (Claude) | △ | `devcompare.SUPPORTED` is only `anomaly_demo` and `forecast_demo` (not run for this case) |
| `make demo` (no permit) | ○ | Record of stopping at `waiting_human` (exit 75) |
| Issuing a permit, `release deploy`, `rollback` | △ | **Not a single permit has been issued**. The steps are described from `--help` and the runbooks |
| Deletion (stages 1 to 6) | △ | Not run. Only `lifecycle audit` is ◎ (nothing left, exit 0) |
