<!-- translation-of: docs/design/16-serving-backends.md sha256:0a12be14bbe6d3dffb5688beed58ec07543c999d35a57ad88e37e56df102ad2d -->
> English translation of [docs/design/16-serving-backends.md](../../design/16-serving-backends.md). The Japanese original is canonical; if they differ, the original is right.

# Inference backends per model family and asynchronous inference

> Added on 2026-11-20 (M7, [ADR-0070](../../dev/adr/0070-tabular-models-and-serving-backends.md)). **Implemented as of 2026-11-22** (M01–M03, V01–V04, C03). The rules of synchronous inference are as in [07-serving](07-serving.md). Adoption per model family was decided by measurement (V01, [m7-serving-selection](../../dev/report/m7-serving-selection.md)). The scope not implemented is written in "5 Implementation status" at the end.

## 1. Contract

- `InferenceBackend`: `load(bundle)`, `warmup()`, `predict(batch)`, `info` (library, version, format, thread limit).
- The types of `validate` and `predict` of `Predictor` are not changed. Online, asynchronous and batch use the same `Predictor` (the same backend).
- The candidate (`candidate.v2`) records `inference_backend`, and it is matched against the actual one at load time. If they differ, it is refused. Unregistered backends and arbitrary module paths are refused.
- `candidate.v1` frozen in M5 runs with the `legacy` backend (the current load path), with its prediction digest unchanged.

## 2. Selection per model family

The selection table is `docs/dev/report/m7-serving-selection.md` (V01). Each item has a measured value and its source, or is `not_measured`. The initial estimates (not measured) are as in the table of [ADR-0070](../../dev/adr/0070-tabular-models-and-serving-backends.md).

- For tabular models (sklearn, XGBoost, LightGBM), each library's native inference is the default. Conversion (ONNX and the like) only when measurement showed agreement and a gain.
- For deep learning on images and NLP, PyTorch and ONNX Runtime are measured and chosen between. When ONNX is adopted, custom ops, external data and pickle are refused, and agreement before and after conversion is checked. The rule of not silently continuing a trial that failed on MPS on the CPU is unchanged.
- Serving frameworks (BentoML, MLServer, Triton, Ray Serve, TorchServe, KServe) are not adopted by default (single Mac and loopback; overlap with the existing router, Blue/Green and durable records). Adopting one requires a person's confirmation.

## 3. The group and storage for tabular models

dependency group `tabular` (xgboost, lightgbm). Storage is native format only (XGBoost: UBJSON/JSON, LightGBM: text); pickle and joblib are not written, and loading them is also refused. Preprocessing is a skops Pipeline. The seed, thread count (the profile's limit) and params are fixed. Agreement of prediction digests is claimed only within the same environment on the same machine model. In an environment without the group, it fails with a nonzero exit and a reason code, and does not continue with another model. Installing OS-side dependencies (OpenMP and the like) is done by a person (doctor detects them).

## 4. REST, asynchronous and batch

| Path | Entry point | Substance | Rules |
|---|---|---|---|
| Synchronous | `POST /v1/predict` (existing) | router → worker (backend) | Responds after making the inference record durable. 503 if that is impossible |
| Asynchronous (job) | `POST /v1/jobs` → 202 and job id, `GET /v1/jobs/{id}`, `DELETE /v1/jobs/{id}` | Temporal workflow → inference through the router | Idempotency key. Cancellation and expiry remain in the state. Limits on concurrent jobs, input size and retention period. Content is not left in logs; only digests and references. One job completes within one release |
| Batch | `factory batch` (existing) / workflow | activity per chunk | Checkpoints, row IDs and atomic commit of the manifest. Rows are not duplicated or lost on resume |

The results of the three paths agree for the same input (this is checked). No separate model is kept resident for asynchronous inference (at most 2 running models).

## 5 Implementation status (2026-11-22)

- Implemented: the `InferenceBackend` contract, the backend kinds (`sklearn`, `xgboost`, `lightgbm`, `numpy`, `torch`, optional `onnxruntime`, `legacy`), recording and matching of `inference_backend` in `candidate.v2` (refused if they differ), dependency group `tabular` (native storage), the fraud_demo and forecast_demo booster candidates, `/v1/jobs` (only on a serving worker with `--jobs on`), and the batch workflow.
- Not implemented and limits: the CLI `factory candidate freeze --model xgboost|lightgbm` does not pass the workflow provenance and so is refused with `provenance_missing` (booster candidates can be frozen as `candidate.v2` only through the Python API). Serving frameworks are not adopted (not measured; a design decision). TF-IDF + LogReg was not measured and so remains `legacy`. ONNX is not the default (optional). The ONNX conversion tests have not been run in the lock environment. Agreement on x86_64 (Intel Mac) and across machine models is unverified. Boosters run only in a process that has not imported torch (training after the import crashes; [m7-spike](../../dev/report/m7-spike.md) S2-33).
