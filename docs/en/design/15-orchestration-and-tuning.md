<!-- translation-of: docs/design/15-orchestration-and-tuning.md sha256:95cf806bbb52dd128668a2d52c406a45ec87362e9dfac6b42066f31f8b0c2670 -->
> English translation of [docs/design/15-orchestration-and-tuning.md](../../design/15-orchestration-and-tuning.md). The Japanese original is canonical; if they differ, the original is right.

# Pipeline execution (Temporal) and parameter search (Optuna)

> Added on 2026-11-20 (M7, [ADR-0067](../../dev/adr/0067-m7-plan.md), [ADR-0068](../../dev/adr/0068-temporal-orchestration.md), [ADR-0069](../../dev/adr/0069-optuna-tuning.md)). **Implemented as of 2026-11-22** (J01–J05, V04, N01–N03, Q05). Pipelines are executed by Temporal, and DVC was retired (J04). The current column of [03-stack](03-stack.md) will be updated after the stack documents are reorganised. This document is the implemented specification; the scope not implemented is written in "7 Implementation status" at the end. Values that were not measured are not written.

## 1. Division of roles

| Owner | Responsibility | Canonical source |
|---|---|---|
| Temporal (workflow, activity) | order of stages, waiting, cancellation, resumption, execution history | the execution history (not the canonical audit source) |
| Factory controller (SQLite control ledger) | budget, approval, permits, state transitions, outbox | **control ledger** |
| stage cache | deciding to re-run only the stages that changed | the control ledger and the manifest in `.factory/work` |
| MLflow | experiments and Registry | MLflow (dedicated SQLite) |
| Optuna | choosing a point within the range | a working study (the canonical source is typed JSON in the control ledger) |

Responsibility for retries is not duplicated. Training, evaluation and deployment activities are not retried automatically.

## 2. Pipeline definition

- `pipelines/<case>/pipeline.yaml` (`pipeline.spec.v1`) declares the stages (validate, split, features, train, predict_dev), dependencies, params and the inputs of the cache key. The generic `CasePipelineWorkflow` interprets it.
- Stage processing is the existing `pipelines/stage.py`. The activity runs it as a supervised subprocess (wall time, RSS, cancellation, isolation of artifacts). One training at a time.
- **cache key** = the stage's code digest, params digest and input digest. The same key is recorded as a cache hit and is not reported as a new training. The granularity is almost the same as the old DVC but not exactly the same (a change in feature params or values re-runs `predict_dev` unnecessarily, and when an output was deleted it is retrained rather than restored; chapter 7).

## 3. Idempotency, state and stopping

- workflow id = an idempotency key made from the digest of the case, inputs and params. A retransmission with the same id returns the same workflow, and different content is the equivalent of 409. Training is not started twice.
- The results of activities are written to the control ledger through an idempotent outbox. `factory reconcile` matches the jobs in the control ledger against the workflow states and classifies them by cause. Training is not restarted automatically.
- `make stop` cancels the workflow, delivers SIGTERM → grace period → SIGKILL to the subprocesses, isolates the artifacts and settles the budget (the reservations of jobs cancelled by stop). The reservations of jobs that became `lost` because a worker or child process died stay `reserved`, and are counted until a person releases them (finding F1). `resume` resumes from where it left off and does not re-run stages with a cache hit.
- Workflows are written deterministically (no time, randomness or I/O). There is a replay check.

## 4. Payloads and security

The inputs, outputs and exceptions of workflows and activities are references and digests only. Raw SMS, images, customer histories, evaluation labels and secrets are not carried. The fields allowed by the types are fixed, and huge payloads are refused. The dev server is started on `127.0.0.1` only, and the persistent DB is placed in `.factory/temporal/`. The binary of a pinned version is fetched by `setup`, and its checksum, licence and revision are recorded in the asset ledger. The dev server is not for production and has no HA or fault tolerance.

## 5. Batch and asynchronous inference

Batch inference (J05) is an activity per chunk. Chunk checkpoints, row IDs and the atomic commit of the manifest are as in [07-serving](07-serving.md). Asynchronous inference (V04) is an activity that infers through the router, and keeps the rules for release, assignment, durable records, and at most 2 running models.

## 6. Parameter search (Optuna)

- The search space is inside the ranges of each case's `TUNABLES` (`loops/experiment/scope.py`). Values owned by people, forbidden columns, the target, labels and IDs cannot be included. Widening a range needs a new version of the contract.
- The objective function is the primary metric on the validation split inside the training data (recomputed by the evaluator). It does not touch the acceptance data.
- One trial = one training = consumption of the profile's trial limit (lite 3, standard 8, extended 12). The limit is not changed for the search. Stopping (3 times without improvement, the limit, cancellation) is decided by the controller.
- The sampler and seed are fixed in the contract. Reproduction of the trial sequence is checked only for sequential execution.
- The study is a working store in a dedicated SQLite (`.factory/tuning/`) and does not use pickle. The results are written to the control ledger as typed JSON.
- A trial is not a candidate. After the search one candidate is frozen, and acceptance keeps the rules of one run per candidate, two candidates per request, and ten candidates in total on the same holdout. The search does not consume the holdout.
- **A dev value chosen from many trials is optimistic.** This is always stated in the Model Card and on screen, and a dev value is not reported on its own as an achievement. The effect is judged only from the result of acceptance evaluation.

## 7 Implementation status (2026-11-22)

- Implemented: the Temporal dev server (loopback only, persistent DB, `factory temporal start｜stop｜status`), `CasePipelineWorkflow` and stage activities (`maximum_attempts=1`), the stage cache, the Temporal path of `factory pipeline run`, retirement of DVC (deletion of `dvc.yaml`, `dvc.lock` and `.dvc/`), the batch workflow (`factory batch submit`), `/v1/jobs` (`--jobs on`), and Optuna search (`factory tune run｜status｜records｜report`).
- Not implemented and limits: the search targets only anomaly_demo and forecast_demo (other cases give `case_not_supported`, exit 64). There are no parallel trials. Only the fraud_demo and forecast_demo booster candidates have candidate.v2 provenance (workflow id and stage cache key); the other candidates are `candidate.v1` (`dvc_lock=None`). A stage whose output was deleted is retrained rather than restored as with DVC. There is no CLI to clear the owner_dead mark (only the experiment loop's controller clears it, with audit). There is no path that checks for corruption of the Temporal DB before start-up.
- Findings: F1–F11 in [m7-measurements](../../dev/report/m7-measurements.md) are unresolved, as things for a person to decide (releasing the budget reservations of lost jobs, reconcile waiting for orphans, the scope of detecting missing history, and so on).
