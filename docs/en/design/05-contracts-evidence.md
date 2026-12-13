<!-- translation-of: docs/design/05-contracts-evidence.md sha256:a65729a948450430d2ec257ea68ec5c56af3ed49e18ba30ef8015a8a36bba1f5 -->
> English translation of [docs/design/05-contracts-evidence.md](../../design/05-contracts-evidence.md). The Japanese original is canonical; if they differ, the original is right.

# Contracts, evidence and lineage

> Split out of CLAUDE.md §6 (2026-11-14). Part of the canonical source of the purpose and constraints; the summary is in CLAUDE.md.

Six kinds of contract are validated with Pydantic and JSON Schema: business (purpose, loss, forbidden uses), data (columns, labels, time, rights), experiment (hypothesis, search space, budget), evaluation (metrics, splits, improvement margin, slices), deployment (SLO, compatibility, recovery), and autonomy (actors, operations, stops, destinations). Unknown values are given `unknown` together with an owner and a resolving task, and only the operations that depend on them are stopped.

The main deliverables are separated as follows.

| Deliverable | Required content and invariants |
|---|---|
| `DataManifest` | source/license, file digests, schema, row ID, split, transformations, meaning of times, excluded rows and reasons |
| `TrialSpec` / `RunRecord` | falsifiable hypothesis, baseline, change, seed, budget reservation, input references, device, actual cost, failure classification |
| `CandidateManifest` | source snapshot, uv.lock, DVC lock, digests of data/split/transformations/model/input-output schema, run ID, environment, inference settings |
| `EvaluationReport` | target candidate, digests of the evaluation contract/evaluator/data, comparison target, metrics, CI, slices, counts, pass/fail/inconclusive |
| `ReleasePermit` | candidate and evaluation evidence, deployment target, expected current release, approving actor, expiry, revocation state |
| `ReleaseManifest` | numeric model version, candidate bundle, preprocessing, settings, Blue/Green slot, route generation, recovery target |
| `PredictionEvent` | prediction/request ID, task, model/candidate/release, route generation, assignment, input reference, output, latency, status, event time |
| `FeedbackEvent` | prediction ID, label, source, observed/recorded time, reviewer, version, correction target, maturity state |

The candidate is frozen first, the evaluation report references the candidate digest, and the release permit references both. Circular digests are not created. The canonical JSON, the file-enumeration rules and what SHA-256 is computed over are fixed. Changes are added as new versions. Loss of reproducibility caused by deleted rows or expiry is also kept in the ledger.

References to contracts, candidates, evaluations and releases are attached to OpenLineage Job/Run/Dataset as extension facets. The model provenance in MLflow alone is not treated as giving the complete lineage. It is checked that both `prediction → release → candidate → run → split → raw data` and `feedback → review → 新しいsnapshot → 次のrun` can be traced in both directions. [OpenLineage object model](https://openlineage.io/docs/spec/object-model/)

**Contract versions added in M7 (implemented, C03)**: a new version `candidate.v2` was added to `CandidateManifest` (the inference backend record `inference_backend`, and the pipeline provenance = workflow id, stage cache key, code digest; it has no `dvc_lock`). Experiment contract v2, `pipeline.spec.v1` and `trial.v2` were also added as versions. The v1 documents, schemas and digests were not changed, and candidates frozen in M5 can still be validated as v1. Only the fraud_demo and forecast_demo booster candidates are `candidate.v2` with provenance; the others remain `candidate.v1` ([m7-results](../../dev/report/m7-results.md) chapter 4).

**Versions added in M17 (implemented in V08 and V09, `tasks/V08.yaml`, `tasks/V09.yaml`)**:

- A new version of `CandidateManifest`, `factory.candidate/v3`: the open case id (its shape and reserved names), the device, the execution target (`local`, `container` with the image's content digest, or `remote` with an endpoint id in the shape of a name), and plugin references (id, kind, distribution digest). v1 and v2 are unchanged. Only `parse_candidate_any` (`contracts/registry.py`), which reads every version, reads v3; the readers for acceptance, freezing and deployment read v1 and v2 and refuse v3 explicitly. There is also no production path that creates a v3 candidate yet.
- Version 3 of the stage cache key (`factory.stage-cache.key/v3`): the environment facts now include the OS and architecture, and for a container run also the digest of the execution target, which carries the image's content digest. Records from the local macOS, from a container and from another image never match each other. Every earlier record misses (`key_changed`), and the provenance check of frozen candidates (the digest of `uv.lock`) no longer matches from now on (accepted).
- Record of changes to pinned files: the checks that pin bytes (I10, I11, P05, P07, P08) accept a change only when it matches the exact sha256 recorded, with its task and the human decision, in the protected path `contracts/pins/accepted-changes.yaml`. `tests/unit/test_accepted_pins.py` checks the table, and a stale entry fails. `uv.lock` is not in this table; I10 keeps the history of its accepted digests ([ADR-0084](../../dev/adr/0084-m17-versioned-changes.md), [m17-results](../../dev/report/m17-results.md)).
