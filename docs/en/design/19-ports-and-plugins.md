<!-- translation-of: docs/design/19-ports-and-plugins.md sha256:6713afefcbaafadf6361edf49d13aed53cad2caa703e00683f772118edb686d9 -->
> English translation of [docs/design/19-ports-and-plugins.md](../../design/19-ports-and-plugins.md). The Japanese original is canonical; if they differ, the original is right.

# 19. Ports, adapters and plugins (abstracting the execution environment and ML libraries)

> **This document is a specification and does not claim an implemented state.** Written on 2026-11-30 based on [ADR-0079](../../dev/adr/0079-ports-adapters-plugins.md). The canonical source of the implementation status is `tasks/<ID>.yaml` and `tasks/evidence/<ID>.json`. The names (package, class, method) are proposals, to be checked and corrected at implementation time.

## 1. Purpose, and what is separated

Core functions, peripheral functions, ports for external connections and plugin functions are separated, so that each is loosely coupled and can be developed and checked independently. The aim is that execution environments (the local Mac, containers, cloud) and ML libraries can be added without changing the core.

| Category | Role | Current packages (approximate) |
|---|---|---|
| kernel | contracts and canonicalisation. Depends on nothing | `contracts`, `canonical` |
| domain (core) | meaning of the control ledger, budget, approval decisions, evaluation, lineage | `control`, `policy`, `evaluation`, `lineage`, `objects`, `snapshot`, `paths` |
| application | assembling procedures | `pipelines`, `orchestration`, `tuning`, `release`, `runtime`, `serving`, `batch`, `abtest`, `approval`, `feedback`, `labeling`, `monitoring`, `explain`, `lifecycle` |
| ML (case, backend) | cases and inference backends | `cases`, `backends`, `tabular`, `data`, `skops_io` |
| Peripheral | display, reports, diagnosis, quick verification | `console`, `quick`, `report`, `obs`, `bench`, `isolation`, `cli`, `tracking`, `doctor` |
| Development | not imported by the product | `harness`, `testing`, part of `loops`, `spike` |

## 2. Layers and the direction of dependencies

```text
kernel ← domain ← application → ports ← adapters / plugins
CLI・console は入口。adapter を import するのは composition root だけ。
```

- New locations (proposal): `src/mlops_factory/ports/` (depends only on the standard library, pydantic, `contracts` and `canonical`), `src/mlops_factory/adapters/local/` and `adapters/<vendor>/`, `src/mlops_factory/composition.py`, `src/mlops_factory/plugins/` (manifest, host, conformance tests); third-party plugins go in `plugins/<name>/` at the root (with their own environment and lock).
- Current files are not moved. Adapters start by wrapping the current implementations.
- Boundary checks: a table of layers, an allow-list with reasons (entries that are no longer used fail), an upper limit on the number of cycles (changed only in the decreasing direction), vendor SDKs only in `adapters/<vendor>/` and plugins, ML libraries only in the named packages, and ports are pure (they hold no implementation).

## 3. List of ports

| Port | Main operations (proposal) | Current implementation |
|---|---|---|
| ObjectStore | `put(files, meta) -> digest`, `verify(digest)`, `materialize(digest, dir)`, `exists` | `objects.py` (the digest scheme is not changed) |
| StateStore (jobs, budget, audit, outbox) | `submit`, `transition(expected_version)`, `request_cancel`, `reserve/settle/release`, `record/verify_chain`, `put/pending/done` | `control/ledger.py`, `budget.py` (port only; no remote implementation is built) |
| Orchestrator | `start(plan, key) -> handle`, `describe`, `cancel(reason)`, `result` | `pipelines`, `orchestration` (Temporal) |
| ComputeRunner | `submit(operation, input digests, env digest, limits, token)`, `poll`, `cancel(grace)`, `collect`, `reap` | `control/executor.py` (not edited) |
| ExperimentTracker | `ensure_experiment/run`, `record`, `get_run`, `find_runs` | `tracking` (MLflow) |
| ModelRegistry | `ensure_version(key)`, `get(name, n)`, `set/resolve_alias` | `AliasRegistry` in `release` |
| ServingTarget | `start`, `find`, `ready`, `stop`, `switch_route(expected_generation)` | `release/slots.py`, `runtime/router.py` |
| DataSource | `resolve(asset)`, `fetch(spec, dir, limits) -> digests` | `data/fetch.py` |
| SecretProvider | `get(ref, purpose) -> 直列化できないsecret` (used only by adapters; not passed to child processes) | the operator's file (the holdout and permit keys stay local) |
| AgentProvider | `probe`, `run(request)`, `cancel(call)` | `harness/claude_adapter.py` ([design 20](20-agent-interfaces.md)) |

Promises of every port: a time limit, no double execution on a retransmission of the same request, a way to check when the response was lost, cancellation, and refusal of corrupted bytes. Values are returned in closed types, and vendor exceptions are turned into port exceptions.

## 4. Plugins

- **manifest** (data only; read without importing): id, version, API version, kind (backend, case, storage, compute, agent), supported tasks and formats, device, whether network is needed, determinism, isolation requirements, execution environment (`environment`: `stdlib` (default) or `project`; V06, [ADR-0083](../../dev/adr/0083-plugin-project-environment.md)), and the digest of the distribution. `environment` is not included in the digest when it is the default `stdlib` (the digests of manifests from before V06 do not change). `project` is included in the digest, so switching it redoes the approval of the human allow-list.
- **Discovery and permission**: even if found through the entry point group `mlops_factory.plugins`, only ids and distribution digests on the allow-list held by a person are loaded. The allow-list is placed under `contracts/` (a protected path).
- **Execution**: a separate process (`python -I -S -B`), an allow-list of environment variables, and hand-over through files (JSON, Parquet, npz). pickle, joblib, `trust_remote_code`, and loading module names written in the candidate's data are not used.
- **Execution environment**: the default path of a `stdlib` plugin is the standard library only. For a `project` plugin, the host adds one entry after the standard library: the site-packages of the factory's pinned environment (the venv of the main `uv.lock`), derived from the host's own interpreter (not taken from the manifest or environment variables; only inside the venv and only with the same interpreter as the host; if it cannot be prepared, it is refused before loading). The child keeps `-S`, so `.pth` files in that directory do not run automatically, and the factory's own package (the editable `.pth`) is not on the default path. **This is a default path, not an enforcement**: the child is a process of the same OS user with no sandbox, and if the plugin itself calls `site.main()` or `site.addsitedir()`, in either environment it can read whatever that interpreter can read, including the factory's packages. The control is that a person puts reviewed code on the allow-list by digest.
- **Remaining limits (implementation of P09 and independent review, 2026-12-03)**: the plugin's child process runs as the same OS user as the main body, so it can read the user's files, keys, `.factory`, the control ledger and MLflow, open sockets, and touch other processes of the same user. `network` in the manifest is a declaration, not a block. A child process that escapes its session, environment and working directory altogether can be missed in the interval between monitoring checks. The `.pth` of a distribution installed in a venv is executed at interpreter start-up, so the child is started with `-I -S -B`, discovery is limited to explicit locations outside `sys.path`, and distributions that have a `.pth` in `RECORD` are refused (there is no automatically run `.pth`. The plugin's default path is the standard library only for `stdlib`, and also the site-packages of the factory's pinned environment for `project`. Both are defaults, not enforcement: see "Execution environment" above). For Parquet and npz, only the metadata and the header of each member are checked. As long as there is no OS sandbox, these cannot be removed.
- **Evidence**: the source snapshot does not include `site-packages`, so when a candidate uses a plugin, the plugin's id and distribution digest are put in the candidate's contract (a new version; M17). Until then, plugins are limited to the dev-only path (quick) and are not used for acceptance evaluation.

## 5. What stays local

Acceptance evaluation and the holdout labels, the operator's keys, issuing and revoking permits and :8200, the canonical control ledger, the budget and the kill switch, freezing candidates and verifying digests, and the console without authentication. External components return bytes and digests, which are re-verified locally.

## 6. Checks

- One conformance test is made per port, and the same test is applied to the fake implementation, local, and vendor (a fake transport). It includes timeouts, lost responses, double submission, cancellation and corrupted bytes.
- Real-cloud tests use the `network` marker and are run by a person. A skip is not a success. Until there is a record from a real cloud, cloud support is described as "unverified".
- The cloud proof has two stages: storage (V07 of M16: an S3-compatible ObjectStore) and execution (V12 of M17: a remote ComputeRunner; assumes Linux execution).
- That local behaviour does not change is confirmed by golden tests (for example, the stage cache keys do not change).

## 7. What a change invalidates (handled together in M17)

| Change | What is invalidated |
|---|---|
| Files in `code_deps` of `pipeline.yaml` (82, including `uv.lock`) | stage cache keys. Retraining and `provenance_mismatch` |
| The evaluator's component files (16) | the evaluator digest pinned to the holdout (re-pin by the evaluation_owner) |
| (From V11 of M17) the component files of evaluator version 2 (16; not including `serving/loader.py` and `interfaces/predictor.py` for loading candidates) | Same as above. A change to candidate loading invalidates only the acceptance of that candidate, through matching against the per-candidate snapshot |
| case packages, `serving/loader.py`, `interfaces/predictor.py` | acceptance of frozen candidates (M5 candidates have already been refused since M7) |
| modules pinned by recommendation_demo | refused even at loading (serving) |
| the schema of contract v1 (which embeds the enumeration of cases) | a new version is needed |

## 8. What was decided in implementing M14 (2026-12-04)

The canonical source of the state is `tasks/P02.yaml` to `tasks/P09.yaml` and `tasks/evidence/`. This section describes the shape decided in the implementation, and the reasons for the places left as they were.

- **What was placed**: `ports/` (the 10 ports of §3), `adapters/local/` (ObjectStore, DataSource, SecretProvider, ComputeRunner, ExperimentTracker, ModelRegistry, Orchestrator, ServingTarget), and `composition.py` (the only place that imports adapters; assembling them does not import MLflow or Temporal). StateStore and AgentProvider have only the port and a fake implementation; no local adapter was built.
- **Users moved to ports**: `factory fetch` (DataSource) and quick's records (ExperimentTracker). `quick.guard` and `lineage.freeze` dropped out of the list of direct users of Temporal, because the components that read the control ledger no longer load Temporal (the control-ledger activities were moved to `orchestration/worker.py`; the activity names are the same, and recorded histories can be replayed).
- **Users left as they were, and why**:
  - Importing `composition` from the application layer (`runtime`, `release`, `approval`, `orchestration.cli`) would exceed the upper limit on package cycles (P02). Creating a separate injection port is handled in M17.
  - Case packages are byte-pinned, so they use `tracking/mlflow_adapter.py` directly. Therefore one layer exception `adapters` → `tracking` remains (until M17 lifts the pinning).
  - Cancellation in `console.actions` is not moved to a port (because the response text and the result of a second cancellation would change).
  - The remaining places are in the list with reasons in `tests/unit/test_p02_layer_boundaries.py` (5 direct uses of MLflow, 6 direct uses of Temporal), and the list can only be changed in the decreasing direction.
- **What was decided about the meaning of ports**:
  - In the Orchestrator, a run for which cancellation was requested is `cancelled` (if the last stage finishes at the same time, the copy in the control ledger can become `succeeded`; budget settlement is not done from the port's state). A `start` with the same key does not create a second run while Temporal keeps the history.
  - A call that exceeded its time limit can continue in a thread inside the adapter (the result is treated as unknown, and a retransmission is idempotent).
  - The ExperimentTracker adapter keeps using whichever of server or file it chose on the first call.
  - The name of the exception recorded when quick's recording fails is the same as before the ports were introduced (for example, `TrackingConflict`).
- **What was not confirmed**: the Orchestrator conformance test was run with a small workflow for testing (the pipeline workflow itself was given only the equivalence check). The ServingTarget conformance test was run with a stand-in for the worker (the real worker is confirmed by `tests/integration/test_runtime_releases.py`).

## 9. What was decided in implementing M16 and M17 (2026-12-05)

The canonical source of the state is `tasks/V05.yaml` to `tasks/V12.yaml` and `tasks/evidence/` (all done). The canonical source of the result of M17's full regression is `tasks/T17.yaml`. The decisions are [ADR-0083](../../dev/adr/0083-plugin-project-environment.md) and [ADR-0084](../../dev/adr/0084-m17-versioned-changes.md), and the results are [m16-results](../../dev/report/m16-results.md) and [m17-results](../../dev/report/m17-results.md).

- **S3-compatible ObjectStore (V07)**: `src/mlops_factory/adapters/s3/`. It uses no SDK; the signing (SigV4) and HTTP are the standard library. Content-addressed and immutable, it puts the manifest last and re-verifies fetched bytes locally by digest. It is chosen in the composition root's settings (`kind: s3` in `.factory/operator/object_store.yaml`); the default stays local. Credentials are received by name from the SecretProvider and never appear in records, logs or child processes. There is no production code that uses the ObjectStore port yet (freezing candidates and the like use `objects.py`). A real connection (HTTPS, real S3) is unverified.
- **Remote ComputeRunner (V12)**: `src/mlops_factory/adapters/remote/`. A generic HTTP JSON service (no SDK). The control ledger, budget, kill switch and permits stay local, and the remote only executes. Outputs are fetched by digest and re-verified locally before `succeeded` is recorded. A job that `factory reconcile` made `lost` is also recovered, through the owner record placed in the control ledger. It is chosen in the settings (`kind: remote` in `.factory/operator/compute_runner.yaml`). Tests use fake transports and a loopback server; execution against a real cloud and over HTTPS is unverified.
- **Container ComputeRunner (V09)**: `src/mlops_factory/adapters/container/`. On this Mac's Docker (linux/arm64), it refers by content digest to an image built from `uv.lock` with hash checking (`python -m mlops_factory.adapters.container.image`). For each job a local supervising process is recorded in the control ledger, so `factory stop`, the kill switch and `factory reconcile` take effect as for a local job. The job runs as uid 65534 with no capabilities and no network, and its outputs are examined locally without following links before they are moved. The operations allowed to run in a container (`CONTAINER_OPERATIONS`) are empty, and settings with `kind: container` are refused with a reason (the declaration is a human decision).
- **The plugin execution environment `project` (V06)**: as in "Execution environment" in §4. `torch-tabular` (`plugins/torch_tabular/`, quick's model family `torch_mlp`) was put on the real allow-list (`contracts/plugins/allow-list.yaml`) with the requester's approval. Its use is quick's dev evaluation only. Quick's model families are declared as descriptors (`src/mlops_factory/quick/families.py`, V05).
- **Case plugins (V10)**: the case descriptors (`src/mlops_factory/contracts/case_descriptors.py`) hold the table of the six built-in cases. A case outside the main body can be registered only as a plugin of kind `case` that is on the allow-list, only for the lifetime of that process, and it is not imported in the main body's process. The case of contract v1 stays closed, and a plugin case does not go through freezing, acceptance or deployment (a human decision). There is no production caller that registers one.
- **The candidate contract (V08)**: `factory.candidate/v3` holds plugin references (id, kind, distribution digest) and the execution target. The readers for acceptance, freezing and deployment refuse v3 explicitly, so the "acceptance of a candidate that uses a plugin" of §4 does not exist yet, and plugins are still limited to the dev-only path (quick).
- **Changes to pinned files (§7)**: the checks that pin bytes accept a change only when it matches the digest recorded, with its task and the human decision, in `contracts/pins/accepted-changes.yaml` (a protected path). The stage cache key is now version 3 (OS, architecture, image digest), and every earlier record missed (accepted). The evaluator is version 2 (the third row of the table in §7, [design 06](06-evaluation.md)).

## 10. Unverified

Actual execution and storage in the cloud (real S3, a real cloud for the remote, HTTPS), container execution anywhere other than this Mac (Apple silicon, Docker Desktop, linux/arm64), coexistence of plugins in other environments with the rules of `uv`, snapshots and materials, and the dependencies on the TypeScript side are unverified. No cloud SDK is used. Linux wheels were confirmed through the Linux arm64 resolution of `uv.lock` and the build of the image, and container execution through the conformance test on this Mac's Docker (marker `isolated`) (V09), but no production operation has been run in a container yet.
