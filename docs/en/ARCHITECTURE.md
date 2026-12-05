<!-- translation-of: ARCHITECTURE.md sha256:7f5a3e6a313c9c371d5e210cd6475062bd85854e311162db1f7f5135b2c0ebc4 -->
> English translation of [ARCHITECTURE.md](../../ARCHITECTURE.md). The Japanese original is canonical; if they differ, the original is right.

# Overview of the MLOps Factory architecture (for developers)

**This document is a map of the architecture for the people (and Claude Code) who develop and verify MLOps Factory itself (for developers).** It shows the layers, the direction of dependencies, the flow of data and evidence, the state machines, the processes and ports, the protected paths, the extension points, and an index of design decisions, using the names of files that actually exist.

- The overview for users is in [MLOPS_FACTORY.md](MLOPS_FACTORY.md) and [README.md](../../README.en.md).
- The canonical specification is [docs/design/](design/01-purpose.md). This document does not replace the specification; where they conflict, the specification and the ADRs are canonical (the rule at the top of [CLAUDE.md](../../CLAUDE.md)).
- This document **does not claim any state**. The canonical task state is the `status` of `tasks/<ID>.yaml` and `tasks/evidence/<ID>.json`; the list is [docs/dev/plan/status.md](../../docs/dev/plan/status.md) (a generated file).
- How development proceeds is in [DEVELOPMENT.md](DEVELOPMENT.md), and the classification of all files is in [docs/dev/materials.md](../../docs/dev/materials.md).

**Diagrams to read first**

The diagrams are a map to look at before reading the text. The canonical specification is [docs/design/](design/01-purpose.md) and the ADRs. The diagrams are simplified. The arrows point in the direction explained in each section.

- **Overall diagram of the layers** (after 2.1): how the entry point, control and evidence, execution, inference and operations, and the management console are divided.
- **Direction of references** (after 4.2): the non-circular references from a candidate to the permit, deployment, inference and feedback.
- **State machine of an improvement request** (after 5.1): the table of states and transitions drawn as a diagram.
- **Processes and ports** (chapter 6): the start-up order of `make demo` and each port.
- **Protected paths and hooks** (chapter 7): the scope of protection, and why hooks are only an aid.

## 1 Purpose and scope

MLOps Factory is a factory that takes an improvement request as input, has Claude Code iterate on code, ML pipelines and experiments, and produces an ML system change with evidence that can explain whether it was adopted or rejected ([docs/design/01-purpose.md](design/01-purpose.md)). The hypothesis being tested is that "by providing explicit contracts, an execution harness and finite improvement loops, ML development by Claude Code can be interrupted, resumed and verified without depending on the conversation."

- **Scope**: a single Mac, local, loopback (127.0.0.1) only. Six cases (anomaly, fraud, forecast, recommendation, vision, nlp). The control ledger is SQLite, the pipelines run on the Temporal dev server, experiments and the Registry are MLflow (a dedicated SQLite), the inference API is FastAPI, and the management console is a TypeScript frontend with a FastAPI backend ([docs/design/03-stack.md](design/03-stack.md), [docs/design/15-orchestration-and-tuning.md](design/15-orchestration-and-tuning.md), [docs/design/17-management-console.md](design/17-management-console.md)).
- **Redesign (partly implemented in M14. The canonical state is `tasks/P02.yaml` to `tasks/P09.yaml`)**: an architecture that separates the core, the periphery, the ports to external connections and plugins, so as to support cloud and ML libraries ([design 19](design/19-ports-and-plugins.md), [ADR-0079](../../docs/dev/adr/0079-ports-adapters-plugins.md). M14 added the ports, local adapters wrapping the current code, the composition root, checks of the layer boundaries, and a dev-only plugin host. Cloud adapters are not implemented), and an operation surface, planned (not implemented), for agents other than Claude Code (OpenAI Codex, OpenCode) ([design 20](design/20-agent-interfaces.md), [ADR-0080](../../docs/dev/adr/0080-agent-neutral-operation.md)). The descriptions below in this document are of the current architecture.
- **Out of scope**: clusters such as Kubernetes, external databases, permanently attached GPUs, multiple users, remote connections, connections to production business operations ([docs/design/03-stack.md](design/03-stack.md), [ADR-0001](../../docs/dev/adr/0001-project-boundary-and-storage.md)).
- The **main entry point** is Claude Code. The `make` and `uv run factory …` CLI is an auxiliary entry point: the deterministic layer that Claude Code calls behind the scenes, and also the entry point for people who do not use Claude Code and for automation ([ADR-0074](../../docs/dev/adr/0074-claude-code-first-and-console-i18n.md)).

## 2 Layers and the direction of dependencies

### 2.1 Layers

| Layer | Role | Main modules (under `src/mlops_factory/`) | Canonical source / specification |
|---|---|---|---|
| Contracts and evidence | The six kinds of contract, manifests, canonical JSON and SHA-256, content-addressed storage | `contracts/` (package), `src/mlops_factory/canonical.py`, `src/mlops_factory/objects.py`, `src/mlops_factory/snapshot.py`. The data of the actual contracts is in `contracts/` at the repository root | [05-contracts-evidence](design/05-contracts-evidence.md), [ADR-0004](../../docs/dev/adr/0004-contracts-and-canonical-json.md) |
| Control ledger, budget and permissions | The SQLite ledger (budget, approvals, state, audit chain), the operation policy and its decisions | `src/mlops_factory/control/`, `src/mlops_factory/policy/`, `contracts/policy/` (`budgets.yaml`, `operations.yaml`) | [09-feedback-human](design/09-feedback-human.md), [ADR-0005](../../docs/dev/adr/0005-operation-policy.md), [ADR-0009](../../docs/dev/adr/0009-control-plane.md) |
| Evaluation | Metrics, confidence intervals and gates of the dev evaluation; the fixed-version acceptance evaluator (recomputes from saved predictions) | `src/mlops_factory/evaluation/` | [06-evaluation](design/06-evaluation.md), [ADR-0022](../../docs/dev/adr/0022-evaluation-gates.md), [ADR-0024](../../docs/dev/adr/0024-acceptance-evaluator.md) |
| Development harness and loops | Task verification and evidence, hooks, parallel development, the bounded development, experiment, operations and factory-improvement loops | `src/mlops_factory/harness/`, `src/mlops_factory/loops/` (`src/mlops_factory/loops/dev.py`, `src/mlops_factory/loops/experiment/`, `src/mlops_factory/loops/operations/`, `src/mlops_factory/loops/factory/`, `src/mlops_factory/loops/protected.py`) | [08-harness-loops](design/08-harness-loops.md), [ADR-0031](../../docs/dev/adr/0031-bounded-dev-loop.md), [ADR-0051](../../docs/dev/adr/0051-experiment-loop.md) |
| Pipeline execution | Temporal workflows and activities, the stage cache, workflows for batch and asynchronous inference | `src/mlops_factory/orchestration/`, `src/mlops_factory/pipelines/` (the stage processing itself and the runner) | [15-orchestration-and-tuning](design/15-orchestration-and-tuning.md), [ADR-0068](../../docs/dev/adr/0068-temporal-orchestration.md) |
| Parameter search | Optuna studies. The range is inside `TUNABLES`, and only the dev validation split is used | `src/mlops_factory/tuning/` | [ADR-0069](../../docs/dev/adr/0069-optuna-tuning.md) |
| Experiment tracking and model registration | MLflow Tracking and Model Registry (a loopback server) | `src/mlops_factory/tracking/` | [ADR-0015](../../docs/dev/adr/0015-mlflow-tracking.md) |
| Cases, data and candidates | Case adapters, data acquisition, checks, splits and EDA, freezing candidates, lineage, Model Cards | `src/mlops_factory/cases/`, `src/mlops_factory/data/`, `src/mlops_factory/lineage/`, `src/mlops_factory/interfaces/` | [04-cases-data](design/04-cases-data.md), [ADR-0016](../../docs/dev/adr/0016-candidates-lineage-model-cards.md), [ADR-0034](../../docs/dev/adr/0034-m3-case-interfaces.md) |
| Inference and deployment | Online inference of one candidate, inference backends, the local runtime (supervisor, router), Blue-Green, batch, A/B, human approval | `src/mlops_factory/serving/`, `src/mlops_factory/backends/`, `src/mlops_factory/tabular/`, `src/mlops_factory/runtime/`, `src/mlops_factory/release/`, `src/mlops_factory/batch/`, `src/mlops_factory/abtest/`, `src/mlops_factory/approval/` (all under `src/mlops_factory/`) | [07-serving](design/07-serving.md), [16-serving-backends](design/16-serving-backends.md) |
| Monitoring, explanation and human feedback | Drift detection, delayed labels, human review, explanations (diagnostics), the observability dashboard, the final acceptance report | `src/mlops_factory/monitoring/`, `src/mlops_factory/feedback/`, `src/mlops_factory/labeling/`, `src/mlops_factory/explain/`, `src/mlops_factory/obs/`, `src/mlops_factory/report/` (all under `src/mlops_factory/`) | [12-drift-detection](design/12-drift-detection.md), [13-explainability](design/13-explainability.md) |
| Management console | Screens for viewing and for operations that go through the existing policy. The records of development, experiments and inference (quick, MLflow, evaluation reports, data and records, the execution timeline) are read-only. Backend (FastAPI) and frontend (TypeScript) | backend: `src/mlops_factory/console/`. frontend: `console/` at the repository root | [17-management-console](design/17-management-console.md), [ADR-0071](../../docs/dev/adr/0071-management-console.md), [ADR-0073](../../docs/dev/adr/0073-console-usability.md) |
| CLI | The `factory` entry point (Typer). Shows user commands and development commands separately | `src/mlops_factory/cli/` (`main.py`, `panels.py`) and the `cli.py` of each package | [11-commands](design/11-commands.md), [ADR-0074](../../docs/dev/adr/0074-claude-code-first-and-console-i18n.md) |

This shows the **flow of stages** between the layers (the arrows are the order in which data and evidence move on to the next stage). It is not the direction of dependencies. The arrows leaving `cli` and `console` are calls.

```mermaid
flowchart LR
    CLI[cli] --> CTRL[control 台帳・policy]
    CLI --> ORCH[orchestration Temporal]
    ORCH --> PIPE[pipelines stage]
    PIPE --> CASES[cases・data]
    CASES --> LIN[lineage 候補の固定]
    LIN --> EVAL[evaluation 受入評価器]
    EVAL --> APP[approval permit]
    APP --> REL[release・runtime]
    REL --> SRV[serving・backends]
    SRV --> MON[monitoring・feedback・labeling]
    CONS[console FastAPI] --> CTRL
    CONS --> REL
```

This is an overall diagram dividing the layers into the following groups (the groups are a division for explanation). The arrows show the direction of the main flow. For the exact direction of dependencies, see 2.2 and the code of each package.

```mermaid
flowchart TB
    subgraph ENTRY["入口"]
        CLI["cli（factory の入口。Typer）"]
    end
    subgraph CTRLEV["制御と証拠"]
        CONTR["contracts・canonical（契約と SHA-256）"]
        CTRL["control・policy（台帳・予算・操作の判定）"]
        EVAL["evaluation（受入評価器。保護 path）"]
        LIN["lineage（候補の固定）"]
    end
    subgraph EXEC["実行"]
        ORCH["orchestration（Temporal）"]
        PIPE["pipelines・tuning（学習の工程と Optuna）"]
        CASES["cases・data（ケースとデータ）"]
        TRK["tracking（MLflow の記録と Registry）"]
    end
    subgraph OPS["推論と運用"]
        SERV["serving・backends（1 候補の推論と推論 backend）"]
        REL["runtime・release・approval（supervisor・router・Blue-Green・permit）"]
        BATCH["batch・abtest（バッチ推論と A/B）"]
        MON["monitoring・feedback・labeling（診断・遅延ラベル・人手レビュー）"]
    end
    subgraph CONS["管理コンソール"]
        CSRV["console（FastAPI の backend）"]
        CFRONT["console/（TypeScript の frontend）"]
    end
    CLI --> CTRL
    CLI --> ORCH
    ORCH --> PIPE
    PIPE --> CASES
    PIPE --> TRK
    CONTR -->|"digest で識別"| LIN
    CASES --> LIN
    LIN --> EVAL
    EVAL -->|"permit を経て"| REL
    REL --> SERV
    SERV --> BATCH
    SERV --> MON
    CFRONT --> CSRV
    CSRV --> CTRL
    CSRV --> REL
```

The diagram is a simple picture of how the layers are divided. Each package of `src/mlops_factory/` is in the table in 3.1. Approval (the permit) is placed in the inference and deployment layer, as in the table in 2.1 (in the diagram, the flow goes from evaluation to deployment by way of the permit).

### 2.2 Direction of dependencies (development → product only)

The diagrams above do not show the direction of dependencies. The only dependency rule is the classification into development and product, and `tests/unit/test_architecture_boundaries.py` checks it. For the import direction of individual modules, see the code of each package (for example, evaluation reads functions of `lineage`, and approval reads evaluation and `lineage`).

- Modules classified as `dev` (development) may import product modules (`shared`). **Product modules do not import `dev` modules.** The only exceptions are a list with reasons, in `ALLOWED` of `tests/unit/test_architecture_boundaries.py` (for example, `src/mlops_factory/cli` reads `src/mlops_factory/harness`, `src/mlops_factory/loops` and `src/mlops_factory/testing`; `src/mlops_factory/console/e2echeck.py` reads `src/mlops_factory/testing`; `src/mlops_factory/report/coverage.py` reads `src/mlops_factory/harness`). An exception that is no longer used makes the check fail, so the list does not rot.
- The canonical classification of modules is [docs/dev/materials.yaml](../../docs/dev/materials.yaml) (the first rule that matches, from the top, decides). It is loaded by `mlops_factory.testing.materials`, and `tests/unit/test_materials.py` checks for unclassified files and unused rules.
- The product classification (`shared`) contains `src/**`, `console/**`, `contracts/**`, `pipelines/**`, `assets/**`, `fixtures/**` and `docs/design/**`. `dev` contains `docs/dev/**`, `tasks/**`, `tests/**`, `scripts/dev/**`, `.claude/**`, `src/mlops_factory/harness/**` (except that `src/mlops_factory/harness/claude_adapter.py` is shared), `src/mlops_factory/testing/**`, `src/mlops_factory/loops/factory/**`, and the `*.py` directly under `src/mlops_factory/loops/` (except that `src/mlops_factory/loops/__init__.py` and `src/mlops_factory/loops/refusals.py` are shared).
- The shared surface is in `src/mlops_factory/interfaces/`, and the agreement is not to change it during parallel development (`src/mlops_factory/interfaces/batch.py`, `cases.py`, `evaluation.py`, `labeling.py`, `predictor.py`, `tracking.py`). The inference `Predictor` is the same for online and batch ([07-serving](design/07-serving.md)).
- The management console backend does not reimplement decisions. It delegates operations to the existing policy (`src/mlops_factory/console/actions.py`, chapter 4 of [17-management-console](design/17-management-console.md)).
- The management console reads (`src/mlops_factory/console/readmodels/`) read the control ledger, the record files in `.factory`, MLflow's dedicated SQLite, and so on. They do not import `mlflow`; they read over a read-only connection. The classification for filtering routes is in `src/mlops_factory/console/readmodels/scope.py` (chapter 8 of [17-management-console](design/17-management-console.md), [ADR-0077](../../docs/dev/adr/0077-console-visibility.md)).

## 3 Directories and processes

### 3.1 Packages of `src/mlops_factory/`

The following table lists the directories (packages) directly under `src/mlops_factory/`. The role in each row is taken from the description at the top of each package and from the corresponding ADR and specification. If a description at the top is out of date, treat the specification and the ADR as canonical ([10 Limits](#10-limits)).

| Package | Role | Classification |
|---|---|---|
| `src/mlops_factory/abtest/` | A/B planning, assignment by stable hash, recording, analysis over a fixed period ([ADR-0049](../../docs/dev/adr/0049-ab-design-and-analysis.md), [ADR-0053](../../docs/dev/adr/0053-online-ab.md)) | Shared |
| `src/mlops_factory/adapters/` | Implementations of the ports. Holds the local implementations that wrap the current code. Only `composition.py` does the assembly ([ADR-0079](../../docs/dev/adr/0079-ports-adapters-plugins.md), [design 19](design/19-ports-and-plugins.md)) | Shared |
| `src/mlops_factory/agents/` | The agent-neutral operation surface. Decisions on tool calls (the guard protocol; the schema is factory.guard/v1) and conversion of Claude Code hook input ([ADR-0080](../../docs/dev/adr/0080-agent-neutral-operation.md), [design 20](design/20-agent-interfaces.md)). A protected path and a shared path (G06) | Shared |
| `src/mlops_factory/approval/` | Issuing, revoking and checking human release permits, the review screen (`:8200`), approval audit ([ADR-0027](../../docs/dev/adr/0027-release-permits.md)) | Shared |
| `src/mlops_factory/backends/` | Registration and checks of inference backends (sklearn, xgboost, lightgbm, numpy, torch, onnx) ([ADR-0070](../../docs/dev/adr/0070-tabular-models-and-serving-backends.md)) | Shared |
| `src/mlops_factory/batch/` | Batch inference. Chunk checkpoints and atomic publication ([ADR-0028](../../docs/dev/adr/0028-batch-inference.md)) | Shared |
| `src/mlops_factory/bench/` | Tools for measuring performance, resources and reproducibility ([ADR-0063](../../docs/dev/adr/0063-benchmarks-and-reproducibility.md)) | Shared |
| `src/mlops_factory/cases/` | Per-case adapters (`anomaly`, `fraud`, `forecast`, `recommendation`, `vision`, `nlp`). Shared code uses this as its entry point ([ADR-0034](../../docs/dev/adr/0034-m3-case-interfaces.md)) | Shared |
| `src/mlops_factory/cli/` | The `factory` CLI (Typer). `panels.py` decides the division into user and development commands | Shared |
| `src/mlops_factory/console/` | The management console backend (FastAPI). Read and operation routes, static serving, security checks ([ADR-0071](../../docs/dev/adr/0071-management-console.md)) | Shared |
| `src/mlops_factory/contracts/` | Typed contracts, manifests, events, task definitions (Pydantic. v1 is immutable; new versions are added) | Shared |
| `src/mlops_factory/control/` | The control ledger (SQLite), budget, executor, reconciliation and recovery from restarts ([ADR-0009](../../docs/dev/adr/0009-control-plane.md)). A protected path | Shared |
| `src/mlops_factory/data/` | Data acquisition, checks, splits, EDA, generation of the project's own synthetic transactions ([ADR-0010](../../docs/dev/adr/0010-data-assets-and-fraud-generator.md), [ADR-0011](../../docs/dev/adr/0011-splits-and-point-in-time.md)) | Shared |
| `src/mlops_factory/evaluation/` | Tools for the dev evaluation and the fixed-version acceptance evaluator ([ADR-0024](../../docs/dev/adr/0024-acceptance-evaluator.md)). A protected path | Shared |
| `src/mlops_factory/explain/` | Explanations of a frozen candidate (diagnostics, with a faithfulness check. [ADR-0043](../../docs/dev/adr/0043-explanation-library.md)) | Shared |
| `src/mlops_factory/feedback/` | Intake of delayed labels, the correction ledger, mature cohorts and snapshots ([ADR-0050](../../docs/dev/adr/0050-delayed-labels-and-snapshots.md)) | Shared |
| `src/mlops_factory/harness/` | The development harness. Task verification and evidence, hooks, parallel development, traces, registration of failures ([ADR-0014](../../docs/dev/adr/0014-parallel-subagents.md), [ADR-0032](../../docs/dev/adr/0032-harness-observability.md)). A protected path | Development (only `claude_adapter.py` is shared; the product's experiment loop also uses it) |
| `src/mlops_factory/interfaces/` | Interfaces shared during parallel development (managed by the orchestrator) | Shared |
| `src/mlops_factory/isolation/` | The `isolated` evaluation profile (Docker) and its security checks ([ADR-0062](../../docs/dev/adr/0062-security-and-isolation.md)) | Shared |
| `src/mlops_factory/labeling/` | The human review queue, review, audit, label datasets ([ADR-0054](../../docs/dev/adr/0054-human-review-queue.md)) | Shared |
| `src/mlops_factory/lifecycle/` | Retention periods, deletion, tombstones ([ADR-0062](../../docs/dev/adr/0062-security-and-isolation.md), [retention and deletion](user/runbooks/retention.md)) | Shared |
| `src/mlops_factory/lineage/` | Freezing candidates, lineage documents, OpenLineage, Model Cards ([ADR-0016](../../docs/dev/adr/0016-candidates-lineage-model-cards.md)) | Shared |
| `src/mlops_factory/loops/` | Bounded loops. Development (`src/mlops_factory/loops/dev.py`), experiment (`src/mlops_factory/loops/experiment/`), operations (`src/mlops_factory/loops/operations/`), factory improvement (`src/mlops_factory/loops/factory/`). The protection check is `src/mlops_factory/loops/protected.py` | A mix of development and shared (see the rules in [materials.yaml](../../docs/dev/materials.yaml)) |
| `src/mlops_factory/monitoring/` | Drift detection (`src/mlops_factory/monitoring/drift/`) and monitoring scenarios (`src/mlops_factory/monitoring/scenarios/`) ([ADR-0019](../../docs/dev/adr/0019-drift-detection.md), [ADR-0020](../../docs/dev/adr/0020-drift-usecases.md)) | Shared |
| `src/mlops_factory/obs/` | Observability aids. A read-only aggregate dashboard (`src/mlops_factory/obs/dashboard/`) and logs ([ADR-0057](../../docs/dev/adr/0057-observability-dashboard.md)) | Shared |
| `src/mlops_factory/orchestration/` | Temporal workflows and activities for pipelines, batch, asynchronous inference and search ([ADR-0068](../../docs/dev/adr/0068-temporal-orchestration.md)) | Shared |
| `src/mlops_factory/pipelines/` | The stage processing itself and the runner. The path of `factory pipeline run` (called by Temporal) | Shared |
| `src/mlops_factory/plugins/` | Checking plugin manifests, the digests of distributions and the human-held allow-list, and execution in a separate process (dev only. Not used for acceptance evaluation. [ADR-0079](../../docs/dev/adr/0079-ports-adapters-plugins.md)) | Shared |
| `src/mlops_factory/policy/` | The operation policy and decision functions ([ADR-0005](../../docs/dev/adr/0005-operation-policy.md)). A protected path | Shared |
| `src/mlops_factory/ports/` | Types and agreements of the ports to external systems (only Protocols, value types and exceptions; no implementations. [design 19](design/19-ports-and-plugins.md) §3) | Shared |
| `src/mlops_factory/quick/` | Quick modeling (a sandbox for dev-only evaluation of tabular data). `cli.py` (the four `factory quick` commands), `pipeline.py` (integration of the 10 steps), `intake.py` (safe intake), `profile.py` (understanding columns and screening), `split.py` (quick-only splits), `features.py`, `models.py`, `families.py` (declaration of families. V05), `torch_family.py` (the plugin family `torch_mlp`. V06), `boosters.py`, `metrics.py`, `tune.py` (search), `final.py` (test only once), `record.py` (MLflow and the ledger), `report.py`, `charts.py`, `manifest.py`, `steps.py` (checkpoints and resume), `guard.py` (exclusion, kill switch, audit), `errors.py`, `results.py`, `request.py`, `limits.py`, `ids.py` (all under `src/mlops_factory/quick/`). [ADR-0076](../../docs/dev/adr/0076-quick-modeling.md), [design 18](design/18-quick-modeling.md) | Shared |
| `src/mlops_factory/release/` | Blue-Green deployment. Starting and checking Green, switching the route, drain, rollback, recovery ([ADR-0030](../../docs/dev/adr/0030-blue-green-release.md)) | Shared |
| `src/mlops_factory/report/` | Final acceptance tools. The coverage table, Model Cards and Data Cards, reports ([ADR-0064](../../docs/dev/adr/0064-final-acceptance-tooling.md)) | Shared |
| `src/mlops_factory/runtime/` | The local runtime. Supervisor (`make demo`), router, review, release records, exclusion ([ADR-0029](../../docs/dev/adr/0029-local-runtime.md)) | Shared |
| `src/mlops_factory/serving/` | Online inference of one candidate. Loader, the FastAPI app, worker, prediction records, jobs ([ADR-0023](../../docs/dev/adr/0023-online-serving.md), [ADR-0025](../../docs/dev/adr/0025-prediction-records.md)) | Shared |
| `src/mlops_factory/tabular/` | Training of XGBoost and LightGBM and saving and loading in native formats ([ADR-0070](../../docs/dev/adr/0070-tabular-models-and-serving-backends.md)) | Shared |
| `src/mlops_factory/testing/` | Test aids (fixtures, doubles, test kits, smoke drivers). Not imported from the product | Development |
| `src/mlops_factory/tracking/` | Adapters for MLflow Tracking and Model Registry, the loopback server ([ADR-0015](../../docs/dev/adr/0015-mlflow-tracking.md)) | Shared |
| `src/mlops_factory/tuning/` | Optuna studies. Search spaces, objective functions (dev only), reports ([ADR-0069](../../docs/dev/adr/0069-optuna-tuning.md)) | Shared |

The top-level modules are as follows: `src/mlops_factory/canonical.py` (canonical JSON and SHA-256), `src/mlops_factory/objects.py` (content-addressed storage), `src/mlops_factory/paths.py` (the project root and the layout of `.factory`), `src/mlops_factory/layout.py` (constants for the locations of documents and tasks, the layer table), `src/mlops_factory/composition.py` (the only place that assembles adapters), `src/mlops_factory/pathrules.py` (path matching shared by hooks, policy and snapshots), `src/mlops_factory/profiles.py` (values of the resource profiles), `src/mlops_factory/snapshot.py` (source snapshots and digests), `src/mlops_factory/doctor.py` (the `make doctor` diagnostics; standard library only), `src/mlops_factory/skops_io.py` (a helper that imports skops without loading torch), `src/mlops_factory/spike.py` (early CPU verification), `_psutil_compat.py` (psutil compatibility).

### 3.2 Repository root

| Location | Contents | Classification |
|---|---|---|
| `contracts/` | Case contracts (`contracts/cases/<case>/`), policy (`contracts/policy/budgets.yaml`, `contracts/policy/operations.yaml`), JSON Schema (`contracts/schemas/v1/`) | Shared (protected) |
| `pipelines/<case>/` | Per-case `pipeline.yaml` (`pipeline.spec.v1`) and `params.yaml` | Shared |
| `assets/` | The ledger of sources, licenses and revisions (`assets.yaml`, `assets.lock.json`), `audit-exceptions.yaml` (protected) | Shared |
| `fixtures/` | Small, non-confidential fixed inputs (read by smoke runs and tests) | Shared |
| `console/` | The management console frontend (TypeScript. `console/src/`, `console/e2e/`, `console/scripts/`, `console/package-lock.json`) | Shared |
| `tasks/` | Task definitions (`tasks/<ID>.yaml`) and completion evidence (`tasks/evidence/<ID>.json`) (protected) | Development |
| `tests/` | `tests/unit/`, `tests/property/`, `tests/integration/`, `tests/scenarios/`, `tests/security/` | Development |
| `docs/design/` | The canonical specification | Shared |
| `docs/dev/` | Plans (`docs/dev/plan/`), ADRs (`docs/dev/adr/`), handoffs (`docs/dev/handoff/`), reports (`docs/dev/report/`), research (`docs/dev/research/`), development runbooks (`docs/dev/runbooks/`) | Development |
| `docs/user/` | User guides (`docs/user/guides/`), runbooks (`docs/user/runbooks/`), Data Cards (`docs/user/cards/`) | User |
| `scripts/dev/`, `scripts/user/` | Development aids (lock checks, generating the materials table) and user aids | Development and user |
| `.claude/` | Hooks, subagents, settings (protected) | Development |

The test tiers are `tests/unit/` and `tests/property/` (fast checks), `tests/integration/` (across processes), `tests/scenarios/` (fault injection) and `tests/security/` ([DEVELOPMENT.md](DEVELOPMENT.md)).

### 3.3 `.factory/` at run time

`.factory/` is not tracked by Git. The main locations are decided by `mlops_factory.paths.FactoryPaths` ([paths.py](../../src/mlops_factory/paths.py)). The locations for Temporal, search, asynchronous inference and batch are decided by their own modules (`src/mlops_factory/orchestration/runtime.py`, `src/mlops_factory/tuning/study.py`, `src/mlops_factory/serving/jobs.py`, `src/mlops_factory/batch/steps.py`).

| Location | Contents |
|---|---|
| `.factory/control.sqlite` | The control ledger (budget, approvals, state, audit chain). The canonical audit record |
| `.factory/mlflow/` | MLflow's dedicated SQLite and artifacts |
| `.factory/data/raw/`, `.factory/data/manifests/`, `.factory/data/derived/` | Acquired data and manifests |
| `.factory/work/<case>/` | Working area for training and prediction. `pipeline-run.json` and the stage cache |
| `.factory/objects/sha256/` | Frozen candidates and evaluation reports (immutable storage identified by the digest of the content) |
| `.factory/events/predictions/` | Export of prediction events |
| `.factory/lineage/`, `.factory/reports/`, `.factory/evidence/` | Provenance, reports (EDA, evaluation, dashboard, case run), evidence |
| `.factory/runtime/`, `.factory/locks/` | Deployment records and routes, exclusion locks |
| `.factory/jobs/`, `.factory/inference-jobs/`, `.factory/batch-inputs/` | Logs of pipeline jobs, the state of asynchronous inference jobs, snapshots of batch inference inputs |
| `.factory/operator/` | Operator registration and keys related to acceptance data (not shown to agents) |
| `.factory/temporal/`, `.factory/tuning/` | The persistent DB of the Temporal dev server, Optuna studies (the run-time working area in [DEVELOPMENT.md](DEVELOPMENT.md)) |

## 4 Flow of data and evidence

### 4.1 Contracts and artifacts

The six kinds of contract (business, data, experiment, evaluation, deployment, autonomy) are validated with Pydantic and JSON Schema. The main artifacts and the direction of their references are as follows ([05-contracts-evidence](design/05-contracts-evidence.md)).

| Artifact | Key contents | Stage at which it is created |
|---|---|---|
| `DataManifest` | Source, license, file digests, schema, splits, transformations, excluded rows and reasons | Data acquisition and checks |
| `TrialSpec`, `RunRecord` | A falsifiable hypothesis, baseline, changes, seed, budget reservation, failure classification | Experiment trials |
| `CandidateManifest` (`candidate.v1`, `candidate.v2`) | Source snapshot, `uv.lock`, digests of data, split, transformations and model, inference backend (v2), provenance (v2) | Freezing the candidate (`factory candidate freeze`) |
| `EvaluationReport` | The target candidate, digests of the evaluation contract, evaluator and data, metrics, CI, verdict (pass, fail, inconclusive) | Acceptance evaluation (run by a human, by operating rule) |
| `ReleasePermit` | Candidate and evaluation evidence, deployment target, expiry, revocation state | Human approval |
| `ReleaseManifest` | Candidate bundle, preprocessing, thresholds, Blue/Green slot, route generation, recovery target | Deployment |
| `PredictionEvent` | Request ID, candidate and release, route generation, input reference, output, latency, state | Inference |
| `FeedbackEvent` | Prediction ID, label, source, observation time and recording time, reviewer, correction target | Delayed labels, review |

**Handling of candidate format v2.** `candidate.v2` (XGBoost and LightGBM candidates; only `fraud` and `forecast`) is supported by freezing and by the inference read path in the new format, but the read paths of evaluation, explanation and deployment handle only v1 (the descriptions of `require_intact` and `load_candidate` in `src/mlops_factory/lineage/freeze.py`; `refuse_v2` in `src/mlops_factory/explain/report.py` and the `load_candidate` read by `src/mlops_factory/release/controller.py` reject v2). Therefore, with the current code, acceptance evaluation, explanation, and deployment requiring a permit do not go through for v2 candidates (this is a judgment from reading the code; there is no record of running it). Starting inference (`require_intact_any`) reads v2.

### 4.2 Direction of references (no cycles)

- **The candidate is frozen first.** The evaluation report references the candidate's digest. The release permit references both the candidate and the evaluation report. No circular digests are created ([05-contracts-evidence](design/05-contracts-evidence.md)).
- **Identifiers are made with canonical JSON and SHA-256.** The rules are in [canonical.py](../../src/mlops_factory/canonical.py), and the string form is `sha256:<64 桁の小文字の 16 進>` ([ADR-0004](../../docs/dev/adr/0004-contracts-and-canonical-json.md)). Content-addressed storage is done by `src/mlops_factory/objects.py` and placed in `.factory/objects/sha256/`.
- **Changes are added as new versions.** The documents, schemas and digests of old versions (such as `candidate.v1`) are not changed. M5 candidates can still be verified as `candidate.v1`, and their inference backend is treated as `legacy` ([16-serving-backends](design/16-serving-backends.md)).
- **The evaluator recomputes metrics from saved predictions.** A candidate's self-reported values are not used as evidence. When the proof is insufficient, the result is `inconclusive` ([06-evaluation](design/06-evaluation.md)).
- **The acceptance rules** are: once per candidate, at most 2 candidates per improvement request, and at most 10 candidates cumulatively on the same holdout ([06-evaluation](design/06-evaluation.md)). Acceptance data is not used for implementation, checks or search.

The direction of references as a diagram. The arrows point from earlier evidence to the later evidence that references it. The candidate is frozen first; the evaluation report references the candidate's digest, and the permit references both the candidate and the evaluation report. There are no cycles.

```mermaid
flowchart LR
    CAND["候補（CandidateManifest）"]
    REP["評価報告（EvaluationReport）"]
    PERM["permit（ReleasePermit）"]
    REL["配備（ReleaseManifest）"]
    PRED["推論（PredictionEvent）"]
    FB["フィードバック（FeedbackEvent）"]
    CAND --> REP --> PERM --> REL --> PRED --> FB
    CAND -.->|"permit も候補を参照"| PERM
```

### 4.3 Where the evidence is

| Evidence | Location | Nature |
|---|---|---|
| Control ledger and audit chain | `.factory/control.sqlite` (checked with `factory db verify`) | The canonical audit record. Temporal's history is a record of execution, not the canonical audit record ([temporal runbook](user/runbooks/temporal.md)) |
| Completion evidence of development tasks | `tasks/evidence/<ID>.json` (written by `factory verify`) | For development. `tasks/` is a protected path |
| Detailed run-time logs | `.factory/evidence/` (not tracked by Git) | Run time |
| Provenance and Model Card | `.factory/lineage/` (provenance documents; traced with `factory lineage trace`), the Model Card made with `factory report cards --out` | Per candidate |
| Acceptance evaluation reports | `.factory/reports/evaluation/reports/` and the candidate storage `.factory/objects/sha256/` | Tied to the frozen candidate |
| Records of development verification | The working-tree snapshot digest (`factory snapshot`) and `tasks/evidence/` | Identifies what was verified |

To identify the source, the snapshot's SHA-256 is used in addition to the Git SHA ([ADR-0001](../../docs/dev/adr/0001-project-boundary-and-storage.md)). Untracked files are not silently excluded; exclusions are recorded with their reasons.

### 4.4 Causal flow

Being able to trace `prediction → release → candidate → run → split → raw data` and `feedback → review → 新しい snapshot → 次の run` in both directions is a subject of the checks ([05-contracts-evidence](design/05-contracts-evidence.md)). The model provenance in MLflow alone is not treated as giving the complete lineage.

## 5 State machines

### 5.1 The product's improvement request

An improvement request has the following states (the diagram in [state-machines.md](../../docs/dev/plan/state-machines.md) is canonical).

| State | Condition for entering it (main transitions) |
|---|---|
| Contracted | The contract of the improvement request is decided. Reserving the budget moves it to Exploring |
| Exploring | Improving on dev (self-transition). Freezing a candidate moves it to Frozen. Budget, stagnation or cancellation moves it to Stopped |
| Frozen | The candidate is frozen. Applying for acceptance moves it to Evaluating |
| Evaluating | Acceptance evaluation. fail goes to Rejected, insufficient evidence to Inconclusive, pass to WaitingHuman |
| WaitingHuman | Held as a state in the DB, without occupying a process. A valid permit moves it to Deploying |
| Deploying | Preparing Green and confirming the route moves it to Operating. A failed switch moves it to Restored |
| Operating | A guardrail violation moves it to Restored. A new improvement request moves it to Contracted |
| Restored | Returned to a known safe release |
| Rejected, Inconclusive, Stopped | A retry is made as a new trial or candidate. The budget of the whole request and the history of acceptance queries are carried over |

Stop, cancellation, expiry and invalidation of an evaluation apply to all active states.

The table above drawn as a state machine. The canonical state machine is the diagram in [state-machines.md](../../docs/dev/plan/state-machines.md). Stop, cancellation, expiry and invalidation of an evaluation apply to all active states, but are not drawn in the diagram. A retry from Rejected, Inconclusive or Stopped is made as a new trial or candidate. WaitingHuman is held as a state in the DB, without occupying a process.

```mermaid
stateDiagram-v2
    [*] --> Contracted
    Contracted --> Exploring : 予算を予約
    Exploring --> Exploring : dev で改善
    Exploring --> Frozen : 候補を固定
    Exploring --> Stopped : 予算切れ 停滞 取消
    Frozen --> Evaluating : 受入を申請
    Evaluating --> Rejected : fail
    Evaluating --> Inconclusive : 証拠不足
    Evaluating --> WaitingHuman : pass
    WaitingHuman --> Deploying : 有効な permit
    Deploying --> Operating : route の確定
    Deploying --> Restored : 切替の失敗
    Operating --> Restored : ガードレール違反
    Operating --> Contracted : 新しい改善要求
```

### 5.2 Stop rules of the loops

The stop and resume rules of the bounded loops are in the table in [state-machines.md](../../docs/dev/plan/state-machines.md). The development loop stops at a maximum of 3 fixes, the same failure twice, 15 minutes, the budget, a change to a protected version, or an unclear specification. The experiment loop stops at its limits, 3 rounds of stagnating improvement, or the limit on evaluation applications. The operations loop stops on insufficient labels, lack of authority, or an unknown cause. The factory-improvement loop stops on a regression, the budget, or an insufficient evaluation set ([08-harness-loops](design/08-harness-loops.md)).

### 5.3 States of jobs, tasks and inference

- **Jobs** (jobs in the ledger): `planned → reserved → running → succeeded / failed / cancelled / lost`. The budget held by a `lost` job is counted until a human releases it ([08-harness-loops](design/08-harness-loops.md), chapter 3 of [15-orchestration-and-tuning](design/15-orchestration-and-tuning.md)).
- **Tasks** (`tasks/<ID>.yaml`): `todo`, `in_progress`, `waiting_human`, `blocked`, `done`. Completion is recorded by `factory task done` after checking it against the evidence ([task-contract.md](../../docs/dev/plan/task-contract.md)).
- **Asynchronous inference** (`/v1/jobs`): returns 202 and a job ID, and keeps cancellation and expiry in the state ([16-serving-backends](design/16-serving-backends.md)).

### 5.4 Deployment and stopping

- **Blue-Green**: the route has a generation, and switching is done by compare-and-swap. The generation always increases (`src/mlops_factory/runtime/router.py`, [07-serving](design/07-serving.md)).
- **The old slot**: kept after draining in-flight work, and retained only for the recovery period ([ADR-0030](../../docs/dev/adr/0030-blue-green-release.md)).
- **kill switch**: `factory stop` sets the mark and `factory resume --reason "…"` clears it. Clearing it is recorded in the audit ([operations runbook](user/runbooks/operations.md)).

### 5.5 Retry rules

Retries are decided per kind of activity. The policy is that training, evaluation and deployment are not retried automatically (chapter 1 of [15-orchestration-and-tuning](design/15-orchestration-and-tuning.md)). Responsibility for retries is fixed to a value per layer and is not multiplied (controller re-runs are at most 2; Temporal activities are counted in attempts. [state-machines](../../docs/dev/plan/state-machines.md)).

- **Pipeline stages such as training** (validate, split, features, train, predict_dev) use `maximum_attempts=1`, and Temporal does not retry them automatically (`STAGE_RETRY_POLICY` in `src/mlops_factory/orchestration/activities.py`). What runs training again is not an automatic retry but a new start decided by the ledger and the controller (the description at the top of `src/mlops_factory/orchestration/activities.py`, [state-machines](../../docs/dev/plan/state-machines.md)). Evaluation and deployment are not these stage activities. Acceptance evaluation is run by a human, and deployment is done by the release controller.
- **The ledger, the stop mark, and loading the plan.** `SHORT_RETRY` in `src/mlops_factory/orchestration/workflows.py` (up to 3 attempts). It applies to `RECORD_OUTCOME` (writing the result to the ledger; idempotent), `CHECK_KILL_SWITCH` and `LOAD_PLAN`.
- **Settling an inference job.** `SETTLE_RETRY` in `src/mlops_factory/orchestration/inference.py` (up to 3 attempts).
- **`run` of asynchronous inference.** Retried up to the number of the request's `attempts` (`src/mlops_factory/orchestration/inference.py`. The default is 4 attempts, that is, up to 3 retries. Requests are idempotent). [state-machines](../../docs/dev/plan/state-machines.md) states that controller-side re-runs are at most 2 and limited to transient failures, and that idempotent writes and reads among Temporal activities get at most 3 attempts. The default of 4 attempts for asynchronous inference is the largest of these, so the default value is for a human to decide.
- **Batch.** Reads use `READ_RETRY` in `src/mlops_factory/batch/workflow.py` (up to 3 attempts). Activities that change the ledger or files, and release activities, use `NO_RETRY` (`activity_options` and `give_up` in the same file).

## 6 Processes and ports

Everything binds to `127.0.0.1`. If a port is in use, the process fails without touching other processes ([07-serving](design/07-serving.md)).

| Name | Start-up | Default port | Role |
|---|---|---|---|
| MLflow | `factory mlflow start`, the supervisor of `make demo` | 5001 | Experiment records and the Registry (`src/mlops_factory/runtime/supervisor.py`, `src/mlops_factory/tracking/server.py`) |
| review (review screen and permit API) | `factory permit serve`, the supervisor of `make demo` (`src/mlops_factory/runtime/review.py`) | 8200 | The screen for human approval. Permits are issued and revoked by a human ([ADR-0027](../../docs/dev/adr/0027-release-permits.md)) |
| router | The supervisor of `make demo` (`src/mlops_factory/runtime/router.py`) | 8000 | The inference entry point. Directs a case's route to the worker of the current release |
| Blue (worker) | Started by the supervisor of `make demo` (`src/mlops_factory/runtime/supervisor.py`), runs `src/mlops_factory/serving/worker.py` | 8101 | Inference of the candidate of the current release |
| Green (worker) | Started by `release deploy` as the switch target (`src/mlops_factory/release/cli.py`) | 8102 | Inference of the candidate being switched to |
| Inference of one candidate | `factory serve --candidate <digest> --port <番号>` | The given value (e.g. 8101) | Tries a frozen candidate without a permit |
| Temporal dev server | `factory temporal start`, `pipeline run` | gRPC 17233, UI 17234 | Workflows for training, batch and search ([runtime.py](../../src/mlops_factory/orchestration/runtime.py)). Temporal's defaults 7233 and 8233 are often used by Docker and others, so they are refused by default |
| Management console | `factory console serve` (`src/mlops_factory/console/app.py`) | 8300 | Viewing and operations that go through the existing policy. There is no login ([ADR-0073](../../docs/dev/adr/0073-console-usability.md)) |

The relation between processes and ports. Everything binds to 127.0.0.1. The supervisor in the box is the component that `make demo` starts; it starts MLflow → review → worker → router in that order, starting the next only after the previous component is ready. When there is no permit, it starts only MLflow and review and waits in waiting_human. The four outside the box (Green, the Temporal dev server, the management console, inference of one candidate) are not connected by lines, because each is started by a separate path.

```mermaid
flowchart TB
    subgraph SUP["supervisor"]
        MLF["MLflow（5001）"]
        REV["review：審査画面と permit の API（8200）"]
        BLU["Blue：worker（8101）"]
        RTR["router：推論の入口（8000）"]
        MLF --> REV --> BLU --> RTR
    end
    GRN["Green：worker（8102。release deploy の切替時に起動）"]
    TMP["Temporal dev server（gRPC 17233・UI 17234）"]
    CSL["管理コンソール（8300）"]
    ONE["1 候補の推論：factory serve（指定した port）"]
```

- The supervisor of `make demo` starts MLflow → review → worker → router in that order, starting the next only after the previous component is ready. When there is no permit, it starts only MLflow and review and waits in `waiting_human` ([supervisor.py](../../src/mlops_factory/runtime/supervisor.py)).
- The start-up checks include port conflicts, double start-up, the kill switch, and verification of the candidate ([supervisor.py](../../src/mlops_factory/runtime/supervisor.py), [operations runbook](user/runbooks/operations.md)).
- A prediction record is persisted with a synchronous write before success is returned. If it cannot be recorded, 503 is returned ([07-serving](design/07-serving.md)).

## 7 Protected paths

The evaluation criteria, the approval policy, the protected evaluator and the budget limits are not changed to make an experiment candidate pass. The following paths are protected paths, and their locations are not moved either (chapter 6 of [CLAUDE.md](../../CLAUDE.md) and [ADR-0066](../../docs/dev/adr/0066-separate-dev-and-user-materials.md)).

- `tasks/`, `contracts/`, `.claude/`, `src/mlops_factory/evaluation/`, `src/mlops_factory/policy/`, `src/mlops_factory/harness/`, `src/mlops_factory/control/`, `assets/audit-exceptions.yaml`.

The development loop takes hashes of the protected versions at start-up and checks them before each step ([loops/protected.py](../../src/mlops_factory/loops/protected.py)). If anything has changed, it stops in `waiting_human` (reason `protected_changed`). The protected groups are as follows.

| Group | Targets |
|---|---|
| `prompts` | `CLAUDE.md`, `.claude/agents/**`, `.claude/commands/**`, `.claude/skills/**`, `src/mlops_factory/loops/prompts/**`, instructions for other agents (AGENTS.md, AGENTS.override.md, under .agents. G06) |
| `hooks` | `.claude/**`, `src/mlops_factory/harness/hooks.py`, `src/mlops_factory/harness/parallel.py`, `src/mlops_factory/pathrules.py`, `src/mlops_factory/policy/**`, `src/mlops_factory/agents/**`, `src/mlops_factory/plugins/**`, `plugins/**`, settings of other agents (under .codex and .opencode, opencode.json. G06) |
| `tasks` | `tasks/**` |
| `harness` | `src/mlops_factory/loops/**`, `src/mlops_factory/harness/**`, `src/mlops_factory/layout.py`, `src/mlops_factory/control/**`, `src/mlops_factory/interfaces/**`, `src/mlops_factory/ports/**`, `src/mlops_factory/obs/**`, `src/mlops_factory/snapshot.py`, `src/mlops_factory/canonical.py`, `src/mlops_factory/paths.py`, `contracts/**`, `tests/conftest.py`, `pyproject.toml`, `uv.lock`, `Makefile`, `docs/dev/materials.yaml`, and others |
| `evaluator` | `src/mlops_factory/evaluation/*.py`, the evaluation and predictor interfaces, `src/mlops_factory/serving/loader.py` |
| `acceptance` | The files named by the acceptance checks, and the `conftest.py` on their paths |
| `git` | Git's control files (`.git/config`, `.git/hooks/**`, `.git/info/**`, and others) |

In parallel development, `SHARED_PATHS` in `src/mlops_factory/harness/parallel.py` decides the shared files. They include `tasks/**`, `src/mlops_factory/cli/main.py`, `pyproject.toml`, `uv.lock`, `tests/scenarios/catalog.yaml`, `tests/conftest.py`, `CLAUDE.md`, `docs/dev/PLAN.md`, `docs/dev/materials.yaml`, `.claude/**`, `contracts/**`, `assets/assets.lock.json`, `src/mlops_factory/interfaces/**`, `src/mlops_factory/ports/**`, the code of the guard, adapters and plugins (`src/mlops_factory/agents/**`, `src/mlops_factory/plugins/**`, `plugins/**`), and the instructions and settings of other agents (AGENTS.md, under .agents, .codex and .opencode, opencode.json. G06). The main session integrates them while editing has stopped ([parallel-development](../../docs/dev/runbooks/parallel-development.md)).

`factory verify`, `factory task done`, `make verify` and `make done` are run only by the orchestrator (hooks refuse them for implementer subagents).

Hooks (`.claude/` and `src/mlops_factory/harness/hooks.py`) are **an aid**. They can be bypassed with `bash -c` and the like, and they have false positives. Therefore, important constraints are also checked on the controller side (chapter 3 of [CLAUDE.md](../../CLAUDE.md), chapter 6 of [management console](design/17-management-console.md)).

The relation between protected paths and hooks. Hooks are an aid, with bypasses and false positives. Therefore, important constraints are also checked on the controller side.

```mermaid
flowchart LR
    PROT["保護 path：tasks・contracts・.claude・evaluation・policy・harness・control・assets/audit-exceptions.yaml"]
    CHG["変更（実装役や開発ループ）"]
    HOOK["hook（補助。迂回や誤検知がある）"]
    CTRL["controller 側の検査（保護版の hash の照合・task done の証拠との照合）"]
    OK["通る：証拠として保存"]
    NG["止まる：waiting_human（protected_changed など）"]
    CHG --> HOOK --> CTRL
    PROT -.->|"照合の対象"| CTRL
    CTRL --> OK
    CTRL --> NG
```

## 8 Extension points

| What to add | Entry point | Notes |
|---|---|---|
| A new case | `src/mlops_factory/cases/<case>/` (the entry-point rules are at the top of `src/mlops_factory/cases/__init__.py`), `contracts/cases/<case>/`, `pipelines/<case>/`, `src/mlops_factory/testing/<case>.py` (smoke), `docs/user/guides/cases/<case>.md` | The list of cases, `CASES`, is in `src/mlops_factory/cases/__init__.py` and is a shared surface. Changing a contract requires a new version and an ADR ([ADR-0034](../../docs/dev/adr/0034-m3-case-interfaces.md)) |
| A new inference backend | `src/mlops_factory/backends/` (register it in `registry.py` and implement `InferenceBackend`) | Arbitrary module paths are refused. The candidate records `inference_backend` ([ADR-0070](../../docs/dev/adr/0070-tabular-models-and-serving-backends.md)) |
| A new CLI command | Add `app.command` or `app.add_typer` to `src/mlops_factory/cli/main.py` (shared). Put the implementation in the `cli.py` of each package | Existing command names and exit codes are not changed ([ADR-0074](../../docs/dev/adr/0074-claude-code-first-and-console-i18n.md)). The division into user and development commands is `DEV_COMMANDS` in `src/mlops_factory/cli/panels.py` |
| A new task | A section in `docs/dev/plan/m<数字>.md` and `tasks/<ID>.yaml` (`tasks/` is protected) | The contract is [task-contract.md](../../docs/dev/plan/task-contract.md). Parallel batches with `factory task plan`, scope with `factory task claim` |
| A new management console screen | backend: `src/mlops_factory/console/routes/` (reads in `read.py`, operations in `operations.py`) and `src/mlops_factory/console/readmodels/`. frontend: `console/src/views/<View>.tsx` and its tests, `console/src/routes.tsx` (`VIEW_ROUTES`), `console/src/nav.ts` | The API types are generated into `console/src/api/generated/` (`console/scripts/api.mjs`). There is an OpenAPI drift check ([17-management-console](design/17-management-console.md)). Also register it in the route classification (`src/mlops_factory/console/readmodels/scope.py`), the screen map (`console/src/gettingStarted/content.ts`), the glossary (`console/src/glossary/entries/`) and the list of charts (`console/src/charts/placement.ts`) |
| Management console text (English and Japanese) | `console/src/i18n/messages/en/` and `console/src/i18n/messages/ja/` (for views, `console/src/i18n/messages/en/views/<View>.ts` and its `index.ts`) | Matching keys are enforced by types. Do not write text directly into screens; the scan (`console/src/i18n/scan.ts`) and the render check (`mixed.ts`) must pass ([ADR-0074](../../docs/dev/adr/0074-claude-code-first-and-console-i18n.md)) |
| A new contract version | Do not change `contracts/schemas/v1/`; add a new version. `factory schema export` and `factory schema check` | The digests of old versions are not changed ([ADR-0004](../../docs/dev/adr/0004-contracts-and-canonical-json.md)) |
| A classification for new files | Add a rule to `docs/dev/materials.yaml` and generate the table with `uv run --frozen python scripts/dev/render_materials.py` | Without a rule, `tests/unit/test_materials.py` fails ([materials.md](../../docs/dev/materials.md)) |
| A new development check | `tests/unit/`, `tests/integration/`, `tests/scenarios/`, `tests/security/` | verify runs only the node IDs of the acceptance scenarios and the task's own tests ([ADR-0033](../../docs/dev/adr/0033-task-scoped-verification.md)) |

## 9 Index of design decisions

### 9.1 Specification (`docs/design/`)

| File | Contents |
|---|---|
| [01-purpose.md](design/01-purpose.md) | Purpose and the definition of success |
| [02-mac-runtime.md](design/02-mac-runtime.md) | Mac execution conditions and the resource policy |
| [03-stack.md](design/03-stack.md) | The adopted stack |
| [04-cases-data.md](design/04-cases-data.md) | Datasets, models, per-case contracts |
| [05-contracts-evidence.md](design/05-contracts-evidence.md) | Contracts, evidence, lineage |
| [06-evaluation.md](design/06-evaluation.md) | Invariants of evaluation |
| [07-serving.md](design/07-serving.md) | Inference, deployment, A/B |
| [08-harness-loops.md](design/08-harness-loops.md) | Harness and loops |
| [09-feedback-human.md](design/09-feedback-human.md) | Feedback, people, the boundary of responsibility |
| [10-security.md](design/10-security.md) | Security and the limits of assurance |
| [11-commands.md](design/11-commands.md) | Command contracts and handoffs |
| [12-drift-detection.md](design/12-drift-detection.md) | Drift detection |
| [13-explainability.md](design/13-explainability.md) | Explainability |
| [14-threat-model.md](design/14-threat-model.md) | Threat model |
| [15-orchestration-and-tuning.md](design/15-orchestration-and-tuning.md) | Temporal and Optuna |
| [16-serving-backends.md](design/16-serving-backends.md) | Per-model-family inference backends and asynchronous inference |
| [17-management-console.md](design/17-management-console.md) | Management console |
| [18-quick-modeling.md](design/18-quick-modeling.md) | Quick validation of tabular data (quick). A sandbox for dev evaluation only |

### 9.2 Design decisions (`docs/dev/adr/`)

| Theme | ADR |
|---|---|
| Boundary, storage, snapshots | [0001](../../docs/dev/adr/0001-project-boundary-and-storage.md) |
| Contracts and canonical JSON | [0004](../../docs/dev/adr/0004-contracts-and-canonical-json.md) |
| Operation policy, the Claude Code adapter and hooks | [0005](../../docs/dev/adr/0005-operation-policy.md), [0006](../../docs/dev/adr/0006-claude-adapter-and-hooks.md) |
| Control ledger, executor, budget | [0009](../../docs/dev/adr/0009-control-plane.md) |
| Fixed splits and point-in-time consistency | [0011](../../docs/dev/adr/0011-splits-and-point-in-time.md) |
| The parallel development harness | [0014](../../docs/dev/adr/0014-parallel-subagents.md) |
| MLflow | [0015](../../docs/dev/adr/0015-mlflow-tracking.md) |
| Freezing candidates, lineage, Model Cards | [0016](../../docs/dev/adr/0016-candidates-lineage-model-cards.md) |
| Drift detection | [0019](../../docs/dev/adr/0019-drift-detection.md), [0020](../../docs/dev/adr/0020-drift-usecases.md) |
| Case adapters and the common entry point | [0021](../../docs/dev/adr/0021-anomaly-adapter.md), [0034](../../docs/dev/adr/0034-m3-case-interfaces.md), [0035](../../docs/dev/adr/0035-acceptance-for-all-cases.md) |
| Evaluation gates, the acceptance evaluator | [0022](../../docs/dev/adr/0022-evaluation-gates.md), [0024](../../docs/dev/adr/0024-acceptance-evaluator.md) |
| Online inference, prediction records | [0023](../../docs/dev/adr/0023-online-serving.md), [0025](../../docs/dev/adr/0025-prediction-records.md) |
| Human release permits (permit) | [0027](../../docs/dev/adr/0027-release-permits.md) |
| Local runtime, Blue-Green | [0029](../../docs/dev/adr/0029-local-runtime.md), [0030](../../docs/dev/adr/0030-blue-green-release.md) |
| Bounded development loop, task-scoped verification | [0031](../../docs/dev/adr/0031-bounded-dev-loop.md), [0033](../../docs/dev/adr/0033-task-scoped-verification.md) |
| Explainability | [0042](../../docs/dev/adr/0042-explainability.md), [0043](../../docs/dev/adr/0043-explanation-library.md), [0046](../../docs/dev/adr/0046-online-explanations.md) |
| Delayed labels, human review | [0050](../../docs/dev/adr/0050-delayed-labels-and-snapshots.md), [0054](../../docs/dev/adr/0054-human-review-queue.md) |
| Experiment loop, operations loop, factory-improvement loop | [0051](../../docs/dev/adr/0051-experiment-loop.md), [0055](../../docs/dev/adr/0055-operations-loop.md), [0056](../../docs/dev/adr/0056-factory-improvement-loop.md) |
| Observability, harness hardening, crash tests, isolation | [0057](../../docs/dev/adr/0057-observability-dashboard.md), [0060](../../docs/dev/adr/0060-harness-hardening.md), [0061](../../docs/dev/adr/0061-crash-matrix.md), [0062](../../docs/dev/adr/0062-security-and-isolation.md) |
| Separation of development and user materials | [0066](../../docs/dev/adr/0066-separate-dev-and-user-materials.md) |
| M7: Temporal, Optuna, tabular models, inference backends | [0067](../../docs/dev/adr/0067-m7-plan.md), [0068](../../docs/dev/adr/0068-temporal-orchestration.md), [0069](../../docs/dev/adr/0069-optuna-tuning.md), [0070](../../docs/dev/adr/0070-tabular-models-and-serving-backends.md) |
| Management console (viewing without authentication, no login) | [0071](../../docs/dev/adr/0071-management-console.md), [0072](../../docs/dev/adr/0072-console-open-read.md), [0073](../../docs/dev/adr/0073-console-usability.md) |
| Claude Code as the main entry point, English/Japanese switching in the console | [0074](../../docs/dev/adr/0074-claude-code-first-and-console-i18n.md) |
| The sandbox for quick validation of tabular data (quick) | [0076](../../docs/dev/adr/0076-quick-modeling.md) |
| Reading the records of development, experiments and inference in the management console (read-only) | [0077](../../docs/dev/adr/0077-console-visibility.md) |

All ADRs are in `docs/dev/adr/`. Planning decisions are in [design-decisions.md](../../docs/dev/plan/design-decisions.md), the state machines in [state-machines.md](../../docs/dev/plan/state-machines.md), the failure table in [failure-scenarios.md](../../docs/dev/plan/failure-scenarios.md), and the mapping between requirements and verification in [traceability.md](../../docs/dev/plan/traceability.md). The milestone plans are `docs/dev/plan/m0.md` to `m11.md`, and the results are in [m7-results.md](../../docs/dev/report/m7-results.md), [m8-results.md](../../docs/dev/report/m8-results.md), [m9-results.md](../../docs/dev/report/m9-results.md) and [m10-results.md](../../docs/dev/report/m10-results.md). Check the implementation status in [status.md](../../docs/dev/plan/status.md) (for developers; a generated file).

## 10 Limits

- **This is for verification.** It is not connected to production business operations, equipment control, medical judgments, or actions against individuals. Success in a local replay is not proof of effectiveness in real business or of causal effects ([01-purpose](design/01-purpose.md)).
- **Scope of measurements.** Measurements were taken only on one Apple M5 Max (RAM 128 GiB, macOS). Intel Macs, the `standard` and `extended` profiles, and MPS are unverified (chapter 6 of [MLOPS_FACTORY.md](MLOPS_FACTORY.md)).
- **The console accepts operations without authentication.** Stop, clear, cancel, and holding or rejecting a review are performed with the authority of the principal resolved at start-up, and any process on the same Mac (including an agent's `curl`) can perform them as the resolved principal. This is an accepted limitation (D-3 of [ADR-0073](../../docs/dev/adr/0073-console-usability.md), chapter 6 of [17-management-console](design/17-management-console.md)). Issuing and revoking permits are not placed in the console.
- **native isolation is logical separation.** Processes of the same OS user can read the registration files and the audit records ([10-security](design/10-security.md)).
- **Temporal is for development.** The dev server is loopback only, with no HA and no fault tolerance (chapter 4 of [15-orchestration-and-tuning](design/15-orchestration-and-tuning.md)).
- **Browser checks.** Checks in a real browser cover only chromium. Firefox and WebKit are unverified ([ADR-0074](../../docs/dev/adr/0074-claude-code-first-and-console-i18n.md)).
- **Japanese translations and the glossary.** The mechanical checks cover key matching and English leaking into Japanese, but the naturalness of the translations is checked by a human ([ADR-0073](../../docs/dev/adr/0073-console-usability.md), [ADR-0074](../../docs/dev/adr/0074-claude-code-first-and-console-i18n.md)).
- **Patterns for requests to Claude Code.** The example requests in the documents are patterns for how to write them; Claude Code's responses have not been checked (unless there is a record from a real Claude).
- **Discrepancies between documents and top-of-file descriptions.** The top-of-file descriptions of `src/mlops_factory/pipelines/stage.py` and of each case in `src/mlops_factory/cases/` still contain descriptions of the retired DVC. They are part of the stage cache key, so they have not been edited just for the descriptions. DVC has been retired (J04 of [15-orchestration-and-tuning](design/15-orchestration-and-tuning.md)). The specification and the ADRs are canonical.
- **quick for tabular data.** A sandbox for dev evaluation only, separate from the six cases. It is not connected to acceptance evaluation, permits, deployment or the Registry. The results are descriptions within the sample (the limits for users are in chapter 8 of the [quick guide](user/guides/quick-modeling.md), and the specification is chapter 11 of [18-quick-modeling](design/18-quick-modeling.md)).
- **Unresolved operations.** There is no CLI to clear the `owner_dead` mark of the `stage cache` ([temporal runbook](user/runbooks/temporal.md)). Releasing the budget held by `lost` is for a human to judge (chapter 7 of [15-orchestration-and-tuning](design/15-orchestration-and-tuning.md)).
