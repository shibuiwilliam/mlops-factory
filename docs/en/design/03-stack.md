<!-- translation-of: docs/design/03-stack.md sha256:9ea64a0c6a398bec649cde5372d0775dd1a244ea2b405faeefe35b38c5aa2514 -->
> English translation of [docs/design/03-stack.md](../../design/03-stack.md). The Japanese original is canonical; if they differ, the original is right.

# Adopted stack

> Split out of CLAUDE.md §4 (2026-11-14). Part of the canonical source of the purpose and constraints; the summary is in CLAUDE.md.

Choosing product names is distinguished from proving dependency versions. The following are adopted; the exact versions, Python patch, model revisions and licences are confirmed in the initial spike and pinned in `uv.lock` and the asset manifest. It is not claimed that the whole combination was verified to work at design time.

| Responsibility | Adopted OSS and libraries | Reason for selection and boundary |
|---|---|---|
| Environment and CLI | uv, Python, Typer, Pydantic, PyYAML's safe loader | Execution with a lock and typed boundaries. Arbitrary Python is not reconstructed from YAML |
| Quality | pytest, Hypothesis, Ruff (including mandatory annotations), ty (type checking; migrated from mypy in M13, and mypy was removed from the dependencies), pip-audit | Machine checks of contracts, properties and failure recovery. A missing type-checking configuration is treated as a failure |
| Data | pandas, NumPy, SciPy, PyArrow, openpyxl | CSV/Parquet/small XLSX. Requires no large additional platform |
| Version control of data and DAGs | Git, Temporal (workflow and stage cache; DVC was retired on 2026-11-21), local files | Re-running stages based on inputs and dependencies. The stage cache is not treated as a backup |
| Tabular ML | scikit-learn, skops | Preprocessing is included in the Pipeline, trainable on the CPU. The types for persistence are explicitly restricted |
| Image and NLP | PyTorch, torchvision, timm, sentence-transformers, huggingface-hub, safetensors | Small models, pinned weight revisions, no external inference API needed |
| Experiments and model registration | MLflow, dedicated SQLite, local artifact store | Experiment UI and model version management. A DB backend is used for the Registry |
| Control, jobs and audit | SQLite, standard subprocess, psutil, filelock | A small state machine and supervising process limited to a single host |
| Online and operations API | FastAPI, Uvicorn, httpx | Exposes the common contract over HTTP. Heavy inference is separated from the event loop |
| Batch inference | Common Predictor, Parquet, CLI worker | Uses the same model bundle and transformations as online |
| Aggregation and monitoring | DuckDB, Evidently, matplotlib | Reads Parquet and generates HTML/JSON for EDA, quality and drift |
| Lineage | OpenLineage Python client/schema, local JSON events | Records Job/Run/Dataset. No dedicated server needed |
| Human review | A small local HTML screen on FastAPI | Implements label correction, hold, deployment approval and audit in one contract |

Temporal workflows handle the pipeline DAG and its execution (DVC retired in J04), MLflow handles experiments and the Registry, and the Factory controller handles budgets, approvals and the outer state transitions. Responsibility for retries is not duplicated. Kubernetes, Kubeflow, Ray, Kafka, Redis, Feast, external DBs and permanent GPUs are not included in the initial configuration.

The MLflow DB and the Factory control DB are kept separate. DuckDB is used to analyse immutable Parquet and is not used as the control ledger that multiple processes update. An MLflow Registry alias is a mutable reference; at deployment the numeric version and the artifact digest are pinned. [MLflow backend](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/), [Registry](https://mlflow.org/docs/latest/ml/model-registry/), [DVC pipelines](https://doc.dvc.org/user-guide/pipelines)

```mermaid
flowchart LR
    H[人間: 目的・契約・承認] --> C[契約とタスク]
    C --> A[Claude Code: 実装・仮説・診断]
    A --> T[型付きCLIと開発ハーネス]
    T --> W[Factory controller: 状態・予算・停止]
    W --> P[Temporal workflow: 取得・検査・変換・学習]
    P --> M[MLflowと固定された候補束]
    M --> E[固定版の受入評価器]
    E --> R[配備許可とrelease controller]
    R --> S[RouterとBlue/Green・Batch]
    S --> F[推論記録・遅延ラベル・人手レビュー]
    F --> W
    F --> K[工場改善の回帰ケース]
    K --> T
```

## Stack changed in M7 (implemented, [ADR-0067](../../dev/adr/0067-m7-plan.md))

The table and diagram above are the **current** stack after M7. In M7 ([m7.md](../../dev/plan/m7.md)) it was changed as follows. As of 2026-11-22, 26 of 28 tasks were done. K05 (documents) was being written, and T07 (full regression) had not been run. Measurements and limits are in [m7-results](../../dev/report/m7-results.md).

| Responsibility | After the M7 change | Scope and limits | Details |
|---|---|---|---|
| Pipeline definition and execution | Temporal workflow (`CasePipelineWorkflow`) and stage activities. Re-run decisions use the stage cache. DVC retired (J04, after the equivalence check) | `factory pipeline run` handles one case at a time. `pipeline status` and `cancel` were not built (use `factory temporal workflow status｜cancel`) | [15](15-orchestration-and-tuning.md), ADR-0068 |
| Parameter search | Optuna (inside the ranges of `TUNABLES`, only on the dev validation split) | anomaly_demo and forecast_demo only. No parallel trials and no pruner | [15](15-orchestration-and-tuning.md), ADR-0069 |
| Tabular ML | + dependency group `tabular` (XGBoost, LightGBM; native format, no pickle) | Candidates added for fraud_demo and forecast_demo. dev evaluation only; acceptance evaluation has not been run | [16](16-serving-backends.md), ADR-0070 |
| Inference | `InferenceBackend` is measured and chosen per model family, and the candidate records it in `candidate.v2`. An asynchronous job API (`/v1/jobs`) was added. M5 candidates are `legacy` | No serving framework was adopted (a design decision; not measured). The default is native (the default was not changed even where ONNX is faster for a family) | [16](16-serving-backends.md), ADR-0070 |
| Browser entry point | + management console (TypeScript in `console/`, FastAPI backend on `127.0.0.1:8300`) | Read-only screens and operations that go through the existing policy. Review operations are hold and reject only (correction and approval not implemented) | [17](17-management-console.md), ADR-0071 |

Temporal is used as a single `127.0.0.1` dev server (for development; not for HA or production), and is not turned into Docker, an external DB or a cluster. Responsibility for retries is not duplicated (training is not retried automatically). The policy of not using Kubernetes and the like is unchanged.

**What was added in M16 and M17 ([ADR-0083](../../dev/adr/0083-plugin-project-environment.md), [ADR-0084](../../dev/adr/0084-m17-versioned-changes.md))**: the canonical source of the state is `tasks/V06.yaml`, `tasks/V07.yaml`, `tasks/V09.yaml` and `tasks/V12.yaml` (all done). The choices in the table above were not changed.

- **Pinning of dependencies**: Linux arm64 was added to the environments `uv.lock` resolves for (`environments` in `[tool.uv]` of `pyproject.toml`) (V09). What is installed on macOS was not changed (confirmed by evaluating the markers for the two kinds of Mac). 19 Linux-only packages were added; on Linux aarch64 torch resolves to the CUDA build, so the `vision` and `nlp` groups are not installed in the default container image.
- **Docker**: only the container ComputeRunner (V09) uses this Mac's Docker Desktop (linux/arm64). The image is built from the Linux arm64 resolution of `uv.lock` with hash checking (the base image is pinned by digest) and is identified by its content digest. There is no operation allowed to run in a container yet (a human decision). The policy of not turning Temporal, an external DB or a cluster into Docker (the paragraph below) is unchanged.
- **Cloud**: no cloud SDK was added (the requester's decision). The S3-compatible ObjectStore (V07, `src/mlops_factory/adapters/s3/`) and the remote ComputeRunner (V12, `src/mlops_factory/adapters/remote/`) are written with the standard library's HTTP (S3's SigV4 signing is also the standard library) and were tested with fake transports and a loopback server. Behaviour against a real cloud, real S3 and HTTPS is unverified. For both the default stays local, and a person chooses them in the composition root's settings.
- **Plugins**: the torch tabular plugin (V06, `plugins/torch_tabular/`) uses the main body's pinned torch through the execution environment `project` and adds no dependency.
