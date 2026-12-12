"""P02 (design 19 §1-§2, ADR-0079): the layer boundaries, the import cycles and the third-party imports.

The static import graph of `src/mlops_factory` is read with `ast` (nothing is imported, no subprocess).
Every import counts, and each edge carries its kind:

- `module`: at module level (also class bodies and module-level `try`), executed on import;
- `function`: inside a function, method or lambda (a lazy import), executed when it runs;
- `dynamic`: `importlib.import_module(...)`/`__import__(...)` with a literal target, also through a local
  alias or `getattr(importlib, "import_module")`; a relative target is resolved with a literal `package=`;
  an f-string counts as the package its constant prefix names (`f"pkg.sub.{kind}_x"` -> `pkg.sub`);
- `named`: code loaded by a name or path the reader cannot see: `import_module` of a variable, a relative
  name without a literal `package=`, an f-string whose prefix is the package root (`f"mlops_factory.{x}"`
  could be any module), `spec_from_file_location`/`exec_module`/`load_module`, `runpy`, and the builtins
  `exec`/`compile`/`eval`. Every module that does this is declared in `OPAQUE_IMPORTS` with its targets
  (written in the module), and every factory module named by a string in it must be a declared target;
  the declared targets become edges;
- `type_checking`: under `if TYPE_CHECKING:`; never executed.

`from pkg import attr, sub` gives edges to `pkg.sub` and to `pkg`. Importing `a.b.c` runs the `__init__` of
`a.b` first: such parent packages (except the importer's own and the package root) become implicit edges,
used for the cycles only.

How the kinds are used:

- P02-S1 (layers): every explicit kind. A type-only import still couples the layers, so it needs the same
  allowance (the kind is shown in the failure message). The allowance lists module pairs: a pair not
  listed fails, a listed pair no longer found fails; another import statement inside a listed pair passes.
  Product imports of the development layer are checked by `tests/unit/test_architecture_boundaries.py`
  (ADR-0066, one definition); here the layer table is held equal to the materials map's `dev`.
- P02-S2 (cycles): three graphs, each at package and at module level, each with a ceiling. `import` has
  the module-level imports only (the cycles that run on import); `runtime` has every kind but
  `type_checking` (those imports never run); `all` adds them, so a type-only import that closes a cycle is
  still counted there. Implicit parent-package edges are in all three.
- P02-S3 (third-party imports): every kind. A vendor SDK or ML library (VENDORS) may be imported only at a
  listed place (a module, or a named ML package, design 19 §2); development modules (`spike`, `testing`)
  are not product code and have no places. Every other non-stdlib top-level name imported anywhere must be
  in GENERAL_DEPENDENCIES, so an unknown SDK fails.

Every list and ceiling only shrinks: an allowance pair, an opaque declaration, a vendor place or a general
dependency nobody uses fails, and a ceiling above the measured value fails with the number to lower it to.

Limitations (stated, not checked):

- The baseline lives in this file, which is not a protected path. One edit that adds a violation and also
  adds its allowance, or raises a ceiling, passes; only review of this file catches it (P07 and P08 are
  expected to edit the lists).
- Imports hidden in data that is executed elsewhere (a subprocess `python -m pkg`, a uvicorn
  `"pkg.mod:app"` string, code inside string templates) are process boundaries, not imports, and are not
  read. A string naming a module counts only in a module declared in `OPAQUE_IMPORTS`.
- Package-wide vendor places (ML packages) admit a new module of the package importing the same library.
"""

from __future__ import annotations

import ast
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pytest

from mlops_factory import layout
from mlops_factory.testing import materials

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
PACKAGE = SRC / "mlops_factory"
ROOT_PACKAGE = "mlops_factory"

IMPORT_KINDS = frozenset({"module"})
RUNTIME_KINDS = frozenset({"module", "function", "dynamic", "named"})
ALL_KINDS = RUNTIME_KINDS | {"type_checking"}
GRAPH_KINDS = {"import": IMPORT_KINDS, "runtime": RUNTIME_KINDS, "all": ALL_KINDS}
_IMPORT_CALLS = frozenset({"import_module", "__import__"})
# functions that execute code they get by name or path; as attributes or local aliases
_FILE_LOADERS = frozenset({"spec_from_file_location", "spec_from_loader", "exec_module", "load_module"})
_RUNPY = frozenset({"run_module", "run_path"})
_BUILTIN_LOADERS = frozenset({"exec", "compile", "eval"})  # only as bare names (`re.compile` is not one)
_LOADING = _IMPORT_CALLS | _FILE_LOADERS | _RUNPY | _BUILTIN_LOADERS
_DOTTED = re.compile(r"^mlops_factory(\.[A-Za-z_]\w*)+$")


# ================================================================================ the recorded state


# (importer prefix, imported prefix, reason, module pairs): today's imports against the layer direction.
# Each pair is "importer -> imported" (modules, relative to `mlops_factory`); a pair not listed fails, a
# listed pair no longer found fails (shrink only). An extra import statement inside a listed pair passes.
# Measured 2026-12-03 (P02): 21 entries, 55 module pairs, 70 import statements.
# P07 (2026-12-04): runtime.review keeps its two pairs (see TRACKING_DIRECT); the local tracker and registry
# add adapters.local.tracking -> tracking.{mlflow_adapter, server}: they wrap the byte-pinned
# tracking/mlflow_adapter.py (a pipeline code dep), which cannot move under adapters/ before the M17 re-pin.
# 22 entries, 57 module pairs.
LAYER_ALLOWED: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "mlops_factory.cases",
        "mlops_factory.tracking",
        "each case pipeline and candidate records its runs and model versions in MLflow by lazy imports of "
        "tracking.server and tracking.mlflow_adapter; the case packages are byte-pinned (design 19 §7), so "
        "they move to the ExperimentTracker and ModelRegistry ports (P07) only with the M17 re-pin",
        (
            "cases.anomaly_demo.candidate -> tracking.mlflow_adapter",
            "cases.anomaly_demo.pipeline -> tracking.mlflow_adapter",
            "cases.anomaly_demo.pipeline -> tracking.server",
            "cases.forecast_demo.candidate -> tracking.mlflow_adapter",
            "cases.forecast_demo.pipeline -> tracking.mlflow_adapter",
            "cases.forecast_demo.pipeline -> tracking.server",
            "cases.fraud_demo.candidate -> tracking.mlflow_adapter",
            "cases.fraud_demo.pipeline -> tracking.mlflow_adapter",
            "cases.fraud_demo.pipeline -> tracking.server",
            "cases.nlp_demo.candidate -> tracking.mlflow_adapter",
            "cases.nlp_demo.pipeline -> tracking.mlflow_adapter",
            "cases.nlp_demo.pipeline -> tracking.server",
            "cases.recommendation_demo.candidate -> tracking.mlflow_adapter",
            "cases.recommendation_demo.pipeline -> tracking.mlflow_adapter",
            "cases.recommendation_demo.pipeline -> tracking.server",
            "cases.vision_demo.candidate -> tracking.mlflow_adapter",
            "cases.vision_demo.pipeline -> tracking.mlflow_adapter",
            "cases.vision_demo.pipeline -> tracking.server",
        ),
    ),
    (
        "mlops_factory.cases",
        "mlops_factory.orchestration",
        "the fraud and forecast candidates read the pipeline spec and params (orchestration.spec) to "
        "compute the stage cache key they pin; byte-pinned case code (design 19 §7)",
        (
            "cases.forecast_demo.candidate -> orchestration.spec",
            "cases.fraud_demo.candidate -> orchestration.spec",
        ),
    ),
    (
        "mlops_factory.backends.matrix_backend",
        "mlops_factory.runtime.manifest",
        "the thread limit of a matrix backend is read from the running supervisor's manifest when there is "
        "one (lazy, best effort)",
        ("backends.matrix_backend -> runtime.manifest",),
    ),
    (
        "mlops_factory.runtime",
        "mlops_factory.tracking",
        "the supervisor starts and watches the MLflow server (tracking.server, tracking.env: process and "
        "environment, not tracker operations); the review process builds the Model Cards' TrackingStore "
        "from tracking.mlflow_adapter, because importing the composition root from runtime would close an "
        "import cycle (P02-S2 ceiling; see TRACKING_DIRECT)",
        (
            "runtime.manifest -> tracking.server",
            "runtime.review -> tracking.mlflow_adapter",
            "runtime.review -> tracking.server",
            "runtime.supervisor -> tracking.env",
            "runtime.supervisor -> tracking.server",
        ),
    ),
    (
        "mlops_factory.release",
        "mlops_factory.tracking",
        "release slots keep the MLflow server's port free and give workers its no-proxy environment "
        "(process and environment, not tracker or registry operations, so not the P07 ports)",
        (
            "release.slots -> tracking.env",
            "release.slots -> tracking.server",
        ),
    ),
    (
        "mlops_factory.orchestration",
        "mlops_factory.tracking",
        "the Temporal worker and the inference activity set the offline MLflow environment before a stage "
        "imports MLflow (environment, not tracker operations, so not the P07 ports)",
        (
            "orchestration.inference -> tracking.env",
            "orchestration.worker -> tracking.env",
        ),
    ),
    (
        "mlops_factory.approval",
        "mlops_factory.tracking",
        "the approval desk reads the tracking run for Model Cards through tracking.mlflow_adapter; "
        "approval/cli.py was outside P07's paths, and the composition root cannot be imported from approval "
        "without closing an import cycle (P02-S2 ceiling; see TRACKING_DIRECT)",
        ("approval.cli -> tracking.mlflow_adapter",),
    ),
    (
        "mlops_factory.adapters",
        "mlops_factory.tracking",
        "the local ExperimentTracker and ModelRegistry (P07) wrap tracking/mlflow_adapter.py, which is "
        "byte-pinned (a pipeline code dep, design 19 §7) and so stays in tracking until the M17 re-pin, and "
        "find the running factory server by tracking.server's state file, as the case pipelines do",
        (
            "adapters.local.tracking -> tracking.mlflow_adapter",
            "adapters.local.tracking -> tracking.server",
        ),
    ),
    (
        "mlops_factory.approval",
        "mlops_factory.obs",
        "the approval audit redacts free text with obs.log.redact, the one redaction rule of the factory",
        ("approval.tokens -> obs.log",),
    ),
    (
        "mlops_factory.loops.experiment",
        "mlops_factory.obs",
        "the experiment loop redacts proposer output with obs.log.redact, the one redaction rule of the "
        "factory",
        ("loops.experiment.proposers -> obs.log",),
    ),
    (
        "mlops_factory.evaluation",
        "mlops_factory.serving",
        "acceptance loads the fixed candidate through serving.loader so that the evaluated Predictor is the "
        "one that serves (design 07: one Predictor)",
        ("evaluation.acceptance -> serving.loader",),
    ),
    (
        "mlops_factory.lineage",
        "mlops_factory.backends",
        "freeze records the BackendInfo of a candidate (backends.registry) in the frozen candidate contract",
        ("lineage.freeze -> backends.registry",),
    ),
    (
        "mlops_factory.lineage",
        "mlops_factory.skops_io",
        "freeze and the toy lineage verify skops files with the guarded skops loader (no pickle)",
        (
            "lineage.freeze -> skops_io",
            "lineage.toy -> skops_io",
        ),
    ),
    (
        "mlops_factory.lineage",
        "mlops_factory.tabular",
        "freeze loads tabular/formats.py by file path to check native booster files without running the "
        "tabular package (OPAQUE_IMPORTS)",
        ("lineage.freeze -> tabular.formats",),
    ),
    (
        "mlops_factory.lineage",
        "mlops_factory.orchestration",
        "freeze recomputes the stage cache key from the pipeline spec, the ledger events and the stage "
        "cache to prove the candidate's provenance",
        (
            "lineage.freeze -> orchestration.ledger",
            "lineage.freeze -> orchestration.spec",
            "lineage.freeze -> orchestration.stagecache",
        ),
    ),
    (
        "mlops_factory.lineage",
        "mlops_factory.explain",
        "freeze verifies stored explanation reports and Model Cards render them (lazy imports and one "
        "TYPE_CHECKING import)",
        (
            "lineage.freeze -> explain.contracts",
            "lineage.freeze -> explain.store",
            "lineage.model_card -> explain.contracts",
            "lineage.model_card -> explain.report",
            "lineage.model_card -> explain.source",
            "lineage.model_card -> explain.store",
        ),
    ),
    (
        "mlops_factory.lineage",
        "mlops_factory.tuning",
        "Model Cards link the Optuna search report of a candidate (tuning.report, lazy and TYPE_CHECKING)",
        ("lineage.model_card -> tuning.report",),
    ),
    (
        "mlops_factory.interfaces",
        "mlops_factory.batch",
        "the batch interface names its runner (`batch.run:run_batch`) and imports it by name "
        "(OPAQUE_IMPORTS)",
        ("interfaces.batch -> batch.run",),
    ),
    (
        "mlops_factory.interfaces",
        "mlops_factory.labeling",
        "the labeling interface names its queue (`labeling:open_queue`) and imports it by name "
        "(OPAQUE_IMPORTS)",
        ("interfaces.labeling -> labeling",),
    ),
    (
        "mlops_factory.interfaces",
        "mlops_factory.cases",
        "the predictor interface resolves `cases.<case>.predictor:load` by name for the six cases "
        "(OPAQUE_IMPORTS)",
        ("interfaces.predictor -> cases",),
    ),
    (
        "mlops_factory.contracts",
        "mlops_factory.abtest",
        "schema versions whose models live in abtest are imported on first use by name (LAZY_MODELS, "
        "OPAQUE_IMPORTS)",
        (
            "contracts.registry -> abtest.online",
            "contracts.registry -> abtest.plan",
            "contracts.registry -> abtest.report",
        ),
    ),
    (
        "mlops_factory.contracts",
        "mlops_factory.explain",
        "the explanation report schema's model lives in explain and is imported on first use by name "
        "(LAZY_MODELS, OPAQUE_IMPORTS)",
        ("contracts.registry -> explain.contracts",),
    ),
)

# (module, targets, reason): the modules that import or execute code by a name or path the reader cannot see
# (import_module of a variable, spec_from_file_location, exec_module, runpy, exec, compile). Every such
# module is listed; each target must be written in the module (a module name, the package of an f-string,
# or the quoted parts of its file path); and every factory module named by a string in a listed module must
# be under a target. Shrink only.
OPAQUE_IMPORTS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "mlops_factory.backends.matrix_backend",
        (
            "mlops_factory.backends.sklearn_backend",
            "mlops_factory.backends.xgboost_backend",
            "mlops_factory.backends.lightgbm_backend",
            "mlops_factory.backends.numpy_backend",
        ),
        "`_MODULES` maps a recorded backend kind to its module, imported by name so a matrix candidate loads "
        "only its own library",
    ),
    (
        "mlops_factory.cases",
        ("mlops_factory.cases",),
        "`case_module` imports `<package>.<case>[.<name>]` for a built-in case of the case registry (its own "
        "subpackages)",
    ),
    (
        "mlops_factory.cases.recommendation_demo.predictor",
        (
            "mlops_factory.backends.numpy_backend",
            "mlops_factory.canonical",
            "mlops_factory.cases.recommendation_demo",
            "mlops_factory.cases.recommendation_demo.artifacts",
            "mlops_factory.cases.recommendation_demo.cleaning",
            "mlops_factory.cases.recommendation_demo.data",
            "mlops_factory.cases.recommendation_demo.models",
            "mlops_factory.interfaces.cases",
            "mlops_factory.backends.matrix_backend",
            "mlops_factory.backends.registry",
            "mlops_factory.contracts.manifests",
            "mlops_factory.interfaces.predictor",
        ),
        "`predictor_code_files` imports every module of PREDICTOR_MODULES to hash the code that computes a "
        "score (the pinned set); the four TYPE_ONLY_MODULES are named in the file too and imported "
        "statically",
    ),
    (
        "mlops_factory.evaluation.bundle",
        (),
        "`namespace_problems` executes again (exec of compile) the hashed evaluator sources of modules that "
        "are already loaded, to compare their namespaces; it imports nothing new",
    ),
    (
        "mlops_factory.lineage.freeze",
        ("mlops_factory.tabular.formats",),
        "`_native_formats` loads tabular/formats.py by file path (spec_from_file_location, exec_module) so "
        "that verifying a candidate does not run the tabular package `__init__` (boosters, torch guard)",
    ),
    (
        "mlops_factory.contracts.registry",
        (
            "mlops_factory.explain.contracts",
            "mlops_factory.abtest.plan",
            "mlops_factory.abtest.report",
            "mlops_factory.abtest.online",
            "mlops_factory.contracts.demo_contracts",
        ),
        "`model_for` imports the model of a lazy schema version (LAZY_MODELS) on first use",
    ),
    (
        "mlops_factory.interfaces.batch",
        ("mlops_factory.batch.run",),
        "`resolve_runner` imports BATCH_RUNNER by name",
    ),
    (
        "mlops_factory.interfaces.labeling",
        ("mlops_factory.labeling",),
        "the review queue implementation (IMPLEMENTATION) is imported by name on first use",
    ),
    (
        "mlops_factory.interfaces.predictor",
        ("mlops_factory.cases",),
        "`resolve_loader` imports `mlops_factory.cases.<case>.predictor` (LOADERS, an f-string per case)",
    ),
    (
        "mlops_factory.tabular.process",
        ("xgboost", "lightgbm"),
        "BOOSTER_MODULES are imported first and by name, before anything can import torch (spike S2-35)",
    ),
)


@dataclass(frozen=True)
class CycleCount:
    components: int  # strongly connected components that contain a cycle
    nodes: int  # nodes on a cycle
    edges: int  # edges inside those components (each lies on a cycle)


# Ceilings measured on 2026-12-03 (P02, second round) on the working tree while P03 (ports) and P05 (cycle
# removal) were editing it; P05 lowers them. They can only go down: lower them when the measured value falls.
# Graphs: `import` = module-level imports only (what runs on import; no module-level cycle);
# `runtime` = every kind but `type_checking`; `all` = every kind. Each graph includes the implicit edges to
# the parent packages whose `__init__` runs first. The package level counts one component of 28 packages.
# The ratchet is on `nodes` and `edges`: any new cycle adds an edge inside a component, and every removed
# cycle takes edges out. `components` is recorded with them and must match when they match; it is updated
# (in either direction: a split raises it) in the same change that lowers `nodes` or `edges`.
CYCLE_CEILING: dict[tuple[str, str], CycleCount] = {
    ("import", "package"): CycleCount(components=2, nodes=7, edges=10),  # P05: batch, explain, tuning out
    ("import", "module"): CycleCount(components=0, nodes=0, edges=0),
    # M15 (2026-12-05): 28 -> 30 nodes, 176 -> 186 edges. `agents` (guard, adapters, broker) and `isolation`
    # (the agent boundary) joined the package component through LAZY imports in both directions
    # (harness.hooks/claude_adapter and loops.dev use agents; agents uses harness.parallel/tasks and
    # loops.protected/prompt). The module-level graphs and the import-time graph are unchanged. Raised once,
    # recorded in docs/dev/report/m15-results.md; the injection seam of M17 is where they come out.
    ("runtime", "package"): CycleCount(components=1, nodes=30, edges=186),
    ("runtime", "module"): CycleCount(components=9, nodes=49, edges=90),
    ("all", "package"): CycleCount(components=1, nodes=30, edges=186),  # M15: see `runtime`
    ("all", "module"): CycleCount(components=9, nodes=49, edges=90),
}


# top-level import names of vendor SDKs and ML libraries (design 19 §2: vendor SDKs only behind adapters and
# plugins; ML libraries only in named packages). The cloud SDKs are not dependencies: no place is allowed.
VENDORS: frozenset[str] = frozenset(
    {
        # platforms the factory runs on
        "mlflow",
        "temporalio",
        "optuna",
        "openlineage",
        "evidently",
        # the agent broker's protocol SDK (M15 G15, the user's decision of 2026-12-05)
        "mcp",
        # cloud SDKs (none allowed today)
        "boto3",
        "botocore",
        "google",
        "azure",
        # ML libraries
        "sklearn",
        "skops",
        "xgboost",
        "lightgbm",
        "torch",
        "torchvision",
        "timm",
        "safetensors",
        "transformers",
        "tokenizers",
        "sentence_transformers",
        "huggingface_hub",
        "onnx",
        "onnxruntime",
    }
)

# (top-level name, reason): third-party packages that are not vendor SDKs or ML libraries. Every top-level
# name imported anywhere in src/mlops_factory (development modules included) that is not in the standard
# library must be in VENDORS or here, so an unknown SDK (anthropic, openai, s3fs, wandb, catboost, ...) fails.
_CORE = "a locked core dependency of the factory (pyproject `dependencies`)"
GENERAL_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("numpy", "arrays and numerics; " + _CORE),
    ("pandas", "tables of the cases and the quick runs; " + _CORE),
    ("scipy", "statistics of evaluation, drift and A/B; " + _CORE),
    ("pyarrow", "Parquet files of data and predictions; " + _CORE),
    ("pydantic", "the contract models; " + _CORE),
    ("pydantic_core", "the validation errors of the pydantic contract models (a pydantic dependency)"),
    ("typer", "the command line; " + _CORE),
    ("fastapi", "the serving, console and approval web apps (loopback); " + _CORE),
    ("starlette", "request and response types of the FastAPI apps (a FastAPI dependency)"),
    ("uvicorn", "runs the loopback web apps; " + _CORE),
    ("httpx", "HTTP client for loopback calls and pinned downloads; " + _CORE),
    ("yaml", "task, pipeline and policy files (safe_load only); " + _CORE),
    ("psutil", "resource measurement and process supervision; " + _CORE),
    ("filelock", "file locks of the stores and the ledger; " + _CORE),
    ("duckdb", "queries of the observation dashboard over local files; " + _CORE),
    ("jsonschema", "validation against the JSON schemas of the contracts; " + _CORE),
    ("matplotlib", "optional charts of EDA and quick reports (reports group)"),
    ("threadpoolctl", "limits the BLAS and OpenMP threads of a process (a scikit-learn dependency)"),
    (
        "packaging",
        "parses requirements and versions in the supply-chain checks (transitive, always installed)",
    ),
    ("attr", "the attrs classes of the OpenLineage client events (an openlineage dependency)"),
    (
        "sqlalchemy",
        "the MLflow adapter classifies the database errors of the MLflow store (an mlflow dependency)",
    ),
    ("urllib3", "the MLflow adapter classifies the HTTP errors of the MLflow client (an mlflow dependency)"),
    ("pytest", "development only: the harness reads pytest reports and failures (dev group)"),
)

_ML_PACKAGE = "an ML package named by design 19 §1 (the ML layer); ML libraries may be imported in it"
_TEMPORAL = (
    "the Temporal implementation (workflow definitions, activities, worker, payload guard, client helpers); "
    "the Orchestrator port's local adapter wraps it (P08)"
)
_MLFLOW = (
    "the MLflow SDK behind tracking.mlflow_adapter, which the local ExperimentTracker and ModelRegistry wrap "
    "(P07); who still calls that module directly is TRACKING_DIRECT"
)
_OPTUNA = "Optuna is the bounded parameter search (ADR-0069)"
_QUICK_SKLEARN = "quick modeling builds its scikit-learn baselines and features itself (design 18, dev only)"

# (module or ML package, vendor top-level name, reason): the places that import a vendor SDK. Shrink only.
# Measured 2026-12-03 (P02): 43 entries covering 61 (product module, vendor) pairs at 148 import sites.
# P07 (2026-12-04): quick.pipeline no longer imports mlflow (quick's record goes through the tracker port and
# quick.record loads MLflow through tracking.mlflow_adapter); 42 entries.
# P08 (2026-12-04): the Orchestrator port's local adapter (adapters.local.orchestrator) is a new place, the
# vendor place design 19 §2 names. The ledger activities (`PipelineActivities`) moved from
# orchestration.ledger into orchestration.worker (which registers them and was already a place), so
# orchestration.ledger imports no Temporal module and left the list. Who still uses the Temporal
# implementation outside orchestration is TEMPORAL_DIRECT (P08-S2); 42 entries.
VENDOR_ALLOWED: tuple[tuple[str, str, str], ...] = (
    # ML layer packages (design 19 §2: ML libraries only in named packages)
    ("mlops_factory.cases", "sklearn", _ML_PACKAGE),
    ("mlops_factory.cases", "torch", _ML_PACKAGE + " (vision and nlp)"),
    ("mlops_factory.cases", "safetensors", _ML_PACKAGE + " (weights without pickle)"),
    ("mlops_factory.cases", "timm", _ML_PACKAGE + " (vision transfer)"),
    ("mlops_factory.cases", "tokenizers", _ML_PACKAGE + " (nlp)"),
    ("mlops_factory.cases", "transformers", _ML_PACKAGE + " (nlp encoder)"),
    ("mlops_factory.backends", "sklearn", _ML_PACKAGE + " (the sklearn backend)"),
    ("mlops_factory.backends", "torch", _ML_PACKAGE + " (the torch backend)"),
    (
        "mlops_factory.backends",
        "onnx",
        _ML_PACKAGE + " (the torch backend checks for it before an ONNX export)",
    ),
    ("mlops_factory.backends", "onnxruntime", _ML_PACKAGE + " (the onnx backend)"),
    ("mlops_factory.backends", "safetensors", _ML_PACKAGE + " (the torch backend's weights)"),
    (
        "mlops_factory.backends",
        "transformers",
        _ML_PACKAGE + " (the torch backend builds the MiniLM encoder)",
    ),
    ("mlops_factory.tabular", "xgboost", _ML_PACKAGE + " (the only place that imports the boosters)"),
    ("mlops_factory.tabular", "lightgbm", _ML_PACKAGE + " (the only place that imports the boosters)"),
    ("mlops_factory.skops_io", "skops", _ML_PACKAGE + " (the guarded skops loader)"),
    (
        "mlops_factory.data.materialize",
        "huggingface_hub",
        "downloads the pinned public model snapshots from the Hugging Face hub at fetch time",
    ),
    # outside the ML layer
    (
        "mlops_factory.lineage.toy",
        "sklearn",
        "the toy lineage trains a tiny IsolationForest to exercise freeze",
    ),
    (
        "mlops_factory.lineage.freeze",
        "safetensors",
        "freeze validates safetensors headers of candidate files",
    ),
    (
        "mlops_factory.doctor",
        "torch",
        "doctor reports whether torch imports and MPS is available (design 02: MPS only when checked)",
    ),
    ("mlops_factory.quick.features", "sklearn", _QUICK_SKLEARN),
    ("mlops_factory.quick.metrics", "sklearn", _QUICK_SKLEARN),
    ("mlops_factory.quick.models", "sklearn", _QUICK_SKLEARN),
    ("mlops_factory.quick.profile", "sklearn", _QUICK_SKLEARN),
    ("mlops_factory.tracking.env", "mlflow", "turns MLflow telemetry off before use; " + _MLFLOW),
    ("mlops_factory.tracking.mlflow_adapter", "mlflow", "the MLflow adapter itself; " + _MLFLOW),
    ("mlops_factory.agents.mcp_broker", "mcp", "the typed-operation broker served over MCP (M15 G15)"),
    ("mlops_factory.tuning.study", "optuna", _OPTUNA + "; the study is created here"),
    ("mlops_factory.quick.tune", "optuna", _OPTUNA + "; quick modeling searches with it (dev only)"),
    ("mlops_factory.console.e2echeck", "optuna", _OPTUNA + "; the console e2e fixture writes a study"),
    ("mlops_factory.lineage.openlineage", "openlineage", "writes OpenLineage events of a freeze"),
    ("mlops_factory.monitoring.drift.html", "evidently", "the optional Evidently drift page (reports group)"),
    (
        "mlops_factory.batch.workflow",
        "temporalio",
        "the batch workflow definition (J05) lives in the batch package, outside orchestration; see "
        "TEMPORAL_DIRECT",
    ),
    (
        "mlops_factory.console.actions",
        "temporalio",
        "the console cancels a workflow with the SDK's status enum; console/ was outside P08's paths (see "
        "TEMPORAL_DIRECT)",
    ),
    (
        "mlops_factory.pipelines.runner",
        "temporalio",
        "the pipeline runner registers an activity and starts workflows with today's resume semantics, "
        "which the Orchestrator port does not offer; outside P08's paths (see TEMPORAL_DIRECT)",
    ),
    (
        "mlops_factory.adapters.local.orchestrator",
        "temporalio",
        "the Orchestrator port's local adapter (P08): the vendor place design 19 §2 names for an SDK",
    ),
    ("mlops_factory.orchestration.activities", "temporalio", _TEMPORAL),
    ("mlops_factory.orchestration.batch", "temporalio", _TEMPORAL),
    (
        "mlops_factory.orchestration.cli",
        "temporalio",
        _TEMPORAL + "; `factory temporal run` reads the SDK's workflow failure (its own Temporal commands)",
    ),
    ("mlops_factory.orchestration.inference", "temporalio", _TEMPORAL),
    ("mlops_factory.orchestration.payloads", "temporalio", _TEMPORAL),
    ("mlops_factory.orchestration.reconcile", "temporalio", _TEMPORAL),
    ("mlops_factory.orchestration.worker", "temporalio", _TEMPORAL),
    ("mlops_factory.orchestration.workflows", "temporalio", _TEMPORAL),
)


# P07-S2: the MLflow implementation is the SDK (`mlflow`) and the factory's module over it
# (`tracking.mlflow_adapter`). Outside the `tracking` package and the adapters that wrap it, a product module
# that imports either (any kind) must be under a place listed here with a reason; a place nobody uses fails
# (shrink only). Everything else reaches MLflow through the ExperimentTracker and ModelRegistry ports from the
# composition root. Measured 2026-12-04 (P07): before P07 these five places plus `quick.pipeline` (it imported
# mlflow to set its logger levels); P07 moved quick's record to the tracker port and its MLflow logging setup
# into `quick.record`. The two application places below (approval.cli, runtime.review), and release, cannot
# import the composition root: it would join the package import cycle (runtime graph 28 -> 30 packages,
# 176 -> 184 edges, above the P02-S2 ceiling).
TRACKING_IMPLEMENTATION: frozenset[str] = frozenset({"mlflow", "mlops_factory.tracking.mlflow_adapter"})
TRACKING_OWNERS: tuple[str, ...] = ("mlops_factory.tracking", "mlops_factory.adapters")
TRACKING_DIRECT: tuple[tuple[str, str], ...] = (
    (
        "mlops_factory.cases",
        "each case pipeline and candidate opens MlflowTracking itself (runs, versions, aliases); the case "
        "packages are byte-pinned (design 19 §7), so they move to the ports only with the M17 re-pin",
    ),
    (
        "mlops_factory.approval.cli",
        "the approval desk builds the Model Cards' TrackingStore (interfaces.tracking) from MlflowTracking; "
        "outside P07's paths, and the composition root would close an import cycle from approval",
    ),
    (
        "mlops_factory.runtime.review",
        "the review process builds the Model Cards' TrackingStore (interfaces.tracking) from MlflowTracking "
        "like approval.cli; the composition root would close an import cycle from runtime",
    ),
    (
        "mlops_factory.cli.main",
        "`factory mlflow reconcile` runs MlflowTracking.reconcile (outbox replay, run ids attached to ledger "
        "jobs), which the ExperimentTracker port does not offer; cli/main.py is a shared integration file",
    ),
    (
        "mlops_factory.quick.record",
        "the report files are attached with the MLflow client (the tracker port holds no bytes, design 19 "
        "§3), and quiet_tracking loads MLflow before it sets MLflow's logger levels; the runs go through the "
        "tracker port",
    ),
)

# P08-S2: the Temporal implementation is the SDK (`temporalio`) and the modules of `orchestration` that
# import it (measured from the graph, not listed). Outside `orchestration` and the adapters, a product module
# that imports either (any kind) must be under a place listed here with a reason; a place nobody uses fails
# (shrink only). Measured 2026-12-04 (P08): eight places before P08. P08 moved the ledger activities
# (`PipelineActivities`, which need temporalio and the workflow module) from orchestration.ledger into
# orchestration.worker (a new module would have joined a module import cycle: 49 -> 50 nodes, 90 -> 93
# edges), so the ledger's readers import no Temporal module: lineage.freeze and
# quick.guard left the list (six places). No caller could move to the Orchestrator port within P08's paths:
# `orchestration`, `release` and `runtime` cannot import the composition root (a lazy import from
# orchestration.cli measured 28 -> 30 packages and 176 -> 187 edges on the runtime and all package graphs,
# above the P02-S2 ceiling), and the callers below that could use the port are outside P08's paths.
TEMPORAL_SDK = "temporalio"
TEMPORAL_OWNERS: tuple[str, ...] = ("mlops_factory.orchestration", "mlops_factory.adapters")
TEMPORAL_DIRECT: tuple[tuple[str, str], ...] = (
    (
        "mlops_factory.batch.workflow",
        "the batch workflow definition (J05) and its start helper live in the batch package; moving them "
        "into orchestration or behind the Orchestrator port was outside P08's paths",
    ),
    (
        "mlops_factory.batch.cli",
        "`factory batch` starts and waits for the batch workflow with orchestration.batch and "
        "worker.connect; the batch plan is not the pipeline binding, and batch/ was outside P08's paths",
    ),
    (
        "mlops_factory.console.actions",
        "the console's workflow cancel (describe, then cancel a running workflow) could use the Orchestrator "
        "port's describe and cancel; console/ was outside P08's paths",
    ),
    (
        "mlops_factory.pipelines.runner",
        "the runner starts pipelines with today's start_pipeline: a stopped, cancelled or worker-lost run is "
        "resumed as a new attempt, which the Orchestrator port never does; outside P08's paths",
    ),
    (
        "mlops_factory.cli.main",
        "registers the `factory temporal` commands (orchestration.cli) and runs reconcile_for_cli "
        "(orchestration.reconcile); cli/main.py is a shared integration file",
    ),
    (
        "mlops_factory.serving.worker",
        "the worker builds the async inference job service (orchestration.inference.build_job_service), "
        "whose module also defines the inference workflow; not an orchestrator operation",
    ),
)

# ================================================================================ reading the graph


@dataclass(frozen=True)
class Edge:
    importer: str
    line: int
    imported: str
    kind: str
    implicit: bool = False  # the `__init__` of a parent package that runs before `imported` (cycles only)


@dataclass(frozen=True)
class VendorSite:
    module: str
    line: int
    vendor: str
    kind: str


@dataclass(frozen=True)
class Graph:
    edges: tuple[Edge, ...]
    vendor_sites: tuple[VendorSite, ...]
    third_party: tuple[VendorSite, ...]  # every import of a non-stdlib, non-factory top-level name
    opaque: frozenset[str]  # modules that import or execute code by a name the reader cannot see


def module_name(path: Path, src: Path = SRC) -> str:
    parts = list(path.relative_to(src).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve(name: str, known: frozenset[str]) -> str | None:
    """The longest known module that is `name` or a prefix of it (`pkg.mod.func` -> `pkg.mod`)."""
    parts = name.split(".")
    for n in range(len(parts), 0, -1):
        candidate = ".".join(parts[:n])
        if candidate in known:
            return candidate
    return None


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _relative(target: str, package: str) -> str:
    """`importlib.import_module(".x", package="a.b")` -> `a.b.x` (as `importlib.util.resolve_name`)."""
    rest = target.lstrip(".")
    base = package.split(".")
    base = base[: len(base) - (len(target) - len(rest) - 1)]
    return ".".join([*base, *([rest] if rest else [])])


def _literal_target(node: ast.Call) -> str | None:
    """The literal target of an import call, or None when the reader cannot know it: a non-literal name, a
    relative name without a literal `package=`, or an f-string whose constant prefix names the package root
    (`f"mlops_factory.{x}"` could be any module). An f-string gives the package of its prefix."""
    arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "name"), None)
    package = next((k.value for k in node.keywords if k.arg == "package"), None)
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        if not arg.value.startswith("."):
            return arg.value
        if isinstance(package, ast.Constant) and isinstance(package.value, str):
            return _relative(arg.value, package.value)
        return None
    if isinstance(arg, ast.JoinedStr) and arg.values:
        head = arg.values[0]
        if isinstance(head, ast.Constant) and isinstance(head.value, str) and "." in head.value:
            prefix = head.value.rsplit(".", 1)[0]
            if prefix and not prefix.startswith(".") and prefix != ROOT_PACKAGE:
                return prefix
    return None


def _aliases(tree: ast.Module) -> dict[str, str]:
    """Local names bound to an import or code-loading function (`from importlib import import_module as
    im`, `load = importlib.util.spec_from_file_location`, `im = getattr(importlib, "import_module")`)."""
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {
            "importlib",
            "importlib.util",
            "runpy",
            "builtins",
        }:
            for a in node.names:
                if a.name in _LOADING:
                    found[a.asname or a.name] = a.name
        elif isinstance(node, ast.Assign):
            name = _function_name(node.value, found)
            if name is not None:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        found[target.id] = name
    return found


def _function_name(func: ast.expr, aliases: dict[str, str]) -> str | None:
    """The import or code-loading function an expression denotes, if any."""
    if isinstance(func, ast.Attribute):
        return func.attr if func.attr in _LOADING - _BUILTIN_LOADERS else None
    if isinstance(func, ast.Name):
        if func.id in aliases:
            return aliases[func.id]
        return func.id if func.id in _IMPORT_CALLS | _BUILTIN_LOADERS else None
    if (
        isinstance(func, ast.Call)
        and isinstance(func.func, ast.Name)
        and func.func.id == "getattr"
        and len(func.args) >= 2
        and isinstance(func.args[1], ast.Constant)
        and func.args[1].value in _LOADING
    ):
        return str(func.args[1].value)
    return None


@dataclass(frozen=True)
class RawImport:
    line: int
    module: str  # absolute dotted name ("" never appears)
    names: tuple[str, ...]  # the names of `from module import a, b`
    kind: str


def raw_imports(source: str, package: str) -> tuple[list[RawImport], list[int]]:
    """Every import of a module's source, relative imports resolved against `package`; and the lines that
    import or execute code by a name the reader cannot see (they must be declared in OPAQUE_IMPORTS)."""
    found: list[RawImport] = []
    opaque: list[int] = []
    tree = ast.parse(source)
    aliases = _aliases(tree)

    def visit(node: ast.AST, in_function: bool, in_tc: bool) -> None:
        kind = "type_checking" if in_tc else "function" if in_function else "module"
        if isinstance(node, ast.Import):
            found.extend(RawImport(node.lineno, a.name, (), kind) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                module = ".".join([*base, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            if module:
                found.append(RawImport(node.lineno, module, tuple(a.name for a in node.names), kind))
        elif isinstance(node, ast.Call):
            name = _function_name(node.func, aliases)
            if name in _IMPORT_CALLS:
                target = _literal_target(node)
                if target is None:
                    opaque.append(node.lineno)
                else:
                    found.append(RawImport(node.lineno, target, (), "type_checking" if in_tc else "dynamic"))
            elif name is not None:
                opaque.append(node.lineno)  # spec_from_file_location, exec_module, runpy, exec, compile
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            for stmt in node.body:
                visit(stmt, in_function, True)
            for stmt in node.orelse:
                visit(stmt, in_function, in_tc)
            return
        inner = in_function or isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda)
        for child in ast.iter_child_nodes(node):
            visit(child, inner, in_tc)

    visit(tree, False, False)
    return found, sorted(set(opaque))


def _parents(target: str, importer: str, known: frozenset[str]) -> list[str]:
    """The packages whose `__init__` runs before `target` when `importer` imports it: every known parent
    except those of the importer itself (already running) and the package root."""
    parts = target.split(".")
    out = []
    for n in range(2, len(parts)):
        parent = ".".join(parts[:n])
        if parent in known and not under(importer, parent):
            out.append(parent)
    return out


def build_graph(
    sources: dict[str, tuple[str, bool]], opaque_targets: dict[str, tuple[str, ...]] | None = None
) -> Graph:
    """The graph of `{module: (source, is_package)}`. `opaque_targets` are the declared targets of imports
    by a name the reader cannot see (OPAQUE_IMPORTS); a declared target becomes a `named` edge or site."""
    known = frozenset(sources)
    edges: set[Edge] = set()
    sites: set[VendorSite] = set()
    third: set[VendorSite] = set()
    opaque: set[str] = set()

    def add(me: str, imp: RawImport) -> None:
        top = imp.module.split(".")[0]
        if top != ROOT_PACKAGE:
            if top not in sys.stdlib_module_names:
                third.add(VendorSite(me, imp.line, top, imp.kind))
            if top in VENDORS:
                sites.add(VendorSite(me, imp.line, top, imp.kind))
            return
        subs = [f"{imp.module}.{n}" for n in imp.names if f"{imp.module}.{n}" in known]
        targets: list[str | None] = list(subs)
        if not subs or len(subs) < len(imp.names):  # `from pkg import attr, sub`: pkg too
            targets.append(_resolve(imp.module, known))
        for target in targets:
            if target is None or target == me:
                continue
            edges.add(Edge(me, imp.line, target, imp.kind))
            for parent in _parents(target, me, known):
                edges.add(Edge(me, imp.line, parent, imp.kind, implicit=True))

    for me, (source, is_package) in sources.items():
        package = me if is_package else me.rsplit(".", 1)[0]
        imports, opaque_lines = raw_imports(source, package)
        for imp in imports:
            add(me, imp)
        if opaque_lines:
            opaque.add(me)
            for target in (opaque_targets or {}).get(me, ()):
                line = next((n for n, text in enumerate(source.splitlines(), 1) if target in text), 0)
                add(me, RawImport(line, target, (), "named"))
    return Graph(
        tuple(sorted(edges, key=lambda e: (e.importer, e.line, e.imported, e.kind, e.implicit))),
        tuple(sorted(sites, key=lambda s: (s.module, s.line, s.vendor, s.kind))),
        tuple(sorted(third, key=lambda s: (s.module, s.line, s.vendor, s.kind))),
        frozenset(opaque),
    )


def named_strings(source: str) -> set[str]:
    """Factory module names written as data in a module: `"pkg.mod"`, `"pkg.mod:attr"`, and the package of
    an f-string's constant prefix (`f"pkg.sub.{x}"` -> `pkg.sub`). Not resolved against known modules."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            name = node.value.partition(":")[0]
            if _DOTTED.match(name):
                out.add(name)
        elif isinstance(node, ast.JoinedStr) and node.values:
            head = node.values[0]
            if isinstance(head, ast.Constant) and isinstance(head.value, str) and "." in head.value:
                prefix = head.value.rsplit(".", 1)[0]
                if _DOTTED.match(prefix):
                    out.add(prefix)
    return out


@cache
def _sources() -> dict[str, tuple[str, bool]]:
    return {
        module_name(p): (p.read_text(encoding="utf-8"), p.name == "__init__.py")
        for p in sorted(PACKAGE.rglob("*.py"))
    }


@cache
def _graph() -> Graph:
    return build_graph(_sources(), {m: targets for m, targets, _ in OPAQUE_IMPORTS})


def under(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def package_of(module: str) -> str:
    """The top-level package (or single module) under `mlops_factory` a module belongs to."""
    return ".".join(module.split(".")[:2])


# ================================================================================ the checks


def _full(name: str) -> str:
    """A `layout.LAYERS` name as a module name ("" is the package root)."""
    return f"{ROOT_PACKAGE}.{name}" if name else ROOT_PACKAGE


_LAYER_OF = {_full(name): layer for name, layer in layout.LAYERS}
_MAY_IMPORT = {layer: frozenset(targets) for layer, targets in layout.LAYER_MAY_IMPORT}


def layer_of(module: str) -> str | None:
    """The layer of the longest prefix of `module` in `layout.LAYERS`; the package root covers only itself,
    so a module that no row names has no layer."""
    best = max(
        (p for p in _LAYER_OF if under(module, p) and (p != ROOT_PACKAGE or module == ROOT_PACKAGE)),
        key=len,
        default=None,
    )
    return _LAYER_OF[best] if best is not None else None


def layer_violations(edges: Iterable[Edge]) -> list[Edge]:
    """Edges from a product module to a product module of a layer it may not import."""
    out = []
    for e in edges:
        if e.implicit:
            continue  # a parent package's __init__ is counted for the cycles, not for the layers
        src, dst = layer_of(e.importer), layer_of(e.imported)
        if src is None or dst is None or layout.LAYER_DEV in (src, dst):
            continue  # an unplaced module fails its own test; dev edges are ADR-0066's test
        if dst not in _MAY_IMPORT[src]:
            out.append(e)
    return out


# rows of layout.LAYERS for modules that a running task is about to add. They may be absent; drop a name
# from here once its module exists. Empty since P04 added the adapters and the composition root.
PLANNED_ROWS: frozenset[str] = frozenset()
COMPOSITION_ROOT = "mlops_factory.composition"
ADAPTERS = "mlops_factory.adapters"


def composition_problems(edges: Iterable[Edge]) -> list[str]:
    """Design 19 §2: of the periphery (CLI, console, ...), only the composition root imports an adapter."""
    return [
        f"{e.importer}:{e.line} -> {e.imported} ({e.kind} import): only {COMPOSITION_ROOT} may import an "
        "adapter; get the port from the composition root"
        for e in edges
        if not e.implicit
        and under(e.imported, ADAPTERS)
        and layer_of(e.importer) == layout.LAYER_PERIPHERY
        and e.importer != COMPOSITION_ROOT
    ]


def _pair(text: str) -> tuple[str, str]:
    """`"a.b -> c"` (relative to the package) -> (`mlops_factory.a.b`, `mlops_factory.c`)."""
    importer, _, imported = text.partition(" -> ")
    return _full(importer.strip()), _full(imported.strip())


def allowance_problems(
    found: Iterable[Edge], allowed: Iterable[tuple[str, str, str, tuple[str, ...]]]
) -> list[str]:
    """Violations whose module pair is not listed, listed pairs no longer found, and malformed entries."""
    entries = list(allowed)
    problems: list[str] = []
    listed: dict[tuple[str, str], tuple[str, str]] = {}
    for importer, imported, reason, pairs in entries:
        where = f"allowance {importer} -> {imported}"
        if len(reason.split()) < 5:
            problems.append(f"{where} needs a real reason")
        if not pairs:
            problems.append(f"{where} lists no module pair")
        for text in pairs:
            pair = _pair(text)
            if not (under(pair[0], importer) and under(pair[1], imported)):
                problems.append(f"{where}: the pair {text} is outside it")
            if pair in listed:
                problems.append(f"{where}: the pair {text} is listed twice")
            listed[pair] = (importer, imported)
    seen: set[tuple[str, str]] = set()
    for e in found:
        pair = (e.importer, e.imported)
        seen.add(pair)
        if pair not in listed:
            problems.append(
                f"{e.importer}:{e.line} -> {e.imported} ({e.kind} import): the {layer_of(e.importer)} layer "
                f"may not import the {layer_of(e.imported)} layer; invert the dependency or list the pair "
                "under an allowance with a reason"
            )
    for pair, (importer, imported) in listed.items():
        if pair not in seen:
            text = f"{pair[0].removeprefix(ROOT_PACKAGE + '.')} -> {pair[1].removeprefix(ROOT_PACKAGE + '.')}"
            problems.append(
                f"allowance {importer} -> {imported}: the pair {text} is not used any more; remove it"
            )
    return problems


def opaque_problems(
    graph: Graph, sources: dict[str, tuple[str, bool]], declared: Iterable[tuple[str, tuple[str, ...], str]]
) -> list[str]:
    """Modules that load code by a name the reader cannot see must be declared, with every factory module
    their strings name, and nothing else."""
    entries = list(declared)
    problems: list[str] = []
    names = [m for m, _, _ in entries]
    if len(names) != len(set(names)):
        problems.append("a module is declared twice in OPAQUE_IMPORTS")
    for module in sorted(graph.opaque - set(names)):
        problems.append(f"{module} imports or executes code by a name the reader cannot see; declare it")
    for module in sorted(set(names) - graph.opaque):
        problems.append(f"{module} no longer imports by a hidden name; remove it from OPAQUE_IMPORTS")
    for module, targets, reason in entries:
        if len(reason.split()) < 5:
            problems.append(f"{module} needs a real reason")
        if module not in sources:
            continue
        source = sources[module][0]
        for target in targets:
            if not _anchored(target, source):
                problems.append(f"{module} does not name {target}; correct its targets")
        for name in sorted(named_strings(source)):
            if name in sources and name != module and not any(under(name, t) for t in targets):
                problems.append(f"{module} names {name} in a string, which is not among its declared targets")
    return problems


def _anchored(target: str, source: str) -> bool:
    """The target is written in the source: as a name (`"pkg.mod`) or as the quoted parts of its path
    (`"tabular" / "formats.py"`)."""
    if f'"{target}' in source:
        return True
    parts = target.split(".")[1:]
    return bool(parts) and all(f'"{p}"' in source for p in [*parts[:-1], f"{parts[-1]}.py"])


def third_party_problems(
    tops: Iterable[str], vendors: Iterable[str], general: Iterable[tuple[str, str]]
) -> list[str]:
    """Every imported non-stdlib top-level name is a known vendor or a listed general dependency."""
    found, vendor_set, entries = set(tops), set(vendors), list(general)
    general_names = {n for n, _ in entries}
    problems = [
        f"{n} is imported but is neither in VENDORS nor in GENERAL_DEPENDENCIES; decide which, with a reason"
        for n in sorted(found - vendor_set - general_names)
    ]
    for name, reason in entries:
        if len(reason.split()) < 5:
            problems.append(f"general dependency {name} needs a real reason")
        if name in vendor_set:
            problems.append(f"{name} is in both VENDORS and GENERAL_DEPENDENCIES")
        if name not in found:
            problems.append(f"general dependency {name} is not imported any more; remove it")
    if len(general_names) != len(entries):
        problems.append("a name appears twice in GENERAL_DEPENDENCIES")
    return problems


def strongly_connected(edges: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Tarjan's strongly connected components (iterative), each sorted; only those that hold a cycle (more
    than one node, or a self-loop)."""
    graph: dict[str, set[str]] = defaultdict(set)
    nodes: set[str] = set()
    for a, b in edges:
        graph[a].add(b)
        nodes.update((a, b))
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    found: list[list[str]] = []
    for root in sorted(nodes):
        if root in index:
            continue
        index[root] = low[root] = len(index)
        stack.append(root)
        on_stack.add(root)
        work: list[tuple[str, Iterator[str]]] = [(root, iter(sorted(graph[root])))]
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index:
                    index[child] = low[child] = len(index)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(graph[child]))))
                elif child in on_stack:
                    low[node] = min(low[node], index[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in graph[node]:
                    found.append(sorted(component))
    return sorted(found)


def cycle_count(pairs: Iterable[tuple[str, str]]) -> CycleCount:
    """Cycles of a graph; self-imports are ignored (a package importing its own module is not a cycle)."""
    pair_set = {(a, b) for a, b in pairs if a != b}
    components = strongly_connected(pair_set)
    member = {n: i for i, c in enumerate(components) for n in c}
    inside = sum(1 for a, b in pair_set if a in member and member[a] == member.get(b))
    return CycleCount(len(components), sum(len(c) for c in components), inside)


def graph_pairs(edges: Iterable[Edge], kinds: frozenset[str], level: str) -> set[tuple[str, str]]:
    chosen = [e for e in edges if e.kind in kinds]
    if level == "module":
        return {(e.importer, e.imported) for e in chosen}
    return {(package_of(e.importer), package_of(e.imported)) for e in chosen}


def ceiling_problems(name: str, measured: CycleCount, ceiling: CycleCount) -> list[str]:
    """Above the ceiling in `nodes` or `edges` fails; below it fails until the ceiling is lowered; the
    recorded `components` must match once `nodes` and `edges` match."""
    problems = []
    for field in ("nodes", "edges"):
        m, c = getattr(measured, field), getattr(ceiling, field)
        if m > c:
            problems.append(f"{name}: {m} {field} on import cycles, the ceiling is {c}; remove the new cycle")
        elif m < c:
            problems.append(f"{name}: {m} {field} on import cycles, below the ceiling {c}; lower it to {m}")
    if not problems and measured.components != ceiling.components:
        problems.append(
            f"{name}: {measured.components} components on import cycles, {ceiling.components} recorded with "
            "the same nodes and edges; record the measured count"
        )
    return problems


def vendor_problems(sites: Iterable[VendorSite], allowed: Iterable[tuple[str, str, str]]) -> list[str]:
    """Vendor imports at a place not on the list, and listed places that no longer import the vendor."""
    entries = list(allowed)
    used: set[tuple[str, str]] = set()
    problems: list[str] = []
    for s in sites:
        entry = next((a for a in entries if a[1] == s.vendor and under(s.module, a[0])), None)
        if entry is None:
            problems.append(
                f"{s.module}:{s.line} imports {s.vendor} ({s.kind}): a new place for a vendor SDK; go "
                "through the existing place (an adapter) or add the place with a reason"
            )
        else:
            used.add((entry[0], entry[1]))
    for place, vendor, reason in entries:
        if len(reason.split()) < 5:
            problems.append(f"vendor place {place} / {vendor} needs a real reason")
        if (place, vendor) not in used:
            problems.append(f"vendor place {place} / {vendor} no longer imports it; remove it from the list")
    return problems


def _product_sites() -> list[VendorSite]:
    return [s for s in _graph().vendor_sites if layer_of(s.module) != layout.LAYER_DEV]


# ================================================================================ P02-S1: layers


def test_p02_s1_every_module_has_one_layer_and_the_table_is_current() -> None:
    unplaced = sorted(m for m in _sources() if layer_of(m) is None)
    assert not unplaced, f"modules without a layer in layout.LAYERS: {unplaced}"
    stale = [p for p, _ in layout.LAYERS if _full(p) not in _sources() and p not in PLANNED_ROWS]
    assert not stale, f"layout.LAYERS names modules that do not exist: {stale}"
    # the table is data, not imports: no row is written as a full module name
    assert not [p for p, _ in layout.LAYERS if p.startswith(ROOT_PACKAGE)]
    # a module that no row names has no layer (the package root does not cover its submodules)
    assert layer_of("mlops_factory.not_a_package.x") is None
    assert layer_of(ROOT_PACKAGE) == layout.LAYER_KERNEL
    assert layer_of("mlops_factory.harness.claude_adapter") == layout.LAYER_APPLICATION
    assert layer_of("mlops_factory.harness.tasks") == layout.LAYER_DEV
    prefixes = [p for p, _ in layout.LAYERS]
    assert len(prefixes) == len(set(prefixes)), "a prefix appears twice in layout.LAYERS"
    layers = {layer for _, layer in layout.LAYERS}
    assert layers == set(_MAY_IMPORT), "every layer needs a LAYER_MAY_IMPORT row"
    # each layer may import itself, and a layer allowed to import another may import what that one may
    for layer, targets in _MAY_IMPORT.items():
        assert layer in targets
        for t in targets:
            assert _MAY_IMPORT[t] <= targets, f"{layer} may import {t} but not all that {t} may import"


def test_p02_s1_the_development_layer_is_the_materials_map_dev() -> None:
    """One definition of "development" (ADR-0066): the layer table agrees with docs/dev/materials.yaml."""
    mapping = materials.load(ROOT)
    disagree = []
    for module in _sources():
        path = materials.module_path(ROOT, module)
        is_dev = path is not None and mapping.category_of(path) == "dev"
        if is_dev != (layer_of(module) == layout.LAYER_DEV):
            disagree.append(f"{module}: materials {'dev' if is_dev else 'not dev'}, layer {layer_of(module)}")
    assert not disagree, "\n".join(disagree)


def test_p02_s1_no_import_against_the_layers_beyond_the_allow_list() -> None:
    problems = allowance_problems(layer_violations(_graph().edges), LAYER_ALLOWED)
    assert not problems, "\n".join(problems)


def test_p02_s1_only_the_composition_root_imports_adapters() -> None:
    problems = composition_problems(_graph().edges)
    assert not problems, "\n".join(problems)
    cli = Edge("mlops_factory.cli.main", 7, "mlops_factory.adapters.local.objects", "function")
    root = Edge(COMPOSITION_ROOT, 3, "mlops_factory.adapters.local.objects", "module")
    tests = Edge("mlops_factory.testing.kits.ports", 2, "mlops_factory.adapters.local", "module")
    assert composition_problems([cli, root, tests]) == [
        "mlops_factory.cli.main:7 -> mlops_factory.adapters.local.objects (function import): only "
        "mlops_factory.composition may import an adapter; get the port from the composition root"
    ]
    # the layer table forbids the inner layers and lets adapters use them
    app = Edge("mlops_factory.serving.app", 1, "mlops_factory.adapters.local", "module")
    up = Edge("mlops_factory.adapters.local", 1, "mlops_factory.serving.app", "module")
    port = Edge("mlops_factory.adapters.local", 2, "mlops_factory.ports.object_store", "module")
    assert layer_violations([app, up, port, root]) == [app]


def test_p02_s1_a_new_upward_import_fails_and_an_unused_allowance_fails() -> None:
    """The check itself, on edges written here: kernel importing application, a type-only one included."""
    up = Edge("mlops_factory.canonical", 3, "mlops_factory.serving.app", "module")
    tc = Edge("mlops_factory.contracts.base", 9, "mlops_factory.quick.ids", "type_checking")
    down = Edge("mlops_factory.serving.app", 4, "mlops_factory.canonical", "function")
    implicit = Edge("mlops_factory.canonical", 5, "mlops_factory.serving", "module", implicit=True)
    found = layer_violations([up, tc, down, implicit])
    assert found == [up, tc]  # a parent package's __init__ (implicit) is counted for cycles only
    problems = allowance_problems(found, [])
    assert len(problems) == 2
    assert "kernel layer may not import the application layer" in problems[0]
    assert "(type_checking import)" in problems[1] and "periphery layer" in problems[1]
    reason = "a reason with more than five words"
    allow = ("mlops_factory.canonical", "mlops_factory.serving", reason, ("canonical -> serving.app",))
    assert allowance_problems([up], [allow]) == []
    # another statement of a listed pair passes (the list is of module pairs, not of statements)
    assert (
        allowance_problems(
            [up, Edge("mlops_factory.canonical", 40, "mlops_factory.serving.app", "function")], [allow]
        )
        == []
    )
    # the allowance outlives the import: it must be removed
    assert allowance_problems([], [allow]) == [
        "allowance mlops_factory.canonical -> mlops_factory.serving: the pair canonical -> serving.app "
        "is not used any more; remove it"
    ]
    # a second module pair under the same prefixes is a new import against the layers
    second = Edge("mlops_factory.canonical", 8, "mlops_factory.serving.jobs", "function")
    assert len(allowance_problems([up, second], [allow])) == 1
    # a swap (one listed pair gone, another one new, same count) fails twice
    swapped = allowance_problems([second], [allow])
    assert len(swapped) == 2 and "serving.jobs" in swapped[0] and "not used any more" in swapped[1]
    assert "needs a real reason" in allowance_problems([up], [(*allow[:2], "because", allow[3])])[0]
    outside = (*allow[:3], ("canonical -> serving.app", "objects -> serving.app"))
    assert any("is outside it" in p for p in allowance_problems([up], [outside]))
    # development modules are ADR-0066's test, not this one
    assert layer_violations([Edge("mlops_factory.canonical", 1, "mlops_factory.testing.m3", "module")]) == []


def test_p02_s1_the_reader_sees_every_kind_of_import() -> None:
    source = (
        "from __future__ import annotations\n"
        "import importlib\n"
        "from typing import TYPE_CHECKING\n"
        "from mlops_factory.canonical import digest_json\n"  # 4 module
        "from . import sibling\n"  # 5 module, relative
        "from ..evaluation import gate, CONSTANT\n"  # 6 module: the submodule and the package
        "if TYPE_CHECKING:\n"
        "    from mlops_factory.serving.app import App\n"  # 8 type_checking
        "else:\n"
        "    import mlops_factory.objects\n"  # 10 module
        "class C:\n"
        "    import mlops_factory.paths\n"  # 12 module (class body runs at import)
        "def f(name):\n"
        "    import mlflow\n"  # 14 function, vendor
        "    importlib.import_module('mlops_factory.batch.run')\n"  # 15 dynamic
        "    importlib.import_module(f'mlops_factory.backends.{name}_backend')\n"  # 16 dynamic, package
        "    return importlib.import_module(name)\n"  # 17 opaque
        "g = lambda: __import__('xgboost')\n"  # 18 dynamic vendor in a lambda
        "def h():\n"
        "    importlib.import_module('.app', package='mlops_factory.serving')\n"  # 20 dynamic, relative
    )
    imports, opaque = raw_imports(source, "mlops_factory.lineage")
    got = {(i.line, i.module, i.kind) for i in imports}
    assert (4, "mlops_factory.canonical", "module") in got
    assert (5, "mlops_factory.lineage", "module") in got
    assert (6, "mlops_factory.evaluation", "module") in got
    assert (8, "mlops_factory.serving.app", "type_checking") in got
    assert (10, "mlops_factory.objects", "module") in got
    assert (12, "mlops_factory.paths", "module") in got
    assert (14, "mlflow", "function") in got
    assert (15, "mlops_factory.batch.run", "dynamic") in got
    assert (16, "mlops_factory.backends", "dynamic") in got
    assert (18, "xgboost", "dynamic") in got
    assert (20, "mlops_factory.serving.app", "dynamic") in got
    assert opaque == [17]

    modules = {
        "mlops_factory.lineage.x": (source, False),
        "mlops_factory.lineage": ("", True),
        "mlops_factory.lineage.sibling": ("", False),
        "mlops_factory.evaluation": ("", True),
        "mlops_factory.evaluation.gate": ("", False),
        "mlops_factory.backends": ("", True),
        "mlops_factory.batch": ("", True),
        "mlops_factory.batch.run": ("", False),
        "mlops_factory.serving": ("", True),
        "mlops_factory.serving.app": ("", False),
    }
    graph = build_graph(modules, {"mlops_factory.lineage.x": ("mlops_factory.batch.run", "xgboost")})
    explicit = {(e.imported, e.kind) for e in graph.edges if not e.implicit}
    implicit = {(e.imported, e.kind) for e in graph.edges if e.implicit}
    # `from . import sibling` names a submodule; `from ..evaluation import gate, CONSTANT` names a
    # submodule and an attribute of the package, so both count
    assert ("mlops_factory.lineage.sibling", "module") in explicit
    assert ("mlops_factory.evaluation.gate", "module") in explicit
    assert ("mlops_factory.evaluation", "module") in explicit
    assert ("mlops_factory.backends", "dynamic") in explicit
    assert ("mlops_factory.batch.run", "named") in explicit
    assert ("mlops_factory.serving.app", "dynamic") in explicit
    # the parent package's __init__ runs first; the importer's own package does not count
    assert ("mlops_factory.batch", "named") in implicit and ("mlops_factory.serving", "dynamic") in implicit
    assert ("mlops_factory.lineage", "module") not in implicit
    assert graph.opaque == {"mlops_factory.lineage.x"}
    assert {(s.vendor, s.kind) for s in graph.vendor_sites} == {
        ("mlflow", "function"),
        ("xgboost", "dynamic"),
        ("xgboost", "named"),
    }


@pytest.mark.parametrize(
    "code",
    [
        "from importlib import import_module as im\ndef f(n):\n    return im(n)\n",
        "import importlib\ndef f(n):\n    return getattr(importlib, 'import_module')(n)\n",
        "import importlib\nload = importlib.import_module\ndef f(n):\n    return load(n)\n",
        "import importlib\ndef f(x):\n    return importlib.import_module(f'mlops_factory.{x}')\n",
        "import importlib\ndef f(p):\n    return importlib.import_module('.app', package=p)\n",
        "def f(p):\n    exec(open(p).read())\n",
        "def f(s):\n    return compile(s, 'x', 'exec')\n",
        "import runpy\ndef f():\n    runpy.run_module('mlops_factory.serving.app')\n",
        "from runpy import run_path\ndef f(p):\n    run_path(p)\n",
        "import importlib.util\ndef f(p):\n    spec = importlib.util.spec_from_file_location('m', p)\n",
        "def f(spec, mod):\n    spec.loader.exec_module(mod)\n",
    ],
)
def test_p02_s1_imports_by_a_hidden_name_must_be_declared(code: str) -> None:
    """Aliases, getattr, a relative name without a literal package, a root f-string (any module), exec,
    compile, runpy and loading by file path: the reader cannot see the target, so the module is opaque."""
    _, opaque = raw_imports(code, "mlops_factory.lineage")
    assert opaque, code
    graph = build_graph({"mlops_factory.lineage.x": (code, False)})
    assert opaque_problems(graph, {"mlops_factory.lineage.x": (code, False)}, []) == [
        "mlops_factory.lineage.x imports or executes code by a name the reader cannot see; declare it"
    ]
    # `re.compile` and a method named like a builtin are not code loading
    assert raw_imports("import re\nP = re.compile('x')\n", "mlops_factory.lineage")[1] == []


def test_p02_s1_every_import_by_a_hidden_name_is_declared() -> None:
    problems = opaque_problems(_graph(), _sources(), OPAQUE_IMPORTS)
    assert not problems, "\n".join(problems)
    # the file-path load of tabular/formats.py by lineage.freeze is an edge (domain -> ML, allowed)
    loads = {(e.importer, e.imported, e.kind) for e in _graph().edges}
    assert ("mlops_factory.lineage.freeze", "mlops_factory.tabular.formats", "named") in loads
    assert layer_of("mlops_factory.lineage.freeze") == layout.LAYER_DOMAIN
    assert layer_of("mlops_factory.tabular.formats") == layout.LAYER_ML


def test_p02_s1_a_string_naming_an_undeclared_module_in_a_declared_module_fails() -> None:
    """Adding a lazy schema model to contracts.registry (LAZY_MODELS) without declaring it fails."""
    module = "mlops_factory.contracts.registry"
    sources = dict(_sources())
    assert opaque_problems(_graph(), sources, OPAQUE_IMPORTS) == []
    text, is_package = sources[module]
    sources[module] = (text + '\nLAZY_MODELS["x/v1"] = "mlops_factory.quick.ids:X"\n', is_package)
    assert opaque_problems(_graph(), sources, OPAQUE_IMPORTS) == [
        f"{module} names mlops_factory.quick.ids in a string, which is not among its declared targets"
    ]
    # a declared target the module no longer names fails too
    declared = [(m, (*t, "mlops_factory.quick.ids") if m == module else t, r) for m, t, r in OPAQUE_IMPORTS]
    assert opaque_problems(_graph(), _sources(), declared) == [
        f"{module} does not name mlops_factory.quick.ids; correct its targets"
    ]


# ================================================================================ P02-S2: cycles


def test_p02_s2_tarjan_finds_the_cycles() -> None:
    edges = [("a", "b"), ("b", "c"), ("c", "a"), ("c", "d"), ("d", "e"), ("e", "d"), ("f", "f"), ("g", "a")]
    assert strongly_connected(edges) == [["a", "b", "c"], ["d", "e"], ["f"]]
    assert strongly_connected([("a", "b"), ("b", "c")]) == []
    # self-imports are not cycles for the count; edges are those inside a component
    assert cycle_count(edges) == CycleCount(components=2, nodes=5, edges=5)
    # a long chain does not hit the recursion limit
    chain = [(f"n{i}", f"n{i + 1}") for i in range(5000)] + [("n5000", "n0")]
    assert cycle_count(chain) == CycleCount(components=1, nodes=5001, edges=5001)


def test_p02_s2_a_cycle_through_a_parent_package_init_is_counted() -> None:
    """`m` imports `p.q`; `p/__init__` imports `m`: importing `m` runs `p/__init__`, which needs `m`."""
    modules = {
        "mlops_factory.m": ("import mlops_factory.p.q\n", False),
        "mlops_factory.p": ("import mlops_factory.m\n", True),
        "mlops_factory.p.q": ("", False),
    }
    edges = build_graph(modules).edges
    assert cycle_count(graph_pairs(edges, IMPORT_KINDS, "module")) == CycleCount(1, 2, 2)
    assert cycle_count(
        graph_pairs([e for e in edges if not e.implicit], IMPORT_KINDS, "module")
    ) == CycleCount(0, 0, 0)


def test_p02_s2_the_ceiling_fails_above_and_must_be_lowered_below() -> None:
    ceiling = CycleCount(components=1, nodes=3, edges=3)
    assert ceiling_problems("x", CycleCount(1, 3, 3), ceiling) == []
    above = ceiling_problems("x", CycleCount(2, 5, 5), ceiling)
    assert above == [
        "x: 5 nodes on import cycles, the ceiling is 3; remove the new cycle",
        "x: 5 edges on import cycles, the ceiling is 3; remove the new cycle",
    ]
    # one more edge inside the same component is a new cycle too
    assert ceiling_problems("x", CycleCount(1, 3, 4), ceiling) == [
        "x: 4 edges on import cycles, the ceiling is 3; remove the new cycle"
    ]
    assert ceiling_problems("x", CycleCount(0, 0, 0), ceiling) == [
        "x: 0 nodes on import cycles, below the ceiling 3; lower it to 0",
        "x: 0 edges on import cycles, below the ceiling 3; lower it to 0",
    ]
    # a stale component count is reported once nodes and edges match
    assert ceiling_problems("x", CycleCount(2, 3, 3), ceiling) == [
        "x: 2 components on import cycles, 1 recorded with the same nodes and edges; "
        "record the measured count"
    ]
    # on a real-shaped graph: a new back edge raises the count over the ceiling
    edges = [Edge("p.a", 1, "p.b", "module"), Edge("p.b", 1, "p.c", "function")]
    base = cycle_count(graph_pairs(edges, RUNTIME_KINDS, "module"))
    assert base == CycleCount(0, 0, 0)
    back = [*edges, Edge("p.c", 2, "p.a", "function")]
    assert ceiling_problems("m", cycle_count(graph_pairs(back, RUNTIME_KINDS, "module")), base)
    # a type-only back edge counts in the full graph only
    tc = [*edges, Edge("p.c", 2, "p.a", "type_checking")]
    assert cycle_count(graph_pairs(tc, RUNTIME_KINDS, "module")) == base
    assert cycle_count(graph_pairs(tc, ALL_KINDS, "module")) == CycleCount(1, 3, 3)


@pytest.mark.parametrize(("graph", "level"), sorted(CYCLE_CEILING))
def test_p02_s2_cycles_stay_at_or_below_the_ceiling(graph: str, level: str) -> None:
    measured = cycle_count(graph_pairs(_graph().edges, GRAPH_KINDS[graph], level))
    problems = ceiling_problems(f"{graph} {level} graph", measured, CYCLE_CEILING[(graph, level)])
    assert not problems, "\n".join(problems)


# ================================================================================ P02-S3: vendor SDKs


def test_p02_s3_vendor_imports_only_at_the_listed_places() -> None:
    problems = vendor_problems(_product_sites(), VENDOR_ALLOWED)
    assert not problems, "\n".join(problems)


def test_p02_s3_a_new_place_fails_and_a_vanished_place_fails() -> None:
    reason = "a reason with more than five words"
    listed = [
        ("mlops_factory.tracking.mlflow_adapter", "mlflow", reason),
        ("mlops_factory.cases", "torch", reason),
    ]
    ok = [
        VendorSite("mlops_factory.tracking.mlflow_adapter", 3, "mlflow", "module"),
        VendorSite("mlops_factory.cases.vision_demo.cnn", 9, "torch", "function"),
    ]
    assert vendor_problems(ok, listed) == []
    new = VendorSite("mlops_factory.serving.app", 5, "mlflow", "function")
    assert vendor_problems([*ok, new], listed) == [
        "mlops_factory.serving.app:5 imports mlflow (function): a new place for a vendor SDK; go through the "
        "existing place (an adapter) or add the place with a reason"
    ]
    # the same vendor through another module of a listed module's package is a new place too
    sibling = VendorSite("mlops_factory.tracking.server", 2, "mlflow", "module")
    assert len(vendor_problems([*ok, sibling], listed)) == 1
    assert vendor_problems(ok[:1], listed) == [
        "vendor place mlops_factory.cases / torch no longer imports it; remove it from the list"
    ]
    # a listed place does not admit another vendor
    assert len(vendor_problems([*ok, VendorSite("mlops_factory.cases.x", 1, "boto3", "module")], listed)) == 1


def test_p02_s3_the_vendor_list_names_no_cloud_sdk_and_no_dev_module() -> None:
    assert not [v for v in ("boto3", "botocore", "google", "azure") if any(a[1] == v for a in VENDOR_ALLOWED)]
    assert not [p for p, _, _ in VENDOR_ALLOWED if layer_of(p) == layout.LAYER_DEV]
    assert not [p for p, _, _ in VENDOR_ALLOWED if p not in _sources()], "a vendor place names no module"
    pairs = [(p, v) for p, v, _ in VENDOR_ALLOWED]
    assert len(pairs) == len(set(pairs)), "a vendor place is listed twice"
    # package-wide places are only the ML layer's packages (design 19 §2)
    for place, _, _ in VENDOR_ALLOWED:
        if _sources()[place][1]:
            assert layer_of(place) == layout.LAYER_ML, (
                f"{place}: only an ML package may be a package-wide place"
            )


def test_p02_s3_every_third_party_import_is_a_vendor_or_a_listed_dependency() -> None:
    tops = {s.vendor for s in _graph().third_party}
    problems = third_party_problems(tops, VENDORS, GENERAL_DEPENDENCIES)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("sdk", ["anthropic", "openai", "s3fs", "wandb", "catboost"])
def test_p02_s3_an_unknown_sdk_fails(sdk: str) -> None:
    code = f"def f():\n    import {sdk}.client\n"
    graph = build_graph({"mlops_factory.quick.x": (code, False)})
    tops = {s.vendor for s in _graph().third_party} | {s.vendor for s in graph.third_party}
    assert third_party_problems(tops, VENDORS, GENERAL_DEPENDENCIES) == [
        f"{sdk} is imported but is neither in VENDORS nor in GENERAL_DEPENDENCIES; "
        "decide which, with a reason"
    ]
    # the standard library is never reported
    assert build_graph({"mlops_factory.x": ("import json, sqlite3, tomllib\n", False)}).third_party == ()
    general = [("numpy", "a reason with more than five words")]
    assert third_party_problems(set(), [], general) == [
        "general dependency numpy is not imported any more; remove it"
    ]


# ======================================================================= P07-S2: the MLflow implementation


def tracking_direct_problems(
    edges: Iterable[Edge], sites: Iterable[VendorSite], allowed: Iterable[tuple[str, str]]
) -> list[str]:
    """Product modules outside the tracking package and the adapters that import the MLflow implementation
    (TRACKING_IMPLEMENTATION) at no listed place, and listed places that no longer do."""
    entries = list(allowed)
    importers: dict[str, tuple[int, str, str]] = {}
    for e in edges:
        if not e.implicit and e.imported in TRACKING_IMPLEMENTATION:
            importers.setdefault(e.importer, (e.line, e.imported, e.kind))
    for v in sites:
        if v.vendor in TRACKING_IMPLEMENTATION:
            importers.setdefault(v.module, (v.line, v.vendor, v.kind))
    problems: list[str] = []
    used: set[str] = set()
    for module, (line, what, kind) in sorted(importers.items()):
        if any(under(module, o) for o in TRACKING_OWNERS) or layer_of(module) in (None, layout.LAYER_DEV):
            continue
        place = next((p for p, _ in entries if under(module, p)), None)
        if place is None:
            problems.append(
                f"{module}:{line} imports {what} ({kind}): use the ExperimentTracker or ModelRegistry port "
                "from the composition root, or list the place in TRACKING_DIRECT with a reason"
            )
        else:
            used.add(place)
    for place, reason in entries:
        if len(reason.split()) < 5:
            problems.append(f"tracking place {place} needs a real reason")
        if place not in used:
            problems.append(f"tracking place {place} no longer imports the MLflow implementation; remove it")
    return problems


def test_p07_s2_the_mlflow_implementation_is_imported_only_at_the_listed_places() -> None:
    problems = tracking_direct_problems(_graph().edges, _graph().vendor_sites, TRACKING_DIRECT)
    assert not problems, "\n".join(problems)
    places = [p for p, _ in TRACKING_DIRECT]
    assert len(places) == len(set(places)), "a place is listed twice"
    assert all(p in _sources() for p in places), "a place names no module"
    # the moved caller: quick's pipeline imports no MLflow; quick's record writes its runs through the port
    quick = {e.imported for e in _graph().edges if e.importer == "mlops_factory.quick.pipeline"}
    assert not quick & TRACKING_IMPLEMENTATION
    assert not [
        v
        for v in _graph().vendor_sites
        if v.module.startswith("mlops_factory.quick.") and v.vendor == "mlflow"
    ]
    record = {e.imported for e in _graph().edges if e.importer == "mlops_factory.quick.record"}
    assert {"mlops_factory.composition", "mlops_factory.ports.tracking"} <= record


def test_p07_s2_a_new_direct_import_fails_and_a_vanished_place_fails() -> None:
    reason = "a reason with more than five words"
    listed = [("mlops_factory.cases", reason), ("mlops_factory.quick.record", reason)]
    ok = [
        Edge(
            "mlops_factory.cases.fraud_demo.pipeline", 3, "mlops_factory.tracking.mlflow_adapter", "function"
        ),
        Edge("mlops_factory.quick.record", 9, "mlops_factory.tracking.mlflow_adapter", "type_checking"),
        Edge("mlops_factory.adapters.local.tracking", 4, "mlops_factory.tracking.mlflow_adapter", "function"),
        Edge("mlops_factory.tracking.env", 1, "mlops_factory.tracking.mlflow_adapter", "module"),
    ]
    assert tracking_direct_problems(ok, [], listed) == []
    # a new caller of the adapter module, or of the SDK, fails
    new = Edge("mlops_factory.serving.app", 5, "mlops_factory.tracking.mlflow_adapter", "function")
    assert tracking_direct_problems([*ok, new], [], listed) == [
        "mlops_factory.serving.app:5 imports mlops_factory.tracking.mlflow_adapter (function): use the "
        "ExperimentTracker or ModelRegistry port from the composition root, or list the place in "
        "TRACKING_DIRECT with a reason"
    ]
    sdk = VendorSite("mlops_factory.quick.pipeline", 7, "mlflow", "function")
    assert len(tracking_direct_problems(ok, [sdk], listed)) == 1
    # a place that no longer imports it fails (the list only shrinks)
    assert tracking_direct_problems(ok[:1], [], listed) == [
        "tracking place mlops_factory.quick.record no longer imports the MLflow implementation; remove it"
    ]
    # tracking.server is process management, not the implementation of tracker operations
    server = Edge("mlops_factory.release.slots", 2, "mlops_factory.tracking.server", "module")
    assert tracking_direct_problems([*ok, server], [], listed) == []


# ======================================================================= P08-S2: the Temporal implementation


def temporal_modules(sites: Iterable[VendorSite]) -> frozenset[str]:
    """The modules of `orchestration` that import the Temporal SDK (the Temporal implementation)."""
    return frozenset(
        v.module for v in sites if v.vendor == TEMPORAL_SDK and under(v.module, "mlops_factory.orchestration")
    )


def temporal_direct_problems(
    edges: Iterable[Edge], sites: Iterable[VendorSite], allowed: Iterable[tuple[str, str]]
) -> list[str]:
    """Product modules outside `orchestration` and the adapters that import the Temporal SDK or a module of
    the Temporal implementation at no listed place, and listed places that no longer do."""
    sites = list(sites)
    implementation = temporal_modules(sites)
    entries = list(allowed)
    importers: dict[str, tuple[int, str, str]] = {}
    for e in edges:
        if not e.implicit and e.imported in implementation:
            importers.setdefault(e.importer, (e.line, e.imported, e.kind))
    for v in sites:
        if v.vendor == TEMPORAL_SDK:
            importers.setdefault(v.module, (v.line, v.vendor, v.kind))
    problems: list[str] = []
    used: set[str] = set()
    for module, (line, what, kind) in sorted(importers.items()):
        if any(under(module, o) for o in TEMPORAL_OWNERS) or layer_of(module) in (None, layout.LAYER_DEV):
            continue
        place = next((p for p, _ in entries if under(module, p)), None)
        if place is None:
            problems.append(
                f"{module}:{line} imports {what} ({kind}): use the Orchestrator port from the composition "
                "root, or list the place in TEMPORAL_DIRECT with a reason"
            )
        else:
            used.add(place)
    for place, reason in entries:
        if len(reason.split()) < 5:
            problems.append(f"temporal place {place} needs a real reason")
        if place not in used:
            problems.append(
                f"temporal place {place} no longer imports the Temporal implementation; remove it"
            )
    return problems


def test_p08_s2_the_temporal_implementation_is_imported_only_at_the_listed_places() -> None:
    graph = _graph()
    problems = temporal_direct_problems(graph.edges, graph.vendor_sites, TEMPORAL_DIRECT)
    assert not problems, "\n".join(problems)
    places = [p for p, _ in TEMPORAL_DIRECT]
    assert len(places) == len(set(places)), "a place is listed twice"
    assert all(p in _sources() for p in places), "a place names no module"
    # the implementation is measured: the workflow, worker and client modules are in it, spec/stagecache not
    implementation = temporal_modules(graph.vendor_sites)
    assert {
        "mlops_factory.orchestration.workflows",
        "mlops_factory.orchestration.worker",
        "mlops_factory.orchestration.payloads",
    } <= implementation
    assert (
        not {
            "mlops_factory.orchestration.spec",
            "mlops_factory.orchestration.stagecache",
            "mlops_factory.orchestration.ledger",
        }
        & implementation
    )
    # the ledger's readers left the list (P08): they import the ledger, which is not the implementation
    assert {"mlops_factory.lineage.freeze", "mlops_factory.quick.guard"}.isdisjoint(places)
    reads = {(e.importer, e.imported) for e in graph.edges}
    assert ("mlops_factory.lineage.freeze", "mlops_factory.orchestration.ledger") in reads
    assert ("mlops_factory.quick.guard", "mlops_factory.orchestration.ledger") in reads
    # the local adapter is the only adapter that imports the SDK, and only lazily: building the ports imports
    # no Temporal module (tests/unit/test_p08_orchestrator_serving_ports.py runs it in a subprocess)
    adapter_sites = {
        (v.module, v.kind)
        for v in graph.vendor_sites
        if v.vendor == TEMPORAL_SDK and under(v.module, ADAPTERS)
    }
    assert {m for m, _ in adapter_sites} == {"mlops_factory.adapters.local.orchestrator"}
    assert {k for _, k in adapter_sites} <= {"function", "type_checking"}
    root = {e.imported for e in graph.edges if e.importer == COMPOSITION_ROOT and e.kind == "module"}
    assert not root & implementation and TEMPORAL_SDK not in root


def test_p08_s2_a_new_direct_import_fails_and_a_vanished_place_fails() -> None:
    reason = "a reason with more than five words"
    listed = [("mlops_factory.batch", reason), ("mlops_factory.quick.guard", reason)]
    sites = [VendorSite("mlops_factory.orchestration.worker", 3, TEMPORAL_SDK, "module")]
    ok = [
        Edge("mlops_factory.batch.cli", 3, "mlops_factory.orchestration.worker", "function"),
        Edge("mlops_factory.quick.guard", 9, "mlops_factory.orchestration.worker", "function"),
        Edge(
            "mlops_factory.adapters.local.orchestrator", 4, "mlops_factory.orchestration.worker", "function"
        ),
        Edge("mlops_factory.orchestration.cli", 1, "mlops_factory.orchestration.worker", "module"),
        # a module of orchestration that does not import the SDK is not the implementation
        Edge("mlops_factory.lineage.freeze", 2, "mlops_factory.orchestration.spec", "function"),
    ]
    assert temporal_direct_problems(ok, sites, listed) == []
    new = Edge("mlops_factory.serving.app", 5, "mlops_factory.orchestration.worker", "function")
    assert temporal_direct_problems([*ok, new], sites, listed) == [
        "mlops_factory.serving.app:5 imports mlops_factory.orchestration.worker (function): use the "
        "Orchestrator port from the composition root, or list the place in TEMPORAL_DIRECT with a reason"
    ]
    sdk = VendorSite("mlops_factory.monitoring.x", 7, TEMPORAL_SDK, "function")
    assert len(temporal_direct_problems(ok, [*sites, sdk], listed)) == 1
    # a place that no longer imports it fails (the list only shrinks)
    assert temporal_direct_problems(ok[:1], sites, listed) == [
        "temporal place mlops_factory.quick.guard no longer imports the Temporal implementation; remove it"
    ]
