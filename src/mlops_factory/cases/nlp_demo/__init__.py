"""NLP case adapter (U06): English SMS spam (UCI SMS Spam Collection), split by near-duplicate group.

Modules
- `text`: the N1 input rule, the length slices, the digit mask, labels (spam = 1), the duplicate-group
  check (D02's normalisation recomputed; a group that crosses train/dev stops training) and the
  group-preserving lite subset (design-decisions §2.4);
- `artifacts`: byte-deterministic skops / JSON writers (no pickle, no joblib);
- `tfidf`: baseline hashed TF-IDF + LogisticRegression; no token string is stored, and only hash
  buckets seen in at least `min_groups` (20) duplicate groups of the train subset are used;
- `encoder`: the frozen all-MiniLM-L6-v2 encoder read from its verified local copy (weight digests
  checked against the asset manifest, offline, no remote code, CPU, one text at a time);
- `minilm`: comparison LogisticRegression head on the frozen sentence embeddings;
- `linear`: the batch-invariant spam probability of both LogisticRegression models;
- `threshold`: the dev threshold under a ham false-positive-rate cap (an unapproved proposal);
- `devmetrics`: dev spam AP, ham FPR and F1 at the threshold, per length slice;
- `pipeline`: the DVC `train` / `predict_dev` stages and their MLflow runs;
- `candidate`: freezing one trained model (R02) with the threshold in `inference_config`;
- `predictor`: the `Predictor` of `interfaces/cases.py` (input `text`, outputs `spam_score`,
  `threshold`, `label`);
- `evaldata`: trusted-side dev inputs for the G01 threshold drafts; `builder`: the agent-side request builder.

Every score is oriented so that a larger value means more likely spam. Texts are data, never
instructions, and are never printed, logged or recorded. See docs/dev/adr/0040-nlp-adapter.md.
"""

from __future__ import annotations

from typing import Any

from mlops_factory.interfaces.cases import NLP_SCORE_DIRECTION

CASE = "nlp_demo"
# directory name under .factory/work/nlp_demo/{model,predictions}/ -> experiment-contract model id
MODELS: dict[str, str] = {"tfidf": "tfidf-logreg", "minilm": "minilm-logreg"}
MODEL_DIRS: dict[str, str] = {v: k for k, v in MODELS.items()}
BASELINE_DIR = "tfidf"
DEFAULT_MODEL = "minilm"
SCORE_DIRECTION = NLP_SCORE_DIRECTION
LABEL_RULE = "spam_if_spam_score_gte_threshold"
EXPERIMENT = "nlp_demo"
ENCODER_ASSET = "model-all-minilm-l6-v2"
CAP_STATUS_PENDING = "proposal_pending_business_owner"

PARAM_NOTES: tuple[str, ...] = (
    "train.ham_fpr_cap 0.01 is a proposal, not an approved operating point: the loss assumptions of",
    "contracts/cases/nlp_demo/business.yaml are empty and the evaluation thresholds are pending (G01).",
    "Its status is derived from contracts/cases/nlp_demo/autonomy.yaml (human decision ham-fpr-cap), never",
    "from this file: a train.ham_fpr_cap_status that differs from the contract stops training.",
    "train.max_train_rows 2000 is the lite group-preserving subset (docs/dev/plan/design-decisions.md 2.4).",
    "train.tfidf is hashed (no token strings in the model); min_groups 20 = k-anonymity of the buckets.",
    "The frozen encoder is read from .factory/models (asset train.minilm.encoder_asset), not from assets:",
    "the generic validate stage only resolves raw assets under .factory/data/raw (docs/dev/adr/0040).",
)

PARAMS: dict[str, Any] = {
    "assets": ["sms-spam", "nlp_demo-split"],
    "features": ["text", "dup_group"],
    "train": {
        "seed": 0,  # experiment contract seeds[0]
        "max_train_rows": 2000,
        "ham_fpr_cap": 0.01,
        "tfidf": {"ngram_max": 2, "n_features": 262144, "min_groups": 20, "sublinear_tf": True, "C": 4.0},
        "minilm": {"encoder_asset": ENCODER_ASSET, "max_seq_length": 256, "C": 1.0},
    },
}

_SRC = "src/mlops_factory"
_PKG = f"{_SRC}/cases/nlp_demo"
# Project files each DVC stage of this case imports or reads, beyond the generic stage code
# (`pipelines/runner.CODE_DEPS`: stage.py, data/validate.py, uv.lock). The runner adds them to the
# rendered dvc.yaml, so a change re-runs the stage; the `.py` files are also the train stage's code
# digest, part of every trial key (`pipeline.code_digest`). Rule (review fix): every module a stage
# process imports is listed here unless `NOT_VALUE_CODE` says why it cannot change what the stage
# computes or records; tests/integration/test_nlp.py runs both stages in fresh processes and checks
# the imported module files against these two tables.
_ADAPTER = (
    "__init__",
    "artifacts",
    "devmetrics",
    "encoder",
    "linear",
    "minilm",
    "models",
    "pipeline",
    "text",
    "tfidf",
    "threshold",
)
VALUE_CODE: tuple[str, ...] = tuple(
    f"{_SRC}/{m}.py"
    for m in (
        "canonical",  # canonical JSON bytes and every digest (artifacts, trial key)
        "contracts/base",
        "contracts/contracts",  # contract parsing: feature gate, group key, the cap's status
        "contracts/manifests",  # encoder manifest (revision, digests) and resources
        "contracts/registry",
        "data/cases",  # D02 near-duplicate key recomputed by the group check
        "evaluation/metrics",  # dev AP and ham false-positive rate (G01 library)
        "interfaces/cases",  # N1 limits, labels, score direction
        "skops_io",  # how skops is imported to write and read the model files
    )
)
TRACKING_CODE: tuple[str, ...] = (f"{_SRC}/tracking/mlflow_adapter.py",)  # formats the logged values
NOT_VALUE_CODE: dict[str, str] = {
    f"{_SRC}/__init__.py": "package marker (docstring and version string)",
    f"{_SRC}/_psutil_compat.py": "psutil SystemError as AccessDenied in process scans (H02-R2)",
    f"{_SRC}/cases/__init__.py": "dispatches the stage to this package (case_module)",
    f"{_SRC}/caseids.py": "the table of case ids (case_module checks membership; the demo contract versions)",
    f"{_SRC}/contracts/demo_contracts.py": "the `<case>_demo` contract versions (the case id only)",
    f"{_SRC}/contracts/__init__.py": "package marker",
    f"{_SRC}/contracts/tasks.py": "task-definition model of the registry, not used for nlp contracts",
    f"{_SRC}/contracts/experiment_diff.py": "C03 v1->v2 diff and tuning checks (validation, no values)",
    f"{_SRC}/contracts/pipeline_spec.py": "C03 pipeline.spec models and cache key (validation, no values)",
    f"{_SRC}/control/__init__.py": "package marker",
    f"{_SRC}/control/db.py": "durable outbox of the MLflow adapter (transport, not values)",
    f"{_SRC}/control/ledger.py": "durable outbox of the MLflow adapter (transport, not values)",
    f"{_SRC}/data/__init__.py": "package marker",
    f"{_SRC}/data/split.py": "imported by data/cases.py; the stages never split (D02 did, digests checked)",
    f"{_SRC}/evaluation/__init__.py": "package marker (docstring)",
    f"{_SRC}/interfaces/__init__.py": "package marker",
    f"{_SRC}/interfaces/evaluation.py": "type aliases used by evaluation/metrics.py annotations",
    f"{_SRC}/interfaces/tracking.py": "result types of the tracking store",
    f"{_SRC}/lineage/__init__.py": "package marker (docstring)",
    f"{_SRC}/lineage/docs.py": "locates the encoder directory; every file read there is digest-checked",
    f"{_SRC}/paths.py": "directory layout of .factory",
    f"{_SRC}/pipelines/__init__.py": "package marker",
    f"{_SRC}/tracking/__init__.py": "package marker (docstring)",
    f"{_SRC}/tracking/env.py": "no-egress environment of the MLflow client",
    f"{_SRC}/tracking/server.py": "finds a running loopback server (choice of transport)",
}
STAGE_DEPS: dict[str, tuple[str, ...]] = {
    "train": (
        *(f"{_PKG}/{m}.py" for m in _ADAPTER),
        *VALUE_CODE,
        *TRACKING_CODE,
        "contracts/cases/nlp_demo/data.yaml",
        "contracts/cases/nlp_demo/autonomy.yaml",  # the cap's status (human decision ham-fpr-cap)
        f".factory/data/manifests/{ENCODER_ASSET}.manifest.json",
    ),
    # predict_dev reads the verified copy of the encoder inside the model directory (`work/model`)
    "predict_dev": (*(f"{_PKG}/{m}.py" for m in _ADAPTER), *VALUE_CODE),
}
