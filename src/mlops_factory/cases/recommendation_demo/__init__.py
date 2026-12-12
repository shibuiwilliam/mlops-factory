"""Recommendation case adapter (U04): next basket of one customer from UCI Online Retail.

Modules
- `cleaning`: the model's recorded line policy (cancellations, non-positive quantity or price,
  non-product codes, missing customer id), with exclusive reasons and counts;
- `data`: train catalog, basket popularity, the lite customer subset, the dev subjects (each
  customer's first dev basket), their histories and relevant items, the basket-overlap check;
- `artifacts`: byte-deterministic npz and canonical JSON (no pickle);
- `models`: popularity (baseline), sparse item-item cosine and TruncatedSVD 32, all npz, and the
  one ranking rule (full train catalog, fixed tie-break, popularity fallback with a reason);
- `requests`: the agent-side request builder (rules R1–R3 of `interfaces/cases.py`);
- `devmetrics`: Recall@10, NDCG@10 and catalog coverage with customer-block CIs and slices;
- `pipeline`: the DVC `train` / `predict_dev` stages and their MLflow runs;
- `candidate`: freezing one trained model with `catalog_size` / `catalog_digest`;
- `predictor`: the `Predictor` of a frozen bundle; `evaldata`: dev inputs for G01 drafts.

See docs/dev/adr/0038-recommendation-adapter.md.
"""

from __future__ import annotations

from typing import Any

CASE = "recommendation_demo"
EXPERIMENT = "recommendation_demo"
# directory name under .factory/work/recommendation_demo/{model,predictions}/ -> experiment-contract model id
MODELS: dict[str, str] = {"baseline": "popularity", "item-cosine": "item-cosine", "svd-32": "svd-32"}
MODEL_DIRS: dict[str, str] = {v: k for k, v in MODELS.items()}
DEFAULT_MODEL = "item-cosine"

_PKG = "src/mlops_factory/cases/recommendation_demo"
_WORK = ".factory/work/recommendation_demo"
# Project files each DVC stage of this case imports or reads, beyond the generic stage code
# (pipelines/runner.py adds them to the rendered dvc.yaml; a change re-runs that stage). Shared
# modules whose code changes the logged values are listed too (G01 metrics and bootstrap, the
# case interface's history limit, canonical digests): a change to any of them is a new trial,
# never a re-send of an old trial key with other values.
_SCORING = ("__init__", "artifacts", "cleaning", "data", "models", "pipeline")
SHARED_CODE: dict[str, tuple[str, ...]] = {
    "train": (
        "src/mlops_factory/canonical.py",
        "src/mlops_factory/interfaces/cases.py",
        "src/mlops_factory/evaluation/metrics.py",
        "src/mlops_factory/evaluation/bootstrap.py",
    ),
    "predict_dev": ("src/mlops_factory/canonical.py", "src/mlops_factory/interfaces/cases.py"),
}
# data the stages read besides their generic inputs (train reports the D02 exclusions of the split
# manifest and checks the copied split files against it)
DATA_DEPS: dict[str, tuple[str, ...]] = {
    "train": (".factory/data/manifests/recommendation_demo-split.manifest.json", f"{_WORK}/split.json"),
    "predict_dev": (f"{_WORK}/features.json",),
}
CODE_DEPS: dict[str, tuple[str, ...]] = {
    "train": (
        *(f"{_PKG}/{m}.py" for m in sorted({*_SCORING, "devmetrics"})),
        *SHARED_CODE["train"],
        "contracts/cases/recommendation_demo/data.yaml",
        "contracts/cases/recommendation_demo/evaluation.yaml",
    ),
    "predict_dev": (*(f"{_PKG}/{m}.py" for m in sorted(_SCORING)), *SHARED_CODE["predict_dev"]),
}
STAGE_DEPS: dict[str, tuple[str, ...]] = {
    stage: (*CODE_DEPS[stage], *DATA_DEPS[stage]) for stage in CODE_DEPS
}

PARAM_NOTES: tuple[str, ...] = (
    "train.customer_subset is the lite profile of docs/dev/plan/design-decisions.md §2.4: at most 500",
    "train customers chosen by SHA-256 of (seed, CustomerID) fit the item-item and SVD models; the",
    "catalog and the popularity baseline keep the full train assortment. Dev is evaluated on all",
    "dev customers (each customer's first dev basket).",
)

PARAMS: dict[str, Any] = {
    "assets": ["online-retail", "recommendation_demo-split"],
    "features": ["CustomerID", "InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "Country"],
    "train": {
        "seed": 0,  # experiment contract seeds[0]
        "k": 10,
        "repeat_weight": "log1p_invoices",
        "customer_subset": {"profile": "lite", "max_customers": 500, "method": "sha256_seed_customer"},
        "item_cosine": {"neighbors": 50},
        "svd": {"n_components": 32, "n_iter": 7},
        # dev CIs follow the evaluation contract's `ci` (cluster bootstrap over CustomerID)
        "dev_ci_seed": 0,
    },
}
