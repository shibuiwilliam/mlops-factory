"""Fraud case adapter (U02): synthetic card transactions (`fraud-transactions-v1`, fraud-gen/1.0.0).

Modules
- `features`: the contract inputs (forbidden columns dropped explicitly), the label events, the
  *as-of* history aggregates (vectorized for training) and the fixed feature encoding shared by the
  pipeline and the Predictor; the point-in-time leak check;
- `requests`: the agent-side request builder (rules H1–H3 of `interfaces/cases.py`) and the strict
  request parser used by the Predictor;
- `models`: amount rule (baseline, json), class-weighted LogisticRegression and HistGradientBoosting
  (comparisons, skops with an approved type allowlist) and, from M02, the XGBoost and LightGBM native
  boosters (comparisons of experiment.v2, dev evaluation only; candidate.v2 with a recorded backend);
- `threshold`: the daily review cap and the threshold chosen on dev; `devmetrics`: dev AP, recall
  within the daily review cap, the assumed loss; `inconclusive` (never 0) for a rare or single class;
- `pipeline`: the DVC `train` / `predict_dev` stages and their MLflow runs;
- `candidate`: freezing one trained model (R02); `predictor`: the `Predictor` of a frozen bundle;
- `evaldata`: dev predictions joined with the matured dev labels for the G01 threshold drafts.

Every score is oriented so that a larger value means more likely fraud.
See docs/dev/adr/0036-fraud-adapter.md, 0067, 0070.

Importing this package never imports xgboost, lightgbm or torch: the booster code (`mlops_factory.tabular`)
is imported on the first booster use, because boosters and torch cannot share a process (M01 guard).
"""

from __future__ import annotations

from typing import Any

CASE = "fraud_demo"
# directory name under .factory/work/fraud_demo/{model,predictions}/ -> experiment-contract model id
MODELS: dict[str, str] = {"baseline": "amount-rule", "logreg": "logreg-weighted", "hgb": "hgb-weighted"}
MODEL_DIRS: dict[str, str] = {v: k for k, v in MODELS.items()}
# M02: the native boosters (experiment.v2 comparison models). The same stages train and dev-evaluate them,
# but they are kept apart from `MODELS` (the M5 models, candidate.v1): a booster is frozen only as v2.
BOOSTER_MODELS: dict[str, str] = {"xgboost": "xgboost", "lightgbm": "lightgbm"}
STAGE_MODELS: dict[str, str] = {**MODELS, **BOOSTER_MODELS}  # what `train` / `predict_dev` produce
STAGE_MODEL_DIRS: dict[str, str] = {v: k for k, v in STAGE_MODELS.items()}
DEFAULT_MODEL = "hgb"
EXPERIMENT = "fraud_demo"
POLICY = "score_gte_threshold"
REVIEW_RULE = "fraud_score_gte_threshold"
# Status of the values this adapter proposes for decisions that belong to people. Statuses are derived
# from the protected contracts only (`pipeline.human_decisions`), never taken from params: the loss
# status from business.yaml `loss_assumptions` (missed_fraud_cost), the review-cap status from an
# autonomy.yaml `human_decisions` item `daily-review-cap` (absent or pending = a proposal).
REVIEW_CAP_STATUS = "proposal_pending_business_owner"
REVIEW_CAP_DECIDED = "approved_by_business_owner_{date}"
REVIEW_CAP_ITEM = "daily-review-cap"
THRESHOLD_STATUS = "derived_on_dev_from_the_proposed_review_cap"
THRESHOLD_DECIDED = "derived_on_dev_from_the_approved_review_cap"
LOSS_STATUS = "synthetic_assumption_pending_business_owner"
LOSS_DECIDED = "decided_in_business_contract"

PARAM_NOTES: tuple[str, ...] = (
    "train.review_share (share of a median dev day that can be reviewed), the daily review cap derived",
    "from it on dev and train.missed_fraud_cost are proposals of the U02 adapter, not decisions: the",
    "business_owner has not set the review capacity or the loss assumptions (contracts/cases/fraud_demo/",
    "business.yaml loss_assumptions unknown). Until then acceptance evaluation stays inconclusive.",
    "The *_status values are checked against the protected contracts by the train stage: params cannot",
    "record a decision (a decided value lives in business.yaml / autonomy.yaml human_decisions).",
)

PARAMS: dict[str, Any] = {
    "assets": ["fraud-transactions-v1-lite", "fraud_demo-split"],
    # raw inputs read by the generic features stage (checked against the data contract there and in
    # `features.check_contract`); everything else is derived as-of from these columns and the labels
    "features": ["tx_time", "customer_id", "terminal_id", "amount"],
    "train": {
        "seed": 0,  # experiment contract seeds[0]
        # train rows of the first days have truncated histories (the data starts there): not fitted
        "burn_in_days": 7,
        "review_share": 0.02,
        "review_cap_status": REVIEW_CAP_STATUS,
        "missed_fraud_cost": 20.0,  # relative to one review (synthetic assumption)
        "missed_fraud_cost_status": LOSS_STATUS,
        "logreg": {"C": 1.0, "class_weight": "balanced", "max_iter": 2000},
        "hgb": {
            "class_weight": "balanced",
            "learning_rate": 0.05,
            "max_iter": 100,
            "max_leaf_nodes": 8,
            "min_samples_leaf": 40,
            "l2_regularization": 1.0,
        },
        # M02: native boosters, comparison models of experiment.v2. Names and ranges are M01's bounded
        # params (tabular/params.py); `class_weight: balanced` is scale_pos_weight n_neg / n_pos (fit rows).
        "xgboost": {
            "class_weight": "balanced",
            "n_estimators": 100,
            "learning_rate": 0.05,
            "max_depth": 3,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_lambda": 1.0,
            "min_child_weight": 1.0,
        },
        "lightgbm": {
            "class_weight": "balanced",
            "n_estimators": 100,
            "learning_rate": 0.05,
            "num_leaves": 8,
            "min_data_in_leaf": 40,
            "feature_fraction": 1.0,
            "bagging_fraction": 1.0,
            "lambda_l2": 1.0,
        },
    },
}

_PKG = "src/mlops_factory/cases/fraud_demo"
# Project files each DVC stage of this case imports or reads, beyond the generic stage code
# (pipelines/runner.py adds them to the rendered dvc.yaml; a change re-runs that stage). Besides the
# adapter modules: shared code whose content changes logged values (the metric library, the request
# contract with the history window and time parsing, canonical JSON and digests of the artifacts),
# the contracts read by the stage (decisions, roles, min_samples, slices) and the split stage's record
# of the label events read next to the features. `pipeline.code_digest` (part of every trial key)
# covers all of them except the work files; tests/integration/test_fraud.py checks that nothing else
# the stages import is left out without a reason.
_SCORING = ("__init__", "artifacts", "features", "models", "pipeline", "requests")
# M02: the boosters' fit and save run M01's `mlops_factory.tabular` (the params and their bounds, the
# native-format checks) and its profile limit; their content changes fitted models, so they are deps.
# (`tabular/_probe.py` runs only in the sacrificial child that probes an untrusted file: unused here.)
_TABULAR = ("__init__", "formats", "io", "params", "process", "train")
SHARED_CODE: tuple[str, ...] = (
    "src/mlops_factory/canonical.py",
    "src/mlops_factory/evaluation/metrics.py",
    "src/mlops_factory/interfaces/cases.py",
    "src/mlops_factory/profiles.py",
    *(f"src/mlops_factory/tabular/{m}.py" for m in _TABULAR),
)
# NOTE (M02): these deps changed, so the pipeline's `dvc.lock` is stale; it stays so until J04 retires DVC
# (regenerating it means re-running the real pipeline, which rewrites `.factory/work/fraud_demo`).
STAGE_DEPS: dict[str, tuple[str, ...]] = {
    "train": (
        *(f"{_PKG}/{m}.py" for m in sorted({*_SCORING, "devmetrics", "threshold"})),
        *SHARED_CODE,
        "contracts/cases/fraud_demo/autonomy.yaml",
        "contracts/cases/fraud_demo/business.yaml",
        "contracts/cases/fraud_demo/data.yaml",
        "contracts/cases/fraud_demo/evaluation.yaml",
        ".factory/work/fraud_demo/split.json",
    ),
    "predict_dev": (
        *(f"{_PKG}/{m}.py" for m in sorted({*_SCORING, "devmetrics", "threshold"})),
        *SHARED_CODE,
        ".factory/work/fraud_demo/split.json",
        ".factory/work/fraud_demo/features.json",
    ),
}
