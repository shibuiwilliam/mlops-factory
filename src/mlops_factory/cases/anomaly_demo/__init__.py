"""Anomaly case adapter (U01): AI4I 2020 equipment readings, fitted on train normals only.

Modules
- `features`: column selection from the data contract (forbidden columns are dropped explicitly)
  and the fixed encoding (five numeric readings + one-hot `Type` over L/M/H);
- `baseline`: robust distance (per-feature median/MAD of train normals), saved as npz;
- `iforest`: scikit-learn IsolationForest on train normals, saved with skops (trusted types only);
- `threshold`: the dev threshold under the alert-rate cap; `devmetrics`: dev AP / recall at the
  alert rate, `inconclusive` (never 0) for a single class;
- `pipeline`: the DVC `train` / `predict_dev` stages and their MLflow runs;
- `candidate`: freezing one trained model (R02) with the threshold in `inference_config`;
- `predictor`: the `Predictor` loaded from a frozen bundle (`interfaces/predictor.py`).

Every score is oriented so that a larger value means more anomalous. See docs/dev/adr/0021-anomaly-adapter.md.
"""

from __future__ import annotations

CASE = "anomaly_demo"
# directory name under .factory/work/anomaly_demo/{model,predictions}/ -> experiment-contract model id
MODELS: dict[str, str] = {"baseline": "robust-distance", "iforest": "iforest"}
MODEL_DIRS: dict[str, str] = {v: k for k, v in MODELS.items()}
SCORE_DIRECTION = "higher_is_more_anomalous"
ALERT_RULE = "anomaly_score_gte_threshold"
EXPERIMENT = "anomaly_demo"

_PKG = "src/mlops_factory/cases/anomaly_demo"
# Project files each DVC stage of this case imports or reads, beyond the generic stage code
# (pipelines/runner.py adds them to the rendered dvc.yaml; a change re-runs that stage).
_SCORING = ("__init__", "artifacts", "baseline", "features", "iforest", "models", "pipeline")
STAGE_DEPS: dict[str, tuple[str, ...]] = {
    "train": (
        *(f"{_PKG}/{m}.py" for m in sorted({*_SCORING, "devmetrics", "threshold"})),
        "contracts/cases/anomaly_demo/data.yaml",
        # devmetrics computes the logged dev metrics with the G01 library (review of U03, M3)
        "src/mlops_factory/evaluation/metrics.py",
    ),
    "predict_dev": tuple(f"{_PKG}/{m}.py" for m in sorted(_SCORING)),
}
