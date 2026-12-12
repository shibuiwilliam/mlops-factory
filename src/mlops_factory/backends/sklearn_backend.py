"""The `sklearn` backend: scikit-learn models stored as skops archives (never pickle/joblib).

skops is imported only through the project helper (`mlops_factory.skops_io`), which keeps torch out of
the process. The archive is read once; its digest must equal the candidate's record; the types it asks
for must be inside this module's closed allowlist AND listed by the candidate's artifact record (the same
two-sided rule the case loaders apply). The result is one of four estimator shapes, each scored the way
the legacy per-case scorers score it, so the same model file gives bit-identical numbers:

* `Pipeline(scale: StandardScaler, model: LogisticRegression)` (binary): P(class 1), computed element-wise
  in a fixed order (a row's value does not depend on the batch size), as `fraud.models.LogRegScorer`;
* other binary classifier with `predict_proba` (HistGradientBoostingClassifier): P(class 1);
* `IsolationForest`: `score_samples` in scikit-learn's own sign (higher = more normal). The case adapter
  maps it to "larger = more anomalous" and clips to the float32-safe range (Predictor-side work);
* regressor (HistGradientBoostingRegressor): `predict`. The case adapter applies its floor.

Threads: OpenMP is limited to ONE thread inside predict (the legacy rule: spinning OpenMP threads made a
fast model take minutes on a busy Mac; results do not depend on the thread count). `load(threads=N)` takes
"at most N", and `info.threads` is the applied value, 1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mlops_factory.backends.matrix_backend import (
    OUTLIER_SCORE,
    PROBABILITY,
    REGRESSION,
    ModelShape,
    check_threads,
    read_bundle_model,
)
from mlops_factory.backends.registry import (
    BackendInfo,
    BackendUnavailable,
    Batch,
    InferenceBackend,
    backend_factory,
    guard_process,
)
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.skops_io import skops_io

sio = skops_io()  # without importing torch (mlops_factory/skops_io.py)

LIBRARY = "scikit-learn"
FORMAT = "skops"
APPLIED_THREADS = 1
# the types the cases approve (anomaly/iforest.py, fraud/models.py, forecast/hgb.py); anything else is refused
TRUSTED_TYPES: tuple[str, ...] = (
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
)


def _kind_of(model: Any) -> str:
    if isinstance(model, Pipeline):
        steps = [(name, type(step)) for name, step in model.steps]
        if steps == [("scale", StandardScaler), ("model", LogisticRegression)]:
            lr = model.named_steps["model"]
            if len(lr.classes_) == 2 and lr.coef_.shape[0] == 1:
                return "logreg_pipeline"
        raise PredictorLoadError(f"unsupported pipeline steps {[(n, t.__name__) for n, t in steps]}")
    if isinstance(model, IsolationForest):
        return "isolation_forest"
    if isinstance(model, HistGradientBoostingClassifier):
        if len(model.classes_) != 2:
            raise PredictorLoadError("only binary classifiers are served")
        return "proba_positive"
    if isinstance(model, HistGradientBoostingRegressor):
        return "regressor"
    raise PredictorLoadError(f"unsupported scikit-learn model {type(model).__name__}")


class SklearnBackend:
    def __init__(self) -> None:
        self._model: Any = None
        self._shape = ""
        self._names: list[str] = []
        self._info: BackendInfo | None = None

    @property
    def info(self) -> BackendInfo:
        if self._info is None:
            return BackendInfo("sklearn", LIBRARY, sklearn.__version__, FORMAT)
        return self._info

    @property
    def shape(self) -> ModelShape:
        self._loaded()
        output = {
            "logreg_pipeline": PROBABILITY,
            "proba_positive": PROBABILITY,
            "isolation_forest": OUTLIER_SCORE,
            "regressor": REGRESSION,
        }[self._shape]
        return ModelShape(output, len(self._names), tuple(self._names))

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        guard_process("sklearn")
        check_threads(threads)
        found = read_bundle_model(bundle_dir, (".skops",))
        try:
            present = sorted(set(sio.get_untrusted_types(data=found.data)))
            allowed = set(TRUSTED_TYPES) & set(found.trusted_types)
            outside = [t for t in present if t not in allowed]
            if outside:
                raise PredictorLoadError(
                    f"skops archive needs types outside the approved allowlist: {outside}"
                )
            model = sio.loads(found.data, trusted=present)
        except PredictorLoadError:
            raise
        except Exception as exc:  # noqa: BLE001 - a damaged archive refuses, with the class name only
            raise PredictorLoadError(f"cannot read the skops archive ({type(exc).__name__})") from None
        shape = _kind_of(model)
        names = [str(n) for n in getattr(model, "feature_names_in_", [])]
        if not names:
            raise PredictorLoadError("the model carries no feature names")
        self._model, self._shape, self._names = model, shape, names
        self._info = BackendInfo("sklearn", LIBRARY, sklearn.__version__, FORMAT, threads=APPLIED_THREADS)

    def _loaded(self) -> Any:
        if self._model is None:
            raise BackendUnavailable("the sklearn backend is not loaded")
        return self._model

    def warmup(self) -> None:
        guard_process("sklearn")
        self._loaded()
        self.predict(np.zeros((1, len(self._names)), dtype=np.float64))

    def predict(self, batch: Batch) -> Batch:
        guard_process("sklearn")
        model = self._loaded()
        x = np.asarray(batch, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self._names):
            raise ValueError(f"need an (n, {len(self._names)}) matrix, got {x.shape}")
        if np.isinf(x).any():
            raise ValueError("the batch contains an infinite value (NaN is a missing value)")
        if x.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        if self._shape == "logreg_pipeline":
            scaler: StandardScaler = model.named_steps["scale"]
            lr: LogisticRegression = model.named_steps["model"]
            xs = (x - scaler.mean_) / scaler.scale_
            z = np.full(x.shape[0], float(lr.intercept_[0]), dtype=np.float64)
            for j, c in enumerate(lr.coef_[0].tolist()):  # element-wise, fixed order
                z = z + xs[:, j] * c
            return np.asarray(expit(z), dtype=np.float64)
        frame = pd.DataFrame(x, columns=self._names)
        if self._shape == "isolation_forest":
            return np.asarray(model.score_samples(frame), dtype=np.float64)
        from mlops_factory.cases.fraud_demo.models import one_thread  # the refcounted per-thread OpenMP limit

        with one_thread():
            if self._shape == "proba_positive":
                return np.asarray(model.predict_proba(frame)[:, 1], dtype=np.float64)
            return np.asarray(model.predict(frame), dtype=np.float64)


@backend_factory("sklearn")
def make_sklearn_backend() -> InferenceBackend:
    return SklearnBackend()
