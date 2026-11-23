"""The `xgboost` backend: native Booster files (UBJSON `.ubj` or JSON `.json`), never pickle.

Only the M01 tabular API loads the model: `tabular.load_model` verifies the extension, magic bytes,
size and structure and is given the candidate's recorded digest. `import mlops_factory.tabular` comes
first in this module on purpose: it imports xgboost and lightgbm before anything can import torch (a
booster used after torch crashed the process, spike S2-35). On top of that, `guard_process("xgboost")`
runs at load, warmup and predict (torch can be imported later), and `create_backend` wraps the backend
in the same guard.

Predict uses `Booster.inplace_predict` (spike S4-09: faster than the DMatrix path, bit-identical result,
max abs diff 0.0). The result equals `tabular.predict` (a test pins that). The thread count is the explicit
`threads` of `load` (a profile limit), set on the booster as `nthread`.
"""

from __future__ import annotations

# isort: off
import mlops_factory.tabular as tabular
from mlops_factory.tabular.io import model_library
from mlops_factory.tabular.process import xgboost_module
from mlops_factory.tabular.train import n_features

# isort: on
import json
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.backends.matrix_backend import (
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

LIBRARY = "xgboost"
_FORMATS = {".ubj": "ubjson", ".json": "json"}


def _version() -> str:
    return tabular.booster_versions()["xgboost"]


class XGBoostBackend:
    def __init__(self) -> None:
        self._model: Any = None
        self._n = 0
        self._info: BackendInfo | None = None

    @property
    def info(self) -> BackendInfo:
        if self._info is None:
            return BackendInfo("xgboost", LIBRARY, _version(), "ubjson")
        return self._info

    @property
    def shape(self) -> ModelShape:
        model = self._loaded()
        name = str(json.loads(model.save_config())["learner"]["objective"]["name"])
        if name == "binary:logistic":
            output = PROBABILITY
        elif name.startswith("reg:") or name == "count:poisson":
            output = REGRESSION
        else:
            output = f"other:{name}"
        return ModelShape(output, self._n)

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        guard_process("xgboost")
        check_threads(threads)
        found = read_bundle_model(bundle_dir, tuple(_FORMATS))
        try:
            model = tabular.load_model(found.file, expected_digest=found.digest)
        except (tabular.ModelFormatError, tabular.TabularProcessError, tabular.TabularUnavailable) as exc:
            raise PredictorLoadError(f"cannot load the xgboost model: {exc}") from exc
        if model_library(model) != "xgboost":
            raise PredictorLoadError("the model file is not an xgboost booster")
        model.set_param({"nthread": threads})
        self._model, self._n = model, n_features(model)
        self._info = BackendInfo("xgboost", LIBRARY, _version(), _FORMATS[found.file.suffix], threads=threads)

    def _loaded(self) -> Any:
        if self._model is None:
            raise BackendUnavailable("the xgboost backend is not loaded")
        return self._model

    def warmup(self) -> None:
        guard_process("xgboost")
        self._loaded()
        self.predict(np.zeros((1, self._n), dtype=np.float64))

    def predict(self, batch: Batch) -> Batch:
        guard_process("xgboost")
        model = self._loaded()
        xgboost_module()  # ensure_safe_process: the import-order check of M01
        x = np.asarray(batch, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self._n:
            raise ValueError(f"need a non-empty (n, {self._n}) matrix, got {x.shape}")
        # the same refusal as `tabular.predict`: the library works in float32, so a finite float64 beyond
        # the float32 range would silently become inf inside the booster
        if np.isinf(x).any() or np.isinf(x.astype(np.float32)).any():
            raise ValueError("the batch contains an infinite value or one beyond the float32 range")
        return np.asarray(model.inplace_predict(x), dtype=np.float64)


@backend_factory("xgboost")
def make_xgboost_backend() -> InferenceBackend:
    return XGBoostBackend()
