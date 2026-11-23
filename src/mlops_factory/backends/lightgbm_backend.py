"""The `lightgbm` backend: native text model files (`.txt`), never pickle.

Same rules as the xgboost backend: the M01 tabular API loads the file (extension, magic, structure and
the candidate's recorded digest are checked), `import mlops_factory.tabular` precedes anything that could
import torch, and `guard_process("lightgbm")` runs at load, warmup and predict. LightGBM's default thread
count ignores `OMP_NUM_THREADS` (-1 = all cores), so `num_threads` is passed explicitly on every predict
(a profile limit, see `matrix_backend.check_threads`). The result equals `tabular.predict` (pinned by a test).
"""

from __future__ import annotations

# isort: off
import mlops_factory.tabular as tabular
from mlops_factory.tabular.io import model_library
from mlops_factory.tabular.process import lightgbm_module
from mlops_factory.tabular.train import n_features

# isort: on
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

LIBRARY = "lightgbm"
FORMAT = "lightgbm_text"


_REGRESSION_OBJECTIVES = frozenset(
    {"regression", "regression_l1", "huber", "fair", "poisson", "quantile", "mape", "gamma", "tweedie"}
)


def _objective_of(data: bytes) -> str:
    """The `objective=` line of the text header (before the first tree) of a verified model file."""
    header = data.split(b"\nTree=", 1)[0].decode("utf-8", "replace")
    for line in header.splitlines():
        if line.startswith("objective="):
            return line[len("objective=") :].strip()
    return ""


def _version() -> str:
    return tabular.booster_versions()["lightgbm"]


class LightGBMBackend:
    def __init__(self) -> None:
        self._model: Any = None
        self._n = 0
        self._threads = 1
        self._objective = ""
        self._info: BackendInfo | None = None

    @property
    def info(self) -> BackendInfo:
        if self._info is None:
            return BackendInfo("lightgbm", LIBRARY, _version(), FORMAT)
        return self._info

    @property
    def shape(self) -> ModelShape:
        self._loaded()
        name = self._objective.split(" ")[0]
        if name == "binary":
            output = PROBABILITY
        elif name in _REGRESSION_OBJECTIVES:
            output = REGRESSION
        else:
            output = f"other:{name}"
        return ModelShape(output, self._n)

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        guard_process("lightgbm")
        check_threads(threads)
        found = read_bundle_model(bundle_dir, (".txt",))
        try:
            model = tabular.load_model(found.file, expected_digest=found.digest)
        except (tabular.ModelFormatError, tabular.TabularProcessError, tabular.TabularUnavailable) as exc:
            raise PredictorLoadError(f"cannot load the lightgbm model: {exc}") from exc
        if model_library(model) != "lightgbm":
            raise PredictorLoadError("the model file is not a lightgbm booster")
        self._model, self._n, self._threads = model, n_features(model), threads
        self._objective = _objective_of(found.data)
        self._info = BackendInfo("lightgbm", LIBRARY, _version(), FORMAT, threads=threads)

    def _loaded(self) -> Any:
        if self._model is None:
            raise BackendUnavailable("the lightgbm backend is not loaded")
        return self._model

    def warmup(self) -> None:
        guard_process("lightgbm")
        self._loaded()
        self.predict(np.zeros((1, self._n), dtype=np.float64))

    def predict(self, batch: Batch) -> Batch:
        guard_process("lightgbm")
        model = self._loaded()
        lightgbm_module()  # ensure_safe_process: the import-order check of M01
        x = np.asarray(batch, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self._n:
            raise ValueError(f"need a non-empty (n, {self._n}) matrix, got {x.shape}")
        if np.isinf(x).any():
            raise ValueError("the batch contains an infinite value (NaN is a missing value)")
        return np.asarray(model.predict(x, num_threads=self._threads), dtype=np.float64)


@backend_factory("lightgbm")
def make_lightgbm_backend() -> InferenceBackend:
    return LightGBMBackend()
