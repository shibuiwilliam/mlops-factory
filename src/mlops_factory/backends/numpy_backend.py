"""The `numpy` backend: recommendation matrices (npz, pickle-free) scored with NumPy.

This module is PINNED by the recommendation code digest (`recommendation.predictor.PREDICTOR_MODULES`):
what it computes is part of what a frozen recommendation candidate serves. The plumbing around it
(registry, bundle reader, thread limit, `open_backend`) is not pinned: it cannot change a score.

Contract: input `(n, catalog_size)` float64 weights (row = one customer's `log1p(distinct invoices)` per
catalog item, 0 = not in the history), output `(n, catalog_size)` float64 model scores. Each row is
scored with `Ranker.personal_scores` (the same code as the legacy path), one row at a time, so a row's
scores do not depend on the batch.

One read: the npz file is read once (`read_bundle_model`: digest checked against the candidate), and the
`Ranker` is built from THOSE bytes (`np.load` from memory, `allow_pickle=False`). The Predictor takes the
catalog, popularity and fallbacks from the same `Ranker` (`ranker_of`), so no second read of the path can
mix two models.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, cast

import numpy as np

from mlops_factory.backends.matrix_backend import (
    MATRIX_SCORES,
    ModelShape,
    check_threads,
    read_bundle_model,
    unwrap,
)
from mlops_factory.backends.registry import (
    BackendInfo,
    BackendUnavailable,
    Batch,
    InferenceBackend,
    backend_factory,
    guard_process,
)
from mlops_factory.cases.recommendation_demo.models import ModelError, Ranker, load_ranker
from mlops_factory.interfaces.predictor import PredictorLoadError

LIBRARY = "numpy"
FORMAT = "npz"
APPLIED_THREADS = 1  # element-wise products, numpy sums and bincount: no BLAS reduction, one thread


class _NpzBytes(io.BytesIO):
    """The verified bytes, shaped like the `Path` that `load_ranker` reads (it only uses `np.load` and
    `.name`): so the Ranker is validated by the one function the legacy path uses."""

    name = "model.npz"


class NumpyMatrixBackend:
    def __init__(self) -> None:
        self._ranker: Ranker | None = None
        self._info: BackendInfo | None = None

    @property
    def info(self) -> BackendInfo:
        if self._info is None:
            return BackendInfo("numpy", LIBRARY, np.__version__, FORMAT)
        return self._info

    @property
    def shape(self) -> ModelShape:
        return ModelShape(MATRIX_SCORES, self._loaded().catalog.size)

    @property
    def ranker(self) -> Ranker:
        return self._loaded()

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        guard_process("numpy")
        check_threads(threads)
        found = read_bundle_model(bundle_dir, (".npz",))
        try:
            self._ranker = load_ranker(found.model_id, cast(Path, _NpzBytes(found.data)))
        except ModelError as exc:
            raise PredictorLoadError(f"cannot load the matrix model: {exc}") from exc
        self._info = BackendInfo("numpy", LIBRARY, np.__version__, FORMAT, threads=APPLIED_THREADS)

    def _loaded(self) -> Ranker:
        if self._ranker is None:
            raise BackendUnavailable("the numpy backend is not loaded")
        return self._ranker

    def warmup(self) -> None:
        guard_process("numpy")
        ranker = self._loaded()
        self.predict(np.zeros((1, ranker.catalog.size), dtype=np.float64))

    def predict(self, batch: Batch) -> Batch:
        guard_process("numpy")
        ranker = self._loaded()
        weights = np.asarray(batch)
        n = ranker.catalog.size
        if weights.ndim != 2 or weights.shape[1] != n:
            raise ValueError(f"need an (n, {n}) weight matrix, got {weights.shape}")
        if weights.dtype.kind != "f" or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("weights must be finite non-negative floats")
        out = np.empty(weights.shape, dtype=np.float64)
        for i in range(weights.shape[0]):
            idx = np.flatnonzero(weights[i]).astype(np.int64)  # ascending, like `history_input`
            out[i] = ranker.personal_scores(idx, weights[i, idx].astype(np.float64))
        return out


def ranker_of(backend: InferenceBackend) -> Ranker:
    """The `Ranker` the backend built from the verified bytes (behind the registry's guard)."""
    inner: Any = unwrap(backend)
    if not isinstance(inner, NumpyMatrixBackend):
        raise PredictorLoadError("not a numpy matrix backend")
    return inner.ranker


@backend_factory("numpy")
def make_numpy_backend() -> InferenceBackend:
    return NumpyMatrixBackend()
