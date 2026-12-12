"""Baseline `linear-pixels`: multinomial logistic regression on the normalised pixels (U05).

- Fitted on the lite train subset (`vision-pixels/1` inputs, 784 columns), lbfgs, fixed
  `random_state` (the experiment seed), BLAS threads limited to the trained thread count.
- Saved with skops (never pickle/joblib) and made byte-deterministic (`artifacts.canonical_skops`).
  A LogisticRegression archive asks skops for no type outside its default trusted set
  (`TRUSTED_TYPES` is empty); loading refuses any type an archive would add.
- Logits are `x @ coef.T + intercept`, computed one row at a time (`runtime`), so a prediction does
  not depend on the other images of a request.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from mlops_factory.cases.vision_demo import N_CLASSES, SIZE
from mlops_factory.cases.vision_demo.artifacts import ArtifactError, canonical_skops
from mlops_factory.skops_io import skops_io

FAMILY = "logistic_regression_pixels"
TRUSTED_TYPES: tuple[str, ...] = ()
DEFAULTS: dict[str, Any] = {"c": 1.0, "max_iter": 200, "tol": 0.0001}
N_FEATURES = SIZE * SIZE


def fit(
    x: np.ndarray, y: np.ndarray, *, seed: int, params: Mapping[str, Any], threads: int
) -> tuple[LogisticRegression, dict[str, Any]]:
    from threadpoolctl import threadpool_limits

    if x.ndim != 2 or x.shape[1] != N_FEATURES:
        raise ValueError(f"need an (n, {N_FEATURES}) matrix, got {x.shape}")
    p = {**DEFAULTS, **dict(params)}
    model = LogisticRegression(
        C=float(p["c"]), max_iter=int(p["max_iter"]), tol=float(p["tol"]), random_state=int(seed)
    )
    with threadpool_limits(limits=int(threads)), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, {"n_iter": int(np.max(model.n_iter_)), "converged": converged}


def logits(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(model.coef_, dtype=np.float64)
    b = np.ascontiguousarray(model.intercept_, dtype=np.float64)
    out = np.empty((x.shape[0], N_CLASSES), dtype=np.float64)
    for i in range(x.shape[0]):
        out[i] = w @ np.array(x[i], dtype=np.float64) + b
    return out


def to_bytes(model: LogisticRegression) -> bytes:
    data = canonical_skops(skops_io().dumps(model))
    check = loads(data)  # the renumbered archive must load to a model with identical logits
    rng = np.random.default_rng(0)
    probe = np.vstack([np.zeros(N_FEATURES), rng.normal(size=(2, N_FEATURES))])
    if not np.array_equal(logits(check, probe), logits(model, probe)):
        raise ArtifactError("canonical skops archive does not reproduce the model's logits")
    return data


def loads(data: bytes, trusted: tuple[str, ...] = TRUSTED_TYPES) -> LogisticRegression:
    sio = skops_io()
    present = sorted(set(sio.get_untrusted_types(data=data)))
    outside = [t for t in present if t not in set(TRUSTED_TYPES) or t not in set(trusted)]
    if outside:
        raise ArtifactError(f"skops archive needs types outside the approved allowlist: {outside}")
    model = sio.loads(data, trusted=present)
    if not isinstance(model, LogisticRegression):
        raise ArtifactError(f"skops archive holds {type(model).__name__}, not LogisticRegression")
    classes = [int(c) for c in getattr(model, "classes_", [])]
    if classes != list(range(N_CLASSES)) or getattr(model, "coef_", np.zeros(0)).shape != (
        N_CLASSES,
        N_FEATURES,
    ):
        raise ArtifactError(f"model is not a {N_CLASSES}-class model over {N_FEATURES} pixels")
    return model
