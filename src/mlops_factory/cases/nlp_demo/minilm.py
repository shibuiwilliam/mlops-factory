"""Comparison head: LogisticRegression on frozen MiniLM sentence embeddings (U06, `minilm-logreg`).

The encoder (`encoder.py`) is frozen: nothing of it is fitted, only this head. LogisticRegression
(lbfgs, `C`, `random_state` = the experiment seed) on the L2-normalised mean-pooled embeddings of
the train subset; the score is the spam probability (`linear.dense_proba`, batch-invariant). Saved
with skops (default trusted types only, `TRUSTED_TYPES` is empty), byte-deterministic
(`artifacts.canonical_skops`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from mlops_factory.cases.nlp_demo import linear
from mlops_factory.cases.nlp_demo.artifacts import ArtifactError, canonical_skops, schema_strings
from mlops_factory.skops_io import skops_io

sio = skops_io()

FAMILY = "frozen_minilm_logistic_regression"
TRUSTED_TYPES: tuple[str, ...] = ()
DEFAULTS: dict[str, Any] = {"C": 1.0}


def hyper(params: Mapping[str, Any] | None) -> dict[str, Any]:
    p = {**DEFAULTS, **dict(params or {})}
    return {"C": float(p["C"])}


def fit(x: np.ndarray, y: np.ndarray, *, seed: int, params: Mapping[str, Any] | None) -> LogisticRegression:
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[0] < 2:
        raise ValueError(f"need an (n>=2, dim) embedding matrix aligned with the labels, got {x.shape}")
    model = LogisticRegression(C=hyper(params)["C"], max_iter=2000, random_state=int(seed))
    model.fit(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.int64))
    return model


def score(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    if x.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    return linear.dense_proba(model, x)  # batch-invariant (linear.py)


def _reference_strings(model: LogisticRegression) -> set[str]:
    rng = np.random.default_rng(0)
    dim = int(model.n_features_in_)
    x = rng.normal(size=(8, dim))
    ref = fit(x, np.array([0, 1] * 4), seed=0, params={"C": float(model.C)})
    ref.random_state = model.random_state
    return schema_strings(canonical_skops(sio.dumps(ref)))


def to_bytes(model: LogisticRegression) -> bytes:
    data = canonical_skops(sio.dumps(model))
    extra = schema_strings(data) - _reference_strings(model)
    if extra:  # the head holds numbers only; any other string would come from the data
        raise ArtifactError(f"the head file would store {len(extra)} strings derived from the training data")
    check = loads(data, dim=int(model.n_features_in_))
    rng = np.random.default_rng(0)
    probe = rng.normal(size=(4, int(model.n_features_in_)))
    if not np.array_equal(score(check, probe), score(model, probe)):
        raise ArtifactError("canonical skops archive does not reproduce the head's scores")
    return data


def loads(data: bytes, *, dim: int, trusted: tuple[str, ...] = TRUSTED_TYPES) -> LogisticRegression:
    present = sorted(set(sio.get_untrusted_types(data=data)))
    outside = [t for t in present if t not in set(TRUSTED_TYPES) or t not in set(trusted)]
    if outside:
        raise ArtifactError(f"skops archive needs types outside the approved allowlist: {outside}")
    model = sio.loads(data, trusted=present)
    if not isinstance(model, LogisticRegression):
        raise ArtifactError(f"skops archive holds {type(model).__name__}, not LogisticRegression")
    if int(getattr(model, "n_features_in_", -1)) != int(dim):
        raise ArtifactError(
            f"head expects {getattr(model, 'n_features_in_', None)} inputs, encoder gives {dim}"
        )
    if [int(c) for c in model.classes_] != [0, 1]:
        raise ArtifactError("head classes are not [0, 1] (ham, spam)")
    return model


def load(path: Path, *, dim: int, trusted: tuple[str, ...] = TRUSTED_TYPES) -> LogisticRegression:
    return loads(path.read_bytes(), dim=dim, trusted=trusted)
