"""Batch-invariant spam probability of a fitted binary LogisticRegression (U06).

scikit-learn's `predict_proba` computes `X @ coef.T` with BLAS, whose summation order depends on the
number of rows in the call: the same text could get a score that differs in the last bit between a
request of 1 record and a batch of 32 (observed on the MiniLM head). Here every row's logit is the
correctly rounded sum (`math.fsum`) of its own products plus the intercept, so the score of a text
depends only on that text: online, batch, dev and acceptance predictions agree exactly however they
are chunked. The probability is `expit(logit)`, the same link as scikit-learn's binary
`predict_proba` (values can differ from it by a few ulps, never between our own call paths).
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def _weights(model: LogisticRegression) -> tuple[np.ndarray, float]:
    coef = np.asarray(model.coef_, dtype=np.float64)
    if coef.ndim != 2 or coef.shape[0] != 1:
        raise ValueError("expected a binary LogisticRegression")
    return coef[0], float(np.asarray(model.intercept_, dtype=np.float64)[0])


def dense_proba(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    coef, b = _weights(model)
    m = np.asarray(x, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] != coef.size:
        raise ValueError(f"expected (n, {coef.size}) inputs, got {m.shape}")
    z = np.fromiter((math.fsum((row * coef).tolist()) + b for row in m), dtype=np.float64, count=m.shape[0])
    return np.asarray(expit(z), dtype=np.float64)


def sparse_proba(model: LogisticRegression, x: sp.spmatrix | sp.sparray) -> np.ndarray:
    coef, b = _weights(model)
    m = sp.csr_matrix(x, dtype=np.float64)
    if m.shape[1] != coef.size:
        raise ValueError(f"expected (n, {coef.size}) inputs, got {m.shape}")
    z = np.empty(m.shape[0], dtype=np.float64)
    for i in range(m.shape[0]):
        lo, hi = m.indptr[i], m.indptr[i + 1]
        z[i] = math.fsum((m.data[lo:hi] * coef[m.indices[lo:hi]]).tolist()) + b
    return np.asarray(expit(z), dtype=np.float64)
