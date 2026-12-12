"""Baseline: hashed TF-IDF + LogisticRegression (U06, model `tfidf-logreg`).

The model file stores **no token strings** (review fix, ADR-0040):
- Texts are digit-masked (`text.mask_digits`) and lower-cased; tokens are words of two or more word
  characters (scikit-learn's default pattern), uni- and bigrams up to `ngram_max`. Each n-gram is
  hashed (`HashingVectorizer`, MurmurHash3, seed 0, `n_features` buckets, no alternate sign): there is
  no vocabulary to store.
- **Bucket k-anonymity**: a bucket is used only when n-grams hashed to it occur in at least
  `min_groups` (20) distinct near-duplicate groups of the train subset (the rule of
  docs/design/13-explainability.md for words that may be shown). Every other bucket gets IDF 0, so
  its value is 0 for every text and its weight stays 0: a string of fewer than 20 groups (a name, a
  secret, an instruction repeated in a few messages) leaves no trace in the model, not even one that a
  guessed string could be hashed against.
- The kept buckets, the IDF and the classifier are fitted on the train subset only, *after* the group
  split (`sublinear_tf`, l2 norm). LogisticRegression (lbfgs, `C`, `random_state` = the experiment
  seed); the score is the spam probability (`linear.sparse_proba`, batch-invariant).
- Saved as one scikit-learn `Pipeline` (`hash` -> `idf` -> `clf`) with skops (never pickle/joblib),
  default trusted types only (`TRUSTED_TYPES` is empty). Before writing, the skops schema's strings
  must be exactly those of the same pipeline fitted on a fixed probe corpus (`check_no_corpus_strings`):
  a model file that carries any string derived from the training texts is refused.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from mlops_factory.cases.nlp_demo import linear
from mlops_factory.cases.nlp_demo.artifacts import (
    ArtifactError,
    canonical_skops,
    schema_strings,
    write_atomic,
)
from mlops_factory.cases.nlp_demo.text import EXAMPLE_TEXT, mask_digits
from mlops_factory.skops_io import skops_io

sio = skops_io()  # without importing torch (mlops_factory/skops_io.py)

FAMILY = "tfidf_logistic_regression"
TRUSTED_TYPES: tuple[str, ...] = ()
TOKEN_PATTERN = r"(?u)\b\w\w+\b"  # noqa: S105 - a regular expression, not a secret
STEPS = ("hash", "idf", "clf")
DEFAULTS: dict[str, Any] = {
    "ngram_max": 2,
    "n_features": 2**18,
    "min_groups": 20,
    "sublinear_tf": True,
    "C": 4.0,
}
PROBES = (EXAMPLE_TEXT, "free prize call 0000 now", "see you later", "x")
REFERENCE_TEXTS = ("aa bb", "cc dd", "ee ff", "gg hh")  # fixed corpus of `check_no_corpus_strings`
# process-dependent cache attributes of scikit-learn's vectorizer (`id()` of the stop-word list): not
# model content, re-created by `transform`; dropped before saving so equal models give equal bytes
VOLATILE_ATTRS = ("_stop_words_id",)


class VocabularyError(ValueError):
    pass


def hyper(params: Mapping[str, Any] | None) -> dict[str, Any]:
    p = {**DEFAULTS, **dict(params or {})}
    out = {
        "ngram_max": int(p["ngram_max"]),
        "n_features": int(p["n_features"]),
        "min_groups": int(p["min_groups"]),
        "sublinear_tf": bool(p["sublinear_tf"]),
        "C": float(p["C"]),
    }
    if out["min_groups"] < 1 or out["n_features"] < 2 or out["ngram_max"] < 1:
        raise ValueError("min_groups, n_features and ngram_max must be positive")
    return out


def hasher(hp: Mapping[str, Any]) -> HashingVectorizer:
    return HashingVectorizer(
        n_features=int(hp["n_features"]),
        alternate_sign=False,
        norm=None,
        lowercase=True,
        token_pattern=TOKEN_PATTERN,
        ngram_range=(1, int(hp["ngram_max"])),
        dtype=np.float64,
    )


def bucket_groups(x: sp.spmatrix | sp.sparray, groups: Sequence[str]) -> np.ndarray:
    """Number of distinct groups in which each bucket occurs."""
    _, codes = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    n_groups = int(codes.max()) + 1
    membership = sp.csr_matrix(
        (np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(n_groups, len(codes))
    )
    present = (membership @ (sp.csr_matrix(x) > 0).astype(np.float64)) > 0  # group x bucket
    return np.asarray(present.sum(axis=0)).ravel().astype(np.int64)


def _strip(pipe: Pipeline) -> Pipeline:
    for name in VOLATILE_ATTRS:
        if hasattr(pipe.named_steps["hash"], name):
            delattr(pipe.named_steps["hash"], name)
    return pipe


def fit(
    texts: Sequence[str], y: np.ndarray, groups: Sequence[str], *, seed: int, params: Mapping[str, Any] | None
) -> Pipeline:
    hp = hyper(params)
    if len(texts) != len(groups) or not texts:
        raise VocabularyError("need aligned, non-empty train texts and groups")
    hv = hasher(hp)
    x = hv.transform([mask_digits(t) for t in texts])
    keep = bucket_groups(x, groups) >= hp["min_groups"]
    if not keep.any():
        raise VocabularyError(f"no n-gram occurs in {hp['min_groups']} or more train groups")
    idf = TfidfTransformer(sublinear_tf=hp["sublinear_tf"], norm="l2").fit(x)
    idf.idf_ = np.where(keep, idf.idf_, 0.0)
    clf = LogisticRegression(C=hp["C"], max_iter=2000, random_state=int(seed))
    clf.fit(idf.transform(x), np.asarray(y, dtype=np.int64))
    return _strip(Pipeline([("hash", hv), ("idf", idf), ("clf", clf)]))


def score(pipe: Pipeline, texts: Sequence[str]) -> np.ndarray:
    if len(texts) == 0:
        return np.zeros(0, dtype=np.float64)
    x = pipe.named_steps["idf"].transform(pipe.named_steps["hash"].transform([mask_digits(t) for t in texts]))
    return linear.sparse_proba(pipe.named_steps["clf"], x)  # batch-invariant (linear.py)


def kept_buckets(pipe: Pipeline) -> np.ndarray:
    """Indices of the buckets the model uses (IDF > 0)."""
    return np.flatnonzero(np.asarray(pipe.named_steps["idf"].idf_) > 0)


def _reference_strings(pipe: Pipeline) -> set[str]:
    hp = {
        "ngram_max": pipe.named_steps["hash"].ngram_range[1],
        "n_features": pipe.named_steps["hash"].n_features,
        "min_groups": 1,
        "sublinear_tf": pipe.named_steps["idf"].sublinear_tf,
        "C": pipe.named_steps["clf"].C,
    }
    ref = fit(list(REFERENCE_TEXTS), np.array([0, 1, 0, 1]), ["a", "b", "c", "d"], seed=0, params=hp)
    ref.named_steps["clf"].random_state = pipe.named_steps["clf"].random_state
    return schema_strings(canonical_skops(sio.dumps(ref)))


def check_no_corpus_strings(data: bytes, pipe: Pipeline) -> None:
    """Refuse a model file whose skops schema holds a string the fixed reference model does not."""
    extra = schema_strings(data) - _reference_strings(pipe)
    if extra:
        raise ArtifactError(f"the model file would store {len(extra)} strings derived from the training data")


def to_bytes(pipe: Pipeline) -> bytes:
    snapshot = _strip(copy.deepcopy(pipe))
    data = canonical_skops(sio.dumps(snapshot))
    check_no_corpus_strings(data, snapshot)
    check = loads(data)  # the renumbered archive must load to a pipeline that scores identically
    if not np.array_equal(score(check, PROBES), score(pipe, PROBES)):
        raise ArtifactError("canonical skops archive does not reproduce the pipeline's scores")
    return data


def save(pipe: Pipeline, path: Path) -> None:
    write_atomic(path, to_bytes(pipe))


def loads(data: bytes, trusted: tuple[str, ...] = TRUSTED_TYPES) -> Pipeline:
    present = sorted(set(sio.get_untrusted_types(data=data)))
    outside = [t for t in present if t not in set(TRUSTED_TYPES) or t not in set(trusted)]
    if outside:
        raise ArtifactError(f"skops archive needs types outside the approved allowlist: {outside}")
    pipe = sio.loads(data, trusted=present)
    if not isinstance(pipe, Pipeline) or tuple(n for n, _ in pipe.steps) != STEPS:
        raise ArtifactError("skops archive does not hold the hash -> idf -> clf pipeline")
    hv, idf, clf = (pipe.named_steps[n] for n in STEPS)
    if not (
        isinstance(hv, HashingVectorizer)
        and isinstance(idf, TfidfTransformer)
        and isinstance(clf, LogisticRegression)
    ):
        raise ArtifactError(
            "pipeline steps are not HashingVectorizer / TfidfTransformer / LogisticRegression"
        )
    if hv.alternate_sign or hv.analyzer != "word" or np.asarray(idf.idf_).shape != (hv.n_features,):
        raise ArtifactError("the hashing step is not the documented one")
    if [int(c) for c in clf.classes_] != [0, 1]:
        raise ArtifactError("classifier classes are not [0, 1] (ham, spam)")
    return pipe


def load(path: Path, trusted: tuple[str, ...] = TRUSTED_TYPES) -> Pipeline:
    return loads(path.read_bytes(), trusted)
