"""The three recommendation models and the one ranking rule (U04).

Models (experiment contract `contracts/cases/recommendation_demo/experiment.yaml`, loader npz):
- `popularity` (baseline): the share of train baskets containing each catalog item;
- `item-cosine`: cosine similarity of item columns of the customer x item matrix (weights
  log1p(distinct invoices)), the top `neighbors` per item kept (ties: smaller catalog index),
  every catalog item similar to itself with 1.0 (repeat purchases are allowed and scored);
  a history scores item j with sum_i w_i * sim(i, j);
- `svd-32`: TruncatedSVD (randomized, 32 components or fewer when the matrix is smaller, fixed
  seed, one BLAS thread so the factors are reproducible) of the same matrix; a history is folded
  in as u = V[:, h] w and scores u V.

Ranking (`Ranker.recommend`), shared by the dev predictions and the Predictor:
- every item of the frozen train catalog is ranked, each at most once, `min(k, catalog size)` are
  returned; items the customer bought before may be recommended again;
- order: model score descending, then train popularity descending, then stock code ascending
  (the catalog is sorted, so: catalog index ascending) — a fixed, total tie-break;
- the popularity ranking is used, with its reason, when the request has no customer id
  (`unknown_customer`) or no usable history line (`no_usable_history`); the popularity model
  always ranks by popularity;
- scores are the ranked items' model scores (popularity share for the fallback), non-increasing;
- every ranking is checked against these constraints before it is returned (`check_ranking`):
  a violation is a `RankingInvariantError` (a bug), never a stored output.

Scores are computed without BLAS reductions (element-wise products, numpy sums, `bincount`) so
the same history gives bit-identical scores in every process (dev file = online = batch).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from mlops_factory.canonical import digest_json
from mlops_factory.cases.recommendation_demo import cleaning
from mlops_factory.cases.recommendation_demo.artifacts import ArtifactError, npz_bytes, read_npz
from mlops_factory.cases.recommendation_demo.data import Catalog, catalog_digest
from mlops_factory.interfaces.cases import RECO_FALLBACKS, RECO_MAX_HISTORY_LINES, RECO_MAX_K

MODEL_FILE = "model.npz"
LOADER = "npz"
FAMILIES: dict[str, str] = {
    "popularity": "train_popularity",
    "item-cosine": "sparse_item_item_cosine",
    "svd-32": "truncated_svd_32",
}
NONE, UNKNOWN_CUSTOMER, NO_USABLE_HISTORY = "none", "unknown_customer", "no_usable_history"
TIE_BREAK = "score_desc,train_popularity_desc,stock_code_asc"
_COMMON = ("catalog", "popularity", "n_baskets")
_KEYS: dict[str, tuple[str, ...]] = {
    "popularity": _COMMON,
    "item-cosine": (*_COMMON, "sim_indptr", "sim_indices", "sim_data"),
    "svd-32": (*_COMMON, "components"),
}


PREPROCESS_VERSION = "recommendation-history/1"
REPEAT_WEIGHT = "log1p_invoices"


class ModelError(ValueError):
    pass


class RankingInvariantError(RuntimeError):
    """A ranking about to be returned violates the declared output (a bug, never a bad input)."""


def check_ranking(out: Mapping[str, Any], *, k: int, catalog: frozenset[str]) -> None:
    """The declared output constraints (`interfaces/cases.py` recommendation): exactly
    `min(k, catalog size)` distinct catalog items, as many finite float scores, non-increasing, and a
    declared fallback. Raises RankingInvariantError (batch stores types only; this is where the
    constraints are enforced on the agent side)."""
    items, scores, fallback = out.get("items"), out.get("scores"), out.get("fallback")
    problems = []
    if set(out) != {"items", "scores", "fallback"}:
        problems.append("fields")
    if not isinstance(items, list) or not all(type(i) is str for i in items):
        problems.append("items are not a list of str")
    elif len(items) != min(k, len(catalog)) or len(set(items)) != len(items) or not set(items) <= catalog:
        problems.append("items are not min(k, catalog size) distinct catalog items")
    if not isinstance(scores, list) or not all(type(x) is float and math.isfinite(x) for x in scores):
        problems.append("scores are not a list of finite floats")
    elif not isinstance(items, list) or len(scores) != len(items):
        problems.append("scores and items differ in length")
    elif any(b > a for a, b in itertools.pairwise(scores)):
        problems.append("scores are not non-increasing")
    if fallback not in RECO_FALLBACKS:
        problems.append("fallback is not a declared value")
    if problems:
        raise RankingInvariantError("ranking output violates its contract: " + "; ".join(problems))


def preprocess_spec() -> dict[str, Any]:
    """How a history becomes model input (`transform/preprocess.json`); nothing is fitted here."""
    return {
        "version": PREPROCESS_VERSION,
        "cleaning": cleaning.spec(),
        "repeat_weight": {"name": REPEAT_WEIGHT, "rule": "log1p(distinct usable invoices per catalog item)"},
        "outside_catalog": "ignored and counted, never mapped onto another item",
        "history": {
            "max_lines": RECO_MAX_HISTORY_LINES,
            "order": "ascending (invoice_date, invoice_no)",
            "before_as_of": "strict",
        },
        "fallback": {
            UNKNOWN_CUSTOMER: "customer_id is null",
            NO_USABLE_HISTORY: "no history line passes the cleaning policy and lies in the catalog",
        },
        "tie_break": TIE_BREAK,
        "max_k": RECO_MAX_K,
        "country": "validated, not used",
    }


def preprocess_digest() -> str:
    return digest_json(preprocess_spec())


@dataclass(frozen=True, eq=False)
class Ranker:
    model_id: str
    catalog: Catalog
    sim: sparse.csr_matrix | None = None  # item-cosine: row i = neighbours of item i
    components: np.ndarray | None = None  # svd: (c, n)
    _pop_order: np.ndarray = field(init=False, repr=False)
    _pop_score: np.ndarray = field(init=False, repr=False)
    _tie: tuple[np.ndarray, np.ndarray] = field(init=False, repr=False)
    _codes: frozenset[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.model_id not in FAMILIES:
            raise ModelError(f"unknown recommendation model {self.model_id!r}")
        n = self.catalog.size
        pop = self.catalog.popularity.astype(np.int64)
        if (pop < 0).any() or self.catalog.n_baskets <= 0:
            raise ModelError("popularity counts must be non-negative with at least one basket")
        arange = np.arange(n, dtype=np.int64)
        object.__setattr__(self, "_tie", (arange, -pop))
        object.__setattr__(self, "_pop_order", np.lexsort((arange, -pop)))
        object.__setattr__(self, "_pop_score", pop.astype(np.float64) / float(self.catalog.n_baskets))
        object.__setattr__(self, "_codes", frozenset(str(c) for c in self.catalog.codes))
        if self.model_id == "item-cosine" and (self.sim is None or self.sim.shape != (n, n)):
            raise ModelError("item-cosine needs an (n, n) similarity matrix")
        if self.model_id == "svd-32":
            if self.components is None or self.components.ndim != 2 or self.components.shape[1] != n:
                raise ModelError("svd-32 needs (c, n) components")
            if not np.isfinite(self.components).all():
                raise ModelError("svd-32 components are not finite")

    # ------------------------------------------------------------------ scoring

    def personal_scores(self, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Scores over the catalog for a history (catalog indices `idx` with weights `w`)."""
        n = self.catalog.size
        if self.model_id == "popularity":
            return self._pop_score.copy()
        if self.model_id == "item-cosine":
            assert self.sim is not None
            indptr, indices, data = self.sim.indptr, self.sim.indices, self.sim.data
            starts, ends = indptr[idx], indptr[idx + 1]
            lengths = (ends - starts).astype(np.int64)
            total = int(lengths.sum())
            if total == 0:
                return np.zeros(n, dtype=np.float64)
            first = np.repeat(starts - (np.cumsum(lengths) - lengths), lengths)
            pos = first + np.arange(total, dtype=np.int64)
            vals = data[pos] * np.repeat(w, lengths)
            return np.bincount(indices[pos], weights=vals, minlength=n).astype(np.float64)
        assert self.components is not None
        v = self.components
        u = (v[:, idx] * w[None, :]).sum(axis=1)
        scores: np.ndarray = (v * u[:, None]).sum(axis=0)
        return scores

    def recommend(self, idx: np.ndarray, w: np.ndarray, k: int, reason: str) -> dict[str, Any]:
        """`{"items", "scores", "fallback"}` for one validated, cleaned history."""
        if reason not in (NONE, UNKNOWN_CUSTOMER, NO_USABLE_HISTORY):
            raise ModelError(f"unknown fallback reason {reason!r}")
        k = min(int(k), self.catalog.size)
        if reason != NONE or self.model_id == "popularity":
            order = self._pop_order[:k]
            scores = self._pop_score[order]
        else:
            s = self.personal_scores(idx, w)
            arange, neg_pop = self._tie
            order = np.lexsort((arange, neg_pop, -s))[:k]
            scores = s[order]
        out = {
            "items": [str(c) for c in self.catalog.codes[order]],
            "scores": [float(x) for x in scores],
            "fallback": reason,
        }
        check_ranking(out, k=k, catalog=self._codes)
        return out

    # ------------------------------------------------------------------ persistence

    def arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "catalog": np.asarray(self.catalog.codes, dtype=str),
            "popularity": self.catalog.popularity.astype(np.int64),
            "n_baskets": np.asarray(self.catalog.n_baskets, dtype=np.int64),
        }
        if self.sim is not None:
            out["sim_indptr"] = self.sim.indptr.astype(np.int64)
            out["sim_indices"] = self.sim.indices.astype(np.int64)
            out["sim_data"] = self.sim.data.astype(np.float64)
        if self.components is not None:
            out["components"] = self.components.astype(np.float64)
        return out

    def to_bytes(self) -> bytes:
        return npz_bytes(self.arrays())


def load_ranker(model_id: str, path: Path) -> Ranker:
    if model_id not in _KEYS:
        raise ModelError(f"unknown recommendation model {model_id!r}")
    try:
        arrays = read_npz(path)
    except ArtifactError as exc:
        raise ModelError(str(exc)) from exc
    if set(arrays) != set(_KEYS[model_id]):
        raise ModelError(f"{path.name}: arrays {sorted(arrays)} are not those of {model_id}")
    codes = arrays["catalog"]
    if codes.dtype.kind != "U" or codes.ndim != 1:
        raise ModelError("catalog must be a 1-D unicode array")
    if len(set(codes.tolist())) != len(codes) or list(codes) != sorted(codes.tolist()):
        raise ModelError("catalog codes must be unique and sorted")
    catalog = Catalog(codes, arrays["popularity"].astype(np.int64), int(arrays["n_baskets"]))
    sim = None
    comps = None
    n = len(codes)
    if model_id == "item-cosine":
        try:
            sim = sparse.csr_matrix(
                (arrays["sim_data"], arrays["sim_indices"], arrays["sim_indptr"]), shape=(n, n)
            )
        except (ValueError, TypeError) as exc:
            raise ModelError(f"invalid similarity arrays ({exc})") from exc
        if not np.isfinite(sim.data).all():
            raise ModelError("similarities are not finite")
    if model_id == "svd-32":
        comps = arrays["components"]
    return Ranker(model_id, catalog, sim=sim, components=comps)


def digest_of_catalog(ranker: Ranker) -> str:
    return catalog_digest([str(c) for c in ranker.catalog.codes])


def ranking_doc(ranker: Ranker) -> dict[str, Any]:
    """`config/ranking.json`: what the evaluator and the Predictor read about the ranking."""
    return {
        "model_id": ranker.model_id,
        "catalog_size": ranker.catalog.size,
        "catalog_digest": digest_of_catalog(ranker),
        "tie_break": TIE_BREAK,
        "fallbacks": [NONE, UNKNOWN_CUSTOMER, NO_USABLE_HISTORY],
        "max_k": RECO_MAX_K,
    }


# ----------------------------------------------------------------------------- fitting


def fit_item_cosine(x: sparse.csr_matrix, *, neighbors: int) -> tuple[sparse.csr_matrix, dict[str, Any]]:
    """Top-`neighbors` cosine neighbours per item (self included with 1.0)."""
    n = x.shape[1]
    if neighbors < 1:
        raise ModelError("neighbors must be >= 1")
    gram = (x.T @ x).tocsr()
    gram.sort_indices()
    norms = np.sqrt(gram.diagonal())
    rows_i, rows_j, vals = [], [], []
    for i in range(n):
        a, b = gram.indptr[i], gram.indptr[i + 1]
        cols = gram.indices[a:b].astype(np.int64)
        sims = gram.data[a:b].astype(np.float64)
        keep = (cols != i) & (norms[cols] > 0) & (sims > 0)
        if norms[i] > 0:
            cols, sims = cols[keep], sims[keep] / (norms[i] * norms[cols[keep]])
        else:
            cols, sims = cols[:0], sims[:0]
        cols = np.r_[np.int64(i), cols]
        sims = np.r_[1.0, np.minimum(sims, 1.0)]
        order = np.lexsort((cols, -sims))[:neighbors]
        order = order[np.argsort(cols[order], kind="stable")]  # CSR rows with ascending columns
        rows_i.append(np.full(len(order), i, dtype=np.int64))
        rows_j.append(cols[order])
        vals.append(sims[order])
    sim = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows_i), np.concatenate(rows_j))),
        shape=(n, n),
        dtype=np.float64,
    )
    sim.sort_indices()
    info = {
        "neighbors": int(neighbors),
        "stored_similarities": int(sim.nnz),
        "items_with_signal": int((norms > 0).sum()),
    }
    return sim, info


def fit_svd(
    x: sparse.csr_matrix, *, n_components: int, n_iter: int, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    from sklearn.decomposition import TruncatedSVD
    from threadpoolctl import threadpool_limits

    rank_cap = min(x.shape) - 1
    comps = min(int(n_components), rank_cap)
    if comps < 1:
        raise ModelError(f"the interaction matrix {x.shape} is too small for TruncatedSVD")
    with threadpool_limits(limits=1):
        svd = TruncatedSVD(n_components=comps, algorithm="randomized", n_iter=n_iter, random_state=seed)
        svd.fit(x)
    components = np.ascontiguousarray(svd.components_, dtype=np.float64)
    info = {
        "n_components": int(n_components),
        "effective_components": comps,
        "explained_variance_ratio_sum": float(np.sum(svd.explained_variance_ratio_)),
        "n_iter": int(n_iter),
    }
    return components, info
