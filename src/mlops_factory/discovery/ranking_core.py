"""The arithmetic of the ranking template (A11): a time split, three rankers, and the metrics.

Pure numpy and scipy on integer codes; no file, no ledger, no id string. The metrics are NOT computed here:
the
callers pass the rankings to the repository's own metric library (`evaluation.metrics`, read only), so that
Recall@10, NDCG@10 and catalog coverage have one definition in the repository.

The interaction table is `(user, item, time[, weight])`. The split is by TIME, over all events:

- `train` is every event up to the cutoff at 70 % of the events in time order, `valid` the events up to the
  cutoff at 85 %, `test` the rest. A cutoff is a value of the time column, and an event at the cutoff goes to
  the earlier split, so two events with the same time are never in two splits. A table in which one time
  value holds so many events that a split is empty is refused by the caller, not fitted.
- the model of a split is fitted on the events BEFORE it (for `valid`: train; for `test`: train and valid)
  and on nothing else. A user who has no event before the split is cold: no model has a signal for them, so
  they are not evaluated (counted). An item that no earlier event has is outside the catalog: it can never be
  recommended, so it stays in the user's relevant items as a miss (counted), like the recommendation case.
- relevance: the items a user interacted with in the split that they had NOT interacted with before it
  (a recommendation of an item the user already has is not a recommendation); a user with none is not
  evaluated.

Rankers (CPU, no pickle, deterministic):

- `popularity`: the number of distinct users with the item before the split. The baseline.
- `item_cosine`: the cosine similarity of two items' columns of the interaction matrix, the `NEIGHBORS` most
  similar items per item kept; a user's score for an item is the sum of the similarities of the user's items.
- `svd`: a truncated SVD of the interaction matrix (a quarter of the smaller side, at most `SVD_COMPONENTS`,
  ARPACK from a seeded start vector);
  a user's score is the reconstruction of the user's row.

The interaction value is `log1p(count)` (or `log1p(sum of the weights)` when a weight column exists). The top
list of a user excludes the items they had, breaks ties by popularity and then by item code (stable), and has
at most `TOP_K` items.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as splinalg

TOP_K = 10
NEIGHBORS = 50
SVD_COMPONENTS = 32
SPLIT_SHARES = (0.70, 0.15, 0.15)
METHODS = ("popularity", "item_cosine", "svd")
BATCH_USERS = 512


class RankingError(ValueError):
    """A fault with a short code (`args[0]`) that the caller maps to a reason; never data."""


@dataclass(frozen=True)
class Events:
    """Interactions as integer codes; `time` is any totally ordered float, `weight` is positive or None."""

    user: np.ndarray
    item: np.ndarray
    time: np.ndarray
    weight: np.ndarray | None

    def __len__(self) -> int:
        return int(self.user.shape[0])

    def take(self, mask: np.ndarray) -> Events:
        return Events(
            self.user[mask],
            self.item[mask],
            self.time[mask],
            None if self.weight is None else self.weight[mask],
        )


@dataclass(frozen=True)
class TimeSplit:
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray

    def counts(self) -> tuple[int, int, int]:
        return int(self.train.sum()), int(self.valid.sum()), int(self.test.sum())


def time_split(time: np.ndarray, shares: tuple[float, float, float] = SPLIT_SHARES) -> TimeSplit:
    """The three masks of the global time cutoff (see the module docstring)."""
    n = int(time.shape[0])
    if n < 3:
        raise RankingError("too_few_events")
    ordered = np.sort(time, kind="stable")
    c_train = ordered[max(0, int(n * shares[0]) - 1)]
    c_valid = ordered[max(0, int(n * (shares[0] + shares[1])) - 1)]
    train = time <= c_train
    valid = (time > c_train) & (time <= c_valid)
    test = time > c_valid
    return TimeSplit(train, valid, test)


# ----------------------------------------------------------------------------- the matrix and the rankers


@dataclass(frozen=True)
class History:
    """What a ranker may know: the events before a split, as a users x catalog matrix (users with any)."""

    catalog: np.ndarray  # sorted item codes
    users: np.ndarray  # sorted user codes with at least one event
    matrix: sparse.csr_matrix
    popularity: np.ndarray  # distinct users per catalog item

    @property
    def catalog_size(self) -> int:
        return int(self.catalog.shape[0])


def build_history(events: Events) -> History:
    if len(events) == 0:
        raise RankingError("empty_history")
    catalog = np.unique(events.item)
    users = np.unique(events.user)
    rows = np.searchsorted(users, events.user)
    cols = np.searchsorted(catalog, events.item)
    values = np.ones(len(events)) if events.weight is None else np.asarray(events.weight, dtype=np.float64)
    summed = sparse.coo_matrix((values, (rows, cols)), shape=(len(users), len(catalog))).tocsr()
    summed.sum_duplicates()
    if not np.isfinite(summed.data).all():  # weights that add up past the float range
        raise RankingError("non_finite_values")
    summed.data = np.log1p(summed.data)
    summed.eliminate_zeros()
    summed.sort_indices()
    popularity = np.asarray((summed > 0).sum(axis=0), dtype=np.float64).ravel()
    return History(catalog, users, summed, popularity)


def fit_item_cosine(hist: History, *, neighbors: int = NEIGHBORS) -> np.ndarray:
    """The item-item similarity (catalog x catalog, float32): cosine of columns, no self, top `neighbors`."""
    x = hist.matrix
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0), dtype=np.float64).ravel())
    inverse = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    scaled = x @ sparse.diags(inverse)
    sim = np.asarray((scaled.T @ scaled).todense(), dtype=np.float32)
    if not np.isfinite(sim).all():
        raise RankingError("non_finite_scores")
    np.fill_diagonal(sim, 0.0)
    n = sim.shape[0]
    if n > neighbors:
        drop = np.argpartition(-sim, neighbors - 1, axis=1)[:, neighbors:]
        np.put_along_axis(sim, drop, 0.0, axis=1)
    return sim


def svd_rank(shape: tuple[int, ...], components: int = SVD_COMPONENTS) -> int:
    """The number of singular vectors: a quarter of the smaller side of the matrix, at least 2 and at most
    `components`, and always below the smaller side (ARPACK needs k < min(shape))."""
    smaller = min(shape)
    return min(components, max(2, smaller // 4), smaller - 1)


def fit_svd(hist: History, *, seed: int, components: int = SVD_COMPONENTS) -> np.ndarray:
    """`vt` (k x catalog): right singular vectors of the interaction matrix, from a seeded start vector."""
    x = hist.matrix.astype(np.float64)
    k = svd_rank(x.shape, components)
    if k < 1:
        raise RankingError("svd_too_small")
    v0 = np.random.default_rng(seed).uniform(-1.0, 1.0, size=min(x.shape))
    try:
        _u, _s, vt = splinalg.svds(x, k=k, v0=v0)
    except (splinalg.ArpackError, ValueError, np.linalg.LinAlgError):
        raise RankingError("svd_failed") from None
    if not np.isfinite(vt).all():
        raise RankingError("svd_failed")
    return np.ascontiguousarray(vt, dtype=np.float64)


@dataclass(frozen=True)
class Model:
    method: str
    hist: History
    sim: np.ndarray | None = None
    vt: np.ndarray | None = None


def fit(method: str, hist: History, *, seed: int) -> Model:
    if method == "popularity":
        return Model(method, hist)
    if method == "item_cosine":
        return Model(method, hist, sim=fit_item_cosine(hist))
    if method == "svd":
        return Model(method, hist, vt=fit_svd(hist, seed=seed))
    raise RankingError("unknown_method")


def _scores(model: Model, rows: sparse.csr_matrix) -> np.ndarray:
    if model.method == "popularity":
        return np.tile(model.hist.popularity, (rows.shape[0], 1))
    if model.method == "item_cosine":
        assert model.sim is not None
        return np.asarray(rows @ model.sim, dtype=np.float64)
    assert model.vt is not None
    return np.asarray((rows @ model.vt.T) @ model.vt, dtype=np.float64)


def recommend(model: Model, user_codes: Sequence[int] | np.ndarray, *, k: int = TOP_K) -> list[list[int]]:
    """The top list (item codes) of each user, who must have history. Seen items are never listed."""
    hist = model.hist
    rows_of = np.searchsorted(hist.users, np.asarray(user_codes, dtype=np.int64))
    if rows_of.size and (
        rows_of.max() >= len(hist.users) or not np.array_equal(hist.users[rows_of], np.asarray(user_codes))
    ):
        raise RankingError("user_without_history")
    by_popularity = np.argsort(-hist.popularity, kind="stable")  # the tie-break order of the columns
    out: list[list[int]] = []
    for start in range(0, len(rows_of), BATCH_USERS):
        block = hist.matrix[rows_of[start : start + BATCH_USERS]]
        scores = _scores(model, block)
        seen_r, seen_c = block.nonzero()
        scores[seen_r, seen_c] = -np.inf
        if np.isnan(scores).any() or np.isposinf(scores).any():
            raise RankingError("non_finite_scores")
        permuted = scores[:, by_popularity]
        order = np.argsort(-permuted, axis=1, kind="stable")[:, :k]
        for i in range(order.shape[0]):
            picked = order[i]
            keep = picked[np.isfinite(permuted[i, picked])]
            out.append([int(hist.catalog[by_popularity[j]]) for j in keep])
    return out


# ----------------------------------------------------------------------------- relevance


@dataclass(frozen=True)
class Targets:
    """The users of a split who can be evaluated and what is relevant for them."""

    users: np.ndarray  # sorted user codes (history and at least one new item)
    relevant: list[list[int]]  # per user, sorted item codes
    n_users_in_split: int  # users with an event in the split
    n_cold_users: int  # of them: no event before the split
    n_no_new_item: int  # of them: nothing new
    n_relevant: int
    n_relevant_out_of_catalog: int


def targets(history: Events, split: Events, catalog: np.ndarray, users_with_history: np.ndarray) -> Targets:
    """The evaluable users of `split` given the events before it (see the module docstring)."""
    n_items = int(max(history.item.max(initial=0), split.item.max(initial=0))) + 1

    def key(users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return users.astype(np.int64) * n_items + items.astype(np.int64)

    seen = np.unique(key(history.user, history.item))
    pairs = np.unique(key(split.user, split.item))
    new = pairs[~np.isin(pairs, seen)]
    new_users, new_items = new // n_items, new % n_items
    in_split = np.unique(split.user)
    cold = in_split[~np.isin(in_split, users_with_history)]
    warm_new = np.isin(new_users, users_with_history)
    new_users, new_items = new_users[warm_new], new_items[warm_new]
    evaluable = np.unique(new_users)
    boundaries = np.searchsorted(new_users, evaluable)  # `new` is sorted by user, then item
    groups = np.split(new_items, boundaries[1:]) if evaluable.size else []
    relevant = [sorted(int(i) for i in g) for g in groups]
    out_of_catalog = int((~np.isin(new_items, catalog)).sum())
    warm_users = np.setdiff1d(in_split, cold)
    return Targets(
        users=evaluable,
        relevant=relevant,
        n_users_in_split=int(in_split.size),
        n_cold_users=int(cold.size),
        n_no_new_item=int(np.setdiff1d(warm_users, evaluable).size),
        n_relevant=int(new_items.size),
        n_relevant_out_of_catalog=out_of_catalog,
    )
