"""Inputs, label events, as-of history aggregates and the fixed feature encoding (U02).

Inputs (`INPUT_COLUMNS`): the transaction time, the pseudonymous customer and terminal ids and the
amount (data contract roles time / group / group / feature). The contract's forbidden, id, target and
label-meta columns (`transaction_id`, `is_fraud`, `fraud_scenario`, `label_available_at`,
`label_never_arrives`) are dropped *explicitly* before anything is selected. Labels never come from the
synthetic truth column: they come from the versioned label events (`transaction_id`, `label`,
`observed_at`, `version`), as an operator would observe them.

As-of history (`PREPROCESS_VERSION`). For a transaction at time t of customer c at terminal m:
- the customer (terminal) history is every *other* known transaction of c (of m) with
  `t - window <= tx_time < t` (`interfaces/cases.py` rule H1; the transaction itself and others at
  exactly t are not history);
- a history label counts only when a version of it was observed at or before t, and then with the
  latest such version (H2/H3: a label not yet observed, or one that never arrives, is unknown — it is
  neither a negative nor a positive; a correction observed later is not used).

Aggregates (integers, so the two implementations below agree exactly): per window, the number of
history transactions (`n`), their amount in whole cents (`cents`), the number with a known label
(`labeled`) and the number labelled fraud (`fraud`). They are computed twice, independently:
- `history_aggregates`: vectorized over a whole table (training and the dev predictions), with label
  *deltas* (the first version adds a known label, a later version changes it) and an observation time;
- `entry_aggregates`: from the entries of parsed requests (the Predictor), whose labels the request
  builder already resolved as of the request time.
`assemble` turns either into the same float feature matrix; `check_point_in_time` compares the
vectorized aggregates with requests built from data truncated at each probe's time.

Amounts above `AMOUNT_CAP` saturate (in the features and in the cents), which keeps every sum inside
int64 and every feature finite. Nothing here is fitted, so nothing is re-fitted at inference time.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import validate as va
from mlops_factory.interfaces.cases import FRAUD_HISTORY_DAYS

PREPROCESS_VERSION = "fraud-features/1"
ROW_ID = "row_id"
TIME, CUSTOMER, TERMINAL, AMOUNT = "tx_time", "customer_id", "terminal_id", "amount"
INPUT_COLUMNS: tuple[str, ...] = (TIME, CUSTOMER, TERMINAL, AMOUNT)
TARGET = "is_fraud"
# declared again here (and checked against the contract) so a contract edit cannot silently turn one
# of them into an input
FORBIDDEN_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    TARGET,
    "fraud_scenario",
    "label_available_at",
    "label_never_arrives",
)
EVENT_COLUMNS: tuple[str, ...] = ("transaction_id", "label", "observed_at", "version")

US_PER_HOUR = 3_600_000_000
US_PER_DAY = 24 * US_PER_HOUR
HISTORY_DAYS = FRAUD_HISTORY_DAYS
COUNT_WINDOWS_DAYS: tuple[int, ...] = (1, 7, 30)
LABEL_WINDOWS_DAYS: tuple[int, ...] = (14, 30)
AMOUNT_CAP = 1.0e9
NIGHT_END_HOUR = 6.0
GROUPS: tuple[str, ...] = ("cust", "term")
NO_OBS = np.iinfo(np.int64).max  # padding of a missing label version (never observed)
_CELLS = 2_000_000  # request x history cells per chunk of the dense window sums

AGGREGATES: tuple[str, ...] = tuple(
    [f"{g}_{k}_{w}d" for g in GROUPS for w in COUNT_WINDOWS_DAYS for k in ("n", "cents")]
    + [f"{g}_{k}_{w}d" for g in GROUPS for w in LABEL_WINDOWS_DAYS for k in ("labeled", "fraud")]
)
# Raw counts over 30 days (and counts of known labels) grow with the length of the available history,
# which the first month of any data set truncates: they would differ between early train rows and
# later rows for no reason but the data start. Only short counts, means, ratios and rates are features.
FEATURE_NAMES: tuple[str, ...] = (
    "amount",
    "hour_of_day",
    "night",
    "cust_n_1d",
    "cust_n_7d",
    "cust_mean_amount_7d",
    "cust_mean_amount_30d",
    "amount_to_cust_mean_7d",
    "amount_to_cust_mean_30d",
    "cust_mean_30d_to_amount",
    "cust_fraud_14d",
    "cust_fraud_rate_14d",
    "cust_fraud_rate_30d",
    "term_n_1d",
    "term_n_7d",
    "term_fraud_14d",
    "term_fraud_rate_14d",
    "term_fraud_rate_30d",
)
# A made-up transaction (not a data row): warm-up input and the MLflow signature example.
EXAMPLE_RECORD: dict[str, Any] = {
    "tx_time": "2026-01-31T12:00:00.000000Z",
    "customer_id": "c-example",
    "terminal_id": "t-example",
    "amount": 42.5,
    "customer_history": [
        {
            "tx_time": "2026-01-20T09:30:00.000000Z",
            "amount": 40.0,
            "label": 0,
            "label_observed_at": "2026-01-27T09:30:00.000000Z",
        },
        {"tx_time": "2026-01-30T18:00:00.000000Z", "amount": 35.0, "label": None, "label_observed_at": None},
    ],
    "terminal_history": [
        {
            "tx_time": "2026-01-15T11:00:00.000000Z",
            "amount": 12.0,
            "label": 1,
            "label_observed_at": "2026-01-22T11:00:00.000000Z",
        },
        {"tx_time": "2026-01-31T08:00:00.000000Z", "amount": 60.0, "label": None, "label_observed_at": None},
    ],
}


class FeatureError(ValueError):
    """The data cannot be turned into model inputs (missing columns, invalid values, label events)."""


# --------------------------------------------------------------------------- contract and columns


def load_contract(root: Path) -> DataContract:
    doc = load_document(root / "contracts" / "cases" / "fraud_demo" / "data.yaml", expect=DataContract)
    assert isinstance(doc, DataContract)
    return doc


def check_contract(contract: DataContract, features: Sequence[str]) -> None:
    """The configured raw inputs must be exactly `INPUT_COLUMNS`, none of them forbidden, and the
    contract must still forbid `FORBIDDEN_COLUMNS`. Raises `LeakageError` / `FeatureError`."""
    va.check_feature_columns(features, contract)  # forbidden/target/id/label_meta -> LeakageError
    missing_forbidden = sorted(set(FORBIDDEN_COLUMNS) - set(contract.forbidden_features))
    if missing_forbidden:
        raise va.LeakageError(f"data contract no longer declares {missing_forbidden} as forbidden")
    roles = {c.name: c.role for c in contract.columns}
    want = {TIME: "time", CUSTOMER: "group", TERMINAL: "group", AMOUNT: "feature"}
    if sorted(features) != sorted(INPUT_COLUMNS) or any(roles.get(c) != r for c, r in want.items()):
        raise FeatureError(
            f"features {list(features)} (contract roles {[roles.get(c) for c in INPUT_COLUMNS]}) differ "
            f"from the {PREPROCESS_VERSION} inputs {list(INPUT_COLUMNS)}"
        )
    if contract.time.event_at != TIME:
        raise FeatureError(f"the contract's event time is {contract.time.event_at!r}, not {TIME!r}")
    if contract.label.column != TARGET:
        raise FeatureError(f"the contract's label is {contract.label.column!r}, not {TARGET!r}")


def select(frame: pd.DataFrame) -> pd.DataFrame:
    """Row id and model inputs of a frame: forbidden columns dropped first, then the allowed columns."""
    view = frame.drop(columns=[c for c in FORBIDDEN_COLUMNS if c in frame.columns])
    missing = [c for c in (ROW_ID, *INPUT_COLUMNS) if c not in view.columns]
    if missing:
        raise FeatureError(f"missing input columns {missing}")
    out = view.loc[:, [ROW_ID, *INPUT_COLUMNS]]
    leaked = sorted(set(out.columns) & set(FORBIDDEN_COLUMNS))
    if leaked:  # pragma: no cover - guarded by construction; kept as a second, independent check
        raise va.LeakageError(f"forbidden columns reached the model inputs: {leaked}")
    return out


def spec() -> dict[str, Any]:
    """The preprocessing description stored next to every model (`preprocess.json`)."""
    return {
        "version": PREPROCESS_VERSION,
        "inputs": [
            {"name": TIME, "dtype": "time"},
            {"name": CUSTOMER, "dtype": "str"},
            {"name": TERMINAL, "dtype": "str"},
            {"name": AMOUNT, "dtype": "float", "min": 0.0, "saturates_at": AMOUNT_CAP},
        ],
        "history_days": HISTORY_DAYS,
        "count_windows_days": list(COUNT_WINDOWS_DAYS),
        "label_windows_days": list(LABEL_WINDOWS_DAYS),
        "history": "entries with tx_time in [t - window, t); labels observed at or before t only "
        "(latest version); an unknown label is neither positive nor negative",
        "cents": "rint(min(amount, saturates_at) * 100)",
        "night_end_hour": NIGHT_END_HOUR,
        "aggregates": list(AGGREGATES),
        "features": list(FEATURE_NAMES),
        "dropped": list(FORBIDDEN_COLUMNS),
        "labels_from": "label events (transaction_id, label, observed_at, version); never the truth column",
    }


def spec_digest() -> str:
    return digest_json(spec())


def rows_digest(row_ids: Sequence[str] | np.ndarray | pd.Series) -> str:
    """Digest of a set of row ids (order-free), as in `data.validate.FitRecord`."""
    return digest_json(sorted(map(str, row_ids)))


# --------------------------------------------------------------------------- times and amounts


def to_us(values: pd.Series | pd.DatetimeIndex | Sequence[Any]) -> np.ndarray:
    """UTC microseconds since the epoch (floored), as int64. Missing times raise FeatureError."""
    ts = pd.to_datetime(pd.Series(values), utc=True)
    if ts.isna().any():
        raise FeatureError(f"{int(ts.isna().sum())} missing times")
    us = (ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(1, "us")
    return np.asarray(us.to_numpy(dtype=np.int64), dtype=np.int64)


def capped(amount: np.ndarray) -> np.ndarray:
    return np.minimum(np.asarray(amount, dtype=np.float64), AMOUNT_CAP)


def cents(amount: np.ndarray) -> np.ndarray:
    return np.rint(capped(amount) * 100.0).astype(np.int64)


def day_codes(t_us: np.ndarray) -> np.ndarray:
    """UTC day number (days since 1970-01-01) of each time."""
    return np.floor_divide(np.asarray(t_us, dtype=np.int64), US_PER_DAY)


# --------------------------------------------------------------------------- known history


@dataclass(frozen=True)
class History:
    """Known transactions (input order) and their label versions, as validated arrays.

    `obs_us[i, v]` / `label[i, v]`: the v-th label version of transaction i (ascending version and
    observation time); `NO_OBS` / -1 pad transactions with fewer versions."""

    row_id: np.ndarray  # str
    t_us: np.ndarray  # int64
    customer: np.ndarray  # str
    terminal: np.ndarray  # str
    amount: np.ndarray  # float64
    obs_us: np.ndarray  # int64 (n, V)
    label: np.ndarray  # int64 (n, V)

    def __len__(self) -> int:
        return int(self.t_us.size)

    @property
    def cents(self) -> np.ndarray:
        return cents(self.amount)

    def subset(self, keep: np.ndarray, *, observed_by: int | None = None) -> History:
        """Rows `keep` (bool mask or indices); with `observed_by`, label versions observed later are
        removed (what was known at that time)."""
        obs = self.obs_us[keep]
        lab = self.label[keep]
        if observed_by is not None:
            late = obs > observed_by
            obs = np.where(late, NO_OBS, obs)
            lab = np.where(late, -1, lab)
        return History(
            self.row_id[keep], self.t_us[keep], self.customer[keep], self.terminal[keep],
            self.amount[keep], obs, lab,
        )  # fmt: skip


def prepare(frame: pd.DataFrame, events: pd.DataFrame) -> History:
    """Validate the known transactions (`row_id` + `INPUT_COLUMNS`) and their label events
    (`EVENT_COLUMNS`; `transaction_id` is the row id) and return them as arrays."""
    tx = select(frame)
    row_id = tx[ROW_ID].astype(str).to_numpy(dtype=object)
    if tx[ROW_ID].isna().any() or len(set(row_id)) != len(row_id):
        raise FeatureError("row ids must exist and be unique")
    for col in (CUSTOMER, TERMINAL):
        if tx[col].isna().any():
            raise FeatureError(f"{int(tx[col].isna().sum())} rows have no {col}")
    t_us = to_us(tx[TIME])
    try:
        amount = tx[AMOUNT].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise FeatureError(f"amounts are not numbers: {exc}") from exc
    if not np.isfinite(amount).all() or (amount < 0).any():
        raise FeatureError("amounts must be finite and >= 0")
    missing = [c for c in EVENT_COLUMNS if c not in events.columns]
    if missing:
        raise FeatureError(f"label events miss columns {missing}")
    n = len(row_id)
    pos = pd.Series(np.arange(n), index=pd.Index(row_id))
    ev_tx = events["transaction_id"].astype(str)
    unknown = ~ev_tx.isin(pos.index)
    if unknown.any():
        raise FeatureError(f"{int(unknown.sum())} label events name unknown transactions")
    owner = pos.loc[ev_tx].to_numpy(dtype=np.int64)
    labels = events["label"]
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise FeatureError("event labels must be 0/1")
    version = events["version"]
    if version.isna().any() or (version % 1 != 0).any() or (version < 1).any():
        raise FeatureError("event versions must be whole numbers >= 1")
    obs = to_us(events["observed_at"])
    if (obs < t_us[owner]).any():
        raise FeatureError(f"{int((obs < t_us[owner]).sum())} labels are observed before their transaction")
    ev = pd.DataFrame(
        {"owner": owner, "version": version.astype(np.int64).to_numpy(), "obs": obs,
         "label": labels.astype(np.int64).to_numpy()}
    ).sort_values(["owner", "version"], kind="mergesort")  # fmt: skip
    if ev.duplicated(["owner", "version"]).any():
        raise FeatureError("a label version is recorded twice for one transaction")
    same = ev["owner"].to_numpy()[1:] == ev["owner"].to_numpy()[:-1]
    if (np.diff(ev["obs"].to_numpy())[same] < 0).any():
        raise FeatureError("a later label version is observed before an earlier one")
    rank = ev.groupby("owner").cumcount().to_numpy()
    width = int(rank.max()) + 1 if len(ev) else 1
    obs_m = np.full((n, width), NO_OBS, dtype=np.int64)
    lab_m = np.full((n, width), -1, dtype=np.int64)
    obs_m[ev["owner"].to_numpy(), rank] = ev["obs"].to_numpy()
    lab_m[ev["owner"].to_numpy(), rank] = ev["label"].to_numpy()
    return History(
        row_id, t_us, tx[CUSTOMER].astype(str).to_numpy(dtype=object),
        tx[TERMINAL].astype(str).to_numpy(dtype=object), amount, obs_m, lab_m,
    )  # fmt: skip


def concat(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Known transactions of several splits (each through `select`), in the given order."""
    return pd.concat([select(f) for f in frames], ignore_index=True)


def labels_at(h: History, at: int | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(label, observed_us) of each transaction with the latest version observed at or before `at`
    (a time, or one time per row); -1 / `NO_OBS` when no version was observed by then."""
    at_arr = np.broadcast_to(np.asarray(at, dtype=np.int64), (len(h),))
    visible = (h.obs_us <= at_arr[:, None]).sum(axis=1)
    rows = np.arange(len(h))
    last = np.maximum(visible - 1, 0)
    label = np.where(visible > 0, h.label[rows, last], -1)
    obs = np.where(visible > 0, h.obs_us[rows, last], NO_OBS)
    return label.astype(np.int64), obs.astype(np.int64)


# --------------------------------------------------------------------------- vectorized aggregates


def _window_sums(
    req_t: np.ndarray,
    hist_t: np.ndarray,
    values: np.ndarray,
    windows_us: Sequence[int],
    visible_us: np.ndarray | None = None,
) -> np.ndarray:
    """(m, len(windows), v) integer sums of `values` (k, v) over history items with
    `t - w <= hist_t < t` (and `visible_us <= t` when given), for each request time t."""
    m, k = req_t.size, hist_t.size
    out = np.zeros((m, len(windows_us), values.shape[1]), dtype=np.int64)
    if m == 0 or k == 0:
        return out
    step = max(1, _CELLS // k)
    for s in range(0, m, step):
        t = req_t[s : s + step, None]
        before = hist_t[None, :] < t
        if visible_us is not None:
            before &= visible_us[None, :] <= t
        for j, w in enumerate(windows_us):
            mask = before & (hist_t[None, :] >= t - w)
            out[s : s + step, j, :] = mask.astype(np.int64) @ values
    return out


def _groups(keys: np.ndarray) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(pd.Series(keys, dtype=object), sort=True)
    return np.asarray(codes, dtype=np.int64), len(uniques)


def history_aggregates(h: History, rows: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """`AGGREGATES` of each row in `rows` (indices; default all) at its own time, from every known
    transaction of `h` and the label versions observed by then (vectorized; dense per group)."""
    idx = np.arange(len(h)) if rows is None else np.asarray(rows, dtype=np.int64)
    out = {name: np.zeros(idx.size, dtype=np.int64) for name in AGGREGATES}
    cents_all = h.cents
    # label deltas: the first version makes the label known, a later one changes it
    owner, ver = np.nonzero(h.obs_us != NO_OBS)
    d_labeled = (ver == 0).astype(np.int64)
    prev = np.where(ver > 0, h.label[owner, np.maximum(ver - 1, 0)], 0)
    d_fraud = h.label[owner, ver] - prev
    d_obs = h.obs_us[owner, ver]
    count_w = [w * US_PER_DAY for w in COUNT_WINDOWS_DAYS]
    label_w = [w * US_PER_DAY for w in LABEL_WINDOWS_DAYS]
    for g, keys in (("cust", h.customer), ("term", h.terminal)):
        codes, n_groups = _groups(keys)
        req_codes = codes[idx]
        req_order = np.argsort(req_codes, kind="stable")
        req_bounds = np.searchsorted(req_codes[req_order], np.arange(n_groups + 1))
        hist_order = np.argsort(codes, kind="stable")
        hist_bounds = np.searchsorted(codes[hist_order], np.arange(n_groups + 1))
        d_codes = codes[owner]
        d_order = np.argsort(d_codes, kind="stable")
        d_bounds = np.searchsorted(d_codes[d_order], np.arange(n_groups + 1))
        for code in range(n_groups):
            r = req_order[req_bounds[code] : req_bounds[code + 1]]
            if r.size == 0:
                continue
            req_t = h.t_us[idx[r]]
            hh = hist_order[hist_bounds[code] : hist_bounds[code + 1]]
            counts = _window_sums(
                req_t, h.t_us[hh], np.column_stack([np.ones(hh.size, np.int64), cents_all[hh]]), count_w
            )
            for j, w in enumerate(COUNT_WINDOWS_DAYS):
                out[f"{g}_n_{w}d"][r] = counts[:, j, 0]
                out[f"{g}_cents_{w}d"][r] = counts[:, j, 1]
            dd = d_order[d_bounds[code] : d_bounds[code + 1]]
            labs = _window_sums(
                req_t,
                h.t_us[owner[dd]],
                np.column_stack([d_labeled[dd], d_fraud[dd]]),
                label_w,
                visible_us=d_obs[dd],
            )
            for j, w in enumerate(LABEL_WINDOWS_DAYS):
                out[f"{g}_labeled_{w}d"][r] = labs[:, j, 0]
                out[f"{g}_fraud_{w}d"][r] = labs[:, j, 1]
    return out


# --------------------------------------------------------------------------- per-request aggregates


@dataclass(frozen=True)
class Entries:
    """History entries of one request side, already validated: times (µs), cents, label (-1 unknown)."""

    t_us: np.ndarray
    cents: np.ndarray
    label: np.ndarray


def entry_aggregates(t_us: np.ndarray, sides: Mapping[str, Sequence[Entries]]) -> dict[str, np.ndarray]:
    """`AGGREGATES` of n requests at times `t_us` from their parsed history entries
    (`sides["cust"][i]`, `sides["term"][i]`): the labels in the entries are used as given."""
    n = int(np.asarray(t_us).size)
    out: dict[str, np.ndarray] = {}
    for g in GROUPS:
        items = list(sides[g])
        if len(items) != n:
            raise ValueError(f"{g}: {len(items)} histories for {n} requests")
        sizes = np.array([e.t_us.size for e in items], dtype=np.int64)
        owner = np.repeat(np.arange(n, dtype=np.int64), sizes)
        et = np.concatenate([e.t_us for e in items]) if n else np.zeros(0, np.int64)
        ec = np.concatenate([e.cents for e in items]) if n else np.zeros(0, np.int64)
        el = np.concatenate([e.label for e in items]) if n else np.zeros(0, np.int64)
        start = np.asarray(t_us, dtype=np.int64)[owner]
        for w in COUNT_WINDOWS_DAYS:
            inside = et >= start - w * US_PER_DAY
            out[f"{g}_n_{w}d"] = np.bincount(owner[inside], minlength=n).astype(np.int64)
            total = np.zeros(n, dtype=np.int64)
            np.add.at(total, owner[inside], ec[inside])
            out[f"{g}_cents_{w}d"] = total
        for w in LABEL_WINDOWS_DAYS:
            inside = et >= start - w * US_PER_DAY
            out[f"{g}_labeled_{w}d"] = np.bincount(owner[inside & (el >= 0)], minlength=n).astype(np.int64)
            out[f"{g}_fraud_{w}d"] = np.bincount(owner[inside & (el == 1)], minlength=n).astype(np.int64)
    return {name: out[name] for name in AGGREGATES}


# --------------------------------------------------------------------------- feature matrix


def _ratio(num: np.ndarray, den: np.ndarray, default: float) -> np.ndarray:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.full(num.shape, default, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def assemble(amount: np.ndarray, t_us: np.ndarray, agg: Mapping[str, np.ndarray]) -> np.ndarray:
    """(n, len(FEATURE_NAMES)) float64 matrix from the amounts, times and integer aggregates."""
    amt = capped(amount)
    hour = np.mod(np.asarray(t_us, dtype=np.int64), US_PER_DAY) / US_PER_HOUR
    cols: dict[str, np.ndarray] = {"amount": amt, "hour_of_day": hour, "night": (hour < NIGHT_END_HOUR) * 1.0}
    for w in COUNT_WINDOWS_DAYS:
        cols[f"cust_n_{w}d"] = agg[f"cust_n_{w}d"].astype(np.float64)
        cols[f"term_n_{w}d"] = agg[f"term_n_{w}d"].astype(np.float64)
        cols[f"cust_mean_amount_{w}d"] = _ratio(agg[f"cust_cents_{w}d"] / 100.0, agg[f"cust_n_{w}d"], 0.0)
    for w in (7, 30):  # without history (or a zero mean) the ratio is neutral
        cols[f"amount_to_cust_mean_{w}d"] = _ratio(amt, cols[f"cust_mean_amount_{w}d"], 1.0)
    cols["cust_mean_30d_to_amount"] = _ratio(cols["cust_mean_amount_30d"], amt, 0.0)
    for g in GROUPS:
        for w in LABEL_WINDOWS_DAYS:
            lab, fr = agg[f"{g}_labeled_{w}d"], agg[f"{g}_fraud_{w}d"]
            cols[f"{g}_labeled_{w}d"] = lab.astype(np.float64)
            cols[f"{g}_fraud_{w}d"] = fr.astype(np.float64)
            cols[f"{g}_fraud_rate_{w}d"] = _ratio(fr, lab, 0.0)
    x = (
        np.column_stack([cols[name] for name in FEATURE_NAMES])
        if len(amt)
        else np.zeros((0, len(FEATURE_NAMES)))
    )
    if not np.isfinite(x).all():  # pragma: no cover - amounts saturate and ratios have defaults
        raise FeatureError("a feature is not finite")
    return np.asarray(x, dtype=np.float64)


def features_of(h: History, rows: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(feature matrix, aggregates) of `rows` (default all) of a known history (vectorized path)."""
    idx = np.arange(len(h)) if rows is None else np.asarray(rows, dtype=np.int64)
    agg = history_aggregates(h, idx)
    return assemble(h.amount[idx], h.t_us[idx], agg), agg


# --------------------------------------------------------------------------- slices and checks


def high_amount_cut(train_amount: np.ndarray) -> float:
    """The `high_amount` slice cut: the 90th percentile of the train amounts (evaluation contract)."""
    a = np.asarray(train_amount, dtype=np.float64)
    if a.size == 0:
        raise FeatureError("no train amounts for the high_amount cut")
    return float(np.quantile(a, 0.9))


def prior_counts(h: History, rows: np.ndarray | None = None) -> np.ndarray:
    """Number of known earlier transactions (any age) of each row's customer (`new_customers` slice)."""
    idx = np.arange(len(h)) if rows is None else np.asarray(rows, dtype=np.int64)
    codes, n_groups = _groups(h.customer)
    order = np.lexsort((h.t_us, codes))
    out = np.zeros(idx.size, dtype=np.int64)
    sorted_codes, sorted_t = codes[order], h.t_us[order]
    bounds = np.searchsorted(sorted_codes, np.arange(n_groups + 1))
    for k, i in enumerate(idx):
        lo, hi = bounds[codes[i]], bounds[codes[i] + 1]
        out[k] = int(np.searchsorted(sorted_t[lo:hi], h.t_us[i], side="left"))
    return out


NEW_CUSTOMER_MAX_PRIOR = 4  # "fewer than 5 transactions before the prediction time"


def probe_rows(n_train: int, n_dev: int, per_split: int = 60, edge: int = 10) -> np.ndarray:
    """Deterministic probe rows of a train+dev history (train first): evenly spaced rows of each
    split plus the last train and first dev rows (the split boundary)."""
    picks: set[int] = set()
    for first, size in ((0, n_train), (n_train, n_dev)):
        if size:
            picks.update(int(first + v) for v in np.linspace(0, size - 1, min(per_split, size)).round())
    picks.update(range(max(0, n_train - edge), n_train))
    picks.update(range(n_train, min(n_train + n_dev, n_train + edge)))
    return np.array(sorted(picks), dtype=np.int64)


def check_point_in_time(h: History, agg: Mapping[str, np.ndarray], probes: Sequence[int]) -> int:
    """Each probe row's vectorized aggregates (`agg[name][i]` for row i of `h`) must equal the
    aggregates of a request built (H1–H3 builder) from the data *truncated* at that row's time:
    only earlier transactions and the label versions observed by then. One leaked future
    transaction or label makes them differ. Returns the number of probes; raises LeakageError."""
    from mlops_factory.cases.fraud_demo import requests as rq

    index = np.arange(len(h))
    for i in (int(p) for p in probes):
        t = int(h.t_us[i])
        # what was known at t about this customer and terminal (no other row can enter the request)
        related = (h.customer == h.customer[i]) | (h.terminal == h.terminal[i])
        keep = ((h.t_us < t) & related) | (index == i)
        known = h.subset(keep, observed_by=t)
        target = int(np.flatnonzero(known.row_id == h.row_id[i])[0])
        record = rq.Builder(known).request(target)
        parsed = rq.parse_records([record])
        got = entry_aggregates(np.array([parsed[0].t_us]), {g: [parsed[0].sides[g]] for g in GROUPS})
        bad = [name for name in AGGREGATES if int(got[name][0]) != int(agg[name][i])]
        if bad:
            raise va.LeakageError(
                f"row {h.row_id[i]}: {bad} differ from what was known at its time (future information used)"
            )
    return len(probes)


def check_request_parity(
    h: History, agg: Mapping[str, np.ndarray], rows: Sequence[int] | np.ndarray, chunk: int = 256
) -> int:
    """Every row in `rows` (the fitted train rows and the dev rows): its vectorized aggregates must
    equal the aggregates of its H1–H3 request, parsed and validated like a served request. The parser
    refuses any entry at or after the row's time and any label observed after it, so equal aggregates
    mean the vectorized features of that row used nothing the request could not carry; the builder
    itself is checked against truncated data by `check_point_in_time`. Requests are built and
    discarded in chunks. Returns the number of rows; raises LeakageError naming the first bad row."""
    from mlops_factory.cases.fraud_demo import requests as rq

    idx = np.asarray(rows, dtype=np.int64)
    builder = rq.Builder(h)
    for start in range(0, idx.size, chunk):
        part = idx[start : start + chunk]
        parsed = rq.parse_records(builder.requests(part), max(chunk, 1))
        got = entry_aggregates(
            np.array([p.t_us for p in parsed], dtype=np.int64),
            {g: [p.sides[g] for p in parsed] for g in GROUPS},
        )
        for name in AGGREGATES:
            bad = np.flatnonzero(got[name] != np.asarray(agg[name])[part])
            if bad.size:
                i = int(part[bad[0]])
                raise va.LeakageError(
                    f"row {h.row_id[i]} ({bad.size} rows in its chunk): {name} differs from its as-of "
                    "request (information the request cannot carry was used)"
                )
    return int(idx.size)


def is_finite_number(value: object) -> bool:
    """A JSON-style number: int/float (numpy scalars included), not bool, finite."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):  # a huge int that has no float value
        return False
