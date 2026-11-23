"""Trusted request builders of the acceptance evaluator for the five M3 cases (G04, ADR-0035).

The rules are those fixed in `interfaces/cases.py` (ADR-0034). This module is the trusted side's
own implementation: it imports nothing of `mlops_factory.cases` (the agent-side builders, U02–U06);
U07 checks that both sides build identical requests on the same data. The callers
(`evaluation/case_adapters.py`) hand it frames read from the verified bytes of the operator's
acceptance file and of the split files the candidate was trained with.

Times are handled as integer microseconds since the epoch (UTC), floored like
`interfaces.cases.canonical_time`, and written with `canonical_time`; comparisons are therefore
the comparisons of `parse_time` values.

- fraud (H1–H3): `fraud_requests`. Every visible transaction (train, dev and acceptance rows) of
  the request's customer (terminal) with `tx_time - 30 days <= t < tx_time`, ascending by
  `(tx_time, transaction_id)`; each entry's label is the highest label version observed at or
  before the request time (`observed_at <= tx_time`), else null. A window longer than
  `FRAUD_MAX_HISTORY` is refused (never truncated).
- forecast (F1–F3): `forecast_requests`. Every hour `origin - 336h .. origin - 1h`; an hour without
  a row (or with missing values) has those values null, never interpolated; the calendar is the
  target hour's.
- recommendation (R1–R3): `recommendation_requests`. One request per customer: the customer's first
  acceptance basket (smallest `(invoice time, invoice number)`, the invoice time being the earliest
  line of the invoice); `as_of` is that time, the history is the customer's own lines with
  `invoice_date < as_of` from the split files as they are (no further cleaning), ascending by
  `(invoice_date, invoice_no, row number)`, the most recent `RECO_MAX_HISTORY_LINES` when longer.
- vision (V1): `vision_request`. A deterministic PNG (IHDR 28x28, bit depth 8, colour type 0, one
  IDAT of filter-0 rows compressed with zlib level 9, IEND), standard base64.
- nlp (N1): `nlp_request`. The text as it is; a text that violates N1 is refused, never repaired.

Requests that carry history are built lazily (`LazyRequests`): every access builds fresh objects, so
a candidate that mutates its input cannot change what another model receives, and memory stays
proportional to one batch.

`latest_revealed[i]` is the position of the latest earlier request whose label or target appears in
request `i` (an observed fraud label, an observed demand), or -1. The evaluator never puts such a
pair into one `predict` call (`acceptance._batches`): a model has returned its output for a row
before it receives any request that carries that row's label.
"""

from __future__ import annotations

import base64
import math
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, overload

import numpy as np
import pandas as pd

from mlops_factory.evaluation.cases import AcceptanceDataError
from mlops_factory.interfaces.cases import (
    FORECAST_CALENDAR,
    FORECAST_HISTORY_HOURS,
    FORECAST_HORIZON_HOURS,
    FORECAST_WEATHER,
    FRAUD_HISTORY_DAYS,
    FRAUD_MAX_HISTORY,
    NLP_MAX_CHARS,
    RECO_MAX_HISTORY_LINES,
    VISION_MAX_PNG_BYTES,
    VISION_SIZE,
    canonical_time,
)

US_PER_HOUR = 3_600_000_000
US_PER_DAY = 24 * US_PER_HOUR
MAX_ID_CHARS = 64
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ----------------------------------------------------------------------------- common helpers


class LazyRequests(Sequence[dict[str, Any]]):
    """`n` requests built on access; every access returns freshly built objects."""

    def __init__(self, n: int, build: Callable[[int], dict[str, Any]]) -> None:
        self._n = n
        self._build = build

    def __len__(self) -> int:
        return self._n

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self._build(i) for i in range(*index.indices(self._n))]
        i = index + self._n if index < 0 else index
        if not 0 <= i < self._n:
            raise IndexError(index)
        return self._build(i)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for i in range(self._n):
            yield self._build(i)


def utc_micros(values: pd.Series, what: str) -> np.ndarray:
    """Aware times as int64 microseconds since the epoch (UTC), floored like `canonical_time`."""
    if not isinstance(values.dtype, pd.DatetimeTZDtype):
        raise AcceptanceDataError(f"{what} times are not time-zone aware")
    missing = int(values.isna().sum())
    if missing:
        raise AcceptanceDataError(f"{what} has {missing} missing times")
    ns = values.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    out: np.ndarray = ns // 1000
    return out


def time_text(us: int) -> str:
    """`canonical_time` of an instant given in microseconds since the epoch."""
    return canonical_time(_EPOCH + timedelta(microseconds=int(us)))


def day_text(us: int) -> str:
    """The UTC date (`YYYY-MM-DD`) of an instant given in microseconds since the epoch."""
    return (_EPOCH + timedelta(microseconds=int(us))).strftime("%Y-%m-%d")


def _ids(values: pd.Series, what: str) -> np.ndarray:
    if values.isna().any():
        raise AcceptanceDataError(f"{what} has {int(values.isna().sum())} missing values")
    arr: np.ndarray = np.asarray(values.astype(str).to_numpy(dtype=object), dtype=object)
    too_long = sum(1 for v in arr if not 1 <= len(v) <= MAX_ID_CHARS)
    if too_long:
        raise AcceptanceDataError(f"{too_long} {what} values are empty or longer than {MAX_ID_CHARS}")
    return arr


def _finite(values: pd.Series, what: str, *, minimum: float | None = None) -> np.ndarray:
    try:
        arr: np.ndarray = np.asarray(values.to_numpy(dtype=np.float64), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise AcceptanceDataError(f"{what} is not numeric") from exc
    bad = int((~np.isfinite(arr)).sum()) + (int((arr < minimum).sum()) if minimum is not None else 0)
    if bad:
        raise AcceptanceDataError(f"{bad} {what} values are missing, non-finite or below {minimum}")
    return arr


def _optional(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if pd.isna(value):
        return None
    out = float(value)
    if not math.isfinite(out):
        raise AcceptanceDataError("an observed value is not finite")
    return out


def _optional_int(value: Any, what: str) -> int | None:
    v = _optional(value)
    if v is None:
        return None
    if v != int(v):
        raise AcceptanceDataError(f"{what} has a non-integral value")
    return int(v)


def _positions(sorted_keys: np.ndarray) -> dict[str, np.ndarray]:
    """{key: ascending positions} of a key array (positions keep the array's order)."""
    frame = pd.DataFrame({"k": sorted_keys})
    return {str(k): np.asarray(v, dtype=np.int64) for k, v in frame.groupby("k", sort=False).indices.items()}


# ----------------------------------------------------------------------------- fraud (H1–H3)


@dataclass(frozen=True)
class FraudRequests:
    """Acceptance transactions in prediction-time order `(tx_time, transaction_id)`."""

    row_ids: tuple[str, ...]
    records: LazyRequests
    latest_revealed: np.ndarray
    customers: np.ndarray  # customer id per request (the CI cluster)
    days: np.ndarray  # UTC date per request (the daily review cap)
    amounts: np.ndarray
    prior_customer_transactions: np.ndarray  # the customer's visible transactions before tx_time


def fraud_requests(visible: pd.DataFrame, events: pd.DataFrame, targets: pd.DataFrame) -> FraudRequests:
    """`visible`: every transaction known to the trusted side (train, dev, acceptance rows) with
    `transaction_id, tx_time, customer_id, terminal_id, amount`; `events`: their label events
    (`transaction_id, label, observed_at, version`); `targets`: the acceptance rows to predict
    (`row_id, transaction_id`)."""
    tid_all = _ids(visible["transaction_id"], "transaction ids")
    if len(set(tid_all)) != len(tid_all):
        raise AcceptanceDataError("transaction ids are not unique across the split files")
    t_all = utc_micros(visible["tx_time"], "transactions")
    order = np.lexsort((tid_all, t_all))
    tid = tid_all[order]
    t_us = t_all[order]
    cust = _ids(visible["customer_id"], "customer ids")[order]
    term = _ids(visible["terminal_id"], "terminal ids")[order]
    amount = _finite(visible["amount"], "amount", minimum=0.0)[order]
    pos = {str(v): i for i, v in enumerate(tid)}
    texts = [time_text(v) for v in t_us]
    by_cust = _positions(cust)
    by_term = _positions(term)

    # label events: per transaction, versions descending (the latest observed version wins)
    ev_tid = _ids(events["transaction_id"], "label event transaction ids")
    ev_obs = utc_micros(events["observed_at"], "label events")
    ev_ver = _finite(events["version"], "label event version", minimum=1.0)
    ev_lab = _finite(events["label"], "label event label", minimum=0.0)
    if (ev_ver != np.round(ev_ver)).any() or not np.isin(ev_lab, (0.0, 1.0)).all():
        raise AcceptanceDataError("label events must have whole versions and 0/1 labels")
    per_tx: dict[int, list[tuple[int, int, int]]] = {}
    unknown = 0
    for t_id, obs, ver, lab in zip(ev_tid, ev_obs, ev_ver, ev_lab, strict=True):
        k = pos.get(str(t_id))
        if k is None:
            unknown += 1
            continue
        per_tx.setdefault(k, []).append((int(ver), int(obs), int(lab)))
    if unknown:
        raise AcceptanceDataError(f"{unknown} label events name transactions outside the split files")
    events_of: dict[int, tuple[tuple[int, int, int, str], ...]] = {}
    first_obs = np.full(len(tid), np.iinfo(np.int64).max, dtype=np.int64)
    for k, evs in per_tx.items():
        versions = [v for v, _o, _l in evs]
        if len(set(versions)) != len(versions):
            raise AcceptanceDataError("a transaction has two label events with the same version")
        ordered = sorted(evs, reverse=True)
        events_of[k] = tuple((v, o, lab, time_text(o)) for v, o, lab in ordered)
        first_obs[k] = min(o for _v, o, _l in evs)

    target_ids = _ids(targets["transaction_id"], "acceptance transaction ids")
    row_of = dict(zip(target_ids, _ids(targets["row_id"], "acceptance row ids"), strict=True))
    if len(row_of) != len(target_ids):
        raise AcceptanceDataError("acceptance transactions are not unique")
    missing = sum(1 for v in target_ids if str(v) not in pos)
    if missing:
        raise AcceptanceDataError(f"{missing} acceptance transactions are not among the visible rows")
    target_pos = np.sort(np.asarray([pos[str(v)] for v in target_ids], dtype=np.int64))
    record_of = np.full(len(tid), -1, dtype=np.int64)
    record_of[target_pos] = np.arange(len(target_pos))

    window = FRAUD_HISTORY_DAYS * US_PER_DAY
    n = len(target_pos)
    cust_win = np.zeros((n, 2), dtype=np.int64)
    term_win = np.zeros((n, 2), dtype=np.int64)
    prior = np.zeros(n, dtype=np.int64)
    latest = np.full(n, -1, dtype=np.int64)
    too_long = 0
    for r, k in enumerate(target_pos):
        at = int(t_us[k])
        seen: list[np.ndarray] = []
        for groups, key, win in ((by_cust, cust[k], cust_win), (by_term, term[k], term_win)):
            idx = groups[str(key)]
            times = t_us[idx]
            lo = int(np.searchsorted(times, at - window, side="left"))
            hi = int(np.searchsorted(times, at, side="left"))
            win[r] = (lo, hi)
            if hi - lo > FRAUD_MAX_HISTORY:
                too_long += 1
            seen.append(idx[lo:hi])
            if groups is by_cust:
                prior[r] = hi
        cand = np.concatenate(seen)
        mask = (record_of[cand] >= 0) & (first_obs[cand] <= at)
        if mask.any():
            latest[r] = int(record_of[cand][mask].max())
    if too_long:
        raise AcceptanceDataError(
            f"{too_long} requests would carry more than {FRAUD_MAX_HISTORY} history entries (never truncated)"
        )

    def label_as_of(k: int, at: int) -> tuple[int | None, str | None]:
        for _v, obs, lab, text in events_of.get(k, ()):
            if obs <= at:
                return lab, text
        return None, None

    def entries(idx: np.ndarray, at: int) -> list[dict[str, Any]]:
        out = []
        for j in idx:
            label, observed = label_as_of(int(j), at)
            out.append(
                {
                    "tx_time": texts[j],
                    "amount": float(amount[j]),
                    "label": label,
                    "label_observed_at": observed,
                }
            )
        return out

    def build(r: int) -> dict[str, Any]:
        k = int(target_pos[r])
        at = int(t_us[k])
        c_idx = by_cust[str(cust[k])][cust_win[r, 0] : cust_win[r, 1]]
        m_idx = by_term[str(term[k])][term_win[r, 0] : term_win[r, 1]]
        return {
            "tx_time": texts[k],
            "customer_id": str(cust[k]),
            "terminal_id": str(term[k]),
            "amount": float(amount[k]),
            "customer_history": entries(c_idx, at),
            "terminal_history": entries(m_idx, at),
        }

    return FraudRequests(
        row_ids=tuple(row_of[str(tid[k])] for k in target_pos),
        records=LazyRequests(n, build),
        latest_revealed=latest,
        customers=np.asarray([str(cust[k]) for k in target_pos], dtype=object),
        days=np.asarray([day_text(int(t_us[k])) for k in target_pos], dtype=object),
        amounts=amount[target_pos],
        prior_customer_transactions=prior,
    )


# ----------------------------------------------------------------------------- forecast (F1–F3)

_HISTORY_VALUES = ("cnt", *FORECAST_WEATHER)


@dataclass(frozen=True)
class ForecastRequests:
    """Acceptance hours with an observed target, ascending by origin."""

    row_ids: tuple[str, ...]
    records: LazyRequests
    latest_revealed: np.ndarray
    origins: tuple[str, ...]  # canonical origin per request (= the expected target_time)
    days: np.ndarray  # UTC date per request (the CI block)
    calendars: tuple[dict[str, int], ...]


def forecast_requests(observed: pd.DataFrame, targets: pd.DataFrame) -> ForecastRequests:
    """`observed`: every hourly row known to the trusted side (train, dev, acceptance files) with
    `ts` and the observed values; `targets`: the acceptance rows to predict (`row_id`, `ts`, the
    calendar columns)."""
    o_us = utc_micros(observed["ts"], "observed hours")
    if (o_us % US_PER_HOUR != 0).any() or len(np.unique(o_us)) != len(o_us):
        raise AcceptanceDataError("observed hours must be unique and on the hour")
    values: dict[int, tuple[float | int | None, ...]] = {}
    cols = {c: observed[c].to_numpy(dtype=object) for c in _HISTORY_VALUES}
    for i, ts in enumerate(o_us):
        cnt = _optional(cols["cnt"][i])
        if cnt is not None and cnt < 0:
            raise AcceptanceDataError("an observed demand is negative")
        values[int(ts)] = (
            cnt,
            _optional_int(cols["weathersit"][i], "weathersit"),
            _optional(cols["temp"][i]),
            _optional(cols["atemp"][i]),
            _optional(cols["hum"][i]),
            _optional(cols["windspeed"][i]),
        )
    t_us = utc_micros(targets["ts"], "acceptance hours")
    order = np.argsort(t_us, kind="stable")
    t_us = t_us[order]
    if (t_us % US_PER_HOUR != 0).any() or (np.diff(t_us) <= 0).any():
        raise AcceptanceDataError("acceptance origins must be unique and on the hour")
    row_ids = _ids(targets["row_id"], "acceptance row ids")[order]
    calendars: list[dict[str, int]] = []
    for c in FORECAST_CALENDAR:
        if targets[c].isna().any():
            raise AcceptanceDataError(f"{int(targets[c].isna().sum())} target hours have no calendar {c}")
    cal_cols = {c: targets[c].to_numpy(dtype=object)[order] for c in FORECAST_CALENDAR}
    for i, ts in enumerate(t_us):
        cal = {}
        for c in FORECAST_CALENDAR:
            v = _optional_int(cal_cols[c][i], f"calendar {c}")
            assert v is not None
            cal[c] = v
        if cal["hr"] != (int(ts) // US_PER_HOUR) % 24:
            raise AcceptanceDataError("a target hour's calendar hr differs from the hour of its origin")
        calendars.append(cal)
    lookback = FORECAST_HISTORY_HOURS * US_PER_HOUR
    n = len(t_us)
    latest = np.full(n, -1, dtype=np.int64)
    for r in range(1, n):
        if t_us[r - 1] >= t_us[r] - lookback:
            latest[r] = r - 1  # the previous origin's demand is in this request's history
    first = int(t_us[0]) - lookback if n else 0
    last = int(t_us[-1]) if n else 0
    hour_text = {h: time_text(h) for h in range(first, last + 1, US_PER_HOUR)}
    empty: tuple[float | int | None, ...] = (None,) * len(_HISTORY_VALUES)

    def build(r: int) -> dict[str, Any]:
        origin = int(t_us[r])
        history = []
        for back in range(FORECAST_HISTORY_HOURS, 0, -1):
            ts = origin - back * US_PER_HOUR
            v = values.get(ts, empty)
            history.append({"ts": hour_text[ts], **dict(zip(_HISTORY_VALUES, v, strict=True))})
        return {
            "origin": hour_text[origin],
            "horizon_hours": FORECAST_HORIZON_HOURS,
            "calendar": dict(calendars[r]),
            "history": history,
        }

    return ForecastRequests(
        row_ids=tuple(str(v) for v in row_ids),
        records=LazyRequests(n, build),
        latest_revealed=latest,
        origins=tuple(hour_text[int(ts)] for ts in t_us),
        days=np.asarray([day_text(int(ts)) for ts in t_us], dtype=object),
        calendars=tuple(calendars),
    )


# ----------------------------------------------------------------------------- recommendation (R1–R3)

# `Country` of a request is the Country of the customer's latest line before `as_of` (R4); the lines of
# the predicted basket are never read for it (review of U07: the basket's own Country is not known yet).
LINE_COLUMNS = (
    "row_id",
    "InvoiceNo",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
)
BASKET_COLUMNS = ("InvoiceNo", "InvoiceDate", "CustomerID")


@dataclass(frozen=True)
class RecommendationRequests:
    """One request per customer with an acceptance basket: its first basket, ascending by customer."""

    row_ids: tuple[str, ...]  # the invoice number of each customer's first acceptance basket
    records: LazyRequests
    customers: np.ndarray  # customer id per request (the CI cluster)
    known: np.ndarray  # True when the customer has lines in the train period
    train_items: frozenset[str]
    history_lines: np.ndarray  # lines in each request's history


def _row_numbers(values: pd.Series) -> np.ndarray:
    try:
        return np.asarray([int(str(v)) for v in values], dtype=np.int64)
    except ValueError as exc:
        raise AcceptanceDataError("line row ids must be row numbers") from exc


def first_baskets(baskets: pd.DataFrame) -> pd.DataFrame:
    """Per customer, the acceptance invoice with the smallest (invoice time, invoice number); the
    invoice time is its earliest line. Columns: customer, invoice, as_of_us."""
    inv = _ids(baskets["InvoiceNo"], "acceptance invoice numbers")
    cust = _ids(baskets["CustomerID"], "acceptance customer ids")
    when = utc_micros(baskets["InvoiceDate"], "acceptance lines")
    frame = pd.DataFrame({"invoice": inv, "customer": cust, "at": when})
    per = frame.groupby("invoice", sort=True).agg(
        customers=("customer", "nunique"),
        customer=("customer", "first"),
        at=("at", "min"),
    )
    several = int((per["customers"] != 1).sum())
    if several:
        raise AcceptanceDataError(f"{several} acceptance invoices name several customers")
    per = per.reset_index().sort_values(["customer", "at", "invoice"], kind="mergesort")
    first = per.groupby("customer", sort=True).head(1).reset_index(drop=True)
    return first.loc[:, ["customer", "invoice", "at"]].rename(columns={"at": "as_of_us"})


def recommendation_requests(
    train: pd.DataFrame, dev: pd.DataFrame, baskets: pd.DataFrame, *, k: int
) -> RecommendationRequests:
    """`train`/`dev`: the split files' lines (`LINE_COLUMNS`); `baskets`: the acceptance lines'
    `BASKET_COLUMNS` (never the items: they are the labels)."""
    train_customers = set(_ids(train["CustomerID"], "train customer ids")) if len(train) else set()
    train_items = frozenset(str(v) for v in train["StockCode"].astype(str)) if len(train) else frozenset()
    lines = pd.concat([train.loc[:, list(LINE_COLUMNS)], dev.loc[:, list(LINE_COLUMNS)]], ignore_index=True)
    l_cust = _ids(lines["CustomerID"], "line customer ids")
    l_inv = _ids(lines["InvoiceNo"], "line invoice numbers")
    l_code = _ids(lines["StockCode"], "line stock codes")
    l_at = utc_micros(lines["InvoiceDate"], "lines")
    l_row = _row_numbers(lines["row_id"])
    l_qty = _finite(lines["Quantity"], "quantity")
    if (l_qty != np.round(l_qty)).any():
        raise AcceptanceDataError("line quantities must be whole numbers")
    l_price = _finite(lines["UnitPrice"], "unit price")
    l_country = np.asarray([None if pd.isna(v) else str(v) for v in lines["Country"]], dtype=object)
    order = np.lexsort((l_row, l_inv, l_at, l_cust))
    l_cust, l_inv, l_code, l_at = l_cust[order], l_inv[order], l_code[order], l_at[order]
    l_qty, l_price, l_country = l_qty[order], l_price[order], l_country[order]
    texts = [time_text(v) for v in l_at]
    by_cust = _positions(l_cust)

    first = first_baskets(baskets)
    n = len(first)
    customers = first["customer"].to_numpy(dtype=object)
    as_of = first["as_of_us"].to_numpy(dtype=np.int64)
    windows = np.zeros((n, 2), dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    country: list[str | None] = []
    for r in range(n):
        idx = by_cust.get(str(customers[r]), empty)
        hi = int(np.searchsorted(l_at[idx], as_of[r], side="left"))
        windows[r] = (max(0, hi - RECO_MAX_HISTORY_LINES), hi)
        # R4: the Country of the latest line before as_of (the last history entry), else null
        country.append(l_country[idx[hi - 1]] if hi > 0 else None)
    if any(c is not None and not 1 <= len(c) <= MAX_ID_CHARS for c in country):
        raise AcceptanceDataError("a history line's country is empty or longer than 64 characters")
    as_of_text = [time_text(int(v)) for v in as_of]

    def build(r: int) -> dict[str, Any]:
        idx = by_cust.get(str(customers[r]), empty)[windows[r, 0] : windows[r, 1]]
        return {
            "customer_id": str(customers[r]),
            "country": country[r],
            "as_of": as_of_text[r],
            "k": k,
            "history": [
                {
                    "invoice_no": str(l_inv[j]),
                    "invoice_date": texts[j],
                    "stock_code": str(l_code[j]),
                    "quantity": int(l_qty[j]),
                    "unit_price": float(l_price[j]),
                }
                for j in idx
            ],
        }

    return RecommendationRequests(
        row_ids=tuple(str(v) for v in first["invoice"]),
        records=LazyRequests(n, build),
        customers=customers,
        known=np.asarray([str(c) in train_customers for c in customers], dtype=bool),
        train_items=train_items,
        history_lines=(windows[:, 1] - windows[:, 0]).astype(np.int64),
    )


# ----------------------------------------------------------------------------- vision (V1)


def _chunk(tag: bytes, data: bytes) -> bytes:
    body = tag + data
    return len(data).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")


def png_bytes(image: np.ndarray) -> bytes:
    """The evaluator's PNG of one 28x28 uint8 image: IHDR (bit depth 8, colour type 0), one IDAT
    of filter-0 scanlines compressed with zlib level 9, IEND. Raw pixel values (V2)."""
    arr = np.asarray(image)
    if arr.shape != (VISION_SIZE, VISION_SIZE) or arr.dtype != np.uint8:
        raise AcceptanceDataError(f"an acceptance image is not {VISION_SIZE}x{VISION_SIZE} uint8")
    raw = b"".join(b"\x00" + arr[r].tobytes() for r in range(VISION_SIZE))
    ihdr = VISION_SIZE.to_bytes(4, "big") * 2 + bytes([8, 0, 0, 0, 0])
    idat = zlib.compress(raw, 9)
    data = _PNG_SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    if len(data) > VISION_MAX_PNG_BYTES:
        raise AcceptanceDataError(
            f"an acceptance image encodes to more than {VISION_MAX_PNG_BYTES} PNG bytes"
        )
    return data


def vision_request(image: np.ndarray) -> dict[str, Any]:
    return {"image_png": base64.b64encode(png_bytes(image)).decode("ascii")}


# ----------------------------------------------------------------------------- nlp (N1)


def n1_problem(text: object) -> str | None:
    """Why a text violates N1 (no text is ever echoed), or None."""
    if not isinstance(text, str):
        return "not a string"
    if not 1 <= len(text) <= NLP_MAX_CHARS:
        return f"not 1..{NLP_MAX_CHARS} characters"
    if text.isspace():
        return "whitespace only"
    if "\x00" in text:
        return "contains NUL"
    if any("\ud800" <= ch <= "\udfff" for ch in text):
        return "contains a lone surrogate"
    return None


def nlp_request(text: object) -> dict[str, Any]:
    problem = n1_problem(text)
    if problem is not None:
        raise AcceptanceDataError(f"an acceptance text violates N1 ({problem})")
    assert isinstance(text, str)
    return {"text": text}
