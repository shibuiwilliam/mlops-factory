"""Fraud requests: the agent-side builder (rules H1–H3) and the strict parser (U02).

`interfaces/cases.py` fixes the request (`input_schema("fraud_demo")`): one transaction and the *as-of*
history of its customer and of its terminal. Two pieces live here:

- `Builder` (agent side, used for the dev parity check, batch inputs and tests): from the known
  transactions and label events (`features.History`), the request of one transaction lists *every*
  other transaction of its customer (terminal) with `t - 30 days <= tx_time < t`, ascending by
  `tx_time` (ties by transaction id, which is not sent), each with the latest label version observed
  at or before t and that version's observation time, else `label = label_observed_at = null`. A
  window with more than `FRAUD_MAX_HISTORY` entries cannot be sent and is an error (never
  truncated). The trusted side (G04) implements the same rules independently (U07 compares them).
- `parse_records` (the Predictor's validation): exact field sets, types, finite non-negative
  amounts, UTC times, bounded lists, and the history rules — an entry outside the window, a
  non-ascending history, a label without its observation time (or the reverse), a label observed
  after the request time (a leak) or before its own transaction are `InvalidInput`. Error texts name
  the record, field and entry number, never a value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.cases.fraud_demo import features as ft
from mlops_factory.interfaces.cases import (
    FRAUD_HISTORY_DAYS,
    FRAUD_MAX_HISTORY,
    MAX_BATCH,
    TimeFormatError,
    canonical_time,
    parse_time,
)
from mlops_factory.interfaces.predictor import InvalidInput

FIELDS: tuple[str, ...] = (
    "tx_time",
    "customer_id",
    "terminal_id",
    "amount",
    "customer_history",
    "terminal_history",
)
ENTRY_FIELDS: tuple[str, ...] = ("tx_time", "amount", "label", "label_observed_at")
SIDES: dict[str, str] = {"cust": "customer_history", "term": "terminal_history"}
MAX_ID_CHARS = 64
MAX_ENTRY_ERRORS = 5
WINDOW_US = FRAUD_HISTORY_DAYS * ft.US_PER_DAY
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_US = timedelta(microseconds=1)


class BuildError(ValueError):
    """A request cannot be built from the data (for example a history longer than the bound)."""


def us_to_text(us: int) -> str:
    return canonical_time(_EPOCH + timedelta(microseconds=int(us)))


def text_to_us(text: object) -> int:
    return (parse_time(text) - _EPOCH) // _US


# --------------------------------------------------------------------------- builder (H1–H3)


class Builder:
    """Requests of transactions of a known history (`features.History`), rules H1–H3."""

    def __init__(self, h: ft.History) -> None:
        self.h = h
        self._n = len(h)
        _, tie = np.unique(h.row_id.astype(str), return_inverse=True)
        self._amount = h.amount.tolist()
        self._text_of: dict[int, str] = {}
        # per group (customer / terminal): member positions ascending by (time, transaction id)
        self._groups: dict[str, tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray]] = {}
        for g, keys in (("cust", h.customer), ("term", h.terminal)):
            codes, uniques = pd.factorize(pd.Series(keys, dtype=object), sort=True)
            order = np.lexsort((tie, h.t_us, codes))
            bounds = np.searchsorted(codes[order], np.arange(len(uniques) + 1))
            code_of = {str(k): c for c, k in enumerate(uniques)}
            self._groups[g] = (code_of, order, h.t_us[order], bounds)

    def _text(self, us: int) -> str:
        s = self._text_of.get(us)
        if s is None:
            s = self._text_of[us] = us_to_text(us)
        return s

    def _entries(self, g: str, key: str, t: int) -> list[dict[str, Any]]:
        code_of, order, times, bounds = self._groups[g]
        c = code_of[key]
        first, last_pos = int(bounds[c]), int(bounds[c + 1])
        gt = times[first:last_pos]
        lo = first + int(np.searchsorted(gt, t - WINDOW_US, side="left"))
        hi = first + int(np.searchsorted(gt, t, side="left"))
        if hi - lo > FRAUD_MAX_HISTORY:
            raise BuildError(f"{SIDES[g]} has {hi - lo} entries in the window, more than {FRAUD_MAX_HISTORY}")
        p = order[lo:hi]
        obs = self.h.obs_us[p]
        visible = (obs <= t).sum(axis=1)
        last = np.maximum(visible - 1, 0)
        rows = np.arange(p.size)
        labels = np.where(visible > 0, self.h.label[p, last], -1).tolist()
        seen = np.where(visible > 0, obs[rows, last], ft.NO_OBS).tolist()
        tx_us = self.h.t_us[p].tolist()
        return [
            {
                "tx_time": self._text(u),
                "amount": self._amount[i],
                "label": None if lab < 0 else int(lab),
                "label_observed_at": None if lab < 0 else self._text(o),
            }
            for i, u, lab, o in zip(p.tolist(), tx_us, labels, seen, strict=True)
        ]

    def request(self, i: int) -> dict[str, Any]:
        """The request of transaction `i` (an index of the history)."""
        if not 0 <= i < self._n:
            raise IndexError(i)
        t = int(self.h.t_us[i])
        cust, term = str(self.h.customer[i]), str(self.h.terminal[i])
        return {
            "tx_time": self._text(t),
            "customer_id": cust,
            "terminal_id": term,
            "amount": self._amount[i],
            "customer_history": self._entries("cust", cust, t),
            "terminal_history": self._entries("term", term, t),
        }

    def requests(self, rows: Sequence[int] | np.ndarray) -> list[dict[str, Any]]:
        return [self.request(int(i)) for i in rows]


# --------------------------------------------------------------------------- parser


@dataclass(frozen=True)
class Parsed:
    t_us: int
    customer_id: str
    terminal_id: str
    amount: float
    sides: dict[str, ft.Entries]


def _is_int(value: object) -> bool:
    return isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_)


class _Times:
    """`parse_time` with a per-call cache (one history repeats many times across a batch)."""

    def __init__(self) -> None:
        self._cache: dict[str, int | None] = {}

    def us(self, value: object) -> int | None:
        if not isinstance(value, str):
            return None
        if value in self._cache:
            return self._cache[value]
        try:
            out: int | None = text_to_us(value)
        except TimeFormatError:
            out = None
        self._cache[value] = out
        return out


def _history(
    raw: object, t: int | None, field: str, index: int, times: _Times, errors: list[dict[str, Any]]
) -> ft.Entries | None:
    def err(text: str) -> None:
        errors.append({"index": index, "field": field, "error": text})

    if raw is None:
        err("missing value")
        return None
    if isinstance(raw, Mapping | str | bytes) or not isinstance(raw, Sequence):
        err("must be a list of history entries")
        return None
    if len(raw) > FRAUD_MAX_HISTORY:
        err(f"more than {FRAUD_MAX_HISTORY} entries")
        return None
    n = len(raw)
    t_us = np.zeros(n, dtype=np.int64)
    amount = np.zeros(n, dtype=np.float64)
    label = np.full(n, -1, dtype=np.int64)
    problems: list[str] = []
    bad_entries = 0
    prev: int | None = None
    for j, e in enumerate(raw):
        mine: list[str] = []
        if not isinstance(e, Mapping):
            mine.append("must be an object")
        else:
            if len(e) != len(ENTRY_FIELDS) or any(k not in e for k in ENTRY_FIELDS):
                names = {k if isinstance(k, str) else repr(k) for k in e}
                extra = sorted(names - set(ENTRY_FIELDS))
                if extra:
                    mine.append("unexpected field")
                if any(k not in e for k in ENTRY_FIELDS):
                    mine.append("missing field")
            et = times.us(e.get("tx_time"))
            if et is None:
                mine.append("tx_time must be a UTC time string YYYY-MM-DDTHH:MM:SS[.ffffff]Z")
            else:
                t_us[j] = et
                if t is not None and not (t - WINDOW_US <= et < t):
                    mine.append(
                        f"tx_time is not in the {FRAUD_HISTORY_DAYS} days before the request (rule H1)"
                    )
                if prev is not None and et < prev:
                    mine.append("entries are not ascending by tx_time (rule H3)")
                prev = et
            a = e.get("amount")
            if not ft.is_finite_number(a):
                mine.append("amount must be a finite number")
            elif float(a) < 0:  # type: ignore[arg-type]
                mine.append("amount must be >= 0")
            else:
                amount[j] = float(a)  # type: ignore[arg-type]
            lab, seen = e.get("label"), e.get("label_observed_at")
            if lab is not None and not (_is_int(lab) and int(lab) in (0, 1)):
                mine.append("label must be null, 0 or 1")
            seen_us = None if seen is None else times.us(seen)
            if seen is not None and seen_us is None:
                mine.append("label_observed_at must be null or a UTC time string")
            if (lab is None) != (seen is None):
                mine.append("label and label_observed_at must both be null or both be set (rule H2)")
            elif lab is not None and seen_us is not None:
                if t is not None and seen_us > t:
                    mine.append("label observed after the request tx_time (rule H2: a future label)")
                if et is not None and seen_us < et:
                    mine.append("label observed before its own transaction")
                if _is_int(lab) and int(lab) in (0, 1):
                    label[j] = int(lab)
        if mine:
            bad_entries += 1
            if len(problems) < MAX_ENTRY_ERRORS:
                problems.append(f"entry {j}: " + "; ".join(mine))
    if problems:
        more = bad_entries - len(problems)
        err(" | ".join(problems) + (f" | and {more} more invalid entries" if more > 0 else ""))
        return None
    return ft.Entries(t_us=t_us, cents=ft.cents(amount), label=label)


def parse_records(records: Sequence[Mapping[str, Any]], max_batch: int = MAX_BATCH) -> list[Parsed]:
    """Parsed requests, or `InvalidInput` listing every problem (record index, field, text)."""
    if isinstance(records, Mapping | str | bytes) or not isinstance(records, Sequence):
        raise InvalidInput([{"index": -1, "field": "*", "error": "records must be a list of objects"}])
    if len(records) > max_batch:
        raise InvalidInput([{"index": -1, "field": "*", "error": f"more than {max_batch} records"}])
    times = _Times()
    errors: list[dict[str, Any]] = []
    out: list[Parsed] = []
    for i, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            errors.append({"index": i, "field": "*", "error": "record must be an object"})
            continue
        before = len(errors)
        names = [k if isinstance(k, str) else repr(k) for k in rec]
        extra = sorted(set(names) - set(FIELDS))
        if extra:
            errors.append({"index": i, "field": ",".join(extra), "error": "unexpected field"})
        for name in FIELDS:
            if name not in rec:
                errors.append({"index": i, "field": name, "error": "missing field"})
        t = times.us(rec.get("tx_time")) if "tx_time" in rec else None
        if "tx_time" in rec and t is None:
            errors.append(
                {
                    "index": i,
                    "field": "tx_time",
                    "error": "must be a UTC time string YYYY-MM-DDTHH:MM:SS[.ffffff]Z",
                }
            )
        ids: dict[str, str] = {}
        for name in ("customer_id", "terminal_id"):
            if name in rec:
                v = rec[name]
                if v is None:
                    errors.append({"index": i, "field": name, "error": "missing value"})
                elif not isinstance(v, str) or not 1 <= len(v) <= MAX_ID_CHARS:
                    errors.append(
                        {
                            "index": i,
                            "field": name,
                            "error": f"must be a string of 1..{MAX_ID_CHARS} characters",
                        }
                    )
                else:
                    ids[name] = v
        amount = 0.0
        if "amount" in rec:
            a = rec["amount"]
            if a is None:
                errors.append({"index": i, "field": "amount", "error": "missing value"})
            elif not ft.is_finite_number(a):
                errors.append({"index": i, "field": "amount", "error": "must be a finite number"})
            elif float(a) < 0:
                errors.append({"index": i, "field": "amount", "error": "must be >= 0"})
            else:
                amount = float(a)
        sides: dict[str, ft.Entries] = {}
        for g, field in SIDES.items():
            if field in rec:
                got = _history(rec[field], t, field, i, times, errors)
                if got is not None:
                    sides[g] = got
        if len(errors) == before and t is not None:
            out.append(Parsed(t, ids["customer_id"], ids["terminal_id"], amount, sides))
    if errors:
        raise InvalidInput(errors)
    return out


def normalized(rec: Mapping[str, Any], parsed: Parsed) -> dict[str, Any]:
    """The validated record with canonical times, float amounts and int/null labels (a new object)."""
    out: dict[str, Any] = {
        "tx_time": us_to_text(parsed.t_us),
        "customer_id": parsed.customer_id,
        "terminal_id": parsed.terminal_id,
        "amount": parsed.amount,
    }
    for g, field in SIDES.items():
        entries = []
        for j, e in enumerate(rec[field]):
            lab = parsed.sides[g].label[j]
            entries.append(
                {
                    "tx_time": us_to_text(int(parsed.sides[g].t_us[j])),
                    "amount": float(e["amount"]),
                    "label": None if lab < 0 else int(lab),
                    "label_observed_at": None if lab < 0 else us_to_text(text_to_us(e["label_observed_at"])),
                }
            )
        out[field] = entries
    return out
