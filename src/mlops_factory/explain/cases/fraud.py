"""Explanation units of the fraud case (E02, ADR-0044): one transaction and its as-of histories.

Units (`fraud-request/1`, one fixed list, exact Shapley over 5 units = 32 coalitions):

| unit | replaced by |
|---|---|
| `amount` | the dev median of `amount` |
| `customer_history` | an empty list (no earlier transaction of the customer in the window) |
| `terminal_history` | an empty list |
| `history_labels` | every entry's `label` and `label_observed_at` null (not observed; never negative) |
| `time_of_day` | the dev median time of day (UTC), on the request's own date |

The request rules (`interfaces/cases.py`) hold for every replaced request:
- H1: an emptied history is trivially inside the window. Replacing the time of day shifts the request
  *and every history time and label observation time* by the same offset (within the same date), so
  every entry keeps its distance to the request time;
- H2: a label is set only together with its observation time, and only when that time is at or before
  the request time; replaced labels are null with a null observation time;
- H3: entries stay in ascending `tx_time` order.

Permutation importance moves a unit from another dev request (`transplant`): a history is moved with
its entries' distances to the request time preserved; the labels stay with the recipient's entries by
recency rank (the most recent entry keeps the most recent label state), and a moved label state is kept
only when its observation (entry time + the donor's observation delay) is at or before the request time.

Dev requests are built by the trusted builder (`evaluation.builders.fraud_requests`, G04) from the
digest-checked train/dev transactions and label events of the candidate's split; labels = `is_fraud`;
metric = the evaluation contract's primary metric (`average_precision`); CI = customer clusters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory import caseids
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation import builders as bd
from mlops_factory.evaluation.bootstrap import ClusterSampler, Sampler
from mlops_factory.evaluation.cases import AcceptanceDataError
from mlops_factory.explain import data as dd
from mlops_factory.explain.cases import common as cm
from mlops_factory.explain.contracts import UnitReference
from mlops_factory.explain.scoring import ExplanationError, field_score
from mlops_factory.explain.specs import CaseContext
from mlops_factory.explain.units import UnitError, full
from mlops_factory.interfaces.cases import FRAUD_HISTORY_DAYS, FRAUD_MAX_HISTORY
from mlops_factory.paths import FactoryPaths

CASE = caseids.active("fraud_demo")
UNIT_SET = "fraud-request/1"
SCORE_FIELD = "fraud_score"
THRESHOLD_FIELD = "threshold"
UNITS: tuple[str, ...] = ("amount", "customer_history", "terminal_history", "history_labels", "time_of_day")
HISTORIES: tuple[str, ...] = ("customer_history", "terminal_history")
FIELDS: tuple[str, ...] = ("tx_time", "customer_id", "terminal_id", "amount", *HISTORIES)
ENTRY_FIELDS: tuple[str, ...] = ("tx_time", "amount", "label", "label_observed_at")
TX_COLUMNS: tuple[str, ...] = ("transaction_id", "tx_time", "customer_id", "terminal_id", "amount")
EVENT_COLUMNS: tuple[str, ...] = ("transaction_id", "label", "observed_at", "version")
SPLIT = "data/splits/fraud_demo"
LabelState = tuple[int, int] | None
"""(label, observation delay in microseconds after the entry's own time), or None (not observed)."""


def _clock(us: int) -> str:
    s = us // 1_000_000
    return f"{s // 3600:02d}:{(s // 60) % 60:02d}:{s % 60:02d}"


def _shift(request: dict[str, Any], delta: int) -> dict[str, Any]:
    """The request and its whole as-of picture moved by `delta` microseconds (H1/H2 relations kept)."""
    if delta == 0:
        return request
    out = dict(request)
    out["tx_time"] = cm.time_text(cm.micros(request["tx_time"]) + delta)
    for h in HISTORIES:
        moved = []
        for e in request[h]:
            n = dict(e)
            n["tx_time"] = cm.time_text(cm.micros(e["tx_time"]) + delta)
            if e["label_observed_at"] is not None:
                n["label_observed_at"] = cm.time_text(cm.micros(e["label_observed_at"]) + delta)
            moved.append(n)
        out[h] = moved
    return out


def _states(entries: Sequence[Mapping[str, Any]]) -> list[LabelState]:
    """Label states, most recent entry first."""
    out: list[LabelState] = []
    for e in reversed(entries):
        if e["label"] is None or e["label_observed_at"] is None:
            out.append(None)
        else:
            delay = cm.micros(e["label_observed_at"]) - cm.micros(e["tx_time"])
            out.append((int(e["label"]), max(0, delay)))
    return out


def _with_states(
    entries: Sequence[Mapping[str, Any]], states: Sequence[LabelState], at: int
) -> list[dict[str, Any]]:
    """Entries (ascending) with the label states assigned by recency rank; a state whose observation
    would come after the request time `at` is dropped (H2)."""
    out = [dict(e) for e in entries]
    for rank, e in enumerate(reversed(out)):
        state = states[rank] if rank < len(states) else None
        e["label"], e["label_observed_at"] = None, None
        if state is not None:
            observed = cm.micros(e["tx_time"]) + state[1]
            if observed <= at:
                e["label"], e["label_observed_at"] = state[0], cm.time_text(observed)
    return out


@dataclass(frozen=True)
class FraudUnits:
    amount: float
    """Dev median of the transaction amount."""
    time_of_day_us: int
    """Dev median time of day (microseconds after UTC midnight, whole seconds)."""

    @property
    def name(self) -> str:
        return UNIT_SET

    def _check(self, request: Mapping[str, Any]) -> None:
        missing = [f for f in FIELDS if f not in request]
        if missing:
            raise UnitError(f"request lacks the unit fields {missing}")
        if not all(isinstance(request[h], list) for h in HISTORIES):
            raise UnitError("histories must be lists")

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        self._check(request)
        return UNITS

    def _delta(self, tx_time: str, time_of_day: int) -> int:
        t = cm.micros(tx_time)
        return t - t % cm.US_PER_DAY + time_of_day - t

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]:
        self._check(request)
        out = dict(request)
        if not present & 1:
            out["amount"] = self.amount
        for j, h in enumerate(HISTORIES, start=1):
            out[h] = [dict(e) for e in request[h]] if (present >> j) & 1 else []
        if not (present >> 3) & 1:
            for h in HISTORIES:
                for e in out[h]:
                    e["label"], e["label_observed_at"] = None, None
        if not (present >> 4) & 1:
            out = _shift(out, self._delta(request["tx_time"], self.time_of_day_us))
        return out

    def transplant(self, request: Mapping[str, Any], donor: Mapping[str, Any], unit: int) -> dict[str, Any]:
        self._check(request)
        self._check(donor)
        out = self.compose(request, full(len(UNITS)))
        name = UNITS[unit]
        at = cm.micros(request["tx_time"])
        if name == "amount":
            out["amount"] = float(donor["amount"])
        elif name in HISTORIES:
            delta = at - cm.micros(donor["tx_time"])
            moved = [{**e, "tx_time": cm.time_text(cm.micros(e["tx_time"]) + delta)} for e in donor[name]]
            out[name] = _with_states(moved, _states(request[name]), at)
        elif name == "history_labels":
            for h in HISTORIES:
                out[h] = _with_states(request[h], _states(donor[h]), at)
        else:  # time_of_day
            tod = cm.micros(donor["tx_time"]) % cm.US_PER_DAY
            out = _shift(out, self._delta(request["tx_time"], tod))
        return out

    def references(self) -> tuple[UnitReference, ...]:
        return (
            UnitReference(unit="amount", rule="dev median", value=self.amount),
            UnitReference(
                unit="customer_history",
                rule="emptied: no earlier transaction of the customer in the 30-day window (H1)",
                value=[],
            ),
            UnitReference(
                unit="terminal_history",
                rule="emptied: no earlier transaction of the terminal in the 30-day window (H1)",
                value=[],
            ),
            UnitReference(
                unit="history_labels",
                rule="every history label and label_observed_at null: not observed, never negative (H2)",
                value=None,
            ),
            UnitReference(
                unit="time_of_day",
                rule="dev median time of day (UTC) on the request's date; the request, its history times "
                "and label observation times are shifted by the same offset (H1, H2 kept)",
                value=_clock(self.time_of_day_us),
            ),
        )

    def definition(self) -> dict[str, Any]:
        return {
            "unit_set": UNIT_SET,
            "kind": "fraud_request_units",
            "units": list(UNITS),
            "references": [r.model_dump(mode="json") for r in self.references()],
            "history_days": FRAUD_HISTORY_DAYS,
            "transplant": "histories keep their distances to the request time; label states follow the "
            "recipient's entries by recency rank and are dropped when observed after the request time",
        }


# ----------------------------------------------------------------------------- the spec


def _entry(value: Any, name: str) -> dict[str, Any]:
    e = cm.record_fields(value, ENTRY_FIELDS, f"{name} entry")
    label = cm.strict_int(e["label"], f"{name}.label", nullable=True, values=(0, 1))
    observed = None if e["label_observed_at"] is None else cm.strict_time(e["label_observed_at"], name)
    return {
        "tx_time": cm.strict_time(e["tx_time"], f"{name}.tx_time"),
        "amount": cm.strict_float(e["amount"], f"{name}.amount", minimum=0.0),
        "label": label,
        "label_observed_at": observed,
    }


class FraudSpec:
    _score = staticmethod(field_score(SCORE_FIELD))

    @property
    def case(self) -> str:
        return CASE

    @property
    def score_field(self) -> str:
        return SCORE_FIELD

    def score(self, output: Mapping[str, Any]) -> float:
        return self._score(output)

    def threshold(self, output: Mapping[str, Any]) -> float | None:
        value = output.get(THRESHOLD_FIELD)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        return float(value)

    def context(self, paths: FactoryPaths, manifest: CandidateManifest) -> CaseContext:
        cm.require_case(manifest, CASE)
        contracts = dd.case_contracts(paths, manifest)
        cm.require_ci(contracts, "cluster_bootstrap", "customer_id")
        label = contracts.data.label.column
        train, _ = cm.read_frame(paths, manifest, f"{SPLIT}/train.parquet", TX_COLUMNS)
        dev, dev_digest = cm.read_frame(
            paths, manifest, f"{SPLIT}/dev.parquet", [dd.ROW_ID, *TX_COLUMNS, label]
        )
        events = pd.concat(
            [
                cm.read_frame(paths, manifest, f"{SPLIT}/{s}_label_events.parquet", EVENT_COLUMNS)[0]
                for s in ("train", "dev")
            ],
            ignore_index=True,
        )
        if dev.empty:
            raise ExplanationError("the dev split of fraud has no rows")
        visible = pd.concat([train.loc[:, list(TX_COLUMNS)], dev.loc[:, list(TX_COLUMNS)]], ignore_index=True)
        try:
            req = bd.fraud_requests(visible, events, dev.loc[:, [dd.ROW_ID, "transaction_id"]])
        except AcceptanceDataError as exc:
            raise ExplanationError(f"dev requests of fraud cannot be built: {exc}") from exc
        y = dd.binary_labels(
            dev.set_index(dd.ROW_ID).loc[list(req.row_ids), label],
            contracts.data.label.positive_value,
            "dev labels of fraud",
        )
        t_us = cm_micros_series(dev["tx_time"])
        tod = np.asarray(t_us % cm.US_PER_DAY // 1_000_000, dtype=np.int64)
        units = FraudUnits(
            amount=float(np.median(dev["amount"].to_numpy(dtype=np.float64))),
            time_of_day_us=int(np.median(tod)) * 1_000_000,
        )
        if not np.isfinite(units.amount):
            raise ExplanationError("dev amounts are not finite; no median reference")
        return CaseContext(
            contracts=contracts,
            dev_file=dev_digest,
            row_ids=req.row_ids,
            requests=req.records,
            y_true=y,
            units=units,
            metric=cm.primary_metric(contracts),
            metric_params={},
            clusters=np.asarray(req.customers, dtype=object),
        )

    def request(self, context: CaseContext, record: Mapping[str, Any]) -> dict[str, Any]:
        r = cm.record_fields(record, FIELDS)
        return {
            "tx_time": cm.strict_time(r["tx_time"], "tx_time"),
            "customer_id": cm.strict_str(r["customer_id"], "customer_id", max_chars=64),
            "terminal_id": cm.strict_str(r["terminal_id"], "terminal_id", max_chars=64),
            "amount": cm.strict_float(r["amount"], "amount", minimum=0.0),
            **{h: [_entry(e, h) for e in cm.strict_list(r[h], h, FRAUD_MAX_HISTORY)] for h in HISTORIES},
        }

    def label_counts(self, y_true: np.ndarray) -> tuple[int | None, int | None]:
        positives = int(np.sum(y_true == 1))
        return positives, int(len(y_true) - positives)

    def sampler(self, context: CaseContext, rows: np.ndarray) -> Sampler:
        assert context.clusters is not None
        return ClusterSampler(np.asarray(context.clusters, dtype=object)[np.asarray(rows, dtype=np.int64)])


def cm_micros_series(values: pd.Series) -> np.ndarray:
    """UTC microseconds of an aware time column (floored like `canonical_time`)."""
    try:
        return bd.utc_micros(values, "dev transactions")
    except AcceptanceDataError as exc:
        raise ExplanationError(str(exc)) from exc


SPEC = FraudSpec()
