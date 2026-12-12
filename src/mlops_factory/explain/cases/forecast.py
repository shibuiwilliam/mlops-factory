"""Explanation units of the forecast case (E02, ADR-0044): the history known at the origin and the
target hour's calendar.

Units (`forecast-request/1`, one fixed list, exact Shapley over 5 units = 32 coalitions); "offset" is
the number of hours an entry lies before the origin (1..336):

| unit | replaced by |
|---|---|
| `demand_last_24h` | `cnt` null for offsets 1..24 |
| `demand_week_before` | `cnt` null at offset 168 (the same hour one week before) |
| `demand_other_hours` | `cnt` null for every other offset (25..336 except 168) |
| `weather_history` | `weathersit`, `temp`, `atemp`, `hum`, `windspeed` null for every entry |
| `calendar` | an ordinary day of the same weekday (see below) |

The calendar reference: `holiday` 0, `workingday` 1 exactly on weekdays 1..5, `season` the dev mode;
`hr`, `mnth`, `weekday` and `yr` are kept.

Rules (`interfaces/cases.py`): F1 the entries and their times are never moved or added; F2 a removed
observation is null (the model's own missing-value behaviour is the reference, never an interpolation);
F3 the calendar stays the target hour's: the fields the origin fixes (`hr`, `mnth`, `weekday`, `yr`)
are never changed, and `workingday` is derived from `weekday` and `holiday` as the Predictor requires
(a calendar that contradicts the origin or itself is refused as an input violation).

Permutation importance (`transplant`) moves a unit's values from another dev request by offset (the
same hours before the origin); a moved calendar brings `season` and `holiday`, and `workingday` is
derived again for the recipient's weekday.

Fallback: a candidate may answer with its seasonal-naive rule when a lag it needs is missing (output
`fallback: true`). Removing `demand_last_24h` or `demand_week_before` can switch it to that rule, and the
all-replaced reference is always answered by it; the contributions then include the switch between the
model and the rule (an interaction), not only each unit's own effect. Local explanations say so
(`basis: fallback`, `reference_fallback`, `fallback_units`) and reports count it (`fallback`).

Dev requests: `evaluation.builders.forecast_requests` (G04) over the digest-checked train+dev hours of
the candidate's split, targets = the dev hours with an observed `cnt`; metric = the primary metric
(`mae`); CI = day blocks (`block_bootstrap`, `block: day`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory import caseids
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation import builders as bd
from mlops_factory.evaluation.bootstrap import MovingBlockSampler, Sampler
from mlops_factory.evaluation.cases import AcceptanceDataError
from mlops_factory.explain import data as dd
from mlops_factory.explain.cases import common as cm
from mlops_factory.explain.checks import fallback_detail
from mlops_factory.explain.contracts import UnitReference
from mlops_factory.explain.scoring import ExplanationError, field_score
from mlops_factory.explain.shapley import Game
from mlops_factory.explain.specs import CaseContext
from mlops_factory.explain.units import UnitError, full
from mlops_factory.interfaces.cases import (
    FORECAST_CALENDAR,
    FORECAST_HISTORY_HOURS,
    FORECAST_HORIZON_HOURS,
    FORECAST_WEATHER,
)
from mlops_factory.paths import FactoryPaths

CASE = caseids.active("forecast_demo")
UNIT_SET = "forecast-request/1"
SCORE_FIELD = "prediction"
UNITS: tuple[str, ...] = (
    "demand_last_24h",
    "demand_week_before",
    "demand_other_hours",
    "weather_history",
    "calendar",
)
LAST_DAY = range(1, 25)
WEEK_BEFORE = 168
FIELDS: tuple[str, ...] = ("origin", "horizon_hours", "calendar", "history")
ENTRY_FIELDS: tuple[str, ...] = ("ts", "cnt", *FORECAST_WEATHER)
OBSERVED: tuple[str, ...] = ("ts", "cnt", *FORECAST_WEATHER)
SPLIT = "data/splits/forecast_demo"


def _demand_unit(offset: int) -> int:
    if 1 <= offset <= 24:
        return 0
    if offset == WEEK_BEFORE:
        return 1
    return 2


def offsets(request: Mapping[str, Any]) -> list[int]:
    """Hours before the origin of every history entry (the builder's contiguous history is computed
    from its first and last entry; any other history entry by entry)."""
    history = request["history"]
    if not history:
        return []
    origin = cm.micros(request["origin"], "origin")
    first = (origin - cm.micros(history[0]["ts"], "history ts")) // cm.US_PER_HOUR
    last = (origin - cm.micros(history[-1]["ts"], "history ts")) // cm.US_PER_HOUR
    if first - last == len(history) - 1:
        return [int(first - j) for j in range(len(history))]
    return [int((origin - cm.micros(e["ts"], "history ts")) // cm.US_PER_HOUR) for e in history]


def ordinary(calendar: Mapping[str, Any], season: int, holiday: int = 0) -> dict[str, int]:
    """The calendar with `season`/`holiday` replaced and `workingday` derived (F3, the Predictor's rule)."""
    out = {c: int(calendar[c]) for c in FORECAST_CALENDAR}
    out["season"] = int(season)
    out["holiday"] = int(holiday)
    out["workingday"] = int(1 <= out["weekday"] <= 5 and out["holiday"] == 0)
    return out


@dataclass(frozen=True)
class ForecastUnits:
    season: int
    """Dev mode of `season` (ties: the smallest value)."""

    @property
    def name(self) -> str:
        return UNIT_SET

    def _check(self, request: Mapping[str, Any]) -> None:
        missing = [f for f in FIELDS if f not in request]
        if missing:
            raise UnitError(f"request lacks the unit fields {missing}")
        if not isinstance(request["history"], list) or not isinstance(request["calendar"], Mapping):
            raise UnitError("history must be a list and calendar an object")

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        self._check(request)
        return UNITS

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]:
        self._check(request)
        out = dict(request)
        keep = [bool((present >> i) & 1) for i in range(len(UNITS))]
        if not all(keep[:4]):
            history = []
            for e, off in zip(request["history"], offsets(request), strict=True):
                n = dict(e)
                if not keep[_demand_unit(off)]:
                    n["cnt"] = None
                if not keep[3]:
                    for w in FORECAST_WEATHER:
                        n[w] = None
                history.append(n)
            out["history"] = history
        else:
            out["history"] = [dict(e) for e in request["history"]]
        out["calendar"] = dict(request["calendar"]) if keep[4] else ordinary(request["calendar"], self.season)
        return out

    def transplant(self, request: Mapping[str, Any], donor: Mapping[str, Any], unit: int) -> dict[str, Any]:
        self._check(request)
        self._check(donor)
        out = self.compose(request, full(len(UNITS)))
        if UNITS[unit] == "calendar":
            cal = donor["calendar"]
            out["calendar"] = ordinary(request["calendar"], int(cal["season"]), int(cal["holiday"]))
            return out
        by_offset = dict(zip(offsets(donor), donor["history"], strict=True))
        for e, off in zip(out["history"], offsets(request), strict=True):
            d = by_offset.get(off)
            if unit == 3:
                for w in FORECAST_WEATHER:
                    e[w] = None if d is None else d[w]
            elif _demand_unit(off) == unit:
                e["cnt"] = None if d is None else d["cnt"]
        return out

    def references(self) -> tuple[UnitReference, ...]:
        null = "null: not observed (F2; the model's missing-value behaviour is the reference)"
        return (
            UnitReference(unit="demand_last_24h", rule=f"cnt {null}, offsets 1..24 h", value=None),
            UnitReference(unit="demand_week_before", rule=f"cnt {null}, offset 168 h", value=None),
            UnitReference(
                unit="demand_other_hours", rule=f"cnt {null}, offsets 25..336 h except 168 h", value=None
            ),
            UnitReference(unit="weather_history", rule=f"every weather field {null}", value=None),
            UnitReference(
                unit="calendar",
                rule="an ordinary day of the same weekday: holiday 0, workingday 1 exactly on weekdays 1..5, "
                "season the dev mode; hr, mnth, weekday and yr stay those of the origin (F3)",
                value={"season": self.season, "holiday": 0},
            ),
        )

    def definition(self) -> dict[str, Any]:
        return {
            "unit_set": UNIT_SET,
            "kind": "forecast_request_units",
            "units": list(UNITS),
            "references": [r.model_dump(mode="json") for r in self.references()],
            "history_hours": FORECAST_HISTORY_HOURS,
            "transplant": "values of the same offsets before the origin; a calendar brings season and "
            "holiday, workingday is derived for the recipient's weekday",
        }


def _entry(value: Any) -> dict[str, Any]:
    e = cm.record_fields(value, ENTRY_FIELDS, "history entry")
    out: dict[str, Any] = {"ts": cm.strict_time(e["ts"], "history.ts")}
    out["cnt"] = cm.strict_float(e["cnt"], "history.cnt", nullable=True, minimum=0.0)
    out["weathersit"] = cm.strict_int(e["weathersit"], "history.weathersit", nullable=True)
    for w in ("temp", "atemp", "hum", "windspeed"):
        out[w] = cm.strict_float(e[w], f"history.{w}", nullable=True)
    return out


FALLBACK = "seasonal_naive"


def fallback_of(output: Mapping[str, Any]) -> str:
    """`seasonal_naive` when the candidate answered with its fallback rule (`fallback: true`), else `none`."""
    value = output.get("fallback")
    if not isinstance(value, bool):
        raise ExplanationError("predictor output field 'fallback' is not a boolean")
    return FALLBACK if value else "none"


def local_detail(game: Game) -> dict[str, Any]:
    return {"explained": SCORE_FIELD, **fallback_detail(game, fallback_of, "fallback")}


class ForecastSpec:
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
        return None

    def context(self, paths: FactoryPaths, manifest: CandidateManifest) -> CaseContext:
        cm.require_case(manifest, CASE)
        contracts = dd.case_contracts(paths, manifest)
        cm.require_ci(contracts, "block_bootstrap", "day")
        label = contracts.data.label.column
        columns = [dd.ROW_ID, *OBSERVED, *FORECAST_CALENDAR, "target_missing"]
        train, _ = cm.read_frame(paths, manifest, f"{SPLIT}/train.parquet", columns)
        dev, dev_digest = cm.read_frame(paths, manifest, f"{SPLIT}/dev.parquet", columns)
        observed = pd.concat([train, dev], ignore_index=True).loc[:, list(OBSERVED)]
        targets = dev.loc[~dev["target_missing"].astype(bool), [dd.ROW_ID, "ts", *FORECAST_CALENDAR]]
        if targets.empty:
            raise ExplanationError("the dev split of forecast has no hour with an observed target")
        try:
            req = bd.forecast_requests(observed, targets)
        except AcceptanceDataError as exc:
            raise ExplanationError(f"dev requests of forecast cannot be built: {exc}") from exc
        y = dev.set_index(dd.ROW_ID).loc[list(req.row_ids), label].to_numpy(dtype=np.float64)
        if not np.isfinite(y).all():
            raise ExplanationError("a dev hour flagged as observed has no target")
        return CaseContext(
            contracts=contracts,
            dev_file=dev_digest,
            row_ids=req.row_ids,
            requests=req.records,
            y_true=y,
            units=ForecastUnits(season=cm.mode_int(targets["season"], "season")),
            metric=cm.primary_metric(contracts),
            metric_params={},
            blocks=np.asarray(req.days, dtype=object),
            local_detail=local_detail,
            fallback_of=fallback_of,
        )

    def request(self, context: CaseContext, record: Mapping[str, Any]) -> dict[str, Any]:
        r = cm.record_fields(record, FIELDS)
        cal = cm.record_fields(r["calendar"], FORECAST_CALENDAR, "calendar")
        return {
            "origin": cm.strict_time(r["origin"], "origin"),
            "horizon_hours": cm.strict_int(
                r["horizon_hours"], "horizon_hours", values=(FORECAST_HORIZON_HOURS,)
            ),
            "calendar": {c: cm.strict_int(cal[c], f"calendar.{c}") for c in FORECAST_CALENDAR},
            "history": [_entry(e) for e in cm.strict_list(r["history"], "history", FORECAST_HISTORY_HOURS)],
        }

    def label_counts(self, y_true: np.ndarray) -> tuple[int | None, int | None]:
        return None, None

    def sampler(self, context: CaseContext, rows: np.ndarray) -> Sampler:
        assert context.blocks is not None
        return MovingBlockSampler(np.asarray(context.blocks, dtype=object)[np.asarray(rows, dtype=np.int64)])


SPEC = ForecastSpec()
