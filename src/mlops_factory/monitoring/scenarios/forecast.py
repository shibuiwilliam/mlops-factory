"""forecast scenarios (O03): daily seasonality vs a same-hour baseline (X21), sensor outage, level shift.

Rows are hourly origins of the dev period with the requests the case's own builder makes from the
split files (history of 336 hours, the target hour's calendar); the label is the demand of the target
hour, mature one hour later (F01's rule). The window times are the data's own times.

The fixture's demand depends on the hour of day only (no yearly season): X21 is exercised with the
daily and weekly season. A window of daytime hours of four weekdays compared with the global baseline
(all hours, all days) differs; compared with the mixture of the same weekday-hours of the seasonal
baseline (`season_column = hour_of_week`) it does not. Both reports
are stored; the seasonal one is the configured check (diagnosed and alerted). The concept reference of
O02 is not seasonal, so performance is not judged on a daytime-only window (its labels are not
followed): a daytime error level compared with an all-hours reference would be a seasonal artefact.

- `forecast-daily-season`: kind: synthesized (a filter of real dev hours); change (simulated):
  windows of daytime hours only (08:00-19:00);
  expected: keep monitoring (seasonal: no drift; global: drift, recorded)
- `forecast-weather-sensor-outage`: kind: injected; change (simulated): weather not observed from a time
  on; expected: quarantine (missing values: quality)
- `forecast-demand-level-shift`: kind: injected; change (simulated): demand x`LEVEL_FACTOR` from a time on
  (an event); expected: improvement case (confirmed on mature labels)
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import pandas as pd

from mlops_factory.feedback.rules import LabelRule
from mlops_factory.paths import FactoryPaths

from .diagnosis import LabelState
from .frames import ROW_ID, Frame
from .replay import Scenario, Step, rule_maturity
from .summaries import WEATHER, forecast_frame
from .world import CaseWorld, Scorer, label_rule

CASE = "forecast_demo"
LEVEL_FACTOR = 1.8
DAYTIME = range(8, 20)
SEASON_START = pd.Timestamp("2012-06-04 00:00", tz="UTC")  # a Monday in the dev period
OUTAGE_START = pd.Timestamp("2012-07-02 00:00", tz="UTC")
SHIFT_START = pd.Timestamp("2012-08-06 00:00", tz="UTC")
WINDOW_HOURS = 48
CONCEPT_END = pd.Timestamp("2012-06-01 00:00", tz="UTC")
"""Dev origins before this time form the concept reference (out of sample for the model)."""
DEV_POOL = 1000
"""Dev origins from `CONCEPT_END` on (a fixed random subset) the calibration windows are drawn from."""
WINDOWS = 2


def _split(paths: FactoryPaths, name: str) -> pd.DataFrame:
    return pd.read_parquet(paths.data / "splits" / CASE / f"{name}.parquet")


def _utc(ts: pd.Timestamp) -> datetime:
    out: datetime = ts.tz_convert("UTC").to_pydatetime()
    return out


class _Rows:
    def __init__(self, paths: FactoryPaths, scorer: Scorer) -> None:
        self.train, self.dev = _split(paths, "train"), _split(paths, "dev")
        self.scorer = scorer

    def frame(
        self, frames: Sequence[pd.DataFrame], targets: pd.DataFrame, *, ids: bool
    ) -> tuple[Frame, list[datetime]]:
        from mlops_factory.cases.forecast_demo import builder
        from mlops_factory.cases.forecast_demo import features as ft

        grid = builder.series(list(frames))
        times = pd.DatetimeIndex(targets[ft.TS])
        records = builder.build_requests(grid, times)
        outputs = self.scorer(records)
        inputs = forecast_frame(records)
        if ids:
            inputs.insert(0, ROW_ID, targets["row_id"].astype(str).to_numpy())
        out = pd.DataFrame(
            {
                "prediction": [float(o["prediction"]) for o in outputs],
                "fallback": [bool(o["fallback"]) for o in outputs],
            }
        )
        labels = targets[ft.TARGET].to_numpy(dtype=float)
        return Frame(inputs, out, labels, out["prediction"].to_numpy(dtype=float)), [_utc(t) for t in times]

    def origins(self, frame: pd.DataFrame) -> pd.DataFrame:
        from mlops_factory.cases.forecast_demo import features as ft

        return ft.origins(frame)


def _between(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    ts = frame["ts"]
    return frame.loc[(ts >= start) & (ts < end)].reset_index(drop=True)


def build(paths: FactoryPaths, candidate: str, *, seed: int = 61) -> CaseWorld:
    scorer = Scorer(paths, candidate)
    rows = _Rows(paths, scorer)
    reference, _ = rows.frame([rows.train], rows.origins(rows.train), ids=True)
    origins = rows.origins(rows.dev)
    early = origins["ts"] < CONCEPT_END
    concept, _ = rows.frame([rows.train, rows.dev], origins.loc[early].reset_index(drop=True), ids=True)
    dev_targets = origins.loc[~early].reset_index(drop=True)
    pool = np.sort(
        np.random.default_rng(seed).choice(
            len(dev_targets), size=min(DEV_POOL, len(dev_targets)), replace=False
        )
    )
    dev, _ = rows.frame([rows.train, rows.dev], dev_targets.iloc[pool].reset_index(drop=True), ids=True)
    rule = label_rule(paths, CASE)
    scenarios: list[Scenario] = []

    # X21: daytime-only windows of four days each (48 rows), compared with both baselines
    steps = []
    for k in range(WINDOWS):
        start = SEASON_START + pd.Timedelta(days=4 * k)
        end = start + pd.Timedelta(days=4)
        targets = _between(dev_targets, start, end)
        targets = targets.loc[targets["ts"].dt.hour.isin(list(DAYTIME))].reset_index(drop=True)
        frame, _times = rows.frame([rows.train, rows.dev], targets, ids=False)
        steps.append(
            Step(
                f"daytime-{k + 1}",
                frame,
                _utc(start),
                _utc(end),
                _utc(end),
                None,
                _not_followed(),
                compare_global=True,
            )
        )
    scenarios.append(
        Scenario(
            "forecast-daily-season",
            CASE,
            "synthesized",
            "windows of daytime hours: the daily season of demand",
            tuple(steps),
        )
    )

    # sensor outage: the weather of every hour from OUTAGE_START on is missing
    dev_out = rows.dev.copy()
    hit = dev_out["ts"] >= OUTAGE_START
    dev_out.loc[hit, list(WEATHER)] = np.nan
    scenarios.append(
        _consecutive(
            "forecast-weather-sensor-outage",
            "injected",
            "weather sensors stop reporting",
            rows,
            dev_out,
            OUTAGE_START + pd.Timedelta(hours=1),
            rule,
        )
    )

    # level shift: demand x LEVEL_FACTOR from SHIFT_START on (labels and the history it feeds)
    dev_shift = rows.dev.copy()
    hit = dev_shift["ts"] >= SHIFT_START
    for col in ("cnt", "casual", "registered"):
        if col in dev_shift.columns:
            dev_shift.loc[hit, col] = (dev_shift.loc[hit, col] * LEVEL_FACTOR).round()
    scenarios.append(
        _consecutive(
            "forecast-demand-level-shift",
            "injected",
            "an event raises the demand level",
            rows,
            dev_shift,
            SHIFT_START,
            rule,
        )
    )
    return CaseWorld(
        CASE,
        candidate,
        reference,
        dev,
        tuple(scenarios),
        rule,
        concept,
        f"dev origins before {CONCEPT_END.date()} (a held-out period; calibration uses later dev hours)",
    )


def _not_followed() -> LabelState:
    return LabelState("not_tracked")


def _consecutive(
    scenario_id: str,
    kind: str,
    summary: str,
    rows: _Rows,
    dev: pd.DataFrame,
    start: pd.Timestamp,
    rule: LabelRule,
) -> Scenario:
    """`WINDOWS` consecutive windows of `WINDOW_HOURS` from `start`, each checked one label delay after
    it closes (the labels are mature then)."""
    targets_all = rows.origins(dev)
    steps = []
    for k in range(WINDOWS):
        w_start = start + pd.Timedelta(hours=WINDOW_HOURS * k)
        w_end = w_start + pd.Timedelta(hours=WINDOW_HOURS)
        targets = _between(targets_all, w_start, w_end)
        frame, times = rows.frame([rows.train, dev], targets, ids=False)
        as_of = _utc(w_end) + rule.delay
        mature, state = rule_maturity(times, rule, as_of)
        steps.append(Step(f"window-{k + 1}", frame, _utc(w_start), _utc(w_end), as_of, mature, state))
    return Scenario(scenario_id, CASE, kind, summary, tuple(steps))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


__all__ = ["build"]
