"""anomaly scenarios (O03): equipment mix, sensor calibration offset, torque unit error.

- `anomaly-no-drift`: kind: control; transform of dev rows (simulated): dev rows as they are; expected:
  keep monitoring
- `anomaly-type-mix`: kind: synthesized; transform of dev rows (simulated): the L/M/H mix shifts towards H
  (resampled dev rows); expected: review (input drift)
- `anomaly-calibration-offset`: kind: injected; transform of dev rows (simulated): process temperature +
  `CALIBRATION_OFFSET_K`; expected: review (input drift, maintenance); its last window is checked again
  once the labels are due (the concept path on mature labels: still review)
- `anomaly-torque-unit-error`: kind: injected; transform of dev rows (simulated): torque reported in N*cm
  (x100); expected: quarantine (quality, not drift)
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import numpy as np
import pandas as pd

from mlops_factory.paths import FactoryPaths

from .frames import ROW_ID, Frame, concat
from .replay import Scenario
from .summaries import anomaly_frame
from .world import CaseWorld, Scorer, label_rule, timeless_scenario

CASE = "anomaly_demo"
CALIBRATION_OFFSET_K = 3.0
TORQUE_UNIT_FACTOR = 100.0  # N*m -> N*cm
TYPE_MIX = {"L": 0.1, "M": 0.2, "H": 0.7}
SPACING = timedelta(minutes=1)
WINDOWS = 2
CONCEPT_SHARE = 0.4
"""Share of the dev rows kept for the concept reference (out of sample for the model)."""


def _split(paths: FactoryPaths, name: str) -> pd.DataFrame:
    return pd.read_parquet(paths.data / "splits" / CASE / f"{name}.parquet")


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    from mlops_factory.cases.anomaly_demo import features as ft

    return [
        {c: (str(v) if c == ft.TYPE_COLUMN else float(v)) for c, v in row.items()}
        for row in frame.loc[:, list(ft.INPUT_COLUMNS)].to_dict(orient="records")
    ]


def _frame(rows: pd.DataFrame, scorer: Scorer, *, ids: bool) -> Frame:
    from mlops_factory.cases.anomaly_demo import features as ft

    records = _records(rows)
    outputs = scorer(records)
    inputs = anomaly_frame(records, ft.INPUT_COLUMNS)
    if ids:
        inputs.insert(0, ROW_ID, rows[ROW_ID].astype(str).to_numpy())
    out = pd.DataFrame(
        {
            "anomaly_score": [float(o["anomaly_score"]) for o in outputs],
            "review_recommended": [bool(o["review_recommended"]) for o in outputs],
        }
    )
    return Frame(
        inputs,
        out,
        rows[ft.TARGET].astype(np.int64).to_numpy(),
        out["anomaly_score"].to_numpy(dtype=float),
    )


def build(paths: FactoryPaths, candidate: str, *, seed: int = 31) -> CaseWorld:
    scorer = Scorer(paths, candidate)
    train, dev_all = _split(paths, "train"), _split(paths, "dev")
    pick = np.random.default_rng(seed).permutation(len(dev_all))
    k = round(CONCEPT_SHARE * len(dev_all))
    concept = _frame(dev_all.iloc[np.sort(pick[:k])].reset_index(drop=True), scorer, ids=True)
    dev = dev_all.iloc[np.sort(pick[k:])].reset_index(drop=True)
    reference = _frame(train, scorer, ids=True)
    dev_frame = _frame(dev, scorer, ids=True)
    rule = label_rule(paths, CASE)
    rows = 60

    def plain(pos: np.ndarray, _k: int) -> Frame:
        return dev_frame.take(pos)

    def shifted(column: str, *, add: float = 0.0, factor: float = 1.0) -> Callable[[np.ndarray, int], Frame]:
        def make(pos: np.ndarray, _k: int) -> Frame:
            rows_ = dev.iloc[pos].reset_index(drop=True).copy()
            rows_[column] = rows_[column] * factor + add
            return _frame(rows_, scorer, ids=False)

        return make

    # the mix is resampled from all dev rows: the calibration part alone holds too few type-H rows (the
    # labels of this scenario are never used, so the concept rows may appear in its windows)
    every = concat([concept, dev_frame])
    weights = every.inputs["Type"].map(TYPE_MIX).to_numpy(dtype=float)
    weights = weights / weights.sum()

    def type_mix(_pos: np.ndarray, k: int) -> Frame:
        rng = np.random.default_rng(seed + 1000 + k)
        pick = rng.choice(len(every), size=rows, replace=True, p=weights)
        return every.take(pick)

    specs: list[tuple[str, str, str, Callable[[np.ndarray, int], Frame], bool]] = [
        ("anomaly-no-drift", "control", "dev rows replayed unchanged", plain, False),
        (
            "anomaly-type-mix",
            "synthesized",
            "equipment mix shifts towards type H (dev rows resampled with other type weights)",
            type_mix,
            False,
        ),
        (
            "anomaly-calibration-offset",
            "injected",
            "process temperature sensor reads a constant offset too high",
            shifted("Process temperature [K]", add=CALIBRATION_OFFSET_K),
            True,
        ),
        (
            "anomaly-torque-unit-error",
            "injected",
            "torque is reported in N*cm instead of N*m",
            shifted("Torque [Nm]", factor=TORQUE_UNIT_FACTOR),
            False,
        ),
    ]
    scenarios: list[Scenario] = [
        timeless_scenario(
            scenario_id=sid,
            case=CASE,
            kind=kind,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            summary=summary,
            index=i,
            windows=WINDOWS,
            rows=rows,
            n_source=len(dev_frame),
            make=make,
            rule=rule,
            spacing=SPACING,
            seed=seed + 97 * i,
            labels_due=due,
        )
        for i, (sid, kind, summary, make, due) in enumerate(specs)
    ]
    return CaseWorld(
        CASE,
        candidate,
        reference,
        dev_frame,
        tuple(scenarios),
        rule,
        concept,
        f"dev rows held out from calibration and scenarios ({CONCEPT_SHARE:.0%}, fixed random subset)",
    )
