"""X13 (L02-S3): a schema break and a drift, injected separately, are told apart by the operations loop.

A broken schema or unit (anomaly: torque in N*cm; nlp: half of the messages in Japanese) fails the
quality signal: every such window is quarantined and nothing else happens. A drift (anomaly: a process
temperature calibration offset; nlp: new scam vocabulary and longer messages) is a diagnosis for
people: confirmed over two windows, handed over once, then held while the incident is with people.
Neither starts training, issues an improvement case or requests a release operation, however many
windows follow (no retraining storm). Replays are simulated (O03 worlds on fixture data, a virtual
clock); assertions compare actions, reasons, verdicts, field keys and counts only (no text or value).
"""

from __future__ import annotations

import importlib
import shutil
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.operations import store
from mlops_factory.loops.operations.loop import OperationsLoop, OpsConfig
from mlops_factory.loops.operations.replay import observations
from mlops_factory.monitoring.drift.report import load_report
from mlops_factory.monitoring.scenarios.frames import Frame
from mlops_factory.monitoring.scenarios.replay import (
    Scenario,
    ScenarioRun,
    changes,
    factory_state,
    mark_replay_project,
)
from mlops_factory.paths import FactoryPaths

pytestmark = pytest.mark.timeout(900)
WINDOWS = 6
"""Windows per injected scenario: more than one confirmation, one cooldown and the hand-over."""


def _anomaly(tmp_path_factory: pytest.TempPathFactory, dest: Path) -> tuple[FactoryPaths, str]:
    from mlops_factory.testing.kits import approval as approval

    template = approval.shared_template(tmp_path_factory)
    root = dest / "proj"
    shutil.copytree(template.root, root, symlinks=True)
    with Ledger(FactoryPaths(root).control_db):
        pass  # migrate once before any writer
    return FactoryPaths(root), template.candidates[0]


def _nlp(tmp_path_factory: pytest.TempPathFactory, dest: Path) -> tuple[FactoryPaths, str]:
    from mlops_factory.testing import m3

    t = m3.copy_project(m3.shared_trained(tmp_path_factory, "nlp_demo"), dest)
    return t.paths, t.baseline


def _anomaly_scenarios(paths: FactoryPaths, world: Any, candidate: str) -> list[Scenario]:
    """Six-window versions of O03's torque unit error and calibration offset (the calibration offset is
    re-checked once its labels are due), built from dev rows with O03's public pieces."""
    from mlops_factory.cases.anomaly_demo import features as ft
    from mlops_factory.monitoring.scenarios.anomaly import CALIBRATION_OFFSET_K, TORQUE_UNIT_FACTOR
    from mlops_factory.monitoring.scenarios.summaries import anomaly_frame
    from mlops_factory.monitoring.scenarios.world import Scorer, timeless_scenario

    dev = pd.read_parquet(paths.data / "splits" / "anomaly_demo" / "dev.parquet")
    scorer = Scorer(paths, candidate)

    def shifted(column: str, *, add: float = 0.0, factor: float = 1.0) -> Callable[[np.ndarray, int], Frame]:
        def make(pos: np.ndarray, _k: int) -> Frame:
            rows = dev.iloc[pos].reset_index(drop=True).copy()
            rows[column] = rows[column] * factor + add
            records = [
                {c: (str(v) if c == ft.TYPE_COLUMN else float(v)) for c, v in row.items()}
                for row in rows.loc[:, list(ft.INPUT_COLUMNS)].to_dict(orient="records")
            ]
            outputs = scorer(records)
            out = pd.DataFrame(
                {
                    "anomaly_score": [float(o["anomaly_score"]) for o in outputs],
                    "review_recommended": [bool(o["review_recommended"]) for o in outputs],
                }
            )
            return Frame(
                anomaly_frame(records, ft.INPUT_COLUMNS),
                out,
                rows[ft.TARGET].astype(np.int64).to_numpy(),
                out["anomaly_score"].to_numpy(dtype=float),
            )

        return make

    specs = [
        ("x13-torque-unit-error", shifted("Torque [Nm]", factor=TORQUE_UNIT_FACTOR), False),
        ("x13-calibration-offset", shifted("Process temperature [K]", add=CALIBRATION_OFFSET_K), True),
    ]
    return [
        timeless_scenario(
            scenario_id=sid,
            case="anomaly_demo",
            kind="injected",
            summary=sid,
            index=8 + i,
            windows=WINDOWS,
            rows=60,
            n_source=len(dev),
            make=make,
            rule=world.rule,
            spacing=timedelta(minutes=1),
            seed=4242 + 97 * i,
            labels_due=due,
        )
        for i, (sid, make, due) in enumerate(specs)
    ]


CASES: dict[str, dict[str, Any]] = {
    "anomaly_demo": {
        "project": _anomaly,
        "quality": ("x13-torque-unit-error",),
        "drift": ("x13-calibration-offset",),
        "broken_field": "torque_nm",
    },
    "nlp_demo": {
        "project": _nlp,
        "quality": ("nlp-out-of-scope-language",),
        "drift": ("nlp-new-scam-vocabulary", "nlp-message-length"),
        "broken_field": "scope",
    },
}


def _view(paths: FactoryPaths, case: str, stream: str) -> store.OpsView:
    with Ledger(paths.control_db) as led:
        return store.fold(led, store.loop_id(case, stream))


@pytest.mark.parametrize("case", sorted(CASES))
def test_schema_break_is_quarantined_and_drift_is_diagnosed_without_a_storm(
    case: str, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    spec = CASES[case]
    paths, candidate = spec["project"](tmp_path_factory, tmp_path)
    mark_replay_project(paths, reason=f"private test copy of the {case} fixture project (X13)")
    before = factory_state(paths)
    world = importlib.import_module(f"mlops_factory.monitoring.scenarios.{case.removesuffix('_demo')}").build(
        paths, candidate
    )
    monitor = world.prepare(paths)
    scenarios = (
        _anomaly_scenarios(paths, world, candidate) if case == "anomaly_demo" else list(world.scenarios)
    )
    wanted = {*spec["quality"], *spec["drift"]}
    runs: dict[str, ScenarioRun] = {s.id: monitor.run(s) for s in scenarios if s.id in wanted}
    obs = [o for sid in sorted(runs) for o in observations(runs[sid])]
    stream = f"x13-{case}"
    out = OperationsLoop(paths.root, OpsConfig(case=case, stream=stream, simulated=True)).run(obs)
    assert (out["new"], out["refused"]) == (len(obs), 0)
    view = _view(paths, case, stream)
    seen = {o["report"]: o for o in view.processed.values()}
    actions = view.actions()

    # the schema break: a quality failure in every window, quarantined window by window, never drift
    quarantined = 0
    for sid in spec["quality"]:
        for step in runs[sid].steps:
            o, report = seen[step.report], load_report(monitor.paths, step.report)
            assert report.verdict == "quality_failure" and report.quality == "failed"
            assert spec["broken_field"] in {
                f.field for f in report.signal("quality").fields if f.verdict == "failed"
            }
            assert spec["broken_field"] not in {
                f.field for f in report.signal("input").fields if f.verdict == "drift"
            }
            assert o["diagnosis"]["rule"] == "quality-failure"
            assert (o["action"]["kind"], o["action"]["status"]) == ("quarantine", "taken")
            assert o["action"]["window"] == report.window.digest
            quarantined += 1
        quality = [
            next(d for d in seen[s.report]["decisions"] if d["signal"] == "quality")["action"]
            for s in runs[sid].steps
        ]
        assert quality[:2] == ["pending_confirmation", "raise"]  # confirmed as an incident, still no storm
    assert len(view.quarantined) == quarantined == sum(len(runs[s].steps) for s in spec["quality"])
    # the drift of the intact fields of a quarantined window is never evidence to act on (it never
    # counts towards a drift confirmation)
    in_quarantine = [
        d
        for sid in spec["quality"]
        for s in runs[sid].steps
        for d in seen[s.report]["decisions"]
        if d["signal"] in ("input", "prediction", "label_prior", "concept")
    ]
    assert not any(d["counts"] for d in in_quarantine)
    assert all(d["action"] == "quarantined_window" for d in in_quarantine if d["flagged"])
    if case == "nlp_demo":  # Japanese text also shifts the lengths and the unknown-token rate
        assert any(d["flagged"] for d in in_quarantine)

    # the drift: quality ok, a distribution drift, one hand-over to people for the incident, then held
    escalated: list[dict[str, Any]] = []
    for sid in spec["drift"]:
        for step in runs[sid].steps:
            o = seen[step.report]
            assert o["signals"]["quality"] == "ok" and o["action"]["kind"] != "quarantine"
            assert o["diagnosis"]["rule"] == "drift-for-review"
            assert o["action"]["kind"] == "escalate"
            if o["action"]["status"] == "taken":
                escalated.append(o)
            else:
                assert o["action"]["status"] == "held"
                assert o["action"]["reason"] in (
                    "pending_confirmation",
                    "suppressed_cooldown",
                    "suppressed_duplicate",
                    "open_incident",
                )
    first = runs[spec["drift"][0]].steps
    assert seen[first[0].report]["action"]["reason"] == "pending_confirmation"  # one window is never enough
    trail = [
        (
            s.step,
            seen[s.report]["action"]["status"],
            seen[s.report]["action"]["reason"],
            {d["signal"]: d["action"] for d in seen[s.report]["decisions"] if d["flagged"]},
        )
        for sid in spec["drift"]
        for s in runs[sid].steps
    ]
    assert [o["obs"] for o in escalated] == [seen[first[1].report]["obs"]], trail  # exactly one hand-over
    inc = view.incidents[escalated[0]["action"]["incident"]]
    assert inc.open and inc.family == "drift" and inc.action == "escalate"

    # a re-check of the last drift window once its labels are mature: the label signals are a new
    # decision of the same window (window + cohort), the window's own signals a duplicate (O02 change)
    last = first[-1]
    if last.step == "labels-mature":
        rec = seen[last.report]
        dec = {d["signal"]: d["action"] for d in rec["decisions"]}
        assert dec["input"] == "suppressed_duplicate" and dec["concept"] != "suppressed_duplicate"
        assert (
            last.alerts["input"] == "suppressed_duplicate"
            and last.alerts["concept"] != "suppressed_duplicate"
        )
        assert rec["labels"]["status"] == "mature"

    # no storm: nothing but quarantines, waits and one escalation; no case, review or rollback
    taken = [a for a in actions if a["status"] in ("taken", "pending")]
    assert {a["kind"] for a in taken} <= {"none", "quarantine", "escalate"}
    assert sum(a["kind"] == "escalate" for a in taken) == 1
    assert view.cases == [] and view.pending == {} and not view.effects
    diff = changes(before, factory_state(paths))
    assert diff == {"files": [], "tables": []}, diff  # no training, release, route or snapshot row

    # replaying the stream decides nothing again
    again = OperationsLoop(paths.root, OpsConfig(case=case, stream=stream, simulated=True)).run(obs)
    assert (again["new"], again["replayed"]) == (0, len(obs))
    assert _view(paths, case, stream).events == view.events
