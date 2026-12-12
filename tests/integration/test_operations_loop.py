"""L02: the operations loop on replayed events (docs/dev/adr/0055-operations-loop.md).

Each test takes a private copy of a trained fixture project (`testing.m3.shared_trained`, built once per
session and shared by the xdist workers; the G03 approval template for the release tests), sets up O03's
monitoring of the case in a replay workspace (train profiles, out-of-sample concept reference, O02's
calibration on dev windows; never the acceptance holdout), replays O03's scenarios on a virtual clock
and feeds the stored DriftReports, F01's cohorts and the release/route records to the operations loop.
The data are synthetic fixtures and every replayed result is simulated: these are structure checks,
never evidence about real drift or recovery. Assertions compare actions, reason codes, counts and
digests; no input, text or label value is printed.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mlops_factory.canonical import format_utc
from mlops_factory.contracts.base import Role
from mlops_factory.control.ledger import Ledger
from mlops_factory.interfaces.labeling import (
    ReviewQueueUnavailable,
    ReviewRequest,
    ReviewRequestRefused,
    ReviewRequestResult,
)
from mlops_factory.loops.operations import store
from mlops_factory.loops.operations.loop import OperationsLoop, OpsConfig, resolve
from mlops_factory.loops.operations.model import (
    CoverageSpec,
    DriftCheck,
    LabelCheck,
    ServiceCheck,
    dump_observations,
)
from mlops_factory.loops.operations.replay import observations
from mlops_factory.monitoring.drift.report import load_report
from mlops_factory.monitoring.scenarios.replay import (
    Monitor,
    Scenario,
    ScenarioRun,
    Step,
    changes,
    factory_state,
    mark_replay_project,
)
from mlops_factory.monitoring.scenarios.settings import settings
from mlops_factory.paths import FactoryPaths

pytestmark = pytest.mark.timeout(900)


# ----------------------------------------------------------------------------- projects and worlds


def trained_copy(tmp_path_factory: pytest.TempPathFactory, case: str, dest: Path) -> tuple[FactoryPaths, Any]:
    from mlops_factory.testing import m3

    t = m3.copy_project(m3.shared_trained(tmp_path_factory, case), dest)
    return t.paths, t


def world_of(paths: FactoryPaths, case: str, candidate: str) -> tuple[Monitor, Any]:
    world = importlib.import_module(f"mlops_factory.monitoring.scenarios.{case.removesuffix('_demo')}").build(
        paths, candidate
    )
    return world.prepare(paths), world


def run_all(monitor: Monitor, scenarios: Any) -> dict[str, ScenarioRun]:
    return {s.id: monitor.run(s) for s in scenarios}


def parse_time(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def loop_view(paths: FactoryPaths, case: str, stream: str) -> store.OpsView:
    with Ledger(paths.control_db) as led:
        return store.fold(led, store.loop_id(case, stream))


def by_report(view: store.OpsView) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for o in view.processed.values():
        if o.get("report"):
            out.setdefault(o["report"], []).append(o)
    return out


def request_rows(paths: FactoryPaths) -> list[tuple[str, str, str]]:
    with Ledger(paths.control_db) as led:
        rows = led.conn.execute(
            "SELECT request_id, case_id, state FROM requests ORDER BY request_id"
        ).fetchall()
    return [(r["request_id"], r["case_id"], r["state"]) for r in rows]


def ops_kinds(paths: FactoryPaths, lid: str) -> list[str]:
    with Ledger(paths.control_db) as led:
        rows = led.conn.execute(
            "SELECT kind FROM events WHERE entity='ops_loop' AND entity_id=? ORDER BY seq", (lid,)
        ).fetchall()
    return [r["kind"] for r in rows]


def ops_events(paths: FactoryPaths, lid: str) -> list[dict[str, Any]]:
    with Ledger(paths.control_db) as led:
        rows = led.conn.execute(
            "SELECT kind, actor, detail_json FROM events WHERE entity='ops_loop' AND entity_id=?"
            " ORDER BY seq",
            (lid,),
        ).fetchall()
    return [{"kind": r["kind"], "actor": r["actor"], "detail": json.loads(r["detail_json"])} for r in rows]


def l01_accepts(paths: FactoryPaths, request_id: str, case: str) -> bool:
    """The conditions L01's `ExperimentLoop._ensure_request` checks before it runs a request: a valid
    request id, a stored request of the same case in a state the experiment loop may start from."""
    from mlops_factory.evaluation.intake import valid_request_id

    with Ledger(paths.control_db) as led:
        state, _ = led.request_state(request_id)
        row = led.conn.execute("SELECT case_id FROM requests WHERE request_id=?", (request_id,)).fetchone()
    return (
        valid_request_id(request_id)
        and row["case_id"] == case
        and state in ("Contracted", "Exploring", "Rejected", "Inconclusive")
    )


def only_requests_added(before: dict[str, Any], paths: FactoryPaths, added: int) -> None:
    """Nothing but W01 requests (and replay workspaces) was written: no training, evaluation, release,
    route or snapshot rows, no file outside the replay workspaces."""
    diff = changes(before, factory_state(paths))
    assert diff["tables"] in ([], ["requests"]), diff
    assert factory_state(paths)["tables"].get("requests", 0) - before["tables"].get("requests", 0) == added
    assert diff["files"] == [], diff


@dataclass
class StandInQueue:
    """Satisfies `interfaces.labeling.ReviewQueue` (F02's queue stand-in): keeps the requests it got,
    answers idempotently per request key, never sees an input or a label."""

    requests: list[ReviewRequest] = field(default_factory=list)
    results: dict[str, tuple[ReviewRequest, ReviewRequestResult]] = field(default_factory=dict)
    clocks: list[datetime] = field(default_factory=list)
    closed: int = 0

    def opener(self, paths: FactoryPaths, clock: Callable[[], datetime]) -> StandInQueue:
        self.clocks.append(clock())
        return self

    def request(self, req: ReviewRequest) -> ReviewRequestResult:
        key = req.request_key or ""
        if key in self.results:
            prev, res = self.results[key]
            if prev != req:
                raise ReviewRequestRefused("same key, other content")
            return replace(res, replayed=True)
        self.requests.append(req)
        res = ReviewRequestResult(
            request_id=f"stand-in-{len(self.requests)}", enqueued=len(req.prediction_ids)
        )
        self.results[key] = (req, res)
        return res

    def open_items(self, case: str, kind: str | None = None) -> int:
        return sum(len(r.prediction_ids) for r in self.requests if r.case == case)

    def close(self) -> None:
        self.closed += 1


def unavailable(paths: FactoryPaths, clock: Callable[[], datetime]) -> Any:
    raise ReviewQueueUnavailable("review queue not available (stand-in for an uninstalled F02)")


# ----------------------------------------------------------------------------- L02-S1 forecast


def test_seasonal_demand_is_watched_not_retrained(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Daytime windows (the daily season, X21) are only watched: compared with the seasonal baseline
    nothing is flagged and nothing is raised; the global comparison is recorded and never diagnosed.
    The demand level shift is confirmed on mature labels over two windows and becomes exactly one
    improvement case in the form L01 accepts (a `Contracted` W01 request), without any training. The
    Evidently offline page of the case's report is rendered by O02's generator and labelled simulated."""
    from mlops_factory.loops.operations.offline import offline_report

    paths, t = trained_copy(tmp_path_factory, "forecast_demo", tmp_path)
    mark_replay_project(paths, reason="private test copy of the forecast fixture project (L02-S1)")
    before = factory_state(paths)
    monitor, world = world_of(paths, "forecast_demo", t.baseline)
    runs = run_all(monitor, world.scenarios)
    season, shift = runs["forecast-daily-season"], runs["forecast-demand-level-shift"]
    obs = [*observations(season, with_global=True), *observations(shift)]
    loop = OperationsLoop(paths.root, OpsConfig(case="forecast_demo", stream="l02-s1", simulated=True))
    out = loop.run(obs)
    assert (out["new"], out["replayed"], out["refused"]) == (len(obs), 0, 0)
    view = loop_view(paths, "forecast_demo", "l02-s1")
    seen = by_report(view)
    assert view.pinned is not None and view.pinned["config"] == monitor.config.content_digest()
    assert view.pinned["baseline"] == monitor.baseline.content_digest()

    # X21: the configured (seasonal) check flags nothing; the global one drifts but is only recorded
    for step in season.steps:
        (o,) = seen[step.report]
        assert o["diagnosis"]["rule"] == "nothing-flagged" and o["action"]["kind"] == "none"
        assert {d["action"] for d in o["decisions"]} == {"none"}
        assert step.global_report is not None
        plain = load_report(monitor.paths, step.global_report)
        assert plain.baseline_mode == "global" and plain.signal("prediction").verdict == "drift"
        (g,) = seen[step.global_report]
        assert g["action"] == {"kind": "none", "status": "taken", "reason": "recorded_only"}
        assert "decisions" not in g and "diagnosis" not in g

    # the level shift: concept drift on mature labels in both windows, confirmed by the second
    w1, w2 = (seen[s.report][0] for s in shift.steps)
    for o, step in zip((w1, w2), shift.steps, strict=True):
        report = load_report(monitor.paths, step.report)
        assert report.signal("concept").verdict == "drift" and report.labels is not None
        assert o["labels"]["status"] == "mature" and o["diagnosis"]["rule"] == "degradation-on-mature-labels"
    concept1 = next(d for d in w1["decisions"] if d["signal"] == "concept")
    concept2 = next(d for d in w2["decisions"] if d["signal"] == "concept")
    assert concept1["action"] == "pending_confirmation" and concept2["action"] == "raise"
    assert w1["action"]["kind"] == "improvement_case" and w1["action"]["status"] == "held"
    assert w1["action"]["reason"] == "pending_confirmation"
    assert w2["action"]["status"] == "pending" and w2["action"]["kind"] == "improvement_case"

    (case,) = view.cases
    rid = case["request_id"]
    assert out["improvement_cases"][0]["request_id"] == rid
    assert request_rows(paths) == [(rid, "forecast_demo", "Contracted")] and l01_accepts(
        paths, rid, "forecast_demo"
    )
    assert case["report"] == shift.steps[1].report and case["store"] == shift.replay
    assert case["confirmed_by"] == [shift.steps[0].report]
    assert (
        case["label_status"] == "mature"
        and case["mature_labels"] >= settings("forecast_demo").min_mature_labels
    )
    report2 = load_report(monitor.paths, case["report"])
    assert report2.labels is not None and case["labels"] == report2.labels.digest
    assert case["mature_labels"] == report2.labels.mature
    margin = settings("forecast_demo").max_degradation
    assert margin is not None and case["threshold"] == -margin
    assert case["metric_delta"] is not None and case["metric_delta"] < -margin
    assert case["simulated"] is True and case["starts_training"] is False and case["requires_human"] is True
    assert case["l01"] == {
        "request_state": "Contracted",
        "command": f"factory experiment run forecast_demo --request {rid}",
    }
    assert parse_time(case["issued_at"]) == shift.steps[1].as_of  # issued at the confirming check
    inc = view.incidents[case["incident"]]
    assert (inc.signal, inc.family, inc.open, inc.action) == (
        "concept",
        "performance",
        True,
        "improvement_case",
    )
    # no quarantine, no review, no rollback, no escalation; drift alone (the season) did nothing
    kinds = {(a["kind"], a["status"]) for a in view.actions()}
    assert kinds <= {("none", "taken"), ("improvement_case", "held"), ("improvement_case", "pending")}
    only_requests_added(before, paths, 1)
    assert not (paths.factory / "monitoring" / "drift").exists() and not (paths.reports / "drift").exists()

    # the Evidently offline page of the case's report (O02's renderer), in the replay workspace
    step2 = next(s for s in world.scenarios if s.id == "forecast-demand-level-shift").steps[1]
    page = offline_report(
        paths.root,
        "forecast_demo",
        "l02-s1",
        report=case["report"],
        reference=world.reference.inputs,
        current=step2.frame.inputs,
    )
    path = paths.root / page["path"]
    assert path.is_relative_to(paths.root / shift.replay) and page["simulated"] is True
    body = path.read_text(encoding="utf-8")
    assert "SIMULATED replay" in body and case["report"] in body
    assert loop_view(paths, "forecast_demo", "l02-s1").reports[0]["digest"] == page["digest"]
    assert not (paths.reports / "drift").exists()  # never the live report directory


# ----------------------------------------------------------------------------- L02-S2 fraud


def test_fraud_pattern_change_waits_for_mature_labels(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """fraud-gen/1.1.0 (O03's new pattern, predicted in the serving app and labelled through F01's
    ledger) shows input drift at once; the loop computes the windows' label state itself from F01's
    cohorts: while they are immature it only waits (X22, no case, no review); on the mature cohorts
    the degradation is confirmed (the drift was raised on the daily windows) and one improvement case
    goes to L01. Volume growth (another stream) waits too and, without a degradation, is handed to
    people for review once; it never becomes a case. Replaying the stream changes nothing."""
    from mlops_factory.monitoring.scenarios import fraud

    paths, t = trained_copy(tmp_path_factory, "fraud_demo", tmp_path)
    mark_replay_project(paths, reason="private test copy of the fraud fixture project (L02-S2)")
    before = factory_state(paths)
    monitor, world = world_of(paths, "fraud_demo", t.baseline)
    pattern = monitor.run(fraud.new_pattern(paths, t.baseline))
    growth = monitor.run(next(s for s in world.scenarios if s.id == "fraud-volume-growth"))
    coverage = CoverageSpec(
        min_coverage=fraud.COVERAGE_MIN, min_labels=fraud.COVERAGE_LABELS, provenance="replay_value"
    )
    p_obs = observations(pattern, labels="f01", coverage=coverage)
    cfg = OpsConfig(case="fraud_demo", stream="l02-s2-pattern", simulated=True)
    out = OperationsLoop(paths.root, cfg).run(p_obs)
    assert (out["new"], out["refused"]) == (3, 0)
    view = loop_view(paths, "fraud_demo", "l02-s2-pattern")
    seen = by_report(view)
    day37, day38, mature = (seen[s.report][0] for s in pattern.steps)
    for o, step in zip((day37, day38), pattern.steps[:2], strict=True):
        # X22: the label state the loop read from F01's cohorts agrees with the replay's own
        assert o["labels"]["source"] == "f01_cohorts" and o["labels"]["status"] == "immature"
        assert step.decision.labels.status == "immature" and o["labels"]["mature"] == 0
        assert o["labels"]["policy"]["provenance"] == "replay_value"
        assert o["signals"]["input"] == "drift" and o["signals"]["concept"] == "inconclusive"
        assert o["diagnosis"]["rule"] == "drift-awaiting-labels"
        assert o["action"] == {"kind": "wait_for_labels", "status": "taken", "reason": o["action"]["reason"]}
    inputs = [next(d for d in o["decisions"] if d["signal"] == "input")["action"] for o in (day37, day38)]
    assert inputs == ["pending_confirmation", "raise"]  # confirmed, but only waited on
    assert mature["labels"]["status"] == "mature" == pattern.steps[2].decision.labels.status
    assert mature["labels"]["mature"] == pattern.steps[2].decision.labels.mature >= fraud.COVERAGE_LABELS
    assert mature["signals"]["concept"] == "drift"
    concept = next(d for d in mature["decisions"] if d["signal"] == "concept")
    assert concept["action"] == "raise" and concept["corroborated_by"] == [day38["window"]]
    assert view.waits == 2
    (case,) = view.cases
    rid = case["request_id"]
    assert case["report"] == pattern.steps[2].report and case["confirmed_by"] == [pattern.steps[1].report]
    assert case["label_status"] == "mature" and "input" in case["drift_signals"]
    judged = load_report(monitor.paths, case["report"])
    assert set(case["drift_signals"]) == {
        k
        for k in ("input", "prediction", "label_prior")
        if judged.signal(k).verdict == "drift"  # type: ignore[arg-type]
    }
    assert request_rows(paths) == [(rid, "fraud_demo", "Contracted")] and l01_accepts(
        paths, rid, "fraud_demo"
    )
    issued = [a for a in view.actions() if a["kind"] == "improvement_case"]
    assert [a["obs"] for a in issued] == [mature["obs"]]  # nothing before the cohorts matured
    assert not [a for a in view.actions() if a["kind"] in ("request_review", "escalate", "rollback")]

    # replaying the stream (a new loop object, the same observations) decides nothing again
    events = ops_kinds(paths, cfg_lid := store.loop_id("fraud_demo", "l02-s2-pattern"))
    again = OperationsLoop(paths.root, cfg).run(p_obs)
    assert (again["new"], again["replayed"]) == (0, 3) and ops_kinds(paths, cfg_lid) == events

    # volume growth: labels of frame windows (declared by the replay rule): wait, wait, then review once
    g_out = OperationsLoop(
        paths.root, OpsConfig(case="fraud_demo", stream="l02-s2-growth", simulated=True)
    ).run(observations(growth))
    assert g_out["new"] == 3 and g_out["improvement_cases"] == []
    gview = loop_view(paths, "fraud_demo", "l02-s2-growth")
    g37, g38, gm = (by_report(gview)[s.report][0] for s in growth.steps)
    assert [g37["action"]["kind"], g38["action"]["kind"]] == ["wait_for_labels", "wait_for_labels"]
    assert gm["labels"]["status"] == "mature" and gm["signals"]["concept"] != "drift"
    assert gm["diagnosis"]["rule"] == "drift-for-review"
    assert (gm["action"]["kind"], gm["action"]["status"]) == ("escalate", "taken")
    assert len(gview.escalations) == 1 and gview.cases == []

    # label shortage on the drift check itself: the day-38 window (concept inconclusive) re-checked once
    # its labels are due, under a coverage the cohorts cannot meet -> its unlabelled predictions go to
    # the review queue (random audit) on the replay's clock, instead of waiting for labels that do not come
    strict = CoverageSpec(min_coverage=1.0, min_labels=10_000, provenance="test_value")
    days = observations(pattern, labels="f01", coverage=strict)[:2]
    late = days[1].model_copy(update={"at": pattern.steps[2].as_of})
    queue = StandInQueue()
    s_out = OperationsLoop(
        paths.root,
        OpsConfig(case="fraud_demo", stream="l02-s2-shortage", simulated=True),
        review_queue=queue.opener,
    ).run([*days, late])
    sview = loop_view(paths, "fraud_demo", "l02-s2-shortage")
    first38, short = by_report(sview)[pattern.steps[1].report]
    assert first38["action"]["kind"] == "wait_for_labels"
    assert (
        short["labels"]["status"] == "insufficient_coverage" and short["signals"]["concept"] == "inconclusive"
    )
    assert short["diagnosis"]["rule"] == "label-shortage" and short["action"]["kind"] == "request_review"
    assert {d["action"] for d in short["decisions"]} == {"suppressed_duplicate"}  # same window, same cohort
    assert s_out["improvement_cases"] == [] and sview.cases == []
    (req,) = queue.requests
    assert (req.kind, req.reason, req.case) == ("random_audit", "label_shortage", "fraud_demo")
    assert len(req.prediction_ids) == short["labels"]["shortage"] > 0
    assert queue.clocks == [pattern.steps[2].as_of]  # the queue judges retention on the replay's clock
    from mlops_factory.feedback.ledger import FeedbackLedger

    span = load_report(monitor.paths, pattern.steps[1].report).window
    assert span.start is not None and span.end is not None
    with FeedbackLedger.open(paths, clock=lambda: late.at) as ledger:
        threads = ledger.threads("fraud_demo", late.at)
        for pid in req.prediction_ids:  # predictions of the window whose label never arrived
            ref = ledger.prediction(pid)
            assert ref is not None and ref.candidate == t.baseline and pid not in threads
            assert span.start <= ref.event_at < span.end
    only_requests_added(before, paths, 1)


# ----------------------------------------------------------------------------- L02-S4 release world


def _predict(client: Any, records: list[dict[str, Any]]) -> list[int]:
    from mlops_factory.testing.kits.release import CASE

    return [client.post(f"/v1/{CASE}/predict", json={"records": [r]}).status_code for r in records]


def _blue_predictions(paths: FactoryPaths, release_id: str, at: datetime) -> list[Any]:
    from mlops_factory.feedback.predictions import BatchOutputs, case_predictions

    with Ledger(paths.control_db) as led:
        preds = list(case_predictions(led.conn, BatchOutputs(paths), "anomaly_demo", at))
    return sorted((p for p in preds if p.release_id == release_id), key=lambda p: p.prediction_id)


def _without_rollback(autonomy: Path) -> None:
    """A temporary copy's autonomy contract in which rollback is not pre-authorised (and not granted)."""
    import yaml

    doc = yaml.safe_load(autonomy.read_text(encoding="utf-8"))
    doc["pre_authorized"] = [op for op in doc["pre_authorized"] if op != "rollback"]
    for g in doc["standing_grants"]:
        if g["actor_role"] == "agent":
            assert "rollback" not in g["operations"]
    autonomy.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _labels(
    paths: FactoryPaths, preds: list[Any], truth: dict[str, int], at: datetime, tag: str, *, labelled: int
) -> None:
    """F01 label versions for `preds` (observed a day after each prediction): the first `labelled` get
    their dev label, the others are declared never to arrive. Labels stay in the test."""
    from mlops_factory.feedback.ledger import FeedbackLedger
    from mlops_factory.feedback.models import REPLAY_ACTOR, FeedbackSubmission

    with FeedbackLedger.open(paths, clock=lambda: at) as ledger:
        for k, p in enumerate(preds):
            ledger.append(
                FeedbackSubmission(
                    feedback_id=f"l02-s4-{tag}-{k}",
                    prediction_id=p.prediction_id,
                    label=truth[p.input_digest] if k < labelled else None,
                    unobserved_reason=None if k < labelled else "never_arrives",
                    source="original",
                    observed_at=p.event_at + timedelta(days=1),
                ),
                REPLAY_ACTOR,
                channel="replay",
                now=at,
            )


class Crash(Exception):
    """Stands for the process dying at a crash point (the in-process release world cannot cross a
    process boundary)."""


def test_label_shortage_goes_to_review_and_known_failures_roll_back(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the release world (real router, Blue/Green workers, prediction and route records), live loops
    at real times: Green fails after its deploy -> a known failure. The loop's identity is its own
    registered actor (G03 token, role agent): without the token the policy cannot authenticate it and
    the failure goes to people; another stream holds the same failure while it is with people; only an
    authenticated person resolves it (no token, agent, the loop's own token, a Claude session: refused).
    A rollback decided before a crash is asked of the policy again at the restart (refused once the
    contract no longer pre-authorises it) and cancelled when a person resolved the incident meanwhile.
    With the case's contract the pre-authorised rollback restores Blue through the release controller;
    a failure of the restored release has no pre-authorised remedy; a check naming an older deploy of a
    release deployed again is refused. Live loops refuse future times and declared label states.
    Label shortage, replayed on a virtual clock 3 days later (simulated streams): 3 of 30 labels arrived
    -> one random-audit review request through the ReviewQueue interface (stand-in, and F02's real
    queue), an unavailable queue is never a success, and a shortage whose missing labels were declared
    unobservable goes to people. Replays change nothing."""
    import httpx

    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.control.crash import crash_point
    from mlops_factory.interfaces.labeling import open_review_queue
    from mlops_factory.loops.operations import loop as loop_mod
    from mlops_factory.loops.operations.loop import ResolveRefused
    from mlops_factory.loops.operations.model import DeclaredLabels
    from mlops_factory.release.controller import ACTOR_DEPLOY, ACTOR_ROLLBACK
    from mlops_factory.release.store import ReleaseStore
    from mlops_factory.runtime import releases
    from mlops_factory.runtime.router import read_route
    from mlops_factory.serving.records import RecordDigester
    from mlops_factory.testing.kits.approval import shared_template
    from mlops_factory.testing.kits.release import CASE, release_world

    monkeypatch.delenv("CLAUDECODE", raising=False)
    monkeypatch.delenv("FACTORY_CLAUDE_CHILD", raising=False)
    w = release_world(shared_template(tmp_path_factory), tmp_path)
    try:
        paths = w.paths
        mark_replay_project(
            paths, reason="private test copy (L02-S4): the label replay writes review requests"
        )
        ops_token = register_actor(paths, "ops-loop", Role.agent)  # the loop's own principal (G03 registry)
        person, agent = w.approval.tokens["operator"], w.approval.tokens["claude"]
        blue_c, green_c, _ = w.candidates
        blue_rel, green_rel = releases.release_id_for(blue_c), releases.release_id_for(green_c)
        w.establish_blue(blue_c)
        assert w.router is not None
        client = httpx.Client(base_url=w.router.url, trust_env=False, timeout=30.0)
        t0 = datetime.now(UTC) - timedelta(seconds=1)
        labelled = w.labelled(40)
        assert _predict(client, [r for r, _ in labelled[:30]]) == [200] * 30
        t1 = datetime.now(UTC)
        assert _predict(client, [r for r, _ in labelled[30:]]) == [200] * 10
        t2 = datetime.now(UTC) + timedelta(seconds=1)
        res = w.controller().deploy(green_c, w.approve(green_c), shadow_records=w.records(8, offset=40))
        assert res.state == "completed", res.reasons
        green = w.launcher.slot_of(green_c)
        assert green is not None
        green.predictor.fail_always = True
        assert set(_predict(client, w.records(10, offset=60))) == {500}
        svc = ServiceCheck(at=datetime.now(UTC))
        autonomy = paths.root / "contracts" / "cases" / CASE / "autonomy.yaml"
        original = autonomy.read_bytes()

        def live(stream: str, token: str | None = ops_token) -> OperationsLoop:
            cfg = OpsConfig(case=CASE, stream=stream, simulated=False, token=token)
            return OperationsLoop(paths.root, cfg, controller=lambda case: w.controller())

        def service_obs(stream: str) -> dict[str, Any]:
            return next(
                o for o in loop_view(paths, CASE, stream).processed.values() if o["kind"] == "service_check"
            )

        def release_ops() -> list[tuple[str, str]]:
            with ReleaseStore(paths) as rs:
                return [(o.kind, o.state) for o in rs.operations(CASE)]

        # live loops: no time after now, no declared label state (F01 only)
        coverage = CoverageSpec(min_coverage=0.9, min_labels=10, provenance="test_value")
        later = datetime.now(UTC) + timedelta(days=3)
        future = LabelCheck(
            at=later, candidate=blue_c, release_id=blue_rel, start=t0, end=t1, coverage=coverage
        )
        declared = DriftCheck(
            at=t1, report="sha256:" + "0" * 64, labels=DeclaredLabels(status="mature", mature=60)
        )
        live("l02-s4-guards").run([future, declared])
        gview = loop_view(paths, CASE, "l02-s4-guards")
        assert sorted(r["reason"] for r in gview.refused.values()) == ["declared_labels", "future"]
        assert not gview.processed

        # a) without the loop's registered token the policy cannot authenticate it: no rollback
        live("l02-s4-a", token=None).run([svc])
        a = service_obs("l02-s4-a")
        assert a["service"]["known_failure"] is True and a["service"]["outcome"] == "rollback"
        assert (
            a["authorization"]["outcome"] == "deny" and "authentication" in a["authorization"]["reasons"][0]
        )
        assert (a["action"]["kind"], a["action"]["status"]) == ("escalate", "taken")
        # b) the same failure in another stream is held while it is with people in stream a
        live("l02-s4-b").run([svc])
        b = service_obs("l02-s4-b")
        assert b["action"]["status"] == "held" and "authorization" not in b
        assert b["action"]["reason"] == "open_incident_elsewhere:" + store.loop_id(CASE, "l02-s4-a")
        # only an authenticated person resolves
        inc = a["action"]["incident"]
        for token in (None, "fct_not-a-token", agent, w.approval.tokens["svc"], ops_token):
            with pytest.raises(ResolveRefused):
                resolve(paths.root, CASE, "l02-s4-a", inc, token=token, reason="not a person")
        monkeypatch.setenv("CLAUDECODE", "1")
        with pytest.raises(ResolveRefused, match="Claude session"):
            resolve(paths.root, CASE, "l02-s4-a", inc, token=person, reason="from a Claude session")
        monkeypatch.delenv("CLAUDECODE")
        resolve(paths.root, CASE, "l02-s4-a", inc, token=person, reason="the loop had no token; seen")
        (res_a,) = (e for e in ops_events(paths, store.loop_id(CASE, "l02-s4-a")) if e["kind"] == "resolved")
        assert (res_a["detail"]["by"], res_a["detail"]["role"], res_a["actor"]) == (
            "operator",
            "model_operator",
            "operator",
        )
        assert releases.current_record(paths, CASE).release_id == green_rel  # type: ignore[union-attr]

        # c) a crash right after the rollback was decided; before the restart the contract stops
        #    pre-authorising rollbacks: the restart asks the policy again and does not roll back
        def crash(name: str) -> None:
            if name == "ops_after_observed":
                raise Crash(name)

        monkeypatch.setattr(loop_mod, "crash_point", crash)
        with pytest.raises(Crash):
            live("l02-s4-c").run([svc])
        monkeypatch.setattr(loop_mod, "crash_point", crash_point)
        c = service_obs("l02-s4-c")
        assert c["authorization"]["outcome"] == "allow" and c["action"]["status"] == "pending"
        _without_rollback(autonomy)
        live("l02-s4-c").run([])
        autonomy.write_bytes(original)
        cview = loop_view(paths, CASE, "l02-s4-c")
        (ce,) = cview.effects.values()
        assert (ce["kind"], ce["status"]) == ("rollback", "refused") and "deny" in ce["reason"]
        assert len(cview.escalations) == 1 and release_ops() == [("deploy", "completed")]
        resolve(paths.root, CASE, "l02-s4-c", c["action"]["incident"], token=person, reason="seen")

        # d) a person resolves while the rollback is pending: the restart cancels it, nothing happens
        monkeypatch.setattr(loop_mod, "crash_point", crash)
        with pytest.raises(Crash):
            live("l02-s4-d").run([svc])
        monkeypatch.setattr(loop_mod, "crash_point", crash_point)
        d = service_obs("l02-s4-d")
        out = resolve(
            paths.root, CASE, "l02-s4-d", d["action"]["incident"], token=person, reason="I roll back"
        )
        assert out["pending_effects"] == 0
        live("l02-s4-d").run([])
        (de,) = loop_view(paths, CASE, "l02-s4-d").effects.values()
        assert (de["status"], de["effect"]) == ("cancelled", d["action"]["effect"])
        assert release_ops() == [("deploy", "completed")]

        # a replay stream judges no release: route records are live
        sim_svc = OperationsLoop(paths.root, OpsConfig(case=CASE, stream="l02-s4-replay-svc", simulated=True))
        sim_svc.run([svc])
        (rs_refused,) = loop_view(paths, CASE, "l02-s4-replay-svc").refused.values()
        assert rs_refused["reason"] == "simulated_stream"

        # e) the case's contract and the loop's token: the pre-authorised rollback restores Blue. The
        #    process dies right after the controller rolled back (result not recorded); a person resolves
        #    the incident meanwhile: the started rollback is not cancelled, the restart reconciles it
        #    from the release controller's operation record (never a second rollback)
        main = live("l02-s4")

        def crash_after_effect(name: str) -> None:
            if name == "ops_after_effect":
                raise Crash(name)

        monkeypatch.setattr(loop_mod, "crash_point", crash_after_effect)
        with pytest.raises(Crash):
            main.run([svc])
        monkeypatch.setattr(loop_mod, "crash_point", crash_point)
        e = service_obs("l02-s4")
        assert e["authorization"]["outcome"] == "allow" and e["authorization"]["reasons"] == [
            "pre-authorized"
        ]
        assert e["action"]["kind"] == "rollback" and e["action"]["to_release"] == blue_rel
        assert releases.current_record(paths, CASE).release_id == blue_rel  # type: ignore[union-attr]
        out = resolve(paths.root, CASE, "l02-s4", e["action"]["incident"], token=person, reason="audited")
        assert out["pending_effects"] == 1  # the started rollback is not cancelled
        main.run([])
        view = loop_view(paths, CASE, "l02-s4")
        (rb,) = (x for x in view.effects.values() if x["kind"] == "rollback")
        assert rb["status"] == "done" and rb["release_id"] == blue_rel
        assert rb["reconciled"] == "from the release controller's operation record"
        (res_e,) = (x for x in ops_events(paths, view.loop_id) if x["kind"] == "resolved")
        assert res_e["detail"]["started_effects"] == [e["action"]["effect"]]
        cur = releases.current_record(paths, CASE)
        assert cur is not None and (cur.release_id, cur.recorded_by) == (blue_rel, ACTOR_ROLLBACK)
        route = read_route(paths, CASE)
        assert (
            route is not None and route.release_id == blue_rel and route.generation == rb["route_generation"]
        )
        with ReleaseStore(paths) as rs:
            ops = rs.operations(CASE)
        assert [(o.kind, o.state) for o in ops] == [("deploy", "completed"), ("rollback", "completed")]
        assert ops[1].op_id == rb["operation"] and ops[0].op_id == e["service"]["operation"]
        hist = releases.history(paths, CASE)
        assert [r.recorded_by for r in hist][-2:] == [ACTOR_DEPLOY, ACTOR_ROLLBACK]  # the loop never deploys
        assert live("l02-s4").run([svc])["new"] == 0 and len(release_ops()) == 2  # a replay: nothing again

        # f) the restored release fails too: no pre-authorised remedy (it came from a rollback)
        blue = w.launcher.slot_of(blue_c)
        assert blue is not None
        blue.predictor.fail_always = True
        assert set(_predict(client, w.records(10, offset=80))) == {500}
        main.run([ServiceCheck(at=datetime.now(UTC))])
        last = list(loop_view(paths, CASE, "l02-s4").processed.values())[-1]
        assert last["service"]["kind"] == "rollback" and last["service"]["known_failure"] is False
        assert last["service"]["verdict"] == "failed" and last["late"] is False
        assert (last["action"]["kind"], last["action"]["status"]) == ("escalate", "taken")
        assert "authorization" not in last and len(release_ops()) == 2

        # g) Green deployed again and healthy: a check naming its older (failed) deploy is refused
        blue.predictor.fail_always = False
        green.predictor.fail_always = False
        again = w.controller().deploy(green_c, w.approve(green_c), shadow_records=w.records(8, offset=40))
        assert again.state == "completed", again.reasons
        assert set(_predict(client, w.records(5, offset=95))) == {200}
        live("l02-s4-old-op").run([ServiceCheck(at=datetime.now(UTC), operation=res.op_id)])
        (old,) = loop_view(paths, CASE, "l02-s4-old-op").refused.values()
        assert old["reason"] == "evidence" and "latest completed operation" in old["detail"]
        assert len(release_ops()) == 3 and releases.current_record(paths, CASE).release_id == green_rel  # type: ignore[union-attr]

        # label shortage, replayed 3 days later on the virtual clock (simulated streams)
        digester = RecordDigester.for_paths(paths)  # labels join by the keyed input digest (S07)
        truth = {digester.record_digest(r): int(label) for r, label in labelled}
        preds = _blue_predictions(paths, blue_rel, later)
        first = [p for p in preds if t0 <= p.event_at < t1]
        second = [p for p in preds if t1 <= p.event_at < t2]
        assert (len(first), len(second)) == (30, 10)
        _labels(paths, first[:3], truth, later, "a", labelled=3)
        _labels(paths, second, truth, later, "b", labelled=2)  # 2 labelled, 8 declared never to arrive

        def sim(stream: str, opener: Any = None) -> OperationsLoop:
            return OperationsLoop(
                paths.root, OpsConfig(case=CASE, stream=stream, simulated=True), review_queue=opener
            )

        lab = LabelCheck(at=later, candidate=blue_c, release_id=blue_rel, start=t0, end=t1, coverage=coverage)
        sim("l02-s4-unavailable", unavailable).run([lab])
        uview = loop_view(paths, CASE, "l02-s4-unavailable")
        (ue,) = uview.effects.values()
        assert ue["status"] == "unavailable" and len(uview.escalations) == 1  # never a successful request
        early = StandInQueue()  # another stream while the shortage is with people: held, nothing asked
        sim("l02-s4-labels-early", early.opener).run([lab])
        (h,) = loop_view(paths, CASE, "l02-s4-labels-early").processed.values()
        assert h["action"]["status"] == "held" and early.requests == []
        assert h["action"]["reason"] == "open_incident_elsewhere:" + store.loop_id(CASE, "l02-s4-unavailable")
        resolve(paths.root, CASE, "l02-s4-unavailable", ue["incident"], token=person, reason="queue fixed")
        # F02's real queue (through the interface, on the virtual clock)
        sim("l02-s4-f02").run([lab])
        fview = loop_view(paths, CASE, "l02-s4-f02")
        (real,) = fview.effects.values()
        assert real["status"] == "done", real.get("reason")
        assert real["asked"] == 27 and real["enqueued"] + sum(real["skipped"].values()) == 27
        rq = open_review_queue(paths, clock=lambda: later)
        try:
            assert rq.open_items(CASE, "random_audit") >= real["enqueued"]
        finally:
            rq.close()
        resolve(paths.root, CASE, "l02-s4-f02", real["incident"], token=person, reason="reviewed")
        queue = StandInQueue()
        sim("l02-s4-labels", queue.opener).run([lab])
        (req,) = queue.requests
        assert (req.case, req.kind, req.reason, req.requested_by) == (
            CASE,
            "random_audit",
            "label_shortage",
            "ops-loop",
        )
        assert set(req.prediction_ids) == {p.prediction_id for p in first[3:]}
        assert req.request_key == real["request_key"]  # one key per case, incident and evidence
        assert queue.clocks == [later] and queue.closed == 1
        lview = loop_view(paths, CASE, "l02-s4-labels")
        assert lview.incidents[req.incident_id].open and lview.incidents[req.incident_id].family == "labels"
        assert sim("l02-s4-labels", queue.opener).run([lab])["new"] == 0 and len(queue.requests) == 1
        # a shortage whose missing labels were all declared never to arrive: nothing to review, people decide
        unob = LabelCheck(at=later, candidate=blue_c, start=t1, end=t2, coverage=coverage)
        sim("l02-s4-unobserved", queue.opener).run([unob])
        (o,) = loop_view(paths, CASE, "l02-s4-unobserved").processed.values()
        assert o["labels"]["status"] == "insufficient_coverage" and o["labels"]["shortage"] == 0
        assert (o["action"]["kind"], o["action"]["status"]) == ("escalate", "taken")
        assert len(queue.requests) == 1
        client.close()
    finally:
        w.close()


# ----------------------------------------------------------------------------- L02-S5 forecast


def _cli(root: Path, args: list[str], crash: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "FACTORY_CRASH_AT"}
    env["FACTORY_PROJECT_ROOT"] = str(root)
    if crash is not None:
        env["FACTORY_CRASH_AT"] = crash
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.loops.operations.cli", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def _windows(base: Scenario, spans: list[tuple[int, int, int]], seed: int) -> Scenario:
    """Windows of the level-shift rows (a different subset of each of the two O03 windows per window,
    so each has its own digest), placed at the given hours after the first window's start and checked
    at the given hours (mature labels)."""
    from mlops_factory.monitoring.scenarios.diagnosis import LabelState
    from mlops_factory.monitoring.scenarios.frames import concat

    s1, s2 = base.steps
    rng = np.random.default_rng(seed)
    steps = []
    for k, (start_h, end_h, check_h) in enumerate(spans):
        parts = [s.frame.take(np.sort(rng.choice(len(s.frame), 40, replace=False))) for s in (s1, s2)]
        frame = concat(parts)
        n = len(frame)
        steps.append(
            Step(
                f"recheck-{k + 1}",
                frame,
                s1.start + timedelta(hours=start_h),
                s1.start + timedelta(hours=end_h),
                s1.start + timedelta(hours=check_h),
                np.ones(n, dtype=bool),
                LabelState("mature", mature=n, pending=0),
            )
        )
    return Scenario(
        "l02-s5-shift-continues", "forecast_demo", "injected", "the shifted level persists", tuple(steps)
    )


def test_cooldown_and_dedup_survive_replay_and_restart(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The level shift's improvement case is issued once although the process dies right after the
    decision (`ops_after_observed`), the loop is restarted in new processes (CLI) and in process, and the
    second window is re-checked: one W01 request. Later windows of the same incident (the level stays
    shifted) are held: inside the alert cooldown, while the case is open (`open_case_limit`), inside the
    case cooldown; only after a person resolved the incident, closed the request and the cooldowns passed
    does a second case follow. The bounds are per case: the same reports under another stream (as after
    a recalibration, which needs a new stream) issue no second request. Only a person with a token
    resolves an incident (an agent's token is refused)."""
    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.loops.operations.loop import ResolveRefused

    paths, t = trained_copy(tmp_path_factory, "forecast_demo", tmp_path)
    mark_replay_project(paths, reason="private test copy of the forecast fixture project (L02-S5)")
    person = register_actor(paths, "local-operator", Role.model_operator)
    agent = register_actor(paths, "claude", Role.agent)
    monkeypatch.delenv("CLAUDECODE", raising=False)
    monkeypatch.delenv("FACTORY_CLAUDE_CHILD", raising=False)
    monitor, world = world_of(paths, "forecast_demo", t.baseline)
    scenario = next(s for s in world.scenarios if s.id == "forecast-demand-level-shift")
    shift = monitor.run(scenario)
    w2 = shift.steps[1]
    recheck = DriftCheck(
        at=w2.as_of + timedelta(hours=2),
        report=w2.report,
        store=shift.replay,
        labels=observations(shift)[1].labels,
    )
    first = [*observations(shift), recheck]
    file = tmp_path / "observations.jsonl"
    dump_observations(file, first)
    args = [
        "run",
        "--case",
        "forecast_demo",
        "--stream",
        "l02-s5",
        "--observations",
        str(file),
        "--simulated",
    ]
    lid = store.loop_id("forecast_demo", "l02-s5")

    crashed = _cli(paths.root, args, crash="ops_after_observed")
    assert crashed.returncode == 137, crashed.stderr[-2000:]
    assert ops_kinds(paths, lid) == ["created", "pinned", "observed", "observed"]
    assert request_rows(paths) == []  # the decision is recorded, the case not yet issued
    resumed = _cli(paths.root, args)
    assert resumed.returncode == 0, resumed.stderr[-2000:]
    out = json.loads(resumed.stdout)
    assert (out["new"], out["replayed"], out["resumes"]) == (1, 2, 1)
    (rid,) = [c["request_id"] for c in out["improvement_cases"]]
    assert request_rows(paths) == [(rid, "forecast_demo", "Contracted")]
    again = _cli(paths.root, args)
    assert again.returncode == 0 and json.loads(again.stdout)["new"] == 0
    cfg = OpsConfig(case="forecast_demo", stream="l02-s5", simulated=True)
    assert OperationsLoop(paths.root, cfg).run(first)["new"] == 0
    assert request_rows(paths) == [(rid, "forecast_demo", "Contracted")]
    view = loop_view(paths, "forecast_demo", "l02-s5")
    rc = next(o for o in view.processed.values() if o["at"] == format_utc(recheck.at))
    assert {d["action"] for d in rc["decisions"]} == {"suppressed_duplicate"}
    assert rc["action"]["status"] == "held" and rc["action"]["reason"] == "suppressed_duplicate"
    status = _cli(paths.root, ["status", "--case", "forecast_demo", "--stream", "l02-s5"])
    assert status.returncode == 0 and json.loads(status.stdout)["improvement_cases"][0]["request_id"] == rid

    # the same reports under another stream of the case: no second request for the same incident
    other = OperationsLoop(
        paths.root, OpsConfig(case="forecast_demo", stream="l02-s5-recalibrated", simulated=True)
    )
    other.run(first)
    oview = loop_view(paths, "forecast_demo", "l02-s5-recalibrated")
    o2 = by_report(oview)[w2.report][0]
    assert (o2["action"]["kind"], o2["action"]["status"]) == ("improvement_case", "held")
    assert o2["action"]["reason"] == "already_issued" and oview.cases == []
    assert request_rows(paths) == [(rid, "forecast_demo", "Contracted")]

    # the level stays shifted: four later windows (hours after the first window's start: start, end, check)
    later = monitor.run(
        _windows(scenario, [(96, 108, 109), (112, 124, 125), (124, 136, 137), (136, 148, 267)], seed=5)
    )
    for s in later.steps:
        assert load_report(monitor.paths, s.report).signal("concept").verdict == "drift"
    x1, x2, x3, x4 = observations(later)
    loop = OperationsLoop(paths.root, cfg)
    loop.run([x1])
    incident = view.cases[0]["incident"]
    with pytest.raises(ResolveRefused):
        resolve(paths.root, "forecast_demo", "l02-s5", incident, token=agent, reason="an agent closes it")
    resolve(
        paths.root,
        "forecast_demo",
        "l02-s5",
        incident,
        token=person,
        reason="the level shift is real; the improvement case stays with people",
        at=x1.at + timedelta(hours=1),
    )
    # resolved, the request still open: a new stream with the same reports still issues nothing
    third = OperationsLoop(paths.root, OpsConfig(case="forecast_demo", stream="l02-s5-third", simulated=True))
    third.run(first)
    t2 = by_report(loop_view(paths, "forecast_demo", "l02-s5-third"))[w2.report][0]
    assert t2["action"]["status"] == "held" and t2["action"]["reason"] == "already_issued"
    assert len(request_rows(paths)) == 1
    loop.run([x2])
    with Ledger(paths.control_db) as led:
        led.transition_request(rid, "Stopped", expected_version=0, actor="local-operator", reason="not now")
    loop.run([x3, x4])
    view = loop_view(paths, "forecast_demo", "l02-s5")
    seen = by_report(view)
    acts = [seen[s.report][0]["action"] for s in later.steps]
    concepts = [
        next(d for d in seen[s.report][0]["decisions"] if d["signal"] == "concept") for s in later.steps
    ]
    assert [c["action"] for c in concepts] == ["suppressed_cooldown", "raise", "suppressed_cooldown", "raise"]
    assert [(a["kind"], a["status"], a["reason"]) for a in acts[:3]] == [
        ("improvement_case", "held", "suppressed_cooldown"),
        ("improvement_case", "held", "open_case_limit"),
        ("improvement_case", "held", "case_cooldown"),
    ]
    assert (acts[3]["kind"], acts[3]["status"]) == ("improvement_case", "pending")
    assert view.cases[0]["request_id"] == rid and len(view.cases) == 2
    rows = request_rows(paths)
    assert sorted(r[2] for r in rows) == ["Contracted", "Stopped"] and len(rows) == 2
    assert view.incidents[incident].open and view.incidents[incident].resolved == 1


# ----------------------------------------------------------------------------- O02 follow-ups (ADR-0020)


def test_o02_followups_replay_marker_cohort_keys_and_concept_source(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """The three O02 changes L02 made (ADR-0020's list): a replay config (structured `ReplayMarker`, or
    O03's notes prefix) is refused in the live config directory, by `load_config` there and by `check`
    on a window that is not simulated, while a replay store accepts it and keeps it marked; alert
    decisions of the label signals are keyed by window and label cohort (a re-check on matured labels
    is not a duplicate, the same cohort again is); a concept reference records its rows."""
    import sqlite3

    from mlops_factory.canonical import digest_json
    from mlops_factory.lineage.docs import doc_bytes
    from mlops_factory.monitoring.drift.alerts import AlertError, AlertLedger
    from mlops_factory.monitoring.drift.baseline import (
        BaselineError,
        ConceptCohort,
        build_baseline,
        concept_reference,
        concept_source,
    )
    from mlops_factory.monitoring.drift.config import (
        ConfigError,
        ReplayMarker,
        check_provenance,
        config_dir,
        default_config,
        is_simulated,
        load_config,
        next_version,
        store_config,
    )
    from mlops_factory.monitoring.drift.signals import check
    from mlops_factory.monitoring.drift.windows import cohort_from_arrays, window_from_frame
    from mlops_factory.monitoring.scenarios import anomaly
    from mlops_factory.testing.kits import approval as approval

    template = approval.shared_template(tmp_path_factory)
    root = tmp_path / "proj"
    shutil.copytree(template.root, root, symlinks=True)
    paths = FactoryPaths(root)
    with Ledger(paths.control_db):
        pass
    world = anomaly.build(paths, template.candidates[0])
    monitor = world.prepare(paths)
    cfg, base = monitor.config, monitor.baseline

    # 1) the replay marker: live directory, load, check
    assert is_simulated(cfg) and cfg.replay is None  # O03's v3..v4: the legacy notes prefix
    with pytest.raises(ConfigError, match="replay"):
        store_config(paths, cfg)
    v1 = default_config("anomaly_demo")
    assert not is_simulated(v1) and "replay" not in json.loads(doc_bytes(v1))  # live digests unchanged
    marked = next_version(v1, replay=ReplayMarker(source="l02-test", synthetic_values=["min_mature_labels"]))
    assert is_simulated(marked) and json.loads(doc_bytes(marked))["replay"]["simulated"] is True
    store_config(paths, v1)
    with pytest.raises(ConfigError, match="live config directory"):
        store_config(paths, marked)
    replay_store = FactoryPaths(paths.factory / "replays" / "drift" / "l02-o02-followups")
    replay_store.root.mkdir(parents=True)
    store_config(replay_store, v1)
    _, marked_path = store_config(replay_store, marked)
    assert load_config(replay_store, "anomaly_demo").content_digest() == marked.content_digest()
    with pytest.raises(ConfigError, match="drops the replay marker"):
        store_config(replay_store, next_version(marked, replay=None))
    assert next_version(marked).replay == marked.replay  # later versions inherit the marker
    shutil.copy(marked_path, config_dir(paths, "anomaly_demo") / marked_path.name)  # copied by hand into live
    with pytest.raises(ConfigError, match="load"):
        load_config(paths, "anomaly_demo")
    step = next(s for s in world.scenarios if s.id == "anomaly-calibration-offset").steps[0]
    frame = step.frame.without_ids()
    live = window_from_frame(cfg, frame.inputs, split="serving", outputs=frame.outputs)
    with pytest.raises(ValueError, match="never live records"):
        check(live, base, cfg)
    with pytest.raises(ConfigError):
        check_provenance(cfg, window_simulated=False)
    sim = window_from_frame(
        cfg,
        frame.inputs,
        split="serving",
        outputs=frame.outputs,
        start=step.start,
        end=step.end,
        simulated=True,
    )
    assert check(sim, base, cfg).simulated

    # 2) alert decisions keyed by window and label cohort
    assert frame.labels is not None and frame.scores is not None
    n = len(frame)
    immature = cohort_from_arrays(sim, frame.labels, frame.scores, mature=np.zeros(n, dtype=bool))
    matured = cohort_from_arrays(sim, frame.labels, frame.scores, mature=np.ones(n, dtype=bool))
    assert immature.digest != matured.digest
    r1 = check(sim, base, cfg, labels=immature)
    r2 = check(sim, base, cfg, labels=matured)
    now = step.as_of
    with AlertLedger(tmp_path / "alerts.sqlite") as ledger:
        first = {d.signal: d.action for d in ledger.record(r1, r1.content_digest(), cfg, now=now)}
        second = {d.signal: d.action for d in ledger.record(r2, r2.content_digest(), cfg, now=now)}
        third = {d.signal: d.action for d in ledger.record(r2, r2.content_digest(), cfg, now=now)}
        rows = ledger.decisions()
    assert "suppressed_duplicate" not in first.values()
    for signal in ("quality", "input", "prediction", "operational"):
        assert second[signal] == "suppressed_duplicate"  # the same window's records
    for signal in ("label_prior", "concept"):
        assert second[signal] != "suppressed_duplicate"  # the matured cohort is a new decision
    assert set(third.values()) == {"suppressed_duplicate"}  # the same window and cohort again
    labelled_rows = [r for r in rows if r["signal"] in ("label_prior", "concept")]
    assert sorted(str(r["labels_digest"]) for r in labelled_rows) == sorted(
        [immature.digest, matured.digest] * 2
    )
    old = tmp_path / "old-alerts.sqlite"
    with sqlite3.connect(old) as conn:
        conn.execute("CREATE TABLE drift_decisions (seq INTEGER PRIMARY KEY, incident_key TEXT)")
    with pytest.raises(AlertError, match="earlier layout"):
        AlertLedger(old)

    # 3) the concept reference records its rows
    assert base.concept is not None and base.concept.source is None  # O03 does not pass one (unrecorded)
    assert "source" not in json.loads(doc_bytes(base))["concept"]
    concept = world.concept
    assert concept is not None and concept.labels is not None and concept.scores is not None
    src = concept_source(paths, "anomaly_demo", concept.row_ids, "dev")
    assert (src.split, src.rows, src.verified) == ("dev", len(concept), True)
    assert src.rows_digest == digest_json([str(i) for i in concept.row_ids])
    ref = concept_reference(cfg, concept.labels, concept.scores, source=src)
    assert ref.source == src and ref.n == len(concept)
    with pytest.raises(BaselineError):
        concept_reference(cfg, concept.labels[:-1], concept.scores[:-1], source=src)
    with pytest.raises(BaselineError):
        concept_source(paths, "anomaly_demo", concept.row_ids, "acceptance")
    with pytest.raises(BaselineError):
        concept_source(paths, "anomaly_demo", concept.row_ids, "train")  # dev rows are not train rows
    ref_frame = world.reference
    built = build_baseline(
        cfg,
        ref_frame.inputs,
        split="train",
        created_at=step.as_of,
        paths=paths,
        outputs=ref_frame.outputs,
        labels=ref_frame.labels,
        concept_cohort=ConceptCohort(concept.labels, concept.scores, concept.row_ids, "dev"),
    )
    assert built.split == "train" and built.concept is not None and built.concept.source == src
    with pytest.raises(BaselineError, match="once"):
        build_baseline(
            cfg,
            ref_frame.inputs,
            split="train",
            created_at=step.as_of,
            paths=paths,
            outputs=ref_frame.outputs,
            labels=ref_frame.labels,
            predictions_for_concept=ref_frame.scores,
            concept_cohort=ConceptCohort(concept.labels, concept.scores, concept.row_ids, "dev"),
        )


# ------------------------------------------------------------------- effects in flight, replays, case bound


def _seed(
    paths: FactoryPaths, loop: OperationsLoop, action: dict[str, Any], *, at: datetime, oid: str
) -> None:
    """A loop whose ledger holds one decided action (as `_record` writes it): the starting point of the
    effect machinery, without building a world."""
    stamp = format_utc(at)
    with Ledger(paths.control_db) as led:
        if not store.exists(led, loop.lid):
            store.create(led, loop.lid, actor="ops-loop", detail=loop._created())
        view = store.fold(led, loop.lid)
        body = {"obs": oid, "kind": "drift_check", "at": stamp, "now": stamp, "late": False}
        store.append(
            led,
            view,
            [("observed", {**body, "simulated": view.simulated, "decisions": [], "action": action})],
            "ops-loop",
        )


def _case_event(
    paths: FactoryPaths, loop: OperationsLoop, *, incident: str, evidence: str, at: datetime
) -> str:
    """An improvement case the loop issued (its W01 request and event), for the bounds."""
    from mlops_factory.loops.operations import effects as eff
    from mlops_factory.loops.operations.loop import case_request_id

    rid: str = case_request_id(loop.cfg.case, incident, evidence)
    doc = {
        "request_id": rid,
        "incident": incident,
        "evidence": evidence,
        "issued_at": format_utc(at),
        "report": evidence,
        "simulated": loop.cfg.simulated,
        "loop": loop.lid,
    }
    with Ledger(paths.control_db) as led:
        view = store.fold(led, loop.lid)
        event = {
            "effect": evidence,
            "kind": "improvement_case",
            "status": "done",
            "request_id": rid,
            "case": doc,
            "digest": evidence,
            "incident": incident,
        }
        store.append(
            led,
            view,
            [("improvement_case", event)],
            "ops-loop",
            extra=lambda lg: eff.insert_request(lg, rid, loop.cfg.case),
        )
    return rid


def test_effects_in_flight_replay_separation_and_rolling_case_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A person's resolution while a rollback or a review request is in flight never cancels it: the
    effect is marked started before the call, the result is recorded after re-reading the loop, and a
    started effect found at a restart is reconciled (the queue's answer to the same key; no rollback
    recorded -> not done, or done now while the incident is open), never assumed cancelled. Simulated
    (replay) loops run only in a replay copy and never hold or bound live loops. The case bound is
    rolling: three closed cases hold a fourth only within the window."""
    from types import SimpleNamespace

    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.loops.operations import effects as eff
    from mlops_factory.loops.operations import loop as loop_mod
    from mlops_factory.loops.operations.store import OpsError

    monkeypatch.delenv("CLAUDECODE", raising=False)
    monkeypatch.delenv("FACTORY_CLAUDE_CHILD", raising=False)
    root = tmp_path / "proj"
    (root / ".factory").mkdir(parents=True)
    paths = FactoryPaths(root)
    person = register_actor(paths, "alice", Role.model_operator)
    now = datetime.now(UTC).replace(microsecond=0)
    d = {k: "sha256:" + k * 64 for k in "abcdef"}
    monkeypatch.setattr(
        eff, "authorize_rollback", lambda *a, **k: eff.Authorization("allow", ("pre-authorized",))
    )

    def rollback_action(effect: str, incident: str) -> dict[str, Any]:
        return {
            "kind": "rollback",
            "status": "pending",
            "reason": "known failure",
            "incident": incident,
            "incident_signal": "route",
            "family": "service",
            "target": "green",
            "effect": effect,
            "from_release": "green",
            "to_release": "blue",
            "expected_generation": 2,
            "operation": "op-1",
        }

    def live(stream: str, **kw: Any) -> OperationsLoop:
        return OperationsLoop(root, OpsConfig(case="forecast_demo", stream=stream, simulated=False), **kw)

    # 1) a person resolves while the rollback call runs: the started rollback stands and is recorded
    calls: list[int] = []

    class Ctl:
        def rollback(self, *, reason: str, expected_generation: int) -> Any:
            calls.append(expected_generation)
            out = resolve(
                root, "forecast_demo", "inflight", d["a"], token=person, reason="a person, meanwhile"
            )
            assert out["pending_effects"] == 1  # the started rollback is not cancelled
            return SimpleNamespace(
                ok=True,
                op_id="op-x",
                state="completed",
                release_id="blue",
                route_generation=3,
                reasons=(),
                detail={},
            )

    inflight = live("inflight", controller=lambda case: Ctl())
    _seed(paths, inflight, rollback_action(d["b"], d["a"]), at=now, oid=d["c"])
    inflight.run([])
    view = loop_view(paths, "forecast_demo", "inflight")
    assert (
        calls == [2]
        and view.effects[d["b"]]["status"] == "done"
        and view.effects[d["b"]]["operation"] == "op-x"
    )
    resolved = [e for e in ops_events(paths, view.loop_id) if e["kind"] == "resolved"]
    assert [r["detail"]["started_effects"] for r in resolved] == [[d["b"]]]
    assert [r["detail"]["cancelled_effects"] for r in resolved] == [[]]
    assert not view.pending and not view.incidents[d["a"]].open
    inflight.run([])
    assert calls == [2]  # never twice

    # 2) a crash after `effect_started`, before the controller was reached
    class Crash(Exception):
        pass

    def crash_at(point: str) -> Callable[[str], None]:
        def crash(name: str) -> None:
            if name == point:
                raise Crash(name)

        return crash

    plain: list[int] = []

    class Plain:
        def rollback(self, *, reason: str, expected_generation: int) -> Any:
            plain.append(expected_generation)
            return SimpleNamespace(
                ok=True,
                op_id="op-y",
                state="completed",
                release_id="blue",
                route_generation=3,
                reasons=(),
                detail={},
            )

    #    a) the person resolved meanwhile: no rollback was recorded, so it is `not_done` (not cancelled)
    lost = live("lost", controller=lambda case: Plain())
    _seed(paths, lost, rollback_action(d["d"], d["a"]), at=now, oid=d["c"])
    monkeypatch.setattr(loop_mod, "crash_point", crash_at("ops_effect_started"))
    with pytest.raises(Crash):
        lost.run([])
    monkeypatch.setattr(loop_mod, "crash_point", lambda name: None)
    out = resolve(root, "forecast_demo", "lost", d["a"], token=person, reason="seen")
    assert out["pending_effects"] == 1  # started: not cancelled by the resolution
    lost.run([])
    eff_d = loop_view(paths, "forecast_demo", "lost").effects[d["d"]]
    assert eff_d["status"] == "not_done" and plain == []
    #    b) still open at the restart: the rollback is done now (the policy asked again)
    again = live("again", controller=lambda case: Plain())
    _seed(paths, again, rollback_action(d["e"], d["a"]), at=now, oid=d["c"])
    monkeypatch.setattr(loop_mod, "crash_point", crash_at("ops_effect_started"))
    with pytest.raises(Crash):
        again.run([])
    monkeypatch.setattr(loop_mod, "crash_point", lambda name: None)
    again.run([])
    assert loop_view(paths, "forecast_demo", "again").effects[d["e"]]["status"] == "done" and plain == [2]

    # 3) a review request: resolved in flight, and reconciled by the same key after a crash
    queue = StandInQueue()
    review = {
        "kind": "request_review",
        "status": "pending",
        "reason": "label_shortage",
        "incident": d["f"],
        "incident_signal": "labels",
        "family": "labels",
        "target": "blue",
        "effect": d["b"],
        "prediction_ids": ["0123456789abcdef0123456789abcdef.0"],
        "review_key": "ops-review-key-1",
    }
    rv = live("review", review_queue=queue.opener)
    _seed(paths, rv, review, at=now, oid=d["c"])
    monkeypatch.setattr(loop_mod, "crash_point", crash_at("ops_after_effect"))
    with pytest.raises(Crash):
        rv.run([])
    monkeypatch.setattr(loop_mod, "crash_point", lambda name: None)
    assert len(queue.requests) == 1
    resolve(root, "forecast_demo", "review", d["f"], token=person, reason="reviewed by hand")
    rv.run([])
    rv_eff = loop_view(paths, "forecast_demo", "review").effects[d["b"]]
    assert (rv_eff["status"], rv_eff["reconciled"], rv_eff["replayed"]) == ("done", True, True)
    assert len(queue.requests) == 1  # the queue's own record: it had the request; nothing new

    # 4) replays: only in a replay copy, and never holding or bounding the live loops
    sim = OperationsLoop(root, OpsConfig(case="forecast_demo", stream="replay", simulated=True))
    with pytest.raises(OpsError, match="replay copy"):
        sim.run([])
    mark_replay_project(paths, reason="the bare test project is a disposable replay copy")
    sim.run([])
    esc = {
        "kind": "escalate",
        "status": "taken",
        "reason": "r",
        "incident": d["c"],
        "incident_signal": "input",
        "family": "drift",
        "target": "rel",
    }
    _seed(paths, sim, esc, at=now, oid=d["d"])
    _case_event(paths, sim, incident=d["c"], evidence=d["e"], at=now)
    probe = live("probe")
    _seed(paths, probe, {"kind": "none", "status": "taken", "reason": "-"}, at=now, oid=d["a"])
    with Ledger(paths.control_db) as led:
        probe.led = led
        pview = store.fold(led, probe.lid)
        assert probe._hold_elsewhere(dict(esc))["status"] == "taken"  # a replay never holds a live loop
        assert probe._case_bounds(pview, d["c"], d["f"], now) is None  # nor counts against its cases

    # 5) the case bound is rolling: three closed cases hold a fourth only within the window
    bound = live("bound")
    _seed(paths, bound, {"kind": "none", "status": "taken", "reason": "-"}, at=now, oid=d["a"])
    rids = [
        _case_event(paths, bound, incident=d["a"], evidence="sha256:" + f"{k}" * 64, at=now) for k in range(3)
    ]
    with Ledger(paths.control_db) as led:
        for rid in rids:
            led.transition_request(rid, "Stopped", expected_version=0, actor="alice", reason="closed")
        bound.led = led
        bview = store.fold(led, bound.lid)
        lim = bound.cfg.limits
        assert (
            bound._case_bounds(bview, d["b"], d["c"], now + timedelta(hours=lim.case_cooldown_hours + 1))
            == "case_limit"
        )
        later = now + timedelta(hours=lim.case_window_hours + 1)
        assert bound._case_bounds(bview, d["b"], d["c"], later) is None  # not a lifetime cap
