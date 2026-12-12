"""S09: online A/B (ADR-0053) - the router assigns, the arm's worker records, fallback, intake.

Worlds:
- anomaly: a copy of G03's approval template (`testing.kits.release.release_world`): a temporary project of
  synthetic fixture readings with three candidates that passed the G02 intake; permits are issued there
  by the model operator's in-memory token through the real `PermitDesk`. The online plan's human values
  (baseline, MDE, fallback limit) are decided by the test inside that copy - they are not anyone's real
  assumption. S09-S1[anomaly] runs end to end: a real router process (`python -I -m
  mlops_factory.runtime.router`) and two real worker processes started by `ProcessLauncher` (Blue by
  the test, Green by `ReleaseController.start_experiment` under a real permit).
- fraud, forecast, recommendation, vision, nlp: a private copy of the session's trained U07 project
  (`testing.m3.shared_trained`, never retrained here) with its two frozen candidates. The workers are
  the real serving app with real prediction records under Uvicorn threads on loopback ports
  (`testing.kits.release.ThreadLauncher`), the router is the real router app (`RouterThread`); the
  experiment is activated by `abtest.online.activate` (these projects have no permits: the permit gate
  is S09-S4's).

What is checked is read back independently: the prediction events and the S06 rows in the control
database, the arm the plan's hash (`abtest.assignment.assign`, S06) gives the subject the test computes
from the record itself, and each arm's model from its candidate manifest. Fixture numbers are never
performance evidence; assertion messages carry counts, arms and codes only (no record, text, image,
customer id or label).
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import uvicorn
from typer.testing import CliRunner

from mlops_factory.abtest import online, stats
from mlops_factory.abtest.assignment import assign
from mlops_factory.abtest.cli import abtest_app
from mlops_factory.abtest.plan import ABPlan, Guardrail, PlannedValue, make_plan
from mlops_factory.abtest.store import ABStore
from mlops_factory.contracts.manifests import PredictionEvent
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.db import connect
from mlops_factory.control.ledger import Ledger
from mlops_factory.lineage.freeze import bundle_object_digest, load_candidate
from mlops_factory.paths import FactoryPaths
from mlops_factory.release.checks import get_json, wait_ready
from mlops_factory.release.controller import ControllerConfig, ReleaseController, ReleaseRefused
from mlops_factory.release.slots import ProcessLauncher
from mlops_factory.release.store import ReleaseBusy, ReleaseStore, running
from mlops_factory.runtime import router as rt
from mlops_factory.runtime.supervisor import stop_runtime
from mlops_factory.serving.app import create_app
from mlops_factory.serving.loader import LoadedCandidate, load_predictor
from mlops_factory.serving.records import PredictionStore, RecordDigester, ReleaseRef, bundle_summary_fields
from mlops_factory.serving.worker import bind_listener, build_config
from mlops_factory.testing import m3
from mlops_factory.testing.kits.approval import shared_template
from mlops_factory.testing.kits.release import (
    CASE,
    ReleaseWorld,
    RouterThread,
    ThreadLauncher,
    free_ports,
    release_world,
    start_supervisor,
)

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]

LOOPBACK = "127.0.0.1"
ALL_CASES = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
SUBJECTS = 24  # distinct subjects per case: P(all in one arm) = 2**-23


@pytest.fixture(scope="session")
def template(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return shared_template(tmp_path_factory)


# ----------------------------------------------------------------------------- helpers


def rel(candidate: str) -> str:
    return "rel-" + candidate.removeprefix("sha256:")


def human(value: float) -> PlannedValue:
    return PlannedValue(value=value, source="human")


def online_plan(
    case: str,
    control: str,
    treatment: str,
    *,
    experiment_id: str,
    now: datetime | None = None,
    fallback_limit: float = 0.1,
    salt: str = "s09-salt",
    version: int = 1,
) -> ABPlan:
    """An online plan of the case's design whose human values the test decides (inside its copy)."""
    t = now or datetime.now(UTC)
    start = t - timedelta(minutes=5)
    kind = m3_kind(case)
    return make_plan(
        experiment_id=experiment_id,
        case=case,
        salt=salt,
        starts_at=start,
        ends_at=t + timedelta(days=3),
        created_at=start,
        evidence="online",
        baseline=None if kind is None else human(0.1 if kind == "conversion" else 1.0),
        mde=None if kind is None else human(0.05 if kind == "conversion" else 0.5),
        candidates=(control, treatment),
        guardrails=[Guardrail(name="fallback_rate", max_value=human(fallback_limit))],
        version=version,
    )


def m3_kind(case: str) -> str | None:
    from mlops_factory.abtest.plan import CASE_DESIGNS

    primary = CASE_DESIGNS[case].primary
    return None if primary is None else primary.kind


def register(paths: FactoryPaths, plan: ABPlan, clock: Callable[[], datetime] | None = None) -> str:
    with ABStore.for_paths(paths, clock=clock) as store:
        return store.register_plan(plan)


def db_rows(paths: FactoryPaths, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    with closing(connect(paths.control_db)) as conn:
        return [tuple(r) for r in conn.execute(sql, args).fetchall()]


def events_of(paths: FactoryPaths, prediction_id: str) -> list[PredictionEvent]:
    rows = db_rows(
        paths,
        "SELECT event_json FROM prediction_events WHERE prediction_id LIKE ? ORDER BY seq",
        prediction_id + ".%",
    )
    return [PredictionEvent.model_validate_json(r[0]) for r in rows]


def expected_model(paths: FactoryPaths, candidate: str) -> tuple[str, int | None, str]:
    """(model id, numeric version, bundle object digest) from the candidate manifest itself."""
    m = load_candidate(paths, candidate)
    return m.model_id, m.run.mlflow_model_version, bundle_object_digest(m)


def subject_seen(unit: str, record: Mapping[str, Any], digester: RecordDigester) -> str | None:
    """The subject as the test computes it from the record (independently of `online.subject_of`)."""
    if unit == "customer":
        value = record.get("customer_id")
        return (value.strip() or None) if isinstance(value, str) else None
    if unit == "origin_day":
        return str(record["origin"])[:10]  # `YYYY-MM-DDTHH:MM:SS...Z` is UTC
    return digester.record_digest(record)


def distinct(
    records: Sequence[dict[str, Any]], unit: str, digester: RecordDigester, n: int
) -> list[dict[str, Any]]:
    """The first records of `n` distinct known subjects."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in records:
        s = subject_seen(unit, r, digester)
        if s is None or s in seen:
            continue
        seen.add(s)
        out.append(r)
        if len(out) == n:
            break
    return out


def post(
    client: httpx.Client, case: str, record: Mapping[str, Any], key: str | None = None
) -> httpx.Response:
    return client.post(
        f"/v1/{case}/predict",
        json={"records": [record]},
        headers={"Idempotency-Key": key or f"s09-{uuid.uuid4().hex}"},
    )


def wait_for(cond: Callable[[], Any], what: str, timeout: float = 60.0) -> Any:
    deadline = time.monotonic() + timeout
    while True:
        got = cond()
        if got:
            return got
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.05)


def error_of(r: httpx.Response) -> str | None:
    try:
        code = r.json().get("error")
    except ValueError:
        return None
    return code if isinstance(code, str) else None


def check_assignments_match_records(
    paths: FactoryPaths,
    plan: ABPlan,
    digest: str,
    sent: Sequence[tuple[Mapping[str, Any], httpx.Response]],
) -> Counter[str]:
    """S09-S1's check: every answer was made by the model of its subject's planned arm, and says so."""
    digester = RecordDigester.for_paths(paths)
    arms = {a.name: a for a in plan.arms}
    models = {a.name: expected_model(paths, str(a.candidate)) for a in plan.arms}
    served: Counter[str] = Counter()
    planned: dict[str, str] = {}
    for record, r in sent:
        assert r.status_code == 200, (r.status_code, error_of(r))
        subject = subject_seen(plan.unit, record, digester)
        assert subject is not None
        arm = assign(plan, subject, digest=digest).arm  # the S06 hash, computed here
        a = arms[arm]
        planned[subject] = arm
        evs = events_of(paths, r.headers["x-prediction-id"])
        assert len(evs) == 1 and evs[0].status == "ok"
        ev = evs[0]
        assert (ev.assignment.experiment_id, ev.assignment.arm) == (plan.experiment_id, arm)
        assert ev.assignment.subject_id == subject and ev.assignment.probability == a.probability
        assert (ev.release_id, ev.candidate) == (rel(str(a.candidate)), a.candidate), arm
        assert (ev.model.name, ev.model.version, ev.model.artifact_digest) == models[arm], arm
        if plan.unit == "input_digest":
            assert ev.input_ref.digest == subject  # the subject is the event's keyed record digest
        assert r.headers["x-factory-release"] == rel(str(a.candidate))
        assert r.headers["x-factory-ab-arm"] == arm and r.headers["x-factory-ab-served-arm"] == arm
        assert "x-factory-ab-fallback" not in r.headers
        assert r.json()["candidate"] == a.candidate
        served[arm] += 1
    rows = db_rows(
        paths,
        "SELECT assigned_arm, served_arm, fallback_reason FROM ab_predictions WHERE plan_digest=?",
        digest,
    )
    assert len(rows) == len(sent) and all(x == y and f is None for x, y, f in rows), len(rows)
    assigned = dict(
        db_rows(paths, "SELECT subject_id, arm FROM ab_assignments WHERE plan_digest=?", digest)  # type: ignore[arg-type]
    )
    assert assigned == planned, (len(assigned), len(planned))
    assert set(served) == {plan.control.name, plan.treatment.name}, dict(served)  # both arms got requests
    return served


# ----------------------------------------------------------------------------- in-process worlds


@dataclass
class InProc:
    """A copy of a trained project with both candidates served in-process and the real router app."""

    paths: FactoryPaths
    case: str
    control: str
    treatment: str
    launcher: ThreadLauncher
    router: RouterThread
    ports: tuple[int, int, int]
    plan: ABPlan
    digest: str
    http: httpx.Client

    def close(self) -> None:
        self.http.close()
        self.router.stop()
        self.launcher.stop_all()

    def restart_router(self) -> None:
        self.http.close()
        self.router.stop()
        self.router = RouterThread(self.paths, self.case, self.ports[2], timeout_s=60.0)
        self.http = httpx.Client(base_url=self.router.url, trust_env=False, timeout=120.0)


def in_process(tmp_path: Path, t: m3.Trained, *, salt: str = "s09-salt") -> InProc:
    proj = m3.copy_project(t, tmp_path)
    paths, case = proj.paths, t.case
    launcher = ThreadLauncher(paths, timeout_s=60.0)
    blue, green, rport = free_ports(3)
    slots = [launcher.start(case, t.baseline, blue), launcher.start(case, t.comparison, green)]
    for s in slots:
        wait_for(lambda s=s: get_json(s.upstream + "/readyz")[0] == 200, f"{case} worker ready", 300)
    rt.publish_route(
        paths,
        case=case,
        generation=0,
        release_id=rel(t.baseline),
        candidate=t.baseline,
        upstream=slots[0].upstream,
        expected_generation=None,
    )
    router = RouterThread(paths, case, rport, timeout_s=60.0)
    plan = online_plan(case, t.baseline, t.comparison, experiment_id=f"s09-{case}", salt=salt)
    digest = register(paths, plan)
    online.activate(
        paths,
        plan=plan,
        digest=digest,
        control=online.ArmBinding(
            arm="control",
            role="control",
            release_id=rel(t.baseline),
            candidate=t.baseline,
            upstream=slots[0].upstream,
        ),
        treatment=online.ArmBinding(
            arm="treatment",
            role="treatment",
            release_id=rel(t.comparison),
            candidate=t.comparison,
            upstream=slots[1].upstream,
        ),
        route_generation=0,
        permit_id=None,
        permit_digest=None,
    )
    http = httpx.Client(base_url=router.url, trust_env=False, timeout=120.0)
    return InProc(
        paths, case, t.baseline, t.comparison, launcher, router, (blue, green, rport), plan, digest, http
    )


def dev_records(paths: FactoryPaths, case: str) -> list[dict[str, Any]]:
    agent, _trusted = m3.VIEWS["dev"][case](paths)
    return [dict(r) for r in agent.values()]


# ----------------------------------------------------------------------------- process helpers


def start_router_process(paths: FactoryPaths, port: int, err: Path) -> subprocess.Popen[bytes]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")}
    env["FACTORY_PROJECT_ROOT"] = str(paths.root)
    argv = [sys.executable, "-I", "-m", "mlops_factory.runtime.router", "--case", CASE, "--port", str(port)]
    with err.open("ab") as fh:
        proc = subprocess.Popen(
            [*argv, "--record-timeout-s", "2"],
            cwd=paths.root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=fh,
            start_new_session=True,
        )
    url = f"http://{LOOPBACK}:{port}"
    deadline = time.monotonic() + 60
    while get_json(url + "/readyz")[0] != 200:
        assert proc.poll() is None, err.read_text(errors="replace")[-3000:]
        assert time.monotonic() < deadline, "router process not ready"
        time.sleep(0.05)
    return proc


def stop_process(proc: subprocess.Popen[bytes]) -> int:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    try:
        return proc.wait(30)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        return proc.wait(30)


# ----------------------------------------------------------------------------- S09-S1


def cli(root: Path, *args: str) -> Any:
    """`factory abtest ...` in this process (the project root by the environment, as the console script)."""
    out = CliRunner().invoke(abtest_app, list(args), env={"FACTORY_PROJECT_ROOT": str(root)})
    return out.exit_code, (
        json.loads(out.output) if out.output.strip().startswith("{") else out.output[-800:]
    )


def anomaly_end_to_end(template: Any, tmp_path: Path) -> None:
    """Real router process, two real worker processes (`ProcessLauncher`), a real permit; the experiment
    is started and stopped with `factory abtest online-start` / `online-stop` (the system clock decides
    the permit's validity, so the world's clock is set to now)."""
    w = release_world(template, tmp_path, router=False)
    w.approval.clock.t = datetime.now(UTC).replace(microsecond=0)
    a, b = w.candidates[0], w.candidates[1]
    launcher = ProcessLauncher(w.paths)
    (rport,) = free_ports(1)
    router: subprocess.Popen[bytes] | None = None
    started: list[Any] = []
    try:
        rec = w.record_first_release(a)
        blue = launcher.start(CASE, a, w.blue_port)
        started.append(blue)
        wait_ready(blue, case=CASE, timeout_s=300)
        rt.publish_route(
            w.paths,
            case=CASE,
            generation=rec.route_generation,
            release_id=rec.release_id,
            candidate=a,
            upstream=blue.upstream,
            expected_generation=None,
        )
        router = start_router_process(w.paths, rport, tmp_path / "router.err")
        url = f"http://{LOOPBACK}:{rport}"
        plan = online_plan(CASE, a, b, experiment_id="s09-anomaly-e2e")
        digest = register(w.paths, plan)
        shadow = tmp_path / "shadow.parquet"
        pd.DataFrame(w.records(8, offset=100)).to_parquet(shadow)
        ports = ("--router-url", url, "--blue-port", str(w.blue_port), "--green-port", str(w.green_port))
        code, res = cli(
            w.root,
            "online-start",
            "--case",
            CASE,
            "--plan",
            digest,
            "--permit",
            w.approve(b),
            "--shadow-input",
            str(shadow),
            *ports,
        )
        assert code == 0 and res["state"] == "completed", res
        assert res["detail"]["router_confirmed"] is True and res["detail"]["shadow"]["passed"] is True, res
        green = launcher.find(CASE, w.green_port)
        assert green is not None and green.candidate == b and green.started_by == "release-controller"
        started.append(green)
        with httpx.Client(base_url=url, trust_env=False, timeout=60.0) as c:
            sent = [(r, post(c, CASE, r)) for r in w.records(SUBJECTS, offset=0)]
        served = check_assignments_match_records(w.paths, plan, digest, sent)
        print(f"S09-S1[anomaly, processes]: served per arm {dict(served)}")

        # what bypasses the router, or names an arm another release serves, is refused by the workers
        digester = RecordDigester.for_paths(w.paths)
        by_arm: dict[str, Mapping[str, Any]] = {}
        for record, _ in sent:
            by_arm.setdefault(assign(plan, digester.record_digest(record), digest=digest).arm, record)
        with httpx.Client(trust_env=False, timeout=60.0) as c:
            direct = c.post(blue.upstream + "/v1/predict", json={"records": [by_arm["control"]]})
            assert direct.status_code == 409 and error_of(direct) == "assignment_required"
            for arm, upstream in (("treatment", blue.upstream), ("control", green.upstream)):
                record = by_arm[arm]
                claim = online.Claim(digest, plan.experiment_id, arm, digester.record_digest(record), 0.5)
                wrong = c.post(upstream + "/v1/predict", json={"records": [record]}, headers=claim.headers())
                assert wrong.status_code == 409 and error_of(wrong) == "assignment_mismatch", arm
        n_requests = db_rows(w.paths, "SELECT COUNT(*) FROM prediction_requests")[0][0]
        assert n_requests == SUBJECTS  # nothing was reserved for the refused requests

        code, stopped = cli(w.root, "online-stop", "--case", CASE, "--reason", "s09 e2e done", *ports)
        assert code == 0 and stopped["run_stopped"] is True and stopped["treatment_worker"] == "stopped", (
            stopped
        )
        assert not green.alive() and db_rows(w.paths, "SELECT kind FROM ab_online_stops") == [("stopped",)]
        code, status = cli(w.root, "online-status", "--case", CASE)
        assert code == 0 and status["open"] is None and status["document"]["state"] == "stopped", status
    finally:
        if router is not None:
            stop_process(router)
        report = stop_runtime(w.paths)  # `make stop`: the controller's Green is a slot record too
        w.close()
    assert all(not s.alive() for s in started), report


@pytest.mark.parametrize("case", ALL_CASES)
def test_assignment_matches_the_recorded_model_for_every_case(
    case: str, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> None:
    """S09-S1: for all 6 cases, the release, candidate and model recorded for every prediction are those
    of the arm the plan's hash assigns to the subject of its record, and both arms receive requests."""
    if case == "anomaly_demo":
        anomaly_end_to_end(request.getfixturevalue("template"), tmp_path)
        return
    world = in_process(tmp_path, m3.shared_trained(tmp_path_factory, case))
    try:
        digester = RecordDigester.for_paths(world.paths)
        records = distinct(dev_records(world.paths, case), world.plan.unit, digester, SUBJECTS)
        assert len(records) >= 12, len(records)
        sent = [(r, post(world.http, case, r)) for r in records]
        served = check_assignments_match_records(world.paths, world.plan, world.digest, sent)
        print(f"S09-S1[{case}, in-process]: {len(records)} subjects, served per arm {dict(served)}")
    finally:
        world.close()


# ----------------------------------------------------------------------------- S09-S2


def arms_of(paths: FactoryPaths, responses: Sequence[httpx.Response]) -> list[str]:
    out = []
    for r in responses:
        assert r.status_code == 200, (r.status_code, error_of(r))
        (ev,) = events_of(paths, r.headers["x-prediction-id"])
        assert ev.assignment.arm is not None
        out.append(ev.assignment.arm)
    return out


def republish(paths: FactoryPaths, case: str) -> online.ExperimentDoc:
    """The same experiment document again, as a new generation (the router reloads it)."""
    doc = online.read_experiment(paths, case)
    assert doc is not None and doc.state == "active"
    return online.publish_experiment(
        paths,
        case=case,
        state="active",
        experiment_id=doc.experiment_id,
        plan_digest=doc.plan_digest,
        arms=doc.arms,
        route_generation=doc.route_generation,
    )


def assignment_rows(paths: FactoryPaths, digest: str) -> dict[str, tuple[str, int]]:
    rows = db_rows(
        paths, "SELECT subject_id, arm, assigned_us FROM ab_assignments WHERE plan_digest=?", digest
    )
    return {s: (a, int(t)) for s, a, t in rows}


def supervisor_restart(template: Any, tmp_path: Path) -> None:
    """S09-S2 with the real runtime: a supervisor process serves the case; a deploy puts the control
    (B) on Green and the experiment's treatment (C) on Blue; `make stop` (`stop_runtime`) and a new
    supervisor start the recorded release B on Blue - the control's port moves and the treatment has no
    worker. The router (a new process) still applies the running experiment: every subject keeps its
    arm, control answers its subjects, the treatment's are answered by control as recorded fallbacks;
    nothing is refused."""
    w = release_world(template, tmp_path, router=False)
    a, b, c = w.candidates
    names = ("review", "worker", "router", "green")
    ports = dict(zip(names, free_ports(4), strict=True))
    url = f"http://{LOOPBACK}:{ports['router']}"
    sup = None
    try:
        w.record_first_release(a)
        sup = start_supervisor(w.paths, ports=ports, err=tmp_path / "sup1.err")
        sup.wait_state("running")
        ctl = ReleaseController(
            w.paths,
            ControllerConfig(
                case=CASE,
                ports=(ports["worker"], ports["green"]),
                router_url=url,
                ready_timeout_s=300,
                grace_s=5,
            ),
            launcher=ProcessLauncher(w.paths),
            clock=w.approval.clock,
        )
        dep = ctl.deploy(b, w.approve(b), shadow_records=w.records(8, offset=100))
        assert dep.state == "completed", dep.reasons
        plan = online_plan(CASE, b, c, experiment_id="s09-supervisor")
        digest = register(w.paths, plan)
        res = ctl.start_experiment(digest, w.approve(c), shadow_records=w.records(8, offset=100))
        assert res.state == "completed" and res.detail["router_confirmed"] is True, res.reasons
        before_route = rt.read_route(w.paths, CASE)
        assert before_route is not None and before_route.upstream.endswith(f":{ports['green']}")
        records = w.records(16, offset=40)
        with httpx.Client(base_url=url, trust_env=False, timeout=60.0) as http:
            first = arms_of(w.paths, [post(http, CASE, r) for r in records])
        assert set(first) == {"control", "treatment"}
        rows = assignment_rows(w.paths, digest)

        assert sup.stop() == 0
        stop_runtime(w.paths)  # `make stop`: every slot (Green's B, Blue's C) stops; the binding stays
        sup = start_supervisor(w.paths, ports=ports, err=tmp_path / "sup2.err")
        sup.wait_state("running")
        moved = rt.read_route(w.paths, CASE)
        assert (
            moved is not None
            and moved.release_id == rel(b)
            and moved.upstream.endswith(f":{ports['worker']}")
        )
        with httpx.Client(base_url=url, trust_env=False, timeout=60.0) as http:
            again = [post(http, CASE, r) for r in records]
            counts = http.get("/routez").json()["experiment"]["counts"]
        assert all(r.status_code == 200 for r in again), [(r.status_code, error_of(r)) for r in again]
        assert arms_of(w.paths, again) == first  # assignments unchanged across the restart
        for arm, r in zip(first, again, strict=True):
            assert r.headers["x-factory-release"] == rel(b) and r.headers["x-factory-ab-arm"] == arm
            fallback = r.headers.get("x-factory-ab-fallback")
            assert fallback == (online.FALLBACK_UNREACHABLE if arm == "treatment" else None), arm
        assert assignment_rows(w.paths, digest) == rows
        assert not any(k.startswith("stopped_") for k in counts), counts  # still running
        fallbacks = db_rows(
            w.paths,
            "SELECT COUNT(*) FROM ab_predictions WHERE plan_digest=? AND fallback_reason=?",
            digest,
            online.FALLBACK_UNREACHABLE,
        )
        assert fallbacks == [(first.count("treatment"),)]
    finally:
        if sup is not None and sup.alive():
            sup.stop()
        stop_runtime(w.paths)
        w.close()


@pytest.mark.parametrize("world_kind", ("anomaly-supervisor-restart", "recommendation_demo", "fraud_demo"))
def test_assignment_is_stable_across_router_restarts(
    world_kind: str, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> None:
    """S09-S2: stopping and restarting the router (anomaly: the whole runtime, which also moves the
    control's worker to another port) and reloading the experiment document (a new generation of the
    same document) never changes a subject's arm; a subject the request does not name follows the plan
    (recommendation: control, outside the experiment; fraud: refused and counted)."""
    if world_kind == "anomaly-supervisor-restart":
        supervisor_restart(request.getfixturevalue("template"), tmp_path)
        return

    case = world_kind
    world = in_process(tmp_path, m3.shared_trained(tmp_path_factory, case), salt="s09-restart")
    try:
        digester = RecordDigester.for_paths(world.paths)
        records = distinct(dev_records(world.paths, case), "customer", digester, 16)
        assert len(records) >= 8, len(records)
        first = arms_of(world.paths, [post(world.http, case, r) for r in records])
        before = assignment_rows(world.paths, world.digest)
        world.restart_router()
        republish(world.paths, case)
        again = arms_of(world.paths, [post(world.http, case, r) for r in records])
        assert again == first and set(first) == {"control", "treatment"}
        assert assignment_rows(world.paths, world.digest) == before
        expected = [
            assign(world.plan, subject_seen("customer", r, digester), digest=world.digest).arm
            for r in records
        ]
        assert first == expected

        unknown = (  # an anonymous visitor (R3: no customer, no history) / a blank customer id
            {**records[0], "customer_id": None, "history": [], "country": None}
            if case == "recommendation_demo"
            else {**records[0], "customer_id": "   "}
        )
        key = f"s09-unknown-{uuid.uuid4().hex}"
        r = post(world.http, case, unknown, key=key)
        unknown_rows = dict(
            db_rows(world.paths, "SELECT action, COUNT(*) FROM ab_unknown_subjects GROUP BY action")  # type: ignore[arg-type]
        )
        with ABStore.for_paths(world.paths) as store:
            report = store.analyse(world.digest)
        if case == "recommendation_demo":  # control_excluded: control answers, outside the experiment
            assert r.status_code == 200, (r.status_code, error_of(r))
            assert r.headers["x-factory-release"] == rel(world.control)
            (ev,) = events_of(world.paths, r.headers["x-prediction-id"])
            assert (ev.assignment.experiment_id, ev.assignment.arm) == (world.plan.experiment_id, "control")
            assert ev.assignment.subject_id is None and ev.assignment.probability is None
            assert ev.release_id == rel(world.control)
            ab_rows = db_rows(
                world.paths,
                "SELECT COUNT(*) FROM ab_predictions WHERE prediction_id=?",
                r.headers["x-prediction-id"],
            )
            assert ab_rows == [(0,)]  # not part of the experiment's records
            assert unknown_rows == {"served_control": 1}
            assert (report.unknown_subject_requests, report.refused_unknown_subjects) == (1, 0)
        else:  # refuse: no prediction at all, counted without an id
            assert r.status_code == 422 and error_of(r) == "unknown_subject"
            assert db_rows(
                world.paths, "SELECT COUNT(*) FROM prediction_requests WHERE idempotency_key=?", key
            ) == [(0,)]
            assert unknown_rows == {"refused": 1}
            assert (report.unknown_subject_requests, report.refused_unknown_subjects) == (1, 1)
        assert sum(a.assigned_subjects for a in report.arms) == len(records)
    finally:
        world.close()


# ----------------------------------------------------------------------------- S09-S3 (virtual clock)

OFFSET_S = 2 * 86400.0  # the run lies in the system clock's past (S06's way to run on a virtual clock)


def vtime() -> float:
    return time.time() - OFFSET_S


def vclock() -> datetime:
    return datetime.fromtimestamp(vtime(), UTC)


class ClockedWorker:
    """The real serving app and prediction records on a loopback port, on the virtual clock."""

    def __init__(self, paths: FactoryPaths, loaded: LoadedCandidate, port: int) -> None:
        self.port = port
        self.candidate = loaded.candidate
        release = ReleaseRef.single(
            loaded.predictor.info,
            artifact_digest=loaded.object_digest,
            bundle=loaded.object_digest,
            summary_fields=bundle_summary_fields(loaded.bundle_dir),
        )
        self.store = PredictionStore.open(paths.control_db, release, clock=vtime)
        app = create_app(loaded.predictor, recorder=self.store, warm_up=False)
        self.sock = bind_listener(LOOPBACK, port)
        self.server = uvicorn.Server(build_config(app, LOOPBACK, port, log_level="warning"))
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.sock]}, name=f"s09-worker-{port}", daemon=True
        )
        self.thread.start()
        wait_for(lambda: get_json(self.upstream + "/readyz")[0] == 200, "worker ready")

    @property
    def upstream(self) -> str:
        return f"http://{LOOPBACK}:{self.port}"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(30)
        self.sock.close()
        self.store.close()


class ClockedRouter:
    """The real router app whose experiment records use the virtual clock."""

    def __init__(self, paths: FactoryPaths, port: int) -> None:
        self.port = port
        self.records = rt.RouterRecords(paths.control_db, CASE, timeout_s=2.0)
        self.table = rt.RouteTable(rt.route_path(paths, CASE), CASE)
        self.ab = online.RouterExperiments(
            online.experiment_path(paths, CASE), CASE, db_path=paths.control_db, timeout_s=2.0, clock=vclock
        )
        app = rt.create_app(self.table, records=self.records, experiments=self.ab)
        self.sock = rt.bind_listener(port)
        config = uvicorn.Config(
            app, host=LOOPBACK, port=port, lifespan="on", log_level="warning", access_log=False
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.sock]}, name=f"s09-router-{port}", daemon=True
        )
        self.thread.start()
        wait_for(lambda: get_json(self.url + "/livez")[0] == 200, "router up")

    @property
    def url(self) -> str:
        return f"http://{LOOPBACK}:{self.port}"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(30)
        self.sock.close()
        self.records.close()
        self.ab.close()


def set_kill_switch(paths: FactoryPaths, on: bool) -> None:
    with Ledger(paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "1" if on else "0", actor="operator", reason="s09 kill switch test")


def test_failed_treatment_falls_back_and_is_visible(template: Any, tmp_path: Path) -> None:
    """S09-S3: when the treatment's worker stops, control answers its subjects and the fallback is
    recorded with the original assignment unchanged (ITT); the kill switch sends all traffic to control
    the same way. S06's analysis of these online records shows the fallback guardrail and the lost
    exposures, and its SRM check runs on the recorded assignments (ITT: no SRM), while counting by the
    arm that answered would have shown a sample ratio mismatch. The router passes no answer of a process
    that is not the routed release's worker (S08's review): outside an experiment it answers 503, a
    wrong worker on the treatment's port makes control answer as a fallback."""
    w = release_world(template, tmp_path, router=False)
    a, b, other = w.candidates
    blue_port, green_port, rport = free_ports(3)
    loaded = {c: load_predictor(w.paths, c, warmup=True) for c in (a, b, other)}
    control = ClockedWorker(w.paths, loaded[a], blue_port)
    treatment: ClockedWorker | None = ClockedWorker(w.paths, loaded[b], green_port)
    router: ClockedRouter | None = None
    try:
        # a route naming release b on the port where a's worker answers: never passed under b's name
        rt.publish_route(
            w.paths,
            case=CASE,
            generation=0,
            release_id=rel(b),
            candidate=b,
            upstream=control.upstream,
            expected_generation=None,
        )
        router = ClockedRouter(w.paths, rport)
        with httpx.Client(base_url=router.url, trust_env=False, timeout=60.0) as c0:
            wrong = post(c0, CASE, w.records(1, offset=0)[0])
        assert wrong.status_code == 503 and error_of(wrong) == "upstream_mismatch"
        assert "predictions" not in wrong.json() and wrong.headers["x-factory-release"] == rel(b)
        rt.publish_route(
            w.paths,
            case=CASE,
            generation=1,
            release_id=rel(a),
            candidate=a,
            upstream=control.upstream,
            expected_generation=0,
        )
        plan = online_plan(CASE, a, b, experiment_id="s09-fallback", now=vclock(), fallback_limit=0.05)
        digest = register(w.paths, plan, clock=vclock)
        online.activate(
            w.paths,
            plan=plan,
            digest=digest,
            control=online.ArmBinding(
                arm="control", role="control", release_id=rel(a), candidate=a, upstream=control.upstream
            ),
            treatment=online.ArmBinding(
                arm="treatment", role="treatment", release_id=rel(b), candidate=b, upstream=treatment.upstream
            ),
            route_generation=1,
            permit_id=None,
            permit_digest=None,
            clock=vclock,
        )
        digester = RecordDigester.for_paths(w.paths)
        first = w.records(60, offset=0)
        later = w.records(60, offset=60)
        arm_of = {id(r): assign(plan, digester.record_digest(r), digest=digest).arm for r in [*first, *later]}
        c = httpx.Client(base_url=router.url, trust_env=False, timeout=60.0)
        try:

            def expose(resp: httpx.Response) -> None:
                pid = resp.headers["x-prediction-id"]
                body = {"exposure_id": f"exp-{pid}", "prediction_id": pid, "shown": True, "reason": None}
                e = c.post(f"/v1/{CASE}/exposures", json=body)
                assert e.status_code == 201, (e.status_code, error_of(e))

            # (1) both arms answer; every prediction is shown (exposure recorded)
            phase1 = [(r, post(c, CASE, r)) for r in first]
            for r, resp in phase1:
                assert resp.status_code == 200 and "x-factory-ab-fallback" not in resp.headers
                assert resp.headers["x-factory-ab-served-arm"] == arm_of[id(r)]
                expose(resp)
            before = assignment_rows(w.paths, digest)

            # (2) the treatment's worker stops: control answers its subjects (fallback), assignments unchanged
            treatment.stop()
            treatment = None
            phase2 = [(r, post(c, CASE, r)) for r in [*first, *later]]
            fallbacks = Counter[str]()
            for r, resp in phase2:
                assert resp.status_code == 200, (resp.status_code, error_of(resp))
                assert resp.headers["x-factory-release"] == rel(a)  # control answered every request
                (ev,) = events_of(w.paths, resp.headers["x-prediction-id"])
                assert ev.assignment.arm == arm_of[id(r)] and ev.release_id == rel(a)  # ITT: never rewritten
                if arm_of[id(r)] == "treatment":
                    fallbacks[online.FALLBACK_UNREACHABLE] += 1
                    assert resp.headers["x-factory-ab-fallback"] == online.FALLBACK_UNREACHABLE
                    assert resp.headers["x-factory-ab-served-arm"] == "control"
                else:
                    expose(resp)  # the fallback answers' exposures are lost (never recorded)
            after = assignment_rows(w.paths, digest)
            assert {s: v for s, v in after.items() if s in before} == before
            assert len(after) == len(before) + len(later)

            # (3) kill switch: all traffic to control, also with the treatment's worker back
            treatment = ClockedWorker(w.paths, loaded[b], green_port)
            t_subjects = [r for r in first if arm_of[id(r)] == "treatment"][:6]
            set_kill_switch(w.paths, True)
            time.sleep(1.2)  # the router reads the switch at most every second
            killed = [post(c, CASE, r) for r in t_subjects]
            assert all(
                k.status_code == 200
                and k.headers["x-factory-release"] == rel(a)
                and k.headers["x-factory-ab-fallback"] == online.FALLBACK_KILL_SWITCH
                for k in killed
            ), [k.status_code for k in killed]
            fallbacks[online.FALLBACK_KILL_SWITCH] += len(killed)
            set_kill_switch(w.paths, False)
            time.sleep(1.2)
            back = [post(c, CASE, r) for r in t_subjects]
            assert all(k.status_code == 200 and k.headers["x-factory-release"] == rel(b) for k in back), [
                k.status_code for k in back
            ]
            for k in back:
                expose(k)

            # (4) another worker (candidate `other`) on the treatment's port: never passed as treatment
            treatment.stop()
            treatment = ClockedWorker(w.paths, loaded[other], green_port)
            stranger = [post(c, CASE, r) for r in t_subjects]
            assert all(
                k.status_code == 200
                and k.headers["x-factory-release"] == rel(a)
                and k.json()["candidate"] == a
                and k.headers["x-factory-ab-fallback"] == online.FALLBACK_UNIDENTIFIED
                for k in stranger
            ), [k.status_code for k in stranger]
            fallbacks[online.FALLBACK_UNIDENTIFIED] += len(stranger)
            refused = c.get("/routez").json()["answers_refused"]
            assert refused == {
                "upstream_mismatch": 1,
                "fallback:treatment_unreachable": fallbacks[online.FALLBACK_UNREACHABLE],
                "fallback:upstream_mismatch": len(stranger),
            }, refused
        finally:
            c.close()

        rows = db_rows(
            w.paths,
            "SELECT assigned_arm, served_arm, fallback_reason FROM ab_predictions WHERE plan_digest=?",
            digest,
        )
        recorded = Counter(f for x, y, f in rows if (x, y) == ("treatment", "control"))
        assert recorded == fallbacks, (recorded, fallbacks)
        assert not any(x == "control" and y != "control" for x, y, _ in rows)
        assert not any(f is not None and x == y for x, y, f in rows)
        n_fallback = sum(fallbacks.values())

        # S06's analysis of these records, once the outcome window of every prediction has passed
        with closing(connect(w.paths.control_db)) as conn:
            report = ABStore(conn, clock=lambda: vclock() + timedelta(hours=25)).analyse(digest)
        t_arm = next(x for x in report.arms if x.arm == "treatment")
        c_arm = next(x for x in report.arms if x.arm == "control")
        assert t_arm.fallback_predictions == n_fallback and c_arm.fallback_predictions == 0
        assert t_arm.exposure_missing == n_fallback and c_arm.exposure_missing == 0
        assert {"guardrail_exceeded.fallback_rate", "unexplained_exposure_loss"} <= set(report.reasons)
        assert report.verdict == "invalid" and report.primary is None
        hashed = Counter(arm_of[id(r)] for r in [*first, *later])
        assert (c_arm.assigned_subjects, t_arm.assigned_subjects) == (hashed["control"], hashed["treatment"])
        assert report.srm.tested and not report.srm.mismatch  # ITT: the recorded assignment is the plan's
        by_served = Counter(y for _, y, _ in rows)
        shares = (plan.control.probability, plan.treatment.probability)
        _, p_served = stats.srm_test(by_served["control"], by_served["treatment"], shares)
        assert p_served < plan.srm_alpha  # had the fallback rewritten the arm, SRM would show
        print(
            f"S09-S3: fallbacks {dict(fallbacks)} of {t_arm.predictions} treatment predictions; reasons "
            f"{report.reasons}; SRM p (assigned) {report.srm.p_value:.3g}, p (served) {p_served:.3g}"
        )
    finally:
        if router is not None:
            router.stop()
        control.stop()
        if treatment is not None:
            treatment.stop()
        w.close()


# ----------------------------------------------------------------------------- S09-S4


@pytest.fixture
def rw(template: Any, tmp_path: Path) -> Iterator[ReleaseWorld]:
    w = release_world(template, tmp_path)
    try:
        yield w
    finally:
        w.close()


def experiment_state(w: ReleaseWorld, digest: str) -> tuple[Any, ...]:
    doc = online.read_experiment(w.paths, CASE)
    return (
        None if doc is None else (doc.generation, doc.state),
        db_rows(w.paths, "SELECT state FROM ab_runs WHERE plan_digest=?", digest),
        db_rows(w.paths, "SELECT plan_digest FROM ab_online_runs"),
        list(w.launcher.started),
    )


def test_experiment_needs_a_permit_and_blocks_releases_while_active(rw: ReleaseWorld) -> None:
    """S09-S4: an experiment starts only with a fixed plan, a valid permit for the treatment's candidate
    and both arms ready, and never while another release operation runs; refusals start nothing. While
    it runs, deploy and rollback are refused; the guard's (pre-authorised) rollback stops it first, as
    an emergency stop recorded `stopped`, whose analysis is inconclusive."""
    a, b, c = rw.candidates
    rw.establish_blue(a)
    ctl = rw.controller()
    dep = ctl.deploy(b, rw.approve(b), shadow_records=rw.records(8))
    assert dep.state == "completed", dep.reasons
    route = rt.read_route(rw.paths, CASE)
    assert (
        route is not None
        and route.release_id == rel(b)
        and [r.release_id for r in route.retained] == [rel(a)]
    )

    plan = online_plan(CASE, b, c, experiment_id="s09-gate")
    digest = register(rw.paths, plan)
    pending = make_plan(
        experiment_id="s09-pending",
        case=CASE,
        salt="s09-pending",
        starts_at=plan.starts_at,
        ends_at=plan.ends_at,
        created_at=plan.created_at,
        candidates=(b, c),
    )
    pending_digest = register(rw.paths, pending)
    stale = online_plan(CASE, a, c, experiment_id="s09-stale")  # control is not the current release
    stale_digest = register(rw.paths, stale)
    permit_c = rw.approve(c)
    shadow = rw.records(8, offset=60)
    nothing = experiment_state(rw, digest)

    def refused(dig: str, permit: str, why: str) -> None:
        with pytest.raises(ReleaseRefused) as exc:
            ctl.start_experiment(dig, permit, shadow_records=shadow)
        assert why in str(exc.value), str(exc.value)[:400]
        assert experiment_state(rw, digest) == nothing  # no worker, document, run or binding

    refused("sha256:" + "0" * 64, permit_c, "no fixed plan")
    refused(pending_digest, permit_c, "pending")
    refused(stale_digest, permit_c, "control arm is not the current release")
    refused(digest, rw.approve(a), "permit refused for the treatment")  # a permit for another candidate
    revoked = rw.approve(c)
    rw.revoke(revoked)
    refused(digest, revoked, "permit refused for the treatment")
    tok = uuid.uuid4().hex
    with running(tok), ReleaseStore(rw.paths) as store:
        held = store.begin(
            case=CASE,
            kind="reconcile",
            candidate=b,
            to_release=rel(b),
            from_release=rel(b),
            from_generation=route.generation,
            permit_id=None,
            token=tok,
        )
        with pytest.raises(ReleaseBusy):
            ctl.start_experiment(digest, permit_c, shadow_records=shadow)
        store.advance(held.op_id, tok, "aborted", reason="s09: an operation held by the test")
    assert experiment_state(rw, digest) == nothing

    # the treatment's worker never becomes ready: aborted, its worker stopped, no experiment
    rw.launcher.prepare[c] = lambda f: setattr(f, "fail_warmup", True)
    failed = ctl.start_experiment(digest, permit_c, shadow_records=shadow)
    assert failed.state == "aborted" and "GreenUnhealthy" in failed.reasons[0], failed.reasons
    rw.launcher.prepare.pop(c)
    assert db_rows(rw.paths, "SELECT COUNT(*) FROM ab_runs WHERE plan_digest=?", digest) == [(0,)]
    assert online.read_experiment(rw.paths, CASE) is None
    assert get_json(f"http://{LOOPBACK}:{rw.blue_port}/readyz")[0] == 0  # nothing listens on the slot

    res = ctl.start_experiment(digest, permit_c, shadow_records=shadow)
    assert res.state == "completed" and res.detail.get("router_confirmed") is True, res.reasons
    doc = online.read_experiment(rw.paths, CASE)
    assert doc is not None and doc.state == "active" and doc.control.release_id == rel(b)
    assert doc.treatment.release_id == rel(c) and doc.treatment.upstream.endswith(f":{rw.blue_port}")
    route = rt.read_route(rw.paths, CASE)
    assert route is not None and route.release_id == rel(b) and route.retained == ()  # a retired for c
    binding = db_rows(
        rw.paths, "SELECT permit_id, permit_digest FROM ab_online_runs WHERE plan_digest=?", digest
    )
    assert binding[0][0] == permit_c and binding[0][1] is not None
    with ReleaseStore(rw.paths) as store:
        assert permit_c not in {u["permit_id"] for u in store.permit_uses()}  # checked, not used up
    with httpx.Client(base_url=rw.router.url, trust_env=False, timeout=60.0) as http:  # type: ignore[union-attr]
        answered = Counter(
            post(http, CASE, r).headers.get("x-factory-release") for r in rw.records(20, offset=100)
        )
    assert set(answered) == {rel(b), rel(c)}, dict(answered)

    with ReleaseStore(rw.paths) as store:
        ops_before = len(store.operations(CASE))
    with pytest.raises(ReleaseRefused) as exc:
        ctl.deploy(c, rw.approve(c), shadow_records=rw.records(8))
    assert "A/B experiment" in str(exc.value)
    with pytest.raises(ReleaseRefused) as exc:
        ctl.rollback(reason="a human rollback while the experiment runs")
    assert "A/B experiment" in str(exc.value)
    with ReleaseStore(rw.paths) as store:
        assert len(store.operations(CASE)) == ops_before  # nothing started
    assert rt.read_route(rw.paths, CASE) == route

    # the guard's rollback (pre-authorised): the control's worker fails; the experiment stops first
    slot_b = rw.launcher.slot_of(b)
    assert slot_b is not None
    slot_b.kill()
    guard = ctl.guard(dep.op_id or "", window_s=60, poll_s=0.1)
    assert guard.rolled_back and guard.rollback is not None and guard.rollback.state == "completed", (
        guard.reason
    )
    stop = db_rows(rw.paths, "SELECT kind FROM ab_online_stops WHERE plan_digest=?", digest)
    assert stop == [("emergency",)]
    assert [
        s for (s,) in db_rows(rw.paths, "SELECT state FROM ab_runs WHERE plan_digest=? ORDER BY seq", digest)
    ] == [
        "started",
        "stopped",
    ]
    doc = online.read_experiment(rw.paths, CASE)
    assert doc is not None and doc.state == "stopped" and doc.stop_kind == "emergency"
    with ABStore.for_paths(rw.paths) as ab:
        report = ab.analyse(digest)
    assert report.verdict == "inconclusive" and "stopped_early" in report.reasons and report.primary is None
    route = rt.read_route(rw.paths, CASE)
    assert route is not None and route.release_id == rel(a)
    with httpx.Client(base_url=rw.router.url, trust_env=False, timeout=60.0) as http:  # type: ignore[union-attr]
        after = post(http, CASE, rw.records(1, offset=0)[0])
    assert after.status_code == 200 and after.headers["x-factory-release"] == rel(a)
    assert "x-factory-ab-arm" not in after.headers  # outside any experiment now


# ----------------------------------------------------------------------------- S09-S5


def test_exposure_and_outcome_are_recorded_apart_from_predictions(rw: ReleaseWorld) -> None:
    """S09-S5: exposures (shown, or not shown with a reason) and outcomes are taken by the router apart
    from generating predictions, written through S06's store; identical resends are not stored twice,
    a conflicting duplicate and an unknown prediction id are refused."""
    a, b, _ = rw.candidates
    rw.establish_blue(a)
    assert rw.router is not None
    http = httpx.Client(base_url=rw.router.url, trust_env=False, timeout=60.0)
    try:
        outside = post(http, CASE, rw.records(1, offset=110)[0])  # before the experiment
        assert outside.status_code == 200
        plan = online_plan(CASE, a, b, experiment_id="s09-intake")
        digest = register(rw.paths, plan)
        res = rw.controller().start_experiment(digest, rw.approve(b), shadow_records=rw.records(8, offset=60))
        assert res.state == "completed", res.reasons
        preds = [post(http, CASE, r) for r in rw.records(10, offset=0)]
        assert all(p.status_code == 200 for p in preds)
        pids = [p.headers["x-prediction-id"] for p in preds]
        count = lambda table: db_rows(rw.paths, f"SELECT COUNT(*) FROM {table}")[0][0]  # noqa: E731
        n_requests = count("prediction_requests")
        assert (count("ab_predictions"), count("ab_exposures"), count("ab_outcomes")) == (10, 0, 0)

        def send(kind: str, body: Any, content_type: str = "application/json") -> httpx.Response:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            return http.post(f"/v1/{CASE}/{kind}", content=data, headers={"Content-Type": content_type})

        shown = {"exposure_id": "exp-1", "prediction_id": pids[0], "shown": True, "reason": None}
        assert send("exposures", shown).status_code == 201
        again = send("exposures", shown)
        assert again.status_code == 200 and again.json()["status"] == "replayed"
        conflict = send("exposures", {**shown, "shown": False, "reason": "not_rendered"})
        assert conflict.status_code == 409 and error_of(conflict) == "duplicate_exposure"
        second = send("exposures", {**shown, "exposure_id": "exp-2"})  # one exposure per prediction
        assert second.status_code == 409 and error_of(second) == "duplicate_exposure"
        hidden = {"exposure_id": "exp-3", "prediction_id": pids[1], "shown": False, "reason": "not_rendered"}
        assert send("exposures", hidden).status_code == 201
        for bad, status, code in (
            ({**shown, "exposure_id": "exp-4", "prediction_id": "pa-unknown"}, 404, "unknown_prediction"),
            (
                {**shown, "exposure_id": "exp-5", "prediction_id": outside.headers["x-prediction-id"]},
                404,
                "unknown_prediction",
            ),
            (
                {**hidden, "exposure_id": "exp-6", "prediction_id": pids[2], "reason": None},
                422,
                "invalid_exposure",
            ),
            ({**shown, "extra": 1}, 422, "invalid_exposure"),
        ):
            got = send("exposures", bad)
            assert (got.status_code, error_of(got)) == (status, code)
        assert send("exposures", b"{not json").status_code == 400
        assert send("exposures", shown, content_type="text/plain").status_code == 415
        assert http.post("/v1/nlp/exposures", json=shown).status_code == 404

        when = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        outcome = {"outcome_id": "out-1", "prediction_id": pids[0], "value": 0.25, "event_at": when}
        first = send("outcomes", outcome)
        assert first.status_code == 201 and first.json()["status"] == "recorded"
        resend = send("outcomes", outcome)
        assert resend.status_code == 200 and resend.json()["status"] == "replayed"
        assert count("ab_outcomes") == 1
        unknown = send("outcomes", {**outcome, "outcome_id": "out-2", "prediction_id": "pa-unknown"})
        assert unknown.status_code == 404 and error_of(unknown) == "unknown_prediction"
        future = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        late = send("outcomes", {**outcome, "outcome_id": "out-3", "event_at": future})
        assert late.status_code == 422
        for bad in ({**outcome, "value": "x"}, {**outcome, "value": float("inf")}, {"outcome_id": "out-4"}):
            got = send("outcomes", json.dumps(bad, allow_nan=True).encode())
            assert got.status_code in (400, 422), got.status_code
        dup = send("outcomes", {**outcome, "value": 0.75})
        assert dup.status_code == 409 and error_of(dup) == "duplicate_outcome"

        # generating predictions and taking exposures/outcomes are separate records
        assert count("prediction_requests") == n_requests  # the intake made no prediction
        assert (count("ab_predictions"), count("ab_exposures"), count("ab_outcomes")) == (10, 2, 2)
        with ABStore.for_paths(rw.paths) as store:
            report = store.analyse(digest)
        assert sum(x.predictions for x in report.arms) == 10
        assert sum(x.shown_predictions for x in report.arms) == 1
        assert sum(x.not_shown_explained for x in report.arms) == 1
        assert sum(x.exposure_pending for x in report.arms) == 8  # not yet due: the window is open
        assert report.outcomes.duplicate_ids == 1 and "duplicate_outcomes" in report.reasons
        assert report.verdict == "invalid" and report.primary is None

        # the planned stop: the run and binding end, the treatment's worker is drained and stopped
        stopped = rw.controller().stop_experiment(reason="s09 intake test done")
        assert stopped["stopped"]["plan_digest"] == digest and stopped["run_stopped"] is True
        assert stopped["treatment_worker"] == "stopped" and stopped["router_confirmed_s"] is not None
        assert db_rows(rw.paths, "SELECT kind FROM ab_online_stops") == [("stopped",)]
        status = CliRunner().invoke(
            abtest_app, ["online-status", "--case", CASE], env={"FACTORY_PROJECT_ROOT": str(rw.root)}
        )
        assert status.exit_code == 0, status.output[-400:]
        shown_status = json.loads(status.output)
        assert shown_status["open"] is None and shown_status["running"] is False
        assert shown_status["document"]["state"] == "stopped"
        plain = post(http, CASE, rw.records(1, offset=111)[0])  # served outside any experiment now
        assert plain.status_code == 200 and "x-factory-ab-arm" not in plain.headers
    finally:
        http.close()


# ------------------------------------------------------------------------ review regressions (2026-11-17)


@dataclass
class Bound:
    """An anomaly world with in-process workers and router on the virtual clock and a running experiment."""

    w: ReleaseWorld
    loaded: dict[str, LoadedCandidate]
    workers: dict[str, ClockedWorker]
    router: ClockedRouter
    plan: ABPlan
    digest: str
    http: httpx.Client
    ports: list[int]

    def close(self) -> None:
        self.http.close()
        self.router.stop()
        for worker in self.workers.values():
            with contextlib.suppress(Exception):
                worker.stop()
        self.w.close()


def bound_world(template: Any, tmp_path: Path, *, experiment_id: str = "s09-review") -> Bound:
    w = release_world(template, tmp_path, router=False)
    a, b, _ = w.candidates
    blue, green, rport, spare = free_ports(4)
    loaded = {c: load_predictor(w.paths, c, warmup=True) for c in (a, b)}
    workers = {
        "control": ClockedWorker(w.paths, loaded[a], green),
        "treatment": ClockedWorker(w.paths, loaded[b], blue),
    }
    rt.publish_route(
        w.paths,
        case=CASE,
        generation=0,
        release_id=rel(a),
        candidate=a,
        upstream=workers["control"].upstream,
        expected_generation=None,
    )
    plan = online_plan(CASE, a, b, experiment_id=experiment_id, now=vclock())
    digest = register(w.paths, plan, clock=vclock)
    activate_bound(w, plan, digest, workers["control"].upstream, workers["treatment"].upstream, 0)
    router = ClockedRouter(w.paths, rport)
    http = httpx.Client(base_url=router.url, trust_env=False, timeout=60.0)
    return Bound(w, loaded, workers, router, plan, digest, http, [blue, green, rport, spare])


def activate_bound(
    w: ReleaseWorld, plan: ABPlan, digest: str, control: str, treatment: str, generation: int
) -> online.ExperimentDoc:
    a, b = plan.control.candidate, plan.treatment.candidate
    assert a is not None and b is not None
    return online.activate(
        w.paths,
        plan=plan,
        digest=digest,
        control=online.ArmBinding(
            arm="control", role="control", release_id=rel(a), candidate=a, upstream=control
        ),
        treatment=online.ArmBinding(
            arm="treatment", role="treatment", release_id=rel(b), candidate=b, upstream=treatment
        ),
        route_generation=generation,
        permit_id=None,
        permit_digest=None,
        clock=vclock,
    )


def stops(paths: FactoryPaths) -> list[tuple[Any, ...]]:
    return db_rows(paths, "SELECT plan_digest, kind FROM ab_online_stops ORDER BY at_us")


def test_review_router_converges_instead_of_refusing(
    template: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review item 1: the control's worker moving to the treatment's old port (a runtime restart after a
    deploy) never turns the case into 409s - arms are identified by release, the treatment's subjects are
    answered by control as fallbacks. A running binding the router cannot apply (its document names
    another plan, here another started run) is stopped as `inconsistent` with nothing written into that
    other run, and the request is served. Activation never leaves a binding behind a failed publication,
    and a failed commit leaves a stopped document."""
    bw = bound_world(template, tmp_path)
    w, plan, digest = bw.w, bw.plan, bw.digest
    try:
        digester = RecordDigester.for_paths(w.paths)
        records = w.records(12, offset=0)
        arms = [assign(plan, digester.record_digest(r), digest=digest).arm for r in records]
        assert set(arms) == {"control", "treatment"}
        assert all(post(bw.http, CASE, r).status_code == 200 for r in records)

        # (A) restart: both workers stop; the control's release comes back on the treatment's old port
        old_treatment_upstream = bw.workers["treatment"].upstream
        for worker in bw.workers.values():
            worker.stop()
        bw.workers = {"control": ClockedWorker(w.paths, bw.loaded[str(plan.control.candidate)], bw.ports[0])}
        assert bw.workers["control"].upstream == old_treatment_upstream
        rt.publish_route(
            w.paths,
            case=CASE,
            generation=1,
            release_id=rel(str(plan.control.candidate)),
            candidate=str(plan.control.candidate),
            upstream=bw.workers["control"].upstream,
            expected_generation=0,
        )
        again = [post(bw.http, CASE, r) for r in records]
        assert [r.status_code for r in again] == [200] * len(records), [error_of(r) for r in again]
        for arm, r in zip(arms, again, strict=True):
            assert r.headers["x-factory-ab-arm"] == arm and r.headers["x-factory-release"] == rel(
                str(plan.control.candidate)
            )
            assert r.headers.get("x-factory-ab-fallback") == (
                online.FALLBACK_UNREACHABLE if arm == "treatment" else None
            )
        assert stops(w.paths) == []  # still running: nothing needed stopping

        # (B) the document names another started run: the binding is stopped, the other run untouched
        other = online_plan(
            CASE,
            str(plan.control.candidate),
            str(plan.treatment.candidate),
            experiment_id="s09-other",
            now=vclock(),
            salt="other",
        )
        other_digest = register(w.paths, other, clock=vclock)
        with ABStore.for_paths(w.paths, clock=vclock) as store:
            store.start(other_digest)
        doc = online.read_experiment(w.paths, CASE)
        assert doc is not None
        online.publish_experiment(
            w.paths,
            case=CASE,
            state="active",
            experiment_id=other.experiment_id,
            plan_digest=other_digest,
            arms=doc.arms,
            route_generation=doc.route_generation,
        )
        served = post(bw.http, CASE, records[0])
        assert served.status_code == 200 and "x-factory-ab-arm" not in served.headers
        assert stops(w.paths) == [(digest, "inconsistent")]
        assert db_rows(w.paths, "SELECT COUNT(*) FROM ab_assignments WHERE plan_digest=?", other_digest) == [
            (0,)
        ]
        assert [
            s
            for (s,) in db_rows(w.paths, "SELECT state FROM ab_runs WHERE plan_digest=? ORDER BY seq", digest)
        ] == [
            "started",
            "stopped",
        ]
        assert bw.http.get("/routez").json()["experiment"]["counts"].get("stopped_inconsistent") == 1

        # (C) activation: a failed publication leaves no binding; a failed commit leaves a stopped document
        nxt = online_plan(
            CASE,
            str(plan.control.candidate),
            str(plan.treatment.candidate),
            experiment_id="s09-next",
            now=vclock(),
            salt="next",
        )
        nxt_digest = register(w.paths, nxt, clock=vclock)
        upstream = bw.workers["control"].upstream
        real_publish = online.publish_experiment

        def fail_publish(*args: Any, **kw: Any) -> Any:
            raise OSError("disk full (simulated)")

        monkeypatch.setattr(online, "publish_experiment", fail_publish)
        with pytest.raises(OSError):
            activate_bound(w, nxt, nxt_digest, upstream, f"http://{LOOPBACK}:{bw.ports[3]}", 1)
        monkeypatch.setattr(online, "publish_experiment", real_publish)
        with closing(connect(w.paths.control_db)) as conn:
            assert online.open_binding(conn, CASE) is None
        assert db_rows(w.paths, "SELECT COUNT(*) FROM ab_runs WHERE plan_digest=?", nxt_digest) == [(0,)]

        def fail_commit(*args: Any, **kw: Any) -> Any:
            raise sqlite3.OperationalError("database is locked (simulated)")

        monkeypatch.setattr(ABStore, "start_in", fail_commit)
        with pytest.raises(sqlite3.OperationalError):
            activate_bound(w, nxt, nxt_digest, upstream, f"http://{LOOPBACK}:{bw.ports[3]}", 1)
        monkeypatch.undo()
        with closing(connect(w.paths.control_db)) as conn:
            assert online.open_binding(conn, CASE) is None
        left = online.read_experiment(w.paths, CASE)
        assert left is not None and (left.plan_digest, left.state, left.stop_kind) == (
            nxt_digest,
            "stopped",
            "start_failed",
        )
        plain = post(bw.http, CASE, records[1])
        assert plain.status_code == 200 and "x-factory-ab-arm" not in plain.headers
    finally:
        bw.close()


def test_review_worker_refuses_stale_and_forged_claims(template: Any, tmp_path: Path) -> None:
    """Review item 2: a worker takes a claim only for the case's running plan and only with one of the
    router's fallback reasons; a claim of a stopped plan (sent straight to the worker) is refused
    (`assignment_stale`) and records nothing."""
    bw = bound_world(template, tmp_path)
    w, plan, digest = bw.w, bw.plan, bw.digest
    try:
        digester = RecordDigester.for_paths(w.paths)
        records = w.records(20, offset=0)
        by_arm: dict[str, dict[str, Any]] = {}
        for r in records:
            by_arm.setdefault(assign(plan, digester.record_digest(r), digest=digest).arm, r)
        for r in by_arm.values():
            assert post(bw.http, CASE, r).status_code == 200  # the subjects' assignments are recorded
        control = httpx.Client(base_url=bw.workers["control"].upstream, trust_env=False, timeout=60.0)
        try:
            t_rec = by_arm["treatment"]
            forged = online.Claim(
                digest, plan.experiment_id, "treatment", digester.record_digest(t_rec), 0.5, "made_up_reason"
            )
            r = control.post("/v1/predict", json={"records": [t_rec]}, headers=forged.headers())
            assert r.status_code == 409 and error_of(r) == "assignment_mismatch"
            fallback_rows = db_rows(
                w.paths, "SELECT COUNT(*) FROM ab_predictions WHERE fallback_reason IS NOT NULL"
            )
            assert fallback_rows == [(0,)]

            online.deactivate(w.paths, CASE, kind="stopped", reason="s09 review", clock=vclock)
            p2 = online_plan(
                CASE,
                str(plan.control.candidate),
                str(plan.treatment.candidate),
                experiment_id="s09-p2",
                now=vclock(),
                salt="p2",
            )
            d2 = register(w.paths, p2, clock=vclock)
            activate_bound(w, p2, d2, bw.workers["control"].upstream, bw.workers["treatment"].upstream, 0)
            n_before = db_rows(w.paths, "SELECT COUNT(*) FROM prediction_requests")
            c_rec = by_arm["control"]
            stale = online.Claim(digest, plan.experiment_id, "control", digester.record_digest(c_rec), 0.5)
            r = control.post("/v1/predict", json={"records": [c_rec]}, headers=stale.headers())
            assert r.status_code == 409 and error_of(r) == "assignment_stale"
            r = control.post("/v1/predict", json={"records": [c_rec]})
            assert r.status_code == 409 and error_of(r) == "assignment_required"
            assert (
                db_rows(w.paths, "SELECT COUNT(*) FROM prediction_requests") == n_before
            )  # nothing reserved
            assert db_rows(w.paths, "SELECT COUNT(*) FROM ab_predictions WHERE plan_digest=?", d2) == [(0,)]
            via_router = post(bw.http, CASE, c_rec)  # through the router: the running plan's claim
            assert via_router.status_code == 200 and via_router.headers["x-factory-ab-experiment"] == "s09-p2"
        finally:
            control.close()
    finally:
        bw.close()


def test_review_kill_switch_covers_resumed_treatment_keys(template: Any, tmp_path: Path) -> None:
    """Review item 3: under the kill switch, the resend of a key reserved for the treatment (unfinished)
    gets 503 `reserved_release_unavailable` - never a fresh treatment prediction - and resumes on the
    treatment once the switch is off."""
    bw = bound_world(template, tmp_path)
    w, plan, digest = bw.w, bw.plan, bw.digest
    try:
        digester = RecordDigester.for_paths(w.paths)
        bad = next(
            r
            for r in ({"not_a_field": i} for i in range(400))
            if assign(plan, digester.record_digest(r), digest=digest).arm == "treatment"
        )
        key = f"s09-kill-{uuid.uuid4().hex}"
        first = post(bw.http, CASE, bad, key=key)
        assert first.status_code == 422 and first.headers["x-factory-release"] == rel(
            str(plan.treatment.candidate)
        )
        row = "SELECT state, release_id, attempt FROM prediction_requests WHERE idempotency_key=?"
        assert db_rows(w.paths, row, key) == [("failed", rel(str(plan.treatment.candidate)), 1)]
        set_kill_switch(w.paths, True)
        time.sleep(1.2)
        held = post(bw.http, CASE, bad, key=key)
        assert held.status_code == 503 and error_of(held) == "reserved_release_unavailable"
        assert db_rows(w.paths, row, key) == [("failed", rel(str(plan.treatment.candidate)), 1)]  # not run
        set_kill_switch(w.paths, False)
        time.sleep(1.2)
        resumed = post(bw.http, CASE, bad, key=key)
        assert resumed.status_code == 422 and resumed.headers["x-factory-release"] == rel(
            str(plan.treatment.candidate)
        )
        assert db_rows(w.paths, row, key) == [("failed", rel(str(plan.treatment.candidate)), 2)]
    finally:
        bw.close()


def test_review_permit_is_single_use_shadowed_and_revocation_stops(rw: ReleaseWorld) -> None:
    """Review item 4: the start runs the deploy's shadow check before live traffic (a failing shadow
    aborts with nothing exposed); a permit admits one experiment; revoking the permit of a running
    experiment stops it (`revoked`, its analysis inconclusive) and the case is served outside it."""
    a, b, _ = rw.candidates
    rw.establish_blue(a)
    assert rw.router is not None
    ctl = rw.controller(shadow_source=rw.launcher.shadow_source)  # the shadow Predictors can be faulted
    shadow = rw.records(8, offset=60)
    permit = rw.approve(b)
    first = online_plan(CASE, a, b, experiment_id="s09-permit-1")
    d1 = register(rw.paths, first)
    rw.launcher.shadow_prepare[b] = lambda f: setattr(f, "fail_next", 1)
    failed = ctl.start_experiment(d1, permit, shadow_records=shadow)
    assert failed.state == "aborted" and "ShadowFailed" in failed.reasons[0], failed.reasons
    rw.launcher.shadow_prepare.pop(b)
    assert online.read_experiment(rw.paths, CASE) is None and db_rows(
        rw.paths, "SELECT COUNT(*) FROM ab_online_runs"
    ) == [(0,)]
    assert get_json(f"http://{LOOPBACK}:{rw.green_port}/readyz")[0] == 0  # the treatment's worker was stopped

    ok = ctl.start_experiment(d1, permit, shadow_records=shadow)
    assert ok.state == "completed" and ok.detail["shadow"]["passed"] is True, ok.reasons
    ctl.stop_experiment(reason="s09 first experiment done")
    second = online_plan(CASE, a, b, experiment_id="s09-permit-2")
    d2 = register(rw.paths, second)
    with pytest.raises(ReleaseRefused) as exc:
        ctl.start_experiment(d2, permit, shadow_records=shadow)
    assert "already admitted an online experiment" in str(exc.value)

    permit2 = rw.approve(b)
    assert ctl.start_experiment(d2, permit2, shadow_records=shadow).state == "completed"
    with httpx.Client(base_url=rw.router.url, trust_env=False, timeout=60.0) as http:
        assigned = post(http, CASE, rw.records(1, offset=0)[0])
        assert assigned.status_code == 200 and assigned.headers["x-factory-ab-experiment"] == "s09-permit-2"
        rw.revoke(permit2)
        time.sleep(1.2)  # the router re-reads a permit's state at most every second
        after = post(http, CASE, rw.records(1, offset=1)[0])
    assert after.status_code == 200 and "x-factory-ab-arm" not in after.headers
    assert db_rows(rw.paths, "SELECT kind FROM ab_online_stops WHERE plan_digest=?", d2) == [("revoked",)]
    doc = online.read_experiment(rw.paths, CASE)
    assert doc is not None and doc.state == "stopped" and doc.stop_kind == "revoked"
    with ABStore.for_paths(rw.paths) as store:
        report = store.analyse(d2)
    assert report.verdict == "inconclusive" and "stopped_early" in report.reasons


def test_review_keys_reserved_before_a_start_finish_outside_it(rw: ReleaseWorld) -> None:
    """Review item 5: a key left unfinished just before an experiment starts resumes on the release it
    was reserved for, outside the experiment (no assignment written for it, none recorded with it)."""
    a, b, _ = rw.candidates
    blue = rw.establish_blue(a)
    assert rw.router is not None
    record = rw.records(1, offset=5)[0]
    key = f"s09-early-{uuid.uuid4().hex}"
    with httpx.Client(base_url=rw.router.url, trust_env=False, timeout=60.0) as http:
        blue.predictor.fail_next = 1
        assert post(http, CASE, record, key=key).status_code == 500  # reserved, failed: resumable
        plan = online_plan(CASE, a, b, experiment_id="s09-early")
        digest = register(rw.paths, plan)
        res = rw.controller().start_experiment(digest, rw.approve(b), shadow_records=rw.records(8, offset=60))
        assert res.state == "completed", res.reasons
        resent = post(http, CASE, record, key=key)
    assert resent.status_code == 200, (resent.status_code, error_of(resent))
    assert resent.headers["x-factory-release"] == rel(a) and "x-factory-ab-arm" not in resent.headers
    (ev,) = events_of(rw.paths, resent.headers["x-prediction-id"])
    assert ev.assignment.experiment_id is None and ev.release_id == rel(a)
    assert db_rows(rw.paths, "SELECT COUNT(*) FROM ab_assignments WHERE plan_digest=?", digest) == [(0,)]
    assert db_rows(rw.paths, "SELECT COUNT(*) FROM ab_predictions") == [(0,)]


# ------------------------------------------------------------------------ re-review regressions (2026-11-17)


def test_review_document_glitches_never_stop_an_experiment(
    template: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-review item 1: a stop is irreversible, so it is never decided on a failed read or a cached view.
    (a) Reads of the document that fail right after a start answer 503 and are retried; the experiment
    keeps running. (b) A removed document followed by a new start (generation 0 again, a new file) is
    applied, not taken for a mismatch."""
    bw = bound_world(template, tmp_path, experiment_id="s09-glitch")
    w = bw.w
    try:
        doc_path = online.experiment_path(w.paths, CASE)
        real = pathlib.Path.read_text
        failures = {"left": 0}

        def flaky(self: pathlib.Path, *args: Any, **kw: Any) -> str:
            if self == doc_path and failures["left"] > 0:
                failures["left"] -= 1
                raise OSError(24, "Too many open files (simulated)")
            return real(self, *args, **kw)

        monkeypatch.setattr(pathlib.Path, "read_text", flaky)
        records = w.records(6, offset=0)
        failures["left"] = 2  # the router's first read and its re-read before a stop both fail
        first = post(bw.http, CASE, records[0])
        assert first.status_code == 503 and error_of(first) == "experiment_unavailable"
        second = post(bw.http, CASE, records[0])
        assert second.status_code == 200 and second.headers["x-factory-ab-experiment"] == "s09-glitch"
        republish(w.paths, CASE)
        failures["left"] = 1  # the new generation cannot be read once: the cached document still agrees
        third = post(bw.http, CASE, records[1])
        assert third.status_code == 200 and third.headers["x-factory-ab-experiment"] == "s09-glitch"
        assert stops(w.paths) == []
        monkeypatch.undo()

        # (b) a planned stop, the document file removed, a new start writes generation 0
        online.deactivate(w.paths, CASE, kind="stopped", reason="s09 planned stop", clock=vclock)
        assert post(bw.http, CASE, records[2]).headers.get("x-factory-ab-arm") is None
        doc_path.unlink()
        plan = online_plan(
            CASE,
            str(bw.plan.control.candidate),
            str(bw.plan.treatment.candidate),
            experiment_id="s09-fresh",
            now=vclock(),
            salt="fresh",
        )
        digest = register(w.paths, plan, clock=vclock)
        new_doc = activate_bound(
            w, plan, digest, bw.workers["control"].upstream, bw.workers["treatment"].upstream, 0
        )
        assert new_doc.generation == 0
        after = [post(bw.http, CASE, r) for r in records[3:6]]
        assert all(
            r.status_code == 200 and r.headers["x-factory-ab-experiment"] == "s09-fresh" for r in after
        ), [(r.status_code, error_of(r)) for r in after]
        assert [k for _, k in stops(w.paths)] == ["stopped"]  # only the planned stop
    finally:
        bw.close()


def test_review_resumed_keys_follow_the_plan_digest(rw: ReleaseWorld) -> None:
    """Re-review item 5: a key reserved under version 1 of an experiment is not resumed into version 2
    (same experiment id, same salt): it finishes outside the running plan with its stored assignment,
    and version 2 gets no row for it."""
    a, b, _ = rw.candidates
    blue = rw.establish_blue(a)
    assert rw.router is not None
    ctl = rw.controller()
    shadow = rw.records(8, offset=60)
    v1 = online_plan(CASE, a, b, experiment_id="s09-version", salt="version")
    d1 = register(rw.paths, v1)
    assert ctl.start_experiment(d1, rw.approve(b), shadow_records=shadow).state == "completed"
    digester = RecordDigester.for_paths(rw.paths)
    record = next(
        r
        for r in rw.records(30, offset=0)
        if assign(v1, digester.record_digest(r), digest=d1).arm == "control"
    )
    key = f"s09-v1-{uuid.uuid4().hex}"
    with httpx.Client(base_url=rw.router.url, trust_env=False, timeout=60.0) as http:
        blue.predictor.fail_next = 1
        failed = post(http, CASE, record, key=key)
        assert failed.status_code == 500 and failed.headers["x-factory-ab-experiment"] == "s09-version"
        ctl.stop_experiment(reason="s09 version 1 done")
        v2 = online_plan(CASE, a, b, experiment_id="s09-version", salt="version", version=2)
        d2 = register(rw.paths, v2)
        assert ctl.start_experiment(d2, rw.approve(b), shadow_records=shadow).state == "completed"
        assert assign(v2, digester.record_digest(record), digest=d2).arm == "control"  # same arm in both
        resent = post(http, CASE, record, key=key)
    assert resent.status_code == 200, (resent.status_code, error_of(resent))
    assert resent.headers["x-factory-release"] == rel(a) and "x-factory-ab-experiment" not in resent.headers
    (ev,) = events_of(rw.paths, resent.headers["x-prediction-id"])
    assert (ev.assignment.experiment_id, ev.assignment.arm) == ("s09-version", "control")  # never rewritten
    assert db_rows(rw.paths, "SELECT COUNT(*) FROM ab_predictions WHERE plan_digest=?", d2) == [(0,)]
    assert db_rows(
        rw.paths, "SELECT ab_plan_digest FROM prediction_requests WHERE idempotency_key=?", key
    ) == [(d1,)]


def test_review_a_failed_start_uses_the_permit_only_after_traffic(
    rw: ReleaseWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-review item 6: a start that fails after its binding was written but before any subject was
    assigned exposed no traffic and does not use the permit; one that fails after traffic was assigned
    does."""
    a, b, _ = rw.candidates
    rw.establish_blue(a)
    assert rw.router is not None
    ctl = rw.controller()
    shadow = rw.records(8, offset=60)

    def lost_router(self: ReleaseController, generation: int, running: str | None) -> float | None:
        raise RuntimeError("the router's confirmation was lost (simulated)")

    permit = rw.approve(b)
    first = online_plan(CASE, a, b, experiment_id="s09-failed-start")
    d1 = register(rw.paths, first)
    with monkeypatch.context() as m:
        m.setattr(ReleaseController, "_confirm_experiment", lost_router)
        res = ctl.start_experiment(d1, permit, shadow_records=shadow)
    assert res.state == "aborted" and "router's confirmation was lost" in res.reasons[0], res.reasons
    assert db_rows(rw.paths, "SELECT kind FROM ab_online_stops WHERE plan_digest=?", d1) == [
        ("start_failed",)
    ]
    second = online_plan(CASE, a, b, experiment_id="s09-after-failed-start")
    d2 = register(rw.paths, second)
    ok = ctl.start_experiment(d2, permit, shadow_records=shadow)  # the same permit: no traffic was exposed
    assert ok.state == "completed", ok.reasons
    ctl.stop_experiment(reason="s09 done")

    permit3 = rw.approve(b)
    third = online_plan(CASE, a, b, experiment_id="s09-exposed-start")
    d3 = register(rw.paths, third)
    router_url = rw.router.url

    def exposed_then_lost(self: ReleaseController, generation: int, running: str | None) -> float | None:
        with httpx.Client(base_url=router_url, trust_env=False, timeout=60.0) as http:
            assert (
                post(http, CASE, rw.records(1, offset=7)[0]).headers["x-factory-ab-experiment"]
                == "s09-exposed-start"
            )
        raise RuntimeError("the router's confirmation was lost (simulated)")

    with monkeypatch.context() as m:
        m.setattr(ReleaseController, "_confirm_experiment", exposed_then_lost)
        assert ctl.start_experiment(d3, permit3, shadow_records=shadow).state == "aborted"
    fourth = online_plan(CASE, a, b, experiment_id="s09-after-exposed-start")
    d4 = register(rw.paths, fourth)
    with pytest.raises(ReleaseRefused) as exc:
        ctl.start_experiment(d4, permit3, shadow_records=shadow)
    assert "already admitted an online experiment" in str(exc.value)
