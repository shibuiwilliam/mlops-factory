"""O01: the read-only observability dashboard (docs/dev/adr/0057-observability-dashboard.md).

Worlds:
- the shared world (`world` fixture): a copy of G03's approval template (synthetic anomaly fixture
  project with frozen candidates; `testing.kits.release.release_world`) built once per test session and
  shared by the pytest-xdist workers under a file lock (the dashboard only reads it). It holds, made
  through the owning tasks' real APIs:
  - a replay (F01 `ReplayDriver` through the serving app on a virtual clock in the past): 8 predictions
    bound to dev rows, an `uncertainty` review request (F02 queue) before their labels were disclosed,
    the replayed labels, a recorded coverage decision by a data owner's token, a feedback snapshot;
  - Blue (candidate a) recorded and routed as the S04 supervisor does, an online A/B experiment (S09:
    `ReleaseController.start_experiment` under the model operator's permit, treatment b), 12 predictions
    through the real router, one exposure shown, one not shown, one outcome, the experiment stopped;
  - 2 inference failures and 1 inference timeout through the router after the stop, a live label of one
    live prediction, the JSONL export (S02) taken before the failures;
  - a live drift report with concept drift and a simulated one (O02 `store_report`), budget charges
    with estimated Claude cost (W03), three jobs with known queue waits, one failing as a timeout (W01).
- bare projects (`testing.kits.feedback.bare_project`): the repository's contracts, no data, no model;
  prediction records written through the real `PredictionStore` (S02) on a virtual clock.

Oracles are independent of the dashboard: the counts and arms the test itself produced (router
responses and headers), the owning tasks' read APIs (release history, candidate manifests), direct
reads of the ledger, nearest-rank percentiles computed here with integer arithmetic, and file digests.
Fixture numbers are never performance evidence; assertion messages carry ids, counts and states only.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from filelock import FileLock
from typer.testing import CliRunner

from mlops_factory.obs.dashboard.cli import dashboard_app
from mlops_factory.paths import FactoryPaths

CASE = "anomaly_demo"
WORLD_FILE = "o01-world.json"
N_REPLAY = 24
N_LIVE = 12
N_FAIL = 2
RUNNER = CliRunner()


# ----------------------------------------------------------------------------- helpers


def cli(root: Path, *args: str) -> Any:
    return RUNNER.invoke(dashboard_app, list(args), env={"FACTORY_PROJECT_ROOT": str(root)})


def build(root: Path, out: Path, *args: str) -> dict[str, Any]:
    res = cli(root, "build", "--out", str(out), *args)
    assert res.exit_code == 0, res.output[-600:]
    doc: dict[str, Any] = json.loads((out / "dashboard.json").read_text(encoding="utf-8"))
    return doc


def values(d: dict[str, Any], section: str, metric: str | None = None, **labels: Any) -> list[dict[str, Any]]:
    """Values of a section (with the row's labels and provenance merged in)."""
    out = []
    for r in d["sections"][section]:
        if any(r["labels"].get(k) != v for k, v in labels.items() if k != "provenance"):
            continue
        if "provenance" in labels and r["provenance"] != labels["provenance"]:
            continue
        for v in r["values"]:
            if metric is None or v["metric"] == metric:
                out.append(
                    {
                        **v,
                        "labels": r["labels"],
                        "provenance": r["provenance"],
                        "family": r["family"],
                        "row": r["id"],
                    }
                )
    return out


def one(d: dict[str, Any], section: str, metric: str, **labels: Any) -> dict[str, Any]:
    found = values(d, section, metric, **labels)
    assert len(found) == 1, (section, metric, labels, len(found))
    return found[0]


def sum_of(rows: list[dict[str, Any]], metric: str) -> float:
    """The sum of the measured values of `metric` among `rows`."""
    return float(sum(v["value"] for v in rows if v["metric"] == metric and v["state"] == "measured"))


def nearest_rank(xs: list[float], pct: int) -> float:
    """The value at rank ceil(pct/100 * n) of the sorted observations (integer arithmetic)."""
    s = sorted(xs)
    rank = max(1, -(-pct * len(s) // 100))
    return s[rank - 1]


def sha256_file(p: Path) -> str:
    return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()


def rows_of(db: Path, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(db)) as conn:
        return [tuple(r) for r in conn.execute(sql, args).fetchall()]


class Page(HTMLParser):
    """The cells, sections, links and resource references of the dashboard page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.cells: list[dict[str, Any]] = []
        self.ids: set[str] = set()
        self.refs: list[tuple[str, str, str]] = []  # (tag, attribute, value)
        self.tags: list[str] = []
        self.sections: list[str] = []
        self.styles: list[str] = []
        self._cell: dict[str, Any] | None = None
        self._in_style = False
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        self.tags.append(tag)
        if "id" in a:
            self.ids.add(a["id"])
        for k in ("href", "src", "action", "data", "poster", "srcset", "content"):
            if k in a:
                self.refs.append((tag, k, a[k]))
        if tag == "section":
            self.sections.append(a.get("data-section", a.get("id", "")))
        if tag == "td" and "v" in a.get("class", "").split():
            self._cell = {**a, "section": self.sections[-1] if self.sections else None, "text": ""}
        if tag == "style":
            self._in_style = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._cell is not None:
            self.cells.append(self._cell)
            self._cell = None
        if tag == "style":
            self._in_style = False

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self.styles.append(data)
            return
        self.text.append(data)
        if self._cell is not None:
            self._cell["text"] += data


def page(path: Path) -> Page:
    p = Page()
    p.feed(path.read_text(encoding="utf-8"))
    p.close()
    return p


def tree_digest(root: Path) -> dict[str, tuple[str, float]]:
    """sha256 and mtime of every file below `root`. SQLite's shared-memory WAL index (`-shm`, which every
    reader updates) is skipped; a WAL file is kept by content, and an empty WAL counts as no WAL (a
    read-only connection may create an empty one: nothing is written to it)."""
    out: dict[str, tuple[str, float]] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.endswith("-shm"):
            continue
        if p.name.endswith("-wal"):
            if p.stat().st_size:
                out[str(p.relative_to(root))] = (sha256_file(p), 0.0)
            continue
        out[str(p.relative_to(root))] = (sha256_file(p), p.stat().st_mtime)
    return out


# ----------------------------------------------------------------------------- the shared world


@dataclass(frozen=True)
class World:
    root: str
    candidates: list[str]
    live: list[dict[str, Any]]  # pid, arm (router header), release (router header)
    failed: list[dict[str, Any]]  # pid, status
    timeout: dict[str, Any]
    replay: list[str]
    reviewed: str
    labelled_live: str
    control: dict[str, Any]  # a live prediction the control arm answered (exposure shown, an outcome)
    treatment: dict[str, Any]  # one the treatment arm answered (exposure not shown)
    plan_digest: str
    snapshot: str
    drift_live: str
    drift_sim: str
    usd: float
    waits: list[float]
    export_high_water: int
    replay_failed: str  # a replayed attempt that failed (F01's replay key, never bound)
    retry: dict[str, Any]  # a key whose first attempt failed and whose resend was answered: pids, statuses
    redeployed: dict[
        str, Any
    ]  # the treatment candidate deployed after the experiment: permit, generation, pids
    experiment_permit: str  # the permit that admitted the treatment into the experiment
    rp_shaped: dict[str, Any]  # a live failure through the router under a key shaped like F01's replay key

    @property
    def paths(self) -> FactoryPaths:
        return FactoryPaths(Path(self.root))


def _plan(case: str, control: str, treatment: str, now: datetime) -> Any:
    from mlops_factory.abtest.plan import CASE_DESIGNS, Guardrail, PlannedValue, make_plan

    primary = CASE_DESIGNS[case].primary
    kind = None if primary is None else primary.kind

    def human(v: float) -> PlannedValue:
        return PlannedValue(value=v, source="human")

    start = now - timedelta(minutes=5)
    return make_plan(
        experiment_id="o01-ab",
        case=case,
        salt="o01-salt",
        starts_at=start,
        ends_at=now + timedelta(days=3),
        created_at=start,
        evidence="online",
        baseline=None if kind is None else human(0.1 if kind == "conversion" else 1.0),
        mde=None if kind is None else human(0.05 if kind == "conversion" else 0.5),
        candidates=(control, treatment),
        guardrails=[Guardrail(name="fallback_rate", max_value=human(0.1))],
    )


def _drift_report(case: str, *, release_id: str, candidate: str, simulated: bool, concept: str) -> Any:
    from mlops_factory.monitoring.drift.report import SIGNAL_KINDS, DriftReport, SignalResult, WindowRef

    signals = []
    for kind in SIGNAL_KINDS:
        if kind in ("quality", "operational"):
            verdict = "ok"
        elif kind == "concept":
            verdict = concept
        else:
            verdict = "no_drift"
        signals.append(SignalResult(kind=kind, verdict=verdict, n_current=40, reasons=["o01 test window"]))
    end = datetime.now(UTC) - timedelta(hours=1)
    return DriftReport(
        schema_version="factory.drift/v1",
        case=case,
        candidate=candidate,
        release_id=release_id,
        monitoring_config="sha256:" + "1" * 64,
        config_version=1,
        config_status="default",
        baseline="sha256:" + "2" * 64,
        baseline_split="dev",
        baseline_mode="global",
        window=WindowRef(
            source="frame" if simulated else "online",
            digest="sha256:" + ("3" if simulated else "4") * 64,
            rows=40,
            start=end - timedelta(hours=1),
            end=end,
            split="replay" if simulated else "serving",
        ),
        signals=signals,
        verdict="drift" if concept == "drift" else "no_drift",
        quality="ok",
        diagnoses=["confirm_with_mature_labels" if concept == "drift" else "continue_monitoring"],
        simulated=simulated,
        created_at=end,
    )


@contextlib.contextmanager
def failing_replay_predict(paths: FactoryPaths, candidate: str, clock: Any) -> Iterator[Any]:
    """F01's `serve_candidate`, with a predictor that fails every call (a replay request that is reserved
    and answered with an error before F01 can bind its input)."""
    from starlette.testclient import TestClient

    from mlops_factory.feedback.replay import ReplayError
    from mlops_factory.serving.app import create_app
    from mlops_factory.serving.loader import load_predictor
    from mlops_factory.serving.records import PredictionStore, ReleaseRef, bundle_summary_fields
    from mlops_factory.testing.kits.release import Faulty

    loaded = load_predictor(paths, candidate)
    release = ReleaseRef.single(
        loaded.predictor.info,
        artifact_digest=loaded.object_digest,
        bundle=loaded.object_digest,
        summary_fields=bundle_summary_fields(loaded.bundle_dir),
    )
    faulty = Faulty(loaded.predictor)
    faulty.fail_always = True
    store = PredictionStore.open(paths.control_db, release, clock=clock.epoch)
    try:
        with TestClient(
            create_app(faulty, recorder=store, warm_up=False), base_url="http://127.0.0.1"
        ) as client:

            def predict(record: dict[str, Any], key: str) -> str:
                r = client.post("/v1/predict", json={"records": [record]}, headers={"Idempotency-Key": key})
                if r.status_code != 200:
                    raise ReplayError(f"the serving app answered {r.status_code}")
                return f"{r.headers['x-prediction-id']}.0"

            yield predict
    finally:
        store.close()


def _post(http: Any, record: dict[str, Any]) -> Any:
    return http.post(
        f"/v1/{CASE}/predict",
        json={"records": [record]},
        headers={"Idempotency-Key": f"o01-{uuid.uuid4().hex}"},
    )


def releases_history(paths: FactoryPaths) -> list[Any]:
    from mlops_factory.runtime import releases

    return releases.history(paths, CASE)


def _build_world(template: Any, dest: Path) -> dict[str, Any]:
    import httpx

    from mlops_factory.abtest.store import ABStore
    from mlops_factory.approval.tokens import load_token_hashes, register_actor
    from mlops_factory.contracts.base import Role
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.feedback.intake import FeedbackIntake
    from mlops_factory.feedback.ledger import FeedbackLedger
    from mlops_factory.feedback.models import Actor, FeedbackSubmission
    from mlops_factory.feedback.rules import CoveragePolicy
    from mlops_factory.feedback.snapshot import build_snapshot
    from mlops_factory.feedback.sources import replay_source
    from mlops_factory.interfaces.labeling import ReviewRequest
    from mlops_factory.labeling.store import open_queue
    from mlops_factory.monitoring.drift.report import store_report
    from mlops_factory.serving.events import export_events
    from mlops_factory.testing.kits import feedback as fkit
    from mlops_factory.testing.kits.release import release_world

    rw = release_world(template, dest)
    try:
        paths = rw.paths
        a, b, _c = rw.candidates
        rw.launcher.timeout_s = 2.0  # the workers' inference timeout (a delayed request becomes a 504)

        # 1. a replay (simulated): predictions of dev rows on a virtual clock, review, then labels
        source = replay_source(paths, CASE, n=N_REPLAY)
        project = fkit.Project(CASE, paths, a)
        lag = timedelta(days=20)  # every label arrives after every prediction: the review comes first

        with fkit.replaying(project, source, arrival_lag=lambda row, d: lag) as (_ledger, driver, vclock):
            last_prediction = max(r.at for r in source.rows)
            assert min(d.at for r in source.rows for d in r.disclosures) + lag > last_prediction
            driver.advance(until=last_prediction)
            replay = sorted(driver.log.predictions.values())
            assert len(replay) == N_REPLAY and vclock.now() + lag < datetime.now(UTC)
            queue = open_queue(paths, clock=vclock.now)
            try:
                queue.request(
                    ReviewRequest(
                        case=CASE,
                        kind="uncertainty",
                        prediction_ids=tuple(replay),
                        reason="concept_check",
                        requested_by="o01-test",
                    )
                )
            finally:
                queue.close()
            driver.advance()
        # a replayed request that fails: F01's driver (its key), the serving app answers 500, nothing is bound
        import dataclasses

        from mlops_factory.feedback.ledger import FeedbackLedger as _Ledger
        from mlops_factory.feedback.replay import ReplayDriver, ReplayError, ReplaySource, VirtualClock

        broken = dataclasses.replace(source.rows[0], row_id="o01-failing-replay-row")
        bad = ReplaySource(source.case, source.split_manifest, source.source, (broken,))
        bclock = VirtualClock(broken.at)
        with (
            _Ledger.open(paths, clock=bclock.now) as bledger,
            failing_replay_predict(paths, a, bclock) as fpredict,
            pytest.raises(ReplayError),
        ):
            ReplayDriver(bledger, bad, bclock, fpredict).advance()
        replay_failed = rows_of(
            paths.control_db,
            "SELECT prediction_id FROM prediction_events WHERE idempotency_key=?",
            f"rp-{CASE}-{broken.tag}",
        )
        assert len(replay_failed) == 1
        reviewed = rows_of(paths.control_db, "SELECT prediction_id FROM review_items ORDER BY prediction_id")[
            0
        ][0]
        owner_token = register_actor(paths, "o01-dataowner", Role.data_owner)
        policy = CoveragePolicy(0.5, 1)  # the test's own decision in its copy (not anyone's assumption)
        with FeedbackIntake(paths, tokens=load_token_hashes(paths)) as intake:
            intake.decide_coverage(
                owner_token, CASE, policy, reason="o01 test decision (synthetic)", channel="library"
            )
        with FeedbackLedger.open(paths) as ledger:
            snap = build_snapshot(ledger, CASE, datetime.now(UTC), policy)

        # 2. live: Blue, an online A/B experiment, predictions through the router, exposure, outcome
        rw.establish_blue(a)
        now = datetime.now(UTC)
        with ABStore.for_paths(paths) as store:
            digest = store.register_plan(_plan(CASE, a, b, now))
        ctl = rw.controller()
        started = ctl.start_experiment(digest, rw.approve(b), shadow_records=rw.records(8, offset=60))
        assert started.state == "completed", started.reasons
        assert rw.router is not None
        live: list[dict[str, Any]] = []
        with httpx.Client(base_url=rw.router.url, trust_env=False, timeout=60.0) as http:
            # distinct dev records until both arms have answered (12 subjects: P(one arm only) = 2**-11)
            for rec in rw.records(30, offset=70):
                if len(live) >= N_LIVE and {x["arm"] for x in live} == {"control", "treatment"}:
                    break
                r = _post(http, rec)
                assert r.status_code == 200, r.status_code
                live.append(
                    {
                        "pid": r.headers["x-prediction-id"] + ".0",
                        "arm": r.headers.get("x-factory-ab-arm"),
                        "release": r.headers["x-factory-release"],
                    }
                )
            assert {x["arm"] for x in live} == {"control", "treatment"}, [x["arm"] for x in live]
            ctl_pred = next(x for x in live if x["arm"] == "control")
            trt_pred = next(x for x in live if x["arm"] == "treatment")
            unlabelled = [x for x in live if x not in (ctl_pred, trt_pred)]
            shown = {
                "exposure_id": "o01-x1",
                "prediction_id": ctl_pred["pid"][:-2],
                "shown": True,
                "reason": None,
            }
            hidden = {
                "exposure_id": "o01-x2",
                "prediction_id": trt_pred["pid"][:-2],
                "shown": False,
                "reason": "not_rendered",
            }
            for body in (shown, hidden):
                assert http.post(f"/v1/{CASE}/exposures", json=body).status_code == 201
            when = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            outcome = {
                "outcome_id": "o01-o1",
                "prediction_id": ctl_pred["pid"][:-2],
                "value": 0.75,
                "event_at": when,
            }
            assert http.post(f"/v1/{CASE}/outcomes", json=outcome).status_code == 201
            ctl.stop_experiment(reason="o01 test done")
            export_events(paths)  # the export covers the predictions so far, not the failures below
            hwm = rows_of(paths.control_db, "SELECT last_seq FROM prediction_exports")[0][0]

            # 3. failures through the router after the stop: two inference errors and one timeout
            slot = rw.launcher.slot_of(a)
            assert slot is not None
            slot.predictor.fail_next = N_FAIL
            failed: list[dict[str, Any]] = []
            for rec in rw.records(N_FAIL, offset=110):
                key = f"o01-fail-{uuid.uuid4().hex}"
                r = http.post(
                    f"/v1/{CASE}/predict", json={"records": [rec]}, headers={"Idempotency-Key": key}
                )
                failed.append({"key": key, "status": r.status_code})
            assert all(f["status"] >= 500 for f in failed), failed
            slot.predictor.delay_s = 2.6
            key = f"o01-timeout-{uuid.uuid4().hex}"
            r = http.post(
                f"/v1/{CASE}/predict",
                json={"records": [rw.records(1, offset=115)[0]]},
                headers={"Idempotency-Key": key},
            )
            timeout = {"key": key, "status": r.status_code}
            assert timeout["status"] == 504, timeout
            time.sleep(3.0)  # the timed-out inference finishes in its thread; its record is the timeout
            slot.predictor.delay_s = 0.0

            # 3b. a key retried: its first attempt fails, the resend of the same key is answered
            slot.predictor.fail_next = 1
            retry_key = f"o01-retry-{uuid.uuid4().hex}"
            body = {"records": [rw.records(1, offset=116)[0]]}
            first = http.post(f"/v1/{CASE}/predict", json=body, headers={"Idempotency-Key": retry_key})
            second = http.post(f"/v1/{CASE}/predict", json=body, headers={"Idempotency-Key": retry_key})
            assert first.status_code >= 500 and second.status_code == 200, (
                first.status_code,
                second.status_code,
            )

            # 3b'. a live client whose key has the shape of F01's replay key: it went through the router,
            # so it is live (the replay driver never does); its failure is a live error
            slot.predictor.fail_next = 1
            rp_key = f"rp-{CASE}-" + uuid.uuid4().hex[:20]
            rp_shaped: dict[str, Any] = {"key": rp_key}
            r = http.post(
                f"/v1/{CASE}/predict",
                json={"records": [rw.records(1, offset=118)[0]]},
                headers={"Idempotency-Key": rp_key},
            )
            rp_shaped["status"] = r.status_code
            assert r.status_code >= 500, r.status_code

            # 3c. the treatment candidate deployed by Blue-Green after the experiment (a later release record
            # of the same release id, under another permit), and answers under that release
            deploy_permit = rw.approve(b)
            dep = ctl.deploy(b, deploy_permit, shadow_records=rw.records(8, offset=50))
            assert dep.state == "completed", dep.reasons
            after = [_post(http, rec) for rec in rw.records(2, offset=117)]
            assert all(
                x.status_code == 200 and x.headers["x-factory-release"] == trt_pred["release"] for x in after
            )
        attempts = rows_of(
            paths.control_db,
            "SELECT prediction_id, attempt FROM prediction_events WHERE idempotency_key=? ORDER BY attempt",
            retry_key,
        )
        assert [n for _p, n in attempts] == [1, 2]
        retry = {
            "pids": [pid for pid, _n in attempts],
            "statuses": [first.status_code, second.status_code],
            "answered": second.headers["x-prediction-id"] + ".0",
        }
        assert retry["answered"] == retry["pids"][1]
        record = [r for r in releases_history(paths) if r.release_id == trt_pred["release"]]
        assert len(record) == 1 and record[0].permit_id == deploy_permit
        redeployed = {
            "permit": deploy_permit,
            "generation": record[0].route_generation,
            "pids": [x.headers["x-prediction-id"] + ".0" for x in after],
        }
        experiment_permit = rows_of(
            paths.control_db, "SELECT permit_id FROM ab_online_runs WHERE plan_digest=?", digest
        )[0][0]
        # the failed requests' prediction ids, from the ledger by the keys the client chose
        for f in (*failed, timeout, rp_shaped):
            got = rows_of(
                paths.control_db,
                "SELECT prediction_id FROM prediction_events WHERE idempotency_key=?",
                f["key"],
            )
            assert len(got) == 1, (f["status"], len(got))
            f["pid"] = got[0][0]

        # 4. a live label (F01, original source, service actor)
        with FeedbackLedger.open(paths) as ledger:
            ledger.append(
                FeedbackSubmission(
                    feedback_id="o01-live-label",
                    prediction_id=unlabelled[0]["pid"],
                    label=1,
                    source="original",
                    observed_at=datetime.now(UTC),
                ),
                Actor("o01-svc", Role.service),
                channel="api",
                now=datetime.now(UTC),
            )

        # 4b. a live operations loop (L02) checks the labels of Blue's live predictions: its labels incident
        from mlops_factory.loops.operations.loop import OperationsLoop, OpsConfig
        from mlops_factory.loops.operations.model import CoverageSpec, LabelCheck

        rel_a = "rel-" + a.removeprefix("sha256:")
        check = LabelCheck(
            at=datetime.now(UTC),
            candidate=a,
            release_id=rel_a,
            start=now - timedelta(hours=1),
            end=datetime.now(UTC),
            coverage=CoverageSpec(min_coverage=0.5, min_labels=1, provenance="test_value"),
        )
        ops = OperationsLoop(paths.root, OpsConfig(case=CASE, stream="o01-live", simulated=False)).run(
            [check]
        )
        assert ops.get("state") != "refused", ops

        # 5. drift reports (O02 store): live with concept drift, and a simulated one
        live_digest, _ = store_report(
            paths, _drift_report(CASE, release_id=rel_a, candidate=a, simulated=False, concept="drift")
        )
        sim_digest, _ = store_report(
            paths, _drift_report(CASE, release_id=rel_a, candidate=a, simulated=True, concept="no_drift")
        )

        # 6. budget charges (W03) and jobs with known queue waits (W01)
        t0 = datetime(2026, 11, 17, 8, 0, tzinfo=UTC)
        clock = {"t": t0}
        waits = [5.0, 12.0, 30.0, 47.0]  # even n: an interpolated median would differ
        with Ledger(paths.control_db, clock=lambda: clock["t"]) as led:
            budget = Budget(led)
            budget.set_limits("session:claude", {"llm_usd_estimated": 10.0}, source="o01 test (synthetic)")
            for i, usd in enumerate((0.37, 0.25)):
                res = budget.reserve(
                    ["session:claude"], {"llm_usd_estimated": 1.0}, key=f"o01-usd-{i}", actor="t"
                )
                budget.settle(res.reservation_id, {"llm_usd_estimated": usd}, actor="t")
            for i, wait in enumerate(waits):
                clock["t"] = t0 + timedelta(minutes=10 * i)
                job, _ = led.submit_job("train", f"o01-job-{i}", {"i": i}, actor="t", case_id=CASE)
                job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="t")
                clock["t"] += timedelta(seconds=wait)
                job = led.transition(job.job_id, "running", expected_version=job.version, actor="t")
                clock["t"] += timedelta(seconds=60)
                if i == len(waits) - 1:
                    led.transition(
                        job.job_id, "failed", expected_version=job.version, actor="t", failure_class="timeout"
                    )
                else:
                    led.transition(job.job_id, "succeeded", expected_version=job.version, actor="t")
        return {
            "root": str(paths.root),
            "candidates": list(rw.candidates),
            "live": live,
            "failed": failed,
            "timeout": timeout,
            "replay": replay,
            "reviewed": reviewed,
            "labelled_live": unlabelled[0]["pid"],
            "control": ctl_pred,
            "treatment": trt_pred,
            "plan_digest": digest,
            "snapshot": snap.digest,
            "drift_live": live_digest,
            "drift_sim": sim_digest,
            "usd": 0.62,
            "waits": waits,
            "export_high_water": int(hwm),
            "replay_failed": replay_failed[0][0],
            "retry": retry,
            "redeployed": redeployed,
            "experiment_permit": experiment_permit,
            "rp_shaped": rp_shaped,
        }
    finally:
        rw.close()


@pytest.fixture(scope="session")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    from mlops_factory.testing.kits.approval import shared_template

    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    dest = shared / "o01-dashboard-world"
    with FileLock(str(dest) + ".lock"):
        marker = dest / WORLD_FILE
        if not marker.is_file():
            if dest.exists():
                shutil.rmtree(dest)  # an interrupted build
            dest.mkdir(parents=True)
            info = _build_world(shared_template(tmp_path_factory), dest)
            tmp = dest / f".{WORLD_FILE}.tmp"
            tmp.write_text(json.dumps(info), encoding="utf-8")
            os.replace(tmp, marker)
    return World(**json.loads(marker.read_text(encoding="utf-8")))


@pytest.fixture(scope="session")
def built(world: World, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """The world's dashboard (built once per worker; the world is only read)."""
    out = tmp_path_factory.mktemp("o01-out")
    traces = [world.control["pid"], world.reviewed, world.failed[0]["pid"]]
    args = [x for pid in traces for x in ("--trace", pid)]
    return build(Path(world.root), out, *args), out


# ----------------------------------------------------------------------------- O01-S1


@pytest.mark.slow
def test_records_correlate_from_a_prediction_to_its_lineage(
    world: World, built: tuple[dict[str, Any], Path]
) -> None:
    """O01-S1: from one prediction id to its release (record seq and hash, permit), candidate, run, data
    snapshot (training manifests and the feedback snapshot), feedback state, review item and A/B
    assignment, exposure and outcome - checked against the owning tasks' own read APIs and the router's
    answers, never against the dashboard's code."""
    from mlops_factory.lineage.freeze import load_candidate
    from mlops_factory.runtime import releases

    paths = world.paths
    history = releases.history(paths, CASE)
    events = {
        int(s): h for s, h in rows_of(paths.control_db, "SELECT seq, hash FROM events WHERE entity='release'")
    }

    # the control arm's live prediction: exposure shown, an outcome of its subject
    p = world.control
    res = cli(Path(world.root), "trace", p["pid"])
    assert res.exit_code == 0, res.output[-400:]
    t = json.loads(res.output)
    links = t["links"]
    assert t["found"] is True and t["provenance"] == "live" and t["simulated_reasons"] == []
    assert links["prediction"]["release_id"] == p["release"]  # the router's X-Factory-Release
    rec = [r for r in history if r.release_id == p["release"]]
    assert rec, "the router answered with a release that has a record"
    rel = links["release"]
    assert (
        rel["state"] == "linked" and rel["kind"] == "release_record" and rel["permit_id"] == rec[-1].permit_id
    )
    assert rel["route_generation"] == rec[-1].route_generation
    assert (
        rel["permit_digest"] == rec[-1].permit_digest
        and rel["evaluation_report"] == rec[-1].evaluation_report
    )
    assert events[rel["record_seq"]] == rel["record_hash"]  # the hash-chained ledger event itself
    cand = links["prediction"]["candidate"]
    assert cand == rec[-1].candidate and links["candidate"]["state"] == "linked"
    man = load_candidate(paths, cand)
    assert links["candidate"]["model_id"] == man.model_id
    assert links["run"]["job_id"] == man.run.job_id and links["run"]["trial_key"] == man.run.trial_key
    assert links["run"]["mlflow_run_id"] == man.run.mlflow_run_id
    assert links["run"]["mlflow_model_version"] == man.run.mlflow_model_version
    assert links["data"]["data_manifest"] == man.data_manifest
    assert links["data"]["split_manifest"] == man.split_manifest
    exp = links["experiment"]
    assert exp["state"] == "linked" and exp["plan_digest"] == world.plan_digest
    assert exp["experiment_id"] == "o01-ab" and exp["evidence"] == "online"
    assert exp["assigned_arm"] == p["arm"] == exp["served_arm"]  # the router's X-Factory-AB-Arm header
    assert exp["fallback_reason"] is None and exp["exposure"] == "shown" and exp["outcomes"] == 1
    assert exp["online_stop"] == "stopped" and exp["online_permit"]
    assert exp["event_assignment"]["experiment_id"] == "o01-ab" and exp["event_assignment"]["arm"] == p["arm"]
    route = links["route"]
    assert route["state"] == "linked" and [a["status"] for a in route["answers"]] == [200]
    assert route["answers"][0]["release_id"] == p["release"]
    assert links["feedback"]["state"] == "none" and links["feedback"]["status"] == "not_arrived"
    assert links["cohort"]["status"] == "immature"  # a live prediction of now: its label delay has not passed
    assert links["input"]["state"] == "none" and links["review"]["state"] == "none"
    from mlops_factory.loops.operations.rules import labels_incident

    incidents = links["incidents"]["incidents"]  # the L02 loop's labels incident of this release and window
    assert [(i["loop"], i["incident"], i["link"]) for i in incidents] == [
        ("opsloop-anomaly_demo-o01-live", labels_incident(CASE, p["release"]), "window_holds_prediction_time")
    ]
    assert incidents[0]["signal"] == "labels" and incidents[0]["simulated"] is False
    assert links["export"]["state"] == "linked" and links["export"]["file"].startswith(
        ".factory/events/predictions/"
    )
    # the arms of the experiment: the not-shown exposure and the live label are on their own predictions
    trt = json.loads(cli(Path(world.root), "trace", world.treatment["pid"]).output)["links"]
    hidden = trt["experiment"]
    assert hidden["exposure"] == "not_shown" and hidden["exposure_reason"] == "not_rendered"
    assert hidden["assigned_arm"] == hidden["served_arm"] == "treatment" and hidden["outcomes"] == 0
    # the treatment's release has no release record of its own: the online binding and its permit name it
    trel = trt["release"]
    assert trel["state"] == "linked" and trel["kind"] == "experiment_arm" and trel["role"] == "treatment"
    assert trel["release_id"] == world.treatment["release"] and trel["plan_digest"] == world.plan_digest
    binding = rows_of(
        paths.control_db,
        "SELECT permit_id, permit_digest FROM ab_online_runs WHERE plan_digest=?",
        world.plan_digest,
    )
    assert (trel["permit_id"], trel["permit_digest"]) == binding[0]
    assert trel["evaluation_isolation"] == "native_logical"
    # the same release id was deployed by Blue-Green after the experiment (another permit, a later record):
    # the experiment's prediction keeps the binding in force when it was made, never the later record
    assert trel["permit_id"] == world.experiment_permit != world.redeployed["permit"]
    later = json.loads(cli(Path(world.root), "trace", world.redeployed["pids"][0]).output)["links"]["release"]
    assert (later["state"], later["kind"], later["release_id"]) == (
        "linked",
        "release_record",
        world.treatment["release"],
    )
    assert (later["permit_id"], later["route_generation"]) == (
        world.redeployed["permit"],
        world.redeployed["generation"],
    )
    assert later["operation"]["kind"] == "deploy"
    lab = json.loads(cli(Path(world.root), "trace", world.labelled_live).output)["links"]["feedback"]
    assert lab["state"] == "linked" and lab["status"] == "labelled"
    assert [(v["version"], v["source"], v["channel"]) for v in lab["versions"]] == [(1, "original", "api")]

    # the replayed prediction that the review queue took: its input row, labels, snapshot and review item
    from mlops_factory.labeling.store import item_id_of

    t2 = json.loads(cli(Path(world.root), "trace", world.reviewed).output)
    l2 = t2["links"]
    assert t2["provenance"] == "simulated" and "replayed_input" in t2["simulated_reasons"]
    assert (
        l2["input"]["state"] == "linked"
        and l2["input"]["split"] == "dev"
        and l2["input"]["bound_by"] == "replay-driver"
    )
    assert l2["review"]["item_id"] == item_id_of(world.reviewed) and l2["review"]["kinds"] == ["uncertainty"]
    assert [r["kind"] for r in l2["review"]["requests"]] == ["uncertainty"]
    assert l2["feedback"]["status"] == "labelled" and {v["channel"] for v in l2["feedback"]["versions"]} == {
        "replay"
    }
    assert l2["cohort"]["status"] == "mature"  # the recorded coverage decision, labels past their delay
    assert [s["snapshot"] for s in l2["snapshots"]["snapshots"]] == [world.snapshot]
    assert l2["experiment"]["state"] == "none"  # served before the experiment
    # served in process on a past virtual clock, before the candidate's live release was recorded: no
    # release record was in force then (the later live record of the same release id is not linked)
    assert l2["release"]["state"] == "unavailable" and l2["release"]["records_not_in_force"] == 1
    # a replayed request that failed before F01 could bind it: still a replay (F01's replay key)
    t4 = json.loads(cli(Path(world.root), "trace", world.replay_failed).output)
    assert (t4["provenance"], t4["provenance_reason"]) == ("simulated", "replay_key")
    assert t4["links"]["prediction"]["status"] == "error" and t4["links"]["input"]["state"] == "none"

    # a failed prediction: the router's 5xx and the worker's error, not exported yet
    t3 = json.loads(cli(Path(world.root), "trace", world.failed[0]["pid"]).output)["links"]
    assert t3["prediction"]["status"] == "error" and t3["request"]["attempt_status"] == "error"
    assert [a["status"] for a in t3["route"]["answers"]] == [world.failed[0]["status"]]
    assert t3["export"]["state"] == "none"

    # a live client's key shaped like F01's replay key: routed, so live (never moved to the replays)
    t5 = json.loads(cli(Path(world.root), "trace", world.rp_shaped["pid"]).output)
    assert (t5["provenance"], t5["provenance_reason"], t5["route_record"]) == ("live", "routed", "present")
    assert t5["links"]["prediction"]["status"] == "error"

    # a retried key: each attempt shows its own router answer and outcome, never the other attempt's
    first, second = (
        json.loads(cli(Path(world.root), "trace", pid).output)["links"] for pid in world.retry["pids"]
    )
    assert [a["status"] for a in first["route"]["answers"]] == [world.retry["statuses"][0]]
    assert [a["status"] for a in second["route"]["answers"]] == [200]
    assert (first["request"]["attempt"], first["request"]["attempt_status"]) == (1, "error")
    assert first["request"]["superseded_by_attempt"] == 2 and first["request"]["request_state"] is None
    assert (second["request"]["attempt"], second["request"]["attempt_status"]) == (2, "ok")
    assert second["request"]["request_state"] == "ok" and second["request"]["superseded_by_attempt"] is None

    # an unknown id is not found (exit 1), never an empty success
    unknown = cli(Path(world.root), "trace", "pa-" + "0" * 32 + ".0")
    assert unknown.exit_code == 1 and json.loads(unknown.output)["found"] is False

    # the same correlation in the built page and export: no label value, no subject id
    d, out = built
    traced = {tr["prediction_id"]: tr for tr in d["traces"]}
    assert traced[p["pid"]]["links"]["experiment"]["assigned_arm"] == p["arm"]
    html = (out / "dashboard.html").read_text(encoding="utf-8")
    assert f'data-prediction="{p["pid"]}"' in html and f'data-prediction="{world.reviewed}"' in html
    subjects = [s for (s,) in rows_of(paths.control_db, "SELECT subject_id FROM ab_assignments")]
    assert subjects and not any(s in html or s in json.dumps(d) for s in subjects)


# ----------------------------------------------------------------------------- O01-S2

T_BARE = datetime(2026, 10, 20, 9, 0, tzinfo=UTC)
CAND_A, CAND_B, CAND_C = ("sha256:" + x * 64 for x in "abc")
NOT_MEASURED_TEXT = {
    "not_measured": "未計測",
    "not_arrived": "未到着",
    "immature": "未成熟",
    "insufficient": "被覆不足",
    "unknown": "不明",
    "unavailable": "取得不能",
}


def old_ledger(root: Path, upto: int) -> None:
    """A ledger made by an older version: only the migrations up to `upto` were applied (W01-W04)."""
    from mlops_factory.canonical import sha256_hex
    from mlops_factory.control.db import _migrations, _split_sql

    db = FactoryPaths(root).control_db
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL,"
            " checksum TEXT NOT NULL, applied_at TEXT NOT NULL)"
        )
        for version, name, sql in _migrations():
            if version > upto:
                break
            for stmt in _split_sql(sql):
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_migrations VALUES (?,?,?,?)",
                (version, name, sha256_hex(sql.encode()), "2026-01-01T00:00:00Z"),
            )
        conn.commit()


def assert_shown_as_state(d: dict[str, Any], html: Page, v: dict[str, Any]) -> None:
    """A value that is not measured has no number in the JSON, and its page cell shows the state label."""
    assert v["value"] is None, (v["metric"], v["state"])
    cells = [c for c in html.cells if c.get("data-metric") == v["metric"] and c.get("data-row") == v["row"]]
    assert len(cells) == 1, (v["metric"], len(cells))
    assert cells[0]["data-src"] == " ".join(v["sources"]), v["metric"]
    for c in cells:
        assert c["data-state"] == v["state"], (v["metric"], c["data-state"], v["state"])
        assert NOT_MEASURED_TEXT[v["state"]] in c["text"], (v["metric"], v["state"])
        assert not re.search(r"\d", c["text"]), (v["metric"], "a number in a value that is not measured")


def test_unknown_and_missing_are_never_zero_or_healthy(tmp_path: Path) -> None:
    """O01-S2: a source an older ledger lacks is `unavailable`; predictions without labels show labels
    `not_arrived` (due) or `immature` (not due); quality without mature cohorts is `immature` or
    `insufficient`, never 0; no request means latency `not_measured`; an unknown Claude cost is `unknown`
    (not 0); no drift report, job, review or loop is `not_measured`; a plan that never started counts
    nothing. Such values carry no number in the JSON or the CSV and the page shows their state label."""
    from mlops_factory.abtest.plan import make_plan
    from mlops_factory.abtest.store import ABStore
    from mlops_factory.approval.tokens import load_token_hashes, register_actor
    from mlops_factory.contracts.base import Role
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.feedback.intake import FeedbackIntake
    from mlops_factory.feedback.replay import VirtualClock
    from mlops_factory.feedback.rules import CoveragePolicy
    from mlops_factory.testing.kits import feedback as fkit

    # (a) an older ledger: W01-W04 tables only
    old = fkit.bare_project(tmp_path / "old")
    shutil.rmtree(old.factory)
    old_ledger(old.root, upto=3)
    d_old = build(old.root, tmp_path / "old-out")
    p_old = page(tmp_path / "old-out" / "dashboard.html")
    for section in ("errors", "latency", "labels", "quality", "experiments", "review"):
        got = values(d_old, section)
        assert got and {v["state"] for v in got} == {"unavailable"}, (section, {v["state"] for v in got})
        for v in got:
            assert_shown_as_state(d_old, p_old, v)
            for sid in v["sources"]:
                src = next(s for s in d_old["sources"] if s["id"] == sid)
                assert src["kind"] == "ledger_table" and src["present"] is False
    assert one(d_old, "queues", "jobs")["state"] == "not_measured"  # the table exists, nothing in it
    assert d_old["snapshot"]["migrations"] == [1, 2, 3]

    # (b) a current ledger whose sources hold nothing to measure yet
    paths = fkit.bare_project(tmp_path / "cur")
    clock = VirtualClock(T_BARE)
    due = fkit.Recorder(paths, "fraud_demo", CAND_A, clock, release_id="rel-due")
    due.predict([{"fraud_score": 0.2}, {"fraud_score": 0.7}, {"fraud_score": 0.9}])
    due.close()
    clock.set(datetime.now(UTC) - timedelta(hours=1))
    fresh = fkit.Recorder(paths, "fraud_demo", CAND_B, clock, release_id="rel-fresh")
    fresh.predict([{"fraud_score": 0.4}, {"fraud_score": 0.5}])
    fresh.close()
    broken = fkit.Recorder(paths, "fraud_demo", CAND_C, clock, release_id="rel-broken")
    broken.fail(1)
    broken.close()
    token = register_actor(paths, "owner", Role.data_owner)
    with FeedbackIntake(paths, tokens=load_token_hashes(paths)) as intake:
        intake.decide_coverage(
            token, "fraud_demo", CoveragePolicy(0.5, 1), reason="o01 test (synthetic)", channel="library"
        )
    three_hours_ago = datetime.now(UTC) - timedelta(hours=3)
    with Ledger(paths.control_db, clock=lambda: three_hours_ago) as led:  # a queue nobody serves
        stuck, _ = led.submit_job("train", "o01-stuck-0", {"i": 0}, actor="t", case_id="fraud_demo")
        led.transition(stuck.job_id, "reserved", expected_version=stuck.version, actor="t")
        led.submit_job("train", "o01-stuck-1", {"i": 1}, actor="t", case_id="fraud_demo")
    with Ledger(paths.control_db) as led:
        budget = Budget(led)
        budget.set_limits("session:claude", {"llm_usd_estimated": 5.0}, source="o01-test")
        res = budget.reserve(["session:claude"], {"llm_usd_estimated": 1.0}, key="o01-unknown", actor="t")
        budget.settle(res.reservation_id, {}, actor="t", unknown=["llm_usd_estimated"])
    now = datetime.now(UTC)
    plan = make_plan(
        experiment_id="o01-idle",
        case="fraud_demo",
        salt="o01-idle",
        starts_at=now + timedelta(days=1),
        ends_at=now + timedelta(days=4),
        created_at=now,
    )
    with ABStore.for_paths(paths) as store:
        store.register_plan(plan)
    d = build(paths.root, tmp_path / "cur-out")
    html = page(tmp_path / "cur-out" / "dashboard.html")

    expected = [
        ("labels", "labelled", {"release_id": "rel-due"}, "not_arrived"),
        ("labels", "coverage_due", {"release_id": "rel-due"}, "not_arrived"),
        ("labels", "labelled", {"release_id": "rel-fresh"}, "not_arrived"),
        ("labels", "coverage_due", {"release_id": "rel-fresh"}, "immature"),
        ("quality", "average_precision", {"candidate": CAND_A}, "insufficient"),
        ("quality", "average_precision", {"candidate": CAND_B}, "immature"),
        ("latency", "inference_latency_p50", {"release_id": "rel-broken"}, "not_measured"),
        ("latency", "inference_latency_p95", {"release_id": "rel-broken"}, "not_measured"),
        ("drift", "verdict", {"case": "fraud_demo"}, "not_measured"),
        ("budget", "claude_cost_usd", {"scope": "claude"}, "unknown"),
        ("budget", "committed", {"scope": "session:claude"}, "unknown"),
        ("budget", "remaining", {"scope": "session:claude"}, "unknown"),
        ("review", "items", {}, "not_measured"),
        ("operations", "observations", {}, "not_measured"),
        ("records", "export_high_water", {}, "not_measured"),
        ("experiments", "assignments", {"arm": "control"}, "not_measured"),
        ("experiments", "outcomes", {"arm": "treatment"}, "not_measured"),
    ]
    for section, metric, labels, state in expected:
        v = one(d, section, metric, **labels)
        assert v["state"] == state, (section, metric, labels, v["state"], state)
        assert_shown_as_state(d, html, v)
    # a stuck queue is visible: two jobs waiting for three hours, the queue wait measured (a lower bound)
    waiting = one(d, "queues", "waiting", operation="train")
    oldest = one(d, "queues", "oldest_waiting", operation="train")
    assert (waiting["value"], oldest["state"]) == (2, "measured") and oldest["value"] >= 3 * 3600 - 60
    wait95 = one(d, "queues", "queue_wait_p95", operation="train")
    assert wait95["state"] == "measured" and wait95["n"] == 2 and "still waiting" in (wait95["note"] or "")
    claude = one(d, "budget", "claude_cost_usd")
    assert claude["estimated"] is True and "lower bound" in (claude["note"] or "")
    # the failed request is still an error measurement (errors are counted, the latency of ok answers is not)
    broken_errors = one(d, "errors", "inference_errors", release_id="rel-broken")
    assert (broken_errors["state"], broken_errors["value"], broken_errors["n"]) == ("measured", 1, 1)
    assert broken_errors["provenance"] == "live"  # no replay marker: live, with the router-record qualifier
    unrouted = one(d, "errors", "attempts_without_router_record", release_id="rel-broken")
    assert (unrouted["value"], unrouted["n"]) == (1, 1)
    # no value that is not measured has a number anywhere; nothing claims health
    for section in d["sections"]:
        for v in values(d, section):
            if v["state"] != "measured":
                assert v["value"] is None, (section, v["metric"])
    with (tmp_path / "cur-out" / "metrics.csv").open(encoding="utf-8") as fh:
        for line in csv.DictReader(fh):
            if line["state"] != "measured":
                assert line["value"] == "", (line["section"], line["metric"], line["state"])
    text = (tmp_path / "cur-out" / "dashboard.html").read_text(encoding="utf-8").lower()
    assert "healthy" not in text and "正常" not in text

    # a time in the future is refused (labels not yet due would count as due); outside a project: 3
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    assert cli(paths.root, "build", "--out", str(tmp_path / "x"), "--as-of", future).exit_code == 64
    nowhere = tmp_path / "not-a-project"
    nowhere.mkdir()
    assert cli(nowhere, "build").exit_code == 3 and not (tmp_path / "x").exists()
    assert cli(paths.root, "build", "--out", str(tmp_path / "x"), "--profile", "huge").exit_code == 64


def test_review_unreadable_records_and_failed_sections_show_as_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review regression (2026-11-17): records the owning APIs can no longer read (written around them) and
    a section whose reader fails are shown as `unavailable`, in place, with the reason; one unreadable
    traced record never aborts the build (exit 0), and 64 stays for refused arguments."""
    from mlops_factory.feedback.replay import VirtualClock
    from mlops_factory.obs.dashboard import collect
    from mlops_factory.testing.kits import feedback as fkit

    paths = fkit.bare_project(tmp_path)
    rec = fkit.Recorder(paths, "fraud_demo", CAND_A, VirtualClock(T_BARE))
    rec.predict([{"fraud_score": 0.5}])
    rec.close()
    broken_pid = "pa-" + "e" * 32 + ".0"
    with closing(sqlite3.connect(paths.control_db)) as conn:  # damage that no owning API would write
        conn.execute(
            "INSERT INTO ab_plans VALUES ('sha256:"
            + "f" * 64
            + "', 'o01-broken', 1, 'fraud_demo', '[1]', '2026-11-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO events(ts, entity, entity_id, kind, actor, detail_json, prev_hash, hash)"
            " VALUES ('2026-11-01T00:00:00Z', 'release', 'fraud_demo', 'release_recorded', 't', ?, '0', "
            "'h-o01')",
            (json.dumps({"release_id": "rel-damaged", "candidate": CAND_A}),),
        )
        key = rows_of(paths.control_db, "SELECT idempotency_key FROM prediction_requests")[0][0]
        conn.execute(
            "INSERT INTO prediction_events(prediction_id, idempotency_key, attempt, record_index, status,"
            " event_json, recorded_at) VALUES (?, ?, 9, 0, 'ok', '{not json', '2026-11-01T00:00:00Z')",
            (broken_pid, key),
        )
        conn.commit()

    def failing(ctx: Any) -> list[Any]:
        raise RuntimeError("o01 injected section failure")

    failing.__name__ = "queues"
    monkeypatch.setattr(
        collect, "COLLECTORS", tuple(failing if c.__name__ == "queues" else c for c in collect.COLLECTORS)
    )
    res = cli(paths.root, "build", "--out", str(tmp_path / "out"), "--trace", broken_pid)
    assert res.exit_code == 0, res.output[-300:]
    d = json.loads((tmp_path / "out" / "dashboard.json").read_text(encoding="utf-8"))
    plan = one(d, "experiments", "assignments", experiment_id="o01-broken")
    assert (plan["state"], plan["note"]) == ("unavailable", "plan unreadable")
    gen = one(d, "releases", "route_generation", release_id="rel-damaged")
    assert gen["state"] == "unavailable" and gen["value"] is None
    for metric in ("evaluation_verdict", "evaluation_isolation"):
        assert one(d, "releases", metric, release_id="rel-damaged")["state"] == "unavailable"
    failed = one(d, "queues", "section")
    assert failed["state"] == "unavailable" and failed["note"] == "section failed: RuntimeError"
    html = (tmp_path / "out" / "dashboard.html").read_text(encoding="utf-8")
    queues_html = re.search(r'<section id="sec-queues".*?</section>', html, re.S)
    assert queues_html is not None and "表示する記録はない" not in queues_html.group(0)
    assert "取得不能" in queues_html.group(0) and "section failed: RuntimeError" in queues_html.group(0)
    with (tmp_path / "out" / "metrics.csv").open(encoding="utf-8") as fh:
        lines = [r for r in csv.DictReader(fh) if r["section"] == "queues"]
    assert [(r["metric"], r["state"], r["value"]) for r in lines] == [("section", "unavailable", "")]
    trace = next(t for t in d["traces"] if t["prediction_id"] == broken_pid)
    assert trace["found"] is False and trace["links"]["prediction"]["state"] == "unavailable"


# ----------------------------------------------------------------------------- O01-S3


def resolve_source(src: dict[str, Any], root: Path, conn: sqlite3.Connection) -> None:
    """Check, from the project itself, that a source names something that is (or, when `present` is
    False, is not) there: ledger rows of that table, filter and seq range; a ledger event with that
    hash; a file or document with that digest; a directory."""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    kind = src["kind"]
    sid = src["id"]
    if kind == "ledger_table":
        assert (src["table"] in tables) == src["present"], (sid, src["table"])
    elif kind == "ledger_event":
        lo, _hi = src["seq"]
        got = conn.execute("SELECT hash FROM events WHERE seq=?", (lo,)).fetchone()
        assert got is not None and got[0] == src["digest"], (sid, lo)
    elif kind == "ledger_rows":
        table = src["table"]
        assert table in tables, (sid, table)
        cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}
        where = {k: v for k, v in src["where"].items() if k in cols}
        clause = " AND ".join(f'"{k}" IS ?' for k in where) or "1"
        args = list(where.values())
        if src["seq"]:
            lo, hi = src["seq"]
            ends = conn.execute(
                f'SELECT count(*) FROM "{table}" WHERE seq IN (?, ?) AND {clause}', [lo, hi, *args]
            )
            assert ends.fetchone()[0] == (1 if lo == hi else 2), (sid, "seq range ends")
            n = conn.execute(
                f'SELECT count(*) FROM "{table}" WHERE seq BETWEEN ? AND ? AND {clause}', [lo, hi, *args]
            )
            assert n.fetchone()[0] >= (src["rows"] or 1), (sid, "rows in range")
        elif src["rows"] is not None and set(src["where"]) <= cols:
            n = conn.execute(f'SELECT count(*) FROM "{table}" WHERE {clause}', args).fetchone()[0]
            assert n == src["rows"], (sid, table, n, src["rows"])
    elif kind in ("file", "document"):
        p = root / src["path"]
        if src["present"]:
            assert p.is_file(), (sid, src["path"])
            if src["digest"]:
                assert sha256_file(p) == src["digest"], (sid, src["path"])
        else:
            assert not p.is_file() or (src["digest"] and sha256_file(p) != src["digest"]), (sid, src["path"])
    elif kind == "directory":
        assert (root / src["path"]).is_dir() == src["present"], (sid, src["path"])
    else:
        raise AssertionError(f"unknown source kind {kind}")


@pytest.mark.slow
def test_every_value_links_to_its_source(
    world: World, built: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """O01-S3: every displayed value (JSON, CSV and page) names at least one source, every source id is
    listed, and every listed source resolves in the project: the ledger rows (table, filter, seq range,
    row count), the ledger event (seq and hash), the stored file or document (digest), or is marked as
    missing exactly when it is missing. Sources of particular values are the records they come from."""
    from mlops_factory.runtime import releases

    d, out = built
    root = Path(world.root)
    # reading a project with predictions, feedback, review, A/B, loop and drift records writes nothing
    # (F01's and F02's readers run on the in-memory copy)
    # the world's writers may leave a WAL that a reader's last close would checkpoint (same rows, new bytes):
    # fold it in first, so the comparison sees only what the build writes
    for db in root.rglob("*.sqlite"):
        if Path(f"{db}-wal").is_file():
            with closing(sqlite3.connect(db)) as con:
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    before = tree_digest(root)
    build(root, tmp_path / "again")
    assert tree_digest(root) == before
    by_id = {s["id"]: s for s in d["sources"]}
    assert len(by_id) == len(d["sources"])
    used: set[str] = set()
    n_values = 0
    for section in d["sections"]:
        for v in values(d, section):
            n_values += 1
            assert v["sources"], (section, v["metric"])
            assert set(v["sources"]) <= set(by_id), (section, v["metric"])
            used |= set(v["sources"])
    for tr in d["traces"]:
        for name, ln in tr["links"].items():
            assert ln["sources"] and set(ln["sources"]) <= set(by_id), (tr["prediction_id"], name)
            used |= set(ln["sources"])
    assert n_values > 80 and used == set(by_id)  # every listed source is used, none dangles
    with closing(sqlite3.connect(f"file:{world.paths.control_db}?mode=ro", uri=True)) as conn:
        for s in d["sources"]:
            resolve_source(s, root, conn)

    # the page: every value cell links to source rows that are anchors of the sources table
    html = page(out / "dashboard.html")
    assert len(html.cells) == n_values
    for c in html.cells:
        ids = c["data-src"].split()
        assert ids and all(i in html.ids and i in by_id for i in ids), c.get("data-metric")
    # the CSV: one line per value, each with its sources
    with (out / "metrics.csv").open(encoding="utf-8") as fh:
        lines = list(csv.DictReader(fh))
    assert len(lines) == n_values
    assert all(line["sources"] and set(line["sources"].split()) <= set(by_id) for line in lines)

    # particular values come from the records they describe
    drift = one(d, "drift", "concept_signal", provenance="live")
    assert [by_id[s]["digest"] for s in drift["sources"]] == [world.drift_live]
    sim_drift = one(d, "drift", "verdict", provenance="simulated")
    assert by_id[sim_drift["sources"][0]]["digest"] == world.drift_sim
    record = releases.history(world.paths, CASE)[-1]
    iso = one(d, "releases", "evaluation_isolation", release_id=record.release_id)
    assert by_id[iso["sources"][0]]["digest"] == record.evaluation_report
    gen = one(d, "releases", "route_generation", release_id=record.release_id)
    ev = by_id[gen["sources"][0]]
    assert ev["kind"] == "ledger_event"
    detail = rows_of(world.paths.control_db, "SELECT detail_json FROM events WHERE seq=?", ev["seq"][0])[0][0]
    assert json.loads(detail)["release_id"] == record.release_id
    cost = one(d, "budget", "claude_cost_usd")
    assert {by_id[s]["table"] for s in cost["sources"]} == {"charges"}
    assert cost["estimated"] is True and math.isclose(cost["value"], world.usd) and cost["n"] == 2
    for q in (50, 95):
        wait = one(d, "queues", f"queue_wait_p{q}", operation="train")
        assert {by_id[s]["table"] for s in wait["sources"]} == {"jobs", "events"}
        assert (wait["value"], wait["n"]) == (nearest_rank(world.waits, q), len(world.waits))
    timeouts = one(d, "queues", "timeouts", operation="train")
    assert (timeouts["value"], timeouts["n"]) == (1, len(world.waits))
    loop = one(d, "operations", "observations", loop="opsloop-anomaly_demo-o01-live")
    lsrc = by_id[loop["sources"][0]]
    assert (lsrc["table"], lsrc["where"]["entity_id"]) == ("events", "opsloop-anomaly_demo-o01-live")
    s5xx = [v for v in values(d, "errors", "http_5xx") if v["state"] == "measured" and v["value"]]
    assert s5xx and all(by_id[s]["table"] == "route_requests" for v in s5xx for s in v["sources"])


# ----------------------------------------------------------------------------- O01-S4

OPERATIONAL = {
    "attempts",
    "inference_errors",
    "timeouts",
    "rejected",
    "error_rate",
    "router_requests",
    "http_5xx",
    "http_504",
    "http_4xx",
    "http_5xx_rate",
}


@pytest.mark.slow
def test_errors_quality_native_and_simulated_are_distinguished(
    world: World, built: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """O01-S4: the injected failures appear as operational errors (router 5xx, worker errors and the
    timeout), never in the quality sections; the drift report's concept drift and the mature-label
    quality appear only in the quality family. The native guarantee scope is a banner and every release
    shows its evaluation isolation. Replayed predictions, replay labels and the simulated drift report
    are in SIMULATED rows, and the live figures equal what the live traffic alone gives."""
    from sklearn.metrics import average_precision_score

    d, out = built
    db = world.paths.control_db

    # errors: exactly the failures the test injected, in the operational family only
    live_router = values(d, "errors", provenance="live")
    statuses = [f["status"] for f in world.failed] + [world.timeout["status"], *world.retry["statuses"]]
    statuses.append(world.rp_shaped["status"])
    assert sum_of(live_router, "http_5xx") == sum(s >= 500 for s in statuses) == N_FAIL + 3
    assert sum_of(live_router, "http_504") == 1
    # the live traffic the test sent: answered predictions, failures, the timeout, both attempts of the
    # retried key and the answers after the redeploy
    answered = [x["pid"] for x in world.live] + [world.retry["answered"]] + world.redeployed["pids"]
    assert sum_of(live_router, "attempts") == len(answered) + N_FAIL + 1 + 1 + 1
    assert sum_of(live_router, "inference_errors") == N_FAIL + 2 and sum_of(live_router, "timeouts") == 1
    # every live request of the world went through the router: the qualifier counts none without a record
    assert sum_of(live_router, "attempts_without_router_record") == 0
    # the replays, the failed replay included (never a live error), and nothing of unknown provenance
    sim_errors = values(d, "errors", provenance="simulated")
    assert sum_of(sim_errors, "attempts") == N_REPLAY + 1 and sum_of(sim_errors, "inference_errors") == 1
    live_keys = len(answered) - 1 + N_FAIL + 1 + 1 + 1  # the retried key is one reservation
    assert sum_of(values(d, "records", "reservations", provenance="live"), "reservations") == live_keys
    sim_res = values(d, "records", "reservations", provenance="simulated")
    assert sum_of(sim_res, "reservations") == N_REPLAY + 1
    for section in ("labels", "quality", "drift"):
        got = values(d, section)
        assert got and all(v["family"] == "quality" for v in got), section
        assert not {v["metric"] for v in got} & OPERATIONAL, section
    for section in ("errors", "latency"):
        assert all(v["family"] == "operational" for v in values(d, section)), section

    # live latency = nearest-rank over the live ok answers only (read here from the events)
    live_ids = set(answered)
    lat: dict[str, list[float]] = {}
    for (event_json,) in rows_of(db, "SELECT event_json FROM prediction_events WHERE status='ok'"):
        ev = json.loads(event_json)
        if ev["prediction_id"] in live_ids:
            lat.setdefault(ev["release_id"], []).append(float(ev["latency_ms"]))
    assert sum(len(x) for x in lat.values()) == len(answered)
    for release, xs in lat.items():
        for q in (50, 95):
            v = one(d, "latency", f"inference_latency_p{q}", release_id=release, provenance="live")
            assert v["state"] == "measured" and v["n"] == len(xs), (release, q)
            assert math.isclose(v["value"], nearest_rank(xs, q), rel_tol=0, abs_tol=1e-9), (release, q)

    replayed: list[float] = []
    for pid, event_json in rows_of(db, "SELECT prediction_id, event_json FROM prediction_events"):
        if pid in set(world.replay):
            replayed.append(float(json.loads(event_json)["latency_ms"]))
    assert len(replayed) == N_REPLAY and N_REPLAY % 2 == 0
    for q in (50, 95):
        v = one(d, "latency", f"inference_latency_p{q}", provenance="simulated")
        assert (v["n"], v["value"]) == (N_REPLAY, nearest_rank(replayed, q)), q

    # quality: the simulated mature cohorts give the case metric over the replayed labels (sklearn here)
    a = world.candidates[0]
    rep = set(world.replay)
    truth, score = [], []
    labels = dict(rows_of(db, "SELECT prediction_id, label_json FROM feedback_events WHERE channel='replay'"))
    for pid, event_json in rows_of(db, "SELECT prediction_id, event_json FROM prediction_events"):
        if pid in rep:
            truth.append(json.loads(labels[pid]))
            score.append(json.loads(event_json)["output"]["anomaly_score"])
    sim_q = one(d, "quality", "average_precision", candidate=a, provenance="simulated")
    assert sim_q["state"] == "measured" and sim_q["n"] == N_REPLAY and sim_q["simulated"] is True
    assert math.isclose(sim_q["value"], float(average_precision_score(truth, score)), abs_tol=1e-12)
    live_q = values(d, "quality", "average_precision", provenance="live")
    assert live_q and {v["state"] for v in live_q} == {"immature"}  # the live labels are not due yet
    concept = one(d, "drift", "concept_signal", provenance="live")
    assert (concept["value"], concept["family"]) == ("drift", "quality")

    # the page: separate sections and families; the 5xx cells sit in the operational section
    html = page(out / "dashboard.html")
    by_section: dict[str, set[str]] = {}
    for c in html.cells:
        by_section.setdefault(c["section"], set()).add(c["data-metric"])
    assert {"http_5xx", "timeouts", "inference_errors"} <= by_section["errors"]
    assert not by_section["quality"] & OPERATIONAL and not by_section["drift"] & OPERATIONAL
    raw = (out / "dashboard.html").read_text(encoding="utf-8")
    assert (
        'data-section="errors"' in raw
        and 'data-family="operational"' in raw
        and 'data-family="quality"' in raw
    )

    # native: a banner with the guarantee scope; releases show their evaluation isolation
    assert d["guarantees"]["profile"] == "native" and d["guarantees"]["evaluation_isolations"] == [
        "native_logical"
    ]
    banner = re.search(r'<div class="banner native" id="guarantees"[^>]*>(.*?)</div>', raw, re.S)
    assert banner is not None and "論理分離" in banner.group(1) and "native_logical" in banner.group(1)
    isolations = values(d, "releases", "evaluation_isolation")
    assert isolations and {v["value"] for v in isolations} == {"native_logical"}

    # simulated: every simulated value is marked and badged; live rows hold no replayed prediction
    for section in d["sections"]:
        for v in values(d, section, provenance="simulated"):
            assert v["simulated"] is True, (section, v["metric"])
    sim_cells = [c for c in html.cells if c.get("data-simulated") == "true"]
    assert sim_cells and all("SIMULATED" in c["text"] for c in sim_cells)
    assert all(c.get("data-simulated") == "false" for c in html.cells if "SIMULATED" not in c["text"])
    sim_labels = one(d, "labels", "predictions", provenance="simulated")
    assert sim_labels["value"] == N_REPLAY
    live_preds = sum_of(values(d, "labels", provenance="live"), "predictions")
    assert live_preds == len(answered)  # only the live answers (the failed ones gave no prediction)
    assert re.search(r'<h3 class="prov-simulated" data-provenance="simulated">SIMULATED', raw)

    # a past --as-of: review items created after it are not counted (no negative waiting age)
    created = rows_of(db, "SELECT min(created_epoch) FROM review_items")[0][0]
    early = build(
        Path(world.root),
        tmp_path / "early",
        "--as-of",
        datetime.fromtimestamp(created - 3600, UTC).isoformat(),
    )
    assert one(early, "review", "items")["state"] == "not_measured"
    assert not [v for v in values(early, "review") if v["metric"].endswith("_age_p50")]


# ----------------------------------------------------------------------------- O01-S5

SMS = "WINNER!! Call 09061701461 now to claim your prize <script>alert('o01')</script>"
RAW_TAGS = {
    "script",
    "link",
    "img",
    "iframe",
    "object",
    "embed",
    "base",
    "form",
    "audio",
    "video",
    "source",
    "svg",
}


def test_exports_hold_no_raw_inputs_and_html_is_self_contained(tmp_path: Path) -> None:
    """O01-S5: an input field the release summarises, a model output, a customer's purchase basket (the
    label of a recommendation), an A/B subject (a customer id), a client's idempotency key and free text
    a client or person wrote (an exposure reason, a kill-switch reason) are all in the ledger, and none
    of them is in the page, the JSON or the CSV. The page loads nothing: no script, no external
    reference, a CSP that allows nothing but inline style, escaped text; the CSV has no formula cell."""
    from mlops_factory.abtest.plan import Guardrail, PlannedValue, make_plan
    from mlops_factory.abtest.store import ABStore, ExposureRow, OutcomeRow, PredictionRow
    from mlops_factory.contracts.base import Role
    from mlops_factory.contracts.manifests import ModelRef
    from mlops_factory.control.budget import STOP_FLAG, Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.feedback.ledger import FeedbackLedger
    from mlops_factory.feedback.models import Actor, FeedbackSubmission
    from mlops_factory.feedback.replay import VirtualClock
    from mlops_factory.obs.dashboard.export import cell
    from mlops_factory.serving.app import InferenceOutcome
    from mlops_factory.serving.records import PredictionStore, ReleaseRef
    from mlops_factory.testing.kits import feedback as fkit

    paths = fkit.bare_project(tmp_path)
    now = datetime.now(UTC)
    clock = VirtualClock(now - timedelta(minutes=30))
    key = "smsCANARYkey-free-prize-0906"
    release = ReleaseRef(
        release_id="rel-canary",
        case="forecast_demo",
        candidate=CAND_A,
        model=ModelRef(name="synthetic-forecast", version=1, artifact_digest=CAND_A),
        summary_fields=("demand_lag_1",),
    )
    record = {"demand_lag_1": 987654.3217531, "station_note": SMS}
    with closing(PredictionStore.open(paths.control_db, release, clock=clock.epoch)) as store:
        res = store.reserve(key, "req-canary", [record], wait_s=0)
        output = {"prediction": 4321.9876543}
        store.record(
            InferenceOutcome(
                request_id="req-canary",
                candidate=CAND_A,
                model_version=1,
                input_digest=res.input_digest,
                n_records=1,
                predictions=[output],
                latency_ms=3.0,
                reservation=res,
                response_body=json.dumps({"predictions": [output]}).encode(),
            )
        )
        store.done(res)
    forecast_pid = f"{res.prediction_id}.0"
    event = json.loads(rows_of(paths.control_db, "SELECT event_json FROM prediction_events")[0][0])
    summary = [str(v) for v in event["feature_summary"].values()]
    assert summary and str(event["output"]["prediction"]) == "4321.9876543"  # really in the ledger

    rec = fkit.Recorder(paths, "recommendation_demo", CAND_B, clock, release_id="rel-reco")
    reco_pid = rec.predict([{"items": ["CANARYOUTITEM1", "CANARYOUTITEM2"]}])[0]
    rec.close()
    basket = ["CANARYBASKETAA", "CANARYBASKETBB"]
    with FeedbackLedger.open(paths) as ledger:
        ledger.append(
            FeedbackSubmission(
                feedback_id="o01-basket",
                prediction_id=reco_pid,
                label=basket,
                source="original",
                observed_at=now,
            ),
            Actor("o01-svc", Role.service),
            channel="api",
            now=now,
        )
    subject = "CUSTCANARY9001"
    human = PlannedValue(value=0.1, source="human")
    plan = make_plan(
        experiment_id="o01-canary",
        case="recommendation_demo",
        salt="o01-canary",
        starts_at=now - timedelta(hours=1),
        ends_at=now + timedelta(days=2),
        created_at=now - timedelta(hours=1),
        baseline=human,
        mde=PlannedValue(value=0.05, source="human"),
        guardrails=[Guardrail(name="fallback_rate", max_value=human)],
    )
    with ABStore.for_paths(paths) as ab:
        digest = ab.register_plan(plan)
        ab.start(digest)
        arm = ab.assign(digest, subject).arm
        ab.record_predictions(digest, [PredictionRow(reco_pid[:-2], subject, arm, datetime.now(UTC))])
        ab.record_exposures(
            digest, [ExposureRow("o01-exp", reco_pid[:-2], False, datetime.now(UTC), reason=SMS)]
        )
        ab.record_outcomes(
            digest, [OutcomeRow("o01-out", subject, 1.0, datetime.now(UTC), datetime.now(UTC))]
        )
    with Ledger(paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="o01-operator", reason=SMS)

    out = tmp_path / "out"
    d = build(paths.root, out, "--trace", forecast_pid, "--trace", reco_pid)
    assert {t["prediction_id"] for t in d["traces"] if t["found"]} == {forecast_pid, reco_pid}
    reco_trace = next(t for t in d["traces"] if t["prediction_id"] == reco_pid)["links"]
    assert reco_trace["experiment"]["exposure"] == "not_shown" and reco_trace["experiment"]["outcomes"] == 1
    assert reco_trace["experiment"]["exposure_reason"].startswith("text-sha256:")  # free text is digested
    assert reco_trace["feedback"]["status"] == "labelled"

    canaries = [
        SMS,
        "WINNER",
        "09061701461",
        "<script",
        "alert(",
        key,
        "smsCANARY",
        subject,
        "CUSTCANARY",
        *basket,
        "CANARYBASKET",
        "CANARYOUTITEM",
        "4321.9876543",
        *summary,
        "987654.3217531",
    ]
    files = {
        name: (out / name).read_text(encoding="utf-8")
        for name in ("dashboard.html", "dashboard.json", "metrics.csv")
    }
    for name, text in files.items():
        leaked = [i for i, c in enumerate(canaries) if c in text]
        assert not leaked, (name, leaked)  # indexes only: the canaries are not printed

    # the page loads nothing and runs nothing
    html = page(out / "dashboard.html")
    raw = files["dashboard.html"]
    assert not RAW_TAGS & set(html.tags), sorted(RAW_TAGS & set(html.tags))
    csp = [v for tag, k, v in html.refs if tag == "meta" and "default-src" in v]
    assert len(csp) == 1 and "default-src 'none'" in csp[0] and "script-src 'none'" in csp[0]
    for tag, attr, value in html.refs:
        if tag == "meta":
            continue
        assert attr == "href" and value.startswith("#"), (tag, attr)
    assert not re.search(r"(?i)(https?:|//|@import|url\()", "".join(html.styles))
    assert not re.search(r"(?i)(?<![-\w])(src|srcset|action|on[a-z]+)\s*=", raw)  # no source, no handler
    # text is escaped: a generated note with '<' is an entity in the markup, not a tag
    assert "&lt; 20" in raw and "< 20" not in raw
    # the CSV: no cell that a spreadsheet would read as a formula
    with (out / "metrics.csv").open(encoding="utf-8") as fh:
        for line in csv.reader(fh):
            assert not any(
                c[:1] in ("=", "+", "@", "\t", "\r") or (c[:1] == "-" and not _is_number(c)) for c in line
            )
    assert cell("=HYPERLINK(1)") == "'=HYPERLINK(1)" and cell("-2+3") == "'-2+3" and cell(-0.5) == -0.5


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


# ----------------------------------------------------------------------------- reading while writers write


def test_snapshot_is_consistent_without_writing_or_blocking_the_ledger(tmp_path: Path) -> None:
    """The dashboard reads one consistent snapshot while the serving path keeps recording (every
    request's two events are seen with their request, never half of them), never makes a recording
    wait (each completion stays far below the store's 2 s record timeout) and never writes to the
    project: the ledger and every other file are byte-identical and untouched after a build."""
    from mlops_factory.feedback.replay import VirtualClock
    from mlops_factory.testing.kits import feedback as fkit

    paths = fkit.bare_project(tmp_path)
    clock = VirtualClock(datetime.now(UTC) - timedelta(hours=2))
    rec = fkit.Recorder(paths, "fraud_demo", CAND_A, clock)
    rec.predict([{"fraud_score": 0.1}, {"fraud_score": 0.2}])

    # a project the dashboard has never read: nothing in it changes when it is read the first time
    quiet = fkit.bare_project(tmp_path / "quiet")
    q = fkit.Recorder(quiet, "fraud_demo", CAND_A, clock)
    q.predict([{"fraud_score": 0.1}])
    q.close()
    before = tree_digest(quiet.root)
    build(quiet.root, tmp_path / "quiet-out")
    assert tree_digest(quiet.root) == before

    stop = threading.Event()
    spent: list[float] = []
    errors: list[str] = []

    def writer() -> None:
        while not stop.is_set():
            t0 = time.perf_counter()
            try:
                rec.predict([{"fraud_score": 0.3}, {"fraud_score": 0.4}])
            except Exception as exc:  # noqa: BLE001 - collected and asserted below
                errors.append(type(exc).__name__)
                return
            spent.append(time.perf_counter() - t0)

    th = threading.Thread(target=writer, daemon=True)
    th.start()
    try:
        seen = []
        for i in range(8):
            d = build(paths.root, tmp_path / f"out-{i}")
            events = one(d, "records", "events_recorded")["value"]
            reservations = one(d, "records", "reservations", case="fraud_demo")["value"]
            in_flight = one(d, "records", "in_flight", case="fraud_demo")[
                "value"
            ]  # reserved, not answered yet
            attempts = one(d, "errors", "attempts", case="fraud_demo")["value"]
            answered = reservations - in_flight
            assert events == 2 * attempts == 2 * answered, (i, events, reservations, in_flight, attempts)
            assert d["snapshot"]["journal_mode"] == "wal" and d["snapshot"]["read_ms"] < 1000
            seen.append(events)
    finally:
        stop.set()
        th.join(30)
        rec.close()
    assert not errors and len(spent) > 5, (errors, len(spent))
    assert max(spent) < 1.0, max(spent)
    assert seen == sorted(seen) and seen[-1] > seen[0]  # the writer kept going while the dashboard read
    before = tree_digest(paths.root)
    build(paths.root, tmp_path / "again-out")
    assert tree_digest(paths.root) == before


def test_review_snapshot_is_bounded_in_time_and_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review regression (2026-11-17): the copy ends by the timeout even when a writer takes the lock
    between opening and copying (a rollback-journal ledger; CPython's backup would retry for ever), and a
    ledger above the profile's share of its RSS target is not copied (`ledger_too_large`, every value
    `unavailable`), while a larger profile reads it."""
    import subprocess
    import sys
    import types

    from mlops_factory.obs.dashboard import snapshot
    from mlops_factory.profiles import get_profile
    from mlops_factory.testing.kits import feedback as fkit

    paths = fkit.bare_project(tmp_path / "locked")
    with closing(sqlite3.connect(paths.control_db)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE t(x INTEGER)")
        conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(1000)])
        conn.commit()
    holder: list[subprocess.Popen[str]] = []
    real = time.perf_counter

    def lock_now() -> float:  # a writer takes the exclusive lock just before the copy starts
        if not holder:
            holder.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "import sqlite3,sys,time; c=sqlite3.connect(sys.argv[1], isolation_level=None);"
                        " c.execute('BEGIN EXCLUSIVE'); print('locked', flush=True); time.sleep(5);"
                        " c.execute('COMMIT')",
                        str(paths.control_db),
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            assert holder[0].stdout is not None and holder[0].stdout.readline().strip() == "locked"
        return real()

    monkeypatch.setattr(
        snapshot,
        "time",
        types.SimpleNamespace(monotonic=time.monotonic, sleep=time.sleep, perf_counter=lock_now),
    )
    try:
        t0 = real()
        snap = snapshot.take(paths, timeout_s=0.5)
        spent = real() - t0
        snap.close()
    finally:
        for h in holder:
            h.kill()
            h.wait(10)
    assert holder and spent < 2.0, spent
    assert snap.problem is not None and snap.problem.startswith("ledger_busy"), snap.problem
    monkeypatch.undo()

    big = fkit.bare_project(tmp_path / "big")
    cap = snapshot.max_ledger_bytes(get_profile("lite"))
    assert cap < snapshot.max_ledger_bytes(get_profile("standard"))
    with closing(sqlite3.connect(big.control_db)) as conn:
        conn.execute("CREATE TABLE padding(b BLOB)")
        conn.execute("INSERT INTO padding VALUES (zeroblob(?))", (cap + 1024 * 1024,))
        conn.commit()
    lite = build(big.root, tmp_path / "lite-out")
    assert lite["snapshot"]["problem"].startswith("ledger_too_large") and lite["snapshot"]["read_ms"] is None
    assert {v["state"] for s in lite["sections"] for v in values(lite, s)} == {"unavailable"}
    assert (lite["snapshot"]["profile"], lite["snapshot"]["profile_source"]) == (
        "lite",
        "not recorded (make setup PROFILE=...): lite assumed",
    )
    standard = build(big.root, tmp_path / "standard-out", "--profile", "standard")
    assert standard["snapshot"]["problem"] is None and "padding" in standard["snapshot"]["tables"]
    # the profile `make setup` recorded is the default (the same file `factory setup` writes)
    big.runtime.mkdir(parents=True, exist_ok=True)
    (big.runtime / "profile.json").write_text(json.dumps(get_profile("standard").as_dict()), encoding="utf-8")
    recorded = build(big.root, tmp_path / "recorded-out")
    assert recorded["snapshot"]["problem"] is None and recorded["snapshot"]["profile"] == "standard"
    assert recorded["snapshot"]["profile_source"].startswith("recorded by setup")


def test_review_live_without_router_records_and_the_release_switch_in_force(tmp_path: Path) -> None:
    """Re-review regression (2026-11-17): (A) only a positive marker makes a request simulated - live
    predictions whose router records were pruned (the router keeps 24 h; fraud labels mature at 7 days) stay
    live, with their quality and errors, and a cohort cut by the pruning is not `mixed`; (C) a prediction made
    between a release operation's switch to a release and that operation's record links that record, not an
    earlier record of the same release id. Router records, release records and operations are written here
    directly (their writers need a running router and controller; the timing window is milliseconds)."""
    from sklearn.metrics import average_precision_score

    from mlops_factory.approval.tokens import load_token_hashes, register_actor
    from mlops_factory.contracts.base import Role
    from mlops_factory.feedback.intake import FeedbackIntake
    from mlops_factory.feedback.ledger import FeedbackLedger
    from mlops_factory.feedback.models import Actor, FeedbackSubmission
    from mlops_factory.feedback.replay import VirtualClock
    from mlops_factory.feedback.rules import CoveragePolicy
    from mlops_factory.testing.kits import feedback as fkit

    paths = fkit.bare_project(tmp_path)
    ten_days_ago = datetime.now(UTC) - timedelta(days=10)
    clock = VirtualClock(ten_days_ago)
    rec = fkit.Recorder(paths, "fraud_demo", CAND_A, clock, release_id="rel-live")
    scores = [0.1, 0.9, 0.35, 0.8, 0.2, 0.6]
    truth = [0, 1, 0, 0, 1, 1]
    keys = [f"live-key-{i:04d}" for i in range(len(scores))]
    pids = [rec.predict([{"fraud_score": sc}], key=k)[0] for sc, k in zip(scores, keys, strict=True)]
    failed = rec.fail(1)  # a live failure whose router record is gone too
    rec.close()
    with closing(sqlite3.connect(paths.control_db)) as conn:  # the router kept the records of the first three
        for k, pid in list(zip(keys, pids, strict=True))[:3]:
            conn.execute(
                "INSERT INTO route_requests(case_id, epoch, at, generation, release_id, upstream,"
                " idempotency_key, client_key, reserved, replayed, status, error, prediction_id, latency_ms)"
                " VALUES ('fraud_demo', ?, ?, 1, 'rel-live', 'u', ?, 1, 1, 0, 200, NULL, ?, 2.0)",
                (ten_days_ago.timestamp(), ten_days_ago.isoformat(), k, pid.split(".")[0]),
            )
        conn.commit()
    now = datetime.now(UTC)
    with FeedbackLedger.open(paths) as ledger:
        for i, pid in enumerate(pids):
            ledger.append(
                FeedbackSubmission(
                    feedback_id=f"o01-fb-{i}",
                    prediction_id=pid,
                    label=truth[i],
                    source="original",
                    observed_at=ten_days_ago + timedelta(days=7),
                ),
                Actor("o01-svc", Role.service),
                channel="api",
                now=now,
            )
    token = register_actor(paths, "owner", Role.data_owner)
    with FeedbackIntake(paths, tokens=load_token_hashes(paths)) as intake:
        intake.decide_coverage(
            token, "fraud_demo", CoveragePolicy(0.5, 1), reason="o01 test (synthetic)", channel="library"
        )

    # (C) rel-b was released before (record 1); later a deploy switches the route to it again (generation 7)
    # and records it 20 s after the switch; one prediction falls into that window
    t_first = ten_days_ago + timedelta(hours=1)
    t_switch = ten_days_ago + timedelta(days=2)
    t_record = t_switch + timedelta(seconds=20)
    rel_b = "rel-" + "b" * 64
    bclock = VirtualClock(t_first + timedelta(minutes=5))
    brec = fkit.Recorder(paths, "fraud_demo", CAND_B, bclock, release_id=rel_b)
    early = brec.predict([{"fraud_score": 0.5}])[0]
    bclock.set(t_switch + timedelta(seconds=10))
    in_window = brec.predict([{"fraud_score": 0.5}])[0]
    bclock.set(t_record + timedelta(minutes=5))
    after = brec.predict([{"fraud_score": 0.5}])[0]
    brec.close()
    with closing(sqlite3.connect(paths.control_db)) as conn:
        for seq_hash, when, gen, permit in (
            ("h-first", t_first, 1, "permit-first"),
            ("h-again", t_record, 7, "permit-again"),
        ):
            detail = {"release_id": rel_b, "candidate": CAND_B, "permit_id": permit, "route_generation": gen,
                      "recorded_at": when.isoformat().replace("+00:00", "Z")}  # fmt: skip
            conn.execute(
                "INSERT INTO events(ts, entity, entity_id, kind, actor, detail_json, prev_hash, hash)"
                " VALUES (?, 'release', 'fraud_demo', 'release_recorded', 't', ?, '0', ?)",
                (when.isoformat(), json.dumps(detail), seq_hash),
            )
        conn.execute(
            "INSERT INTO release_operations(op_id, case_id, kind, state, to_release, candidate,"
            " to_generation, owner_pid, owner_create_time, owner_token, lease_s, lease_expires_epoch,"
            " created_at, updated_at, started_epoch, ended_epoch)"
            " VALUES ('op-again', 'fraud_demo', 'deploy', 'completed', ?, ?, 7, 1, 1, 't', 10, 1, 'x', 'x', "
            "?, ?)",
            (rel_b, CAND_B, t_switch.timestamp() - 60, t_record.timestamp()),
        )
        conn.execute(
            "INSERT INTO release_op_events(op_id, case_id, state, detail_json, at, epoch)"
            " VALUES ('op-again', 'fraud_demo', 'routed', '{}', ?, ?)",
            (t_switch.isoformat(), t_switch.timestamp()),
        )
        conn.commit()

    out = tmp_path / "out"
    d = build(paths.root, out, "--trace", pids[4], "--trace", in_window, "--trace", early, "--trace", after)
    q = one(d, "quality", "average_precision", candidate=CAND_A)
    assert q["provenance"] == "live" and q["state"] == "measured" and q["n"] == len(pids)
    assert math.isclose(q["value"], float(average_precision_score(truth, scores)), abs_tol=1e-12)
    assert not values(d, "quality", provenance="mixed") and not values(d, "labels", provenance="mixed")
    errors = values(d, "errors", provenance="live", release_id="rel-live", layer="worker")
    assert sum_of(errors, "attempts") == len(pids) + 1 and sum_of(errors, "inference_errors") == 1
    assert sum_of(errors, "attempts_without_router_record") == len(pids) - 3 + 1
    traces = {t["prediction_id"]: t for t in d["traces"]}
    pruned = traces[pids[4]]
    assert (pruned["provenance"], pruned["provenance_reason"]) == ("live", "no_router_record")
    assert pruned["route_record"].startswith("absent")
    assert failed  # the failure is counted above (live, no router record)
    permits = {pid: traces[pid]["links"]["release"].get("permit_id") for pid in (early, in_window, after)}
    assert permits == {early: "permit-first", in_window: "permit-again", after: "permit-again"}
    assert traces[in_window]["links"]["release"]["operation"]["op_id"] == "op-again"
