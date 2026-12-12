"""F01: delayed labels - feedback intake, label watermark and mature cohorts, snapshots, replay, API.

Projects are private copies of trained fixture projects (`testing.kits.feedback.project`: the G03
approval template for anomaly, `testing.m3.shared_trained` for the other cases, each built once per
session). Predictions are real: the frozen candidate is served by the S01 app with S02 prediction
records whose clock is a virtual clock. The data are synthetic fixtures: structure checks only, never
performance evidence, and every replayed label is simulated.

Labels, inputs and model outputs are never printed: assertions compare counts, sets of ids and
digests (a failing `assert a == b` on labels would print them).
"""

from __future__ import annotations

import os
import sqlite3
import stat
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from mlops_factory.approval.app import create_app as approval_app
from mlops_factory.approval.tokens import register_actor
from mlops_factory.canonical import digest_file, loads_strict
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.manifests import DataManifest, PredictionEvent, Resources, RunRecord, TrialSpec
from mlops_factory.feedback.cohorts import cohorts, qualities, quality, window_start
from mlops_factory.feedback.ledger import FeedbackLedger
from mlops_factory.feedback.models import Actor, FeedbackRefused, FeedbackSubmission
from mlops_factory.feedback.replay import VirtualClock
from mlops_factory.feedback.replay import feedback_id as replay_feedback_id
from mlops_factory.feedback.rules import DAY, CoveragePolicy, rule_for
from mlops_factory.feedback.snapshot import (
    SnapshotError,
    build_snapshot,
    load_snapshot,
    next_trial_inputs,
    read_snapshot,
)
from mlops_factory.feedback.sources import replay_source
from mlops_factory.lineage.docs import DocStore, verify_data_chain
from mlops_factory.lineage.freeze import load_candidate
from mlops_factory.lineage.graph import build_graph, feedback_to_next_runs, trace_to_raw
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits import approval as approval
from mlops_factory.testing.kits import feedback as testkit

POLICY = CoveragePolicy(min_coverage=0.75, min_labels=1)  # synthetic test value, not a user's decision
SVC = Actor("svc", Role.service)
REVIEWER = Actor("rev", Role.reviewer)
T_PRED = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)
US = timedelta(microseconds=1)
# the delay rules of the task (F01): contract delays, and F01's replay delays for the timeless cases
EXPECTED_RULES = {
    "fraud_demo": (timedelta(days=7), "contract"),
    "forecast_demo": (timedelta(hours=1), "contract"),
    "recommendation_demo": (timedelta(0), "contract"),
    "anomaly_demo": (timedelta(days=1), "replay_assumption"),
    "vision_demo": (timedelta(hours=2), "replay_assumption"),
    "nlp_demo": (timedelta(hours=6), "replay_assumption"),
}
MARKER = "FREE-PRIZE-f01-marker call 0800 now"  # an SMS-like text that must never come back
PREDICT = "/v1/predict"


# ----------------------------------------------------------------------------- helpers


def sub(fid: str, pid: str, label: Any = 0, *, observed: datetime, **kw: Any) -> FeedbackSubmission:
    return FeedbackSubmission(
        feedback_id=fid,
        prediction_id=pid,
        label=label,
        source=kw.pop("source", "original"),
        observed_at=observed,
        **kw,
    )


def rows_of(paths: FactoryPaths, sql: str, args: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def count(paths: FactoryPaths, table: str) -> int:
    return int(rows_of(paths, f"SELECT COUNT(*) AS n FROM {table}")[0]["n"])


def attempt_of(paths: FactoryPaths, key: str) -> str:
    return str(
        rows_of(paths, "SELECT attempt_id FROM prediction_requests WHERE idempotency_key=?", (key,))[0][0]
    )


def event_of(paths: FactoryPaths, pid: str) -> PredictionEvent:
    row = rows_of(paths, "SELECT event_json FROM prediction_events WHERE prediction_id=?", (pid,))[0]
    return PredictionEvent.model_validate_json(row["event_json"])


def refused(fn: Any) -> FeedbackRefused:
    with pytest.raises(FeedbackRefused) as info:
        fn()
    return info.value


class Flaky:
    """The served predictor, failing on demand (an inference error recorded as `error`)."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.fail = inner, False

    @property
    def info(self) -> Any:
        return self.inner.info

    def validate(self, records: Any) -> Any:
        return self.inner.validate(records)

    def predict(self, records: Any) -> Any:
        if self.fail:
            raise RuntimeError("injected inference failure")
        return self.inner.predict(records)

    def warmup(self) -> None:
        self.inner.warmup()


def dump_db(paths: FactoryPaths) -> str:
    """Every value of every table of the control ledger, as text (for leak checks)."""
    out = []
    for t in rows_of(paths, "SELECT name FROM sqlite_master WHERE type='table'"):
        for r in rows_of(paths, f'SELECT * FROM "{t["name"]}"'):
            out.extend(str(v) for v in tuple(r))
    return "\n".join(out)


# ----------------------------------------------------------------------------- F01-S1


def test_feedback_matches_predictions_and_refuses_what_it_cannot_match(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Matching by prediction id: duplicates (same content -> same result, other content -> 409),
    arrival in reverse order (across predictions and inside a label thread), unknown predictions,
    in-flight / failed / rejected / expired online predictions, cancelled and completed batch rows,
    and an input past the case's retention."""
    from mlops_factory.batch import run as batch_run
    from mlops_factory.batch.job import BatchStore, plan_job, read_input
    from mlops_factory.cases.anomaly_demo import features as ft
    from mlops_factory.interfaces.batch import BatchRequest
    from mlops_factory.serving.app import create_app
    from mlops_factory.serving.loader import load_predictor
    from mlops_factory.serving.records import PredictionStore, ReleaseRef, bundle_summary_fields

    p = testkit.project(tmp_path_factory, "anomaly_demo", tmp_path)
    paths = p.paths
    rows = list(replay_source(paths, "anomaly_demo", n=12).rows)
    truth = [int(r.disclosures[0].label) for r in rows]
    clock = VirtualClock(T_PRED - timedelta(days=2))
    loaded = load_predictor(paths, p.candidate)
    flaky = Flaky(loaded.predictor)
    release = ReleaseRef.single(
        loaded.predictor.info,
        artifact_digest=loaded.object_digest,
        bundle=loaded.object_digest,
        summary_fields=bundle_summary_fields(loaded.bundle_dir),
    )
    store = PredictionStore.open(paths.control_db, release, clock=clock.epoch)
    gone_res = store.reserve("s1-expired", "req-s1-expired", [rows[10].record], wait_s=0)  # abandoned
    store.done(gone_res)
    pids: list[str] = []
    with TestClient(create_app(flaky, recorder=store, warm_up=False), base_url="http://127.0.0.1") as c:
        for i, row in enumerate(rows[:8]):
            clock.set(T_PRED + i * timedelta(hours=1))
            r = c.post(PREDICT, json={"records": [row.record]}, headers={"Idempotency-Key": f"s1-ok-{i}"})
            assert r.status_code == 200
            pids.append(r.headers["x-prediction-id"] + ".0")
        bad = dict(rows[8].record) | {ft.TYPE_COLUMN: "Z"}  # an unknown category: rejected
        assert (
            c.post(PREDICT, json={"records": [bad]}, headers={"Idempotency-Key": "s1-rejected"}).status_code
            == 422
        )
        flaky.fail = True
        r = c.post(PREDICT, json={"records": [rows[9].record]}, headers={"Idempotency-Key": "s1-error"})
        assert r.status_code == 500
        flaky.fail = False
    rejected, errored = attempt_of(paths, "s1-rejected") + ".0", attempt_of(paths, "s1-error") + ".0"
    clock.set(T_PRED + timedelta(hours=10))
    assert store.expire_stale() == 1  # only the reservation abandoned two days earlier
    pending_res = store.reserve("s1-pending", "req-s1-pending", [rows[11].record], wait_s=0)  # in flight
    store.done(pending_res)
    gone, pending = gone_res.prediction_id + ".0", pending_res.prediction_id + ".0"
    store.close()

    # batch: a completed job (published rows) and a cancelled one
    def batch_input(name: str, part: list[Any], ids: list[str]) -> Path:
        frame = pd.DataFrame([r.record for r in part])
        frame.insert(0, "row_id", ids)
        out = tmp_path / name
        frame.to_parquet(out, index=False)
        return out

    done_inp = batch_input("done.parquet", rows[:3], ["r-000", "r-001", "r-002"])
    done = batch_run.run_batch(paths, BatchRequest("anomaly_demo", p.candidate, done_inp))
    assert done.state == "completed"
    cancel_inp = batch_input("cancel.parquet", rows[3:5], ["r-100", "r-101"])
    contract, rate = batch_run.deployment_policy(paths, "anomaly_demo")
    plan = plan_job(
        inp=read_input(cancel_inp),
        info=loaded.predictor.info,
        bundle=loaded.object_digest,
        release_id=None,
        chunk_rows=1,
        deployment_contract=contract,
        max_failed_row_rate=rate,
        code_digest=batch_run.code_digest(loaded.predictor, "anomaly_demo"),
    )
    with BatchStore.open(paths.control_db) as holder:
        assert holder.claim(plan).owned
        assert batch_run.cancel_batch(paths, plan.job_key) == "cancel_requested"
        assert holder.finish(plan.job_key, "failed", error="stopping").state == "cancelled"

    arrive = T_PRED + timedelta(days=3)
    observed = T_PRED + timedelta(days=2)
    with FeedbackLedger.open(paths) as ledger:
        # labels of four predictions arrive in the reverse order of the predictions
        first = {}
        for k, i in enumerate((3, 2, 1, 0)):
            res = ledger.append(
                sub(f"s1-l{i}", pids[i], truth[i], observed=observed),
                SVC,
                channel="library",
                now=arrive + k * US,
            )
            assert (res.outcome, res.replayed, res.status, res.version) == ("recorded", False, 201, 1)
            first[i] = res
        view = cohorts(ledger, "anomaly_demo", T_PRED + timedelta(days=10), POLICY)
        labelled = {
            m.prediction.prediction_id for c in view.cohorts for m in c.members if m.status == "labelled"
        }
        assert labelled == {pids[i] for i in range(4)}
        heads = {m.prediction.prediction_id: m.head for c in view.cohorts for m in c.members if m.head}
        assert sum(1 for i in range(4) if heads[pids[i]].label != truth[i]) == 0  # type: ignore[union-attr]

        # duplicates: the same content gives the same result; other content under the id is refused
        n_events = count(paths, "feedback_events")
        stored_before = rows_of(paths, "SELECT event_json FROM feedback_events WHERE feedback_id='s1-l0'")[0][
            0
        ]
        again = ledger.append(
            sub("s1-l0", pids[0], truth[0], observed=observed),
            SVC,
            channel="library",
            now=arrive + timedelta(hours=5),
        )
        assert again.replayed and again.status == 200
        assert (again.event_digest, again.recorded_at) == (first[0].event_digest, first[0].recorded_at)
        e = refused(
            lambda: ledger.append(
                sub("s1-l0", pids[0], 1 - truth[0], observed=observed), SVC, channel="library", now=arrive
            )
        )
        assert (e.status, e.code) == (409, "feedback_id_reused")
        e = refused(
            lambda: ledger.append(
                sub("s1-l0-dup", pids[0], truth[0], observed=observed), SVC, channel="library", now=arrive
            )
        )
        assert (e.status, e.code) == (409, "already_labelled")
        assert count(paths, "feedback_events") == n_events
        assert (
            rows_of(paths, "SELECT event_json FROM feedback_events WHERE feedback_id='s1-l0'")[0][0]
            == stored_before
        )

        # predictions that were never recorded
        n_quarantine = count(paths, "feedback_quarantine")
        for k, unknown in enumerate(
            (
                "pa-" + "0" * 32 + ".0",
                pids[0][:-1] + "7",
                "bj-" + "0" * 64 + ":r-000",
                f"{done.job_key}:r-999",
                "not-a-prediction",
            )
        ):
            e = refused(
                lambda u=unknown, k=k: ledger.append(
                    sub(f"s1-u{k}", u, 0, observed=observed), SVC, channel="library", now=arrive
                )
            )
            assert (e.status, e.code) == (404, "unknown_prediction")
        # in flight: refused (retry later), nothing stored
        e = refused(
            lambda: ledger.append(
                sub("s1-pending", pending, 0, observed=observed), SVC, channel="library", now=arrive
            )
        )
        assert (e.status, e.code) == (409, "prediction_pending")
        assert (
            count(paths, "feedback_events") == n_events
            and count(paths, "feedback_quarantine") == n_quarantine
        )

        # predictions that gave no output: quarantined with the reason, never used
        wall = datetime.now(UTC)
        for fid, pid, reason, when in (
            ("s1-q-rejected", rejected, "prediction_rejected", arrive),
            ("s1-q-error", errored, "prediction_error", arrive),
            ("s1-q-expired", gone, "prediction_expired", arrive),
            ("s1-q-cancelled", f"{plan.job_key}:r-100", "prediction_cancelled", wall + timedelta(minutes=1)),
        ):
            obs = wall if pid.startswith("bj-") else observed
            res = ledger.append(sub(fid, pid, 1, observed=obs), SVC, channel="library", now=when)
            assert (res.outcome, res.reason, res.status, res.case) == (
                "quarantined",
                reason,
                202,
                "anomaly_demo",
            )
            again = ledger.append(
                sub(fid, pid, 1, observed=obs), SVC, channel="library", now=when + timedelta(hours=1)
            )
            assert (again.outcome, again.reason, again.replayed, again.status) == (
                "quarantined",
                reason,
                True,
                200,
            )
        assert count(paths, "feedback_quarantine") == n_quarantine + 4

        # a completed batch row is matched (its output is the published, re-verified one)
        res = ledger.append(
            sub("s1-batch", f"{done.job_key}:r-001", truth[1], observed=wall),
            SVC,
            channel="library",
            now=wall + timedelta(minutes=1),
        )
        assert res.outcome == "recorded" and res.case == "anomaly_demo"
        kinds = rows_of(paths, "SELECT prediction_kind FROM feedback_events WHERE feedback_id='s1-batch'")
        assert kinds[0][0] == "batch"

        # the input's retention (contract retention_days: 30) at arrival
        rule = rule_for(paths.root, "anomaly_demo")
        assert rule.retention == timedelta(days=30)
        late = ledger.append(
            sub("s1-late", pids[4], truth[4], observed=observed),
            SVC,
            channel="library",
            now=event_of(paths, pids[4]).event_at + timedelta(days=31),
        )
        # an input past its retention: the label is kept (marked), it only stays out of snapshots
        assert (late.outcome, late.input_expired, late.status) == ("recorded", True, 201)
        in_time = ledger.append(
            sub("s1-in-time", pids[5], truth[5], observed=observed),
            SVC,
            channel="library",
            now=event_of(paths, pids[5]).event_at + timedelta(days=29),
        )
        assert (in_time.outcome, in_time.input_expired) == ("recorded", False)
        assert ledger.thread(pids[4]).head.input_expired  # type: ignore[union-attr]

        # a correction that arrives before the label it corrects: kept, unused until the chain is complete
        v2 = ledger.append(
            sub(
                "s1-c-v2",
                pids[6],
                truth[6],
                observed=observed + timedelta(hours=2),
                version=2,
                corrects="s1-c-v1",
            ),
            SVC,
            channel="library",
            now=arrive,
        )
        assert v2.outcome == "recorded" and ledger.thread(pids[6]).status == "incomplete"
        mid = cohorts(ledger, "anomaly_demo", arrive + US, POLICY)
        assert {
            m.status for c in mid.cohorts for m in c.members if m.prediction.prediction_id == pids[6]
        } == {"incomplete"}
        v1 = ledger.append(
            sub("s1-c-v1", pids[6], 1 - truth[6], observed=observed),
            SVC,
            channel="library",
            now=arrive + timedelta(hours=1),
        )
        assert v1.outcome == "recorded"
        thread = ledger.thread(pids[6])
        assert (
            thread.status == "labelled" and thread.head is not None and thread.head.feedback_id == "s1-c-v2"
        )
        head_differs = int(thread.head.label != truth[6])
        assert [v.version for v in thread.versions] == [1, 2] and head_differs == 0

        # times and form
        e = refused(
            lambda: ledger.append(
                sub("s1-t1", pids[7], 0, observed=T_PRED - DAY), SVC, channel="library", now=arrive
            )
        )
        assert (e.status, e.code) == (422, "observed_before_prediction")
        e = refused(
            lambda: ledger.append(
                sub("s1-t2", pids[7], 0, observed=arrive + DAY), SVC, channel="library", now=arrive
            )
        )
        assert (e.status, e.code) == (422, "observed_in_future")
        e = refused(
            lambda: ledger.append(
                sub("s1-t3", pids[7], 7, observed=observed), SVC, channel="library", now=arrive
            )
        )
        assert (e.status, e.code) == (422, "invalid_label") and "7" not in " ".join(e.reasons)
        e = refused(
            lambda: ledger.append(
                sub("s1-t4", pids[7], 1, observed=observed, source="human"),
                SVC,
                channel="library",
                now=arrive,
            )
        )
        assert (e.status, e.code) == (403, "source_not_allowed")

        codes = Counter(r["code"] for r in ledger.refusals())
        for code in (
            "feedback_id_reused",
            "already_labelled",
            "unknown_prediction",
            "prediction_pending",
            "observed_before_prediction",
            "observed_in_future",
            "invalid_label",
            "source_not_allowed",
        ):
            assert codes[code] >= 1
        assert codes["unknown_prediction"] == 5
        columns = {r["name"] for r in rows_of(paths, "PRAGMA table_info(feedback_refusals)")}
        assert not columns & {"label", "label_json", "submission_json", "body"}  # a refusal keeps no label


# ----------------------------------------------------------------------------- F01-S3


def test_only_mature_cohorts_reach_quality_and_retraining(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """fraud (7-day delay, labels that never arrive, injected corrections): a cohort is used only
    once due by the watermark and covered; an immature cohort's labels and a due but uncovered
    cohort stay out of the metric and the snapshot; a missing label is never a negative."""
    from sklearn.metrics import average_precision_score

    p = testkit.project(tmp_path_factory, "fraud_demo", tmp_path)
    source = replay_source(p.paths, "fraud_demo", n=60)
    rows = list(source.rows)
    days = sorted({window_start(r.at, DAY) for r in rows})
    assert len(days) >= 8
    late_day = days[2]  # every label of this day's predictions arrives 20 days late

    def lag(row: Any, d: Any) -> timedelta:
        return timedelta(days=20) if window_start(row.at, DAY) == late_day else timedelta(0)

    as_of = min(r.at for r in rows if window_start(r.at, DAY) == days[5]) + timedelta(days=7, minutes=1)
    delay = timedelta(days=7)

    def arrived(row: Any, when: datetime) -> list[Any]:
        """The row's disclosures that arrived by `when` (independent of the ledger)."""
        return [d for d in row.disclosures if d.at + lag(row, d) <= when]

    def expected(when: datetime) -> dict[datetime, tuple[str, set[str]]]:
        """day -> (status, labelled row tags) from the rows, the 7-day rule and the policy."""
        out = {}
        for day in days:
            members = [r for r in rows if window_start(r.at, DAY) == day]
            labelled = {r.tag for r in members if any(d.version == 1 for d in arrived(r, when))}
            if day + DAY + delay > when:
                status = "immature"
            elif len(labelled) / len(members) >= POLICY.min_coverage and labelled:
                status = "mature"
            else:
                status = "insufficient_coverage"
            out[day] = (status, labelled)
        return out

    with testkit.replaying(p, source, arrival_lag=lag) as (ledger, driver, clock):
        # before any cohort is due: nothing measured, nothing to snapshot
        early = days[0] + delay
        driver.advance(early)
        view0 = cohorts(ledger, "fraud_demo", early, POLICY)
        assert {c.status for c in view0.cohorts} == {"immature"}
        q0 = quality(view0, ledger)
        assert (q0.value, q0.n) == (None, 0)
        with pytest.raises(SnapshotError):
            build_snapshot(ledger, "fraud_demo", early, POLICY)

        driver.advance(as_of)
        view = cohorts(ledger, "fraud_demo", as_of, POLICY)
        assert view.watermark == as_of - delay
        want = expected(as_of)
        got = {c.start: c for c in view.cohorts}
        assert {d: s for d, (s, _) in want.items()} == {d: c.status for d, c in got.items()}
        assert got[late_day].status == "insufficient_coverage" and got[late_day].labelled == 0
        assert got[days[5]].status == "immature" and got[days[5]].labelled >= 1  # labels present, not used
        assert {"mature", "immature", "insufficient_coverage"} <= {c.status for c in view.cohorts}

        pid = driver.log.predictions
        mature_tags = {t for d, (s, tags) in want.items() if s == "mature" for t in tags}
        assert {m.prediction.prediction_id for m in view.labelled()} == {pid[t] for t in mature_tags}
        never = [r for r in rows if not r.disclosures and want[window_start(r.at, DAY)][0] == "mature"]
        members = {m.prediction.prediction_id: m for c in view.cohorts for m in c.members}
        assert never and {members[pid[r.tag]].status for r in never} == {"missing"}

        q = quality(view, ledger)
        assert q.n == len(mature_tags) and q.unused_labels >= 1 and q.simulated
        assert q.excluded.get("immature", 0) >= 1 and q.excluded.get("insufficient_coverage", 0) >= 1
        by_tag = {r.tag: r for r in rows}
        y_true, y_score = [], []
        for t in sorted(mature_tags):
            current = max(arrived(by_tag[t], as_of), key=lambda d: d.version)
            y_true.append(int(current.label))
            y_score.append(float(event_of(p.paths, pid[t]).output["fraud_score"]))
        if 0 < sum(y_true) < len(y_true):
            assert (
                q.value is not None and abs(q.value - float(average_precision_score(y_true, y_score))) < 1e-9
            )
        else:
            assert q.value is None  # one class only: inconclusive, never a fabricated value

        snap = build_snapshot(ledger, "fraud_demo", as_of, POLICY)
        table = read_snapshot(p.paths, snap.digest)
        assert sorted(table.column("row_id").to_pylist()) == sorted(by_tag[t].row_id for t in mature_tags)
        assert set(table.column("prediction_id").to_pylist()) <= {pid[t] for t in mature_tags}
        excluded = {e.reason: e.count for e in snap.manifest.exclusions}
        assert excluded["cohort_immature"] >= 1 and excluded["cohort_insufficient_coverage"] >= 1
        assert excluded["label_missing"] == len(never)

        # the late labels count once they arrive: the late cohort matures later
        driver.advance()
        end = clock.now()
        final = {c.start: c for c in cohorts(ledger, "fraud_demo", end, POLICY).cohorts}
        assert final[late_day].labelled == sum(
            1 for r in rows if window_start(r.at, DAY) == late_day and r.disclosures
        )
        assert final[late_day].status == expected(end)[late_day][0]


# ----------------------------------------------------------------------------- F01-S4


def test_mature_cohort_becomes_an_immutable_snapshot_with_lineage(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """anomaly: a mature cohort becomes a content-addressed, read-only snapshot whose labels are the
    ledger's (a reviewer's correction wins, a missing label is absent, a model output is never a
    label); feedback -> snapshot -> next trial -> run is one lineage path; a later snapshot is new
    and leaves the old one intact."""
    p = testkit.project(tmp_path_factory, "anomaly_demo", tmp_path)
    paths = p.paths
    source = replay_source(paths, "anomaly_demo", n=30)
    rows = sorted(source.rows, key=lambda r: r.at)
    withheld = rows[3]  # its label is never disclosed in this replay window

    def lag(row: Any, d: Any) -> timedelta:
        return timedelta(days=365) if row.tag == withheld.tag else timedelta(0)

    day0 = window_start(rows[0].at, DAY)
    as_of = day0 + DAY + timedelta(days=1, hours=1)  # day 0 is due (1-day delay); day 1 is not
    with testkit.replaying(p, source, arrival_lag=lag) as (ledger, driver, clock):
        driver.advance(as_of)
        pid = driver.log.predictions
        corrected = rows[0]
        truth = {r.tag: int(r.disclosures[0].label) for r in rows}
        res = ledger.append(
            FeedbackSubmission(
                feedback_id="s4-review-v2",
                prediction_id=pid[corrected.tag],
                label=1 - truth[corrected.tag],
                source="review",
                observed_at=as_of - timedelta(minutes=30),
                version=2,
                corrects=replay_feedback_id("anomaly_demo", corrected, 1),
            ),
            REVIEWER,
            channel="library",
            now=as_of - timedelta(minutes=20),
        )
        assert res.outcome == "recorded"
        snap = build_snapshot(ledger, "anomaly_demo", as_of, POLICY)
        assert snap.created and snap.manifest.kind == "labels_review" and snap.manifest.created_at == as_of
        again = build_snapshot(ledger, "anomaly_demo", as_of, POLICY)
        assert (again.digest, again.created) == (snap.digest, False)

        # content-addressed, read-only, verified
        f = snap.file
        assert digest_file(f) == snap.manifest.files[0].digest
        assert f.name == snap.manifest.files[0].digest.removeprefix("sha256:") + ".parquet"
        assert not os.stat(f).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
        assert DocStore.for_paths(paths).get(snap.digest, DataManifest) == snap.manifest
        assert all(c.ok for c in verify_data_chain(paths, snap.digest))

        # the labels are the ledger's current labels, never the model's outputs
        table = read_snapshot(paths, snap.digest)
        day0_rows = [r for r in rows if window_start(r.at, DAY) == day0 and r.tag != withheld.tag]
        assert sorted(table.column("row_id").to_pylist()) == sorted(r.row_id for r in day0_rows)
        want = {r.row_id: truth[r.tag] for r in day0_rows} | {corrected.row_id: 1 - truth[corrected.tag]}
        got = dict(zip(table.column("row_id").to_pylist(), table.column("label").to_pylist(), strict=True))
        assert sum(1 for k in want if got[k] != want[k]) == 0
        disagree = sum(
            1
            for r in day0_rows
            if bool(event_of(paths, pid[r.tag]).output["review_recommended"]) != bool(want[r.row_id])
        )
        assert disagree >= 1  # some labels differ from what the model said: the outputs were not copied
        assert (
            withheld.row_id not in got
            and {e.reason: e.count for e in snap.manifest.exclusions}["label_missing"] == 1
        )
        versions = dict(
            zip(table.column("row_id").to_pylist(), table.column("feedback_version").to_pylist(), strict=True)
        )
        assert versions[corrected.row_id] == 2

        # the snapshot names its split origin; dev rows are selection rows: no next trial on that split
        store = DocStore.for_paths(paths)
        man = load_candidate(paths, p.candidate)
        base = next(
            d for _, d in store.iter() if isinstance(d, TrialSpec) and d.trial_key == man.run.trial_key
        )
        assert snap.manifest.split_counts == {"dev": len(day0_rows)}
        assert set(table.column("split_manifest").to_pylist()) == {base.inputs.split_manifest}
        assert any("selection rows" in n for n in snap.manifest.notes)
        with pytest.raises(SnapshotError, match="selection"):
            next_trial_inputs(paths, base.inputs, snap.digest, simulated=True)
        # a view later than the (virtual) clock is refused: cohorts not due would count as due
        with pytest.raises(SnapshotError, match="after now"):
            build_snapshot(ledger, "anomaly_demo", clock.now() + DAY, POLICY)

        # a later snapshot (after the clock moved on) is new; the old one is unchanged and still verifies
        old_bytes = f.read_bytes()
        driver.advance()
        clock.set(clock.now() + DAY * 2)
        later = build_snapshot(ledger, "anomaly_demo", clock.now(), POLICY)
        assert later.digest != snap.digest and later.rows > snap.rows
        assert f.read_bytes() == old_bytes and load_snapshot(paths, snap.digest) == snap.manifest

        # one changed byte is detected; such a snapshot is not a training input
        f.chmod(0o644)
        data = bytearray(old_bytes)
        data[len(data) // 2] ^= 0x01
        f.write_bytes(bytes(data))
        with pytest.raises(SnapshotError):
            load_snapshot(paths, snap.digest)
        with pytest.raises(SnapshotError):
            next_trial_inputs(paths, base.inputs, snap.digest, simulated=True)
        with pytest.raises(SnapshotError):  # a data manifest that is not a feedback snapshot
            next_trial_inputs(paths, base.inputs, base.inputs.split_manifest, simulated=True)

    # lineage through a replay of train rows (a replay of train rows exercises the mechanism; its labels
    # are the split's own): feedback -> snapshot -> next trial -> run; snapshot -> split -> raw
    train_source = replay_source(paths, "anomaly_demo", n=24, split="train")
    with testkit.replaying(p, train_source) as (ledger, driver, clock):
        driver.advance()
        clock.set(clock.now() + DAY * 2)
        tsnap = build_snapshot(ledger, "anomaly_demo", clock.now(), POLICY, splits=("train",))
        assert set(tsnap.manifest.split_counts or {}) == {"train"} and not tsnap.approved
        assert {e.reason for e in tsnap.manifest.exclusions} >= {"split_dev"}
        # the coverage policy is the caller's value, not a recorded human decision
        with pytest.raises(SnapshotError, match="coverage policy"):
            next_trial_inputs(paths, base.inputs, tsnap.digest)
        assert (
            next_trial_inputs(paths, base.inputs, tsnap.digest, simulated=True).data_manifest == tsnap.digest
        )
        _decide(paths, ledger, clock.now, "data-owner-1", Role.data_owner, "anomaly_demo", POLICY)
        approved = build_snapshot(ledger, "anomaly_demo", clock.now(), POLICY, splits=("train",))
        assert approved.approved and approved.digest != tsnap.digest
        assert approved.view.policy_provenance["decision"]["decided_by"] == "data-owner-1"
        inputs = next_trial_inputs(paths, base.inputs, approved.digest)
        trial = base.model_copy(
            update={"trial_key": "f01-next-trial", "request_id": "req-f01-next", "inputs": inputs}
        )
        trial = TrialSpec.model_validate(trial.model_dump())
        store.put(trial)
        run = RunRecord(
            schema_version="factory.run/v1",
            trial_key="f01-next-trial",
            job_id="job-f01-next",
            attempt=1,
            state="succeeded",
            device="cpu",
            started_at=clock.now(),
            ended_at=clock.now() + timedelta(minutes=1),
            resources=Resources(wall_seconds=60.0),
        )
        store.put(run)
    g = build_graph(paths)
    feedback_parents = [d for d in approved.manifest.parents if g.nodes[d].kind == "feedback"]
    assert len(feedback_parents) == approved.rows
    paths_to_run = feedback_to_next_runs(g, feedback_parents[0])
    assert paths_to_run and [n.kind for n in paths_to_run[0][:4]] == ["feedback", "data", "trial", "run"]
    labels_edge = [e.dst for e in g.out_edges[feedback_parents[0]] if e.relation == "labels"]
    assert g.nodes[labels_edge[0]].kind == "prediction"
    # the reviewer's correction in the dev snapshot keeps the original it corrects
    review_head = next(
        d
        for d in snap.manifest.parents
        if g.nodes[d].kind == "feedback" and g.nodes[d].doc.feedback_id == "s4-review-v2"  # type: ignore[union-attr]
    )
    corrects = [e.dst for e in g.out_edges[review_head] if e.relation == "corrects"]
    assert corrects and g.nodes[corrects[0]].kind == "feedback"
    prov = trace_to_raw(g, approved.digest)
    raw_assets = {n.doc.asset_id for n in prov.raw}  # type: ignore[union-attr]
    assert "ai4i2020" in raw_assets
    assert all(n.id.startswith(("release:", "run:")) for n in prov.missing)


# ----------------------------------------------------------------------------- F01-S5


def _oracle(paths: FactoryPaths, case: str) -> dict[str, Any]:
    """row id -> (truth, prediction time or None) read from the dev split (not through `sources`)."""
    split = paths.data / "splits" / case
    if case == "vision_demo":
        with np.load(split / "dev.npz", allow_pickle=False) as z:
            return {str(r): (int(v), None) for r, v in zip(z["row_ids"], z["labels"], strict=True)}
    if case == "anomaly_demo":
        f = pd.read_parquet(split / "dev.parquet", columns=["row_id", "Machine failure"])
        return {str(r): (int(v), None) for r, v in zip(f["row_id"], f["Machine failure"], strict=True)}
    if case == "nlp_demo":
        f = pd.read_parquet(split / "dev.parquet", columns=["row_id", "label"])
        return {str(r): (str(v), None) for r, v in zip(f["row_id"], f["label"], strict=True)}
    if case == "forecast_demo":
        f = pd.read_parquet(split / "dev.parquet", columns=["row_id", "ts", "cnt"]).dropna(subset=["cnt"])
        return {
            str(r): (round(float(c)), pd.Timestamp(t).to_pydatetime())
            for r, t, c in zip(f["row_id"], f["ts"], f["cnt"], strict=True)
        }
    if case == "fraud_demo":
        f = pd.read_parquet(
            split / "dev.parquet", columns=["row_id", "transaction_id", "tx_time", "is_fraud"]
        )
        ev = pd.read_parquet(split / "dev_label_events.parquet")
        versions = ev.groupby("transaction_id")["version"].max().to_dict()
        return {
            str(r): ((int(y), int(versions.get(t, 0))), pd.Timestamp(at).to_pydatetime())
            for r, t, at, y in zip(f["row_id"], f["transaction_id"], f["tx_time"], f["is_fraud"], strict=True)
        }
    lines = pd.read_parquet(
        split / "dev.parquet", columns=["InvoiceNo", "StockCode", "InvoiceDate", "CustomerID"]
    )
    lines = lines[lines["CustomerID"].notna()]
    out = {}
    for (cust, inv), g in lines.groupby([lines["CustomerID"].astype(str), lines["InvoiceNo"].astype(str)]):
        out[f"{cust}:{inv}"] = (
            sorted(set(map(str, g["StockCode"]))),
            pd.Timestamp(g["InvoiceDate"].iloc[0]).to_pydatetime(),
        )
    return out


@pytest.mark.parametrize("case", CASES)
def test_replay_discloses_labels_by_each_case_rule(
    case: str, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """A virtual-clock replay of dev rows discloses each label at the case's rule (fraud: 7 days, its
    corrections 7 days later, unarrived ones never; forecast: t+1h; recommendation: at the purchase;
    anomaly/vision/nlp: the replay delay), with the acceptance holdout moved out of the project."""
    p = testkit.project(tmp_path_factory, case, tmp_path)
    testkit.move_holdout(p.paths, tmp_path)
    assert not (p.paths.operator / "acceptance").exists()
    rule = rule_for(p.paths.root, case)
    delay, basis = EXPECTED_RULES[case]
    assert (rule.delay, rule.basis) == (delay, basis)
    oracle = _oracle(p.paths, case)
    source = replay_source(p.paths, case, n=24)
    rows = list(source.rows)
    assert rows and {r.split for r in rows} == {"dev"} and len({r.row_id for r in rows} - set(oracle)) == 0

    def expected_times(r: Any) -> list[tuple[int, datetime]]:
        truth, at = oracle[r.row_id]
        if case == "fraud_demo":
            _, last = truth
            return [(v, at + delay * v) for v in range(1, last + 1)]  # v1 at +7 days, v2 at +14 days
        start = r.at if at is None else at
        return [(1, start + delay)]

    schedule = sorted(t for r in rows for _, t in expected_times(r))
    assert schedule
    cut = schedule[len(schedule) // 2]
    with testkit.replaying(p, source) as (ledger, driver, clock):
        driver.advance(cut - US)  # the clock stops just before the middle disclosure
        assert clock.now() == cut - US
        assert len(ledger.versions(case=case)) == sum(1 for t in schedule if t < cut)
        driver.advance()
        assert driver.done and not driver.log.refused
        pid = driver.log.predictions
        stored = {v.feedback_id: v for v in ledger.versions(case=case)}
        assert len(stored) == len(schedule)
        wrong_time = wrong_label = 0
        for r in rows:
            truth, at = oracle[r.row_id]
            ev = event_of(p.paths, pid[r.tag])
            if at is not None and ev.event_at != at:
                wrong_time += 1  # the prediction was made at the row's own time
            if ev.event_at != r.at:
                wrong_time += 1
            versions = sorted(
                (v for v in stored.values() if v.prediction_id == pid[r.tag]), key=lambda v: v.version
            )
            want = expected_times(r)
            if [(v.version, v.recorded_at) for v in versions] != want or any(
                v.observed_at != v.recorded_at for v in versions
            ):
                wrong_time += 1
            for v in versions:
                label = rule.decode(v.label)
                if case == "fraud_demo":
                    y, last = truth
                    ok = (
                        (label == y) if v.version == last else (label != y)
                    )  # a corrected first label is wrong
                else:
                    ok = label == truth
                wrong_label += 0 if ok else 1
        assert (wrong_time, wrong_label) == (0, 0)
        if case == "fraud_demo":
            assert any(oracle[r.row_id][0][1] == 0 for r in rows)  # some labels never arrive
            assert any(oracle[r.row_id][0][1] == 2 for r in rows)  # some are corrected
            assert all(v.source == "synthetic_truth" for v in stored.values())
        bound = ledger.bindings(case)
        assert len(bound) == len(rows) and {b["split"] for b in bound.values()} == {"dev"}
        assert {b["row_id"] for b in bound.values()} <= set(oracle)


# ----------------------------------------------------------------------------- F01-S6


def test_feedback_api_is_authenticated_and_never_echoes_inputs(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """`POST /feedback` on the operations app: Bearer token of a role the policy allows (service,
    reviewer, data owner), Host and Origin checks, JSON only; answers, errors, records and logs
    carry no label and nothing of a request body."""
    from mlops_factory.feedback.replay import serve_candidate

    template = approval.shared_template(tmp_path_factory)
    w = approval.world(template, tmp_path)
    w.tokens["rev"] = register_actor(w.paths, "rev", Role.reviewer)
    w.tokens["dataown"] = register_actor(w.paths, "dataown", Role.data_owner)
    rows = list(replay_source(w.paths, "anomaly_demo", n=4).rows)
    clock = VirtualClock(approval.T0 - timedelta(days=2))
    pids = []
    with serve_candidate(w.paths, w.candidates[0], clock) as predict:
        for i, r in enumerate(rows[:3]):
            clock.set(approval.T0 - timedelta(days=2) + i * timedelta(hours=1))
            pids.append(predict(r.record, f"s6-{i}"))
    observed = (approval.T0 - timedelta(hours=1)).isoformat()

    def body(fid: str, pid: str, label: Any = 0, **kw: Any) -> dict[str, Any]:
        return {
            "feedback_id": fid,
            "prediction_id": pid,
            "label": label,
            "source": "original",
            "observed_at": observed,
            **kw,
        }

    def bearer(actor: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {w.tokens[actor]}"}

    texts: list[str] = []
    caplog.set_level("DEBUG")
    with w.desk() as desk, TestClient(approval_app(desk), base_url="http://127.0.0.1") as c:

        def post(json_body: Any = None, headers: dict[str, str] | None = None, **kw: Any) -> Any:
            r = c.post("/feedback", json=json_body, headers=headers, **kw)
            texts.append(r.text)
            return r

        n0 = count(w.paths, "feedback_events")
        r = post(body("s6-a", pids[0]))
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
        assert post(body("s6-a", pids[0]), {"Authorization": "Bearer fct_not-a-token"}).status_code == 401
        assert post(body("s6-a", pids[0]), {"Authorization": f"Basic {w.tokens['svc']}"}).status_code == 401
        for actor in ("claude", "operator", "owner", "admin"):  # agent and roles the policy does not allow
            r = post(body("s6-a", pids[0]), bearer(actor))
            assert (r.status_code, r.json()["error"]) == (403, "forbidden")
            # refused before any lookup: whether a prediction exists is not revealed to them
            r = post(body("s6-a", "pa-" + "0" * 32 + ".0"), bearer(actor))
            assert (r.status_code, r.json()["error"]) == (403, "forbidden")
        r = post(body("s6-a", pids[0]), bearer("svc") | {"Origin": "http://evil.example"})
        assert (r.status_code, r.json()["error"]) == (403, "cross_origin")
        r = post(body("s6-a", pids[0]), bearer("svc") | {"Sec-Fetch-Site": "cross-site"})
        assert (r.status_code, r.json()["error"]) == (403, "cross_site")
        r = c.post("/feedback", json=body("s6-a", pids[0]), headers=bearer("svc") | {"Host": "evil.example"})
        assert r.status_code == 400
        r = c.post("/feedback", data={"token": w.tokens["svc"], "feedback_id": "s6-a"})
        assert r.status_code == 415
        assert count(w.paths, "feedback_events") == n0  # nothing was recorded by any of these

        # the service records a label; a resend gives the same answer; other content is refused
        r = post(body("s6-a", pids[0], 1), bearer("svc"))
        assert r.status_code == 201 and r.headers["cache-control"] == "no-store"
        answer = r.json()
        assert answer["outcome"] == "recorded" and answer["case"] == "anomaly_demo" and "label" not in answer
        r2 = post(body("s6-a", pids[0], 1), bearer("svc"))
        assert (
            r2.status_code == 200
            and r2.json()["event_digest"] == answer["event_digest"]
            and r2.json()["replayed"]
        )
        assert post(body("s6-a", pids[0], 0), bearer("svc")).json()["error"] == "feedback_id_reused"
        # human labels: not from the service; a reviewer's correction is recorded with the reviewer
        r = post(body("s6-h", pids[0], 0, source="human", version=2, corrects="s6-a"), bearer("svc"))
        assert (r.status_code, r.json()["error"]) == (403, "source_not_allowed")
        r = post(body("s6-h", pids[0], 0, source="human", version=2, corrects="s6-a"), bearer("rev"))
        assert r.status_code == 201
        ev = rows_of(w.paths, "SELECT event_json FROM feedback_events WHERE feedback_id='s6-h'")[0][0]
        assert (loads_strict(ev)["reviewer"], loads_strict(ev)["reviewer_role"]) == ("rev", "reviewer")
        assert post(body("s6-d", pids[1], 1), bearer("dataown")).status_code == 201
        assert post(body("s6-u", "pa-" + "0" * 32 + ".0"), bearer("svc")).status_code == 404

        # bodies carrying an SMS-like text: refused without echoing it (value or field name)
        for bad in (
            body("s6-x1", pids[2]) | {"text": MARKER},
            body("s6-x2", pids[2]) | {MARKER: 1},
            body("s6-x3", pids[2], MARKER),
            body(MARKER, pids[2]),
            body("s6-x5", MARKER),
            [MARKER],
        ):
            r = post(bad, bearer("svc"))
            assert r.status_code == 422 and MARKER not in r.text and "FREE-PRIZE" not in r.text
        r = c.post(
            "/feedback", content=MARKER.encode(), headers=bearer("svc") | {"Content-Type": "application/json"}
        )
        texts.append(r.text)
        assert r.status_code == 400

        # the kill switch stops the intake (the policy re-checks every submission)
        conn = sqlite3.connect(w.paths.control_db)
        with conn:
            conn.execute(
                "INSERT INTO flags(name, value, set_by, reason, updated_at)"
                " VALUES ('stop', '1', 'test', 'f01', 'now')"
            )
        conn.close()
        r = post(body("s6-k", pids[2], 1), bearer("svc"))
        assert (r.status_code, r.json()["error"]) == (403, "forbidden")

    everything = "\n".join(texts) + dump_db(w.paths) + caplog.text
    assert MARKER not in everything and "FREE-PRIZE" not in everything
    for t in texts:
        if t.startswith("{"):
            data = loads_strict(t)
            assert isinstance(data, dict) and "label" not in data
    assert all(tok not in everything for tok in w.tokens.values())


# ----------------------------------------------------------------------------- review regressions
#
# Defects found by the F01 review (2026-11-16); each test fails on the code before the fix. Most use a
# bare project (the repository's contracts, no data, no model) whose prediction records hold synthetic
# outputs written through the real PredictionStore on a virtual clock (`testkit.Recorder`).

T_REV = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)
CAND_A, CAND_B = "sha256:" + "a" * 64, "sha256:" + "b" * 64


def _bare(tmp_path: Path, case: str, outputs: list[dict[str, Any]], candidate: str = CAND_A) -> Any:
    paths = testkit.bare_project(tmp_path)
    clock = VirtualClock(T_REV)
    rec = testkit.Recorder(paths, case, candidate, clock)
    pids = rec.predict(outputs)
    rec.close()
    return paths, clock, pids


def _label(ledger: FeedbackLedger, fid: str, pid: str, label: Any, when: datetime, **kw: Any) -> Any:
    sub_ = FeedbackSubmission(
        feedback_id=fid,
        prediction_id=pid,
        label=label,
        source=kw.pop("source", "synthetic_truth"),
        observed_at=when,
        **kw,
    )
    return ledger.append(sub_, kw.pop("actor", SVC), channel="library", now=when)


def test_review_views_after_now_are_refused(tmp_path: Path) -> None:
    """Review 2: an `as_of` after the ledger's clock would count cohorts that are not due as due."""
    from typer.testing import CliRunner

    from mlops_factory.feedback.cli import feedback_app
    from mlops_factory.feedback.ledger import AsOfInFuture

    paths, clock, _pids = _bare(tmp_path, "fraud_demo", [{"fraud_score": 0.5}] * 3)
    with FeedbackLedger.open(paths, clock=clock.now) as ledger:
        clock.set(T_REV + timedelta(days=1))
        assert {c.status for c in cohorts(ledger, "fraud_demo", clock.now(), POLICY).cohorts} == {"immature"}
        with pytest.raises(AsOfInFuture):
            cohorts(ledger, "fraud_demo", clock.now() + timedelta(days=30), POLICY)
        with pytest.raises(SnapshotError, match="after now"):
            build_snapshot(ledger, "fraud_demo", clock.now() + timedelta(days=30), POLICY)
    result = CliRunner().invoke(
        feedback_app,
        ["cohorts", "--case", "fraud_demo", "--min-coverage", "0.5", "--as-of", "2999-01-01T00:00:00Z"],
        env={"FACTORY_PROJECT_ROOT": str(paths.root)},
    )
    assert result.exit_code == 64


def test_review_append_only_tables_refuse_replace(tmp_path: Path) -> None:
    """Review 3: INSERT OR REPLACE deletes the old row without the delete trigger (recursive_triggers
    is off); every append-only table refuses an insert that meets an existing key."""
    paths, clock, pids = _bare(tmp_path, "fraud_demo", [{"fraud_score": 0.5}] * 2)
    rec = testkit.Recorder(paths, "fraud_demo", CAND_A, clock)
    failed = rec.fail(1)
    rec.close()
    manifest = "sha256:" + "c" * 64
    with FeedbackLedger.open(paths, clock=clock.now) as ledger:
        clock.set(T_REV + timedelta(days=8))
        _label(ledger, "rv3-a", pids[0], 1, clock.now())
        _label(ledger, "rv3-q", failed[0], 1, clock.now())  # quarantined
        refused(lambda: _label(ledger, "rv3-u", "pa-" + "0" * 32 + ".0", 1, clock.now()))
        ledger.bind_input(
            pids[0],
            split="dev",
            row_id="row-1",
            split_manifest=manifest,
            record={"row": 0, "n": 1},
            bound_by="test",
            now=clock.now(),
        )
        _decide(paths, ledger, clock.now, "owner", Role.data_owner, "fraud_demo", POLICY)
    conn = sqlite3.connect(paths.control_db)
    try:
        with conn:
            conn.execute(
                "INSERT INTO feedback_snapshots(snapshot, case_id, as_of, file_path, file_digest, n_rows,"
                " approved, policy_json, cohorts_json, created_at)"
                " VALUES ('s', 'fraud_demo', 't', 'f', 'd', 1, 0, '{}', '[]', 't')"
            )
        before = {t: dump_table(conn, t) for t in APPEND_ONLY}
        events_cols = (
            "seq, feedback_id, prediction_id, prediction_kind, case_id, release_id, candidate,"
            " prediction_at, prediction_epoch, version, corrects, source, '0', unobserved_reason,"
            " observed_at, observed_epoch, recorded_at, recorded_epoch, maturity, input_expired,"
            " actor_id, actor_role, channel,"
            " content_digest, event_digest, event_json"
        )
        attempts = {
            "feedback_events": f"INSERT OR REPLACE INTO feedback_events SELECT {events_cols}"
            " FROM feedback_events WHERE feedback_id='rv3-a'",
            "feedback_inputs": "INSERT OR REPLACE INTO feedback_inputs SELECT prediction_id, case_id,"
            " 'train', 'another-row', split_manifest, record_digest, bound_by, bound_at FROM feedback_inputs",
            "feedback_quarantine": "INSERT OR REPLACE INTO feedback_quarantine SELECT seq, feedback_id,"
            " prediction_id, case_id, 'other', content_digest, submission_json, actor_id, actor_role,"
            " channel, recorded_at, recorded_epoch FROM feedback_quarantine",
            "feedback_refusals": "INSERT OR REPLACE INTO feedback_refusals SELECT seq, 'other', status,"
            " feedback_id, prediction_id, actor_id, actor_role, channel, content_digest, at"
            " FROM feedback_refusals",
            "feedback_snapshots": "INSERT OR REPLACE INTO feedback_snapshots SELECT snapshot, case_id,"
            " as_of, file_path, file_digest, n_rows, 1, policy_json, cohorts_json, created_at"
            " FROM feedback_snapshots",
            "feedback_coverage_decisions": "INSERT OR REPLACE INTO feedback_coverage_decisions SELECT seq,"
            " case_id, 0.01, min_labels, actor_id, actor_role, reason, decided_at, decided_epoch"
            " FROM feedback_coverage_decisions",
        }
        for table, sql in attempts.items():
            assert before[table], table  # there is a row to replace
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql)
        assert {t: dump_table(conn, t) for t in APPEND_ONLY} == before
    finally:
        conn.close()


APPEND_ONLY = (
    "feedback_events",
    "feedback_inputs",
    "feedback_quarantine",
    "feedback_refusals",
    "feedback_snapshots",
    "feedback_coverage_decisions",
)


def dump_table(conn: sqlite3.Connection, table: str) -> list[tuple[Any, ...]]:
    return [tuple(r) for r in conn.execute(f'SELECT * FROM "{table}" ORDER BY 1')]


def test_review_forks_and_foreign_corrections_never_block_a_prediction(tmp_path: Path) -> None:
    """Review 4: a version 1 that the stored version 2 does not name is refused (it could never be
    used); a feedback id that a stored correction names is reserved for that correction's prediction
    (re-review: another prediction taking it as its version 1 blocked the waiting chain for good), so
    every chain that was accepted can still complete."""
    paths, clock, pids = _bare(tmp_path, "fraud_demo", [{"fraud_score": 0.5}] * 6)
    p1, p2, p3, p4, p5, p6 = pids
    with FeedbackLedger.open(paths, clock=clock.now) as ledger:
        clock.set(T_REV + timedelta(days=8))
        now = clock.now()
        assert _label(ledger, "a2", p1, 1, now, version=2, corrects="a1").outcome == "recorded"
        e = refused(lambda: _label(ledger, "b1", p1, 0, now))  # another feed's first label
        assert (e.status, e.code) == (409, "correction_conflict")
        assert _label(ledger, "a1", p1, 0, now).outcome == "recorded"
        thread = ledger.thread(p1)
        assert thread.status == "labelled" and thread.head is not None and thread.head.feedback_id == "a2"
        # a correction for P2 arrives first and names x1: x1 is reserved for P2
        assert _label(ledger, "p2-v2", p2, 1, now, version=2, corrects="x1").outcome == "recorded"
        e = refused(lambda: _label(ledger, "x1", p3, 0, now))  # P3 may not take P2's x1
        assert (e.status, e.code) == (409, "feedback_id_reserved")
        e = refused(lambda: _label(ledger, "x1-again", p5, 1, now, version=2, corrects="x1"))
        assert (e.status, e.code) == (409, "feedback_id_reserved")  # nor correct it for another prediction
        assert ledger.thread(p2).status == "incomplete"
        assert _label(ledger, "x1", p2, 0, now).outcome == "recorded"  # P2's own original completes it
        p2_thread = ledger.thread(p2)
        assert (
            p2_thread.status == "labelled"
            and p2_thread.head is not None
            and p2_thread.head.feedback_id == "p2-v2"
        )
        # P3 is not blocked either: it labels itself with its own ids
        assert _label(ledger, "y1", p3, 0, now).outcome == "recorded"
        assert _label(ledger, "y2", p3, 1, now, version=2, corrects="y1").outcome == "recorded"
        p3_thread = ledger.thread(p3)
        assert (
            p3_thread.status == "labelled"
            and p3_thread.head is not None
            and p3_thread.head.feedback_id == "y2"
        )
        # the reviewer's sequence: P6's v2 names z1 first; z1 for another prediction is refused, P6 completes
        assert _label(ledger, "z2", p6, 1, now, version=2, corrects="z1").outcome == "recorded"
        e = refused(lambda: _label(ledger, "z1", p5, 0, now))
        assert (e.status, e.code) == (409, "feedback_id_reserved")
        assert _label(ledger, "z1", p6, 0, now).outcome == "recorded"
        assert ledger.thread(p6).status == "labelled" and ledger.thread(p5).versions == ()
        # a correction that names another label than the stored version k-1 of its prediction
        assert _label(ledger, "c1", p4, 0, now).outcome == "recorded"
        e = refused(lambda: _label(ledger, "c2", p4, 1, now, version=2, corrects="not-c1"))
        assert (e.status, e.code) == (409, "correction_mismatch")
        assert ledger.thread(p4).status == "labelled"


def _decide(
    paths: FactoryPaths, ledger: FeedbackLedger, clock: Any, actor_id: str, role: Role, case: str, policy: Any
) -> Any:
    """A coverage decision through the authenticated intake (a registered actor's token)."""
    from mlops_factory.approval.tokens import load_token_hashes
    from mlops_factory.feedback.intake import FeedbackIntake

    token = register_actor(paths, actor_id, role)
    intake = FeedbackIntake(paths, tokens=load_token_hashes(paths), clock=clock, ledger=ledger)
    return intake.decide_coverage(
        token, case, policy, reason="F01 test decision (synthetic)", channel="library"
    )


def test_review_cohorts_and_quality_are_per_model(tmp_path: Path) -> None:
    """Review 7: two models' predictions in one window are two cohorts; quality is per candidate and
    never averages them."""
    from sklearn.metrics import average_precision_score

    paths = testkit.bare_project(tmp_path)
    clock = VirtualClock(T_REV)
    scores = {CAND_A: [0.9, 0.8, 0.2, 0.1], CAND_B: [0.1, 0.2, 0.8, 0.9]}
    truth = {CAND_A: [1, 0, 1, 0], CAND_B: [1, 1, 0, 0]}
    pids = {}
    for cand in (CAND_A, CAND_B):
        rec = testkit.Recorder(paths, "fraud_demo", cand, clock)
        pids[cand] = rec.predict([{"fraud_score": s} for s in scores[cand]])
        rec.close()
    with FeedbackLedger.open(paths, clock=clock.now) as ledger:
        clock.set(T_REV + timedelta(days=7))
        for cand in (CAND_A, CAND_B):
            for i, pid in enumerate(pids[cand]):
                _label(ledger, f"q-{cand[7:11]}-{i}", pid, truth[cand][i], clock.now())
        clock.set(T_REV + timedelta(days=9))
        view = cohorts(ledger, "fraud_demo", clock.now(), POLICY)
        assert len(view.cohorts) == 2 and {c.candidate for c in view.cohorts} == {CAND_A, CAND_B}
        assert {c.status for c in view.cohorts} == {"mature"} and {c.predictions for c in view.cohorts} == {4}
        mixed = quality(view, ledger)
        assert mixed.value is None and "candidates" in mixed.reason
        per = {q.candidate: q for q in qualities(view, ledger)}
        for cand in (CAND_A, CAND_B):
            want = float(average_precision_score(truth[cand], scores[cand]))
            got = per[cand].value
            assert per[cand].n == 4 and got is not None and abs(got - want) < 1e-12
        assert quality(view, ledger, candidate=CAND_B).value == per[CAND_B].value


def test_review_count_labels_are_bounded(tmp_path: Path) -> None:
    """Review 8: a count label out of range is refused (10**20 overflowed in the snapshot); a label the
    snapshot cannot write is a SnapshotError, not a crash."""
    from mlops_factory.feedback import snapshot as snapshot_mod
    from mlops_factory.feedback.rules import MAX_COUNT

    paths, clock, pids = _bare(tmp_path, "forecast_demo", [{"prediction": 3.0}] * 3)
    with FeedbackLedger.open(paths, clock=clock.now) as ledger:
        clock.set(T_REV + timedelta(hours=2))
        for i, bad in enumerate((10**20, MAX_COUNT + 1, -1)):
            e = refused(
                lambda bad=bad, i=i: _label(
                    ledger, f"cnt-bad-{i}", pids[0], bad, clock.now(), source="original"
                )
            )
            assert (e.status, e.code) == (422, "invalid_label")
        assert (
            _label(ledger, "cnt-ok", pids[1], MAX_COUNT, clock.now(), source="original").outcome == "recorded"
        )
        rule = ledger.rule("forecast_demo")
    row = {
        "row_id": "r",
        "split": "dev",
        "split_manifest": "m",
        "label": 10**20,
        "prediction_id": "p",
        "feedback_id": "f",
        "feedback_version": 1,
        "label_source": "original",
        "observed_at": T_REV,
        "recorded_at": T_REV,
        "prediction_at": T_REV,
        "cohort_start": T_REV,
    }
    with pytest.raises(SnapshotError):
        snapshot_mod._parquet(rule, [row])


def test_review_non_canonical_prediction_ids_are_unknown(tmp_path: Path) -> None:
    """Review 10: `pa-<hex>.00` (an alias of `.0`) is not a prediction id; it was quarantined as a
    failed prediction although the prediction is ok."""
    paths, clock, pids = _bare(tmp_path, "fraud_demo", [{"fraud_score": 0.5}])
    with FeedbackLedger.open(paths, clock=clock.now) as ledger:
        clock.set(T_REV + timedelta(days=8))
        for k, alias in enumerate((pids[0][:-1] + "00", pids[0][:-1] + "000", pids[0] + "0")):
            e = refused(lambda a=alias, k=k: _label(ledger, f"alias-{k}", a, 1, clock.now()))
            assert (e.status, e.code) == (404, "unknown_prediction")
        assert ledger.quarantined() == []
        assert _label(ledger, "canonical", pids[0], 1, clock.now()).outcome == "recorded"


def test_review_coverage_policy_records_its_provenance(tmp_path: Path) -> None:
    """Review 11: the minimum coverage is a human decision: views and snapshots say whether the policy
    used is the recorded decision (only a data or evaluation owner records one)."""
    import json as jsonlib

    from typer.testing import CliRunner

    from mlops_factory.feedback.cli import feedback_app

    paths, clock, _pids = _bare(tmp_path, "fraud_demo", [{"fraud_score": 0.5}] * 2)
    with FeedbackLedger.open(paths, clock=clock.now) as ledger:
        clock.set(T_REV + timedelta(days=9))
        view = cohorts(ledger, "fraud_demo", clock.now(), POLICY)
        assert view.policy_provenance["approved"] is False and view.policy_provenance["decision"] is None
        for k, role in enumerate((Role.service, Role.agent, Role.reviewer, Role.model_operator)):
            with pytest.raises(FeedbackRefused) as info:
                _decide(paths, ledger, clock.now, f"not-owner-{k}", role, "fraud_demo", POLICY)
            assert (info.value.status, info.value.code) == (403, "forbidden")
        d = _decide(paths, ledger, clock.now, "eval", Role.evaluation_owner, "fraud_demo", POLICY)
        assert d.min_coverage == POLICY.min_coverage and d.actor_role == "evaluation_owner"
        assert cohorts(ledger, "fraud_demo", clock.now(), POLICY).approved
        other = CoveragePolicy(min_coverage=0.1, min_labels=1)
        assert not cohorts(ledger, "fraud_demo", clock.now(), other).approved
    env = {"FACTORY_PROJECT_ROOT": str(paths.root)}
    runner = CliRunner()
    as_of = ["--as-of", (T_REV + timedelta(days=9)).isoformat()]
    decided = runner.invoke(feedback_app, ["cohorts", "--case", "fraud_demo", *as_of], env=env)
    assert decided.exit_code == 0 and jsonlib.loads(decided.stdout)["policy_provenance"]["approved"] is True
    caller = runner.invoke(
        feedback_app, ["cohorts", "--case", "fraud_demo", "--min-coverage", "0.1", *as_of], env=env
    )
    assert caller.exit_code == 0 and jsonlib.loads(caller.stdout)["policy_provenance"]["approved"] is False
    none = runner.invoke(feedback_app, ["cohorts", "--case", "nlp_demo", *as_of], env=env)
    assert none.exit_code == 1  # no decision recorded for nlp and no value given

    # re-review: a decision needs a token (no bare-Actor path); refusals carry the CLI channel; the
    # kill switch stops new decisions
    assert not hasattr(FeedbackLedger, "decide_coverage")
    decide = ["decide-coverage", "--case", "fraud_demo", "--min-coverage", "0.001", "--reason", "test"]
    svc_token = register_actor(paths, "svc-cli", Role.service)
    r = runner.invoke(feedback_app, decide, env=env | {"FACTORY_OPERATOR_TOKEN": svc_token})
    assert r.exit_code == 1
    r = runner.invoke(feedback_app, decide, env=env | {"FACTORY_OPERATOR_TOKEN": "fct_not-a-token"})
    assert r.exit_code == 1
    owner_token = register_actor(paths, "owner-cli", Role.data_owner)
    conn = sqlite3.connect(paths.control_db)
    with conn:
        conn.execute(
            "INSERT INTO flags(name, value, set_by, reason, updated_at)"
            " VALUES ('stop', '1', 'test', 'f01', 'now')"
        )
    conn.close()
    r = runner.invoke(feedback_app, decide, env=env | {"FACTORY_OPERATOR_TOKEN": owner_token})
    assert r.exit_code == 1
    refusals = rows_of(paths, "SELECT code, actor_id, channel FROM feedback_refusals WHERE channel='cli'")
    assert [(x["code"], x["actor_id"]) for x in refusals] == [
        ("forbidden", "svc-cli"),
        ("unauthenticated", None),
        ("forbidden", "owner-cli"),
    ]
    decisions = rows_of(paths, "SELECT actor_id FROM feedback_coverage_decisions")
    assert [x["actor_id"] for x in decisions] == ["eval"]  # only the authenticated owner's decision


def test_review_chain_completed_after_retention_stays_out_of_snapshots(tmp_path: Path) -> None:
    """Re-review: a correction within the retention whose original arrives after it completes the
    chain after the retention; that prediction stays out of snapshots like any expired input."""
    from mlops_factory.canonical import digest_file as _digest
    from mlops_factory.contracts.manifests import DataManifest as Manifest
    from mlops_factory.contracts.manifests import FileEntry, SourceRef

    paths, clock, pids = _bare(tmp_path, "fraud_demo", [{"fraud_score": 0.2}, {"fraud_score": 0.7}])
    split = paths.data / "splits" / "fraud_demo" / "dev.parquet"
    split.parent.mkdir(parents=True)
    pd.DataFrame({"row_id": ["r-a", "r-b"]}).to_parquet(split, index=False)
    man = Manifest(
        schema_version="factory.manifest.data/v1",
        asset_id="fraud_demo-split",
        kind="split",
        case="fraud_demo",
        source=SourceRef(url="derived://test", license="test data", publisher="mlops-factory"),
        files=[
            FileEntry(
                path="data/splits/fraud_demo/dev.parquet", digest=_digest(split), bytes=split.stat().st_size
            )
        ],
        created_at=T_REV,
    )
    (paths.data / "manifests").mkdir(parents=True)
    (paths.data / "manifests" / "fraud_demo-split.manifest.json").write_text(man.model_dump_json())
    p_a, p_b = pids
    with FeedbackLedger.open(paths, clock=clock.now) as ledger:
        for i, (pid, row) in enumerate(((p_a, "r-a"), (p_b, "r-b"))):
            ledger.bind_input(
                pid,
                split="dev",
                row_id=row,
                split_manifest=man.content_digest(),
                record={"row": i, "n": 1},
                bound_by="test",
                now=clock.now(),
            )
        clock.set(T_REV + timedelta(days=5))
        assert _label(ledger, "o2", p_b, 1, clock.now(), version=2, corrects="o1").input_expired is False
        clock.set(T_REV + timedelta(days=7))
        assert _label(ledger, "a1", p_a, 0, clock.now()).input_expired is False
        clock.set(T_REV + timedelta(days=31))
        assert _label(ledger, "o1", p_b, 0, clock.now()).input_expired is True
        clock.set(T_REV + timedelta(days=32))
        thread = ledger.thread(p_b)
        assert thread.status == "labelled" and thread.head is not None and not thread.head.input_expired
        snap = build_snapshot(ledger, "fraud_demo", clock.now(), POLICY)
        table = read_snapshot(paths, snap.digest)
        assert table.column("row_id").to_pylist() == ["r-a"]
        assert {e.reason: e.count for e in snap.manifest.exclusions}["input_expired"] == 1


def test_review_api_refuses_instead_of_failing(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 5: an unverifiable prediction (altered batch outputs) is 409, an unusable control ledger
    503, and JSON nested past the parser's limit 400 on every route - never a 500."""
    from mlops_factory.batch import run as batch_run
    from mlops_factory.interfaces.batch import BatchRequest

    template = approval.shared_template(tmp_path_factory)
    w = approval.world(template, tmp_path)
    rows = list(replay_source(w.paths, "anomaly_demo", n=2).rows)
    frame = pd.DataFrame([r.record for r in rows])
    frame.insert(0, "row_id", ["r-000", "r-001"])
    inp = tmp_path / "batch.parquet"
    frame.to_parquet(inp, index=False)
    done = batch_run.run_batch(w.paths, BatchRequest("anomaly_demo", w.candidates[0], inp))
    assert done.state == "completed" and done.output_manifest is not None
    out = done.output_manifest.parent / "output.parquet"
    out.chmod(0o644)
    out.write_bytes(out.read_bytes() + b"\0")  # the published output no longer verifies
    observed = (approval.T0 - timedelta(hours=1)).isoformat()
    body = {
        "feedback_id": "rv5-a",
        "prediction_id": f"{done.job_key}:r-000",
        "label": 0,
        "source": "original",
        "observed_at": observed,
    }
    auth = {"Authorization": f"Bearer {w.tokens['svc']}"}

    def unopenable(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("unable to open database file")

    # re-review: the intake is opened lazily on the first POST /feedback; if that fails: 503, not 500
    with monkeypatch.context() as mp, w.desk() as desk:
        mp.setattr(FeedbackLedger, "open", unopenable)
        with TestClient(approval_app(desk), base_url="http://127.0.0.1") as c:
            r = c.post("/feedback", json=body, headers=auth)
            assert (r.status_code, r.json()["error"]) == (503, "store_unavailable")
            assert r.headers["cache-control"] == "no-store"
    with w.desk() as desk, TestClient(approval_app(desk), base_url="http://127.0.0.1") as c:
        r = c.post("/feedback", json=body, headers=auth)
        assert (r.status_code, r.json()["error"]) == (409, "prediction_unverifiable")
        assert r.headers["cache-control"] == "no-store"
        deep = ("[" * 30_000 + "]" * 30_000).encode()  # under the 64 KiB body limit
        for route in ("/feedback", "/permits"):
            r = c.post(route, content=deep, headers=auth | {"Content-Type": "application/json"})
            assert (r.status_code, r.json()["error"]) == (400, "invalid_json")

        def locked(self: Any, prediction_id: str) -> Any:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(FeedbackLedger, "prediction", locked)
        r = c.post("/feedback", json=body | {"feedback_id": "rv5-b"}, headers=auth)
        assert (r.status_code, r.json()["error"]) == (503, "store_unavailable")
        assert r.headers["cache-control"] == "no-store"
    codes = [r["code"] for r in rows_of(w.paths, "SELECT code FROM feedback_refusals ORDER BY seq")]
    assert "prediction_unverifiable" in codes and "store_unavailable" in codes


def test_review_unauthenticated_refusals_keep_no_client_identifiers(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Review 9: a request without a valid token leaves a refusal row without the identifiers the
    client chose (only a digest of the body)."""
    template = approval.shared_template(tmp_path_factory)
    w = approval.world(template, tmp_path)
    chosen = {"feedback_id": "attacker-chosen-feedback", "prediction_id": "attacker-chosen-prediction"}
    with w.desk() as desk, TestClient(approval_app(desk), base_url="http://127.0.0.1") as c:
        assert c.post("/feedback", json=chosen).status_code == 401
        assert (
            c.post("/feedback", json=chosen, headers={"Authorization": "Bearer fct_unknown"}).status_code
            == 401
        )
    refusals = rows_of(w.paths, "SELECT * FROM feedback_refusals")
    assert len(refusals) == 2 and {r["code"] for r in refusals} == {"unauthenticated"}
    assert all(
        r["feedback_id"] is None and r["prediction_id"] is None and r["actor_id"] is None for r in refusals
    )
    assert all(r["content_digest"] is not None for r in refusals)
    assert "attacker-chosen" not in dump_db(w.paths)
