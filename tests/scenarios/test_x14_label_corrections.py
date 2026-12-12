"""X14 (label corrections), F01's part: a correction is a new version, the original is kept as it
was, and each version keeps its source, observed time, arrival time and what it corrects; a label
that is not observed is recorded with its reason, never as a negative (F01-S2). The input retention
(contract retention_days) never stops a correction or a withdrawal: they are recorded after it too.

The fraud fixture's generator injects wrong first labels that are corrected seven days later
(`fraud-gen`, synthetic). The replay discloses them on a virtual clock; one first label is made to
arrive after its own correction (out of order). The second half of X14 - audit samples kept apart
from selected review samples - belongs to F02.

Labels are never printed: assertions compare counts, versions, ids and digests.
"""

from __future__ import annotations

import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mlops_factory.canonical import digest_bytes, digest_file
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.manifests import FeedbackEvent
from mlops_factory.feedback.cohorts import cohorts, quality
from mlops_factory.feedback.models import Actor, FeedbackRefused, FeedbackSubmission
from mlops_factory.feedback.replay import feedback_id
from mlops_factory.feedback.rules import CoveragePolicy
from mlops_factory.feedback.snapshot import build_snapshot, read_snapshot
from mlops_factory.feedback.sources import replay_source, special
from mlops_factory.testing.kits import feedback as testkit

POLICY = CoveragePolicy(min_coverage=0.3, min_labels=1)  # synthetic scenario value, not a user's decision
SVC = Actor("svc", Role.service)
REVIEWER = Actor("rev", Role.reviewer)
US = timedelta(microseconds=1)


def _labels(table: Any) -> dict[str, tuple[int, Any]]:
    cols = (table.column(c).to_pylist() for c in ("row_id", "feedback_version", "label"))
    return {r: (v, lab) for r, v, lab in zip(*cols, strict=True)}


def test_corrections_are_new_versions_and_history_is_kept(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    p = testkit.project(tmp_path_factory, "fraud_demo", tmp_path)
    split = p.paths.data / "splits" / "fraud_demo" / "dev.parquet"
    truth = {
        str(r): int(y)
        for r, y in pd.read_parquet(split, columns=["row_id", "is_fraud"]).itertuples(index=False)
    }
    source = replay_source(p.paths, "fraud_demo", n=20)
    rows = list(source.rows)
    corrected = [r for r in rows if any(d.version == 2 for d in r.disclosures)]
    never = [r for r in rows if not r.disclosures]
    assert len(corrected) >= 2 and len(never) >= 2
    late = corrected[0]  # its first label arrives ten days late: after its correction

    def lag(row: Any, d: Any) -> timedelta:
        return timedelta(days=10) if row.tag == late.tag and d.version == 1 else timedelta(0)

    with testkit.replaying(p, source, arrival_lag=lag) as (ledger, driver, clock):
        driver.advance()
        assert driver.done and not driver.log.refused
        pid = driver.log.predictions
        appended = {res.feedback_id: res for _, res in driver.log.appended}

        # every correction is a second version that names the first; the first is stored unchanged
        wrong_first = right_head = 0
        for r in corrected:
            thread = ledger.thread(pid[r.tag])
            v1, v2 = thread.versions
            assert (v1.version, v2.version, v2.corrects, v1.corrects) == (1, 2, v1.feedback_id, None)
            assert (
                thread.status == "labelled"
                and thread.head is not None
                and thread.head.feedback_id == v2.feedback_id
            )
            for v in (v1, v2):
                stored = FeedbackEvent.model_validate_json(v.event_json)
                assert stored.content_digest() == v.event_digest == appended[v.feedback_id].event_digest
                assert (stored.source, v.source, v.channel, v.actor_role) == (
                    "synthetic_truth",
                    "synthetic_truth",
                    "replay",
                    "service",
                )
                assert stored.observed_at == v.observed_at and stored.recorded_at == v.recorded_at
            d1, d2 = sorted(r.disclosures, key=lambda d: d.version)
            assert (v1.observed_at, v2.observed_at) == (d1.at, d2.at)
            assert (v1.recorded_at, v2.recorded_at) == (d1.at + lag(r, d1), d2.at)
            wrong_first += int(v1.label != truth[r.row_id])
            right_head += int(v2.label == truth[r.row_id])
        assert (wrong_first, right_head) == (len(corrected), len(corrected))

        # point in time: the first label is current until its correction has arrived
        r = corrected[-1]  # the latest corrected row: later appends stay within its input retention
        v1, v2 = ledger.thread(pid[r.tag]).versions
        before, after = (
            ledger.thread(pid[r.tag], as_of=v2.recorded_at - US),
            ledger.thread(pid[r.tag], as_of=v2.recorded_at),
        )
        assert (before.head.version, after.head.version) == (1, 2)  # type: ignore[union-attr]

        # out of order: the correction alone is not used; once its original arrives, the correction is current
        lv1, lv2 = ledger.thread(pid[late.tag]).versions
        assert lv1.recorded_at > lv2.recorded_at
        assert ledger.thread(pid[late.tag], as_of=lv2.recorded_at).status == "incomplete"
        view = cohorts(ledger, "fraud_demo", lv2.recorded_at, POLICY)
        status = {m.prediction.prediction_id: m.status for c in view.cohorts for m in c.members}
        assert status[pid[late.tag]] == "incomplete"
        done = ledger.thread(pid[late.tag], as_of=lv1.recorded_at)
        assert done.status == "labelled" and done.head is not None and done.head.version == 2

        # snapshots before and after a correction differ; the earlier one keeps the first label
        t_a = v2.recorded_at - US
        snap_a = build_snapshot(ledger, "fraud_demo", t_a, POLICY)
        bytes_a = snap_a.file.read_bytes()
        snap_b = build_snapshot(ledger, "fraud_demo", clock.now(), POLICY)
        assert snap_a.digest != snap_b.digest and snap_a.file.read_bytes() == bytes_a
        assert digest_file(snap_a.file) == digest_bytes(bytes_a) == snap_a.manifest.files[0].digest
        in_a, in_b = (
            _labels(read_snapshot(p.paths, snap_a.digest)),
            _labels(read_snapshot(p.paths, snap_b.digest)),
        )
        version_a, label_a = in_a[r.row_id]
        version_b, label_b = in_b[r.row_id]
        flags = (version_a, version_b, int(label_a != truth[r.row_id]), int(label_b == truth[r.row_id]))
        assert flags == (1, 2, 1, 1)

        # a third version from a reviewer: another source in the same history (the virtual clock moves on:
        # arrivals after the replay's last one, so earlier as-of views stay as they were)
        now = clock.now() + timedelta(hours=1)
        clock.set(now)
        res = ledger.append(
            FeedbackSubmission(
                feedback_id="x14-review-v3",
                prediction_id=pid[r.tag],
                label=truth[r.row_id],
                source="review",
                observed_at=now - timedelta(minutes=5),
                version=3,
                corrects=v2.feedback_id,
            ),
            REVIEWER,
            channel="library",
            now=now,
        )
        assert res.outcome == "recorded"
        history = ledger.thread(pid[r.tag]).versions
        assert [(v.version, v.source, v.actor_role) for v in history] == [
            (1, "synthetic_truth", "service"),
            (2, "synthetic_truth", "service"),
            (3, "review", "reviewer"),
        ]
        ev3 = history[2].event()
        assert (ev3.reviewer, ev3.reviewer_role, ev3.corrects) == ("rev", Role.reviewer, v2.feedback_id)

        # refused corrections: of another prediction's label, and a second correction of one version
        other = corrected[-2]
        other_v2 = ledger.thread(pid[other.tag]).versions[1]
        e = _refused(
            lambda: ledger.append(
                FeedbackSubmission(
                    feedback_id="x14-mismatch",
                    prediction_id=pid[other.tag],
                    label=0,
                    source="review",
                    observed_at=other_v2.recorded_at,
                    version=4,
                    corrects="x14-review-v3",
                ),
                REVIEWER,
                channel="library",
                now=other_v2.recorded_at + timedelta(hours=1),
            )
        )
        assert (e.status, e.code) == (409, "correction_mismatch")
        e = _refused(
            lambda: ledger.append(
                FeedbackSubmission(
                    feedback_id="x14-fork",
                    prediction_id=pid[r.tag],
                    label=0,
                    source="review",
                    observed_at=now,
                    version=3,
                    corrects=v2.feedback_id,
                ),
                REVIEWER,
                channel="library",
                now=now,
            )
        )
        assert (e.status, e.code) == (409, "correction_conflict")

        # a label that is not observed is a declared fact with its reason, never a negative
        unobserved = never[-2:]
        for i, r_never in enumerate(unobserved):
            when = now + timedelta(hours=1 + i)
            clock.set(when)
            res = ledger.append(
                FeedbackSubmission(
                    feedback_id=f"x14-unobserved-{i}",
                    prediction_id=pid[r_never.tag],
                    unobserved_reason="never_arrives",
                    source="synthetic_truth",
                    observed_at=when,
                ),
                SVC,
                channel="library",
                now=when,
            )
            assert res.outcome == "recorded"
        un = ledger.thread(pid[unobserved[0].tag])
        assert (
            un.status == "unobserved" and un.head is not None and un.head.unobserved_reason == "never_arrives"
        )
        assert un.head.label is None and un.head.event().label is None
        at = now + timedelta(hours=2, minutes=1)
        clock.set(at)
        view = cohorts(ledger, "fraud_demo", at, POLICY)
        members = {m.prediction.prediction_id: m for c in view.cohorts for m in c.members}
        assert {members[pid[u.tag]].status for u in unobserved} == {"unobserved"}
        q = quality(view, ledger)
        used = {m.prediction.prediction_id for m in view.labelled()}
        assert not {pid[u.tag] for u in unobserved} & used and q.n == len(used)
        # a label that arrives later is a correction of the unobserved version; the reason stays recorded
        when = now + timedelta(hours=3)
        clock.set(when)
        res = ledger.append(
            FeedbackSubmission(
                feedback_id="x14-observed-later",
                prediction_id=pid[unobserved[0].tag],
                label=truth[unobserved[0].row_id],
                source="synthetic_truth",
                observed_at=when,
                version=2,
                corrects="x14-unobserved-0",
            ),
            SVC,
            channel="library",
            now=when,
        )
        assert res.outcome == "recorded"
        later = ledger.thread(pid[unobserved[0].tag])
        assert later.status == "labelled" and [v.unobserved_reason for v in later.versions] == [
            "never_arrives",
            None,
        ]

        # after the input retention (contract retention_days, 30 days): a correction and a withdrawal
        # of a label are still accepted; the known-wrong label is never current again, and the
        # prediction leaves snapshots (its input is past retention) but not the record of what is true
        old = corrected[0]
        gone = next(x for x in rows if x.disclosures and not special(x) and x.tag != r.tag)
        late_at = max(clock.now(), max(old.at, gone.at) + timedelta(days=31))
        clock.set(late_at)
        old_head = ledger.thread(pid[old.tag]).head
        assert old_head is not None and old_head.version == 2
        res = ledger.append(
            FeedbackSubmission(
                feedback_id="x14-after-retention-v3",
                prediction_id=pid[old.tag],
                label=1 - truth[old.row_id],
                source="review",
                observed_at=late_at,
                version=3,
                corrects=old_head.feedback_id,
            ),
            REVIEWER,
            channel="library",
            now=late_at,
        )
        assert (res.outcome, res.status, res.input_expired) == ("recorded", 201, True)
        res = ledger.append(
            FeedbackSubmission(
                feedback_id="x14-withdrawn",
                prediction_id=pid[gone.tag],
                unobserved_reason="withdrawn",
                source="synthetic_truth",
                observed_at=late_at,
                version=2,
                corrects=feedback_id("fraud_demo", gone, 1),
            ),
            SVC,
            channel="library",
            now=late_at + US,
        )
        assert (res.outcome, res.input_expired) == ("recorded", True)
        clock.set(late_at + timedelta(minutes=1))
        view = cohorts(ledger, "fraud_demo", clock.now(), POLICY)
        members = {m.prediction.prediction_id: m for c in view.cohorts for m in c.members}
        old_member, gone_member = members[pid[old.tag]], members[pid[gone.tag]]
        assert old_member.status == "labelled" and old_member.head is not None
        assert (old_member.head.feedback_id, old_member.head.input_expired) == (
            "x14-after-retention-v3",
            True,
        )
        assert gone_member.status == "unobserved"  # withdrawn: neither a label nor a negative
        assert pid[gone.tag] not in {m.prediction.prediction_id for m in quality_members(view)}
        snap_c = build_snapshot(ledger, "fraud_demo", clock.now(), POLICY)
        in_c = _labels(read_snapshot(p.paths, snap_c.digest))
        assert old.row_id not in in_c and gone.row_id not in in_c
        assert {e.reason: e.count for e in snap_c.manifest.exclusions}.get("input_expired", 0) >= 1

        # append-only in the database itself
        conn = sqlite3.connect(p.paths.control_db)
        try:
            for sql in (
                "UPDATE feedback_events SET label_json='0' WHERE feedback_id='x14-review-v3'",
                "DELETE FROM feedback_events WHERE feedback_id='x14-review-v3'",
                "DELETE FROM feedback_inputs",
                "UPDATE feedback_inputs SET row_id='x'",
            ):
                with pytest.raises(sqlite3.DatabaseError):
                    conn.execute(sql)
            with pytest.raises(sqlite3.IntegrityError):  # a second version 1 for one prediction
                conn.execute(
                    "INSERT INTO feedback_events SELECT NULL, 'x14-forged', prediction_id, prediction_kind,"
                    " case_id, release_id, candidate, prediction_at, prediction_epoch, version, corrects,"
                    " source, label_json, unobserved_reason, observed_at, observed_epoch, recorded_at,"
                    " recorded_epoch, maturity, input_expired, actor_id, actor_role, channel, content_digest,"
                    " event_digest, event_json FROM feedback_events WHERE feedback_id=?",
                    (feedback_id("fraud_demo", r, 1),),
                )
        finally:
            conn.close()
        assert len(ledger.thread(pid[r.tag]).versions) == 3


def quality_members(view: Any) -> list[Any]:
    """The members `quality` may use: labelled members of mature cohorts."""
    return list(view.labelled())


def _refused(fn: Any) -> FeedbackRefused:
    with pytest.raises(FeedbackRefused) as info:
        fn()
    return info.value
