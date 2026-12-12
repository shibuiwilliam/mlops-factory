"""F02: the human review queue - queue kinds and selections, the review page, decisions, requests.

Projects are private copies of trained fixture projects (`testing.kits.labeling.world`; built once per
session). Predictions are real: the frozen candidate is served by the S01 app with S02 prediction
records on a virtual clock, and F01 binds each to its train/dev row. The operator of these tests is
*simulated* (`testing.kits.labeling.Operator`: a test client that reads the HTML, fills the forms it
finds with a real reviewer token and posts them like a same-origin browser). No real human operation
is performed here; the runbook (docs/user/runbooks/human-review.md) describes the human procedure.

Inputs, labels and model outputs are never printed: assertions compare counts, ids, digests and
booleans (`ok = a == b; assert ok`), never labels or inputs.
"""

from __future__ import annotations

import html
import math
import sqlite3
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.canonical import digest_json, loads_strict, sha256_hex
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.manifests import PredictionEvent
from mlops_factory.feedback.ledger import FeedbackLedger
from mlops_factory.feedback.rules import rule_for
from mlops_factory.interfaces.labeling import (
    ReviewRequest,
    ReviewRequestRefused,
    open_review_queue,
)
from mlops_factory.labeling import signals
from mlops_factory.labeling.models import DecisionRequest, QueueDesign, ReviewRefused
from mlops_factory.testing.kits import labeling as kit

# ----------------------------------------------------------------------------- helpers


def rows_of(w: kit.ReviewWorld, sql: str, args: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    conn = sqlite3.connect(w.paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def count(w: kit.ReviewWorld, table: str) -> int:
    return int(rows_of(w, f"SELECT COUNT(*) AS n FROM {table}")[0]["n"])


def output_of(w: kit.ReviewWorld, pid: str) -> dict[str, Any]:
    row = rows_of(w, "SELECT event_json FROM prediction_events WHERE prediction_id=?", (pid,))[0]
    return dict(PredictionEvent.model_validate_json(row["event_json"]).output)


def human_label(row: Any) -> Any:
    """The simulated operator's judgement: the row's last disclosed truth (wire form), if any."""
    return row.disclosures[-1].label if row.disclosures else None


def typed(label: Any) -> str:
    """What the operator types into the form for a label."""
    return ", ".join(label) if isinstance(label, list) else str(label)


def input_shown(case: str, record: dict[str, Any], page: str) -> bool:
    """Whether the page carries the input (escaped) - checked without printing it."""
    if case == "nlp_demo":
        return html.escape(record["text"], quote=True) in page
    if case == "vision_demo":
        return f"data:image/png;base64,{record['image_png']}" in page
    if case == "anomaly_demo":
        return all(html.escape(str(v), quote=True) in page for v in record.values())
    if case == "fraud_demo":
        return html.escape(record["customer_id"]) in page and html.escape(record["tx_time"]) in page
    if case == "forecast_demo":
        return html.escape(record["origin"]) in page
    return html.escape(record["as_of"]) in page and html.escape(str(record["customer_id"])) in page


def decide(desk: Any, w: kit.ReviewWorld, actor: str, item_id: str, action: str, **kw: Any) -> Any:
    item = desk.store.item(item_id)
    req = DecisionRequest(
        decision_key=kw.pop("key", f"dk-{actor}-{item_id[3:15]}-{item.revision}-{action}"),
        expected_revision=kw.pop("expected", item.revision),
        action=action,  # type: ignore[arg-type]
        **kw,
    )
    return desk.decide(w.tokens[actor], item_id, req, channel="library")


def error_code(r: Any) -> str:
    """The error code of a refused response (codes never carry an input or a label)."""
    try:
        return str(r.json().get("error"))
    except ValueError:
        return f"status {r.status_code}"


def refused(fn: Any) -> ReviewRefused:
    with pytest.raises(ReviewRefused) as info:
        fn()
    return info.value


def audit_request(w: kit.ReviewWorld, pids: list[str], **kw: Any) -> Any:
    req = ReviewRequest(
        case=w.case,
        kind=kw.pop("kind", "random_audit"),
        prediction_ids=tuple(pids),
        reason=kw.pop("reason", "label_shortage"),
        requested_by=kw.pop("requested_by", "ops-loop"),
        **kw,
    )
    with w.queue(kw.pop("design", None)) as q:
        return q.request(req)


# ----------------------------------------------------------------------------- F02-S1


def test_queues_are_separate_and_items_carry_their_selection(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """uncertainty / high_risk / random_audit are separate kinds over the same candidates; every item
    carries, per kind, its selection probability, design and reason; the uncertainty items are the
    smallest margins, the high-risk items the flagged ones, the audit a reproducible Poisson sample."""
    w = kit.world(tmp_path_factory, "anomaly_demo", tmp_path)
    source, picked = kit.rows(w, 40)
    pids = kit.seed(w, source, picked[:40])
    unbound = kit.seed(w, source, picked[:2], bind=False, tag="unbound")
    outputs = {p: output_of(w, p) for p in pids}
    unknown = "pa-" + "0" * 32 + ".0"
    n = len(pids)

    with w.queue() as q:
        res = {
            kind: q.request(
                ReviewRequest("anomaly_demo", kind, (*pids, *unbound, unknown), "concept_check", "ops-loop")
            )
            for kind in ("uncertainty", "high_risk", "random_audit")
        }
        for kind, r in res.items():
            assert r.enqueued + sum(r.skipped.values()) == n + 3 and not r.replayed
            assert r.skipped["input_not_referenceable"] == 2 and r.skipped["unknown_prediction"] == 1
            assert q.open_items("anomaly_demo", kind) == r.enqueued  # type: ignore[arg-type]
        items = q.items("anomaly_demo")
        assert q.open_items("anomaly_demo") == len(items)

    by_kind: dict[str, dict[str, Any]] = {k: {} for k in res}
    for it in items:
        assert it.state == "open" and it.prediction_id in pids
        assert len(set(it.kinds)) == len(it.kinds)
        for s in it.selections:
            assert 0.0 < s.probability <= 1.0 and s.reason and s.request_id == res[s.kind].request_id
            by_kind[s.kind][it.prediction_id] = s
    assert {k: len(v) for k, v in by_kind.items()} == {k: r.enqueued for k, r in res.items()}

    # uncertainty: the ceil(0.2 n) smallest |score - threshold| margins, probability 1 (selected sample)
    margins = sorted(pids, key=lambda p: (abs(outputs[p]["anomaly_score"] - outputs[p]["threshold"]), p))
    k = math.ceil(QueueDesign().uncertainty_fraction * n)
    assert set(by_kind["uncertainty"]) == set(margins[:k])
    assert all(s.design == "deterministic" and s.probability == 1.0 for s in by_kind["uncertainty"].values())
    assert all(
        "uncertainty" in s.reason and "not representative" in s.reason
        for s in by_kind["uncertainty"].values()
    )
    # high risk: exactly the predictions the model flags
    flagged = {p for p in pids if outputs[p]["review_recommended"]}
    assert set(by_kind["high_risk"]) == flagged
    assert res["high_risk"].skipped.get("not_selected", 0) == n - len(flagged)
    # random audit: Poisson sample, pi = min(1, 20 / n), draw = SHA-256(the request's recorded nonce,
    # request id, prediction id)
    pi = min(1.0, QueueDesign().audit_target / n)
    rid = res["random_audit"].request_id
    frame = {
        r["prediction_id"]: r for r in rows_of(w, "SELECT * FROM review_frame WHERE request_id=?", (rid,))
    }
    assert len(frame) == n + 3
    nonce = rows_of(w, "SELECT nonce FROM review_requests WHERE request_id=?", (rid,))[0]["nonce"]
    for p in pids:
        h = sha256_hex(f"{nonce}\0{rid}\0{p}".encode())
        draw = int(h[:16], 16) / 2.0**64
        f = frame[p]
        assert f["probability"] == pytest.approx(pi) and f["draw"] == pytest.approx(draw)
        assert (f["outcome"] == "enqueued") == (draw < pi) == (p in by_kind["random_audit"])
    for s in by_kind["random_audit"].values():
        assert s.design == "poisson" and s.probability == pytest.approx(pi) and "random audit" in s.reason
    assert frame[unknown]["outcome"] == "unknown_prediction" and frame[unknown]["probability"] is None
    assert {frame[u]["detail"] for u in unbound} == {"not_bound"}

    # a prediction in two kinds is one item with two selections; the same kind is not queued twice
    both = set(by_kind["random_audit"]) & (set(by_kind["uncertainty"]) | flagged)
    assert all(len(next(i for i in items if i.prediction_id == p).selections) >= 2 for p in both)
    # a new uncertainty request selects among the predictions not queued for uncertainty yet
    again = audit_request(w, pids, kind="uncertainty", reason="another_check")
    k2 = math.ceil(QueueDesign().uncertainty_fraction * (n - k))
    assert again.skipped["already_queued"] == k and again.enqueued == k2
    with w.queue() as q:
        unc = {it.prediction_id for it in q.items("anomaly_demo", "uncertainty")}
    assert unc == set(margins[: k + k2])
    audit2 = audit_request(w, pids, reason="second_audit")
    # each prediction belongs to one audit frame: sampled ones are queued, the others were in a frame
    ra = res["random_audit"].enqueued
    assert audit2.enqueued == 0 and dict(audit2.skipped) == {"already_queued": ra, "already_sampled": n - ra}

    # the overview page shows the kinds apart (counts only, no token needed)
    with w.queue() as q:
        now_open = {kind: q.open_items("anomaly_demo", kind) for kind in res}
    assert now_open == {"uncertainty": k + k2, "high_risk": len(flagged), "random_audit": ra}
    with w.client() as c:
        page = c.get("/labeling")
    assert page.status_code == 200
    for kind, waiting in now_open.items():
        assert f"<td>anomaly_demo</td><td>{kind}</td><td>{waiting}</td>" in page.text


# ----------------------------------------------------------------------------- F02-S2


@pytest.mark.parametrize("case", CASES)
def test_operator_processes_one_item_per_case_through_the_page(
    case: str, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """A simulated operator (real forms, a real reviewer token, no human) opens the next item of the
    case through the page, sees the input and the AI prediction apart from the judgement forms, and
    records a label; the label is F01 feedback with source `review`, the reviewer and the role, and the
    review record keeps the AI prediction (output digest) apart from the human judgement."""
    w = kit.world(tmp_path_factory, case, tmp_path)
    source, picked = kit.rows(w, 12)
    chosen = [r for r in picked if human_label(r) is not None][:3]
    assert len(chosen) == 3
    pids = kit.seed(w, source, chosen)
    by_pid = dict(zip(pids, chosen, strict=True))
    r = audit_request(w, pids)
    assert (r.enqueued, dict(r.skipped)) == (3, {})  # every input rebuilt to its recorded digest
    if case in (
        "anomaly_demo",
        "vision_demo",
        "nlp_demo",
    ):  # the cases without a time axis replay train rows too
        tsource, trows = kit.rows(w, 2, split="train")
        tpids = kit.seed(w, tsource, trows[:1], tag="train")
        rt = audit_request(w, tpids, reason="train_rows")
        assert (rt.enqueued, dict(rt.skipped)) == (1, {})
        by_pid.update(zip(tpids, trows[:1], strict=True))
    rule = rule_for(w.paths.root, case)

    with w.client() as c:
        op = kit.Operator(c, w.tokens["rev1"])
        overview = op.page()
        assert overview.status_code == 200
        opened = op.submit(
            op.form(overview.text, action_suffix="/labeling/next"), case=case, kind="random_audit"
        )
        assert opened.status_code == 200 and opened.headers["cache-control"] == "no-store"
        assert "img-src data:" in opened.headers["content-security-policy"]
        page = opened.text
        form = op.form(page, action_suffix="/decision", fields=("label", "decision_key", "expected_revision"))
        item_id = form.action.split("/")[3]
        with w.queue() as q:
            item = q.item(item_id)
        assert item is not None and item.state == "open"
        row = by_pid[item.prediction_id]
        assert input_shown(case, row.record, page)
        assert "not retained" not in page and "cannot be verified" not in page
        assert "AI prediction (the model output, not a label)" in page and "Human judgement" in page
        # the judgement form is never pre-filled with the model's value
        assert form.hidden["action"] == "label" and "label" not in form.hidden
        label = human_label(row)
        done = op.submit(form, label=typed(label))
        assert done.status_code == 201, error_code(done)
        assert "Decision recorded" in done.text
        after = op.page()
        assert "<td>1</td>" in after.text  # one labelled item in the counts

    with FeedbackLedger.open(w.paths, clock=w.clock) as ledger:
        thread = ledger.thread(item.prediction_id)
    assert thread.status == "labelled" and thread.head is not None and len(thread.versions) == 1
    head = thread.head
    assert (head.source, head.actor_id, head.actor_role, head.channel) == (
        "review",
        "rev1",
        "reviewer",
        "api",
    )
    ev = head.event()
    assert (ev.reviewer, ev.reviewer_role.value if ev.reviewer_role else None) == ("rev1", "reviewer")
    same = head.label == rule.normalize(label)
    assert same  # the operator's judgement, not the model's output
    dec = rows_of(w, "SELECT * FROM review_decisions WHERE item_id=?", (item_id,))
    assert len(dec) == 1
    d = dec[0]
    assert (d["action"], d["state_after"], d["reviewer_id"], d["reviewer_role"]) == (
        "label",
        "labelled",
        "rev1",
        "reviewer",
    )
    assert d["feedback_id"] == head.feedback_id and d["feedback_event_digest"] == head.event_digest
    assert d["ai_output_digest"] == digest_json(output_of(w, item.prediction_id))
    assert d["label_digest"] == digest_json(head.label) != d["ai_output_digest"]
    mine = signals.model_label(case, output_of(w, item.prediction_id))
    assert d["ai_agrees"] == (None if mine is None else int(mine == head.label))
    presented = rows_of(w, "SELECT * FROM review_audit WHERE kind='item_presented' AND item_id=?", (item_id,))
    assert len(presented) == 1 and loads_strict(presented[0]["detail_json"])["input_status"] == "shown"


# ----------------------------------------------------------------------------- F02-S3


def test_double_review_conflicts_holds_and_corrections(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Conflicting edits (compare-and-set on the revision), idempotent resends, holds, rejections,
    blind second reviews (agreement, disagreement, adjudication) and mislabel corrections, each a new
    F01 version that keeps the earlier ones; the label dataset export reflects the current labels."""
    w = kit.world(tmp_path_factory, "anomaly_demo", tmp_path)
    source, picked = kit.rows(w, 6)
    pids = kit.seed(w, source, picked[:6])
    truth = {p: int(human_label(r)) for p, r in zip(pids, picked, strict=True)}
    assert audit_request(w, pids).enqueued == 6

    with w.review_desk() as desk:
        items = {it.prediction_id: it.item_id for it in desk.store.items("anomaly_demo")}
        a, b, c_, d, e, f = (items[p] for p in pids)
        ya, yb, yc, yd = (truth[p] for p in pids[:4])
        for actor in ("rev1", "rev2", "rev3"):
            for it in (a, b, c_, d, e):
                desk.present(w.tokens[actor], it, channel="library")

        # conflicting edits: rev2 and rev3 both saw revision 0 of B; the later one is refused
        rb = decide(desk, w, "rev2", b, "label", label=yb)
        assert rb.decision.revision == 1 and not rb.replayed
        stale = refused(
            lambda: decide(desk, w, "rev3", b, "label", label=1 - yb, expected=0, key="dk-rev3-b")
        )
        assert (stale.status, stale.code) == (409, "stale_revision")
        assert len(desk.ledger.thread(pids[1]).versions) == 1
        # an identical resend returns the stored result; the same key with other content is refused
        again = decide(desk, w, "rev2", b, "label", label=yb, expected=0, key=rb.decision.decision_key)
        assert again.replayed and again.decision.feedback_id == rb.decision.feedback_id
        reused = refused(
            lambda: decide(
                desk, w, "rev2", b, "label", label=1 - yb, expected=0, key=rb.decision.decision_key
            )
        )
        assert reused.code == "decision_key_reused"

        # hold: still waiting (counted), then labelled from the held state
        waiting0 = desk.store.open_items("anomaly_demo")
        rc = decide(desk, w, "rev1", c_, "hold", reason="unsure")
        assert rc.decision.state_after == "held" and rc.decision.feedback_id is None
        assert desk.store.open_items("anomaly_demo") == waiting0
        assert (
            refused(lambda: decide(desk, w, "rev1", c_, "hold", reason="free text")).code == "invalid_request"
        )
        desk.present(w.tokens["rev1"], c_, channel="library")
        rc2 = decide(desk, w, "rev1", c_, "label", label=yc)
        assert rc2.decision.revision == 2 and rc2.decision.state_after == "labelled"
        assert desk.store.open_items("anomaly_demo") == waiting0 - 1

        # double review that agrees: confirmed, no new F01 version; the first reviewer cannot confirm
        ra = decide(desk, w, "rev1", a, "label", label=ya)
        v1 = desk.ledger.thread(pids[0]).head
        assert refused(lambda: decide(desk, w, "rev1", a, "second_review", label=ya)).code == "same_reviewer"
        conf = decide(desk, w, "rev2", a, "second_review", label=ya)
        assert conf.decision.state_after == "confirmed" and conf.decision.feedback_id is None
        assert len(desk.ledger.thread(pids[0]).versions) == 1
        # a mislabel correction is a new version that names the old one; the old one is kept
        corr = decide(desk, w, "rev3", a, "correct", label=1 - ya, reason="mislabel")
        thread_a = desk.ledger.thread(pids[0])
        assert [v.version for v in thread_a.versions] == [1, 2]
        assert thread_a.head is not None and thread_a.head.corrects == v1.feedback_id  # type: ignore[union-attr]
        assert thread_a.versions[0].event_digest == v1.event_digest  # type: ignore[union-attr]
        assert (thread_a.head.actor_id, thread_a.head.source) == ("rev3", "review")
        assert corr.decision.feedback_version == 2 and corr.decision.state_after == "labelled"
        assert ra.decision.feedback_id != corr.decision.feedback_id
        assert refused(
            lambda: decide(desk, w, "rev2", a, "correct", label=1 - ya, reason="mislabel")
        ).code == ("no_change")

        # double review that disagrees: disputed (waiting), adjudicated by a third reviewer
        decide(desk, w, "rev1", d, "label", label=yd)
        disp = decide(desk, w, "rev2", d, "second_review", label=1 - yd)
        assert disp.decision.state_after == "disputed"
        assert len(desk.ledger.thread(pids[3]).versions) == 1  # the disagreement writes no label
        assert (
            desk.store.item(d).state in ("disputed",)
            and desk.store.open_items("anomaly_demo", "random_audit") >= 1
        )
        adj = decide(desk, w, "rev3", d, "correct", label=1 - yd, reason="adjudication")
        assert adj.decision.feedback_version == 2 and desk.store.item(d).state == "labelled"

        # reject: no label, not waiting; the item cannot be labelled any more
        rej = decide(desk, w, "rev1", e, "reject", reason="out_of_scope")
        assert rej.decision.state_after == "rejected" and desk.ledger.thread(pids[4]).versions == ()
        assert refused(lambda: decide(desk, w, "rev1", e, "label", label=0)).code == "action_not_allowed"
        # a reviewer who never opened an item cannot decide on it
        assert refused(lambda: decide(desk, w, "rev1", f, "label", label=0)).code == "not_presented"

        # the label dataset: resolved items with the current label, no input columns, read-only
        out = desk.export(w.tokens["dataown"], "anomaly_demo", channel="library")
        assert refused(lambda: desk.export(w.tokens["claude"], "anomaly_demo")).status == 403
        out2 = desk.export(w.tokens["rev1"], "anomaly_demo", channel="library")
        assert out2["digest"] == out["digest"] and not out2["created"]
        assert desk.store.verify_audit() == []

    import pyarrow.parquet as pq

    path = w.paths.root / out["path"]
    assert not os_writable(path)
    table = pq.read_table(path).to_pylist()
    assert {r["item_id"] for r in table} == {a, b, c_, d}
    with FeedbackLedger.open(w.paths, clock=w.clock) as ledger:
        heads = {p: ledger.thread(p).head for p in pids[:4]}
    by_item = {r["item_id"]: r for r in table}
    for p, it in zip(pids[:4], (a, b, c_, d), strict=True):
        h = heads[p]
        assert h is not None and by_item[it]["feedback_id"] == h.feedback_id
        assert by_item[it]["label_json"] is not None and digest_json(
            loads_strict(by_item[it]["label_json"])
        ) == (digest_json(h.label))
    assert by_item[a]["double_reviewed"] and by_item[a]["feedback_version"] == 2
    assert not ({"text", "record", "input"} & set(table[0]))
    # decisions are append-only
    conn = sqlite3.connect(w.paths.control_db)
    for sql in ("UPDATE review_decisions SET state_after='open'", "DELETE FROM review_decisions"):
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(sql)
    conn.close()


def os_writable(path: Path) -> bool:
    import os

    return bool(os.stat(path).st_mode & 0o222)


# ----------------------------------------------------------------------------- F02-S6


def test_review_requests_from_the_operations_loop(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """L02's path (`interfaces.labeling.open_review_queue`): only predictions with a referenceable input
    are queued in the requested kind; the answer is the request id and counts by reason; the same
    request again gives the same result, other content under the same key is refused, and an invalid
    request records nothing."""
    w = kit.world(tmp_path_factory, "anomaly_demo", tmp_path)
    source, picked = kit.rows(w, 12)
    fresh = kit.seed(w, source, picked[:6])
    unbound = kit.seed(w, source, picked[6:8], bind=False, tag="unbound")
    old_start = w.clock() - timedelta(days=40)
    old = kit.seed(w, source, picked[8:10], start=old_start, tag="old")  # past the 30 day retention
    unknown = "pa-" + "f" * 32 + ".0"
    ids = (*fresh, *unbound, *old, unknown)

    def req(**kw: Any) -> ReviewRequest:
        base: dict[str, Any] = {
            "case": "anomaly_demo",
            "kind": "random_audit",
            "prediction_ids": ids,
            "reason": "label_shortage",
            "requested_by": "ops-loop",
            "incident_id": "inc-0001",
            "request_key": "ops-inc-0001-review",
        }
        return ReviewRequest(**(base | kw))

    q = open_review_queue(w.paths, clock=w.clock)
    try:
        first = q.request(req())
        assert (first.enqueued, dict(first.skipped), first.replayed) == (
            6,
            {"input_not_referenceable": 4, "unknown_prediction": 1},
            False,
        )
        assert set(vars(first)) == {"request_id", "enqueued", "skipped", "replayed"}  # counts only
        assert (
            q.open_items("anomaly_demo", "random_audit") == 6
            and q.open_items("anomaly_demo", "high_risk") == 0
        )
        again = q.request(req())
        assert (again.request_id, again.enqueued, dict(again.skipped), again.replayed) == (
            first.request_id,
            6,
            dict(first.skipped),
            True,
        )
        n_req = count(w, "review_requests")
        with pytest.raises(ReviewRequestRefused):
            q.request(req(kind="uncertainty"))  # same key, other content
        for bad in (
            req(case="unknown-case", request_key=None),
            req(kind="everything", request_key=None),  # type: ignore[arg-type]
            req(prediction_ids=(), request_key=None),
            req(prediction_ids=("pa-123", *ids), request_key=None),
            req(reason="Free text reason!", request_key=None),
        ):
            with pytest.raises(ReviewRequestRefused):
                q.request(bad)
        assert count(w, "review_requests") == n_req
    finally:
        q.close()

    # durable: another connection sees the request, its frame and the skip details
    frame = {
        r["prediction_id"]: r
        for r in rows_of(w, "SELECT * FROM review_frame WHERE request_id=?", (first.request_id,))
    }
    assert {frame[p]["detail"] for p in unbound} == {"not_bound"}
    assert {frame[p]["detail"] for p in old} == {"retention_expired"}
    assert all(frame[p]["outcome"] == "enqueued" for p in fresh)
    # on the replay's own (virtual) clock the old predictions are within retention
    vq = open_review_queue(w.paths, clock=lambda: old_start + timedelta(hours=1))
    try:
        late = vq.request(req(prediction_ids=tuple(old), request_key="ops-old-review"))
    finally:
        vq.close()
    assert late.enqueued == 2 and dict(late.skipped) == {}
    # selected kinds through the same interface; already queued / labelled are skipped
    with w.queue() as q2:
        hr = q2.request(req(kind="high_risk", prediction_ids=tuple(fresh), request_key="ops-hr"))
    assert hr.enqueued + hr.skipped.get("not_selected", 0) == 6
    with w.review_desk() as desk:
        it = next(i for i in desk.store.items("anomaly_demo", "random_audit") if i.prediction_id in fresh)
        desk.present(w.tokens["rev1"], it.item_id)
        decide(desk, w, "rev1", it.item_id, "label", label=0)
    with w.queue() as q3:
        un = q3.request(req(kind="uncertainty", prediction_ids=(it.prediction_id,), request_key="ops-unc"))
    assert un.enqueued == 0 and dict(un.skipped) == {"already_labelled": 1}
    # the loop's request never put an input or a label into the queue's records
    req_rows = rows_of(w, "SELECT * FROM review_requests")
    assert all(set(loads_strict(r["skipped_json"])) <= set(kit_skip_reasons()) for r in req_rows)

    # the same queue from the command line (`factory review ...`): counts, estimates, audit, export
    from typer.testing import CliRunner

    from mlops_factory.labeling.cli import review_app

    runner = CliRunner()
    env = {"FACTORY_PROJECT_ROOT": str(w.paths.root)}
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("\n".join(fresh) + "\n", encoding="utf-8")
    cmd = [
        "request",
        "--case",
        "anomaly_demo",
        "--kind",
        "uncertainty",
        "--ids",
        str(ids_file),
        "--reason",
        "cli_check",
    ]
    r = runner.invoke(review_app, [*cmd, "--key", "cli-1"], env=env)
    assert r.exit_code == 0
    out = loads_strict(r.stdout)
    assert out["enqueued"] + sum(out["skipped"].values()) == len(fresh) and not out["replayed"]
    assert loads_strict(runner.invoke(review_app, [*cmd, "--key", "cli-1"], env=env).stdout)["replayed"]
    st = runner.invoke(review_app, ["status"], env=env)
    with w.queue() as q4:
        assert st.exit_code == 0 and loads_strict(st.stdout)["waiting"]["anomaly_demo"] == q4.open_items(
            "anomaly_demo"
        )
    assert (
        runner.invoke(review_app, ["estimate", "--case", "anomaly_demo"], env=env).exit_code != 0
    )  # no token
    est = runner.invoke(
        review_app,
        ["estimate", "--case", "anomaly_demo"],
        env=env | {"FACTORY_OPERATOR_TOKEN": w.tokens["rev1"]},
    )
    assert est.exit_code == 0 and loads_strict(est.stdout)["population_estimate"]["status"] == "inconclusive"
    ver = runner.invoke(review_app, ["verify"], env=env)
    assert ver.exit_code == 0 and loads_strict(ver.stdout)["intact"]
    denied = runner.invoke(
        review_app,
        ["export", "--case", "anomaly_demo"],
        env=env | {"FACTORY_OPERATOR_TOKEN": w.tokens["claude"]},
    )
    assert denied.exit_code == 1
    exported = runner.invoke(
        review_app,
        ["export", "--case", "anomaly_demo"],
        env=env | {"FACTORY_OPERATOR_TOKEN": w.tokens["dataown"]},
    )
    assert exported.exit_code == 0 and loads_strict(exported.stdout)["rows"] == 1
    texts = r.output + st.output + est.output + ver.output + denied.output + exported.output
    assert all(tok not in texts for tok in w.tokens.values())


def kit_skip_reasons() -> tuple[str, ...]:
    from mlops_factory.labeling.models import SKIP_REASONS

    return SKIP_REASONS


# ----------------------------------------------------------------------------- review regressions
#
# Defects found by the F02 review (2026-11-17); each test fails on the code before the fix (the tests
# above follow the happy-path order, which is why they passed).


def seeded(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path, n: int
) -> tuple[Any, list[str], dict[str, int]]:
    w = kit.world(tmp_path_factory, "anomaly_demo", tmp_path)
    source, picked = kit.rows(w, n)
    pids = kit.seed(w, source, picked[:n])
    truth = {p: int(human_label(r)) for p, r in zip(pids, picked, strict=True)}
    return w, pids, truth


def show_all(
    desk: Any, w: kit.ReviewWorld, item_id: str, actors: tuple[str, ...] = ("rev1", "rev2", "rev3")
) -> None:
    for a in actors:
        desk.present(w.tokens[a], item_id, channel="library")


def test_review_audit_frame_ignores_review_outcomes(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Review 1: predictions that review already labelled (or rejected) stay in a later audit frame;
    a sampled one reuses its review label, so the hardest predictions are part of the population."""
    w, pids, truth = seeded(tmp_path_factory, tmp_path, 20)
    unc = audit_request(w, pids, kind="uncertainty")
    assert unc.enqueued == 4
    with w.review_desk() as desk:
        items = desk.store.items("anomaly_demo", "uncertainty")
        for it in items[:3]:
            show_all(desk, w, it.item_id, ("rev1",))
            decide(desk, w, "rev1", it.item_id, "label", label=truth[it.prediction_id])
        show_all(desk, w, items[3].item_id, ("rev1",))
        decide(desk, w, "rev1", items[3].item_id, "reject", reason="out_of_scope")
    audit = audit_request(w, pids)  # pi = min(1, 20/20) = 1: every prediction is sampled
    assert (audit.enqueued, dict(audit.skipped)) == (20, {})
    req = rows_of(w, "SELECT n_frame FROM review_requests WHERE request_id=?", (audit.request_id,))[0]
    assert req["n_frame"] == 20
    with w.review_desk() as desk:
        states = Counter(it.state for it in desk.store.items("anomaly_demo", "random_audit"))
        est = desk.estimate(w.tokens["rev1"], "anomaly_demo")["population_estimate"]
    assert states == Counter({"open": 16, "labelled": 3, "rejected": 1})  # reviewed ones reused
    assert (est["sampled"], est["resolved"], est["frame_size"]) == (20, 3, 20)


def test_review_only_a_third_reviewer_adjudicates(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Review 2: neither the author of the label nor the disagreeing second reviewer settles a dispute;
    the record names the adjudicator and the parties."""
    w, pids, truth = seeded(tmp_path_factory, tmp_path, 3)
    assert audit_request(w, pids).enqueued == 3
    with w.review_desk() as desk:
        it = desk.store.items("anomaly_demo")[0]
        y = truth[it.prediction_id]
        show_all(desk, w, it.item_id)
        decide(desk, w, "rev1", it.item_id, "label", label=y)
        assert (
            decide(desk, w, "rev2", it.item_id, "second_review", label=1 - y).decision.state_after
            == "disputed"
        )
        for party, label in (("rev1", y), ("rev2", 1 - y)):
            r = refused(
                lambda p=party, lab=label: decide(
                    desk, w, p, it.item_id, "correct", label=lab, reason="adjudication"
                )
            )
            assert (r.status, r.code) == (409, "party_to_dispute")
        assert refused(
            lambda: decide(desk, w, "rev3", it.item_id, "correct", label=y, reason="mislabel")
        ).code == ("invalid_request")
        adj = decide(desk, w, "rev3", it.item_id, "correct", label=y, reason="adjudication")
        assert (adj.decision.state_after, adj.decision.reviewer_id) == ("confirmed", "rev3")
        out = desk.export(w.tokens["dataown"], "anomaly_demo")
    entry = rows_of(
        w,
        "SELECT detail_json FROM review_audit WHERE kind='decision' AND item_id=? ORDER BY seq DESC",
        (it.item_id,),
    )[0]
    assert loads_strict(entry["detail_json"])["parties"] == ["rev1", "rev2"]
    import pyarrow.parquet as pq

    rows = {r["item_id"]: r for r in pq.read_table(w.paths.root / out["path"]).to_pylist()}
    assert rows[it.item_id]["adjudicated_by"] == "rev3"


class Crash(RuntimeError):
    pass


def test_review_decisions_resume_after_a_crash(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 3: a crash (or an error) between the intent, the F01 write and the decision record never
    leaves an item stuck or a review label without its decision: the same request resumes, and any
    other decision on the item first completes the orphaned one."""
    w, pids, truth = seeded(tmp_path_factory, tmp_path, 5)
    assert audit_request(w, pids).enqueued == 5
    with w.review_desk() as desk:
        items = [desk.store.item(iid) for iid in sorted(i.item_id for i in desk.store.items("anomaly_demo"))]
        for it in items:
            show_all(desk, w, it.item_id)
        real_submit = desk.intake.submit
        real_record = desk._record_decision

        def versions(it: Any) -> int:
            return len(desk.ledger.thread(it.prediction_id).versions)

        def label_req(it: Any, key: str) -> DecisionRequest:
            return DecisionRequest(
                decision_key=key, expected_revision=0, action="label", label=truth[it.prediction_id]
            )

        # (a) the process dies after the intent, before the F01 write: the retry writes and records it
        def die_before(*a: Any, **k: Any) -> Any:
            raise Crash("before the F01 write")

        monkeypatch.setattr(desk.intake, "submit", die_before)
        with pytest.raises(Crash):
            desk.decide(w.tokens["rev1"], items[0].item_id, label_req(items[0], "dk-a"))
        monkeypatch.setattr(desk.intake, "submit", real_submit)
        assert versions(items[0]) == 0 and desk.store.item(items[0].item_id).state == "open"
        w.clock.advance(seconds=5)
        r = desk.decide(w.tokens["rev1"], items[0].item_id, label_req(items[0], "dk-a"))
        assert (r.decision.revision, r.decision.feedback_version, versions(items[0])) == (1, 1, 1)

        # (b) it dies after the F01 write: the same request completes the decision, no second version
        def die_after(*a: Any, **k: Any) -> Any:
            real_submit(*a, **k)
            raise Crash("after the F01 write")

        for it, key in ((items[1], "dk-b"), (items[2], "dk-c")):
            monkeypatch.setattr(desk.intake, "submit", die_after)
            with pytest.raises(Crash):
                desk.decide(w.tokens["rev1"], it.item_id, label_req(it, key))
            monkeypatch.setattr(desk.intake, "submit", real_submit)
            assert versions(it) == 1 and desk.store.item(it.item_id).state == "open"
        w.clock.advance(seconds=5)
        rb = desk.decide(w.tokens["rev1"], items[1].item_id, label_req(items[1], "dk-b"))
        assert (
            rb.decision.feedback_version,
            versions(items[1]),
            desk.store.item(items[1].item_id).state,
        ) == (
            1,
            1,
            "labelled",
        )
        # another reviewer's decision first completes the orphaned label (no review label is left
        # without its decision), then its own stale revision is refused
        stale = refused(
            lambda: desk.decide(
                w.tokens["rev2"],
                items[2].item_id,
                DecisionRequest(
                    decision_key="dk-c2", expected_revision=0, action="reject", reason="duplicate"
                ),
            )
        )
        assert stale.code == "stale_revision"
        it2 = desk.store.item(items[2].item_id)
        assert (it2.state, it2.decisions[0].reviewer_id, versions(items[2])) == ("labelled", "rev1", 1)
        recovered = rows_of(
            w, "SELECT detail_json FROM review_audit WHERE kind='decision' AND item_id=?", (it2.item_id,)
        )
        assert loads_strict(recovered[0]["detail_json"])["recovered"] is True

        # (c) the decision record fails (e.g. a busy database): the retry records it
        calls = {"n": 0}

        def busy_once(*a: Any, **k: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return real_record(*a, **k)

        monkeypatch.setattr(desk, "_record_decision", busy_once)
        with pytest.raises(sqlite3.OperationalError):
            desk.decide(w.tokens["rev1"], items[3].item_id, label_req(items[3], "dk-d"))
        rd = desk.decide(w.tokens["rev1"], items[3].item_id, label_req(items[3], "dk-d"))
        assert (rd.decision.revision, versions(items[3])) == (1, 1)
        monkeypatch.setattr(desk, "_record_decision", real_record)

        # (d) a decision key reused on another item is refused before anything is written
        reuse = refused(lambda: desk.decide(w.tokens["rev1"], items[4].item_id, label_req(items[4], "dk-a")))
        assert reuse.code == "decision_key_reused" and versions(items[4]) == 0
        assert desk.store.verify_audit() == []


def test_review_audit_draws_take_a_secret_nonce(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Review 4: the audit draws hash a nonce drawn when the request is recorded, so a requester
    cannot compute (and grind keys for) the sample from the request key; the draws are reproducible
    from the record and a resend returns the stored sample."""
    w, pids, _ = seeded(tmp_path_factory, tmp_path, 40)
    first = audit_request(w, pids, request_key="ops-395")
    req = rows_of(w, "SELECT request_id, nonce FROM review_requests WHERE request_id=?", (first.request_id,))[
        0
    ]
    nonce = req["nonce"]
    assert isinstance(nonce, str) and len(nonce) == 32 and int(nonce, 16) >= 0
    frame = rows_of(
        w,
        "SELECT prediction_id, draw, probability, outcome FROM review_frame WHERE request_id=?",
        (first.request_id,),
    )
    for f in frame:
        keyed_only = int(sha256_hex(f"{first.request_id}\0{f['prediction_id']}".encode())[:16], 16) / 2.0**64
        recorded = (
            int(sha256_hex(f"{nonce}\0{first.request_id}\0{f['prediction_id']}".encode())[:16], 16) / 2.0**64
        )
        assert f["draw"] == pytest.approx(recorded) and f["draw"] != pytest.approx(keyed_only)
        assert (f["outcome"] == "enqueued") == (f["draw"] < f["probability"])
    again = audit_request(w, pids, request_key="ops-395")
    assert again.replayed and again.enqueued == first.enqueued
    assert rows_of(w, "SELECT COUNT(*) AS n FROM review_requests")[0]["n"] == 1


def test_review_label_never_overrides_another_source(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Review 5: a blind `label` never corrects a label from another source; the reviewer confirms it
    with a second review or changes it with an explicit, reasoned correction."""
    w, pids, truth = seeded(tmp_path_factory, tmp_path, 2)
    assert audit_request(w, pids).enqueued == 2
    with w.review_desk() as desk:
        a, b = desk.store.items("anomaly_demo")
        for it in (a, b):
            sub = {
                "feedback_id": "orig-" + it.prediction_id[3:15],
                "prediction_id": it.prediction_id,
                "label": truth[it.prediction_id],
                "source": "original",
                "observed_at": (w.clock() - timedelta(minutes=1)).isoformat(),
            }
            desk.intake.submit(w.tokens["svc"], sub, channel="library")
            show_all(desk, w, it.item_id)
        ya, yb = truth[a.prediction_id], truth[b.prediction_id]
        blind = refused(lambda: decide(desk, w, "rev1", a.item_id, "label", label=1 - ya))
        assert (blind.status, blind.code) == (409, "already_labelled")
        assert [v.source for v in desk.ledger.thread(a.prediction_id).versions] == ["original"]
        conf = decide(desk, w, "rev1", a.item_id, "second_review", label=ya)
        assert (
            conf.decision.state_after == "confirmed"
            and len(desk.ledger.thread(a.prediction_id).versions) == 1
        )
        corr = decide(desk, w, "rev2", b.item_id, "correct", label=1 - yb, reason="mislabel")
        thread = desk.ledger.thread(b.prediction_id)
        assert [v.source for v in thread.versions] == ["original", "review"]
        assert (
            corr.decision.reason_code == "mislabel"
            and thread.versions[1].corrects == thread.versions[0].feedback_id
        )


def test_review_nonresponse_is_adjusted_per_frame() -> None:
    """Review 6: the resolved items of a frame carry the weight of its unresolved ones (the stated
    missing-at-random-within-frame assumption). Two frames of N=100 sampled with pi=0.2; accuracy
    0.95 in the first (all 20 resolved), 0.5 in the second (12 of 20 resolved): the population's
    accuracy is 0.725; pooling 1/pi weights over the respondents would give 0.78."""
    from mlops_factory.labeling.estimates import Unit, hajek

    units = [Unit("f1", 0.2, 1.0) for _ in range(19)] + [Unit("f1", 0.2, 0.0)]
    units += [Unit("f2", 0.2, 1.0) for _ in range(6)] + [Unit("f2", 0.2, 0.0) for _ in range(6)]
    units += [Unit("f2", 0.2, None) for _ in range(8)]
    out = hajek(units, share=True)
    assert out["value"] == pytest.approx(0.725) and out["weights_sum"] == pytest.approx(200.0)
    low, high = out["ci95"]
    assert low < 0.725 < high
    # a frame with no resolved item has nothing to stand for it: it is excluded and reported, and the
    # estimate covers the other frames only - unless the excluded share is above the bound
    few = [Unit("f1", 0.5, 1.0) for _ in range(5)] + [Unit("f3", 1.0, None)]
    out = hajek(few, share=True, frame_sizes={"f1": 10, "f3": 1}, max_excluded_share=0.1)
    assert not out["problems"] and out["value"] == pytest.approx(1.0)
    assert out["coverage"]["excluded"] | {"why": None} == {
        "frames": 1,
        "predictions": 1.0,
        "share": pytest.approx(1 / 11),
        "requests": ["f3"],
        "why": None,
    }
    assert out["coverage"]["covered"] == {"frames": 1, "predictions": 10.0}
    many = few + [Unit("f4", 0.2, None) for _ in range(20)]
    blocked = hajek(many, share=True, frame_sizes={"f1": 10, "f3": 1, "f4": 100}, max_excluded_share=0.1)
    assert blocked["problems"] and "value" not in blocked
    assert blocked["coverage"]["excluded"]["share"] == pytest.approx(101 / 111)


def test_review_inputs_are_revalidated_on_every_view(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Review 7: a long-lived desk never serves an input whose source file is gone (or replaced)."""
    w, pids, truth = seeded(tmp_path_factory, tmp_path, 2)
    assert audit_request(w, pids).enqueued == 2
    with w.review_desk() as desk:
        it = desk.store.items("anomaly_demo")[0]
        assert desk.present(w.tokens["rev1"], it.item_id).input.shown
        split = w.paths.data / "splits" / "anomaly_demo" / f"{it.position.split}.parquet"
        gone = split.with_suffix(".gone")
        split.rename(gone)
        try:
            view = desk.present(w.tokens["rev1"], it.item_id)
            assert (
                not view.input.shown and view.input.record is None and view.input.detail == "source_missing"
            )
            r = refused(lambda: decide(desk, w, "rev1", it.item_id, "label", label=truth[it.prediction_id]))
            assert r.code == "input_not_shown"
        finally:
            gone.rename(split)
        assert desk.present(w.tokens["rev1"], it.item_id).input.shown
        # a replaced file (the row's readings changed) is read again and no longer matches the digest
        import pandas as pd

        original = split.read_bytes()
        frame = pd.read_parquet(split)
        numeric = [c for c in frame.columns if c != "row_id" and pd.api.types.is_float_dtype(frame[c])]
        frame.loc[frame["row_id"].astype(str) == it.position.row_id, numeric[0]] += 1.0
        split.chmod(0o644)
        frame.to_parquet(split)
        try:
            view = desk.present(w.tokens["rev1"], it.item_id)
            assert not view.input.shown and view.input.detail == "digest_mismatch"
        finally:
            split.write_bytes(original)
        assert desk.present(w.tokens["rev1"], it.item_id).input.shown


def test_review_small_surfaces(tmp_path_factory: pytest.TempPathFactory, tmp_path: Path) -> None:
    """Review 8: estimates need a human token and withhold small selected samples; "next" skips held
    items; every export is audited; a case without a label rule is refused, not a 500."""
    w, pids, truth = seeded(tmp_path_factory, tmp_path, 10)
    assert audit_request(w, pids, kind="uncertainty").enqueued == 2
    with w.review_desk() as desk:
        first, second = desk.store.items("anomaly_demo")
        show_all(desk, w, first.item_id, ("rev1",))
        decide(desk, w, "rev1", first.item_id, "hold", reason="needs_context")
        assert desk.present_next(w.tokens["rev1"], "anomaly_demo", None).item.item_id == second.item_id
        decide(desk, w, "rev1", second.item_id, "label", label=truth[second.prediction_id])
        empty = refused(lambda: desk.present_next(w.tokens["rev1"], "anomaly_demo", None))
        assert empty.code == "queue_empty"  # only a held item is left
        desk.export(w.tokens["dataown"], "anomaly_demo")
        desk.export(w.tokens["rev1"], "anomaly_demo")
    assert len(rows_of(w, "SELECT 1 FROM review_audit WHERE kind='export'")) == 2
    with w.client() as c:
        assert c.get("/labeling/estimates/anomaly_demo").status_code == 401
        bearer = {"Authorization": f"Bearer {w.tokens['claude']}"}
        assert c.get("/labeling/estimates/anomaly_demo", headers=bearer).status_code == 403
        r = c.get("/labeling/estimates/anomaly_demo", headers={"Authorization": f"Bearer {w.tokens['rev1']}"})
        assert r.status_code == 200
        sel = r.json()["selected_samples"]["uncertainty"]
        assert (sel["resolved"], sel["unweighted_mean"], sel["withheld"]) == (1, None, True)
    data = w.paths.root / "contracts" / "cases" / "anomaly_demo" / "data.yaml"
    data.write_text(
        data.read_text(encoding="utf-8").replace("再生時に仮想時計で遅延開示（F01）", "未定"),
        encoding="utf-8",
    )
    with w.client() as c:
        r = c.get("/labeling/estimates/anomaly_demo", headers={"Authorization": f"Bearer {w.tokens['rev1']}"})
        assert (r.status_code, r.json()["error"]) == (409, "rule_unavailable")


# ------------------------------------------------------------- re-review regressions (2026-11-17)


def test_review_an_unresolved_frame_never_blocks_the_estimate(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Re-review 1: a one-prediction audit request whose only item was rejected (terminal) used to
    make the case's estimate inconclusive for good. Now the estimate covers the frames that have
    respondents and reports the excluded frame (frames, predictions, share) explicitly."""
    w = kit.world(tmp_path_factory, "anomaly_demo", tmp_path)
    source, picked = kit.rows(w, 41)
    pids = kit.seed(w, source, picked[:40])
    solo = kit.seed(w, source, picked[40:41], tag="solo")
    truth = {p: int(human_label(r)) for p, r in zip([*pids, *solo], picked[:41], strict=True)}
    assert audit_request(w, solo, request_key="solo").enqueued == 1
    # The prediction ids are random per run, so the audit draw is too: with the default target (20 of 40,
    # p = 0.5) fewer than 12 items were drawn in about 0.3% of runs (T07, 2026-11-23). A target of 30
    # (p = 0.75) makes that ~1e-9 and is still a random audit with known inclusion probabilities.
    with w.queue(QueueDesign(audit_target=30)) as q:
        big = q.request(
            ReviewRequest(
                case=w.case,
                kind="random_audit",
                prediction_ids=tuple(pids),
                reason="label_shortage",
                requested_by="ops-loop",
                request_key="big",
            )
        )
    assert big.enqueued >= 12
    with w.review_desk() as desk:
        for it in desk.store.items("anomaly_demo", "random_audit"):
            show_all(desk, w, it.item_id, ("rev1",))
            if it.prediction_id in solo:
                decide(desk, w, "rev1", it.item_id, "reject", reason="duplicate")
            else:
                decide(desk, w, "rev1", it.item_id, "label", label=truth[it.prediction_id])
        sampled = [it for it in desk.store.items("anomaly_demo", "random_audit") if it.prediction_id in pids]
        est = desk.estimate(w.tokens["rev1"], "anomaly_demo")["population_estimate"]
    out = {p: output_of(w, p) for p in pids}
    correct = [
        float(int(out[it.prediction_id]["review_recommended"]) == truth[it.prediction_id]) for it in sampled
    ]
    assert est["status"] == "estimated" and est["value"] == pytest.approx(sum(correct) / len(correct))
    assert (est["sampled"], est["resolved"]) == (len(sampled) + 1, len(sampled))
    cov = est["coverage"]
    assert cov["covered"] == {"frames": 1, "predictions": 40.0}
    assert (cov["excluded"]["frames"], cov["excluded"]["predictions"]) == (1, 1.0)
    assert cov["excluded"]["share"] == pytest.approx(1 / 41) and "not covered" in est["covers"]


def test_review_unauthenticated_requests_do_not_grow_the_audit(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Re-review 3: token-free requests are counted, not audited one entry each: a local process
    cannot grow the audit chain without limit."""
    w = kit.world(tmp_path_factory, "anomaly_demo", tmp_path)
    with w.client() as c:
        for _ in range(50):
            assert c.get("/labeling/estimates/anomaly_demo").status_code == 401
        for _ in range(10):
            assert (
                c.post("/labeling/item", data={"item_id": "ri-x"}, headers=kit.SAME_ORIGIN).status_code == 401
            )
    entries = [
        loads_strict(r["detail_json"])
        for r in rows_of(w, "SELECT detail_json FROM review_audit WHERE kind='access_refused'")
    ]
    unauth = [e for e in entries if e.get("code") == "unauthenticated"]
    assert 1 <= len(unauth) <= 2 and sum(e["count"] for e in unauth) == 60
