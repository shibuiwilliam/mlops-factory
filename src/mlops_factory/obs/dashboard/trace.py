"""From one prediction id to everything recorded about it (O01).

`trace(ctx, prediction_id)` reads the ledger snapshot and the stored documents of a `collect.Context`
and returns one link per kind of record, each with a `state` and its `sources`:

- prediction: `prediction_events` (S02): case, status, latency, times, model, route generation;
- request: the traced attempt's own outcome (status, error code) and its reservation in
  `prediction_requests` (whose state is the latest attempt's: shown only for that attempt);
- route: `route_requests` (S05 router): the answers of the traced attempt only (status, error code,
  release, generation; pruned after the router's window);
- release: what admitted the release when the prediction was made, never later: the online experiment
  binding when its treatment arm answered, else the release record (S04/S05: seq and hash, permit,
  evaluation report and isolation) recorded by then - or routed by then by its operation - with the
  operation of that record's route generation;
- candidate, run, data: the candidate manifest in the lineage store (R02): model, run (job, trial,
  MLflow run, model version), data and split manifests;
- input: `feedback_inputs` (F01): the prediction was replayed from a train/dev row (simulated); the
  trace's `provenance` is the dashboard's one rule (`collect.provenance_tables`);
- feedback, cohort: F01's label thread (status, versions, sources, channels - never the label) and the
  maturity of its cohort;
- snapshots: F01 feedback snapshots whose file lists the prediction (DuckDB, the id column only);
- review: F02 items and the requests that considered it (kind, reason code, incident id);
- experiment: S06/S09 plan, evidence kind, assigned and served arm, fallback reason, exposure, outcome
  count, online binding (never the subject or an outcome value);
- incidents: L02 operations-loop incidents named by its review requests, or of its release/candidate
  whose decided window holds the prediction time;
- export: the JSONL export file that holds its event, or that it is not exported yet.

Link states: `linked` (found, with sources), `none` (the records say there is none: no assignment, no
label yet, not reviewed), `unavailable` (a source is missing or unreadable: a table an older ledger
lacks, a document not in the store).
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

from mlops_factory.canonical import digest_bytes

from .collect import Context, candidate_doc, doc_ref, evaluation_report, iso, release_records
from .frames import epoch
from .model import TRACE_SCHEMA, safe_note, safe_text

ONLINE_ID = re.compile(r"(pa-[0-9a-f]{32})\.(0|[1-9][0-9]{0,5})")
BATCH_ID = re.compile(r"(bj-[0-9a-f]{64}):([a-z0-9][a-z0-9_.:\-]*)")
_EXPORT = re.compile(r"(\d{12})-(\d{12})\.jsonl")


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if value is None or isinstance(value, bool | int | float):
        return value
    return safe_text(value)


NOTE_FIELDS = ("reason", "label_value")  # phrases generated here, not text from a record


def link(link_state: str, sources: list[str], **fields: Any) -> dict[str, Any]:
    out = {
        k: (safe_note(v) if k in NOTE_FIELDS and isinstance(v, str) else _clean(v)) for k, v in fields.items()
    }
    return {**out, "state": link_state, "sources": sources}


def trace(ctx: Context, prediction_id: str) -> dict[str, Any]:
    out: dict[str, Any] = {"schema_version": TRACE_SCHEMA, "prediction_id": safe_text(prediction_id)}
    m = ONLINE_ID.fullmatch(prediction_id)
    if m is None:
        kind = "batch" if BATCH_ID.fullmatch(prediction_id) else None
        src = ctx.book.table("prediction_events", present=ctx.has("prediction_events"))
        out |= {
            "found": False,
            "links": {
                "prediction": link(
                    "unavailable",
                    [src],
                    reason="batch predictions are traced by their job (batch_jobs), not here"
                    if kind
                    else "not a canonical online prediction id",
                )
            },
        }
        return out
    attempt_id = m.group(1)
    if not ctx.has("prediction_events"):
        out |= {
            "found": False,
            "links": {"prediction": link("unavailable", [ctx.absent("prediction_events")])},
        }
        return out
    ev_row = ctx.snap.conn.execute(
        "SELECT seq, idempotency_key, attempt, status, event_json FROM prediction_events"
        " WHERE prediction_id=?",
        (prediction_id,),
    ).fetchone()
    psrc = ctx.book.rows(
        "prediction_events",
        {"prediction_id": prediction_id},
        rows=0 if ev_row is None else 1,
        seq=None if ev_row is None else (int(ev_row["seq"]), int(ev_row["seq"])),
    )
    if ev_row is None:
        out |= {
            "found": False,
            "links": {"prediction": link("unavailable", [psrc], reason="no such prediction")},
        }
        return out
    ev = json.loads(ev_row["event_json"])
    case, release_id, candidate = ev.get("case"), ev.get("release_id"), ev.get("candidate")
    key, attempt = ev_row["idempotency_key"], int(ev_row["attempt"])
    provenance, reason, routed = _provenance(ctx, key)
    links: dict[str, Any] = {
        "prediction": link(
            "linked",
            [psrc],
            case=case,
            status=ev.get("status"),
            latency_ms=ev.get("latency_ms"),
            event_at=ev.get("event_at"),
            recorded_at=ev.get("recorded_at"),
            release_id=release_id,
            candidate=candidate,
            model=ev.get("model", {}).get("name"),
            model_version=ev.get("model", {}).get("version"),
            route_generation=ev.get("route_generation"),
            attempt=ev_row["attempt"],
            seq=ev_row["seq"],
        )
    }
    links["request"], plan_digest = _request(ctx, key, attempt)
    links["route"] = _route(ctx, attempt_id, key, attempt, case)
    links["release"] = _release(
        ctx, case, release_id, ev.get("event_at"), plan_digest, ev.get("assignment") or {}
    )
    links["candidate"], links["run"], links["data"] = _candidate(ctx, candidate)
    links["input"] = _input(ctx, prediction_id)
    links["feedback"], links["cohort"] = _feedback(ctx, prediction_id, case)
    links["snapshots"] = _snapshots(ctx, prediction_id, case)
    links["review"], incident_ids = _review(ctx, prediction_id)
    links["experiment"] = _experiment(ctx, attempt_id, ev)
    links["incidents"] = _incidents(ctx, case, release_id, candidate, ev.get("event_at"), incident_ids)
    links["export"] = _export(ctx, int(ev_row["seq"]))
    out |= {
        "found": True,
        "provenance": provenance,
        "provenance_reason": reason,
        "simulated_reasons": [reason] if provenance == "simulated" else [],
        # a qualifier, never an exclusion: a live request whose router record was pruned stays live
        "route_record": "present"
        if routed
        else "absent (pruned after the router's 24 h window, dropped, or the worker was called directly)",
        "links": links,
    }
    return out


def _provenance(ctx: Context, key: str) -> tuple[str, str, bool]:
    """(provenance, reason, has a router record) of a request key, by the dashboard's one rule
    (`collect.provenance_tables`)."""
    from .frames import hidden

    got = ctx.q("SELECT provenance, reason, routed FROM key_prov WHERE idempotency_key = ?", hidden(key))
    return (str(got[0][0]), str(got[0][1]), bool(got[0][2])) if got else ("live", "no_router_record", False)


def _attempts(ctx: Context, key: str) -> list[tuple[int, str, float | None, str | None]]:
    """(attempt, status, recorded epoch, error code) of every answered attempt of a key (record 0)."""
    out: list[tuple[int, str, float | None, str | None]] = []
    for r in ctx.snap.conn.execute(
        "SELECT attempt, status, event_json FROM prediction_events WHERE idempotency_key=? AND record_index=0"
        " ORDER BY attempt",
        (key,),
    ):
        try:
            ev = json.loads(r["event_json"])
        except (TypeError, ValueError):
            ev = {}
        raw = ev.get("output")
        output: dict[str, Any] = raw if isinstance(raw, dict) else {}
        error = output.get("error") if r["status"] != "ok" else None
        out.append((int(r["attempt"]), str(r["status"]), epoch(ev.get("recorded_at")), error))
    return out


def _request(ctx: Context, key: str, attempt: int) -> tuple[dict[str, Any], str | None]:
    """The traced attempt's own outcome, and the reservation (whose state is the latest attempt's)."""
    seq = ctx.snap.conn.execute(
        "SELECT min(seq), max(seq) FROM prediction_events WHERE idempotency_key=? AND attempt=?",
        (key, attempt),
    ).fetchone()
    esrc = ctx.book.rows(
        "prediction_events",
        {"attempt": attempt},
        seq=None if seq[0] is None else (int(seq[0]), int(seq[1])),
        note="the traced attempt's events",
    )
    if not ctx.has("prediction_requests"):
        return link("unavailable", [esrc, ctx.absent("prediction_requests")]), None
    r = ctx.snap.conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key=?", (key,)).fetchone()
    mine = [a for a in _attempts(ctx, key) if a[0] == attempt]
    if r is None:
        return link("unavailable", [esrc], reason="the event's reservation is not recorded"), None
    src = ctx.book.rows("prediction_requests", {"attempt_id": r["attempt_id"]}, rows=1)
    latest = int(r["attempt"])
    plan = r["ab_plan_digest"] if "ab_plan_digest" in r.keys() else None  # noqa: SIM118 - a sqlite3.Row
    return (
        link(
            "linked",
            [esrc, src],
            attempt=attempt,
            attempt_status=mine[0][1] if mine else None,
            attempt_error=mine[0][3] if mine else None,
            latest_attempt=latest,
            superseded_by_attempt=latest if latest > attempt else None,
            request_state=r["state"] if latest == attempt else None,
            last_status=r["last_status"] if latest == attempt else None,
            reserved_at=r["reserved_at"],
            completed_at=r["completed_at"] if latest == attempt else None,
            n_records=r["n_records"],
        ),
        plan,
    )


def _route(ctx: Context, attempt_id: str, key: str, attempt: int, case: str | None) -> dict[str, Any]:
    """The router's answers of the traced attempt only. An ok answer names its attempt (the prediction id
    the worker returned); an error answer names none, so it is given to the failed attempt of the same
    key (joined by the key, never shown) that was recorded last before the answer. An answer that fits no
    failed attempt, or two equally, is not attributed (counted, not shown as this attempt's)."""
    if not ctx.has("route_requests"):
        return link("unavailable", [ctx.absent("route_requests")])
    rows = ctx.snap.conn.execute(
        "SELECT seq, epoch, at, generation, release_id, status, error, replayed, latency_ms, prediction_id"
        " FROM route_requests WHERE case_id=?"
        " AND (prediction_id=? OR (prediction_id IS NULL AND idempotency_key=?)) ORDER BY seq",
        (case, attempt_id, key),
    ).fetchall()
    failed = [(a, t) for a, status, t, _e in _attempts(ctx, key) if status != "ok" and t is not None]
    mine, unattributed = [], 0
    for r in rows:
        if r["prediction_id"] == attempt_id:
            mine.append(r)
            continue
        before = [(a, t) for a, t in failed if t <= float(r["epoch"]) + 0.001]
        if not before:
            unattributed += 1
            continue
        latest_t = max(t for _a, t in before)
        owners = [a for a, t in before if t == latest_t]
        if len(owners) != 1:
            unattributed += 1
        elif owners[0] == attempt:
            mine.append(r)
    where = {"case_id": case, "for_prediction_attempt": attempt_id}
    if not mine:
        src = ctx.book.rows(
            "route_requests", where, rows=0, note="matched by the attempt's id or its request key"
        )
        return link(
            "none",
            [src],
            reason="no router answer of this attempt (not routed, or pruned after the router's window)",
            unattributed_answers=unattributed,
        )
    src = ctx.book.rows(
        "route_requests",
        where,
        rows=len(mine),
        seq=(int(mine[0]["seq"]), int(mine[-1]["seq"])),
        note="matched by the attempt's id or its request key",
    )
    return link(
        "linked",
        [src],
        answers=[
            {
                "seq": r["seq"],
                "at": r["at"],
                "status": r["status"],
                "error": r["error"],
                "release_id": r["release_id"],
                "generation": r["generation"],
                "replayed": bool(r["replayed"]),
                "latency_ms": r["latency_ms"],
            }
            for r in mine
        ],
        unattributed_answers=unattributed,
    )


def _operations(ctx: Context, case: str | None, release_id: str | None) -> list[Any]:
    """The release operations that switched the route to this release, each with the route generation it
    set and the time of its `routed` state (oldest first). A deploy routes before it records; a rollback
    records before it routes."""
    if not (ctx.has("release_operations") and ctx.has("release_op_events")):
        return []
    return ctx.snap.conn.execute(
        "SELECT o.op_id, o.kind, o.to_generation, min(e.epoch) AS routed_epoch FROM release_operations o"
        " JOIN release_op_events e ON e.op_id = o.op_id"
        " WHERE o.case_id=? AND o.to_release=? AND e.state = 'routed'"
        " GROUP BY o.op_id, o.kind, o.to_generation ORDER BY routed_epoch",
        (case, release_id),
    ).fetchall()


def _release(
    ctx: Context,
    case: str | None,
    release_id: str | None,
    event_at: str | None,
    plan_digest: str | None,
    assignment: dict[str, Any],
) -> dict[str, Any]:
    """What admitted the release that answered, as it was when the prediction was made (never later):

    1. the online experiment (S09) the request was assigned under, when this release was its treatment arm
       then (the binding and the permit that admitted the treatment);
    2. else the release record put in force by the latest switch to this release by then: the latest
       record recorded by the prediction time, unless a release operation switched the route to this
       release after that record - then the record of that operation's route generation (a deploy
       records just after its switch; an earlier record of the same release id is not the one in force);
    3. else the experiment's control arm binding, if the request was assigned under one;
    4. else `unavailable` (served before any record of this release: a replay on a past clock, a worker
       outside the release controller)."""
    if not ctx.has("events"):
        return link("unavailable", [ctx.absent("events")])
    at = epoch(event_at)
    arm = _experiment_arm(ctx, case, release_id, at, plan_digest, assignment)
    if arm is not None and arm.get("role") == "treatment":
        return arm
    every = [r for r in release_records(ctx) if r["case"] == case and r.get("release_id") == release_id]
    ops = _operations(ctx, case, release_id)
    rec = None
    if at is not None:
        before = [r for r in every if (epoch(r.get("recorded_at")) or float("inf")) <= at]
        last = before[-1] if before else None
        routed = [o for o in ops if float(o["routed_epoch"]) <= at]
        switch = routed[-1] if routed else None
        if switch is not None and (
            last is None or float(switch["routed_epoch"]) > (epoch(last.get("recorded_at")) or 0.0)
        ):
            # the latest switch to this release came after its latest record by then: the switch's own
            # record (written just after a deploy's switch) is the one in force, not an earlier record of
            # the same release id (a redeploy or a rollback back to it)
            rec = next((r for r in every if r.get("route_generation") == switch["to_generation"]), last)
        else:
            rec = last
    if rec is not None:
        op = next((o for o in ops if o["to_generation"] == rec.get("route_generation")), None)
        srcs = [ctx.book.event(rec["seq"], rec["hash"], note="release record (S04/S05) in force")]
        report, rsrc = evaluation_report(ctx, rec.get("evaluation_report"))
        srcs.append(rsrc)
        if op is not None:
            srcs.append(ctx.book.rows("release_operations", {"op_id": op["op_id"]}, rows=1))
        return link(
            "linked",
            srcs,
            kind="release_record",
            release_id=release_id,
            record_seq=rec["seq"],
            record_hash=rec["hash"],
            recorded_at=rec.get("recorded_at"),
            route_generation=rec.get("route_generation"),
            permit_id=rec.get("permit_id"),
            permit_digest=rec.get("permit_digest"),
            previous_release=rec.get("previous_release"),
            evaluation_report=rec.get("evaluation_report"),
            evaluation_verdict=None if report is None else report.get("verdict"),
            evaluation_isolation=None if report is None else report.get("isolation"),
            operation=None if op is None else {"op_id": op["op_id"], "kind": op["kind"]},
        )
    if arm is not None:
        return arm
    src = ctx.book.rows("events", {"entity": "release", "entity_id": case, "kind": "release_recorded"})
    return link(
        "unavailable",
        [src],
        reason="no release record or experiment binding of this release was in force at the prediction time",
        release_id=release_id,
        records_not_in_force=len(every),
    )


def _experiment_arm(
    ctx: Context,
    case: str | None,
    release_id: str | None,
    at: float | None,
    plan_digest: str | None,
    assignment: dict[str, Any],
) -> dict[str, Any] | None:
    """The online experiment (S09) the request was assigned under, when this release served its arm at
    the prediction time: the binding (`ab_online_runs`) of the request's plan (or of the experiment its
    event names), started by then and not yet stopped or ended, and the permit that admitted it."""
    if not (ctx.has("ab_online_runs") and release_id and at is not None):
        return None
    conn = ctx.snap.conn
    if plan_digest:
        bindings = conn.execute("SELECT * FROM ab_online_runs WHERE plan_digest=?", (plan_digest,)).fetchall()
    elif assignment.get("experiment_id"):
        bindings = conn.execute(
            "SELECT * FROM ab_online_runs WHERE case_id=? AND experiment_id=? ORDER BY started_us",
            (case, assignment["experiment_id"]),
        ).fetchall()
    else:
        return None  # no recorded assignment: the request was not served under an experiment
    at_us = int(at * 1_000_000)
    for b in bindings:
        stop = None
        if ctx.has("ab_online_stops"):
            stop = conn.execute(
                "SELECT kind, at_us FROM ab_online_stops WHERE plan_digest=?", (b["plan_digest"],)
            ).fetchone()
        end_us = min(int(b["ends_us"]), int(stop["at_us"])) if stop is not None else int(b["ends_us"])
        if not int(b["started_us"]) <= at_us <= end_us:
            continue
        try:
            arms = json.loads(b["arms_json"])
        except ValueError:
            continue
        mine = [
            x
            for x in (arms if isinstance(arms, list) else [])
            if isinstance(x, dict)
            and x.get("release_id") == release_id
            and (assignment.get("arm") is None or x.get("arm") == assignment.get("arm"))
        ]
        if not mine:
            continue
        treatment = mine[0].get("role") == "treatment"
        srcs = [ctx.book.rows("ab_online_runs", {"plan_digest": b["plan_digest"]}, rows=1)]
        report_digest = None
        if treatment and b["permit_id"] and ctx.has("release_permits"):
            permit = conn.execute(
                "SELECT evaluation_report FROM release_permits WHERE permit_id=?", (b["permit_id"],)
            ).fetchone()
            if permit is not None:
                report_digest = permit["evaluation_report"]
                srcs.append(ctx.book.rows("release_permits", {"permit_id": b["permit_id"]}, rows=1))
        report, rsrc = evaluation_report(ctx, report_digest)
        srcs.append(rsrc)
        return link(
            "linked",
            srcs,
            kind="experiment_arm",
            release_id=release_id,
            plan_digest=b["plan_digest"],
            arm=mine[0].get("arm"),
            role=mine[0].get("role"),
            started_at=b["started_at"],
            stopped=None if stop is None else stop["kind"],
            permit_id=b["permit_id"] if treatment else None,
            permit_digest=b["permit_digest"] if treatment else None,
            evaluation_report=report_digest,
            evaluation_verdict=None if report is None else report.get("verdict"),
            evaluation_isolation=None if report is None else report.get("isolation"),
        )
    return None


def _candidate(ctx: Context, candidate: str | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    doc, csrc = candidate_doc(ctx, candidate)
    if doc is None:
        gone = link("unavailable", [csrc], reason="candidate manifest not readable")
        return gone, link("unavailable", [csrc]), link("unavailable", [csrc])
    run = doc.get("run", {})
    cand = link(
        "linked",
        [csrc],
        candidate=candidate,
        model_id=doc.get("model_id"),
        created_at=doc.get("created_at"),
        source_snapshot=doc.get("source_snapshot"),
        device=doc.get("environment", {}).get("device"),
    )
    run_link = link(
        "linked",
        [csrc],
        job_id=run.get("job_id"),
        trial_key=run.get("trial_key"),
        mlflow_run_id=run.get("mlflow_run_id"),
        mlflow_model_name=run.get("mlflow_model_name"),
        mlflow_model_version=run.get("mlflow_model_version"),
    )
    if ctx.has("jobs") and run.get("job_id"):
        job = ctx.snap.conn.execute("SELECT state FROM jobs WHERE job_id=?", (run.get("job_id"),)).fetchone()
        if job is not None:
            run_link["sources"].append(ctx.book.rows("jobs", {"job_id": run.get("job_id")}, rows=1))
            run_link["job_state"] = safe_text(job["state"])
    data_ok, dsrc = doc_ref(
        ctx, "manifest.data-v1", doc.get("data_manifest"), "data manifest (training data)"
    )
    split_ok, ssrc = doc_ref(ctx, "manifest.data-v1", doc.get("split_manifest"), "split manifest")
    data = link(
        "linked" if data_ok and split_ok else "unavailable",
        [csrc, dsrc, ssrc],
        data_manifest=doc.get("data_manifest"),
        data_manifest_stored=data_ok,
        split_manifest=doc.get("split_manifest"),
        split_manifest_stored=split_ok,
    )
    return cand, run_link, data


def _input(ctx: Context, prediction_id: str) -> dict[str, Any]:
    if not ctx.has("feedback_inputs"):
        return link("unavailable", [ctx.absent("feedback_inputs")])
    r = ctx.snap.conn.execute(
        "SELECT split, split_manifest, bound_by, bound_at FROM feedback_inputs WHERE prediction_id=?",
        (prediction_id,),
    ).fetchone()
    src = ctx.book.rows("feedback_inputs", {"prediction_id": prediction_id}, rows=0 if r is None else 1)
    if r is None:
        return link("none", [src], reason="not bound to a train/dev row (not a replay)")
    return link(
        "linked",
        [src],
        split=r["split"],
        split_manifest=r["split_manifest"],
        bound_by=r["bound_by"],
        bound_at=r["bound_at"],
        simulated=True,
    )


def _feedback(ctx: Context, prediction_id: str, case: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    from mlops_factory.feedback.cohorts import cohorts
    from mlops_factory.feedback.ledger import FeedbackLedger
    from mlops_factory.feedback.rules import CoveragePolicy

    if not ctx.has("feedback_events"):
        gone = link("unavailable", [ctx.absent("feedback_events")])
        return gone, gone
    rows = ctx.snap.conn.execute(
        "SELECT seq, version, source, channel, maturity, unobserved_reason IS NOT NULL AS unobserved"
        " FROM feedback_events WHERE prediction_id=? AND recorded_epoch <= ? ORDER BY version",
        (prediction_id, ctx.as_of.timestamp()),
    ).fetchall()
    src = ctx.book.rows(
        "feedback_events",
        {"prediction_id": prediction_id},
        rows=len(rows),
        seq=None if not rows else (min(int(r["seq"]) for r in rows), max(int(r["seq"]) for r in rows)),
    )
    ledger = FeedbackLedger(ctx.paths, ctx.snap.conn, clock=lambda: ctx.as_of)
    thread = ledger.thread(prediction_id, ctx.as_of)
    status = thread.status if rows else "missing"
    fb = link(
        "linked" if rows else "none",
        [src],
        status="not_arrived" if not rows else status,
        versions=[
            {
                "seq": r["seq"],
                "version": r["version"],
                "source": r["source"],
                "channel": r["channel"],
                "maturity": r["maturity"],
                "unobserved": bool(r["unobserved"]),
            }
            for r in rows
        ],
        label_value="not shown (labels never leave the ledger)",
    )
    cohort = link("unavailable", [src], reason="no label rule or no cohort")
    if case:
        try:
            decision = ledger.coverage_decision(case)
            policy = (
                CoveragePolicy(decision.min_coverage, decision.min_labels)
                if decision is not None
                else ctx.policy or CoveragePolicy(1.0, 1)
            )
            view = cohorts(ledger, case, ctx.as_of, policy)
            for c in view.cohorts:
                if any(mm.prediction.prediction_id == prediction_id for mm in c.members):
                    status_c: str = c.status
                    if (
                        decision is None
                        and ctx.policy is None
                        and status_c in ("mature", "insufficient_coverage")
                    ):
                        status_c = "due_policy_undecided"
                    cohort = link(
                        "linked",
                        [src, ctx.book.rows("feedback_coverage_decisions", {"case_id": case})],
                        start=c.start.isoformat(),
                        end=c.end.isoformat(),
                        due_at=None if c.due_at is None else c.due_at.isoformat(),
                        status=status_c,
                        predictions=c.predictions,
                        labelled=c.labelled,
                    )
                    break
        except Exception as exc:  # noqa: BLE001
            cohort = link("unavailable", [src], reason="cohorts unreadable: " + type(exc).__name__)
    return fb, cohort


def _snapshots(ctx: Context, prediction_id: str, case: str | None) -> dict[str, Any]:
    if not ctx.has("feedback_snapshots"):
        return link("unavailable", [ctx.absent("feedback_snapshots")])
    rows = ctx.snap.conn.execute(
        "SELECT snapshot, file_path, file_digest, as_of FROM feedback_snapshots WHERE case_id=?"
        " ORDER BY created_at",
        (case,),
    ).fetchall()
    tsrc = ctx.book.rows("feedback_snapshots", {"case_id": case}, rows=len(rows))
    found, srcs, problems = [], [tsrc], []
    for r in rows:
        path = ctx.paths.factory / r["file_path"]
        if not path.is_file() or digest_bytes(path.read_bytes()) != r["file_digest"]:
            srcs.append(
                ctx.book.file(
                    ctx.rel(path), r["file_digest"], present=False, note="snapshot file missing or changed"
                )
            )
            problems.append(r["snapshot"])
            continue
        hit = ctx.duck.execute(
            "SELECT count(*) FROM read_parquet(?) WHERE prediction_id = ?", [str(path), prediction_id]
        ).fetchone()[0]
        if hit:
            srcs.append(ctx.book.file(ctx.rel(path), r["file_digest"], note="feedback snapshot (F01)"))
            found.append({"snapshot": r["snapshot"], "as_of": r["as_of"], "file_digest": r["file_digest"]})
    if found:
        return link("linked", srcs, snapshots=found, unreadable=problems)
    return link(
        "unavailable" if problems else "none",
        srcs,
        snapshots=[],
        unreadable=problems,
        reason=None if problems else "in no feedback snapshot",
    )


def _review(ctx: Context, prediction_id: str) -> tuple[dict[str, Any], list[str]]:
    needed = ("review_items", "review_frame", "review_requests", "review_decisions", "review_selections")
    lacking = [t for t in needed if not ctx.has(t)]
    if lacking:
        return link("unavailable", [ctx.absent(t) for t in lacking]), []
    conn = ctx.snap.conn
    frames = conn.execute(
        "SELECT f.request_id, f.outcome, r.kind, r.reason, r.requested_by, r.incident_id FROM review_frame f"
        " JOIN review_requests r ON r.request_id = f.request_id WHERE f.prediction_id=?"
        " ORDER BY r.received_epoch",
        (prediction_id,),
    ).fetchall()
    item = conn.execute(
        "SELECT item_id, created_at FROM review_items WHERE prediction_id=?", (prediction_id,)
    ).fetchone()
    srcs = [ctx.book.rows("review_frame", {"prediction_id": prediction_id}, rows=len(frames))]
    incidents = sorted({f["incident_id"] for f in frames if f["incident_id"]})
    if item is None and not frames:
        return link("none", srcs, reason="no review request considered it"), []
    fields: dict[str, Any] = {
        "requests": [
            {
                "request_id": f["request_id"],
                "kind": f["kind"],
                "outcome": f["outcome"],
                "reason": f["reason"],
                "requested_by": f["requested_by"],
                "incident_id": f["incident_id"],
            }
            for f in frames
        ]
    }
    if item is not None:
        srcs.append(ctx.book.rows("review_items", {"item_id": item["item_id"]}, rows=1))
        decisions = conn.execute(
            "SELECT revision, action, state_after, reviewer_role, decided_at FROM review_decisions"
            " WHERE item_id=? ORDER BY revision",
            (item["item_id"],),
        ).fetchall()
        kinds = [
            r["kind"]
            for r in conn.execute("SELECT kind FROM review_selections WHERE item_id=?", (item["item_id"],))
        ]
        srcs.append(ctx.book.rows("review_decisions", {"item_id": item["item_id"]}, rows=len(decisions)))
        fields |= {
            "item_id": item["item_id"],
            "created_at": item["created_at"],
            "kinds": sorted(kinds),
            "state": decisions[-1]["state_after"] if decisions else "open",
            "decisions": [
                {
                    "revision": d["revision"],
                    "action": d["action"],
                    "state_after": d["state_after"],
                    "reviewer_role": d["reviewer_role"],
                    "decided_at": d["decided_at"],
                }
                for d in decisions
            ],
        }
    return link("linked", srcs, **fields), incidents


def _experiment(ctx: Context, attempt_id: str, ev: dict[str, Any]) -> dict[str, Any]:
    assignment = ev.get("assignment") or {}
    if not ctx.has("ab_predictions"):
        return link(
            "unavailable",
            [ctx.absent("ab_predictions")],
            event_assignment_experiment=assignment.get("experiment_id"),
        )
    conn = ctx.snap.conn
    p = conn.execute(
        "SELECT plan_digest, subject_id, assigned_arm, served_arm, fallback_reason, at FROM ab_predictions"
        " WHERE prediction_id=?",
        (attempt_id,),
    ).fetchone()
    psrc = ctx.book.rows("ab_predictions", {"prediction_id": attempt_id}, rows=0 if p is None else 1)
    if p is None:
        if assignment.get("experiment_id"):
            return link(
                "linked",
                [psrc],
                experiment_id=assignment.get("experiment_id"),
                arm=assignment.get("arm"),
                probability=assignment.get("probability"),
                reason="assigned in the event; no A/B prediction row (the run had ended)",
            )
        return link("none", [psrc], reason="not assigned under an experiment")
    plan = conn.execute(
        "SELECT experiment_id, version, case_id, plan_json FROM ab_plans WHERE plan_digest=?",
        (p["plan_digest"],),
    ).fetchone()
    srcs = [psrc, ctx.book.rows("ab_plans", {"plan_digest": p["plan_digest"]}, rows=1)]
    asg = conn.execute(
        "SELECT arm, probability, assigned_at FROM ab_assignments WHERE plan_digest=? AND subject_id=?",
        (p["plan_digest"], p["subject_id"]),
    ).fetchone()
    srcs.append(
        ctx.book.rows(
            "ab_assignments",
            {"plan_digest": p["plan_digest"], "arm": p["assigned_arm"]},
            note="the subject's first assignment (subject id not shown)",
        )
    )
    exp = conn.execute(
        "SELECT shown, reason FROM ab_exposures WHERE prediction_id=?", (attempt_id,)
    ).fetchone()
    srcs.append(ctx.book.rows("ab_exposures", {"prediction_id": attempt_id}, rows=0 if exp is None else 1))
    outcomes = conn.execute(
        "SELECT count(*) FROM ab_outcomes WHERE plan_digest=? AND subject_id=?",
        (p["plan_digest"], p["subject_id"]),
    ).fetchone()[0]
    srcs.append(
        ctx.book.rows(
            "ab_outcomes",
            {"plan_digest": p["plan_digest"]},
            note="outcomes of the prediction's subject: count only",
        )
    )
    online = None
    if ctx.has("ab_online_runs"):
        online = conn.execute(
            "SELECT permit_id, started_at FROM ab_online_runs WHERE plan_digest=?", (p["plan_digest"],)
        ).fetchone()
    stop = None
    if ctx.has("ab_online_stops"):
        stop = conn.execute(
            "SELECT kind FROM ab_online_stops WHERE plan_digest=?", (p["plan_digest"],)
        ).fetchone()
    evidence = json.loads(plan["plan_json"]).get("evidence") if plan is not None else None
    return link(
        "linked",
        srcs,
        plan_digest=p["plan_digest"],
        experiment_id=None if plan is None else plan["experiment_id"],
        plan_version=None if plan is None else plan["version"],
        evidence=evidence,
        simulated=evidence == "simulated",
        assigned_arm=p["assigned_arm"],
        served_arm=p["served_arm"],
        fallback_reason=p["fallback_reason"],
        assignment_probability=None if asg is None else asg["probability"],
        assigned_at=None if asg is None else asg["assigned_at"],
        event_assignment={"experiment_id": assignment.get("experiment_id"), "arm": assignment.get("arm")},
        exposure="not_recorded" if exp is None else ("shown" if exp["shown"] else "not_shown"),
        exposure_reason=None if exp is None else exp["reason"],
        outcomes=outcomes,
        online_permit=None if online is None else online["permit_id"],
        online_stop=None if stop is None else stop["kind"],
    )


def _incidents(
    ctx: Context,
    case: str | None,
    release_id: str | None,
    candidate: str | None,
    event_at: str | None,
    named: list[str],
) -> dict[str, Any]:
    from mlops_factory.loops.operations import store as ops

    if not ctx.has("events"):
        return link("unavailable", [ctx.absent("events")])
    led = SimpleNamespace(conn=ctx.snap.conn)
    at = epoch(event_at)
    found: list[dict[str, Any]] = []
    srcs: list[str] = []
    seen_named: set[str] = set()
    for lid in ops.loops(led, case):  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        try:
            view = ops.fold(led, lid)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        except Exception as exc:  # noqa: BLE001 - reported, the other loops are still read
            ctx.problems.append(f"ops_loop_unreadable: {lid}: {type(exc).__name__}")
            continue
        lsrc = ctx.book.rows(
            "events",
            {"entity": "ops_loop", "entity_id": lid},
            seq=ctx.seq_range("events", "entity = 'ops_loop' AND entity_id = ?", lid),
            rows=view.events,
        )
        for inc in view.incidents.values():
            why = None
            if inc.key in named:
                why = "named_by_review_request"
                seen_named.add(inc.key)
            elif inc.target in (release_id, candidate) and at is not None:
                for p in view.prior.get(inc.key, []):
                    s, e = epoch(p.start), epoch(p.end)
                    if s is not None and e is not None and s <= at <= e:
                        why = "window_holds_prediction_time"
                        break
            if why is None:
                continue
            srcs.append(lsrc)
            found.append(
                {
                    "loop": lid,
                    "incident": inc.key,
                    "signal": inc.signal,
                    "family": inc.family,
                    "target": inc.target,
                    "open": inc.open,
                    "action": inc.action,
                    "simulated": view.simulated,
                    "link": why,
                }
            )
    for key in named:
        if key not in seen_named:
            found.append(
                {
                    "incident": key,
                    "link": "named_by_review_request",
                    "loop": None,
                    "state": "no operations-loop event holds it",
                }
            )
    if not srcs:
        srcs.append(
            ctx.book.rows("events", {"entity": "ops_loop", "case": case}, note="incidents of this case")
        )
    return link("linked" if found else "none", sorted(set(srcs)), incidents=found)


def _export(ctx: Context, seq: int) -> dict[str, Any]:
    directory = ctx.paths.events / "predictions"
    dsrc = ctx.book.file(ctx.rel(directory), None, present=directory.is_dir(), kind="directory")
    if directory.is_dir():
        for p in sorted(directory.iterdir()):
            m = _EXPORT.fullmatch(p.name)
            if m and int(m.group(1)) < seq <= int(m.group(2)):
                return link(
                    "linked",
                    [ctx.book.file(ctx.rel(p), None, note="prediction event export (JSONL)")],
                    file=ctx.rel(p),
                )
    return link("none", [dsrc], reason="not exported yet")


__all__ = ["iso", "trace"]
