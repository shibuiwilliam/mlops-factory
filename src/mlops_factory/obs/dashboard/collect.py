"""Aggregation of the ledger copy, the exports and the stored documents into dashboard rows (O01).

`build(paths)` takes a read-only snapshot of the control ledger (`snapshot.take`), loads the needed
columns into an in-memory DuckDB (`frames.load`) and computes each section. The owning tasks' own
read functions are reused on the snapshot (never on the live database): F01's cohorts and quality
(`feedback.cohorts`), F02's audit estimate (`labeling.estimates`), L02's loop fold
(`loops.operations.store.fold`). Their connections are the in-memory copy, which is `query_only`.

Rules (docs/dev/adr/0057-observability-dashboard.md):

- a value is a number only when it was measured; otherwise its state says why (`model.STATES`);
- operational errors (5xx, inference errors, timeouts, rejections) and model quality (labels, mature
  quality, drift) are separate sections and are never combined;
- rows are split by provenance, decided per request (idempotency key; `key_prov`) from positive
  markers only: `simulated` (a replay project; an input bound to a train/dev row; F01's replay key
  `rp-<case>-<tag>` when the key has no router record - the replay driver never goes through the
  router - also when the replayed attempt failed before it could be bound; a simulated A/B plan).
  Every other request is `live`. Whether a live request still has a router record is a qualifier
  (`attempts_without_router_record`, the trace's `route_record`), never an exclusion: the router prunes
  its records after 24 h, drops them under contention, and a worker can be called directly. Labels
  add replay-disclosed labels; a cohort holding both is `mixed` and is kept out of every quality;
  simulated drift reports are simulated;
- percentiles are nearest-rank (`quantile_disc`): the value at rank ceil(q*n), always one of the
  observations; `n` is shown, and p95 with n < 20 is the maximum (noted);
- quality is computed on mature cohorts only, one candidate at a time, never averaged across models.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from mlops_factory.canonical import digest_bytes
from mlops_factory.paths import FactoryPaths

from . import frames
from .model import (
    Dashboard,
    Provenance,
    Row,
    Source,
    SourceBook,
    Value,
    measured,
    missing,
    row,
)
from .snapshot import LedgerSnapshot, take

P95_MIN_N = 20  # below it the nearest-rank p95 is the maximum observation
REPLAY_PROJECT_FILE = "replay-project.json"  # O03's marker of a disposable replay copy
NATIVE_SCOPE = (
    "native: 同一OSユーザーで動くため、ディレクトリ分割・hash・hook・readonly属性は論理分離に留まる。"
    "悪意ある同一ユーザーからの秘匿・改ざん防止は保証しない（docs/design/10-security.md）。"
    "台帳のappend-onlyとhash chainはアプリケーション上の性質であり、外部WORMではない。"
)


@dataclass
class Context:
    paths: FactoryPaths
    snap: LedgerSnapshot
    duck: Any  # duckdb.DuckDBPyConnection
    book: SourceBook
    as_of: datetime
    replay_project: bool
    policy: Any = None  # feedback.rules.CoveragePolicy given by the caller (not a recorded decision)
    missing_tables: set[str] = field(default_factory=set)
    problems: list[str] = field(default_factory=list)
    bound: set[str] = field(default_factory=set)  # prediction ids bound to a train/dev row (replayed)
    nonlive: dict[str, str] = field(default_factory=dict)  # online prediction id -> simulated

    def provenance_of(self, prediction_id: str) -> str:
        """The provenance of a recorded prediction's request. A batch prediction has no replay marker of
        its own: simulated only in a replay project."""
        if not prediction_id.startswith("pa-"):
            return "simulated" if self.replay_project else "live"
        return self.nonlive.get(prediction_id, "live")

    def rel(self, path: Path) -> str:
        try:
            return path.relative_to(self.paths.root).as_posix()
        except ValueError:
            return path.name

    def q(self, sql: str, *args: Any) -> list[tuple[Any, ...]]:
        return [tuple(r) for r in self.duck.execute(sql, list(args)).fetchall()]

    def has(self, table: str) -> bool:
        return table in self.snap.tables

    def absent(self, table: str) -> str:
        if self.snap.problem:  # the ledger itself could not be read (missing, busy, unreadable)
            return self.book.table(table, present=False, note=f"ledger not read: {self.snap.problem}")
        return self.book.table(table, present=False, note="table missing in this ledger (older ledger)")

    def seq_range(self, table: str, where: str = "TRUE", *args: Any) -> tuple[int, int] | None:
        # `table` and `where` are this package's own constants; values are bound parameters
        lo, hi = self.q(f'SELECT min(seq), max(seq) FROM "{table}" WHERE {where}', *args)[0]  # noqa: S608
        return None if lo is None else (int(lo), int(hi))


def iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, UTC).isoformat().replace("+00:00", "Z")


def count_value(
    metric: str, n: int, srcs: Sequence[str], *, of: int | None = None, note: str | None = None
) -> Value:
    """A count over `of` observations: measured (also 0) when there were observations, else not measured."""
    if of is not None and of == 0:
        return missing(metric, "not_measured", "count", srcs, n=0, note=note or "no observations")
    return measured(metric, int(n), "count", srcs, n=of, note=note)


def ratio_value(metric: str, num: int, den: int, srcs: Sequence[str], *, note: str | None = None) -> Value:
    if den <= 0:
        return missing(metric, "not_measured", "ratio", srcs, n=0, note=note or "no observations")
    return measured(metric, num / den, "ratio", srcs, n=den, note=note)


def pct_values(
    prefix: str, p50: float | None, p95: float | None, n: int, srcs: Sequence[str], unit: str = "ms"
) -> list[Value]:
    if n <= 0 or p50 is None or p95 is None:
        return [
            missing(f"{prefix}_p50", "not_measured", unit, srcs, n=0, note="no observations"),
            missing(f"{prefix}_p95", "not_measured", unit, srcs, n=0, note="no observations"),
        ]
    note95 = f"n={n} < {P95_MIN_N}: nearest-rank p95 is the maximum" if n < P95_MIN_N else None
    return [
        measured(f"{prefix}_p50", float(p50), unit, srcs, n=n, note="nearest-rank"),
        measured(f"{prefix}_p95", float(p95), unit, srcs, n=n, note=note95 or "nearest-rank"),
    ]


# ----------------------------------------------------------------------------- serving


def provenance_tables(ctx: Context) -> None:
    """`key_prov`: the provenance of every request key; `attempts`: one row per answered attempt (record
    0 of its events) with that provenance. See the module docstring."""
    ctx.duck.execute(
        "CREATE OR REPLACE TABLE bound AS SELECT * FROM (VALUES (NULL::VARCHAR)) t(prediction_id) LIMIT 0"
    )
    if ctx.bound:
        ctx.duck.executemany("INSERT INTO bound VALUES (?)", [[p] for p in sorted(ctx.bound)])
    ctx.duck.execute(
        """
        CREATE OR REPLACE TABLE key_prov AS
        WITH keys AS (
            SELECT idempotency_key, max(replay_key) AS replay_key FROM (
                SELECT idempotency_key, replay_key FROM pred_events
                UNION ALL SELECT idempotency_key, replay_key FROM prediction_requests
            ) GROUP BY idempotency_key
        ),
        bound_keys AS (
            SELECT DISTINCT e.idempotency_key FROM pred_events e
            JOIN bound b ON b.prediction_id = e.prediction_id
        ),
        sim_plan_keys AS (
            SELECT DISTINCT r.idempotency_key FROM prediction_requests r
            JOIN ab_plans p ON p.plan_digest = r.ab_plan_digest WHERE p.evidence = 'simulated'
        ),
        routed AS (SELECT DISTINCT idempotency_key FROM route_requests),
        why AS (
        SELECT k.idempotency_key,
          k.idempotency_key IN (SELECT idempotency_key FROM routed) AS routed,
          CASE WHEN ? THEN 'replay_project'
               WHEN k.idempotency_key IN (SELECT idempotency_key FROM bound_keys) THEN 'replayed_input'
               -- F01's replay key, only off the router: the replay driver never goes through it
               WHEN k.replay_key = 1 AND k.idempotency_key NOT IN (SELECT idempotency_key FROM routed)
                 THEN 'replay_key'
               WHEN k.idempotency_key IN (SELECT idempotency_key FROM sim_plan_keys)
                 THEN 'simulated_experiment'
               WHEN k.idempotency_key IN (SELECT idempotency_key FROM routed) THEN 'routed'
               ELSE 'no_router_record' END AS reason
        FROM keys k
        )
        SELECT idempotency_key, reason, routed,
          CASE WHEN reason IN ('routed', 'no_router_record') THEN 'live' ELSE 'simulated' END AS provenance
        FROM why
        """,
        [ctx.replay_project],
    )
    ctx.duck.execute(
        "CREATE OR REPLACE TABLE attempts AS SELECT e.*, k.provenance, k.routed FROM pred_events e"
        " JOIN key_prov k ON k.idempotency_key = e.idempotency_key WHERE e.record_index = 0"
    )
    ctx.nonlive = dict(
        ctx.q(
            "SELECT e.prediction_id, k.provenance FROM pred_events e"
            " JOIN key_prov k ON k.idempotency_key = e.idempotency_key WHERE k.provenance <> 'live'"
        )
    )


def serving(ctx: Context) -> list[Row]:
    out: list[Row] = []
    if not ctx.has("prediction_events"):
        src = ctx.absent("prediction_events")
        out.append(
            row("errors", [missing("attempts", "unavailable", "count", [src])], case=None, release_id=None)
        )
        out.append(
            row(
                "latency",
                [missing("inference_latency_p50", "unavailable", "ms", [src])],
                case=None,
                release_id=None,
            )
        )
        return out
    groups = ctx.q(
        """
        SELECT case_id, release_id, candidate, provenance,
          count(*) AS attempts,
          count(*) FILTER (WHERE status = 'ok') AS ok,
          count(*) FILTER (WHERE status = 'error' AND coalesce(error, '') <> 'timeout') AS errors,
          count(*) FILTER (WHERE status = 'error' AND error = 'timeout') AS timeouts,
          count(*) FILTER (WHERE status = 'rejected') AS rejected,
          quantile_disc(latency_ms, 0.5) FILTER (WHERE status = 'ok') AS p50,
          quantile_disc(latency_ms, 0.95) FILTER (WHERE status = 'ok') AS p95,
          count(latency_ms) FILTER (WHERE status = 'ok') AS n_lat,
          min(seq), max(seq), count(*) FILTER (WHERE NOT routed) AS unrouted
        FROM attempts GROUP BY ALL ORDER BY case_id, release_id, provenance
        """
    )
    for (
        case,
        release,
        candidate,
        prov,
        attempts,
        _ok,
        errors,
        timeouts,
        rejected,
        p50,
        p95,
        n_lat,
        lo,
        hi,
        unrouted,
    ) in groups:
        src = ctx.book.rows(
            "prediction_events",
            {"case": case, "release_id": release, "record_index": 0, "provenance": prov},
            seq=(int(lo), int(hi)),
            rows=int(attempts),
            note="answered attempts (one event per record; record 0 counts the attempt)",
        )
        out.append(
            row(
                "errors",
                [
                    count_value("attempts", attempts, [src]),
                    count_value("inference_errors", errors, [src], of=attempts),
                    count_value(
                        "timeouts", timeouts, [src], of=attempts, note="worker 504 (inference timeout)"
                    ),
                    count_value("rejected", rejected, [src], of=attempts, note="4xx: input refused"),
                    ratio_value(
                        "error_rate", errors + timeouts, attempts, [src], note="(errors+timeouts)/attempts"
                    ),
                    *(
                        [
                            count_value(
                                "attempts_without_router_record",
                                unrouted,
                                [src, ctx.book.rows("route_requests", note="joined by the request key")],
                                of=attempts,
                                note="still live: the router record was pruned (24 h), dropped, or the"
                                " worker was called directly",
                            )
                        ]
                        if prov == "live"
                        else []
                    ),
                ],
                provenance=prov,
                case=case,
                release_id=release,
                candidate=candidate,
                layer="worker",
            )
        )
        out.append(
            row(
                "latency",
                pct_values("inference_latency", p50, p95, int(n_lat), [src]),
                provenance=prov,
                case=case,
                release_id=release,
                candidate=candidate,
                layer="worker",
            )
        )
    out += _router(ctx)
    out += _requests(ctx)
    return out


def _router(ctx: Context) -> list[Row]:
    if not ctx.has("route_requests"):
        return [
            row(
                "errors",
                [missing("router_requests", "unavailable", "count", [ctx.absent("route_requests")])],
                case=None,
                release_id=None,
                layer="router",
            )
        ]
    out: list[Row] = []
    for case, release, prov, n, s5xx, s504, s4xx, p50, p95, lo, hi in ctx.q(
        """
        SELECT r.case_id, r.release_id,
          coalesce(k.provenance, CASE WHEN ? THEN 'simulated' ELSE 'live' END) AS provenance, count(*),
          count(*) FILTER (WHERE r.status >= 500), count(*) FILTER (WHERE r.status = 504),
          count(*) FILTER (WHERE r.status >= 400 AND r.status < 500),
          quantile_disc(r.latency_ms, 0.5), quantile_disc(r.latency_ms, 0.95), min(r.seq), max(r.seq)
        FROM route_requests r LEFT JOIN key_prov k ON k.idempotency_key = r.idempotency_key
        GROUP BY ALL ORDER BY 1, 2, 3
        """,
        ctx.replay_project,
    ):
        src = ctx.book.rows(
            "route_requests",
            {"case_id": case, "release_id": release, "provenance": prov},
            seq=(int(lo), int(hi)),
            rows=int(n),
            note="router records (pruned after the router's recovery window); provenance by request key",
        )
        out.append(
            row(
                "errors",
                [
                    count_value("router_requests", n, [src]),
                    count_value("http_5xx", s5xx, [src], of=n),
                    count_value("http_504", s504, [src], of=n, note="router or upstream timeout"),
                    count_value("http_4xx", s4xx, [src], of=n),
                    ratio_value("http_5xx_rate", s5xx, n, [src]),
                ],
                provenance=prov,
                case=case,
                release_id=release,
                layer="router",
            )
        )
        out.append(
            row(
                "latency",
                pct_values("router_latency", p50, p95, int(n), [src]),
                provenance=prov,
                case=case,
                release_id=release,
                layer="router",
            )
        )
    return out


def _requests(ctx: Context) -> list[Row]:
    """Reservations (one per request key) by case and provenance: in flight and expired."""
    if not ctx.has("prediction_requests"):
        return []
    out: list[Row] = []
    for case, prov, total, reserved, expired in ctx.q(
        "SELECT r.case_id, k.provenance, count(*), count(*) FILTER (WHERE r.state = 'reserved'),"
        " count(*) FILTER (WHERE r.state = 'expired') FROM prediction_requests r"
        " JOIN key_prov k ON k.idempotency_key = r.idempotency_key GROUP BY ALL ORDER BY 1, 2"
    ):
        src = ctx.book.rows(
            "prediction_requests",
            {"case_id": case, "provenance": prov},
            rows=int(total),
            note="provenance per request key (see the provenance rule)",
        )
        out.append(
            row(
                "records",
                [
                    count_value("reservations", total, [src]),
                    count_value("in_flight", reserved, [src], of=total),
                    count_value("expired", expired, [src], of=total),
                ],
                provenance=prov,
                case=case,
            )
        )
    return out


def exports(ctx: Context) -> list[Row]:
    """The JSONL export of prediction events: high-water mark, lag, and the files (read with DuckDB)."""
    directory = ctx.paths.events / "predictions"
    dsrc = ctx.book.file(ctx.rel(directory), None, present=directory.is_dir(), kind="directory")
    if not ctx.has("prediction_events"):
        return [
            row(
                "records",
                [missing("events_recorded", "unavailable", "count", [ctx.absent("prediction_events")])],
            )
        ]
    total, hi = ctx.q("SELECT count(*), max(seq) FROM pred_events")[0]
    esrc = ctx.book.rows("prediction_events", seq=None if hi is None else (1, int(hi)), rows=int(total))
    values = [count_value("events_recorded", total, [esrc])]
    if not ctx.has("prediction_exports"):
        values.append(missing("export_high_water", "unavailable", "seq", [ctx.absent("prediction_exports")]))
        return [row("records", values)]
    hwm_rows = ctx.q("SELECT last_seq FROM prediction_exports WHERE name = 'predictions.jsonl'")
    hsrc = ctx.book.rows("prediction_exports", {"name": "predictions.jsonl"}, rows=len(hwm_rows))
    files = sorted(directory.glob("[0-9]*-[0-9]*.jsonl")) if directory.is_dir() else []
    if not hwm_rows:
        values.append(
            missing("export_high_water", "not_measured", "seq", [hsrc, dsrc], note="never exported")
        )
        values.append(
            count_value("events_not_exported", total, [esrc, hsrc])
            if total
            else missing("events_not_exported", "not_measured", "count", [esrc], note="no events")
        )
        return [row("records", values)]
    hwm = int(hwm_rows[0][0])
    values.append(measured("export_high_water", hwm, "seq", [hsrc]))
    not_exported = ctx.q("SELECT count(*) FROM pred_events WHERE seq > ?", hwm)[0][0]
    values.append(count_value("events_not_exported", not_exported, [esrc, hsrc], of=total))
    if files:
        fsrcs = [ctx.book.file(ctx.rel(f), None, note="prediction event export (JSONL)") for f in files[:50]]
        try:
            lines = ctx.q(
                "SELECT count(*) FROM read_json(?, format='newline_delimited',"
                " columns={'prediction_id': 'VARCHAR'})",
                [str(f) for f in files],
            )[0][0]
            in_range = ctx.q("SELECT count(*) FROM pred_events WHERE seq <= ?", hwm)[0][0]
            values.append(count_value("events_in_export_files", lines, fsrcs or [dsrc]))
            if lines != in_range:
                ctx.problems.append(
                    f"export_mismatch: {lines} exported lines, {in_range} events up to the high-water mark"
                )
        except Exception as exc:  # noqa: BLE001 - a broken export file is a finding, not a crash
            values.append(
                missing(
                    "events_in_export_files", "unavailable", "count", fsrcs or [dsrc], note=type(exc).__name__
                )
            )
    else:
        values.append(
            missing("events_in_export_files", "unavailable", "count", [dsrc], note="no export file found")
        )
    return [row("records", values)]


# ----------------------------------------------------------------------------- releases


def release_records(ctx: Context) -> list[dict[str, Any]]:
    """Every release record (S04/S05) with its ledger event seq and hash."""
    if not ctx.has("events"):
        return []
    out = []
    for r in ctx.snap.conn.execute(
        "SELECT seq, hash, entity_id, detail_json FROM events"
        " WHERE entity='release' AND kind='release_recorded' ORDER BY seq"
    ):
        try:
            d = json.loads(r["detail_json"])
        except (TypeError, ValueError):
            continue
        if not isinstance(d, dict):  # an unreadable record is skipped, never guessed
            continue
        out.append({"seq": int(r["seq"]), "hash": r["hash"], "case": r["entity_id"], **d})
    return out


def evaluation_report(ctx: Context, digest: str | None) -> tuple[dict[str, Any] | None, str]:
    """(verdict and isolation of a stored evaluation report, its source id)."""
    if not digest:
        return None, ctx.book.table(
            "release_record.evaluation_report", present=False, note="the record names none"
        )
    path = ctx.paths.reports / "evaluation" / "reports" / f"{digest.removeprefix('sha256:')}.json"
    if not path.is_file():
        return None, ctx.book.file(ctx.rel(path), digest, present=False, note="evaluation report not stored")
    data = path.read_bytes()
    if digest_bytes(data) != digest:
        return None, ctx.book.file(
            ctx.rel(path), digest, present=False, note="content does not match its digest"
        )
    sid = ctx.book.file(ctx.rel(path), digest, note="evaluation report (G02)")
    try:
        doc = json.loads(data)
    except ValueError:
        return None, sid
    return {"verdict": doc.get("verdict"), "isolation": doc.get("isolation")}, sid


def candidate_doc(ctx: Context, digest: str | None) -> tuple[dict[str, Any] | None, str]:
    """The frozen candidate manifest (R02) from the lineage store, verified by its digest."""
    if not digest:
        return None, ctx.book.table("candidate", present=False, note="no candidate named")
    path = ctx.paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"
    if not path.is_file():
        return None, ctx.book.file(
            ctx.rel(path), digest, present=False, kind="document", note="candidate not in the lineage store"
        )
    data = path.read_bytes()
    if digest_bytes(data) != digest:
        return None, ctx.book.file(
            ctx.rel(path), digest, present=False, kind="document", note="content does not match its digest"
        )
    try:
        doc = json.loads(data)
    except ValueError:
        return None, ctx.book.file(ctx.rel(path), digest, present=False, kind="document", note="unreadable")
    return doc, ctx.book.file(ctx.rel(path), digest, kind="document", note="candidate manifest (R02)")


def doc_ref(ctx: Context, kind_dir: str, digest: str | None, note: str) -> tuple[bool, str]:
    if not digest:
        return False, ctx.book.table(kind_dir, present=False, note="no digest named")
    path = ctx.paths.lineage / "docs" / kind_dir / f"{digest.removeprefix('sha256:')}.json"
    ok = path.is_file() and digest_bytes(path.read_bytes()) == digest
    return ok, ctx.book.file(ctx.rel(path), digest, present=ok, kind="document", note=note)


def releases(ctx: Context) -> list[Row]:
    if not ctx.has("events"):
        return [
            row(
                "releases", [missing("route_generation", "unavailable", "generation", [ctx.absent("events")])]
            )
        ]
    recs = release_records(ctx)
    newest: dict[str, int] = {}
    for r in recs:
        newest[r["case"]] = r["seq"]
    out: list[Row] = []
    for r in recs:
        esrc = ctx.book.event(r["seq"], r["hash"], note="release record (S04/S05)")
        report, rsrc = evaluation_report(ctx, r.get("evaluation_report"))
        cand, csrc = candidate_doc(ctx, r.get("candidate"))
        gen = r.get("route_generation")
        values = [
            measured("route_generation", int(gen), "generation", [esrc])
            if isinstance(gen, int) and not isinstance(gen, bool)
            else missing(
                "route_generation", "unavailable", "generation", [esrc], note="the record names none"
            )
        ]
        if report is None:
            values.append(missing("evaluation_verdict", "unavailable", "verdict", [rsrc]))
            values.append(missing("evaluation_isolation", "unavailable", "isolation", [rsrc]))
        else:
            for metric, field_ in (("evaluation_verdict", "verdict"), ("evaluation_isolation", "isolation")):
                got = report.get(field_)
                values.append(
                    measured(
                        metric,
                        got,
                        field_,
                        [rsrc],
                        note="native_logical: logical separation only (same OS user)"
                        if got == "native_logical"
                        else None,
                    )
                    if isinstance(got, str) and got
                    else missing(metric, "unavailable", field_, [rsrc], note=f"the report names no {field_}")
                )
        model_id = cand.get("model_id") if isinstance(cand, dict) else None
        values.append(
            measured("candidate_model", model_id, "model_id", [csrc])
            if isinstance(model_id, str) and model_id
            else missing("candidate_model", "unavailable", "model_id", [csrc])
        )
        out.append(
            row(
                "releases",
                values,
                provenance="simulated" if ctx.replay_project else "live",
                case=r["case"],
                release_id=r.get("release_id"),
                candidate=r.get("candidate"),
                permit_id=r.get("permit_id"),
                current="yes" if newest.get(r["case"]) == r["seq"] else "no",
                recorded_at=r.get("recorded_at"),
            )
        )
    if not recs:
        src = ctx.book.rows("events", {"entity": "release", "kind": "release_recorded"}, rows=0)
        out.append(
            row(
                "releases",
                [
                    missing(
                        "route_generation", "not_measured", "generation", [src], note="no release recorded"
                    )
                ],
            )
        )
    return out


# ----------------------------------------------------------------------------- labels and quality


def _feedback_ledger(ctx: Context) -> Any:
    from mlops_factory.feedback.ledger import FeedbackLedger

    return FeedbackLedger(ctx.paths, ctx.snap.conn, clock=lambda: ctx.as_of)


def _cases(ctx: Context) -> list[str]:
    found = {c for (c,) in ctx.q("SELECT DISTINCT case_id FROM pred_events WHERE case_id IS NOT NULL")}
    found |= {c for (c,) in ctx.q("SELECT DISTINCT case_id FROM feedback_events WHERE case_id IS NOT NULL")}
    return sorted(found)


def _member_provenance(ctx: Context, member: Any) -> str:
    """A cohort member's provenance: its request's, and simulated when its label was replay-disclosed."""
    head = member.head
    if head is not None and (head.channel == "replay" or head.source == "synthetic_truth"):
        return "simulated"
    return ctx.provenance_of(member.prediction.prediction_id)


def _cohort_provenance(ctx: Context, cohort: Any) -> str:
    found = {_member_provenance(ctx, m) for m in cohort.members}
    return found.pop() if len(found) == 1 else "mixed"


def labels_and_quality(ctx: Context) -> list[Row]:
    from mlops_factory.feedback.cohorts import CohortView, cohorts, quality
    from mlops_factory.feedback.rules import CoveragePolicy, RuleUnavailable

    needed = ("feedback_events", "prediction_events", "feedback_coverage_decisions")
    lacking = [t for t in needed if not ctx.has(t)]
    cases = _cases(ctx)
    out: list[Row] = []
    if lacking:
        srcs = [ctx.absent(t) for t in lacking]
        for case in cases or [None]:  # type: ignore[list-item]
            out.append(row("labels", [missing("labelled", "unavailable", "count", srcs)], case=case))
            out.append(row("quality", [missing("quality", "unavailable", "metric", srcs)], case=case))
        return out
    ledger = _feedback_ledger(ctx)
    for case in cases:
        contract = ctx.paths.root / "contracts" / "cases" / case / "evaluation.yaml"
        csrc = ctx.book.file(
            ctx.rel(contract),
            digest_bytes(contract.read_bytes()) if contract.is_file() else None,
            present=contract.is_file(),
            note="evaluation contract (primary metric)",
        )
        fsrc = ctx.book.rows(
            "feedback_events",
            {"case_id": case},
            seq=ctx.seq_range("feedback_events", "case_id = ?", case),
            rows=ctx.q("SELECT count(*) FROM feedback_events WHERE case_id = ?", case)[0][0],
        )
        psrc = ctx.book.rows(
            "prediction_events",
            {"case": case, "status": "ok"},
            seq=ctx.seq_range("pred_events", "case_id = ? AND status = 'ok'", case),
            rows=ctx.q("SELECT count(*) FROM pred_events WHERE case_id = ? AND status = 'ok'", case)[0][0],
        )
        dsrc = ctx.book.rows("feedback_coverage_decisions", {"case_id": case})
        try:
            ledger.rule(case)
        except RuleUnavailable as exc:
            note = "no label rule: " + str(exc)[:120]
            out.append(
                row("labels", [missing("labelled", "unknown", "count", [fsrc, csrc], note=note)], case=case)
            )
            out.append(
                row("quality", [missing("quality", "unknown", "metric", [fsrc, csrc], note=note)], case=case)
            )
            continue
        decision = ledger.coverage_decision(case)
        if decision is not None:
            policy, basis = CoveragePolicy(decision.min_coverage, decision.min_labels), "recorded_decision"
        elif ctx.policy is not None:
            policy, basis = ctx.policy, "caller_value_not_a_decision"
        else:
            policy, basis = CoveragePolicy(1.0, 1), "undecided"
        try:
            view = cohorts(ledger, case, ctx.as_of, policy)
        except Exception as exc:  # noqa: BLE001 - a source the cohort view cannot read is unavailable
            note = "cohorts unreadable: " + type(exc).__name__
            out.append(
                row(
                    "labels",
                    [missing("labelled", "unavailable", "count", [fsrc, psrc], note=note)],
                    case=case,
                )
            )
            out.append(
                row(
                    "quality",
                    [missing("quality", "unavailable", "metric", [fsrc, psrc], note=note)],
                    case=case,
                )
            )
            continue
        metric = _metric_name(ctx, case)
        groups: dict[tuple[str | None, str | None, str], list[Any]] = {}
        for c in view.cohorts:
            groups.setdefault((c.release_id, c.candidate, _cohort_provenance(ctx, c)), []).append(c)
        srcs = [psrc, fsrc, dsrc]
        for (release, candidate, prov), cs in sorted(
            groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])
        ):
            out.append(_labels_row(case, release, candidate, prov, cs, basis, view, srcs))
        by_candidate: dict[tuple[str | None, str], list[Any]] = {}
        for (_release, candidate, prov), cs in groups.items():
            by_candidate.setdefault((candidate, prov), []).extend(cs)
        for (candidate, prov), cs in sorted(by_candidate.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
            if prov == "mixed":
                out.append(
                    row(
                        "quality",
                        [
                            missing(
                                metric,
                                "unavailable",
                                "metric",
                                [*srcs, csrc],
                                note="cohorts mix live and simulated predictions: not measured as either",
                            )
                        ],
                        provenance="mixed",
                        case=case,
                        candidate=candidate,
                        metric=metric,
                    )
                )
                continue
            sub = CohortView(
                case, view.as_of, view.rule, view.rule_problem, policy, tuple(cs), view.policy_provenance
            )
            out.append(
                _quality_row(ctx, case, candidate, prov, sub, ledger, basis, metric, [*srcs, csrc], quality)
            )
        if not view.cohorts:
            out.append(
                row(
                    "labels",
                    [missing("predictions", "not_measured", "count", srcs, note="no ok prediction")],
                    case=case,
                )
            )
            out.append(
                row(
                    "quality",
                    [missing(metric, "not_measured", "metric", [*srcs, csrc], note="no ok prediction")],
                    case=case,
                    metric=metric,
                )
            )
    return out


def _metric_name(ctx: Context, case: str) -> str:
    from mlops_factory.feedback.cohorts import primary_metric

    try:
        return primary_metric(_feedback_ledger(ctx), case)
    except Exception:  # noqa: BLE001 - an unreadable contract: the metric is unknown
        return "primary_metric"


def _labels_row(
    case: str,
    release: str | None,
    candidate: str | None,
    prov: str,
    cs: list[Any],
    basis: str,
    view: Any,
    srcs: list[str],
) -> Row:
    predictions = sum(c.predictions for c in cs)
    labelled = sum(c.labelled for c in cs)
    missing_n = sum(c.count("missing") for c in cs)
    due = [c for c in cs if c.status in ("mature", "insufficient_coverage")]
    immature = [c for c in cs if c.status == "immature"]
    values: list[Value] = [count_value("predictions", predictions, srcs)]
    if labelled == 0 and missing_n > 0:
        values.append(
            missing("labelled", "not_arrived", "count", srcs, n=predictions, note="no label has arrived")
        )
    else:
        values.append(count_value("labelled", labelled, srcs, of=predictions))
    values.append(count_value("labels_not_arrived", missing_n, srcs, of=predictions))
    values.append(
        count_value("labels_unobserved", sum(c.count("unobserved") for c in cs), srcs, of=predictions)
    )
    if due:
        due_n = sum(c.predictions for c in due)
        due_labelled = sum(c.labelled for c in due)
        if due_labelled == 0 and sum(c.count("missing") for c in due) > 0:
            values.append(
                missing(
                    "coverage_due",
                    "not_arrived",
                    "ratio",
                    srcs,
                    n=due_n,
                    note="due, but no label has arrived",
                )
            )
        else:
            values.append(ratio_value("coverage_due", due_labelled, due_n, srcs, note="due cohorts only"))
    elif immature:
        values.append(
            missing(
                "coverage_due",
                "immature",
                "ratio",
                srcs,
                n=sum(c.predictions for c in immature),
                note="no cohort is due yet (label delay)",
            )
        )
    else:
        values.append(missing("coverage_due", "unknown", "ratio", srcs, note="cohort status unknown"))
    if basis == "undecided":
        values.append(
            missing(
                "mature_cohorts",
                "unknown",
                "count",
                srcs,
                note="no recorded coverage decision: maturity is not decided",
            )
        )
    else:
        values.append(
            count_value("mature_cohorts", sum(1 for c in cs if c.status == "mature"), srcs, of=len(cs))
        )
        values.append(
            count_value(
                "insufficient_cohorts",
                sum(1 for c in cs if c.status == "insufficient_coverage"),
                srcs,
                of=len(cs),
            )
        )
    values.append(count_value("immature_cohorts", len(immature), srcs, of=len(cs)))
    return row(
        "labels",
        values,
        provenance=prov,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        case=case,
        release_id=release,
        candidate=candidate,
        coverage_policy=basis,
        watermark=None if view.watermark is None else view.watermark.isoformat(),
    )


def _quality_row(
    ctx: Context,
    case: str,
    candidate: str | None,
    prov: str,
    sub: Any,
    ledger: Any,
    basis: str,
    metric: str,
    srcs: list[str],
    quality: Callable[..., Any],
) -> Row:
    labels = {"case": case, "candidate": candidate, "metric": metric, "coverage_policy": basis}
    if basis == "undecided":
        v = missing(
            metric, "unknown", "metric", srcs, note="no recorded coverage decision: no cohort is mature"
        )
        return row("quality", [v], provenance=prov, **labels)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    try:
        q = quality(sub, ledger, candidate=candidate)
    except Exception as exc:  # noqa: BLE001
        v = missing(metric, "unavailable", "metric", srcs, note="quality unreadable: " + type(exc).__name__)
        return row("quality", [v], provenance=prov, **labels)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    statuses = {c.status for c in sub.cohorts}
    if q.value is not None and math.isfinite(q.value):
        v = measured(
            metric, float(q.value), "metric", srcs, n=q.n, note=f"{q.mature_cohorts} mature cohort(s)"
        )
    elif q.mature_cohorts:
        v = missing(metric, "unknown", "metric", srcs, n=q.n, note="metric undefined on these labels")
    elif "immature" in statuses:
        v = missing(metric, "immature", "metric", srcs, n=0, note="no mature cohort yet")
    elif "insufficient_coverage" in statuses:
        v = missing(metric, "insufficient", "metric", srcs, n=0, note="due cohorts lack label coverage")
    else:
        v = missing(metric, "not_measured", "metric", srcs, n=0)
    return row("quality", [v], provenance=prov, **labels)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


# ----------------------------------------------------------------------------- drift


def _drift_files(ctx: Context) -> list[tuple[Path, bool]]:
    live = ctx.paths.reports / "drift"
    found = [(p, False) for p in sorted(live.glob("*.json"))] if live.is_dir() else []
    replays = ctx.paths.factory / "replays" / "drift"
    if replays.is_dir():
        found += [(p, True) for p in sorted(replays.glob("*/.factory/reports/drift/*.json"))]
    return found


def drift(ctx: Context) -> list[Row]:
    from mlops_factory.monitoring.drift.report import DriftReport

    live_dir = ctx.paths.reports / "drift"
    dir_src = ctx.book.file(
        ctx.rel(live_dir), None, present=live_dir.is_dir(), kind="directory", note="drift reports (O02)"
    )
    latest: dict[tuple[str, str, str], tuple[str, Any, str, int]] = {}
    for path, in_replay in _drift_files(ctx):
        data = path.read_bytes()
        digest = digest_bytes(data)
        if "sha256:" + path.stem != digest:
            ctx.problems.append(f"drift_report_digest_mismatch: {ctx.rel(path)}")
            continue
        try:
            report = DriftReport.model_validate(json.loads(data))
        except ValueError:
            ctx.problems.append(f"drift_report_unreadable: {ctx.rel(path)}")
            continue
        sim = report.simulated or in_replay or ctx.replay_project
        target = report.release_id or report.candidate or "unattributed"
        key = (report.case, target, "simulated" if sim else "live")
        src = ctx.book.file(ctx.rel(path), digest, note="drift report (O02)")
        prev = latest.get(key)
        count = (prev[3] if prev else 0) + 1
        if prev is None or report.created_at.isoformat() >= prev[1].created_at.isoformat():
            latest[key] = (digest, report, src, count)
        else:
            latest[key] = (*prev[:3], count)
    out: list[Row] = []
    for (case, target, prov), (_digest, report, src, count) in sorted(latest.items()):
        values = [
            measured("verdict", report.verdict, "verdict", [src], n=report.window.rows),
            measured("quality_signal", report.quality, "verdict", [src]),
        ]
        values += [
            measured(f"{s.kind}_signal", s.verdict, "verdict", [src], n=s.n_current)
            for s in report.signals[1:]
        ]
        values.append(measured("reports", count, "count", [src, dir_src]))
        out.append(
            row(
                "drift",
                values,
                provenance=prov,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                case=case,
                target=target,
                window_end=None if report.window.end is None else report.window.end.isoformat(),
                config_status=report.config_status,
                effect=report.effect,
            )
        )
    checked = {case for (case, _t, _p) in latest}
    for case in _cases(ctx):
        if case not in checked:
            out.append(
                row(
                    "drift",
                    [
                        missing(
                            "verdict",
                            "not_measured",
                            "verdict",
                            [dir_src],
                            note="no drift report for this case",
                        )
                    ],
                    case=case,
                )
            )
    return out


# ----------------------------------------------------------------------------- experiments


def experiments(ctx: Context) -> list[Row]:
    if not ctx.has("ab_plans"):
        return [
            row("experiments", [missing("assignments", "unavailable", "count", [ctx.absent("ab_plans")])])
        ]
    out: list[Row] = []
    plans = ctx.snap.conn.execute(
        "SELECT plan_digest, experiment_id, version, case_id, plan_json FROM ab_plans"
        " ORDER BY registered_at, plan_digest"
    ).fetchall()
    for p in plans:
        digest = p["plan_digest"]
        try:
            plan = json.loads(p["plan_json"])
        except ValueError:
            plan = {}
        if not isinstance(plan, dict):  # one unreadable plan never hides the others
            plan = {}
        raw_arms = plan.get("arms")
        arms = [a for a in raw_arms if isinstance(a, dict)] if isinstance(raw_arms, list) else []
        evidence = plan.get("evidence")
        sim = evidence == "simulated" or ctx.replay_project
        psrc = ctx.book.rows("ab_plans", {"plan_digest": digest}, rows=1)
        runs = ctx.q("SELECT state FROM ab_runs WHERE plan_digest = ? ORDER BY seq", digest)
        rsrc = ctx.book.rows(
            "ab_runs",
            {"plan_digest": digest},
            seq=ctx.seq_range("ab_runs", "plan_digest = ?", digest),
            rows=len(runs),
        )
        run_state = runs[-1][0] if runs else "not_started"
        stop = (
            ctx.q("SELECT kind FROM ab_online_stops WHERE plan_digest = ?", digest)
            if ctx.has("ab_online_stops")
            else []
        )
        online = (
            ctx.q("SELECT count(*) FROM ab_online_runs WHERE plan_digest = ?", digest)[0][0]
            if ctx.has("ab_online_runs")
            else None
        )
        analyses = ctx.q(
            "SELECT verdict, final, report_digest FROM ab_analyses WHERE plan_digest = ?"
            " ORDER BY seq DESC LIMIT 1",
            digest,
        )
        asrc = ctx.book.rows(
            "ab_analyses",
            {"plan_digest": digest},
            seq=ctx.seq_range("ab_analyses", "plan_digest = ?", digest),
        )
        for arm in arms:
            name = arm.get("name")
            a_n = ctx.q(
                "SELECT count(*) FROM ab_assignments WHERE plan_digest = ? AND arm = ?", digest, name
            )[0][0]
            preds, served, fallbacks = ctx.q(
                "SELECT count(*) FILTER (WHERE assigned_arm = ?), count(*) FILTER (WHERE served_arm = ?),"
                " count(*) FILTER (WHERE assigned_arm = ? AND served_arm <> assigned_arm)"
                " FROM ab_predictions WHERE plan_digest = ?",
                name,
                name,
                name,
                digest,
            )[0]
            shown, hidden_n = ctx.q(
                "SELECT count(*) FILTER (WHERE x.shown = 1), count(*) FILTER (WHERE x.shown = 0)"
                " FROM ab_exposures x JOIN ab_predictions p ON p.prediction_id = x.prediction_id"
                " WHERE x.plan_digest = ? AND p.assigned_arm = ?",
                digest,
                name,
            )[0]
            outcomes = ctx.q(
                "SELECT count(*) FROM ab_outcomes o JOIN ab_assignments a"
                " ON a.plan_digest = o.plan_digest AND a.subject_id = o.subject_id"
                " WHERE o.plan_digest = ? AND a.arm = ?",
                digest,
                name,
            )[0][0]
            asg = ctx.book.rows("ab_assignments", {"plan_digest": digest, "arm": name}, rows=int(a_n))
            prs = ctx.book.rows(
                "ab_predictions", {"plan_digest": digest, "assigned_arm": name}, rows=int(preds)
            )
            exs = ctx.book.rows(
                "ab_exposures", {"plan_digest": digest}, note="joined with ab_predictions by prediction id"
            )
            ocs = ctx.book.rows(
                "ab_outcomes",
                {"plan_digest": digest},
                note="joined with ab_assignments by subject (counts only, no values)",
            )
            values = [
                count_value("assignments", a_n, [asg]),
                count_value("predictions_assigned", preds, [prs]),
                count_value("predictions_served", served, [prs]),
                count_value("fallbacks", fallbacks, [prs], of=preds, note="assigned arm kept (ITT)"),
                count_value("exposures_shown", shown, [exs, prs], of=preds),
                count_value("exposures_not_shown", hidden_n, [exs, prs], of=preds),
                (
                    count_value("outcomes", outcomes, [ocs, asg])
                    if outcomes
                    else missing(
                        "outcomes", "not_arrived", "count", [ocs, asg], n=int(a_n), note="no outcome recorded"
                    )
                ),
            ]
            if not runs:  # nothing can have been recorded under a plan whose run never started
                values = [
                    missing(
                        v.metric, "not_measured", v.unit, [*v.sources, rsrc], note="the run has not started"
                    )
                    for v in values
                ]
            if analyses:
                verdict, final, _rd = analyses[0]
                values.append(
                    measured(
                        "analysis_verdict",
                        str(verdict),
                        "verdict",
                        [asrc],
                        note="final" if final else "interim look",
                    )
                )
            else:
                values.append(
                    missing("analysis_verdict", "not_measured", "verdict", [asrc], note="no analysis run")
                )
            out.append(
                row(
                    "experiments",
                    values,
                    provenance="simulated" if sim else "live",
                    case=p["case_id"],
                    experiment_id=p["experiment_id"],
                    plan_version=p["version"],
                    plan_digest=digest,
                    evidence=evidence,
                    arm=name,
                    role=arm.get("role"),
                    candidate=arm.get("candidate"),
                    run_state=run_state,
                    online="yes" if online else ("no" if online == 0 else None),
                    stop_kind=stop[0][0] if stop else None,
                )
            )
        if not arms:
            out.append(
                row(
                    "experiments",
                    [missing("assignments", "unavailable", "count", [psrc, rsrc], note="plan unreadable")],
                    experiment_id=p["experiment_id"],
                    plan_digest=digest,
                )
            )
    return out


# ----------------------------------------------------------------------------- review


def review(ctx: Context) -> list[Row]:
    needed = ("review_items", "review_selections", "review_decisions", "review_requests")
    lacking = [t for t in needed if not ctx.has(t)]
    if lacking:
        return [row("review", [missing("items", "unavailable", "count", [ctx.absent(t) for t in lacking])])]
    now = ctx.as_of.timestamp()
    ctx.duck.execute(
        """
        CREATE OR REPLACE TABLE review_state AS
        WITH d AS (SELECT * FROM review_decisions WHERE decided_epoch <= $1)
        SELECT i.item_id, i.case_id, i.prediction_id, i.created_epoch,
          coalesce(last.state_after, 'open') AS state,
          first.decided_epoch AS first_decided,
          coalesce(k.provenance, 'unknown') AS provenance
        FROM review_items i
        LEFT JOIN (SELECT item_id, arg_max(state_after, revision) AS state_after FROM d GROUP BY item_id) last
          ON last.item_id = i.item_id
        LEFT JOIN (SELECT item_id, min(decided_epoch) AS decided_epoch FROM d GROUP BY item_id) first
          ON first.item_id = i.item_id
        LEFT JOIN pred_events e ON e.prediction_id = i.prediction_id
        LEFT JOIN key_prov k ON k.idempotency_key = e.idempotency_key
        WHERE i.created_epoch <= $1
        """,
        [now],
    )
    out: list[Row] = []
    for case, kind, prov, items, waiting, w50, w95, n_dec, d50, d95, resolved in ctx.q(
        """
        SELECT r.case_id, s.kind, r.provenance, count(*),
          count(*) FILTER (WHERE r.state IN ('open', 'held', 'disputed')),
          quantile_disc(? - r.created_epoch, 0.5) FILTER (WHERE r.state IN ('open', 'held', 'disputed')),
          quantile_disc(? - r.created_epoch, 0.95) FILTER (WHERE r.state IN ('open', 'held', 'disputed')),
          count(r.first_decided),
          quantile_disc(r.first_decided - r.created_epoch, 0.5),
          quantile_disc(r.first_decided - r.created_epoch, 0.95),
          count(*) FILTER (WHERE r.state IN ('labelled', 'confirmed'))
        FROM review_state r JOIN review_selections s ON s.item_id = r.item_id
        GROUP BY ALL ORDER BY r.case_id, s.kind, r.provenance
        """,
        now,
        now,
    ):
        src = ctx.book.rows(
            "review_items",
            {"case_id": case, "kind": kind},
            rows=int(items),
            note="joined with review_selections and review_decisions; items and decisions by as_of",
        )
        values = [
            count_value("items", items, [src]),
            count_value("waiting", waiting, [src], of=items),
            count_value("resolved", resolved, [src], of=items),
            *pct_values("waiting_age", w50, w95, int(waiting), [src], unit="s"),
            *pct_values("time_to_first_decision", d50, d95, int(n_dec), [src], unit="s"),
        ]
        out.append(row("review", values, provenance=prov, case=case, kind=kind))
    out += _audit_estimates(ctx)
    if not out:
        src = ctx.book.rows("review_items", rows=0)
        out.append(row("review", [missing("items", "not_measured", "count", [src], note="no review item")]))
    return out


def _audit_estimates(ctx: Context) -> list[Row]:
    from mlops_factory.labeling.estimates import estimate
    from mlops_factory.labeling.store import ReviewStore

    cases = [c for (c,) in ctx.q("SELECT DISTINCT case_id FROM review_state ORDER BY case_id")]  # by as_of
    if not cases:
        return []
    store = ReviewStore(ctx.paths, ctx.snap.conn, _feedback_ledger(ctx), clock=lambda: ctx.as_of)
    out: list[Row] = []
    for case in cases:
        src = ctx.book.rows(
            "review_requests",
            {"case_id": case, "kind": "random_audit"},
            note="audit frames; estimate by F02 (labeling.estimates)",
        )
        provs = {p for (p,) in ctx.q("SELECT DISTINCT provenance FROM review_state WHERE case_id = ?", case)}
        prov: Provenance = provs.pop() if len(provs) == 1 else "mixed"
        try:
            est = estimate(store, case)
        except Exception as exc:  # noqa: BLE001
            out.append(
                row(
                    "review",
                    [missing("audit_estimate", "unavailable", "metric", [src], note=type(exc).__name__)],
                    provenance=prov,
                    case=case,
                    kind="random_audit",
                )
            )
            continue
        pop = est["population_estimate"]
        metric = str(pop.get("metric"))
        if pop.get("status") == "estimated" and pop.get("value") is not None:
            v = measured(
                "audit_estimate",
                float(pop["value"]),
                metric,
                [src],
                n=int(pop.get("resolved") or 0),
                note="random audit, inverse-probability weighted (Hajek)",
            )
        elif int(pop.get("sampled") or 0) == 0:
            v = missing("audit_estimate", "not_measured", metric, [src], n=0, note="no random audit sample")
        elif int(pop.get("resolved") or 0) == 0:
            v = missing(
                "audit_estimate", "not_arrived", metric, [src], n=0, note="no audit item resolved yet"
            )
        else:
            v = missing(
                "audit_estimate",
                "insufficient",
                metric,
                [src],
                n=int(pop.get("resolved") or 0),
                note="inconclusive: too few resolved audit items or low response",
            )
        out.append(
            row(
                "review",
                [v],
                provenance=prov,
                case=case,
                kind="random_audit",
                metric=metric,
            )
        )
    return out


# ----------------------------------------------------------------------------- operations loops


def operations(ctx: Context) -> list[Row]:
    from mlops_factory.loops.operations import store as ops

    if not ctx.has("events"):
        return [row("operations", [missing("observations", "unavailable", "count", [ctx.absent("events")])])]
    led = SimpleNamespace(conn=ctx.snap.conn)
    out: list[Row] = []
    for lid in ops.loops(led):  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        try:
            view = ops.fold(led, lid)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        except Exception as exc:  # noqa: BLE001
            ctx.problems.append(f"ops_loop_unreadable: {lid}: {type(exc).__name__}")
            continue
        src = ctx.book.rows(
            "events",
            {"entity": "ops_loop", "entity_id": lid},
            seq=ctx.seq_range("events", "entity = 'ops_loop' AND entity_id = ?", lid),
            rows=view.events,
        )
        prov = "simulated" if (view.simulated or ctx.replay_project) else "live"
        incidents = list(view.incidents.values())
        out.append(
            row(
                "operations",
                [
                    count_value("observations", len(view.processed), [src]),
                    count_value("incidents", len(incidents), [src]),
                    count_value(
                        "incidents_open",
                        sum(1 for i in incidents if i.open),
                        [src],
                        of=len(incidents) or None,
                    ),
                    count_value("improvement_cases", len(view.cases), [src]),
                    count_value("escalations", len(view.escalations), [src]),
                    count_value("pending_effects", len(view.pending), [src]),
                ],
                provenance=prov,  # type: ignore[arg-type]
                case=view.case,
                loop=lid,
                stream=view.stream,
            )
        )
        for inc in incidents:
            out.append(
                row(
                    "operations",
                    [
                        measured(
                            "incident_open",
                            "open" if inc.open else "closed",
                            "state",
                            [src],
                            note=f"action {inc.action}" if inc.action else None,
                        )
                    ],
                    provenance=prov,  # type: ignore[arg-type]
                    case=view.case,
                    loop=lid,
                    incident=inc.key,
                    signal=inc.signal,
                    family=inc.family,
                    target=inc.target,
                )
            )
    if not out:
        src = ctx.book.rows("events", {"entity": "ops_loop", "kind": "created"}, rows=0)
        out.append(
            row(
                "operations",
                [missing("observations", "not_measured", "count", [src], note="no operations loop")],
            )
        )
    return out


# ----------------------------------------------------------------------------- factory: jobs, budget


def queues(ctx: Context) -> list[Row]:
    """Jobs per operation created by `as_of`: states, timeouts, the jobs still waiting at `as_of` (planned
    or reserved, never started, not ended) and the age of the oldest, and the queue wait (creation to the
    first `running`; for a job still waiting, the time it has waited so far - a lower bound, noted)."""
    if not ctx.has("jobs"):
        return [row("queues", [missing("jobs", "unavailable", "count", [ctx.absent("jobs")])])]
    at = ctx.as_of.timestamp()
    out: list[Row] = []
    for op, n, running, done, failed, lost, timeouts, waiting, oldest, n_wait, w50, w95 in ctx.q(
        f"""
        WITH started AS (
            SELECT entity_id AS job_id, min(ts) AS started FROM events
            WHERE entity = 'job' AND kind = 'transition' AND to_state = 'running' GROUP BY entity_id
        ),
        j AS (
            SELECT j.*, s.started,
              (s.started IS NULL OR s.started > {at!r}) AND (j.ended_at IS NULL OR j.ended_at > {at!r})
                AND j.state <> 'lost' AS waiting
            FROM jobs j LEFT JOIN started s ON s.job_id = j.job_id WHERE j.created_at <= {at!r}
        ),
        w AS (
            SELECT *, CASE WHEN waiting THEN {at!r} - created_at
                           WHEN started IS NOT NULL AND started <= {at!r} THEN started - created_at
                      END AS wait
            FROM j
        )
        SELECT operation, count(*),
          count(*) FILTER (WHERE state = 'running'), count(*) FILTER (WHERE state = 'succeeded'),
          count(*) FILTER (WHERE state = 'failed'), count(*) FILTER (WHERE state = 'lost'),
          count(*) FILTER (WHERE failure_class = 'timeout'),
          count(*) FILTER (WHERE waiting), max(wait) FILTER (WHERE waiting),
          count(wait), quantile_disc(wait, 0.5), quantile_disc(wait, 0.95)
        FROM w GROUP BY ALL ORDER BY operation
        """,  # noqa: S608 - `at` is this function's own float
    ):
        src = ctx.book.rows("jobs", {"operation": op}, rows=int(n))
        esrc = ctx.book.rows(
            "events",
            {"entity": "job", "kind": "transition", "to_state": "running"},
            note="first transition to running of each job",
        )
        waits = pct_values("queue_wait", w50, w95, int(n_wait), [src, esrc], unit="s")
        if waiting:
            note = f"includes {waiting} job(s) still waiting: the time waited so far (a lower bound)"
            waits = [
                Value(v.metric, v.state, v.value, v.unit, v.sources, v.n, v.simulated, v.estimated, note)
                for v in waits
            ]
        out.append(
            row(
                "queues",
                [
                    count_value("jobs", n, [src]),
                    count_value(
                        "waiting", waiting, [src, esrc], of=n, note="planned or reserved, not started"
                    ),
                    (
                        measured("oldest_waiting", float(oldest), "s", [src, esrc], n=int(waiting))
                        if waiting
                        else missing(
                            "oldest_waiting", "not_measured", "s", [src, esrc], n=0, note="no job waiting"
                        )
                    ),
                    count_value("running", running, [src], of=n),
                    count_value("succeeded", done, [src], of=n),
                    count_value("failed", failed, [src], of=n),
                    count_value("lost", lost, [src], of=n),
                    count_value("timeouts", timeouts, [src], of=n, note="failure_class timeout"),
                    *waits,
                ],
                operation=op,
            )
        )
    if not out:
        out.append(
            row(
                "queues",
                [missing("jobs", "not_measured", "count", [ctx.book.rows("jobs", rows=0)], note="no job")],
            )
        )
    return out


def _amounts(text: str | None) -> dict[str, float]:
    if not text:
        return {}
    try:
        return {str(k): float(v) for k, v in json.loads(text).items()}
    except (TypeError, ValueError, AttributeError):
        return {}


def budget(ctx: Context) -> list[Row]:
    needed = ("budgets", "reservations", "reservation_scopes", "charges", "flags")
    lacking = [t for t in needed if not ctx.has(t)]
    if lacking:
        return [row("budget", [missing("limit", "unavailable", "amount", [ctx.absent(t) for t in lacking])])]
    conn = ctx.snap.conn
    out: list[Row] = []
    usage: dict[str, dict[str, Any]] = {}
    for r in conn.execute(
        "SELECT s.scope, r.state, r.amounts_json, c.amounts_json AS actual, c.unknown_json"
        " FROM reservations r JOIN reservation_scopes s ON s.reservation_id = r.reservation_id"
        " LEFT JOIN charges c ON c.reservation_id = r.reservation_id"
    ):
        u = usage.setdefault(r["scope"], {"committed": {}, "held": {}, "unknown": set(), "n": 0})
        u["n"] += 1
        if r["state"] == "committed":
            for k, v in _amounts(r["actual"]).items():
                u["committed"][k] = u["committed"].get(k, 0.0) + v
            try:
                u["unknown"] |= set(json.loads(r["unknown_json"] or "[]"))
            except ValueError:
                u["unknown"].add("*")
        elif r["state"] == "reserved":
            for k, v in _amounts(r["amounts_json"]).items():
                u["held"][k] = u["held"].get(k, 0.0) + v
    for r in conn.execute("SELECT scope, limits_json, source FROM budgets ORDER BY scope"):
        scope = r["scope"]
        limits = _amounts(r["limits_json"])
        u = usage.get(scope, {"committed": {}, "held": {}, "unknown": set(), "n": 0})
        bsrc = ctx.book.rows("budgets", {"scope": scope}, rows=1)
        usrc = ctx.book.rows(
            "reservation_scopes",
            {"scope": scope},
            rows=int(u["n"]),
            note="joined with reservations and charges",
        )
        for dim, limit in sorted(limits.items()):
            est = dim == "llm_usd_estimated"
            values = [measured("limit", limit, dim, [bsrc], estimated=est)]
            if dim in u["unknown"] or "*" in u["unknown"]:
                values.append(
                    missing(
                        "committed",
                        "unknown",
                        dim,
                        [usrc],
                        estimated=est,
                        note="a settled charge reported this amount as unknown",
                    )
                )
                values.append(missing("remaining", "unknown", dim, [bsrc, usrc], estimated=est))
            else:
                committed = u["committed"].get(dim, 0.0)
                held = u["held"].get(dim, 0.0)
                values.append(measured("committed", committed, dim, [usrc], n=int(u["n"]), estimated=est))
                values.append(measured("held", held, dim, [usrc], n=int(u["n"]), estimated=est))
                values.append(
                    measured("remaining", limit - committed - held, dim, [bsrc, usrc], estimated=est)
                )
            out.append(row("budget", values, scope=scope, dimension=dim, limit_source=r["source"]))
    out.append(_claude_cost(ctx))
    flag = conn.execute("SELECT value, updated_at FROM flags WHERE name = 'stop'").fetchone()
    fsrc = ctx.book.rows("flags", {"name": "stop"}, rows=0 if flag is None else 1)
    out.append(
        row(
            "budget",
            [
                measured(
                    "kill_switch",
                    "set" if flag is not None and flag["value"] == "1" else "clear",
                    "flag",
                    [fsrc],
                )
            ],
            scope="kill_switch",
        )
    )
    return out


def _claude_cost(ctx: Context) -> Row:
    """Estimated Claude cost across every settled charge (each reservation once), labelled an estimate."""
    dim = "llm_usd_estimated"
    total, unknown, n, held, n_held = 0.0, 0, 0, 0.0, 0
    for r in ctx.snap.conn.execute(
        "SELECT r.state, r.amounts_json, c.amounts_json AS actual, c.unknown_json FROM reservations r"
        " LEFT JOIN charges c ON c.reservation_id = r.reservation_id"
    ):
        asked = _amounts(r["amounts_json"])
        if dim not in asked:
            continue
        if r["state"] == "committed":
            n += 1
            try:
                unknown_dims = set(json.loads(r["unknown_json"] or "[]"))
            except ValueError:
                unknown_dims = {dim}
            if dim in unknown_dims:
                unknown += 1
            else:
                total += _amounts(r["actual"]).get(dim, 0.0)
        elif r["state"] == "reserved":
            held += asked[dim]
            n_held += 1
    src = ctx.book.rows("charges", {"dimension": dim}, rows=n, note="settled reservations (W03); each once")
    rsrc = ctx.book.rows("reservations", {"dimension": dim, "state": "reserved"})
    if n == 0 and n_held == 0:
        v = missing(
            "claude_cost_usd",
            "not_measured",
            "usd_estimated",
            [src],
            n=0,
            estimated=True,
            note="no estimated Claude cost recorded",
        )
    elif unknown:
        v = missing(
            "claude_cost_usd",
            "unknown",
            "usd_estimated",
            [src],
            n=n,
            estimated=True,
            note=f"{unknown} charge(s) unknown; known part {total:.4f} is a lower bound",
        )
    else:
        v = measured(
            "claude_cost_usd",
            total,
            "usd_estimated",
            [src],
            n=n,
            estimated=True,
            note="client-side estimate, not a bill",
        )
    held_v = (
        measured(
            "claude_cost_held_usd",
            held,
            "usd_estimated",
            [rsrc],
            n=n_held,
            estimated=True,
            note="reserved, not settled",
        )
        if n_held
        else missing(
            "claude_cost_held_usd",
            "not_measured",
            "usd_estimated",
            [rsrc],
            n=0,
            estimated=True,
            note="no open reservation",
        )
    )
    return row("budget", [v, held_v], scope="claude", dimension=dim)


# ----------------------------------------------------------------------------- build


def _bound(snap: LedgerSnapshot) -> set[str]:
    if not snap.has("feedback_inputs", "prediction_id"):
        return set()
    return {str(r[0]) for r in snap.conn.execute("SELECT prediction_id FROM feedback_inputs")}


def is_replay_project(paths: FactoryPaths) -> bool:
    return (paths.factory / "replays" / REPLAY_PROJECT_FILE).is_file()


COLLECTORS: tuple[Callable[[Context], list[Row]], ...] = (
    serving,
    exports,
    releases,
    labels_and_quality,
    drift,
    experiments,
    review,
    operations,
    queues,
    budget,
)


# where a failed collector's sections are shown as unavailable (section, the table it reads first)
SECTIONS_OF: dict[str, tuple[tuple[str, str | None], ...]] = {
    "serving": (
        ("errors", "prediction_events"),
        ("latency", "prediction_events"),
        ("records", "prediction_requests"),
    ),
    "exports": (("records", "prediction_exports"),),
    "releases": (("releases", "events"),),
    "labels_and_quality": (("labels", "feedback_events"), ("quality", "feedback_events")),
    "drift": (("drift", None),),
    "experiments": (("experiments", "ab_plans"),),
    "review": (("review", "review_items"),),
    "operations": (("operations", "events"),),
    "queues": (("queues", "jobs"),),
    "budget": (("budget", "budgets"),),
}


class AsOfInFuture(ValueError):
    """`as_of` is after the snapshot: labels not due yet would count as due (a refused argument)."""


def open_context(
    paths: FactoryPaths,
    *,
    as_of: datetime | None = None,
    policy: Any = None,
    timeout_s: float = 2.0,
    profile: str | None = None,
) -> Context:
    import duckdb

    from mlops_factory.profiles import get_profile

    from .snapshot import max_ledger_bytes, resolve_profile

    name, source = resolve_profile(paths, profile)
    cap = max_ledger_bytes(get_profile(name))
    snap = take(paths, timeout_s=timeout_s, max_bytes=cap, profile=name)
    snap.profile, snap.profile_source, snap.max_bytes = name, source, cap
    duck = duckdb.connect(":memory:")
    try:
        when = (as_of or snap.taken_at).astimezone(UTC)
        if when > snap.taken_at:
            raise AsOfInFuture("as_of is after the snapshot: labels not due yet would count as due")
        ctx = Context(paths, snap, duck, SourceBook(), when, is_replay_project(paths), policy)
        _counts, ctx.missing_tables = frames.load(snap, duck)
        ctx.bound = _bound(snap)
        provenance_tables(ctx)
        if snap.problem:
            ctx.problems.append(snap.problem)
        return ctx
    except BaseException:
        duck.close()
        snap.close()
        raise


def _failed_section(ctx: Context, collector: str, exc: BaseException) -> list[Row]:
    """A collector that raised: each of its sections shows one `unavailable` value and why, in place."""
    out = []
    note = f"section failed: {type(exc).__name__}"
    for section, table in SECTIONS_OF.get(collector, ()):
        if table is None:
            directory = ctx.paths.reports / "drift"
            src = ctx.book.file(
                ctx.rel(directory), None, present=directory.is_dir(), kind="directory", note=note
            )
        elif ctx.has(table):
            src = ctx.book.rows(table, note=note)
        else:
            src = ctx.absent(table)
        value = missing("section", "unavailable", "section", [src], note=note)
        out.append(row(section, [value], failed=collector))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    return out


def safe_trace(ctx: Context, prediction_id: str) -> dict[str, Any]:
    """One prediction's trace; a record that cannot be read gives an `unavailable` trace, never an abort."""
    from .model import TRACE_SCHEMA, safe_text
    from .trace import trace

    try:
        return trace(ctx, prediction_id)
    except Exception as exc:  # noqa: BLE001 - one unreadable record never aborts the build
        src = ctx.book.rows("prediction_events", {"prediction_id": prediction_id}, note="trace failed")
        return {
            "schema_version": TRACE_SCHEMA,
            "prediction_id": safe_text(prediction_id),
            "found": False,
            "links": {
                "prediction": {
                    "state": "unavailable",
                    "sources": [src],
                    "reason": f"trace failed: {type(exc).__name__}",
                }
            },
        }


def build(
    paths: FactoryPaths,
    *,
    as_of: datetime | None = None,
    policy: Any = None,
    traces: Iterable[str] = (),
    timeout_s: float = 2.0,
    profile: str | None = None,
) -> Dashboard:
    """The dashboard of `paths` as of `as_of` (default: the snapshot time). See the module docstring."""
    ctx = open_context(paths, as_of=as_of, policy=policy, timeout_s=timeout_s, profile=profile)
    try:
        rows: list[Row] = []
        for collect in COLLECTORS:
            try:
                rows += collect(ctx)
            except Exception as exc:  # noqa: BLE001 - one unreadable source never hides the others
                section = getattr(collect, "__name__", "collector")
                ctx.problems.append(f"section_failed: {section}: {type(exc).__name__}")
                rows += _failed_section(ctx, section, exc)
        traced = [safe_trace(ctx, pid) for pid in traces]
        return Dashboard(
            generated_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            as_of=ctx.as_of.isoformat().replace("+00:00", "Z"),
            project=paths.root.name,
            snapshot=ctx.snap.describe(paths.root),
            guarantees=guarantees(ctx, rows),
            replay_project=ctx.replay_project,
            rows=rows,
            traces=traced,
            problems=list(ctx.problems),
            sources=used_sources(ctx.book, rows, traced),
        )
    finally:
        ctx.duck.close()
        ctx.snap.close()


def guarantees(ctx: Context, rows: Sequence[Row]) -> dict[str, Any]:
    isolations = sorted(
        {
            str(v.value)
            for r in rows
            if r.section == "releases"
            for v in r.values
            if v.metric == "evaluation_isolation" and v.state == "measured"
        }
    )
    return {
        "profile": "native",
        "scope": NATIVE_SCOPE,
        "evaluation_isolations": isolations,
        "replay_project": ctx.replay_project,
        "simulated_rule": (
            "simulated: only by a positive marker - replayed inputs (bound to train/dev rows, or under"
            " the F01 replay key without a router record), replay-disclosed labels, simulated A/B plans,"
            " simulated or replay drift reports, and every record of a replay project. Everything else is"
            " live; a live request without a router record (pruned after 24 h, dropped, direct call) is"
            " counted as live and shown as such"
        ),
        "estimated_rule": "Claude cost is the client-side estimate recorded by the budget ledger, not a bill",
    }


def used_sources(book: SourceBook, rows: Sequence[Row], traces: Sequence[dict[str, Any]]) -> list[Source]:
    """The sources that a shown value or trace link names (a source looked up but not used is not listed)."""
    used: set[str] = {sid for r in rows for v in r.values for sid in v.sources}
    used |= {sid for t in traces for ln in t.get("links", {}).values() for sid in ln.get("sources", [])}
    return [s for s in book.all() if s.id in used]
