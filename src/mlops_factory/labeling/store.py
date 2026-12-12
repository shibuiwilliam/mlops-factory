"""The review queue store (`ReviewStore`, migration 0012) and the queue's side of
`interfaces.labeling.ReviewQueue` (F02).

`request(ReviewRequest)` considers the named predictions for one queue kind:

1. the request is checked (case, kind, 1..`max_candidates` canonical F01 prediction ids, a reason
   code, the requester, optional incident id and idempotency key); otherwise `ReviewRequestRefused`;
2. the same request again (same key, or same content without a key) returns the stored result with
   `replayed=True`; a key reused with other content is refused;
3. every candidate is checked against F01 (a recorded `ok` prediction of the case), its input
   (`inputs.InputResolver`: a bound train/dev row that is rebuilt and matches the keyed input
   digest, within the input retention) and the queue (no selection of this kind yet; for
   `random_audit`, no earlier audit frame). The selected kinds also skip predictions that already
   have a label or a rejected item; the audit frame does not: it is defined independently of labels
   and review outcomes, and a sampled prediction that a reviewer already resolved reuses that label.
   The eligible candidates are the request's *frame*;
4. the kind's design (`models.QueueDesign`) selects from the frame: a Poisson sample with
   probability `min(1, audit_target / N)` and a draw from a server-side nonce drawn when the request
   is recorded (reproducible from the record, not predictable beforehand) for `random_audit`, the
   smallest margins for `uncertainty`, the risk rule for `high_risk` (probability 1);
5. one transaction records the request, every candidate's outcome in `review_frame`, one item per
   prediction and one selection per (item, kind), and the audit entry. Durable before it returns.

The caller learns the request id and counts only (`enqueued`, `skipped` by reason): never an input or
a label. A prediction can be in several kinds (one item, several selections): a random-audit
selection stays a probability sample even when the same item is also an uncertain one.
"""

from __future__ import annotations

import hashlib
import math
import re
import secrets
import sqlite3
import threading
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from mlops_factory.canonical import canonical_bytes, digest_json, format_utc, loads_strict, sha256_hex
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.control.db import connect
from mlops_factory.feedback.ledger import FeedbackLedger
from mlops_factory.feedback.predictions import BATCH_ID, ONLINE_ID, PredictionRef, PredictionUnverifiable
from mlops_factory.feedback.rules import RuleUnavailable
from mlops_factory.interfaces.labeling import (
    QUEUE_KINDS,
    ReviewRequest,
    ReviewRequestRefused,
    ReviewRequestResult,
)
from mlops_factory.paths import FactoryPaths

from . import audit, signals
from .inputs import Binding, InputResolver
from .models import WAITING, Decision, InputPosition, Item, QueueDesign, Selection

Clock = Callable[[], datetime]
_IDENT = re.compile(r"[a-z0-9][a-z0-9_.:\-]{0,127}")
_REASON = re.compile(r"[a-z][a-z0-9_]{0,63}")


def _epoch(value: datetime) -> float:
    return value.astimezone(UTC).timestamp()


def item_id_of(prediction_id: str) -> str:
    return "ri-" + sha256_hex(prediction_id.encode())[:24]


def audit_draw(nonce: str, request_id: str, prediction_id: str) -> float:
    """The uniform draw in [0, 1) of a prediction in a random-audit request: SHA-256 of the request's
    server-side nonce (secret until the request is recorded), the request id and the prediction id.
    Reproducible from the record; not predictable (or steerable by a request key) beforehand."""
    h = hashlib.sha256(f"{nonce}\0{request_id}\0{prediction_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0**64


@dataclass
class _Candidate:
    prediction_id: str
    outcome: str | None = None  # None: eligible (in the frame)
    detail: str | None = None
    pred: PredictionRef | None = None
    binding: Binding | None = None
    margin: float | None = None
    risk: signals.Risk | None = None
    probability: float | None = None
    draw: float | None = None
    score: float | None = None
    reason: str | None = None


class ReviewStore:
    """The review queue in `.factory/control.sqlite` (one connection, one lock) with F01's ledger for
    the predictions, bindings and label threads it reads."""

    def __init__(
        self,
        paths: FactoryPaths,
        conn: sqlite3.Connection,
        ledger: FeedbackLedger,
        *,
        clock: Clock | None = None,
        design: QueueDesign | None = None,
        owns_ledger: bool = False,
        nonce_source: Callable[[], str] | None = None,
    ) -> None:
        self.paths = paths
        self.conn = conn
        self.ledger = ledger
        self.clock: Clock = clock or (lambda: datetime.now(UTC))
        self.design = design or QueueDesign()
        self.resolver = InputResolver(paths)
        self._owns_ledger = owns_ledger
        self._lock = threading.RLock()
        # the audit nonce: a secret drawn when a request is recorded (a test may fix it to reproduce a run)
        self._nonce: Callable[[], str] = nonce_source or (lambda: secrets.token_hex(16))

    @classmethod
    def open(
        cls,
        paths: FactoryPaths,
        *,
        clock: Clock | None = None,
        design: QueueDesign | None = None,
        ledger: FeedbackLedger | None = None,
        nonce_source: Callable[[], str] | None = None,
    ) -> ReviewStore:
        from mlops_factory.serving.records import migrate_control

        owns = ledger is None
        led = ledger or FeedbackLedger.open(paths, clock=clock)
        conn = connect(paths.control_db)
        try:
            migrate_control(conn)
        except BaseException:
            conn.close()
            if owns:
                led.close()
            raise
        return cls(paths, conn, led, clock=clock, design=design, owns_ledger=owns, nonce_source=nonce_source)

    def close(self) -> None:
        with suppress(sqlite3.Error):
            self.conn.close()
        if self._owns_ledger:
            self.ledger.close()

    def __enter__(self) -> ReviewStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def now(self) -> datetime:
        return self.clock().astimezone(UTC)

    @contextmanager
    def tx(self) -> Generator[sqlite3.Connection]:
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    def record_audit(self, kind: str, *, outcome: audit.Outcome, **kw: Any) -> audit.AuditEntry:
        with self.tx() as conn:
            return audit.append(conn, kind, outcome=outcome, at=self.now(), **kw)

    def stopped(self) -> bool:
        """The kill switch (fail closed when it cannot be read)."""
        try:
            with self._lock:
                row = self.conn.execute("SELECT value FROM flags WHERE name='stop'").fetchone()
        except sqlite3.Error:
            return True
        stopped: bool = row is not None and row["value"] == "1"
        return stopped

    # ------------------------------------------------------------------ the ReviewQueue interface

    def request(self, req: ReviewRequest) -> ReviewRequestResult:
        """Consider `req.prediction_ids` for review (see the module docstring); durable on return."""
        now = self.now()
        try:
            content, key = self._check(req)
        except ReviewRequestRefused as exc:
            self._refused(req, str(exc))
            raise
        content_digest = digest_json(content)
        request_id = "rq-" + sha256_hex((f"key\0{key}" if key else content_digest).encode())[:32]
        stored = self._stored(request_id, content_digest)
        if stored is not None:
            return stored
        cands = self._evaluate(content["case"], content["kind"], content["prediction_ids"], now)
        with self.tx() as conn:
            again = conn.execute("SELECT 1 FROM review_requests WHERE request_id=?", (request_id,)).fetchone()
            if again is None:
                return self._enqueue(conn, request_id, key, content, content_digest, cands, now)
        stored = self._stored(request_id, content_digest)  # a concurrent identical request won
        assert stored is not None
        return stored

    def open_items(self, case: str, kind: str | None = None) -> int:
        """Items waiting for a reviewer (open, held, or disputed) of `case` (and `kind`)."""
        return sum(1 for _ in self._item_states(case, kind) if _[1] in WAITING)

    # ------------------------------------------------------------------ request steps

    def _check(self, req: ReviewRequest) -> tuple[dict[str, Any], str | None]:
        if req.case not in CASES:
            raise ReviewRequestRefused("unknown case")
        if req.kind not in QUEUE_KINDS:
            raise ReviewRequestRefused(f"unknown queue kind (one of {', '.join(QUEUE_KINDS)})")
        if not isinstance(req.reason, str) or not _REASON.fullmatch(req.reason):
            raise ReviewRequestRefused("reason must be a machine-readable code ([a-z][a-z0-9_]{0,63})")
        if not isinstance(req.requested_by, str) or not _IDENT.fullmatch(req.requested_by):
            raise ReviewRequestRefused("requested_by must be an identifier")
        if req.incident_id is not None and (
            not isinstance(req.incident_id, str) or not _IDENT.fullmatch(req.incident_id)
        ):
            raise ReviewRequestRefused("incident_id must be an identifier")
        if req.request_key is not None and (
            not isinstance(req.request_key, str) or not _IDENT.fullmatch(req.request_key)
        ):
            raise ReviewRequestRefused("request_key must be an identifier")
        ids = tuple(req.prediction_ids) if isinstance(req.prediction_ids, tuple | list) else None
        if not ids:
            raise ReviewRequestRefused("prediction_ids must name at least one prediction")
        if len(ids) > self.design.max_candidates:
            raise ReviewRequestRefused(f"at most {self.design.max_candidates} predictions per request")
        bad = sum(
            1
            for p in ids
            if not isinstance(p, str) or (ONLINE_ID.fullmatch(p) is None and BATCH_ID.fullmatch(p) is None)
        )
        if bad:
            raise ReviewRequestRefused(f"{bad} prediction id(s) are not canonical F01 prediction ids")
        content = {
            "case": req.case,
            "kind": req.kind,
            "prediction_ids": sorted(set(ids)),
            "reason": req.reason,
            "requested_by": req.requested_by,
            "incident_id": req.incident_id,
        }
        return content, req.request_key

    def _refused(self, req: ReviewRequest, why: str) -> None:
        requester = (
            req.requested_by
            if isinstance(req.requested_by, str) and _IDENT.fullmatch(req.requested_by)
            else None
        )
        with suppress(sqlite3.Error):
            self.record_audit(
                "request_refused",
                outcome="deny",
                actor_id=requester,
                case=req.case if req.case in CASES else None,
                detail={"reason": why[:300]},
            )

    def _stored(self, request_id: str, content_digest: str) -> ReviewRequestResult | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM review_requests WHERE request_id=?", (request_id,)
            ).fetchone()
        if row is None:
            return None
        if row["content_digest"] != content_digest:
            self.record_audit(
                "request_refused",
                outcome="deny",
                actor_id=row["requested_by"],
                case=row["case_id"],
                subject=request_id,
                detail={"reason": "request_key reused with other content"},
            )
            raise ReviewRequestRefused("this request_key was used for a request with other content")
        skipped = {k: int(v) for k, v in loads_strict(row["skipped_json"]).items()}
        self.record_audit(
            "request_replayed",
            outcome="recorded",
            actor_id=row["requested_by"],
            case=row["case_id"],
            subject=request_id,
            detail={"enqueued": int(row["enqueued"])},
        )
        return ReviewRequestResult(request_id, int(row["enqueued"]), skipped, replayed=True)

    def _evaluate(self, case: str, kind: str, ids: list[str], now: datetime) -> list[_Candidate]:
        """Check every candidate against F01, the queue and its input (outside the write lock)."""
        try:
            retention: Any = self.ledger.rule(case).retention
            rule_ok = True
        except RuleUnavailable:
            retention, rule_ok = None, False
        bindings = {
            pid: Binding(b["split"], b["row_id"], b["split_manifest"])
            for pid, b in self.ledger.bindings(case).items()
        }
        out = []
        for pid in ids:
            c = _Candidate(pid)
            out.append(c)
            try:
                pred = self.ledger.prediction(pid)
            except PredictionUnverifiable:
                c.outcome, c.detail = "prediction_not_ok", "unverifiable"
                continue
            if pred is None:
                c.outcome = "unknown_prediction"
                continue
            if pred.case != case:
                c.outcome = "other_case"
                continue
            if pred.state != "ok" or pred.output is None:
                c.outcome, c.detail = "prediction_not_ok", pred.state
                continue
            c.pred = pred
            # a probability sample is drawn from a frame defined independently of labels and of review
            # outcomes (an already labelled prediction stays in it; a sampled one reuses its label)
            if kind != "random_audit":
                thread = self.ledger.thread(pid)
                if thread.versions and thread.status != "incomplete":
                    c.outcome = "already_labelled"
                    continue
            if not rule_ok:
                c.outcome, c.detail = "input_not_referenceable", "rule_unavailable"
                continue
            resolved = self.resolver.resolve(pred, bindings.get(pid), now=now, retention=retention)
            if not resolved.shown:
                c.outcome, c.detail = "input_not_referenceable", resolved.detail
                continue
            c.binding = resolved.binding
            if kind == "uncertainty":
                c.margin = signals.uncertainty(case, pred.output)
                if c.margin is None:
                    c.outcome = "no_signal"
            elif kind == "high_risk":
                c.risk = signals.risk(case, pred.output, vision_confidence=self.design.vision_confidence)
                if c.risk is None:
                    c.outcome = "no_signal"
        return out

    def _queue_state(self, conn: sqlite3.Connection, kind: str, c: _Candidate) -> str | None:
        """A skip reason from the queue's own records (re-checked inside the write transaction)."""
        iid = item_id_of(c.prediction_id)
        row = conn.execute("SELECT item_id FROM review_items WHERE item_id=?", (iid,)).fetchone()
        if row is not None:
            state = self._state(conn, iid)
            if kind != "random_audit":  # the audit frame never depends on review outcomes
                if state in ("labelled", "confirmed"):
                    return "already_labelled"
                if state == "rejected":
                    return "already_rejected"
            sel = conn.execute(
                "SELECT 1 FROM review_selections WHERE item_id=? AND kind=?", (iid, kind)
            ).fetchone()
            if sel is not None:
                return "already_queued"
        if kind == "random_audit":
            framed = conn.execute(
                "SELECT 1 FROM review_frame f JOIN review_requests r ON r.request_id = f.request_id"
                " WHERE r.kind='random_audit' AND f.prediction_id=? AND f.probability IS NOT NULL LIMIT 1",
                (c.prediction_id,),
            ).fetchone()
            if framed is not None:
                return "already_sampled"
        return None

    def _select(self, request_id: str, nonce: str, case: str, kind: str, frame: list[_Candidate]) -> None:
        d = self.design
        n = len(frame)
        if not n:
            return
        if kind == "random_audit":
            p = min(1.0, d.audit_target / n)
            for c in frame:
                c.probability, c.draw = p, audit_draw(nonce, request_id, c.prediction_id)
                if c.draw < p:
                    c.reason = (
                        f"random audit: Poisson sample of the {n} eligible predictions of request "
                        f"{request_id}, inclusion probability {p:.6g} = min(1, {d.audit_target}/{n}); "
                        f"draw {c.draw:.6f} < {p:.6g}"
                    )
                else:
                    c.outcome = "not_selected"
            return
        if kind == "uncertainty":
            ranked = sorted(
                frame, key=lambda c: (c.margin if c.margin is not None else math.inf, c.prediction_id)
            )
            k = max(1, math.ceil(d.uncertainty_fraction * n))
            for r, c in enumerate(ranked, start=1):
                c.score = c.margin
                if r <= k:
                    c.probability = 1.0
                    c.reason = (
                        f"uncertainty: {signals.UNCERTAINTY_RULES[case]}; margin {c.margin:.6g}, "
                        f"rank {r} of {n} "
                        f"(the {k} smallest are selected); a selected sample, not representative"
                    )
                else:
                    c.outcome = "not_selected"
            return
        # high_risk
        risks = [(c, c.risk) for c in frame if c.risk is not None]
        if case == "forecast_demo":
            by_demand = sorted(risks, key=lambda cr: (-cr[1].score, cr[0].prediction_id))
            k = max(1, math.ceil(d.high_risk_fraction * n))
            for r, (c, risk) in enumerate(by_demand, start=1):
                c.score = risk.score
                if r <= k:
                    c.probability = 1.0
                    c.reason = (
                        f"high risk: {risk.rule}; rank {r} of {n} (the {k} highest are selected); "
                        "a selected sample, not representative"
                    )
                else:
                    c.outcome = "not_selected"
            return
        for c, risk in risks:
            c.score = risk.score
            if risk.flagged:
                c.probability = 1.0
                c.reason = f"high risk: {risk.rule}; a selected sample, not representative"
            else:
                c.outcome = "not_selected"

    def _enqueue(
        self,
        conn: sqlite3.Connection,
        request_id: str,
        key: str | None,
        content: dict[str, Any],
        content_digest: str,
        cands: list[_Candidate],
        now: datetime,
    ) -> ReviewRequestResult:
        case, kind = content["case"], content["kind"]
        for c in cands:
            if c.outcome is None:
                c.outcome = self._queue_state(conn, kind, c)
        frame = [c for c in cands if c.outcome is None]
        nonce = self._nonce()  # drawn now: the sample cannot be known before the request
        self._select(request_id, nonce, case, kind, frame)
        selected = [c for c in frame if c.outcome is None]
        at = format_utc(now)
        skipped = dict(sorted(Counter(c.outcome for c in cands if c.outcome is not None).items()))
        design = self.design.as_dict()
        entry = audit.append(
            conn,
            "request_received",
            outcome="recorded",
            at=now,
            actor_id=content["requested_by"],
            case=case,
            subject=request_id,
            detail={
                "content_digest": content_digest,
                "kind": kind,
                "reason": content["reason"],
                "incident_id": content["incident_id"],
                "candidates": len(cands),
                "frame": len(frame),
                "enqueued": len(selected),
                "skipped": skipped,
                "design": self.design.digest(),
                "nonce": nonce,
            },
        )
        conn.execute(
            "INSERT INTO review_requests(request_id, request_key, content_digest, case_id, kind, reason,"
            " requested_by, incident_id, nonce, n_candidates, n_frame, enqueued, skipped_json, design_json,"
            " design_digest, received_at, received_epoch, audit_hash)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                request_id,
                key,
                content_digest,
                case,
                kind,
                content["reason"],
                content["requested_by"],
                content["incident_id"],
                nonce,
                len(cands),
                len(frame),
                len(selected),
                canonical_bytes(skipped).decode(),
                canonical_bytes(design).decode(),
                self.design.digest(),
                at,
                _epoch(now),
                entry.hash,
            ),
        )
        for c in cands:
            conn.execute(
                "INSERT INTO review_frame(request_id, prediction_id, outcome, detail, probability, draw,"
                " score) VALUES (?,?,?,?,?,?,?)",
                (
                    request_id,
                    c.prediction_id,
                    c.outcome or "enqueued",
                    c.detail,
                    c.probability,
                    c.draw,
                    c.score if c.score is None or math.isfinite(c.score) else None,
                ),
            )
        for c in selected:
            assert c.pred is not None and c.binding is not None and c.probability is not None
            iid = item_id_of(c.prediction_id)
            exists = conn.execute("SELECT 1 FROM review_items WHERE item_id=?", (iid,)).fetchone()
            if exists is None:
                p = c.pred
                conn.execute(
                    "INSERT INTO review_items(item_id, case_id, prediction_id, candidate, release_id,"
                    " prediction_at, prediction_epoch, input_split, input_row_id, input_split_manifest,"
                    " input_digest, ai_output_digest, created_at, created_epoch)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        iid,
                        case,
                        c.prediction_id,
                        p.candidate,
                        p.release_id,
                        format_utc(p.event_at),
                        _epoch(p.event_at),
                        c.binding.split,
                        c.binding.row_id,
                        c.binding.split_manifest,
                        p.input_digest,
                        digest_json(p.output),
                        at,
                        _epoch(now),
                    ),
                )
            conn.execute(
                "INSERT INTO review_selections(item_id, kind, request_id, probability, design, reason, draw,"
                " selected_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    iid,
                    kind,
                    request_id,
                    c.probability,
                    "poisson" if kind == "random_audit" else "deterministic",
                    c.reason,
                    c.draw,
                    at,
                ),
            )
        return ReviewRequestResult(request_id, len(selected), skipped, replayed=False)

    # ------------------------------------------------------------------ items

    def _state(self, conn: sqlite3.Connection, item_id: str) -> str:
        row = conn.execute(
            "SELECT state_after FROM review_decisions WHERE item_id=? ORDER BY revision DESC LIMIT 1",
            (item_id,),
        ).fetchone()
        return "open" if row is None else str(row["state_after"])

    def _item_states(self, case: str | None, kind: str | None) -> list[tuple[str, str]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT i.item_id, COALESCE((SELECT d.state_after FROM review_decisions d"
                " WHERE d.item_id = i.item_id ORDER BY d.revision DESC LIMIT 1), 'open') AS state"
                " FROM review_items i WHERE (? IS NULL OR i.case_id = ?) AND (? IS NULL OR EXISTS ("
                " SELECT 1 FROM review_selections s WHERE s.item_id = i.item_id AND s.kind = ?))"
                " ORDER BY i.created_epoch, i.item_id",
                (case, case, kind, kind),
            ).fetchall()
        return [(r["item_id"], r["state"]) for r in rows]

    def item(self, item_id: str) -> Item | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM review_items WHERE item_id=?", (item_id,)).fetchone()
            if row is None:
                return None
            sels = self.conn.execute(
                "SELECT * FROM review_selections WHERE item_id=? ORDER BY selected_at, kind", (item_id,)
            ).fetchall()
            decs = self.conn.execute(
                "SELECT * FROM review_decisions WHERE item_id=? ORDER BY revision", (item_id,)
            ).fetchall()
        return Item(
            item_id=row["item_id"],
            case=row["case_id"],
            prediction_id=row["prediction_id"],
            candidate=row["candidate"],
            release_id=row["release_id"],
            prediction_at=row["prediction_at"],
            position=InputPosition(
                row["input_split"], row["input_row_id"], row["input_split_manifest"], row["input_digest"]
            ),
            ai_output_digest=row["ai_output_digest"],
            created_at=row["created_at"],
            selections=tuple(
                Selection(
                    s["kind"],
                    s["request_id"],
                    float(s["probability"]),
                    s["design"],
                    s["reason"],
                    None if s["draw"] is None else float(s["draw"]),
                    s["selected_at"],
                )
                for s in sels
            ),
            decisions=tuple(_decision(d) for d in decs),
        )

    def items(self, case: str | None = None, kind: str | None = None, *, waiting: bool = False) -> list[Item]:
        out = []
        for iid, state in self._item_states(case, kind):
            if waiting and state not in WAITING:
                continue
            found = self.item(iid)
            if found is not None:
                out.append(found)
        return out

    def counts(self) -> dict[str, dict[str, dict[str, int]]]:
        """case -> kind -> state -> number of items (no input, no label)."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT i.case_id, s.kind, COALESCE((SELECT d.state_after FROM review_decisions d"
                " WHERE d.item_id = i.item_id ORDER BY d.revision DESC LIMIT 1), 'open') AS state,"
                " COUNT(*) AS n"
                " FROM review_items i JOIN review_selections s ON s.item_id = i.item_id"
                " GROUP BY i.case_id, s.kind, state"
            ).fetchall()
        out: dict[str, dict[str, dict[str, int]]] = {}
        for r in rows:
            out.setdefault(r["case_id"], {}).setdefault(r["kind"], {})[r["state"]] = int(r["n"])
        return out

    def decision_by_key(self, decision_key: str) -> tuple[str, str, Decision] | None:
        """(item id, content digest, decision) of a decision key."""
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM review_decisions WHERE decision_key=?", (decision_key,)
            ).fetchone()
        if row is None:
            return None
        item_id: str = row["item_id"]
        content_digest: str = row["content_digest"]
        return item_id, content_digest, _decision(row)

    # ------------------------------------------------------------------ decision intents

    INTENT_COLUMNS = (
        "decision_key",
        "item_id",
        "revision",
        "content_digest",
        "action",
        "state_after",
        "reason_code",
        "label_json",
        "label_digest",
        "feedback_id",
        "feedback_json",
        "ai_output_digest",
        "ai_agrees",
        "parties_json",
        "reviewer_id",
        "reviewer_role",
        "channel",
        "created_at",
        "created_epoch",
    )

    def insert_intent(self, intent: dict[str, Any]) -> None:
        """Record a decision's intent (before its feedback version is written)."""
        cols = self.INTENT_COLUMNS
        with self.tx() as conn:
            conn.execute(
                f"INSERT INTO review_intents({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",  # noqa: S608 - fixed column names
                tuple(intent[c] for c in cols),
            )

    def intent_by_key(self, decision_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                'SELECT n.*, i.case_id AS "case" FROM review_intents n JOIN review_items i'
                " ON i.item_id = n.item_id WHERE n.decision_key=?",
                (decision_key,),
            ).fetchone()
        return None if row is None else dict(row)

    def pending_intents(self, item_id: str) -> list[dict[str, Any]]:
        """The item's intents without a decision, oldest first."""
        with self._lock:
            rows = self.conn.execute(
                'SELECT n.*, i.case_id AS "case" FROM review_intents n JOIN review_items i'
                " ON i.item_id = n.item_id WHERE n.item_id=? AND NOT EXISTS (SELECT 1 FROM review_decisions d"
                " WHERE d.decision_key = n.decision_key) ORDER BY n.created_epoch, n.decision_key",
                (item_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def requests(self, case: str | None = None, kind: str | None = None) -> list[sqlite3.Row]:
        with self._lock:
            rows: list[sqlite3.Row] = self.conn.execute(
                "SELECT * FROM review_requests WHERE (? IS NULL OR case_id=?) AND (? IS NULL OR kind=?)"
                " ORDER BY received_epoch, request_id",
                (case, case, kind, kind),
            ).fetchall()
        return rows

    def frame(self, request_id: str) -> list[sqlite3.Row]:
        with self._lock:
            rows: list[sqlite3.Row] = self.conn.execute(
                "SELECT * FROM review_frame WHERE request_id=? ORDER BY prediction_id", (request_id,)
            ).fetchall()
        return rows

    def presented(self, item_id: str, actor_id: str) -> audit.AuditEntry | None:
        """The latest presentation of the item to this reviewer."""
        with self._lock:
            found = [
                e
                for e in audit.entries(self.conn, kind="item_presented", item_id=item_id)
                if e.actor_id == actor_id
            ]
        return found[-1] if found else None

    def verify_audit(self) -> list[str]:
        with self._lock:
            return audit.verify(self.conn)


def _decision(d: sqlite3.Row) -> Decision:
    return Decision(
        revision=int(d["revision"]),
        decision_key=d["decision_key"],
        action=d["action"],
        state_after=d["state_after"],
        reason_code=d["reason_code"],
        label=None if d["label_json"] is None else loads_strict(d["label_json"]),
        label_digest=d["label_digest"],
        feedback_id=d["feedback_id"],
        feedback_version=None if d["feedback_version"] is None else int(d["feedback_version"]),
        feedback_event_digest=d["feedback_event_digest"],
        ai_output_digest=d["ai_output_digest"],
        ai_agrees=None if d["ai_agrees"] is None else bool(d["ai_agrees"]),
        reviewer_id=d["reviewer_id"],
        reviewer_role=d["reviewer_role"],
        channel=d["channel"],
        decided_at=d["decided_at"],
    )


def open_queue(
    paths: FactoryPaths,
    *,
    clock: Clock | None = None,
    design: QueueDesign | None = None,
    nonce_source: Callable[[], str] | None = None,
) -> ReviewStore:
    """The project's review queue (`interfaces.labeling.open_review_queue` resolves this)."""
    return ReviewStore.open(paths, clock=clock, design=design, nonce_source=nonce_source)
