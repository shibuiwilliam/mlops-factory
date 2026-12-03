"""The feedback ledger in `.factory/control.sqlite` (migration 0010, F01).

`FeedbackLedger.append(submission, actor, channel=..., now=...)` matches a label to a recorded
prediction and stores it as the contract's `FeedbackEvent` (`factory.feedback/v1`) in one IMMEDIATE
transaction, or quarantines it, or refuses it (`FeedbackRefused`, only a refusal row is written):

| what | outcome |
|---|---|
| same feedback id, same content (and actor) | the stored result again (`replayed`) |
| same feedback id, other content | 409 `feedback_id_reused` |
| prediction never recorded (also a non-canonical id) | 404 `unknown_prediction` |
| prediction still in flight (reserved / batch running) | 409 `prediction_pending` (retry later) |
| the prediction's record does not verify (altered batch outputs) | 409 `prediction_unverifiable` |
| label not of the case's form or range | 422 `invalid_label` |
| observed after arrival / before the prediction | 422 `observed_in_future` / `observed_before_prediction` |
| a review/human label from a non-human role | 403 `source_not_allowed` |
| prediction failed / rejected / expired / cancelled | quarantined (`prediction_error`, ...) |
| a second version 1, or a second version k | 409 `already_labelled` / `correction_conflict` |
| a version that a stored later version does not name | 409 `correction_conflict` |
| a correction of another prediction's label, or of another version k-1 | 409 `correction_mismatch` |
| a feedback id that a stored correction of another prediction names | 409 `feedback_id_reserved` |

The input retention (contract `retention_days`) limits the use of the *input*, never the acceptance
of a label: a version that arrives after it is recorded with `input_expired` (a correction or a
withdrawal of a wrong label is never lost) and the prediction then stays out of snapshots.

A correction is a new row; nothing is updated, deleted or replaced (triggers refuse it). A correction
may arrive before the version it corrects: it is stored, and the label thread of the prediction stays
`incomplete` (unused) until every version 1..n has arrived; a version 1 that the stored version 2 does
not name is refused, so a fork never blocks the thread. A feedback id named by a stored correction is
reserved for that correction's prediction: another prediction may not take it (409
`feedback_id_reserved`), so the waiting chain can still complete; each id is corrected at most once.

Point in time: every query takes `as_of` and sees only rows recorded by then; `as_of` may not be
after the ledger's clock (`now()`, injectable: a replay passes its virtual clock).

Coverage decisions: the minimum label coverage of a mature cohort is a human decision, recorded by a
data owner or evaluation owner through an authenticated token (`FeedbackIntake.decide_coverage`).
`provenance(case, policy)` says whether a policy is the case's current recorded decision (`approved`)
or the caller's own value.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import ValidationError

from mlops_factory.canonical import canonical_bytes, digest_json, format_utc, loads_strict
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.manifests import FeedbackEvent
from mlops_factory.control.db import connect
from mlops_factory.paths import FactoryPaths

from .models import (
    HUMAN_ROLES,
    HUMAN_SOURCES,
    Actor,
    AppendResult,
    Channel,
    FeedbackRefused,
    FeedbackSubmission,
)
from .predictions import BatchOutputs, PredictionRef, PredictionUnverifiable, lookup
from .rules import CoveragePolicy, InvalidLabel, LabelRule, RuleUnavailable, rule_for

QUARANTINE_REASONS = {
    "error": "prediction_error",
    "rejected": "prediction_rejected",
    "expired": "prediction_expired",
    "cancelled": "prediction_cancelled",
}
COVERAGE_ROLES = (Role.data_owner, Role.evaluation_owner)
ThreadStatus = Literal["labelled", "unobserved", "incomplete"]
Clock = Callable[[], datetime]


class AsOfInFuture(ValueError):
    """`as_of` is after the ledger's clock: a later view would count cohorts that are not due yet."""


def _epoch(value: datetime) -> float:
    return value.astimezone(UTC).timestamp()


@dataclass(frozen=True)
class StoredVersion:
    """One stored label version (the label stays in the ledger; callers must not print it)."""

    feedback_id: str
    prediction_id: str
    case: str
    version: int
    corrects: str | None
    source: str
    label: Any  # stored form (a basket is canonical JSON text); None when unobserved
    unobserved_reason: str | None
    observed_at: datetime
    recorded_at: datetime
    prediction_at: datetime
    maturity: str
    actor_id: str
    actor_role: str
    channel: str
    event_digest: str
    event_json: str
    input_expired: bool = False  # arrived after the input retention: never in a snapshot

    def event(self) -> FeedbackEvent:
        return FeedbackEvent.model_validate_json(self.event_json)


@dataclass(frozen=True)
class Thread:
    """The label versions of one prediction known at a time, and what they amount to."""

    prediction_id: str
    versions: tuple[StoredVersion, ...]  # by version
    status: ThreadStatus
    head: StoredVersion | None  # the current version (complete threads only)


def thread_of(prediction_id: str, versions: list[StoredVersion]) -> Thread:
    """Complete iff versions 1..n are all present and each corrects its predecessor."""
    ordered = tuple(sorted(versions, key=lambda v: v.version))
    complete = bool(ordered)
    for i, v in enumerate(ordered):
        expected_corrects = None if i == 0 else ordered[i - 1].feedback_id
        if v.version != i + 1 or v.corrects != expected_corrects:
            complete = False
            break
    if not complete:
        return Thread(prediction_id, ordered, "incomplete", None)
    head = ordered[-1]
    return Thread(prediction_id, ordered, "unobserved" if head.label is None else "labelled", head)


def _row_version(r: sqlite3.Row) -> StoredVersion:
    return StoredVersion(
        feedback_id=r["feedback_id"],
        prediction_id=r["prediction_id"],
        case=r["case_id"],
        version=int(r["version"]),
        corrects=r["corrects"],
        source=r["source"],
        label=loads_strict(r["label_json"]),
        unobserved_reason=r["unobserved_reason"],
        observed_at=datetime.fromtimestamp(float(r["observed_epoch"]), UTC),
        recorded_at=datetime.fromtimestamp(float(r["recorded_epoch"]), UTC),
        prediction_at=datetime.fromtimestamp(float(r["prediction_epoch"]), UTC),
        maturity=r["maturity"],
        actor_id=r["actor_id"],
        actor_role=r["actor_role"],
        channel=r["channel"],
        event_digest=r["event_digest"],
        event_json=r["event_json"],
        input_expired=bool(r["input_expired"]),
    )


@dataclass(frozen=True)
class CoverageDecision:
    """A recorded human decision on a case's minimum label coverage."""

    case: str
    version: int  # the decision's row number (later decisions supersede earlier ones)
    min_coverage: float
    min_labels: int
    actor_id: str
    actor_role: str
    decided_at: datetime

    def as_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "decision": self.version,
            "min_coverage": self.min_coverage,
            "min_labels": self.min_labels,
            "decided_by": self.actor_id,
            "decided_role": self.actor_role,
            "decided_at": format_utc(self.decided_at),
        }


class FeedbackLedger:
    """Append-only feedback rows next to the prediction records (one connection, one lock)."""

    def __init__(self, paths: FactoryPaths, conn: sqlite3.Connection, *, clock: Clock | None = None) -> None:
        self.paths = paths
        self.conn = conn
        self.clock: Clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.RLock()
        self._rules: dict[str, LabelRule | RuleUnavailable] = {}
        self.outputs = BatchOutputs(paths)

    @classmethod
    def open(cls, paths: FactoryPaths, *, clock: Clock | None = None) -> FeedbackLedger:
        from mlops_factory.serving.records import migrate_control

        conn = connect(paths.control_db)
        try:
            migrate_control(conn)
        except BaseException:
            conn.close()
            raise
        return cls(paths, conn, clock=clock)

    def close(self) -> None:
        with suppress(sqlite3.Error):
            self.conn.close()

    def __enter__(self) -> FeedbackLedger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def now(self) -> datetime:
        return self.clock().astimezone(UTC)

    def check_as_of(self, as_of: datetime) -> datetime:
        """`as_of` in UTC; AsOfInFuture if it is after the ledger's clock."""
        as_of = as_of.astimezone(UTC)
        if as_of > self.now():
            raise AsOfInFuture(
                "as_of is after now: cohorts that are not due yet would count as due; "
                "advance the clock (a replay's virtual clock) instead"
            )
        return as_of

    @contextmanager
    def _tx(self) -> Generator[sqlite3.Connection]:
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    def rule(self, case: str) -> LabelRule:
        """The case's label rule (RuleUnavailable when the contract cannot be read as one)."""
        if case not in self._rules:
            try:
                self._rules[case] = rule_for(self.paths.root, case)
            except RuleUnavailable as exc:
                self._rules[case] = exc
        found = self._rules[case]
        if isinstance(found, RuleUnavailable):
            raise found
        return found

    def prediction(self, prediction_id: str) -> PredictionRef | None:
        """The recorded prediction (PredictionUnverifiable if its record does not verify)."""
        with self._lock:
            return lookup(self.conn, self.outputs, prediction_id)

    # ------------------------------------------------------------------ append

    def refuse(
        self,
        status: int,
        code: str,
        reasons: list[str],
        *,
        channel: Channel,
        actor: Actor | None,
        feedback_id: str | None = None,
        prediction_id: str | None = None,
        content_digest: str | None = None,
        at: datetime | None = None,
    ) -> FeedbackRefused:
        """Record a refusal (codes and identifiers only; best effort) and return the error to raise."""
        when = at or datetime.now(UTC)
        with suppress(sqlite3.Error), self._tx() as conn:
            conn.execute(
                "INSERT INTO feedback_refusals(code, status, feedback_id, prediction_id, actor_id,"
                " actor_role, channel, content_digest, at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    code,
                    status,
                    feedback_id,
                    prediction_id,
                    actor.actor_id if actor else None,
                    actor.role.value if actor else None,
                    channel,
                    content_digest,
                    format_utc(when),
                ),
            )
        return FeedbackRefused(status, code, reasons)

    def append(
        self, sub: FeedbackSubmission, actor: Actor, *, channel: Channel, now: datetime
    ) -> AppendResult:
        """Store, quarantine or refuse one submission (see the module docstring)."""
        try:
            return self._append(sub, actor, channel=channel, now=now)
        except _Refusal as r:
            raise self.refuse(
                r.status,
                r.code,
                r.reasons,
                channel=channel,
                actor=actor,
                feedback_id=sub.feedback_id,
                prediction_id=sub.prediction_id,
                content_digest=r.digest,
                at=now,
            ) from None

    def _append(
        self, sub: FeedbackSubmission, actor: Actor, *, channel: Channel, now: datetime
    ) -> AppendResult:
        now = now.astimezone(UTC)
        if sub.source in HUMAN_SOURCES and actor.role not in HUMAN_ROLES:
            raise _Refusal(
                403, "source_not_allowed", [f"a {sub.source} label needs a reviewer or data owner"]
            )
        if actor.role == Role.agent:
            raise _Refusal(403, "source_not_allowed", ["the agent cannot submit labels"])
        with self._tx() as conn:
            try:
                pred = lookup(conn, self.outputs, sub.prediction_id)
            except PredictionUnverifiable:
                raise _Refusal(
                    409, "prediction_unverifiable", ["the prediction's record does not verify"]
                ) from None
            label: Any = None
            rule: LabelRule | None = None
            if pred is not None:
                try:
                    rule = self.rule(pred.case)
                except RuleUnavailable:
                    rule = None
            if sub.label is not None and pred is not None:
                if rule is None:
                    raise _Refusal(
                        409, "rule_unavailable", [f"no label rule for case {pred.case} (contract)"]
                    )
                try:
                    label = rule.normalize(sub.label)
                except InvalidLabel as exc:
                    raise _Refusal(422, "invalid_label", [str(exc)]) from None
            content = {
                "feedback_id": sub.feedback_id,
                "prediction_id": sub.prediction_id,
                "label": label if pred is not None else sub.label,
                "unobserved_reason": sub.unobserved_reason,
                "source": sub.source,
                "observed_at": sub.observed_at,
                "version": sub.version,
                "corrects": sub.corrects,
                "actor_id": actor.actor_id,
            }
            digest = digest_json(content)
            done = self._existing(conn, sub.feedback_id, digest)
            if done is not None:
                return done
            if pred is None:
                raise _Refusal(404, "unknown_prediction", ["no recorded prediction has this id"], digest)
            if pred.state == "pending":
                raise _Refusal(
                    409, "prediction_pending", ["the prediction is still in flight; resend later"], digest
                )
            if sub.observed_at > now:
                raise _Refusal(422, "observed_in_future", ["observed_at is after the arrival time"], digest)
            if sub.observed_at < pred.event_at:
                raise _Refusal(
                    422,
                    "observed_before_prediction",
                    ["observed_at is before the prediction was made (not feedback on it)"],
                    digest,
                )
            reason = QUARANTINE_REASONS.get(pred.state)
            if reason is not None:
                return self._quarantine(conn, sub, actor, channel, now, pred, reason, digest, content)
            if rule is None:
                raise _Refusal(
                    409, "rule_unavailable", [f"no label rule for case {pred.case} (contract)"], digest
                )
            self._check_thread(conn, sub, digest)
            expired = rule.retention is not None and now - pred.event_at > rule.retention
            return self._insert(conn, sub, actor, channel, now, pred, rule, label, digest, expired)

    def _existing(self, conn: sqlite3.Connection, feedback_id: str, digest: str) -> AppendResult | None:
        row = conn.execute("SELECT * FROM feedback_events WHERE feedback_id=?", (feedback_id,)).fetchone()
        if row is not None:
            if row["content_digest"] != digest:
                raise _Refusal(
                    409, "feedback_id_reused", ["this feedback id was used with other content"], digest
                )
            return AppendResult(
                outcome="recorded",
                feedback_id=feedback_id,
                prediction_id=row["prediction_id"],
                case=row["case_id"],
                replayed=True,
                version=int(row["version"]),
                maturity=row["maturity"],
                event_digest=row["event_digest"],
                recorded_at=row["recorded_at"],
                input_expired=bool(row["input_expired"]),
            )
        q = conn.execute("SELECT * FROM feedback_quarantine WHERE feedback_id=?", (feedback_id,)).fetchone()
        if q is not None:
            if q["content_digest"] != digest:
                raise _Refusal(
                    409, "feedback_id_reused", ["this feedback id was used with other content"], digest
                )
            return AppendResult(
                outcome="quarantined",
                feedback_id=feedback_id,
                prediction_id=q["prediction_id"],
                case=q["case_id"],
                replayed=True,
                reason=q["reason"],
                recorded_at=q["recorded_at"],
            )
        return None

    def _quarantine(
        self,
        conn: sqlite3.Connection,
        sub: FeedbackSubmission,
        actor: Actor,
        channel: Channel,
        now: datetime,
        pred: PredictionRef,
        reason: str,
        digest: str,
        content: dict[str, Any],
    ) -> AppendResult:
        at = format_utc(now)
        conn.execute(
            "INSERT INTO feedback_quarantine(feedback_id, prediction_id, case_id, reason, content_digest,"
            " submission_json, actor_id, actor_role, channel, recorded_at, recorded_epoch)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                sub.feedback_id,
                sub.prediction_id,
                pred.case,
                reason,
                digest,
                canonical_bytes(content).decode(),
                actor.actor_id,
                actor.role.value,
                channel,
                at,
                _epoch(now),
            ),
        )
        return AppendResult(
            outcome="quarantined",
            feedback_id=sub.feedback_id,
            prediction_id=sub.prediction_id,
            case=pred.case,
            replayed=False,
            reason=reason,
            recorded_at=at,
        )

    def _check_thread(self, conn: sqlite3.Connection, sub: FeedbackSubmission, digest: str) -> None:
        """One chain per prediction: version k sits between the stored k-1 it corrects and the
        stored k+1 that names it. Anything else could never become part of a complete chain."""
        pid, k = sub.prediction_id, sub.version

        def version_row(version: int) -> sqlite3.Row | None:
            row: sqlite3.Row | None = conn.execute(
                "SELECT feedback_id, corrects FROM feedback_events WHERE prediction_id=? AND version=?",
                (pid, version),
            ).fetchone()
            return row

        if version_row(k) is not None:
            if k == 1:
                raise _Refusal(
                    409,
                    "already_labelled",
                    ["this prediction already has a label; send a correction that names it"],
                    digest,
                )
            raise _Refusal(409, "correction_conflict", ["this version of the label already exists"], digest)
        if sub.corrects is not None:
            base = conn.execute(
                "SELECT prediction_id, version FROM feedback_events WHERE feedback_id=?", (sub.corrects,)
            ).fetchone()
            if base is not None and (base["prediction_id"] != pid or int(base["version"]) + 1 != k):
                raise _Refusal(
                    409,
                    "correction_mismatch",
                    ["a correction names a label of the same prediction and the next version number"],
                    digest,
                )
            previous = version_row(k - 1)
            if previous is not None and previous["feedback_id"] != sub.corrects:
                raise _Refusal(
                    409,
                    "correction_mismatch",
                    [f"version {k - 1} of this prediction's label is another feedback id"],
                    digest,
                )
            rival = conn.execute(
                "SELECT prediction_id FROM feedback_events WHERE corrects=?", (sub.corrects,)
            ).fetchone()
            if rival is not None and rival["prediction_id"] == pid:
                raise _Refusal(
                    409, "correction_conflict", ["the corrected version already has a correction"], digest
                )
            if rival is not None:
                raise _Refusal(
                    409,
                    "feedback_id_reserved",
                    ["a stored correction of another prediction names this corrected feedback id"],
                    digest,
                )
        # a feedback id that a stored correction names belongs to that correction's prediction: it is
        # reserved for it (otherwise that prediction could never complete its chain)
        claimant = conn.execute(
            "SELECT prediction_id FROM feedback_events WHERE corrects=?", (sub.feedback_id,)
        ).fetchone()
        if claimant is not None and claimant["prediction_id"] != pid:
            raise _Refusal(
                409,
                "feedback_id_reserved",
                ["a stored correction of another prediction names this feedback id; use another id"],
                digest,
            )
        successor = version_row(k + 1)
        if successor is not None and successor["corrects"] != sub.feedback_id:
            # a stored later version names another label: this one could never complete the chain
            raise _Refusal(
                409,
                "correction_conflict",
                [f"the stored version {k + 1} of this prediction's label corrects another feedback id"],
                digest,
            )

    def _insert(
        self,
        conn: sqlite3.Connection,
        sub: FeedbackSubmission,
        actor: Actor,
        channel: Channel,
        now: datetime,
        pred: PredictionRef,
        rule: LabelRule,
        label: Any,
        digest: str,
        input_expired: bool,
    ) -> AppendResult:
        human = sub.source in HUMAN_SOURCES
        maturity = "mature" if now >= pred.event_at + rule.delay else "immature"
        try:
            event = FeedbackEvent(
                schema_version="factory.feedback/v1",
                feedback_id=sub.feedback_id,
                prediction_id=sub.prediction_id,
                label=label,
                source=sub.source,
                observed_at=sub.observed_at,
                recorded_at=now,
                reviewer=actor.actor_id if human else None,
                reviewer_role=actor.role if human else None,
                version=sub.version,
                corrects=sub.corrects,
                maturity=maturity,
            )
        except ValidationError:
            raise _Refusal(
                422,
                "invalid_feedback",
                ["the submission cannot form a feedback event (factory.feedback/v1)"],
                digest,
            ) from None
        at = format_utc(now)
        event_digest = event.content_digest()
        conn.execute(
            "INSERT INTO feedback_events(feedback_id, prediction_id, prediction_kind, case_id, release_id,"
            " candidate, prediction_at, prediction_epoch, version, corrects, source, label_json,"
            " unobserved_reason, observed_at, observed_epoch, recorded_at, recorded_epoch, maturity,"
            " input_expired, actor_id, actor_role, channel, content_digest, event_digest, event_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                sub.feedback_id,
                sub.prediction_id,
                pred.kind,
                pred.case,
                pred.release_id,
                pred.candidate,
                format_utc(pred.event_at),
                _epoch(pred.event_at),
                sub.version,
                sub.corrects,
                sub.source,
                canonical_bytes(label).decode(),
                sub.unobserved_reason,
                format_utc(sub.observed_at),
                _epoch(sub.observed_at),
                at,
                _epoch(now),
                maturity,
                int(input_expired),
                actor.actor_id,
                actor.role.value,
                channel,
                digest,
                event_digest,
                canonical_bytes(event).decode(),
            ),
        )
        return AppendResult(
            outcome="recorded",
            feedback_id=sub.feedback_id,
            prediction_id=sub.prediction_id,
            case=pred.case,
            replayed=False,
            version=sub.version,
            maturity=maturity,
            event_digest=event_digest,
            recorded_at=at,
            input_expired=input_expired,
        )

    # ------------------------------------------------------------------ queries

    def versions(self, *, case: str | None = None, as_of: datetime | None = None) -> list[StoredVersion]:
        """Every stored version (of a case; recorded by `as_of`), in arrival order."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM feedback_events WHERE (? IS NULL OR case_id=?)"
                " AND (? IS NULL OR recorded_epoch <= ?) ORDER BY seq",
                (
                    case,
                    case,
                    None if as_of is None else _epoch(as_of),
                    None if as_of is None else _epoch(as_of),
                ),
            ).fetchall()
        return [_row_version(r) for r in rows]

    def threads(self, case: str, as_of: datetime) -> dict[str, Thread]:
        """prediction id -> its label thread as known at `as_of`."""
        by_pred: dict[str, list[StoredVersion]] = {}
        for v in self.versions(case=case, as_of=as_of):
            by_pred.setdefault(v.prediction_id, []).append(v)
        return {p: thread_of(p, vs) for p, vs in by_pred.items()}

    def thread(self, prediction_id: str, as_of: datetime | None = None) -> Thread:
        with self._lock:
            sql = "SELECT * FROM feedback_events WHERE prediction_id=?"
            args: list[Any] = [prediction_id]
            if as_of is not None:
                sql += " AND recorded_epoch <= ?"
                args.append(_epoch(as_of))
            rows = self.conn.execute(sql, args).fetchall()
        return thread_of(prediction_id, [_row_version(r) for r in rows])

    def quarantined(self, case: str | None = None) -> list[dict[str, Any]]:
        """Quarantined submissions: identifiers and reasons (not the label)."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT feedback_id, prediction_id, case_id, reason, recorded_at FROM feedback_quarantine"
                " WHERE (? IS NULL OR case_id=?) ORDER BY seq",
                (case, case),
            ).fetchall()
        return [dict(r) for r in rows]

    def refusals(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT code, status, feedback_id, prediction_id, actor_id, actor_role, channel,"
                " content_digest FROM feedback_refusals ORDER BY seq"
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ coverage decisions

    def _record_coverage_decision(
        self, case: str, policy: CoveragePolicy, actor: Actor, *, reason: str, now: datetime
    ) -> CoverageDecision:
        """Write a coverage decision. Only `FeedbackIntake.decide_coverage` calls this, after it has
        authenticated a token, checked the role and the kill switch, and validated the request: a
        decision is never taken from a bare `Actor`. (Same-UID code can still call it or write the
        table directly: native-profile logical separation, docs/design/10-security.md.)"""
        if actor.role not in COVERAGE_ROLES:  # re-checked here as well
            raise ValueError(f"role {actor.role.value} may not decide the coverage policy")
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO feedback_coverage_decisions(case_id, min_coverage, min_labels, actor_id,"
                " actor_role, reason, decided_at, decided_epoch) VALUES (?,?,?,?,?,?,?,?)",
                (
                    case,
                    float(policy.min_coverage),
                    int(policy.min_labels),
                    actor.actor_id,
                    actor.role.value,
                    reason.strip(),
                    format_utc(now),
                    _epoch(now),
                ),
            )
            seq = int(cur.lastrowid or 0)
        return CoverageDecision(
            case,
            seq,
            float(policy.min_coverage),
            int(policy.min_labels),
            actor.actor_id,
            actor.role.value,
            now,
        )

    def coverage_decision(self, case: str) -> CoverageDecision | None:
        """The case's current decision (the latest recorded at or before now), or None."""
        with self._lock:
            r = self.conn.execute(
                "SELECT * FROM feedback_coverage_decisions WHERE case_id=? AND decided_epoch <= ?"
                " ORDER BY seq DESC LIMIT 1",
                (case, _epoch(self.now())),
            ).fetchone()
        if r is None:
            return None
        return CoverageDecision(
            r["case_id"],
            int(r["seq"]),
            float(r["min_coverage"]),
            int(r["min_labels"]),
            r["actor_id"],
            r["actor_role"],
            datetime.fromtimestamp(float(r["decided_epoch"]), UTC),
        )

    def provenance(self, case: str, policy: CoveragePolicy) -> dict[str, Any]:
        """Whether `policy` is the case's current recorded human decision (`approved`) or the caller's."""
        decision = self.coverage_decision(case)
        approved = decision is not None and (decision.min_coverage, decision.min_labels) == (
            float(policy.min_coverage),
            int(policy.min_labels),
        )
        return {
            "min_coverage": policy.min_coverage,
            "min_labels": policy.min_labels,
            "approved": approved,
            "source": "recorded human decision"
            if approved
            else "given by the caller (not a recorded decision)",
            "decision": decision.as_dict() if decision is not None else None,
        }

    # ------------------------------------------------------------------ input bindings

    def bind_input(
        self,
        prediction_id: str,
        *,
        split: str,
        row_id: str,
        split_manifest: str,
        record: dict[str, Any],
        bound_by: str,
        now: datetime,
    ) -> None:
        """Record that the prediction's input was built from a train/dev row. Checked: the prediction
        is an `ok` online prediction and its keyed input digest is the digest of `record` under the
        record-digest key named by the event (the operator-side key holder, ADR-0047). Idempotent."""
        from mlops_factory.serving.records import RecordDigester

        from .predictions import key_id_of

        if split not in ("train", "dev"):
            raise ValueError("only train and dev rows can be bound (never the acceptance holdout)")
        pred = self.prediction(prediction_id)
        if pred is None or pred.state != "ok" or pred.kind != "online":
            raise ValueError("only a recorded ok online prediction can be bound to a source row")
        key_id = key_id_of(pred.input_uri)
        if key_id is None or pred.input_digest is None:
            raise ValueError("the prediction carries no keyed input digest")
        digest = RecordDigester.for_key_id(self.paths, key_id).record_digest(record)
        if digest != pred.input_digest:
            raise ValueError("the row's request is not the recorded input of this prediction")
        with self._tx() as conn:
            row = conn.execute(
                "SELECT split, row_id FROM feedback_inputs WHERE prediction_id=?", (prediction_id,)
            ).fetchone()
            if row is not None:
                if (row["split"], row["row_id"]) != (split, row_id):
                    raise ValueError("the prediction is already bound to another row")
                return
            conn.execute(
                "INSERT INTO feedback_inputs(prediction_id, case_id, split, row_id, split_manifest,"
                " record_digest, bound_by, bound_at) VALUES (?,?,?,?,?,?,?,?)",
                (prediction_id, pred.case, split, row_id, split_manifest, digest, bound_by, format_utc(now)),
            )

    def bindings(self, case: str) -> dict[str, dict[str, str]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT prediction_id, split, row_id, split_manifest FROM feedback_inputs WHERE case_id=?",
                (case,),
            ).fetchall()
        return {
            r["prediction_id"]: {
                "split": r["split"],
                "row_id": r["row_id"],
                "split_manifest": r["split_manifest"],
            }
            for r in rows
        }


class _Refusal(Exception):
    def __init__(self, status: int, code: str, reasons: list[str], digest: str | None = None) -> None:
        super().__init__(code)
        self.status, self.code, self.reasons, self.digest = status, code, reasons, digest
