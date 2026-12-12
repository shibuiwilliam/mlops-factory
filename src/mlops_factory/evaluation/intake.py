"""Acceptance intake ledger (G02, ADR-0024; table `evaluation_intake`, migration 0004).

Rules, each enforced inside one `BEGIN IMMEDIATE` transaction and backed by SQLite constraints:

- **One logical evaluation per (candidate digest, evaluation-contract digest).** A resend of the
  same pair returns the existing row (and its report once completed); a resend that names another
  baseline is a conflict. A new contract version is a new logical evaluation and a new query.
- **At most 2 per improvement request** (`request_seq` 1..2, or the contract's lower value). A
  request id must be an `Identifier` (lower case, no spaces), so 'REQ-1' or ' req-1' are not new
  requests. When the W01 `requests` table knows the request, its case must match and its state
  must be `Frozen` or `Evaluating`; an id it does not know is admitted and recorded as such.
- **At most 10 cumulative per holdout** (`holdout_seq` 1..10, or the contract's lower value). The
  holdout is identified by its rows (`holdout_identity`), not by a request, a contract or a split
  manifest, so recreating any of them does not reset the count. A slot is consumed at admission,
  whatever the outcome (refused evaluations included). The identity is computed from the case's
  *holdout name* (`caseids.holdout_case`: the old name, for either name of a built-in case), so renaming
  a case to `<case>_demo` (M20, ADR-0086) keeps its holdout, the count of its used slots and the cap.
- **The evaluator is pinned per holdout.** The first admission on a holdout pins its evaluator
  digest (W03 `flags`, name `evaluator_pin:<holdout>`); a later admission or evaluation under
  another digest is refused (`evaluator_changed`) until an evaluation_owner re-pins it through the
  policy's `change_evaluator` operation (`repin`, called by `acceptance.repin_evaluator`). The
  evaluator is also registered per request: a change detected for a request taints it, and its
  reports are no longer current evidence even after the evaluator is restored (X19).
- **One run at a time, recovery is not a new query.** `start` takes a lease (W04 `leases`, name
  `evaluation:<intake id>`) with an owner token; a second caller is refused (`in_progress`) while
  the holder's process lives and its lease has not expired. An evaluation whose holder crashed
  stays `running`; the next caller takes the lease over and runs it again on the same row
  (`attempts` + 1, no slot). After `MAX_ATTEMPTS` the evaluation is refused (`attempts_exhausted`).
  Completion and refusal require the caller's token, so a run that lost its lease cannot finish.

States: `admitted -> running -> completed | refused`; `completed` and `refused` are final
(triggers). Every admission, refusal, pin, start, recovery and completion appends an audit event to
the W01 hash chain in the same transaction.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import psutil

from mlops_factory.canonical import canonical_bytes, digest_json
from mlops_factory.caseids import CaseIdError, holdout_case
from mlops_factory.control.db import write_tx
from mlops_factory.control.ledger import Ledger, LedgerError

REQUEST_CAP = 2
HOLDOUT_CAP = 10
MAX_ATTEMPTS = 3
LEASE_SECONDS = 900.0  # the development loop's 15 minutes; renewed after every batch
ENTITY = "evaluation"
STATES = ("admitted", "running", "completed", "refused")
PIN_PREFIX = "evaluator_pin:"
LEASE_PREFIX = "evaluation:"
REQUEST_ID = re.compile(r"^[a-z0-9][a-z0-9_.:\-]{0,127}$")  # contracts.base.Identifier
EVALUABLE_REQUEST_STATES = frozenset({"Frozen", "Evaluating"})


class EvaluationRefused(LedgerError):
    """An admission or an evaluation was refused. `reason` is a stable code, `detail` holds counts
    and digests only (never rows, labels or per-row results)."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"evaluation refused ({reason}): {detail}")
        self.reason = reason
        self.detail = detail
        self.audited = False  # True once the refusal is in the W01 audit chain


class IntakeConflict(EvaluationRefused):
    """The same logical evaluation was resent with different terms (e.g. another baseline)."""

    def __init__(self, detail: str) -> None:
        super().__init__("conflict", detail)


class EvaluationInProgress(EvaluationRefused):
    """Another live caller holds the run lease; the evaluation itself is unchanged."""

    def __init__(self, detail: str) -> None:
        super().__init__("in_progress", detail)


class LeaseLost(EvaluationRefused):
    """This run's lease was taken over; it must stop without completing or refusing."""

    def __init__(self, detail: str) -> None:
        super().__init__("lease_lost", detail)


class HoldoutCaseRefused(EvaluationRefused, CaseIdError):
    """The case of a holdout is not a built-in case (a corrupt record, a typo): a refusal with the reason
    `case_not_supported`, so a caller that handles `EvaluationRefused` refuses cleanly. It is also a
    `CaseIdError` (a `ValueError`) for callers that ask `holdout_identity` directly."""

    def __init__(self, detail: str) -> None:
        super().__init__("case_not_supported", detail)


# How the case enters the identity (evaluator change of M20/V14). It is part of the evaluator's source, so it
# is covered by the evaluator digest, and the audit event of a re-freeze records it (`approval.refreeze`).
HOLDOUT_CASE_RULE = "factory.holdout-case/v1: the old name of a built-in case, for either of its names"
HOLDOUT_KIND = "factory.holdout/v1"  # the digest's own `kind`: unchanged, so old identities stay as they were


def holdout_identity(case: str, row_ids: Sequence[str]) -> str:
    """The identity of a holdout: its case and the set of its row ids.

    The case enters as `caseids.holdout_case(case)`, the name the holdout was first identified by: for a
    case that was renamed (`anomaly` -> `anomaly_demo`) either name gives the same identity, so the count of
    used candidates and the cap of 10 carry over (ADR-0086 decision 2). For today's names the value is what
    it always was. A name that is not a built-in case raises `HoldoutCaseRefused` (an `EvaluationRefused`,
    reason `case_not_supported`, and a `caseids.CaseIdError`): no adapter evaluates such a case, and the
    name must not turn into a new holdout.

    Recreating the split manifest, the request or the evaluation contract leaves it unchanged; a
    holdout with other rows is a new holdout (a human data/evaluation decision)."""
    try:
        name = holdout_case(case)
    except CaseIdError as exc:
        raise HoldoutCaseRefused(str(exc)) from exc
    ids = sorted(str(r) for r in row_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("holdout row ids must be unique")
    return digest_json({"case": name, "row_ids": ids, "kind": HOLDOUT_KIND})


def valid_request_id(request_id: object) -> bool:
    return isinstance(request_id, str) and REQUEST_ID.fullmatch(request_id) is not None


@dataclass(frozen=True)
class IntakeRecord:
    intake_id: str
    candidate: str
    evaluation_contract: str
    case: str
    request_id: str
    holdout: str
    holdout_seq: int
    request_seq: int
    baseline: str | None
    evaluator: str
    inputs: dict[str, Any]
    state: str
    version: int
    attempts: int
    report: str | None
    verdict: str | None
    refusal: str | None
    outcome: dict[str, Any] | None
    admitted_at: str
    updated_at: str

    @staticmethod
    def from_row(r: sqlite3.Row) -> IntakeRecord:
        return IntakeRecord(
            intake_id=r["intake_id"],
            candidate=r["candidate"],
            evaluation_contract=r["evaluation_contract"],
            case=r["case_id"],
            request_id=r["request_id"],
            holdout=r["holdout"],
            holdout_seq=r["holdout_seq"],
            request_seq=r["request_seq"],
            baseline=r["baseline_candidate"],
            evaluator=r["evaluator"],
            inputs=json.loads(r["inputs_json"]),
            state=r["state"],
            version=r["version"],
            attempts=r["attempts"],
            report=r["report"],
            verdict=r["verdict"],
            refusal=r["refusal"],
            outcome=json.loads(r["outcome_json"]) if r["outcome_json"] else None,
            admitted_at=r["admitted_at"],
            updated_at=r["updated_at"],
        )


@dataclass(frozen=True)
class Admission:
    record: IntakeRecord
    created: bool  # False: a resend of an existing logical evaluation (no new query)


@dataclass(frozen=True)
class Registration:
    request_id: str
    evaluator: str
    state: str
    detail: str | None


@dataclass(frozen=True)
class Pin:
    holdout: str
    evaluator: str
    set_by: str
    reason: str


def _json(value: Mapping[str, Any]) -> str:
    return canonical_bytes(dict(value)).decode()


def _holder_alive(pid: int, create_time: float) -> bool:
    try:
        return abs(psutil.Process(pid).create_time() - create_time) < 0.05
    except psutil.Error:
        return False


class Intake:
    def __init__(self, ledger: Ledger, *, clock: Callable[[], float] = time.time) -> None:
        self.ledger = ledger
        self.conn = ledger.conn
        self.clock = clock

    # ------------------------------------------------------------------ reads

    def get(self, intake_id: str) -> IntakeRecord:
        row = self.conn.execute("SELECT * FROM evaluation_intake WHERE intake_id=?", (intake_id,)).fetchone()
        if row is None:
            raise LedgerError(f"unknown evaluation intake {intake_id}")
        return IntakeRecord.from_row(row)

    def find(self, candidate: str, evaluation_contract: str) -> IntakeRecord | None:
        row = self.conn.execute(
            "SELECT * FROM evaluation_intake WHERE candidate=? AND evaluation_contract=?",
            (candidate, evaluation_contract),
        ).fetchone()
        return IntakeRecord.from_row(row) if row else None

    def records(
        self,
        *,
        holdout: str | None = None,
        request_id: str | None = None,
        cases: Sequence[str] | None = None,
    ) -> list[IntakeRecord]:
        q = "SELECT * FROM evaluation_intake WHERE 1=1"
        args: list[str] = []
        if holdout is not None:
            q, args = q + " AND holdout=?", [*args, holdout]
        if request_id is not None:
            q, args = q + " AND request_id=?", [*args, request_id]
        if cases is not None:
            q, args = q + " AND case_id IN (" + ",".join("?" for _ in cases) + ")", [*args, *cases]
        rows = self.conn.execute(q + " ORDER BY admitted_at, holdout_seq", args).fetchall()
        return [IntakeRecord.from_row(r) for r in rows]

    def holdout_count(self, holdout: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM evaluation_intake WHERE holdout=?", (holdout,)
        ).fetchone()
        return int(row[0])

    def request_count(self, request_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM evaluation_intake WHERE request_id=?", (request_id,)
        ).fetchone()
        return int(row[0])

    def registration(self, request_id: str) -> Registration | None:
        row = self.conn.execute(
            "SELECT * FROM evaluator_registrations WHERE request_id=?", (request_id,)
        ).fetchone()
        if row is None:
            return None
        return Registration(row["request_id"], row["evaluator"], row["state"], row["detail"])

    def pin(self, holdout: str) -> Pin | None:
        row = self.conn.execute("SELECT * FROM flags WHERE name=?", (PIN_PREFIX + holdout,)).fetchone()
        if row is None:
            return None
        return Pin(holdout, row["value"], row["set_by"], row["reason"])

    # ------------------------------------------------------------------ admission

    def resend(
        self, candidate: str, evaluation_contract: str, baseline: str | None, *, actor: str
    ) -> Admission | None:
        """The existing logical evaluation for this pair (audited as a resend), or None."""
        with write_tx(self.conn):
            existing = self.find(candidate, evaluation_contract)
            if existing is None:
                return None
            if existing.baseline != baseline:
                raise IntakeConflict(
                    f"{candidate} under contract {evaluation_contract} was admitted with baseline "
                    f"{existing.baseline}, not {baseline}"
                )
            self.ledger._append_event(
                ENTITY, existing.intake_id, "resent", actor, detail={"state": existing.state}
            )
            return Admission(existing, False)

    def _request_problem(self, request_id: str, case: str) -> EvaluationRefused | None:
        row = self.conn.execute(
            "SELECT case_id, state FROM requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if row is None:
            return None
        if row["case_id"] != case:
            return EvaluationRefused(
                "request_mismatch", f"request {request_id} is for case {row['case_id']}, not {case}"
            )
        if row["state"] not in EVALUABLE_REQUEST_STATES:
            return EvaluationRefused(
                "request_state",
                f"request {request_id} is {row['state']}; acceptance needs "
                f"{sorted(EVALUABLE_REQUEST_STATES)}",
            )
        return None

    def admit(
        self,
        *,
        candidate: str,
        evaluation_contract: str,
        case: str,
        request_id: str,
        holdout: str,
        baseline: str | None,
        evaluator: str,
        inputs: Mapping[str, Any],
        max_per_request: int = REQUEST_CAP,
        max_per_holdout: int = HOLDOUT_CAP,
        actor: str,
    ) -> Admission:
        """Admit one logical evaluation, or return the existing one for the same pair.

        Raises `EvaluationRefused` (`invalid_request_id`, `request_mismatch`, `request_state`,
        `request_tainted`, `evaluator_changed`, `holdout_limit`, `request_limit`) or
        `IntakeConflict`; every refusal is audited."""
        if not valid_request_id(request_id):
            raise EvaluationRefused(
                "invalid_request_id", "a request id is lower case [a-z0-9][a-z0-9_.:-]* (at most 128)"
            )
        per_request = min(int(max_per_request), REQUEST_CAP)
        per_holdout = min(int(max_per_holdout), HOLDOUT_CAP)
        refusal: EvaluationRefused | None = None
        with write_tx(self.conn):
            existing = self.find(candidate, evaluation_contract)
            if existing is not None:
                if existing.baseline != baseline:
                    raise IntakeConflict(
                        f"{candidate} under contract {evaluation_contract} was admitted with baseline "
                        f"{existing.baseline}, not {baseline}"
                    )
                self.ledger._append_event(
                    ENTITY, existing.intake_id, "resent", actor, detail={"state": existing.state}
                )
                return Admission(existing, False)
            reg = self.registration(request_id)
            pin = self.pin(holdout)
            used_holdout = self.holdout_count(holdout)
            used_request = self.request_count(request_id)
            registered = self.conn.execute(
                "SELECT 1 FROM requests WHERE request_id=?", (request_id,)
            ).fetchone()
            if (problem := self._request_problem(request_id, case)) is not None:
                refusal = problem
            elif reg is not None and reg.state == "tainted":
                refusal = EvaluationRefused(
                    "request_tainted",
                    f"request {request_id}: the evaluator changed during this request ({reg.detail}); "
                    "start a new request with the pinned evaluator",
                )
            elif pin is not None and pin.evaluator != evaluator:
                detail = f"holdout {holdout} is pinned to evaluator {pin.evaluator}, live {evaluator}"
                self._taint_in_tx(request_id, detail, actor)
                refusal = EvaluationRefused(
                    "evaluator_changed",
                    f"{detail}; an evaluation_owner must re-pin it (change_evaluator) before it is used",
                )
            elif reg is not None and reg.evaluator != evaluator:
                detail = f"registered {reg.evaluator}, live {evaluator}"
                self._taint_in_tx(request_id, detail, actor)
                refusal = EvaluationRefused(
                    "evaluator_changed",
                    f"request {request_id}: evaluator changed during the trial ({detail})",
                )
            elif used_holdout >= per_holdout:
                refusal = EvaluationRefused(
                    "holdout_limit",
                    f"holdout {holdout} has already been queried by {used_holdout} candidate evaluations "
                    f"(limit {per_holdout}); a new independent holdout needs a human evaluation design",
                )
            elif used_request >= per_request:
                refusal = EvaluationRefused(
                    "request_limit",
                    f"request {request_id} already has {used_request} candidate evaluations "
                    f"(limit {per_request})",
                )
            if refusal is not None:
                self.ledger._append_event(
                    ENTITY,
                    candidate,
                    "admission_refused",
                    actor,
                    detail={
                        "reason": refusal.reason,
                        "request_id": request_id,
                        "holdout": holdout,
                        "evaluation_contract": evaluation_contract,
                        "evaluator": evaluator,
                        "holdout_used": used_holdout,
                        "request_used": used_request,
                    },
                )
            else:
                now = self.ledger.now()
                if pin is None:
                    self._set_pin_in_tx(holdout, evaluator, actor, "first admission on this holdout")
                if reg is None:
                    self.conn.execute(
                        "INSERT INTO evaluator_registrations(request_id, evaluator, state, detail,"
                        " registered_at, updated_at) VALUES (?,?, 'active', NULL, ?,?)",
                        (request_id, evaluator, now, now),
                    )
                    self.ledger._append_event(
                        "request", request_id, "evaluator_registered", actor, detail={"evaluator": evaluator}
                    )
                intake_id = "eval-" + uuid.uuid4().hex[:16]
                stored = {**inputs, "request_registered": registered is not None}
                self.conn.execute(
                    "INSERT INTO evaluation_intake(intake_id, candidate, evaluation_contract, case_id,"
                    " request_id, holdout, holdout_seq, request_seq, baseline_candidate, evaluator,"
                    " inputs_json, state, version, attempts, admitted_at, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?, 'admitted', 0, 0, ?,?)",
                    (
                        intake_id,
                        candidate,
                        evaluation_contract,
                        case,
                        request_id,
                        holdout,
                        used_holdout + 1,
                        used_request + 1,
                        baseline,
                        evaluator,
                        _json(stored),
                        now,
                        now,
                    ),
                )
                self.ledger._append_event(
                    ENTITY,
                    intake_id,
                    "admitted",
                    actor,
                    to_state="admitted",
                    detail={
                        "candidate": candidate,
                        "evaluation_contract": evaluation_contract,
                        "request_id": request_id,
                        "holdout": holdout,
                        "holdout_seq": used_holdout + 1,
                        "request_seq": used_request + 1,
                        "baseline": baseline,
                        "evaluator": evaluator,
                    },
                )
                return Admission(self.get(intake_id), True)
        assert refusal is not None
        refusal.audited = True
        raise refusal

    # ------------------------------------------------------------------ evaluator pins

    def _set_pin_in_tx(self, holdout: str, evaluator: str, actor: str, reason: str) -> None:
        previous = self.pin(holdout)
        self.conn.execute(
            "INSERT INTO flags(name, value, set_by, reason, updated_at) VALUES (?,?,?,?,?)"
            " ON CONFLICT(name) DO UPDATE SET value=excluded.value, set_by=excluded.set_by,"
            " reason=excluded.reason, updated_at=excluded.updated_at",
            (PIN_PREFIX + holdout, evaluator, actor, reason, self.ledger.now()),
        )
        self.ledger._append_event(
            "holdout",
            holdout,
            "evaluator_repinned" if previous is not None else "evaluator_pinned",
            actor,
            detail={
                "evaluator": evaluator,
                "previous": previous.evaluator if previous else None,
                "reason": reason,
            },
        )

    def refreeze(
        self, holdout: str, evaluator: str, *, actor: str, reason: str, detail: Mapping[str, Any]
    ) -> tuple[Pin | None, bool]:
        """Re-pin a holdout after the independent recomputation of its identity matched (`approval.refreeze`).

        One transaction appends `holdout_refrozen` (the facts the person's decision rests on: no rows, no
        labels) and re-pins like `repin`. Nothing already recorded is changed: the intake rows and the
        reports stay as they were, and the previous pin is kept in the audit chain. The caller has
        authenticated a person whose role the policy lists for `change_evaluator`.

        The pin and the holdout's records are read again inside the transaction (another caller may have
        re-pinned since the caller looked): when the pin already is `evaluator`, or no evaluation was
        admitted on the holdout, nothing is written. Returns (the pin now, whether this call re-pinned)."""
        with write_tx(self.conn):
            previous = self.pin(holdout)
            if self.holdout_count(holdout) == 0 or (previous is not None and previous.evaluator == evaluator):
                return previous, False
            self.ledger._append_event(
                "holdout",
                holdout,
                "holdout_refrozen",
                actor,
                detail={
                    **dict(detail),
                    "evaluator": evaluator,
                    "previous": previous.evaluator if previous else None,
                },
            )
            self._set_pin_in_tx(holdout, evaluator, actor, reason)
        pin = self.pin(holdout)
        assert pin is not None
        return pin, True

    def repin(self, holdout: str, evaluator: str, *, actor: str, reason: str) -> Pin:
        """Re-pin a holdout's evaluator. Callers must have the policy's `change_evaluator` decision
        (`acceptance.repin_evaluator` does); this method only records it."""
        with write_tx(self.conn):
            self._set_pin_in_tx(holdout, evaluator, actor, reason)
        pin = self.pin(holdout)
        assert pin is not None
        return pin

    # ------------------------------------------------------------------ run lease and lifecycle

    def _lease_name(self, intake_id: str) -> str:
        return LEASE_PREFIX + intake_id

    def _lease_held_by_other(self, intake_id: str, token: str) -> str | None:
        row = self.conn.execute(
            "SELECT * FROM leases WHERE name=?", (self._lease_name(intake_id),)
        ).fetchone()
        if row is None or row["owner"] == token:
            return None
        if row["expires_at"] > self.clock() and _holder_alive(row["pid"], row["pid_create_time"]):
            return f"{intake_id} is being evaluated by another caller (pid {row['pid']})"
        return None

    def start(
        self, intake_id: str, *, token: str, actor: str, lease_seconds: float = LEASE_SECONDS
    ) -> IntakeRecord:
        """Take the run lease and claim one more attempt of an admitted (or crashed) evaluation."""
        exhausted: EvaluationRefused | None = None
        with write_tx(self.conn):
            rec = self.get(intake_id)
            if rec.state not in ("admitted", "running"):
                raise LedgerError(f"{intake_id} is {rec.state}; it cannot be started again")
            held = self._lease_held_by_other(intake_id, token)
            if held is not None:
                raise EvaluationInProgress(held)
            if rec.attempts >= MAX_ATTEMPTS:
                exhausted = EvaluationRefused(
                    "attempts_exhausted",
                    f"{intake_id} already ran {rec.attempts} times (limit {MAX_ATTEMPTS})",
                )
                self._refuse_in_tx(rec, exhausted.reason, exhausted.detail, actor)
            else:
                me = psutil.Process(os.getpid())
                self.conn.execute(
                    "INSERT INTO leases(name, owner, pid, pid_create_time, expires_at, updated_at)"
                    " VALUES (?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET owner=excluded.owner,"
                    " pid=excluded.pid, pid_create_time=excluded.pid_create_time,"
                    " expires_at=excluded.expires_at, updated_at=excluded.updated_at",
                    (
                        self._lease_name(intake_id),
                        token,
                        me.pid,
                        me.create_time(),
                        self.clock() + lease_seconds,
                        self.ledger.now(),
                    ),
                )
                cur = self.conn.execute(
                    "UPDATE evaluation_intake SET state='running', attempts=attempts+1, version=version+1,"
                    " updated_at=? WHERE intake_id=? AND version=?",
                    (self.ledger.now(), intake_id, rec.version),
                )
                if cur.rowcount != 1:
                    raise LedgerError(f"{intake_id} changed concurrently")
                recovery = rec.state == "running"
                self.ledger._append_event(
                    ENTITY,
                    intake_id,
                    "recovery_rerun" if recovery else "started",
                    actor,
                    from_state=rec.state,
                    to_state="running",
                    detail={"attempt": rec.attempts + 1, "recovery": recovery},
                )
        if exhausted is not None:
            raise exhausted
        return self.get(intake_id)

    def renew(self, intake_id: str, *, token: str, lease_seconds: float = LEASE_SECONDS) -> None:
        with write_tx(self.conn):
            cur = self.conn.execute(
                "UPDATE leases SET expires_at=?, updated_at=? WHERE name=? AND owner=?",
                (self.clock() + lease_seconds, self.ledger.now(), self._lease_name(intake_id), token),
            )
            if cur.rowcount != 1:
                raise LeaseLost(f"the run lease of {intake_id} was taken over")

    def release(self, intake_id: str, *, token: str) -> None:
        with write_tx(self.conn):
            self.conn.execute(
                "DELETE FROM leases WHERE name=? AND owner=?", (self._lease_name(intake_id), token)
            )

    def _owns(self, intake_id: str, token: str) -> bool:
        row = self.conn.execute(
            "SELECT owner FROM leases WHERE name=?", (self._lease_name(intake_id),)
        ).fetchone()
        return row is not None and row["owner"] == token

    def complete(
        self, intake_id: str, *, token: str, report: str, verdict: str, outcome: Mapping[str, Any], actor: str
    ) -> IntakeRecord:
        with write_tx(self.conn):
            rec = self.get(intake_id)
            if rec.state == "completed":
                if rec.report != report:
                    raise LedgerError(f"{intake_id} already completed with report {rec.report}, not {report}")
                return rec
            if rec.state != "running":
                raise LedgerError(f"{intake_id} is {rec.state}; only a running evaluation completes")
            if not self._owns(intake_id, token):
                raise LeaseLost(f"the run lease of {intake_id} was taken over before completion")
            self.conn.execute(
                "UPDATE evaluation_intake SET state='completed', report=?, verdict=?, outcome_json=?,"
                " version=version+1, updated_at=? WHERE intake_id=? AND version=?",
                (report, verdict, _json(outcome), self.ledger.now(), intake_id, rec.version),
            )
            self.conn.execute("DELETE FROM leases WHERE name=?", (self._lease_name(intake_id),))
            self.ledger._append_event(
                ENTITY,
                intake_id,
                "completed",
                actor,
                from_state="running",
                to_state="completed",
                detail={"report": report, "verdict": verdict, "attempt": rec.attempts},
            )
            return self.get(intake_id)

    def _refuse_in_tx(self, rec: IntakeRecord, reason: str, detail: str, actor: str) -> None:
        self.conn.execute(
            "UPDATE evaluation_intake SET state='refused', refusal=?, outcome_json=?, version=version+1,"
            " updated_at=? WHERE intake_id=? AND version=?",
            (
                reason,
                _json({"reason": reason, "detail": detail}),
                self.ledger.now(),
                rec.intake_id,
                rec.version,
            ),
        )
        self.conn.execute("DELETE FROM leases WHERE name=?", (self._lease_name(rec.intake_id),))
        self.ledger._append_event(
            ENTITY,
            rec.intake_id,
            "refused",
            actor,
            from_state=rec.state,
            to_state="refused",
            detail={"reason": reason},
        )

    def refuse(
        self, intake_id: str, *, reason: str, detail: str, actor: str, token: str | None = None
    ) -> IntakeRecord:
        """Make an evaluation final as refused (the slot stays consumed). With `token`, only while
        this caller still holds the run lease."""
        with write_tx(self.conn):
            rec = self.get(intake_id)
            if rec.state in ("completed", "refused"):
                return rec
            if token is not None and rec.state == "running" and not self._owns(intake_id, token):
                raise LeaseLost(f"the run lease of {intake_id} was taken over before the refusal")
            self._refuse_in_tx(rec, reason, detail, actor)
            return self.get(intake_id)

    def note(self, intake_id: str, kind: str, *, actor: str, **detail: Any) -> None:
        """An audit event about an evaluation that does not change its state."""
        with write_tx(self.conn):
            self.ledger._append_event(ENTITY, intake_id, kind, actor, detail=detail)

    # ------------------------------------------------------------------ evaluator registration

    def _taint_in_tx(self, request_id: str, detail: str, actor: str) -> None:
        reg = self.registration(request_id)
        if reg is None or reg.state == "tainted":
            return
        self.conn.execute(
            "UPDATE evaluator_registrations SET state='tainted', detail=?, updated_at=? WHERE request_id=?",
            (detail, self.ledger.now(), request_id),
        )
        self.ledger._append_event(
            "request", request_id, "evaluator_changed", actor, detail={"detail": detail}
        )

    def taint(self, request_id: str, detail: str, *, actor: str) -> None:
        with write_tx(self.conn):
            self._taint_in_tx(request_id, detail, actor)
