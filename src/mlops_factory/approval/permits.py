"""Release permits: issue, revoke and the deploy-time check (G03, ADR-0027).

A permit (`contracts.manifests.ReleasePermit`) binds one candidate digest, the digest of its
passing evaluation report, the target, the release expected to be current (None for the first
release) and an expiry. Only a human with the operator token of a role the policy allows may
issue it; the agent's and the service's tokens are refused by `Approver` and by `policy.decide`.

Issue re-checks, at issue time: the report loads (digest re-checked) with verdict `pass` for this
candidate; the candidate bundle re-hashes (`verify_candidate`); no case contract has an `unknown`
that blocks `approve_release`; the candidate's and the report's contract versions are still the
current ones; the report is current acceptance evidence by G02's `evidence_problems` (the recorded
outcome of the intake, live evaluator, current contract, intact bundles; a report file written with
`save_report` alone is refused); the release that is current now is the expected one; and the
reviewer confirmed the digest of a review packet (candidate, evaluation, Model Card, rollback
target) that was presented and is unchanged. The expiry comes from the human's standing settings
for the case, which are set once (versioned and audited) and not asked again.

`check_permit` is what the release controller (S05) calls before it switches a route. It refuses
an unknown, altered, revoked, not-yet-valid or expired permit, a candidate / report / target that
differs from the permit, a current release other than the expected one (an old baseline's permit
or a concurrent release), a report that no longer loads or passes, a changed evaluation contract,
a candidate whose bundle no longer verifies, evidence that `evidence_problems` no longer accepts
(e.g. after an evaluator change), and an active kill switch. Every decision is
recorded in the approval audit with its reasons and the digests involved.

Resending the same issue request (same idempotency key, same content, same actor) returns the
existing permit; the same key with other content is refused (409). A revocation is final.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, ClassVar, Literal, NoReturn

from pydantic import Field, StringConstraints, ValidationError, model_validator

from mlops_factory.canonical import canonical_bytes, digest_json, format_utc, loads_strict
from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    Operation,
    PosFloat,
    RecordCaseId,
    UtcDateTime,
)
from mlops_factory.contracts.contracts import AutonomyContract, EvaluationContract
from mlops_factory.contracts.manifests import Approver, ReleasePermit, ReleaseTarget
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.db import connect, migrate, write_tx
from mlops_factory.interfaces.evaluation import ReportStoreError, load_report
from mlops_factory.lineage.docs import DocStore, LineageError
from mlops_factory.lineage.freeze import load_candidate, verify_candidate
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import (
    ActorClaim,
    Decision,
    OperationRequest,
    PolicyContext,
    decide,
    load_case_contracts,
    load_policy,
)
from mlops_factory.policy.model import OperationPolicy

from .audit import AuditEntry, AuditTrail, clip
from .review import ModelCardSource, ReviewPacket, build_review, stale_evidence
from .tokens import TokenHashes, identify

PERMIT_SCHEMA = "factory.permit/v1"
MAX_EXPIRY_HOURS = 168.0  # a permit is a short-lived, per-candidate decision (ADR-0027)
STOP_FLAG = "stop"  # control/budget.py kill switch
RELEASE_DECISION = "release-permits"  # autonomy contract human decision owning release permits

IdempotencyKey = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:\-]{7,127}$")]
CurrentRelease = Callable[[str], str | None]
"""case -> the release id that serves the case now (None before the first release)."""


# ----------------------------------------------------------------------------- errors


class ApprovalError(RuntimeError):
    status: ClassVar[int] = 400
    code: ClassVar[str] = "approval_error"

    def __init__(self, message: str, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.reasons: tuple[str, ...] = tuple(reasons) or (message,)


class Unauthenticated(ApprovalError):
    status, code = 401, "unauthenticated"


class Forbidden(ApprovalError):
    status, code = 403, "forbidden"


class NotFound(ApprovalError):
    status, code = 404, "not_found"


class IdempotencyConflict(ApprovalError):
    status, code = 409, "idempotency_conflict"


class InvalidRequest(ApprovalError):
    status, code = 422, "invalid_request"


class PermitRefused(ApprovalError):
    status, code = 422, "permit_refused"


class SettingsRequired(PermitRefused):
    code = "settings_required"


# ----------------------------------------------------------------------------- documents


class PermitRequest(FactoryModel):
    """What the human confirms. `review` is the digest of the review packet they were shown."""

    schema_version: Literal["factory.permit-request/v1"] = "factory.permit-request/v1"
    idempotency_key: IdempotencyKey
    candidate: Digest
    evaluation_report: Digest
    target: ReleaseTarget
    expected_current_release: Identifier | None
    review: Digest
    expiry_hours: PosFloat | None = None  # None: the standing default for the case


class StandingSettings(FactoryModel):
    """The human's standing release settings for one case (set once, versioned, audited)."""

    schema_version: Literal["factory.approval.settings/v1"] = "factory.approval.settings/v1"
    case: RecordCaseId
    default_expiry_hours: PosFloat
    max_expiry_hours: PosFloat
    allowed_environments: Annotated[list[Literal["local"]], Field(min_length=1)] = ["local"]
    decided_by: Approver
    decided_at: UtcDateTime
    autonomy_contract: Digest  # the autonomy contract version the settings were decided under

    @model_validator(mode="after")
    def _bounds(self) -> StandingSettings:
        if self.default_expiry_hours > self.max_expiry_hours:
            raise ValueError("the default expiry exceeds the maximum expiry")
        if self.max_expiry_hours > MAX_EXPIRY_HOURS:
            raise ValueError(f"permits expire within {MAX_EXPIRY_HOURS:g} hours at most")
        return self

    def values(self) -> dict[str, Any]:
        return {
            "default_expiry_hours": self.default_expiry_hours,
            "max_expiry_hours": self.max_expiry_hours,
            "allowed_environments": sorted(set(self.allowed_environments)),
        }


@dataclass(frozen=True)
class Revocation:
    permit_id: str
    revoked_by: str
    revoked_role: str
    reason: str
    revoked_at: str


@dataclass(frozen=True)
class PermitRecord:
    permit: ReleasePermit
    digest: str
    request: PermitRequest
    revocation: Revocation | None

    @property
    def revoked(self) -> bool:
        return self.revocation is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "permit": self.permit.model_dump(mode="json"),
            "permit_digest": self.digest,
            "review": self.request.review,
            "revoked": self.revocation.__dict__ if self.revocation else None,
        }


@dataclass(frozen=True)
class IssueResult:
    record: PermitRecord
    created: bool  # False: the same request was sent again and the existing permit is returned


@dataclass(frozen=True)
class RevokeResult:
    revocation: Revocation
    created: bool


@dataclass(frozen=True)
class SettingsResult:
    settings: StandingSettings
    version: int
    changed: bool  # False: the same values were already in force (nothing recorded, nothing asked)


@dataclass(frozen=True)
class PermitCheck:
    permit_id: str
    allowed: bool
    reasons: tuple[str, ...]
    permit: ReleasePermit | None
    permit_digest: str | None

    @property
    def ok(self) -> bool:
        return self.allowed


# ----------------------------------------------------------------------------- store


def _iso(value: datetime) -> str:
    return format_utc(value)


class PermitStore:
    """Permit, revocation and settings rows plus the approval audit (no authentication here)."""

    def __init__(self, paths: FactoryPaths, conn: sqlite3.Connection) -> None:
        self.paths = paths
        self.conn = conn
        self.audit = AuditTrail(conn)

    @classmethod
    def open(cls, paths: FactoryPaths) -> PermitStore:
        conn = connect(paths.control_db)
        migrate(conn)
        return cls(paths, conn)

    def close(self) -> None:
        self.conn.close()

    # -- reads

    def _row(self, permit_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM release_permits WHERE permit_id=?", (permit_id,)
        ).fetchone()
        return row

    def row_by_key(self, key: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM release_permits WHERE idempotency_key=?", (key,)
        ).fetchone()
        return row

    def revocation(self, permit_id: str) -> Revocation | None:
        r = self.conn.execute("SELECT * FROM permit_revocations WHERE permit_id=?", (permit_id,)).fetchone()
        if r is None:
            return None
        return Revocation(r["permit_id"], r["revoked_by"], r["revoked_role"], r["reason"], r["revoked_at"])

    def is_revoked(self, permit_id: str) -> bool:
        """Revoked by its row or by its audit entry: removing either one does not undo a revocation."""
        return self.revocation(permit_id) is not None or self.audit.has("permit_revoked", permit_id=permit_id)

    def revoked_ids(self) -> frozenset[str]:
        rows = self.conn.execute(
            "SELECT permit_id FROM permit_revocations UNION"
            " SELECT permit_id FROM approval_audit WHERE kind='permit_revoked' AND permit_id IS NOT NULL"
        )
        return frozenset(r["permit_id"] for r in rows)

    def _record(self, row: sqlite3.Row) -> PermitRecord:
        permit = ReleasePermit.model_validate(loads_strict(row["permit_json"]))
        request = PermitRequest.model_validate(loads_strict(row["request_json"]))
        return PermitRecord(permit, row["permit_digest"], request, self.revocation(row["permit_id"]))

    def get(self, permit_id: str) -> PermitRecord | None:
        row = self._row(permit_id)
        return None if row is None else self._record(row)

    def records(self, case: str | None = None) -> list[PermitRecord]:
        if case is None:
            rows = self.conn.execute("SELECT * FROM release_permits ORDER BY issued_at, rowid")
        else:
            rows = self.conn.execute(
                "SELECT * FROM release_permits WHERE case_id=? ORDER BY issued_at, rowid", (case,)
            )
        return [self._record(r) for r in rows]

    def settings(self, case: str) -> tuple[int, StandingSettings] | None:
        r = self.conn.execute(
            "SELECT version, settings_json FROM approval_settings WHERE case_id=?"
            " ORDER BY version DESC LIMIT 1",
            (case,),
        ).fetchone()
        if r is None:
            return None
        return int(r["version"]), StandingSettings.model_validate(loads_strict(r["settings_json"]))

    def stopped(self) -> bool:
        r = self.conn.execute("SELECT value FROM flags WHERE name=?", (STOP_FLAG,)).fetchone()
        stopped: bool = r is not None and r["value"] == "1"
        return stopped

    # -- integrity

    def _integrity(self, row: sqlite3.Row) -> tuple[ReleasePermit | None, list[str]]:
        try:
            permit = ReleasePermit.model_validate(loads_strict(row["permit_json"]))
        except ValueError:
            return None, ["the permit record is unreadable"]
        problems: list[str] = []
        digest = permit.content_digest()
        if digest != row["permit_digest"]:
            problems.append("the permit record does not match its digest (changed after issue)")
        columns = (
            row["candidate"],
            row["evaluation_report"],
            row["case_id"],
            row["expected_current_release"],
        )
        if columns != (
            permit.candidate,
            permit.evaluation_report,
            permit.target.case,
            permit.expected_current_release,
        ):
            problems.append("the permit record's columns differ from the permit document")
        entry = self.audit.by_hash(row["audit_hash"])
        if entry is None or entry.kind != "permit_issued" or entry.permit_id != row["permit_id"]:
            problems.append("the permit has no issue record in the approval audit")
        elif not entry.self_consistent() or entry.subject != digest:
            problems.append("the issue record in the approval audit does not match this permit")
        return permit, problems

    def verify(self) -> list[str]:
        """Audit chain and bound rows, plus every permit against its digest and issue record."""
        problems = self.audit.verify()
        for row in self.conn.execute("SELECT * FROM release_permits ORDER BY issued_at, rowid"):
            problems += [f"permit {row['permit_id']}: {p}" for p in self._integrity(row)[1]]
        return problems

    # -- deploy-time check

    def check(
        self,
        permit_id: str,
        *,
        candidate: str,
        target: ReleaseTarget,
        current_release: str | None,
        now: datetime,
        evaluation_report: str | None = None,
    ) -> PermitCheck:
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("check time must be timezone-aware")
        reasons: list[str] = []
        permit: ReleasePermit | None = None
        row = self._row(permit_id)
        if row is None:
            reasons.append(f"unknown permit {permit_id}")
        else:
            permit, problems = self._integrity(row)
            reasons += problems
        if permit is not None:
            reasons += self._check_permit(permit, candidate, target, current_release, now, evaluation_report)
        if self.stopped():
            reasons.append("kill switch active: no deploy")
        allowed = not reasons
        digest = row["permit_digest"] if row is not None else None
        with write_tx(self.conn):
            self.audit.append(
                "deploy_check",
                outcome="allow" if allowed else "deny",
                at=now,
                case=target.case,
                permit_id=permit_id,
                subject=digest,
                detail={
                    "reasons": [clip(r) for r in reasons],
                    "candidate": candidate,
                    "approved_candidate": permit.candidate if permit else None,
                    "evaluation_report": evaluation_report,
                    "approved_evaluation_report": permit.evaluation_report if permit else None,
                    "target": target.model_dump(mode="json"),
                    "current_release": current_release,
                    "expected_current_release": permit.expected_current_release if permit else None,
                    "checked_at": _iso(now),
                },
            )
        if allowed and permit is not None:
            DocStore.for_paths(self.paths).put(permit)  # S05's ReleaseManifest references it
        return PermitCheck(permit_id, allowed, tuple(reasons), permit, digest)

    def _check_permit(
        self,
        permit: ReleasePermit,
        candidate: str,
        target: ReleaseTarget,
        current_release: str | None,
        now: datetime,
        evaluation_report: str | None,
    ) -> list[str]:
        out: list[str] = []
        pid = permit.permit_id
        if self.is_revoked(pid):
            out.append(f"permit {pid} was revoked")
        if now < permit.issued_at:
            out.append(f"permit {pid} is not valid before {_iso(permit.issued_at)}")
        if now >= permit.expires_at:
            out.append(f"permit {pid} expired at {_iso(permit.expires_at)}")
        if candidate != permit.candidate:
            out.append(f"candidate {candidate} differs from the approved candidate {permit.candidate}")
        if evaluation_report is not None and evaluation_report != permit.evaluation_report:
            out.append(
                f"evaluation report {evaluation_report} differs from the approved report "
                f"{permit.evaluation_report}"
            )
        if target != permit.target:
            out.append(f"target {target.case}/{target.environment} differs from the permit's target")
        if current_release != permit.expected_current_release:
            out.append(
                f"the current release is {current_release or 'none'}, but the permit was approved against "
                f"{permit.expected_current_release or 'none (first release)'}; a new review is needed"
            )
        try:
            report = load_report(self.paths, permit.evaluation_report)
        except ReportStoreError as exc:
            out.append(f"the approved evaluation report no longer loads: {exc}")
        else:
            if report.verdict != "pass" or report.candidate != permit.candidate:
                out.append("the approved evaluation report is not a pass for the approved candidate")
            try:
                contract = load_document(
                    self.paths.root / "contracts" / "cases" / permit.target.case / "evaluation.yaml",
                    expect=EvaluationContract,
                )
            except Exception as exc:  # noqa: BLE001 - an unreadable contract refuses the deploy
                out.append(f"the evaluation contract cannot be loaded: {type(exc).__name__}")
            else:
                if contract.content_digest() != report.evaluation_contract:
                    out.append("the evaluation contract changed after the evaluation; re-evaluate")
        verified = verify_candidate(self.paths, permit.candidate)
        if not verified.ok:
            out.append("the approved candidate failed verification: " + "; ".join(verified.problems))
        # stale evidence refuses the deploy even when the permit itself is valid
        out += stale_evidence(self.paths, permit.evaluation_report)
        return out


def check_permit(
    paths: FactoryPaths,
    permit_id: str,
    *,
    candidate: str,
    target: ReleaseTarget,
    current_release: str | None,
    now: datetime,
    evaluation_report: str | None = None,
) -> PermitCheck:
    """The deploy-time check (S05 calls it before switching a route). Audited either way.

    Evidence is always checked against the evaluator of the running package; there is no hook to
    check it against another source (G02 would reject such evidence as `non_default_evaluator`)."""
    store = PermitStore.open(paths)
    try:
        return store.check(
            permit_id,
            candidate=candidate,
            target=target,
            current_release=current_release,
            now=now,
            evaluation_report=evaluation_report,
        )
    finally:
        store.close()


def revoked_permit_ids(paths: FactoryPaths) -> frozenset[str]:
    """For `PolicyContext.revoked_permits`."""
    store = PermitStore.open(paths)
    try:
        return store.revoked_ids()
    finally:
        store.close()


# ----------------------------------------------------------------------------- desk


class PermitDesk:
    """Authenticated review, standing settings, issue and revoke (one control DB connection)."""

    def __init__(
        self,
        paths: FactoryPaths,
        *,
        tokens: TokenHashes,
        current_release: CurrentRelease,
        model_card: ModelCardSource,
        clock: Callable[[], datetime] | None = None,
        policy: OperationPolicy | None = None,
    ) -> None:
        self.paths = paths
        self.tokens = dict(tokens)
        self.current_release = current_release
        self.model_card = model_card
        self.clock = clock or (lambda: datetime.now(UTC))
        self.policy = policy or load_policy(paths.root)
        self.store = PermitStore.open(paths)
        self.audit = self.store.audit
        self._lock = threading.RLock()

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> PermitDesk:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def now(self) -> datetime:
        return self.clock().astimezone(UTC)

    # -- helpers

    def _contracts(self, case: str) -> dict[str, FactoryModel] | None:
        try:
            return load_case_contracts(self.paths.root, case)
        except Exception:  # noqa: BLE001 - unloadable contracts block approval (reported as a problem)
            return None

    def _record(self, kind: str, outcome: Literal["allow", "deny", "recorded"], **kw: Any) -> AuditEntry:
        with write_tx(self.store.conn):
            return self.audit.append(kind, outcome=outcome, at=self.now(), **kw)

    def _refuse(
        self,
        exc: type[ApprovalError],
        kind: str,
        reasons: Sequence[str],
        *,
        actor: ActorClaim | None,
        case: str | None,
        permit_id: str | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> NoReturn:
        self._record(
            kind,
            "deny",
            actor_id=actor.actor_id if actor else None,
            actor_role=actor.role.value if actor else None,
            case=case,
            permit_id=permit_id,
            detail={**(detail or {}), "reasons": [clip(r) for r in reasons], "status": exc.status},
        )
        raise exc(reasons[0], reasons)

    def _authenticate(
        self, token: str | None, kind: str, case: str | None, detail: Mapping[str, Any]
    ) -> ActorClaim:
        who = identify(token, self.tokens)
        if who is None:
            self._refuse(
                Unauthenticated,
                kind,
                ["authentication failed: missing or unknown token"],
                actor=None,
                case=case,
                detail={**detail, "token_presented": bool(token)},
            )
        return ActorClaim(who[0], who[1], token)

    def _decide(
        self,
        op: Operation,
        actor: ActorClaim,
        case: str,
        evidence: Mapping[str, Any],
        contracts: Mapping[str, FactoryModel] | None,
    ) -> Decision:
        autonomy = (contracts or {}).get("autonomy")
        ctx = PolicyContext(
            policy=self.policy,
            autonomy=autonomy if isinstance(autonomy, AutonomyContract) else None,
            now=self.now(),
            token_hashes=self.tokens,
            contracts=list((contracts or {}).values()),
            stopped=self.store.stopped(),
            current_release=self.current_release(case),
        )
        return decide(OperationRequest(op.value, actor, case=case, evidence=dict(evidence)), ctx)

    def _human(self, actor: ActorClaim, action: str = "approve") -> tuple[Approver | None, list[str]]:
        try:
            return Approver(actor_id=actor.actor_id, role=actor.role), []
        except ValidationError:
            return None, [f"role {actor.role.value} may not {action}: release permits need a human role"]

    # -- review

    def review(
        self,
        *,
        evaluation_report: str,
        candidate: str | None = None,
        target: ReleaseTarget | None = None,
        record: bool = True,
    ) -> ReviewPacket:
        """Rebuild the review packet from evidence; `record=True` audits that it was presented."""
        with self._lock:
            if candidate is None:
                try:
                    candidate = load_report(self.paths, evaluation_report).candidate
                except ReportStoreError as exc:
                    raise NotFound(f"evaluation report {evaluation_report} cannot be loaded") from exc
            if target is None:
                try:
                    target = ReleaseTarget(case=load_candidate(self.paths, candidate).case)
                except LineageError as exc:
                    raise NotFound(f"candidate {candidate} is not a frozen candidate") from exc
            packet = build_review(
                self.paths,
                candidate=candidate,
                evaluation_report=evaluation_report,
                target=target,
                rollback_target=self.current_release(target.case),
                contracts=self._contracts(target.case),
                model_card=self.model_card,
            )
            if record:
                self._record(
                    "review_presented",
                    "recorded",
                    case=target.case,
                    subject=packet.digest,
                    detail={
                        "candidate": packet.candidate,
                        "evaluation_report": packet.evaluation_report,
                        "verdict": packet.verdict,
                        "model_card": packet.model_card_digest,
                        "rollback_target": packet.rollback_target,
                        "problems": len(packet.problems),
                    },
                )
            return packet

    # -- standing settings

    def settings(self, case: str) -> StandingSettings | None:
        with self._lock:
            found = self.store.settings(case)
        return None if found is None else found[1]

    def needs_settings(self, case: str) -> bool:
        """True only until the human has set the case's standing settings once."""
        return self.settings(case) is None

    def set_settings(
        self,
        token: str | None,
        *,
        case: str,
        default_expiry_hours: float,
        max_expiry_hours: float,
        allowed_environments: Sequence[str] = ("local",),
    ) -> SettingsResult:
        with self._lock:
            ask = {"default_expiry_hours": default_expiry_hours, "max_expiry_hours": max_expiry_hours}
            actor = self._authenticate(token, "settings_refused", case, ask)
            contracts = self._contracts(case)
            autonomy = (contracts or {}).get("autonomy")
            if not isinstance(autonomy, AutonomyContract):
                self._refuse(
                    InvalidRequest,
                    "settings_refused",
                    [f"no autonomy contract for {case}"],
                    actor=actor,
                    case=case,
                )
            owner = next((d.owner_role for d in autonomy.human_decisions if d.item == RELEASE_DECISION), None)
            roles = {owner} if owner else set(self.policy.operations[Operation.approve_release].roles)
            approver, reasons = self._human(actor, "set release settings")
            if actor.role not in roles:
                reasons.append(
                    f"role {actor.role.value} may not set release settings for {case} "
                    f"(owner: {', '.join(sorted(r.value for r in roles))})"
                )
            if approver is None or reasons:
                self._refuse(Forbidden, "settings_refused", reasons, actor=actor, case=case, detail=ask)
            try:
                new = StandingSettings(
                    case=case,  # ty: ignore[invalid-argument-type]
                    default_expiry_hours=default_expiry_hours,
                    max_expiry_hours=max_expiry_hours,
                    allowed_environments=list(allowed_environments),  # ty: ignore[invalid-argument-type]
                    decided_by=approver,
                    decided_at=self.now(),
                    autonomy_contract=autonomy.content_digest(),
                )
            except ValidationError as exc:
                why = [f"{'.'.join(map(str, e['loc'])) or 'settings'}: {e['msg']}" for e in exc.errors()]
                self._refuse(InvalidRequest, "settings_refused", why, actor=actor, case=case, detail=ask)
            with write_tx(self.store.conn):
                current = self.store.settings(case)
                if current is not None and current[1].values() == new.values():
                    return SettingsResult(current[1], current[0], changed=False)
                version = 1 if current is None else current[0] + 1
                digest = new.content_digest()
                entry = self.audit.append(
                    "settings_changed",
                    outcome="allow",
                    at=self.now(),
                    actor_id=actor.actor_id,
                    actor_role=actor.role.value,
                    case=case,
                    subject=digest,
                    detail={
                        "version": version,
                        "previous": current[1].content_digest() if current else None,
                        "values": new.values(),
                        "autonomy_contract": new.autonomy_contract,
                    },
                )
                self.store.conn.execute(
                    "INSERT INTO approval_settings(case_id, version, settings_json, settings_digest, set_by,"
                    " set_role, set_at, audit_hash) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        case,
                        version,
                        canonical_bytes(new).decode(),
                        digest,
                        actor.actor_id,
                        actor.role.value,
                        _iso(new.decided_at),
                        entry.hash,
                    ),
                )
            return SettingsResult(new, version, changed=True)

    # -- issue

    def issue(self, token: str | None, request: PermitRequest) -> IssueResult:
        with self._lock:
            case = request.target.case
            ask = {
                "idempotency_key": request.idempotency_key,
                "candidate": request.candidate,
                "evaluation_report": request.evaluation_report,
                "review": request.review,
            }
            actor = self._authenticate(token, "issue_refused", case, ask)
            req_digest = digest_json({"request": request, "actor_id": actor.actor_id})
            ask["request_digest"] = req_digest

            approver, reasons = self._human(actor)
            if approver is None or actor.role not in self.policy.operations[Operation.approve_release].roles:
                d = self._decide(Operation.approve_release, actor, case, {}, self._contracts(case))
                reasons += [f"policy {d.outcome}: {r}" for r in d.reasons]
                self._refuse(Forbidden, "issue_refused", reasons, actor=actor, case=case, detail=ask)

            row = self.store.row_by_key(request.idempotency_key)
            if row is not None:
                return self._replay(row, req_digest, actor, case, ask)

            found = self.store.settings(case)
            if found is None:
                self._refuse(
                    SettingsRequired,
                    "issue_refused",
                    [f"the standing release settings for {case} are not set yet (asked once, then kept)"],
                    actor=actor,
                    case=case,
                    detail=ask,
                )
            settings = found[1]
            hours = request.expiry_hours or settings.default_expiry_hours
            if hours > settings.max_expiry_hours:
                reasons.append(
                    f"expiry {hours:g}h exceeds the standing maximum {settings.max_expiry_hours:g}h"
                )
            if request.target.environment not in settings.allowed_environments:
                reasons.append(f"target environment {request.target.environment} is not allowed for {case}")
            current = self.current_release(case)
            if request.expected_current_release != current:
                reasons.append(
                    f"the current release is {current or 'none'}, not the expected "
                    f"{request.expected_current_release or 'none (first release)'}"
                )
            contracts = self._contracts(case)
            packet = build_review(
                self.paths,
                candidate=request.candidate,
                evaluation_report=request.evaluation_report,
                target=request.target,
                rollback_target=current,
                contracts=contracts,
                model_card=self.model_card,
            )
            reasons += packet.problems
            if packet.digest != request.review:
                reasons.append(
                    "the evidence changed since it was reviewed (review digest differs); review again"
                )
            elif not self.audit.has("review_presented", subject=request.review):
                reasons.append("this evidence was never presented for review")
            d = self._decide(
                Operation.approve_release,
                actor,
                case,
                {"candidate": request.candidate, "evaluation_report_pass": packet.verdict == "pass"},
                contracts,
            )
            if not d.allowed:
                reasons += [f"policy {d.outcome}: {r}" for r in d.reasons]
            if reasons or approver is None:
                self._refuse(PermitRefused, "issue_refused", reasons, actor=actor, case=case, detail=ask)

            now = self.now()
            permit = ReleasePermit(
                schema_version=PERMIT_SCHEMA,
                permit_id="permit-" + uuid.uuid4().hex[:16],
                candidate=request.candidate,
                evaluation_report=request.evaluation_report,
                target=request.target,
                expected_current_release=request.expected_current_release,
                approved_by=approver,
                issued_at=now,
                expires_at=now + timedelta(hours=hours),
            )
            digest = permit.content_digest()
            with write_tx(self.store.conn):
                raced = self.store.row_by_key(request.idempotency_key)
                if raced is None:
                    entry = self.audit.append(
                        "permit_issued",
                        outcome="allow",
                        at=now,
                        actor_id=actor.actor_id,
                        actor_role=actor.role.value,
                        case=case,
                        permit_id=permit.permit_id,
                        subject=digest,
                        detail={
                            **ask,
                            "target": request.target.model_dump(mode="json"),
                            "expected_current_release": request.expected_current_release,
                            "expires_at": _iso(permit.expires_at),
                            "model_card": packet.model_card_digest,
                            "verdict": packet.verdict,
                            "policy": list(d.reasons),
                        },
                    )
                    self.store.conn.execute(
                        "INSERT INTO release_permits(permit_id, idempotency_key, request_digest,"
                        " request_json, case_id, candidate, evaluation_report, expected_current_release,"
                        " review_digest,"
                        " permit_json, permit_digest, approved_by, issued_at, expires_at, audit_hash)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            permit.permit_id,
                            request.idempotency_key,
                            req_digest,
                            canonical_bytes(request).decode(),
                            case,
                            permit.candidate,
                            permit.evaluation_report,
                            permit.expected_current_release,
                            request.review,
                            canonical_bytes(permit).decode(),
                            digest,
                            actor.actor_id,
                            _iso(permit.issued_at),
                            _iso(permit.expires_at),
                            entry.hash,
                        ),
                    )
            if raced is not None:
                return self._replay(raced, req_digest, actor, case, ask)
            DocStore.for_paths(self.paths).put(permit)
            record = self.store.get(permit.permit_id)
            assert record is not None
            return IssueResult(record, created=True)

    def _replay(
        self, row: sqlite3.Row, req_digest: str, actor: ActorClaim, case: str, ask: Mapping[str, Any]
    ) -> IssueResult:
        if row["request_digest"] != req_digest:
            self._refuse(
                IdempotencyConflict,
                "issue_refused",
                [f"idempotency key {row['idempotency_key']} was used for a different request"],
                actor=actor,
                case=case,
                permit_id=row["permit_id"],
                detail=ask,
            )
        record = self.store._record(row)
        self._record(
            "issue_replayed",
            "allow",
            actor_id=actor.actor_id,
            actor_role=actor.role.value,
            case=case,
            permit_id=record.permit.permit_id,
            subject=record.digest,
            detail=dict(ask),
        )
        DocStore.for_paths(self.paths).put(record.permit)
        return IssueResult(record, created=False)

    # -- revoke

    def revoke(self, token: str | None, permit_id: str, *, reason: str) -> RevokeResult:
        with self._lock:
            ask = {"reason": clip(reason)}
            actor = self._authenticate(token, "revoke_refused", None, ask)
            record = self.store.get(permit_id)
            if record is None:
                self._refuse(
                    NotFound,
                    "revoke_refused",
                    [f"unknown permit {permit_id}"],
                    actor=actor,
                    case=None,
                    permit_id=permit_id,
                )
            case = record.permit.target.case
            human, reasons = self._human(actor, "revoke")
            evidence = {"reason": reason.strip() or None}
            d = self._decide(Operation.revoke_permit, actor, case, evidence, self._contracts(case))
            if not d.allowed:
                reasons += [f"policy {d.outcome}: {r}" for r in d.reasons]
            if reasons:
                status = Forbidden if human is None or d.outcome == "deny" else InvalidRequest
                self._refuse(
                    status, "revoke_refused", reasons, actor=actor, case=case, permit_id=permit_id, detail=ask
                )
            with write_tx(self.store.conn):
                existing = self.store.revocation(permit_id)
                if existing is None:
                    now = self.now()
                    entry = self.audit.append(
                        "permit_revoked",
                        outcome="allow",
                        at=now,
                        actor_id=actor.actor_id,
                        actor_role=actor.role.value,
                        case=case,
                        permit_id=permit_id,
                        subject=record.digest,
                        detail={**ask, "candidate": record.permit.candidate},
                    )
                    self.store.conn.execute(
                        "INSERT INTO permit_revocations(permit_id, revoked_by, revoked_role, reason,"
                        " revoked_at, audit_hash) VALUES (?,?,?,?,?,?)",
                        (
                            permit_id,
                            actor.actor_id,
                            actor.role.value,
                            clip(reason.strip()),
                            _iso(now),
                            entry.hash,
                        ),
                    )
            if existing is not None:
                self._record(
                    "revoke_replayed",
                    "recorded",
                    actor_id=actor.actor_id,
                    actor_role=actor.role.value,
                    case=case,
                    permit_id=permit_id,
                    detail=ask,
                )
                return RevokeResult(existing, created=False)
            rev = self.store.revocation(permit_id)
            assert rev is not None
            return RevokeResult(rev, created=True)

    # -- reads and the deploy check

    def get(self, permit_id: str) -> PermitRecord:
        with self._lock:
            record = self.store.get(permit_id)
        if record is None:
            raise NotFound(f"unknown permit {permit_id}")
        return record

    def permits(self, case: str | None = None) -> list[PermitRecord]:
        with self._lock:
            return self.store.records(case)

    def check(
        self,
        permit_id: str,
        *,
        candidate: str,
        target: ReleaseTarget,
        current_release: str | None,
        now: datetime,
        evaluation_report: str | None = None,
    ) -> PermitCheck:
        with self._lock:
            return self.store.check(
                permit_id,
                candidate=candidate,
                target=target,
                current_release=current_release,
                now=now,
                evaluation_report=evaluation_report,
            )

    def verify(self) -> list[str]:
        with self._lock:
            return self.store.verify()


class RevokeRequest(FactoryModel):
    reason: NonEmptyStr


class SettingsRequest(FactoryModel):
    default_expiry_hours: PosFloat
    max_expiry_hours: PosFloat
    allowed_environments: Annotated[list[Literal["local"]], Field(min_length=1)] = ["local"]
