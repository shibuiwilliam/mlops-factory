"""Online A/B experiments: the experiment document, the binding, subjects and claims (S09, ADR-0053).

Blue-Green and A/B are separate states (07-serving, ADR-0048). The route document
(`factory.runtime.route/v1`, `runtime.router`) keeps naming exactly one release - the control arm - and
the release record stays authoritative for it (ADR-0030). An online experiment adds:

- the **binding** (control database, migration 0013, `ab_online_runs` / `ab_online_stops`): which release
  (release id, candidate, worker upstream) serves each arm of a fixed S06 plan (`ab_plans`, by digest),
  the human permit that admitted the treatment, and how the binding ended. It is written in the same
  transaction as the S06 run's start (`ABStore.start_in`) or stop (`ABStore.stop_in`). At most one
  binding per case is open (not stopped).
- the **experiment document** `.factory/runtime/experiments/<case>.json` (`factory.runtime.experiment/v1`):
  the router's projection of the binding (state `active` or `stopped`, the plan digest, the arms),
  replaced atomically with a compare-and-swap on its generation (`publish_experiment`), like the route.

Who checks what:
- the binding in the database decides whether a case runs an experiment. The router
  (`RouterExperiments.applied`) applies the case's running binding only when the document agrees with
  it, the binding's control release is the route's release, its plan (read by digest, re-validated) has
  the binding's experiment, case and candidates, and its permit is not revoked; a running binding it
  cannot apply is stopped at once with the reason (`inconsistent`, `revoked`) and the request is served
  by the route, never refused. Arms are identified by release and candidate: the control's worker is
  the route's, the treatment's its live slot record (S08). The router takes the subject from the
  request as the plan's unit says (`subject_of`), records the subject's first assignment through
  `ABStore.assign` (the S06 hash; the plan's digest is passed, never recomputed per request) and sends
  the request to the arm's worker with the assignment as a claim (`Claim`, `X-Factory-AB-*` headers);
- the worker (`serving.records.PredictionStore`) checks the claim against the database (`check_claim`):
  the claim's plan must be the case's running binding (else 409 `assignment_stale`), the claimed arm the
  one its own release serves (or, as a fallback with one of the router's reason codes, the control arm
  answering for a treatment subject), the subject the request's own and its arm the plan's hash and the
  recorded assignment's; it records the assignment in the reservation and the events and, in the same
  transaction as the prediction, the A/B prediction row (`ab_predictions`: served arm, fallback reason).
  While a binding is running, a request without a claim is refused (`assignment_required`), except the
  resend of a key reserved outside the experiment, which finishes outside it.
- the worker's ports are loopback ports: any local process (of any user) can send them a claim, so the
  checks above are what keeps a claim honest, not the port.

Activation publishes the document first and writes the binding second; a stop writes the binding first
and the document second. Either way, a crash between the two leaves a state the router does not apply.

Subjects (S06 `CASE_DESIGNS`): `customer` = the records' `customer_id` (stripped; null, blank or not a
string is unknown), `input_digest` = the keyed record digest of the record (ADR-0047, the same
`input_ref.digest` the prediction event carries), `origin_day` = the UTC day of the record's `origin`.
All records of one request must have the same subject (`MixedSubjects`), so one request is served by one
arm. Nothing here logs a subject, a record or a value.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, unquote

from filelock import FileLock
from pydantic import ValidationError, field_validator, model_validator

from mlops_factory.abtest.assignment import AssignmentDecision, UnknownSubject, normalize_subject
from mlops_factory.abtest.plan import ABPlan
from mlops_factory.canonical import canonical_bytes, format_utc, loads_strict
from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonNegInt,
    RecordCaseId,
    UtcDateTime,
)
from mlops_factory.contracts.manifests import Assignment

log = logging.getLogger("mlops_factory.abtest.online")

EXPERIMENT_SCHEMA = "factory.runtime.experiment/v1"
StopKind = Literal["stopped", "emergency", "ended", "start_failed", "revoked", "inconsistent"]
STOP_KINDS: tuple[str, ...] = ("stopped", "emergency", "ended", "start_failed", "revoked", "inconsistent")
LOOPBACK = "127.0.0.1"
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_IDENT = re.compile(r"[a-z0-9][a-z0-9_.:\-]{0,127}")
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")

# router -> worker claim headers (the router never forwards client headers of these names)
H_PLAN = "x-factory-ab-plan"
H_EXPERIMENT = "x-factory-ab-experiment"
H_ARM = "x-factory-ab-arm"
H_SUBJECT = "x-factory-ab-subject"  # percent-encoded UTF-8
H_PROBABILITY = "x-factory-ab-probability"
H_FALLBACK = "x-factory-ab-fallback"
CLAIM_HEADERS = (H_PLAN, H_EXPERIMENT, H_ARM, H_SUBJECT, H_PROBABILITY, H_FALLBACK)

# fallback reasons (codes, never text from a request)
FALLBACK_UNREACHABLE = "treatment_unreachable"
FALLBACK_NOT_READY = "treatment_not_ready"
FALLBACK_UNIDENTIFIED = "treatment_unidentified"
FALLBACK_KILL_SWITCH = "kill_switch"
FALLBACK_RESUMED = "fallback_resumed"
FALLBACK_REASONS = frozenset(
    {FALLBACK_UNREACHABLE, FALLBACK_NOT_READY, FALLBACK_UNIDENTIFIED, FALLBACK_KILL_SWITCH, FALLBACK_RESUMED}
)
STATE_TTL_S = 1.0  # how long the router trusts the kill switch, a permit's revocation and the slots


class OnlineError(RuntimeError):
    pass


class ExperimentUnavailable(OnlineError):
    """An active experiment cannot be applied (no record store, a document that does not match its plan,
    the assignment could not be recorded): the router answers 503, never an unassigned prediction."""


class ExperimentOver(OnlineError):
    """The S06 run is no longer running (stopped, superseded, past its fixed end): no new assignment;
    requests are served by the route as outside any experiment."""


class MixedSubjects(ValueError):
    """The records of one request have different subjects (one request is served by one arm)."""


class ClaimRefused(ValueError):
    """A worker refuses a request's assignment claim (409 `assignment_mismatch`)."""


class ClaimStale(ClaimRefused):
    """The claim names a plan that is not the case's running experiment (409 `assignment_stale`)."""


# ----------------------------------------------------------------------------- documents


def _loopback(value: str) -> str:
    from mlops_factory.runtime.router import loopback_upstream

    return loopback_upstream(value)


class ArmBinding(FactoryModel):
    """One arm of a running experiment: the release that serves it and its worker."""

    arm: Identifier
    role: Literal["control", "treatment"]
    release_id: Identifier
    candidate: Digest
    upstream: str

    @field_validator("upstream")
    @classmethod
    def _upstream(cls, value: str) -> str:
        return _loopback(value)


class ExperimentDoc(FactoryModel):
    schema_version: Literal["factory.runtime.experiment/v1"] = "factory.runtime.experiment/v1"
    case: RecordCaseId
    generation: NonNegInt
    state: Literal["active", "stopped"]
    experiment_id: Identifier
    plan_digest: Digest
    arms: tuple[ArmBinding, ArmBinding]
    route_generation: NonNegInt
    written_at: UtcDateTime
    stop_kind: Literal["stopped", "emergency", "ended", "start_failed", "revoked", "inconsistent"] | None = (
        None
    )

    @model_validator(mode="after")
    def _roles(self) -> ExperimentDoc:
        if sorted(a.role for a in self.arms) != ["control", "treatment"]:
            raise ValueError("an experiment has one control and one treatment arm")
        if self.arms[0].arm == self.arms[1].arm or self.arms[0].release_id == self.arms[1].release_id:
            raise ValueError("the arms have distinct names and releases")
        if (self.state == "stopped") != (self.stop_kind is not None):
            raise ValueError("a stopped experiment document says how it ended (and only a stopped one)")
        return self

    @property
    def control(self) -> ArmBinding:
        return next(a for a in self.arms if a.role == "control")

    @property
    def treatment(self) -> ArmBinding:
        return next(a for a in self.arms if a.role == "treatment")

    def arm(self, name: str) -> ArmBinding | None:
        return next((a for a in self.arms if a.arm == name), None)

    def arm_of_release(self, release_id: str) -> ArmBinding | None:
        return next((a for a in self.arms if a.release_id == release_id), None)


def experiment_path(paths: Any, case: str) -> Path:
    from mlops_factory.caseids import ACTIVE_CASES as CASES

    if case not in CASES:
        raise ValueError(f"unknown case {case!r}")
    return Path(paths.runtime) / "experiments" / f"{case}.json"


def read_experiment(paths: Any, case: str) -> ExperimentDoc | None:
    path = experiment_path(paths, case)
    try:
        return ExperimentDoc.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise OnlineError(f"experiment document {path.name} is unreadable: {type(exc).__name__}") from exc


def publish_experiment(
    paths: Any,
    *,
    case: str,
    state: Literal["active", "stopped"],
    experiment_id: str,
    plan_digest: str,
    arms: Sequence[ArmBinding],
    route_generation: int,
    stop_kind: StopKind | None = None,
) -> ExperimentDoc:
    """Write the next generation of the case's experiment document (compare-and-swap under a file lock:
    every write strictly increases the generation; a generation names exactly one document)."""
    from mlops_factory.runtime.manifest import atomic_write_text

    path = experiment_path(paths, case)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path.with_name(f"{path.name}.lock")), timeout=30):
        try:
            current = read_experiment(paths, case)
        except OnlineError:
            current = None  # an unreadable document is replaced (the router ignores it anyway)
        doc = ExperimentDoc(
            case=case,  # ty: ignore[invalid-argument-type]
            generation=0 if current is None else current.generation + 1,
            state=state,
            experiment_id=experiment_id,
            plan_digest=plan_digest,
            arms=tuple(arms),
            route_generation=route_generation,
            written_at=datetime.now(UTC),
            stop_kind=stop_kind,
        )
        atomic_write_text(path, json.dumps(doc.model_dump(mode="json"), indent=1) + "\n")
    return doc


# ----------------------------------------------------------------------------- binding (control database)


@dataclass(frozen=True)
class Binding:
    plan_digest: str
    case: str
    experiment_id: str
    arms: tuple[ArmBinding, ...]
    permit_id: str | None
    permit_digest: str | None
    route_generation: int
    started_us: int
    ends_us: int
    stop_kind: str | None = None
    stop_reason: str | None = None
    stopped_us: int | None = None

    @property
    def open(self) -> bool:
        return self.stop_kind is None

    def arm(self, name: str) -> ArmBinding | None:
        return next((a for a in self.arms if a.arm == name), None)

    def arm_of(self, release_id: str, candidate: str) -> ArmBinding | None:
        return next((a for a in self.arms if (a.release_id, a.candidate) == (release_id, candidate)), None)

    @property
    def control(self) -> ArmBinding:
        return next(a for a in self.arms if a.role == "control")

    @property
    def treatment(self) -> ArmBinding:
        return next(a for a in self.arms if a.role == "treatment")

    def public(self) -> dict[str, Any]:
        return {
            "plan_digest": self.plan_digest,
            "case": self.case,
            "experiment_id": self.experiment_id,
            "arms": [a.model_dump(mode="json") for a in self.arms],
            "permit_id": self.permit_id,
            "route_generation": self.route_generation,
            "stop_kind": self.stop_kind,
        }


_BINDING_SQL = (
    "SELECT r.plan_digest, r.case_id, r.experiment_id, r.arms_json, r.permit_id, r.permit_digest,"
    " r.route_generation, r.started_us, r.ends_us, s.kind AS stop_kind, s.reason AS stop_reason,"
    " s.at_us AS stopped_us FROM ab_online_runs r LEFT JOIN ab_online_stops s USING (plan_digest)"
)


def _binding(row: sqlite3.Row) -> Binding:
    arms = tuple(ArmBinding.model_validate(a) for a in loads_strict(row["arms_json"]))
    return Binding(
        plan_digest=row["plan_digest"],
        case=row["case_id"],
        experiment_id=row["experiment_id"],
        arms=arms,
        permit_id=row["permit_id"],
        permit_digest=row["permit_digest"],
        route_generation=int(row["route_generation"]),
        started_us=int(row["started_us"]),
        ends_us=int(row["ends_us"]),
        stop_kind=row["stop_kind"],
        stop_reason=row["stop_reason"],
        stopped_us=None if row["stopped_us"] is None else int(row["stopped_us"]),
    )


def binding(conn: sqlite3.Connection, plan_digest: str) -> Binding | None:
    row = conn.execute(_BINDING_SQL + " WHERE r.plan_digest=?", (plan_digest,)).fetchone()
    return None if row is None else _binding(row)


def open_binding(conn: sqlite3.Connection, case: str) -> Binding | None:
    """The case's binding that was not stopped (at most one)."""
    row = conn.execute(
        _BINDING_SQL + " WHERE r.case_id=? AND s.plan_digest IS NULL ORDER BY r.started_us DESC LIMIT 1",
        (case,),
    ).fetchone()
    return None if row is None else _binding(row)


def active_binding(conn: sqlite3.Connection, case: str, now_us: int) -> Binding | None:
    """The case's open binding whose S06 run is running at `now_us` (started, not ended, before its
    fixed end). While there is one, deploys and rollbacks are refused and every prediction of the case
    must carry an assignment claim."""
    b = open_binding(conn, case)
    if b is None or now_us >= b.ends_us:
        return None
    rows = conn.execute("SELECT state FROM ab_runs WHERE plan_digest=?", (b.plan_digest,)).fetchall()
    states = {r[0] for r in rows}
    if "started" not in states or states - {"started"}:
        return None
    return b


def now_us() -> int:
    return int(time.time() * 1_000_000)


def control_path(paths: Any) -> Path:
    return Path(paths.control_db)


@contextlib.contextmanager
def _ab_store(paths: Any, clock: Callable[[], datetime] | None) -> Generator[Any]:
    from mlops_factory.abtest.store import ABStore

    store = ABStore.open(control_path(paths), clock=clock)
    try:
        yield store
    finally:
        store.close()


def activate(
    paths: Any,
    *,
    plan: ABPlan,
    digest: str,
    control: ArmBinding,
    treatment: ArmBinding,
    route_generation: int,
    permit_id: str | None,
    permit_digest: str | None,
    clock: Callable[[], datetime] | None = None,
) -> ExperimentDoc:
    """Publish the experiment document, then start the S06 run of `plan` and bind its arms in one
    transaction. The caller has checked the permit, the plan and both workers (the release controller's
    `start_experiment`); tests of the router and workers call this directly.

    Order: the document first, the binding second. The router applies an experiment only while the
    database has its running binding *and* the document agrees with it, so a document without a binding
    (a crash between the two writes) is ignored, never served; if the transaction fails, the document is
    republished as stopped (`start_failed`). A permit admits one experiment (a unique index)."""
    from mlops_factory.abtest.analysis import micros
    from mlops_factory.control.db import write_tx

    if plan.digest() != digest:
        raise OnlineError("the digest is not the plan's digest")
    if (control.arm, control.role, treatment.arm, treatment.role) != (
        plan.control.name,
        "control",
        plan.treatment.name,
        "treatment",
    ):
        raise OnlineError("the arm bindings do not name the plan's control and treatment arms")
    for a, arm in ((control, plan.control), (treatment, plan.treatment)):
        if arm.candidate is not None and arm.candidate != a.candidate:
            raise OnlineError(f"arm {a.arm} is bound to another candidate than the plan's")
    arms = [control, treatment]
    with _ab_store(paths, clock) as store:
        if open_binding(store.connection, plan.case) is not None:
            raise OnlineError(f"{plan.case} already has an online experiment that was not stopped")
    doc = publish_experiment(
        paths,
        case=plan.case,
        state="active",
        experiment_id=plan.experiment_id,
        plan_digest=digest,
        arms=arms,
        route_generation=route_generation,
    )
    try:
        with _ab_store(paths, clock) as store:
            c = store.connection
            with write_tx(c):
                if open_binding(c, plan.case) is not None:
                    raise OnlineError(f"{plan.case} already has an online experiment that was not stopped")
                if permit_id is not None and permit_admitted_experiment(c, permit_id):
                    raise OnlineError(f"permit {permit_id} already admitted an experiment")
                if store.plan(digest).digest() != digest:  # registered (PlanNotFound otherwise)
                    raise OnlineError("the stored plan does not match its digest")
                when = store.start_in(c, digest)
                c.execute(
                    "INSERT INTO ab_online_runs(plan_digest, case_id, experiment_id, arms_json, permit_id,"
                    " permit_digest, route_generation, started_at, started_us, ends_us)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        digest,
                        plan.case,
                        plan.experiment_id,
                        canonical_bytes([a.model_dump(mode="json") for a in arms]).decode(),
                        permit_id,
                        permit_digest,
                        route_generation,
                        format_utc(when),
                        micros(when),
                        micros(plan.ends_at),
                    ),
                )
    except BaseException:
        with contextlib.suppress(Exception):  # best effort: without a binding the router ignores it anyway
            publish_experiment(
                paths,
                case=plan.case,
                state="stopped",
                experiment_id=plan.experiment_id,
                plan_digest=digest,
                arms=arms,
                route_generation=route_generation,
                stop_kind="start_failed",
            )
        raise
    return doc


def permit_admitted_experiment(conn: sqlite3.Connection, permit_id: str) -> bool:
    """The permit already admitted an online experiment (a permit admits one: its use of kind experiment).

    Every binding of the permit counts, except one that ended as `start_failed` before any subject was
    assigned under its plan: that start exposed no traffic, so it did not use the permit. A start that
    failed after a subject was assigned (traffic may have reached the treatment) did use it."""
    row = conn.execute(
        "SELECT 1 FROM ab_online_runs r LEFT JOIN ab_online_stops s USING (plan_digest) WHERE r.permit_id=?"
        " AND (s.kind IS NULL OR s.kind <> 'start_failed'"
        " OR EXISTS (SELECT 1 FROM ab_assignments a WHERE a.plan_digest = r.plan_digest)"
        " OR EXISTS (SELECT 1 FROM ab_unknown_subjects u WHERE u.plan_digest = r.plan_digest))"
        " LIMIT 1",
        (permit_id,),
    ).fetchone()
    return row is not None


def permit_revoked(conn: sqlite3.Connection, permit_id: str) -> bool:
    """G03's revocation (its row or its audit entry: removing either one does not undo a revocation)."""
    row = conn.execute(
        "SELECT 1 FROM permit_revocations WHERE permit_id=? UNION ALL SELECT 1 FROM approval_audit"
        " WHERE kind='permit_revoked' AND permit_id=? LIMIT 1",
        (permit_id, permit_id),
    ).fetchone()
    return row is not None


@dataclass(frozen=True)
class Deactivated:
    binding: Binding | None  # the binding that was stopped now (None: none was open)
    doc: ExperimentDoc | None  # the stopped document written now (None: nothing to republish)
    run_stopped: bool  # the S06 run was stopped now (False: it had already ended)


def deactivate(
    paths: Any,
    case: str,
    *,
    kind: StopKind,
    reason: str,
    clock: Callable[[], datetime] | None = None,
    plan_digest: str | None = None,
) -> Deactivated:
    """Stop the case's open binding and its S06 run in one transaction, then publish the stopped document.
    `stopped`/`emergency`/`revoked`/`inconsistent` stop the run before its fixed end (its analysis is
    inconclusive); after the fixed end the binding ends as `ended`. With `plan_digest`, only the binding of
    that plan is stopped (a converging router never stops a newer one). Idempotent: with no open binding,
    an experiment document that still says `active` is republished as stopped."""
    from mlops_factory.abtest.analysis import micros
    from mlops_factory.abtest.store import ExperimentClosed, ExperimentNotRunning
    from mlops_factory.control.db import write_tx

    if kind not in STOP_KINDS:
        raise ValueError(f"unknown stop kind {kind!r}")
    text = (reason.strip() or kind)[:200]
    stopped: Binding | None = None
    run_stopped = False
    with _ab_store(paths, clock) as store:
        c = store.connection
        with write_tx(c):
            b = open_binding(c, case)
            if b is not None and (plan_digest is None or b.plan_digest == plan_digest):
                when = store.now_in(c)
                end_kind: str = kind
                try:
                    when = store.stop_in(c, b.plan_digest, reason=f"{kind}: {text}")
                    run_stopped = True
                except (ExperimentClosed, ExperimentNotRunning):
                    if kind != "start_failed":
                        end_kind = "ended"  # the run had already ended (fixed end, superseded)
                c.execute(
                    "INSERT INTO ab_online_stops(plan_digest, kind, reason, at, at_us) VALUES (?,?,?,?,?)",
                    (b.plan_digest, end_kind, text, format_utc(when), micros(when)),
                )
                stopped = binding(c, b.plan_digest)
    doc = None
    try:
        current = read_experiment(paths, case)
    except OnlineError:
        current = None
    target = stopped
    if (
        current is not None
        and current.state == "active"
        and (target is None or current.plan_digest == target.plan_digest)
        and (plan_digest is None or current.plan_digest == plan_digest)
    ):
        stop_kind = (target.stop_kind if target is not None else kind) or kind
        doc = publish_experiment(
            paths,
            case=case,
            state="stopped",
            experiment_id=current.experiment_id,
            plan_digest=current.plan_digest,
            arms=current.arms,
            route_generation=current.route_generation,
            stop_kind=stop_kind,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        )
    return Deactivated(stopped, doc, run_stopped)


# ----------------------------------------------------------------------------- subjects


def subject_of(
    unit: str,
    records: Sequence[Mapping[str, Any]],
    record_digest: Callable[[Mapping[str, Any]], str] | None = None,
) -> str | None:
    """The one subject of a request's records under the plan's unit (None: unknown). Raises
    `MixedSubjects` when the records have different subjects and ValueError for an unusable subject
    (e.g. longer than `assignment.MAX_SUBJECT_CHARS`)."""
    from mlops_factory.interfaces.cases import TimeFormatError, parse_time

    if not records:
        raise MixedSubjects("a request without records has no subject")
    found: set[str | None] = set()
    for r in records:
        s: str | None
        if unit == "customer":
            value = r.get("customer_id")
            s = normalize_subject(value) if isinstance(value, str) else None
        elif unit == "input_digest":
            if record_digest is None:
                raise ValueError("the input_digest unit needs the record digest key")
            s = record_digest(r)
        elif unit == "origin_day":
            try:
                s = parse_time(r.get("origin")).date().isoformat()
            except (TimeFormatError, ValueError):
                s = None
        else:
            raise ValueError(f"unknown experiment unit {unit!r}")
        found.add(s)
        if len(found) > 1:
            raise MixedSubjects("the records of one request belong to different subjects")
    return found.pop()


# ----------------------------------------------------------------------------- claims


@dataclass(frozen=True)
class Claim:
    """The assignment the router sends with a request (and the worker records)."""

    plan_digest: str
    experiment_id: str
    arm: str  # the assigned arm (never rewritten, also when another arm answers)
    subject: str | None  # None: an unknown subject served by control and excluded (control_excluded)
    probability: float | None  # the arm's planned probability (None when excluded)
    fallback: str | None = None  # the reason control answers for a treatment subject

    @classmethod
    def of(cls, decision: AssignmentDecision, fallback: str | None = None) -> Claim:
        return cls(
            plan_digest=decision.plan_digest,
            experiment_id=decision.experiment_id,
            arm=decision.arm,
            subject=decision.subject_id if decision.in_experiment else None,
            probability=decision.probability if decision.in_experiment else None,
            fallback=fallback,
        )

    def with_fallback(self, reason: str) -> Claim:
        return Claim(self.plan_digest, self.experiment_id, self.arm, self.subject, self.probability, reason)

    def contract(self) -> Assignment:
        return Assignment(
            experiment_id=self.experiment_id,
            subject_id=self.subject,
            arm=self.arm,
            probability=self.probability,
        )

    def headers(self) -> dict[str, str]:
        out = {H_PLAN: self.plan_digest, H_EXPERIMENT: self.experiment_id, H_ARM: self.arm}
        if self.subject is not None:
            out[H_SUBJECT] = quote(self.subject, safe="")
        if self.probability is not None:
            out[H_PROBABILITY] = repr(float(self.probability))
        if self.fallback is not None:
            out[H_FALLBACK] = self.fallback
        return out

    @classmethod
    def from_headers(cls, get: Callable[[str], str | None]) -> Claim | None:
        """The claim of a request's headers; None without any claim header; ValueError if malformed."""
        values = {h: get(h) for h in CLAIM_HEADERS}
        if all(v is None for v in values.values()):
            return None
        plan, exp, arm = values[H_PLAN], values[H_EXPERIMENT], values[H_ARM]
        if plan is None or not _DIGEST.fullmatch(plan):
            raise ValueError("the assignment's plan digest is missing or malformed")
        if exp is None or not _IDENT.fullmatch(exp) or arm is None or not _IDENT.fullmatch(arm):
            raise ValueError("the assignment's experiment id or arm is missing or malformed")
        subject: str | None = None
        if values[H_SUBJECT] is not None:
            try:
                subject = normalize_subject(unquote(values[H_SUBJECT] or "", errors="strict"))
            except (UnicodeDecodeError, ValueError):
                raise ValueError("the assignment's subject is malformed") from None
            if subject is None:
                raise ValueError("the assignment's subject is empty")
        prob: float | None = None
        if values[H_PROBABILITY] is not None:
            try:
                prob = float(values[H_PROBABILITY] or "")
            except ValueError:
                raise ValueError("the assignment's probability is not a number") from None
            if not (math.isfinite(prob) and 0.0 < prob < 1.0):
                raise ValueError("the assignment's probability is not in (0, 1)")
        if (subject is None) != (prob is None):
            raise ValueError("an assigned subject has a probability (an excluded one has neither)")
        fallback = values[H_FALLBACK]
        if fallback is not None and not _CODE.fullmatch(fallback):
            raise ValueError("the fallback reason is malformed")
        return cls(plan, exp, arm, subject, prob, fallback)


@dataclass(frozen=True)
class Served:
    """What a worker records of a checked claim (the S06 prediction row at completion)."""

    plan_digest: str
    subject: str | None
    assigned_arm: str
    served_arm: str
    fallback: str | None


def check_claim(
    conn: sqlite3.Connection,
    plan: ABPlan,
    claim: Claim,
    *,
    case: str,
    release_id: str,
    candidate: str,
    subject: str | None,
    now_us: int,
) -> Served:
    """The worker's check of a claim against the binding (raises `ClaimRefused`, or `ClaimStale` when
    the claim's plan is not the case's running experiment). `plan` is the plan named by the claim, read
    from the control database; `subject` the subject of the request's records as the worker computed it.
    The arm the worker serves is the one its own release is bound to: the claimed arm itself, or control
    answering for a treatment subject as a fallback with one of the router's reason codes."""
    from mlops_factory.abtest.assignment import assign

    b = active_binding(conn, case, now_us)
    if b is None or b.plan_digest != claim.plan_digest:
        raise ClaimStale("the assignment names a plan that is not this case's running experiment")
    if plan.experiment_id != claim.experiment_id or b.experiment_id != claim.experiment_id:
        raise ClaimRefused("the assignment names another experiment than its plan")
    arms = {a.name: a for a in plan.arms}
    if claim.arm not in arms:
        raise ClaimRefused("the assignment names an arm the plan does not have")
    mine = b.arm_of(release_id, candidate)
    if mine is None:
        raise ClaimRefused("this worker's release serves no arm of the experiment")
    if claim.fallback is not None:
        if claim.fallback not in FALLBACK_REASONS:
            raise ClaimRefused("the fallback reason is not one of the router's codes")
        if arms[claim.arm].role != "treatment" or mine.role != "control":
            raise ClaimRefused("only the control arm answers, as a fallback, for a treatment subject")
    elif mine.arm != claim.arm:
        raise ClaimRefused(
            f"the assignment names arm {claim.arm}; this worker's release serves arm {mine.arm}"
        )
    if claim.subject is None:
        if (
            plan.unknown_subject != "control_excluded"
            or claim.arm != plan.control.name
            or claim.fallback is not None
            or subject is not None
        ):
            raise ClaimRefused("only a request without a subject is served by control as excluded")
    else:
        if subject != claim.subject:
            raise ClaimRefused("the assignment's subject is not the subject of the request's records")
        if claim.probability is None or abs(claim.probability - arms[claim.arm].probability) > 1e-12:
            raise ClaimRefused("the assignment's probability is not the plan's probability of the arm")
        if assign(plan, claim.subject, digest=claim.plan_digest).arm != claim.arm:
            raise ClaimRefused("the assignment is not the plan's assignment of the subject")
        row = conn.execute(
            "SELECT arm FROM ab_assignments WHERE plan_digest=? AND subject_id=?",
            (claim.plan_digest, claim.subject),
        ).fetchone()
        if row is None or row[0] != claim.arm:
            raise ClaimRefused("the assignment is not the subject's recorded assignment")
    return Served(claim.plan_digest, claim.subject, claim.arm, mine.arm, claim.fallback)


# ----------------------------------------------------------------------------- the router's side


def _agrees(doc: ExperimentDoc | None, b: Binding) -> bool:
    """The document is active and names the binding's plan and arms."""
    return (
        doc is not None
        and doc.state == "active"
        and doc.plan_digest == b.plan_digest
        and sorted((a.arm, a.role, a.release_id, a.candidate) for a in doc.arms)
        == sorted((a.arm, a.role, a.release_id, a.candidate) for a in b.arms)
    )


@dataclass(frozen=True)
class Applied:
    """The case's running experiment as the router applies it to a route: the binding (authoritative),
    the document that agrees with it, the plan, and the arms with their upstreams resolved now (control:
    the route's worker; treatment: its live slot, or None when no worker can be its)."""

    doc: ExperimentDoc
    plan: ABPlan
    binding: Binding
    control: ArmBinding
    treatment: ArmBinding | None

    @property
    def digest(self) -> str:
        return self.binding.plan_digest

    def arm(self, name: str) -> ArmBinding | None:
        return next((a for a in (self.control, self.treatment) if a is not None and a.arm == name), None)

    def arm_of_release(self, release_id: str) -> ArmBinding | None:
        b = self.binding.arms
        found = next((a for a in b if a.release_id == release_id), None)
        if found is None:
            return None
        return self.control if found.role == "control" else self.treatment


class RouterExperiments:
    """The router's experiment state (see the module docstring), on one control-database connection
    bounded by `timeout_s`.

    Per request, `applied(route)` reads the case's running binding from the database (authoritative) and
    applies it only when (a) the experiment document (re-read when its file changes, `get`) is active and
    names the same plan and arms, (b) the binding's control release is the route's release, (c) the plan
    read by digest has the binding's experiment, case and candidates, and (d) the binding's permit is not
    revoked. Arms are identified by release and candidate, never by a port: the control's worker is the
    route's, the treatment's is its live slot record (S08), else the upstream it was started on unless
    the route now uses that port. A running binding the router cannot apply is converged to a safe state
    at once: it is stopped (`inconsistent`, or `revoked`, recorded with the reason; the S06 run is
    `stopped`, so its analysis is inconclusive) and the request is served by the route outside any
    experiment - never refused because of it. A stop is irreversible, so it is never decided on a cached
    view or a failed read: before a document mismatch stops anything, the file is read again (`read_now`);
    a read error answers that request 503 and nothing is stopped. The kill switch, revocations and slot
    records are re-read at most every STATE_TTL_S."""

    def __init__(
        self,
        doc_path: Path,
        case: str,
        *,
        db_path: Path | None,
        timeout_s: float = 0.5,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.doc_path = Path(doc_path)
        self.case = case
        self.db_path = db_path
        self.runtime = self.doc_path.parent.parent  # .factory/runtime
        self.timeout_s = float(timeout_s)
        self.clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))
        self.doc: ExperimentDoc | None = None
        self.counts: Counter[str] = Counter()
        self._stamp: tuple[int, int, int] | None = None
        self._doc_lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._deadline = math.inf
        self._plans: dict[str, ABPlan] = {}
        self._kill: tuple[float, bool] = (-math.inf, False)
        self._revoked: dict[str, tuple[float, bool]] = {}
        self._slots: tuple[float, dict[str, str]] = (-math.inf, {})
        self._digester: Any = None
        self.store: Any = None
        if db_path is not None:
            from mlops_factory.abtest.store import ABStore
            from mlops_factory.control.db import connect, migrate

            conn = connect(db_path)
            for attempt in range(3):  # two processes migrating a fresh database at once
                try:
                    migrate(conn)
                    break
                except sqlite3.OperationalError:
                    if attempt == 2:
                        conn.close()
                        raise
                    time.sleep(0.05 * (attempt + 1))
            conn.set_progress_handler(lambda: 1 if time.monotonic() > self._deadline else 0, 1000)
            self.store = ABStore(conn, clock=clock)

    def close(self) -> None:
        if self.store is not None:
            with contextlib.suppress(sqlite3.Error):
                self.store.close()

    @property
    def paths(self) -> Any:
        from mlops_factory.paths import FactoryPaths

        assert self.db_path is not None
        return FactoryPaths(Path(self.db_path).parent.parent)

    # ------------------------------------------------------------------ document

    def get(self) -> ExperimentDoc | None:
        """The experiment document as last read, re-read when its file changes. The file's stamp is
        remembered only after a successful read: a read that fails (e.g. EMFILE) is tried again on the
        next request. Any valid document of this case is taken - also a lower generation or a new file
        (a removed document is followed by generation 0): the binding, not the generation, decides
        whether it is applied."""
        with self._doc_lock:
            try:
                st = self.doc_path.stat()
            except FileNotFoundError:
                self.doc, self._stamp = None, None  # removed: no document (the binding decides)
                return None
            except OSError:
                return self.doc  # cannot look now: the last document, read again next time
            stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
            if stamp != self._stamp:
                try:
                    doc = self._parse(self.doc_path.read_text(encoding="utf-8"))
                except OSError as exc:
                    log.warning("experiment document not read (%s): tried again", type(exc).__name__)
                    return self.doc
                self._stamp = stamp
                self._take(doc)
            return self.doc

    def read_now(self) -> ExperimentDoc | None:
        """The document read from its file now, bypassing the cache (None: no file, or content that is
        not a valid document of this case). A read error is ExperimentUnavailable: the request is
        answered 503 and retried, it is never a reason to stop an experiment."""
        with self._doc_lock:
            try:
                st = self.doc_path.stat()
                text = self.doc_path.read_text(encoding="utf-8")
            except FileNotFoundError:
                self.doc, self._stamp = None, None
                return None
            except OSError as exc:
                raise ExperimentUnavailable(
                    f"the experiment document cannot be read now ({type(exc).__name__})"
                ) from exc
            doc = self._parse(text)
            self._stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
            self._take(doc)
            return self.doc

    def _parse(self, text: str) -> ExperimentDoc | None:
        try:
            doc = ExperimentDoc.model_validate(json.loads(text))
        except (ValueError, ValidationError) as exc:
            log.warning("experiment document is not valid: %s", type(exc).__name__)
            return None
        if doc.case != self.case:
            log.warning("experiment document names case %s, not %s", doc.case, self.case)
            return None
        return doc

    def _take(self, doc: ExperimentDoc | None) -> None:
        if doc is not None and doc != self.doc:
            log.info(
                "experiment %s generation %d: %s (plan %s)",
                doc.experiment_id,
                doc.generation,
                doc.state,
                doc.plan_digest,
            )
        self.doc = doc

    @contextlib.contextmanager
    def _bounded(self) -> Generator[Any]:
        if self.store is None:
            raise ExperimentUnavailable("the router has no record store for experiments")
        if not self._db_lock.acquire(timeout=self.timeout_s):
            raise ExperimentUnavailable("the experiment record store is busy in this process")
        try:
            self.store.connection.execute(f"PRAGMA busy_timeout={max(1, int(self.timeout_s * 1000))}")
            self._deadline = time.monotonic() + self.timeout_s
            yield self.store
        finally:
            self._deadline = math.inf
            self._db_lock.release()

    def _plan(self, digest: str) -> ABPlan:
        plan = self._plans.get(digest)
        if plan is not None:
            return plan
        try:
            with self._bounded() as store:
                loaded: ABPlan = store.plan(digest)
        except ExperimentUnavailable:
            raise
        except Exception as exc:
            raise ExperimentUnavailable(
                f"the experiment's plan cannot be read ({type(exc).__name__})"
            ) from exc
        self._plans[digest] = loaded
        return loaded

    def running(self) -> Binding | None:
        """The case's running binding (read now; ExperimentUnavailable if it cannot be read)."""
        from mlops_factory.abtest.analysis import micros

        if self.store is None:
            return None  # without a record store there is no experiment the router could record
        try:
            with self._bounded() as store:
                return active_binding(store.connection, self.case, micros(self.clock()))
        except sqlite3.Error as exc:
            raise ExperimentUnavailable(
                f"the experiment binding cannot be read ({type(exc).__name__})"
            ) from exc

    def _permit_revoked(self, permit_id: str) -> bool:
        t = time.monotonic()
        hit = self._revoked.get(permit_id)
        if hit is not None and t - hit[0] < STATE_TTL_S:
            return hit[1]
        try:
            with self._bounded() as store:
                value = permit_revoked(store.connection, permit_id)
        except sqlite3.Error as exc:
            raise ExperimentUnavailable(f"the permit's state cannot be read ({type(exc).__name__})") from exc
        self._revoked[permit_id] = (t, value)
        return value

    def _slot_upstreams(self) -> dict[str, str]:
        """candidate -> upstream of the case's slot records with a process (S08), re-read every
        STATE_TTL_S. The answer of whatever listens there is still checked (identity headers)."""
        t = time.monotonic()
        at, found = self._slots
        if t - at < STATE_TTL_S:
            return found
        out: dict[str, str] = {}
        with contextlib.suppress(Exception):  # an unreadable directory: no slot is known
            from mlops_factory.runtime.manifest import SlotRecord

            for path in sorted((self.runtime / "slots").glob(f"{self.case}-*.json")):
                with contextlib.suppress(Exception):
                    rec = SlotRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
                    if (
                        rec.case == self.case
                        and rec.process is not None
                        and path.name == f"{rec.case}-{rec.port}.json"
                    ):
                        out[rec.candidate] = f"http://{LOOPBACK}:{rec.port}"
        self._slots = (t, out)
        return out

    def _converge(self, b: Binding, kind: StopKind, reason: str) -> None:
        """Stop a running binding the router cannot apply (recorded), so the case is served safely."""
        try:
            deactivate(
                self.paths, self.case, kind=kind, reason=reason, clock=self.clock, plan_digest=b.plan_digest
            )
        except Exception as exc:
            raise ExperimentUnavailable(
                f"the experiment could not be stopped ({type(exc).__name__})"
            ) from exc
        self.counts[f"stopped_{kind}"] += 1
        log.error("experiment %s stopped by the router (%s): %s", b.experiment_id, kind, reason)

    def applied(self, route: Any) -> Applied | None:
        """The running experiment applied to `route` (see the class docstring), or None: no running
        binding, or one this router has just stopped because it could not apply it. Raises
        `ExperimentUnavailable` when the state cannot be read or a stop cannot be recorded (503)."""
        b = self.running()
        if b is None:
            return None
        if b.permit_id is not None and self._permit_revoked(b.permit_id):
            self._converge(b, "revoked", f"the permit {b.permit_id} of the treatment was revoked")
            return None
        doc = self.get()
        if not _agrees(doc, b):
            doc = self.read_now()  # never stop on a cached view: read the file itself (an error is a 503)
            if not _agrees(doc, b):
                self._converge(b, "inconsistent", "the experiment document does not match its binding")
                return None
        assert doc is not None
        c = b.control
        if route is None or (c.release_id, c.candidate) != (route.release_id, route.candidate):
            self._converge(b, "inconsistent", "the route no longer serves the control arm's release")
            return None
        plan = self._plan(b.plan_digest)
        by_name = {a.name: a for a in plan.arms}
        if (
            plan.experiment_id != b.experiment_id
            or plan.case != self.case
            or plan.evidence != "online"
            or any(
                a.arm not in by_name
                or by_name[a.arm].role != a.role
                or (by_name[a.arm].candidate is not None and by_name[a.arm].candidate != a.candidate)
                for a in b.arms
            )
        ):
            self._converge(b, "inconsistent", "the binding does not match its plan")
            return None
        control = c.model_copy(update={"upstream": route.upstream})
        t = b.treatment
        upstream = self._slot_upstreams().get(t.candidate, t.upstream)
        treatment = None if upstream == route.upstream else t.model_copy(update={"upstream": upstream})
        return Applied(doc, plan, b, control, treatment)

    def _record_digest(self) -> Callable[[Mapping[str, Any]], str]:
        if self._digester is None:
            from mlops_factory.serving.records import RecordDigester

            assert self.db_path is not None
            self._digester = RecordDigester.for_control_db(self.db_path)
        digester = self._digester

        def digest(record: Mapping[str, Any]) -> str:
            return str(digester.record_digest(record))

        return digest

    def subject(self, applied: Applied, records: Sequence[Mapping[str, Any]]) -> str | None:
        """The request's subject (MixedSubjects, ValueError; ExperimentUnavailable without the key)."""
        digest_fn = None
        if applied.plan.unit == "input_digest":
            if self.db_path is None:
                raise ExperimentUnavailable("no record digest key without a control database")
            from mlops_factory.serving.records import DigestKeyUnavailable

            fn = self._record_digest()

            def digest_fn(record: Mapping[str, Any]) -> str:
                try:
                    return fn(record)
                except DigestKeyUnavailable as exc:
                    raise ExperimentUnavailable("the record digest key is unavailable") from exc

        return subject_of(applied.plan.unit, records, digest_fn)

    def assign(self, applied: Applied, subject: str | None) -> AssignmentDecision | None:
        """The subject's (first-recorded) assignment, recorded through `ABStore.assign` with the plan's
        digest. None: an unknown subject the plan refuses (counted by the store). Raises `ExperimentOver`
        when the run is no longer running and `ExperimentUnavailable` when it cannot be recorded."""
        from mlops_factory.abtest.store import ABError, ExperimentClosed, ExperimentNotRunning

        try:
            with self._bounded() as store:
                return store.assign(applied.digest, subject)  # type: ignore[no-any-return]  # ty: ignore[unsound-return]
        except UnknownSubject:
            self.counts["refused_unknown_subject"] += 1
            return None
        except (ExperimentClosed, ExperimentNotRunning) as exc:
            self.counts["run_over"] += 1
            raise ExperimentOver(str(exc)) from exc
        except ExperimentUnavailable:
            raise
        except (ABError, sqlite3.Error, ValueError) as exc:
            raise ExperimentUnavailable(
                f"the assignment could not be recorded ({type(exc).__name__})"
            ) from exc

    def kill_switch(self) -> bool:
        """The W03 kill switch (`factory stop`), read at most every STATE_TTL_S; a failed read is
        ExperimentUnavailable (the router answers 503 rather than guess)."""
        t = time.monotonic()
        at, value = self._kill
        if t - at < STATE_TTL_S:
            return value
        try:
            with self._bounded() as store:
                row = store.connection.execute("SELECT value FROM flags WHERE name='stop'").fetchone()
        except sqlite3.Error as exc:
            raise ExperimentUnavailable(f"the kill switch cannot be read ({type(exc).__name__})") from exc
        stopped: bool = row is not None and row[0] == "1"
        self._kill = (t, stopped)
        return stopped

    def snapshot(self) -> dict[str, Any]:
        doc = self.get()
        running: str | None = None
        with contextlib.suppress(Exception):
            b = self.running()
            running = None if b is None else b.plan_digest
        return {
            "document": None
            if doc is None
            else {
                "generation": doc.generation,
                "state": doc.state,
                "experiment_id": doc.experiment_id,
                "plan_digest": doc.plan_digest,
                "arms": [a.model_dump(mode="json") for a in doc.arms],
                "stop_kind": doc.stop_kind,
            },
            "running_plan": running,
            "records": self.store is not None,
            "counts": dict(sorted(self.counts.items())),
        }

    # ------------------------------------------------------------------ exposures and outcomes

    def _prediction(self, store: Any, prediction_id: str) -> tuple[str, str] | None:
        row = store.connection.execute(
            "SELECT p.plan_digest, p.subject_id FROM ab_predictions p JOIN ab_plans l USING (plan_digest)"
            " WHERE p.prediction_id=? AND l.case_id=?",
            (prediction_id, self.case),
        ).fetchone()
        return None if row is None else (str(row[0]), str(row[1]))

    def record_exposure(self, body: object) -> tuple[int, dict[str, Any]]:
        """One exposure `{"exposure_id", "prediction_id", "shown": bool, "reason": code | null}` of a
        prediction generated under an experiment of this case, at the store's now (see ADR-0053)."""
        from mlops_factory.abtest.store import ABError, ExperimentClosed, ExposureRow, RecordError

        if not isinstance(body, dict) or set(body) - {"exposure_id", "prediction_id", "shown", "reason"}:
            return 422, _err("invalid_exposure", "fields: exposure_id, prediction_id, shown, reason")
        eid, pid, shown, reason = (body.get(k) for k in ("exposure_id", "prediction_id", "shown", "reason"))
        if not (
            isinstance(eid, str) and _KEY.fullmatch(eid) and isinstance(pid, str) and _KEY.fullmatch(pid)
        ):
            return 422, _err("invalid_exposure", "exposure_id and prediction_id are tokens [A-Za-z0-9._:-]")
        if not isinstance(shown, bool) or (
            reason is not None and not (isinstance(reason, str) and _CODE.fullmatch(reason))
        ):
            return 422, _err("invalid_exposure", "shown is a boolean; reason is a code [a-z0-9_] or null")
        if shown == (reason is not None):
            return 422, _err(
                "invalid_exposure", "a prediction that was not shown has a reason (a shown one none)"
            )
        try:
            with self._bounded() as store:
                ref = self._prediction(store, pid)
                if ref is None:
                    return 404, _err(
                        "unknown_prediction", "no prediction of an experiment of this case has that id"
                    )
                digest, _subject = ref
                new = store.record_exposures(
                    digest, [ExposureRow(eid, pid, shown, store.now(), None if shown else reason)]
                )
        except RecordError as exc:
            return 409, _err("duplicate_exposure", _clip(str(exc)))
        except ExperimentClosed as exc:
            return 409, _err("experiment_closed", _clip(str(exc)))
        except (ExperimentUnavailable, ABError, sqlite3.Error) as exc:
            return 503, _err("record_unavailable", f"the exposure was not recorded ({type(exc).__name__})")
        return (201 if new else 200), {"status": "recorded" if new else "replayed", "exposure_id": eid}

    def record_outcome(self, body: object) -> tuple[int, dict[str, Any]]:
        """One outcome `{"outcome_id", "prediction_id", "value", "event_at"}` of the subject of a
        prediction generated under an experiment of this case, observed now. The same id with the same
        subject, value and event time is a replay (nothing stored); another content under a stored id is
        stored as S06's conflicting duplicate (the analysis is then invalid) and answered 409."""
        from mlops_factory.abtest.analysis import micros
        from mlops_factory.abtest.store import ABError, ExperimentClosed, OutcomeRow, RecordError
        from mlops_factory.interfaces.cases import TimeFormatError, parse_time

        if not isinstance(body, dict) or set(body) != {"outcome_id", "prediction_id", "value", "event_at"}:
            return 422, _err("invalid_outcome", "fields: outcome_id, prediction_id, value, event_at")
        oid, pid, value, event = (body[k] for k in ("outcome_id", "prediction_id", "value", "event_at"))
        if not (
            isinstance(oid, str) and _KEY.fullmatch(oid) and isinstance(pid, str) and _KEY.fullmatch(pid)
        ):
            return 422, _err("invalid_outcome", "outcome_id and prediction_id are tokens [A-Za-z0-9._:-]")
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
            return 422, _err("invalid_outcome", "value is a finite number")
        try:
            event_at = parse_time(event)
        except (TimeFormatError, ValueError):
            return 422, _err("invalid_outcome", "event_at is a UTC time YYYY-MM-DDTHH:MM:SS[.ffffff]Z")
        try:
            with self._bounded() as store:
                ref = self._prediction(store, pid)
                if ref is None:
                    return 404, _err(
                        "unknown_prediction", "no prediction of an experiment of this case has that id"
                    )
                digest, subject = ref
                prior = store.connection.execute(
                    "SELECT subject_id, value, event_us FROM ab_outcomes"
                    " WHERE plan_digest=? AND outcome_id=?",
                    (digest, oid),
                ).fetchall()
                same = (subject, float(value), micros(event_at))
                if any((r[0], float(r[1]), int(r[2])) == same for r in prior):
                    return 200, {"status": "replayed", "outcome_id": oid}
                (status,) = store.record_outcomes(
                    digest, [OutcomeRow(oid, subject, float(value), event_at, store.now())]
                )
        except RecordError as exc:
            return 422, _err("invalid_outcome", _clip(str(exc)))
        except ExperimentClosed as exc:
            return 409, _err("experiment_closed", _clip(str(exc)))
        except (ExperimentUnavailable, ABError, sqlite3.Error) as exc:
            return 503, _err("record_unavailable", f"the outcome was not recorded ({type(exc).__name__})")
        if status == "conflict":
            return 409, _err(
                "duplicate_outcome",
                "this outcome id was recorded with another content; both are kept and the analysis reports "
                "a duplicate outcome",
            )
        return 201, {"status": status, "outcome_id": oid}


def _clip(text: str) -> str:
    return text[:300]


def _err(code: str, detail: str) -> dict[str, Any]:
    return {"error": code, "detail": detail}
