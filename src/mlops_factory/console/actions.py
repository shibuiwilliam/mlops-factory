"""Write operations of the console (Y06, ADR-0071): stop and resume, cancel, permits, review decisions.

The console adds no authority. Every operation here calls the module that already owns it and lets
`policy.decide` (directly, or through the desk that owns the operation) decide, after a fresh
authentication of the actor's token:

- `stop`: `control.budget.stop_all` (the kill switch, then each active job through the executor);
  `policy.decide` (operation `stop`) decides.
- `resume`: `Budget.set_flag`, the same call as `factory resume`; `policy.decide` (operation `stop`, because
  the policy has no `resume`) decides.
- `cancel_job`: `control.executor.Executor.stop_job`; `policy.decide` (operation `cancel_job`) decides.
- `cancel_workflow`: Temporal `WorkflowHandle.cancel`, as `factory temporal workflow cancel`;
  `policy.decide` (operation `cancel_job`) decides.
- `permit_preview`: `approval.permits.PermitDesk.review`, what the :8200 page shows (audited as presented);
  it changes no decision, but it writes the `review_presented` row a permit must name, so only the roles the
  policy lists for `approve_release` may ask for it (read from the policy; nothing is re-decided).
- `permit_issue`: `PermitDesk.issue`, the same path as the :8200 screen; the desk authenticates and calls
  `policy.decide(approve_release)`.
- `permit_revoke`: `PermitDesk.revoke`; the desk calls `policy.decide(revoke_permit)`.
- `review_decide`: `labeling.desk.ReviewDesk.decide` (hold, reject); the desk calls `policy.decide(review)`
  (reviewers only).

What a request carries. The signed-in session says who is asking; the operation is *re-authenticated*:
the body carries the actor token again (a `SecretStr`, never echoed, logged or audited), which must be
the token of the session's own actor (same actor, same role, same registered hash). A wrong token is a
403 `reauthentication_failed`, not a 401: a 401 means "no session" to the screens. A refusal of the
policy is a 403 (deny) or 409 (inconclusive); the agent and the service are refused here as well as by
the guard (`read_only_role`), so a caller that bypasses the guard still cannot write.

Request fields are closed: tokens, ids matching a pattern (digests, `permit-`, `job-`, `ri-`, workflow
ids), a case name, a number, a closed reason code, and one bounded free text, `reason` (200 characters,
no control characters, never the token). No request model can carry message text, an image, a customer
history or a label, and the review decision takes a reason *code*, never a label: the console never
shows an item's input, so the label actions (`label`, `correct`, `second_review`) stay on the review screen.

Every attempt is one `console_action` row of the approval audit (hash-chained, application-level
append-only; docs/design/10-security.md): who (actor, role), when, which operation, the request id and
the digest of the request, the reason, the target digest or id, and the outcome (`done`,
`already_done`, `replayed`, or the refusal's status, code and reasons). An invalid request and a refused
one are recorded too. Rows of invalid bodies and of failed re-authentication are budgeted per actor and
minute (`ConsoleAudit.record_limited`; the rest is counted in one summary row), so an authenticated person
cannot flood the audit; an allowed operation, a policy denial and a desk refusal are never limited.

Audit fails CLOSED for everything except the emergency stop. Before `cancel_job`, `cancel_workflow`,
`resume`, `permit_issue`, `permit_revoke` and `review_decide` act, an intent row (kind `console_intent`,
outcome `recorded`) is written; if that write fails, nothing is done and the answer is 503 `audit_failed`.
The outcome row (`console_action`) follows. An intent row without an outcome row marks an operation that
was interrupted. `stop` is deliberately FAIL-OPEN: an emergency stop must work while the audit database is
down. It acts first; if its row cannot be written the answer is a 503 `audit_failed` that says the stop was
carried out (the ledger's own flag event exists), and a resend is recorded as a replay. A refusal stays a
refusal when its own row cannot be written.

Idempotency. A request id (`request_id`, 8..128 characters) names one operation. The same id with the
same content returns the first answer (`replayed`, nothing is done twice; a double submit from the screen
is the same case); the same id with other content is a 409 `idempotency_conflict`. Where the effect is
final (a permit, a revocation, a decision, a cancellation) the first answer is returned. `stop` and
`resume` are about a state that others can change, so their replay does nothing and reports the state
the switch is in NOW. The operations are idempotent in their own right, so a restart of the console does
not break this: a flag already set is `already_done`, a permit key resent returns the permit, a revocation
is final, a terminal job stays terminal and a decision key resent returns the stored decision. Refusals
are not remembered: the same request may be sent again once its cause is gone.

Locking. There is no global lock: a slow operation (a job's stop, up to ~10 s; Temporal, up to 20 s; the
explanation check of a preview) must never delay an emergency stop beyond the screen's 15 s timeout. The
same request id is serialised (a double submit does one thing); an operation also takes a lock of its own
target (the job, the workflow, the permit, the item); `stop` and `resume` take only the request-id lock.

Messages. A refusal's reasons come from the desks and may quote a path of the project; every reason is
stripped of absolute paths before it is shown or audited. The token, the request body and paths never
reach a response, a log record or an audit row.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Protocol
from weakref import WeakValueDictionary

from pydantic import ConfigDict, Field, SecretStr, ValidationError, field_validator

from mlops_factory.approval.permits import ApprovalError, PermitDesk, PermitRequest
from mlops_factory.approval.tokens import load_token_hashes
from mlops_factory.canonical import digest_json, sha256_hex
from mlops_factory.contracts.base import CaseId, Digest, Operation, Role
from mlops_factory.contracts.manifests import ReleaseTarget
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import (
    ActorClaim,
    OperationRequest,
    PolicyContext,
    decide,
    load_policy,
)

from .auth import AUDIT_FAILURES_PER_WINDOW, ConsoleRuntime, RegistryUnavailable, Session
from .schemas import RequestModel
from .security import ConsoleError

LOG = logging.getLogger("mlops_factory.console")

AUDIT_KIND = "console_action"
MAX_REASON_CHARS = 200
MAX_REASONS = 10
RESULT_CACHE = 512
INTENT_KIND = "console_intent"
MAX_EXPIRY_HOURS = 168.0
WORKFLOW_TIMEOUT_S = 20.0

OPERATIONS = (
    "stop",
    "resume",
    "cancel_job",
    "cancel_workflow",
    "permit_preview",
    "permit_issue",
    "permit_revoke",
    "review_decide",
)
Outcome = Literal["done", "already_done", "replayed"]

JOB_ID = r"^job-[0-9a-f]{16}$"
PERMIT_ID = r"^permit-[0-9a-f]{16}$"
ITEM_ID = r"^ri-[0-9a-f]{24}$"
WORKFLOW_ID = r"^pipeline-[a-z]+-[0-9]{10}-[0-9]{10}-[0-9]{9}$"
RELEASE_ID = r"^rel-[0-9a-f]{64}$"
REQUEST_ID = r"^[a-z0-9][a-z0-9._:\-]{7,127}$"
SECRET_LIKE = re.compile(r"fct_[A-Za-z0-9_\-]{16,}")
HOLD_REASONS = ("needs_context", "unsure", "escalate")
REJECT_REASONS = ("input_insufficient", "input_unavailable", "out_of_scope", "duplicate")
ReviewReason = Literal[
    "needs_context",
    "unsure",
    "escalate",
    "input_insufficient",
    "input_unavailable",
    "out_of_scope",
    "duplicate",
]

RequestId = Annotated[str, Field(pattern=REQUEST_ID)]
Token = Annotated[SecretStr, Field(min_length=1, max_length=512)]
ReasonText = Annotated[str, Field(min_length=3, max_length=MAX_REASON_CHARS)]


# ----------------------------------------------------------------------------- requests


class ActionRequest(RequestModel):
    """What every operation carries: the token (re-authentication) and the request id (idempotency).
    Strict: a value is never coerced (`true` is not 1.0, `"1"` is not 1, a number is not a string)."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    token: Token
    request_id: RequestId


class ReasonedRequest(ActionRequest):
    reason: ReasonText

    @field_validator("reason")
    @classmethod
    def _plain(cls, value: str) -> str:
        text = value.strip()
        if len(text) < 3 or any(not c.isprintable() for c in text):
            raise ValueError("reason: 3..200 printable characters")
        if SECRET_LIKE.search(text):
            raise ValueError("reason: looks like a token")
        return text


class StopRequest(ReasonedRequest):
    """Set the kill switch (reason required)."""


class ResumeRequest(ReasonedRequest):
    """Clear the kill switch (reason required)."""


class CancelJobRequest(ReasonedRequest):
    job_id: Annotated[str, Field(pattern=JOB_ID)]


class CancelWorkflowRequest(ReasonedRequest):
    workflow_id: Annotated[str, Field(pattern=WORKFLOW_ID)]


class PermitPreviewRequest(RequestModel):
    """What the :8200 review page shows for one report: no token (it decides nothing), but audited."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    request_id: RequestId
    candidate: Digest
    evaluation_report: Digest


class PermitIssueRequest(ActionRequest):
    """The confirmed issue: the candidate and the evaluation report (both digests), the review digest
    the preview returned, and the release the human saw as current."""

    candidate: Digest
    evaluation_report: Digest
    case: CaseId
    review: Digest
    expected_current_release: Annotated[str, Field(pattern=RELEASE_ID)] | None = None
    expiry_hours: (
        Annotated[float, Field(strict=True, gt=0, le=MAX_EXPIRY_HOURS, allow_inf_nan=False)] | None
    ) = None


class PermitRevokeRequest(ReasonedRequest):
    permit_id: Annotated[str, Field(pattern=PERMIT_ID)]


class ReviewDecideRequest(ActionRequest):
    """Hold or reject one queue item with a closed reason code (the reviewer opened it on the review
    screen first; the console never shows an input)."""

    item_id: Annotated[str, Field(pattern=ITEM_ID)]
    expected_revision: Annotated[int, Field(ge=0, le=10_000, strict=True)]
    action: Literal["hold", "reject"]
    reason: ReviewReason

    @field_validator("reason")
    @classmethod
    def _fits_action(cls, value: str, info: Any) -> str:
        action = info.data.get("action")
        allowed = HOLD_REASONS if action == "hold" else REJECT_REASONS
        if action is not None and value not in allowed:
            raise ValueError(f"reason: one of {', '.join(allowed)} for {action}")
        return value


# ----------------------------------------------------------------------------- results


@dataclass(frozen=True)
class ActionResult:
    """What a carried-out operation reports (codes, ids and digests only)."""

    operation: str
    outcome: Outcome
    request_id: str
    at: datetime
    target: str | None = None
    result: str | None = None
    permit_id: str | None = None
    permit_digest: str | None = None
    expires_at: datetime | None = None
    candidate: str | None = None
    evaluation_report: str | None = None
    jobs_handled: int | None = None


@dataclass(frozen=True)
class PreviewResult:
    review: str
    candidate: str
    evaluation_report: str
    case: str
    verdict: str | None
    current_release: str | None
    issuable: bool
    problem_count: int
    problems: tuple[str, ...]
    settings_set: bool
    default_expiry_hours: float | None
    max_expiry_hours: float | None
    request_id: str
    at: datetime


@dataclass(frozen=True)
class _Done:
    """What `perform` returns: the fields of the result, and what to record about the target."""

    outcome: Literal["done", "already_done"]
    fields: dict[str, Any] = field(default_factory=dict)
    target: str | None = None
    case: str | None = None
    audit_extra: dict[str, Any] = field(default_factory=dict)  # for the audit row only, never the answer


# ----------------------------------------------------------------------------- providers


class WorkflowNotFound(Exception):
    """Temporal has no workflow with this id."""


class TemporalUnavailable(Exception):
    """No supervised Temporal server (or no client library) to ask."""


class WorkflowCanceller(Protocol):
    def cancel(
        self, paths: FactoryPaths, workflow_id: str
    ) -> Literal["cancel_requested", "already_finished"]:
        """Ask Temporal to cancel one workflow (raises `WorkflowNotFound`, `TemporalUnavailable`)."""


class TemporalCanceller:
    """The same call as `factory temporal workflow cancel ID`: the worker's stage gets SIGTERM, a grace
    period, then SIGKILL; outputs are quarantined and the hold settled (J03). A workflow that is not
    running is reported, not cancelled again."""

    def cancel(
        self, paths: FactoryPaths, workflow_id: str
    ) -> Literal["cancel_requested", "already_finished"]:
        try:
            from mlops_factory.orchestration import worker as wk
        except ImportError:
            raise TemporalUnavailable("the Temporal client library is not installed") from None
        try:
            address = wk.server_address(paths.factory)
        except wk.WorkerError as exc:
            LOG.error("temporal server unavailable (%s)", exc.code)
            raise TemporalUnavailable("no supervised Temporal server is running") from None

        async def go() -> Literal["cancel_requested", "already_finished"]:
            from temporalio.client import WorkflowExecutionStatus

            client = await wk.connect(address)
            handle = client.get_workflow_handle(workflow_id)
            try:
                desc = await handle.describe()
            except Exception as exc:
                if "not found" in str(exc).lower():
                    raise WorkflowNotFound(workflow_id) from None
                raise
            if desc.status != WorkflowExecutionStatus.RUNNING:
                return "already_finished"
            await handle.cancel()
            return "cancel_requested"

        try:
            return asyncio.run(asyncio.wait_for(go(), WORKFLOW_TIMEOUT_S))
        except (WorkflowNotFound, TemporalUnavailable):
            raise
        except Exception as exc:  # noqa: BLE001 - any client failure means Temporal cannot be asked
            LOG.error("workflow cancel failed with %s", type(exc).__name__)
            raise TemporalUnavailable("the Temporal server did not answer") from None


DeskFactory = Callable[[FactoryPaths, Mapping[str, tuple[str, Role]]], PermitDesk]
ReviewFactory = Callable[[FactoryPaths, Mapping[str, tuple[str, Role]]], Any]


def default_desk_factory() -> DeskFactory:
    """A `PermitDesk` per call (so a rotated token is never honoured), over one Model Card source
    (opened on first use, like `factory permit review`)."""
    cache: dict[str, Any] = {}

    def make(paths: FactoryPaths, tokens: Mapping[str, tuple[str, Role]]) -> PermitDesk:
        from mlops_factory.approval.review import tracked_model_cards
        from mlops_factory.runtime.releases import provider

        card = cache.get("card")
        if card is None:
            from mlops_factory.cases.anomaly.pipeline import open_tracking

            card = cache["card"] = tracked_model_cards(paths, open_tracking(paths.root))
        return PermitDesk(paths, tokens=tokens, current_release=provider(paths), model_card=card)

    return make


def default_review_factory(paths: FactoryPaths, tokens: Mapping[str, tuple[str, Role]]) -> Any:
    from mlops_factory.labeling.desk import ReviewDesk

    return ReviewDesk(paths, tokens=tokens)


# ----------------------------------------------------------------------------- the actions


_PATH_LIKE = re.compile(r"(?:(?<![\w.\-])~)?(?:/[\w.\-@+~]+){2,}/?|[A-Za-z]:\\(?:[^\\\s]+\\?)+|file://\S+")


def _scrub(text: str) -> str:
    """A message of a desk or of the system without absolute paths: they name the machine and the project."""
    return _PATH_LIKE.sub("[path]", text)


def _clip(text: str) -> str:
    text = _scrub(text)
    return text if len(text) <= MAX_REASON_CHARS else text[: MAX_REASON_CHARS - 3] + "..."


def _reasons(reasons: Any) -> list[str]:
    return [_clip(str(r)) for r in list(reasons)[:MAX_REASONS]] or ["the operation was refused"]


class ConsoleActions:
    """The operations of one console process. Construct with the runtime; providers are injectable."""

    def __init__(
        self,
        runtime: ConsoleRuntime,
        *,
        desk_factory: DeskFactory | None = None,
        review_factory: ReviewFactory | None = None,
        canceller: WorkflowCanceller | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.runtime = runtime
        self._desk_factory = desk_factory or default_desk_factory()
        self._review_factory = review_factory or default_review_factory
        self._canceller: WorkflowCanceller = canceller or TemporalCanceller()
        self._now = now or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()  # guards the two tables below, never held across an operation
        self._locks: WeakValueDictionary[str, threading.Lock] = WeakValueDictionary()
        self._results: OrderedDict[tuple[str, str, str], tuple[str, ActionResult]] = OrderedDict()

    # -- plumbing

    @property
    def paths(self) -> FactoryPaths:
        if self.runtime.paths is None:
            raise ConsoleError(503, "no_project", ["the console has no project"])
        return self.runtime.paths

    def _named_lock(self, name: str) -> threading.Lock:
        with self._lock:
            lock = self._locks.get(name)
            if lock is None:
                lock = self._locks[name] = threading.Lock()
            return lock

    def _audit(
        self,
        outcome: str,
        sess: Session,
        detail: dict[str, Any],
        token: str | None,
        *,
        kind: str = AUDIT_KIND,
        bucket: str | None = None,
    ) -> None:
        audit = self.runtime.audit
        if audit is None:
            raise RuntimeError("no audit trail")
        safe = _redact(detail, token)
        if bucket is None:
            audit.record(kind, outcome, actor_id=sess.actor_id, actor_role=sess.role, detail=safe)
        else:  # budgeted per actor and window: the rest is counted in one summary row
            audit.record_limited(
                f"{bucket}:{sess.actor_id}",
                AUDIT_FAILURES_PER_WINDOW,
                kind,
                outcome,
                actor_id=sess.actor_id,
                actor_role=sess.role,
                detail=safe,
            )

    def _record_refusal(
        self,
        sess: Session,
        operation: str,
        exc: ConsoleError,
        detail: dict[str, Any],
        token: str | None,
    ) -> None:
        body = {
            **detail,
            "operation": operation,
            "outcome": "refused",
            "status": exc.status,
            "code": exc.code,
            "reasons": _reasons(exc.reasons),
        }
        # only what an authenticated person can repeat at will is budgeted; an allowed operation, a policy
        # denial and a desk refusal are always recorded
        bucket = {"invalid_request": "invalid", "reauthentication_failed": "reauth"}.get(exc.code)
        try:
            self._audit("deny", sess, body, token, bucket=bucket)
        except Exception as audit_exc:  # noqa: BLE001 - a refusal stays a refusal when the audit is down
            LOG.error("console audit failed for %s (%s)", operation, type(audit_exc).__name__)

    def record_invalid(self, sess: Session, operation: str, reasons: list[str]) -> None:
        """A request that did not parse is an attempt too: one refused row (field names and rules only)."""
        exc = ConsoleError(422, "invalid_request", reasons)
        self._record_refusal(sess, operation, exc, {"request_id": None}, None)

    def _reauthenticate(self, sess: Session, token: str) -> None:
        try:
            who = self.runtime.identify(token)
        except RegistryUnavailable:
            raise ConsoleError(503, "registry_unavailable", ["the actor registry cannot be read"]) from None
        same = (
            who is not None
            and who[0] == sess.actor_id
            and who[1] == sess.role
            and who[2] == sess.token_sha256
        )
        if not same:
            raise ConsoleError(
                403,
                "reauthentication_failed",
                ["the token is not the signed-in actor's registered token"],
            )

    def _decide(self, op: Operation, sess: Session, token: str, evidence: dict[str, Any]) -> None:
        """`policy.decide` for an operation that has no desk of its own. Deny: 403; inconclusive: 409."""
        paths = self.paths
        try:
            policy = load_policy(paths.root)
            hashes = load_token_hashes(paths)
            stopped = _flag_set(paths)
        except Exception as exc:  # noqa: BLE001 - nothing is decided on an unreadable policy or ledger
            LOG.error("policy inputs unreadable (%s)", type(exc).__name__)
            raise ConsoleError(
                503, "policy_unavailable", ["the operation policy or the ledger cannot be read"]
            ) from None
        ctx = PolicyContext(
            policy=policy, autonomy=None, now=self._now(), token_hashes=hashes, stopped=stopped
        )
        decision = decide(
            OperationRequest(op.value, ActorClaim(sess.actor_id, sess.role, token), evidence=evidence), ctx
        )
        if decision.outcome == "deny":
            raise ConsoleError(403, "policy_denied", _reasons(decision.reasons))
        if decision.outcome == "inconclusive":
            raise ConsoleError(409, "policy_inconclusive", _reasons(decision.reasons))

    def _run(
        self,
        operation: str,
        sess: Session,
        req: ActionRequest,
        perform: Callable[[], _Done],
        *,
        gate: Callable[[str], None] | None = None,
        fields: dict[str, Any],
        reason: str | None = None,
        lock: str | None = None,
        fail_open: bool = False,
        refresh: Callable[[ActionResult], ActionResult] | None = None,
    ) -> ActionResult:
        """The one pipeline of every operation: default deny for a read-only role, fresh authentication,
        the decision, the idempotency check, an intent row (not for a fail-open `stop`), the operation, and
        one `console_action` row. `lock` names the target (the job, the permit ...); `refresh` makes a
        replay report the state as it is now instead of the first answer."""
        token = req.token.get_secret_value()
        request_digest = digest_json({"operation": operation, "actor": sess.actor_id, "request": fields})
        detail: dict[str, Any] = {
            "operation": operation,
            "request_id": req.request_id,
            "request_digest": request_digest,
            **fields,
        }
        if reason is not None:
            detail["reason"] = reason
            detail["reason_digest"] = "sha256:" + sha256_hex(reason.encode("utf-8"))
        key = (sess.actor_id, operation, req.request_id)
        names = sorted({f"req:{key[0]}:{key[1]}:{key[2]}", *([f"target:{lock}"] if lock else [])})
        with ExitStack() as stack:
            for name in names:  # a fixed order: no two operations wait for each other
                stack.enter_context(self._named_lock(name))
            try:
                if self.runtime.audit is None and not fail_open:
                    raise ConsoleError(503, "audit_unavailable", ["the audit trail is not available"])
                if sess.read_only:
                    raise ConsoleError(
                        403, "read_only_role", [f"the {sess.role.value} role is read-only in the console"]
                    )
                self._reauthenticate(sess, token)
                if gate is not None:
                    gate(token)
                with self._lock:
                    known = self._results.get(key)
                    if known is not None:
                        self._results.move_to_end(key)
                if known is not None:
                    if known[0] != request_digest:
                        raise ConsoleError(
                            409,
                            "idempotency_conflict",
                            ["this request id was used for a different request"],
                        )
                    replay = replace(known[1], outcome="replayed", at=self._now())
                    if refresh is not None:
                        replay = refresh(replay)
                    self._record_success(sess, operation, detail, replay, token, target=None)
                    return replay
                if not fail_open:
                    self._record_intent(sess, operation, detail, token)
                done = perform()
            except ConsoleError as exc:
                self._record_refusal(sess, operation, exc, detail, token)
                raise
            except Exception as exc:  # noqa: BLE001 - an unexpected failure is an attempt that failed
                LOG.error("%s failed with %s", operation, type(exc).__name__)
                failed = ConsoleError(500, "internal_error", ["the console could not complete the operation"])
                self._record_refusal(sess, operation, failed, detail, token)
                raise failed from None
            result = ActionResult(
                operation=operation,
                outcome=done.outcome,
                request_id=req.request_id,
                at=self._now(),
                target=done.target,
                **done.fields,
            )
            try:
                self._record_success(
                    sess,
                    operation,
                    {**detail, **done.audit_extra},
                    result,
                    token,
                    target=done.target,
                    case=done.case,
                )
            except Exception as exc:  # noqa: BLE001 - the row failed: say so, whatever the cause
                LOG.error("console audit failed for %s (%s)", operation, type(exc).__name__)
                # the operation happened: remembered (a resend is a replay) and said plainly
                self._remember(sess, operation, req.request_id, request_digest, result)
                raise ConsoleError(
                    503,
                    "audit_failed",
                    [
                        "the operation was carried out, but the console's audit row could not be written; "
                        "the module's own record exists"
                    ],
                ) from None
            self._remember(sess, operation, req.request_id, request_digest, result)
            return result

    def _record_intent(self, sess: Session, operation: str, detail: dict[str, Any], token: str) -> None:
        """Written BEFORE the operation acts. If it cannot be written nothing is done (fail closed)."""
        try:
            self._audit("recorded", sess, {**detail, "outcome": "intent"}, token, kind=INTENT_KIND)
        except Exception as exc:  # noqa: BLE001
            LOG.error("console audit failed for %s (%s)", operation, type(exc).__name__)
            raise ConsoleError(
                503,
                "audit_failed",
                ["nothing was done: the audit trail could not record the intent first"],
            ) from None

    def _remember(
        self, sess: Session, operation: str, request_id: str, request_digest: str, result: ActionResult
    ) -> None:
        with self._lock:
            self._results[(sess.actor_id, operation, request_id)] = (request_digest, result)
            while len(self._results) > RESULT_CACHE:
                self._results.popitem(last=False)

    def _record_success(
        self,
        sess: Session,
        operation: str,
        detail: dict[str, Any],
        result: ActionResult,
        token: str | None,
        *,
        target: str | None,
        case: str | None = None,
    ) -> None:
        body = {
            **detail,
            "outcome": result.outcome,
            "target": result.target if result.target is not None else target,
            "case": case,
            "result": result.result,
            "permit_id": result.permit_id,
            "permit_digest": result.permit_digest,
            "jobs_handled": result.jobs_handled,
        }
        self._audit("allow", sess, {k: v for k, v in body.items() if v is not None}, token)

    # -- kill switch

    def _switch_now(self) -> Literal["set", "clear"]:
        try:
            return "set" if _flag_set(self.paths) else "clear"
        except Exception as exc:  # noqa: BLE001
            LOG.error("kill switch unreadable (%s)", type(exc).__name__)
            raise ConsoleError(503, "ledger_unavailable", ["the control ledger could not be read"]) from None

    def stop(self, sess: Session, req: StopRequest) -> ActionResult:
        """FAIL-OPEN on purpose (see the module docstring): no intent row, and it does not need the audit."""

        def perform() -> _Done:
            from mlops_factory.control.budget import Budget, stop_all
            from mlops_factory.control.executor import Executor
            from mlops_factory.control.ledger import Ledger

            try:
                with Ledger(self.paths.control_db) as led:
                    budget = Budget(led)
                    was = budget.stopped()
                    handled = stop_all(
                        led,
                        budget,
                        Executor(led, self.paths, {}, actor=sess.actor_id),
                        actor=sess.actor_id,
                        reason=req.reason,
                    )
            except Exception as exc:  # noqa: BLE001 - the ledger is the state: say it could not be done
                LOG.error("stop failed with %s", type(exc).__name__)
                raise ConsoleError(
                    503, "ledger_unavailable", ["the control ledger could not be written"]
                ) from None
            return _Done(
                "already_done" if was else "done",
                {"result": "set", "jobs_handled": len(handled)},
                target="kill-switch",
            )

        return self._run(
            "stop",
            sess,
            req,
            perform,
            gate=lambda token: self._decide(Operation.stop, sess, token, {"reason": req.reason}),
            fields={"reason_digest": _reason_digest(req.reason)},
            reason=req.reason,
            fail_open=True,
            refresh=lambda r: replace(r, result=self._switch_now()),
        )

    def resume(self, sess: Session, req: ResumeRequest) -> ActionResult:
        def perform() -> _Done:
            from mlops_factory.control.budget import STOP_FLAG, Budget
            from mlops_factory.control.ledger import Ledger

            extra: dict[str, Any] = {}
            try:
                with Ledger(self.paths.control_db) as led:
                    budget = Budget(led)
                    was = budget.stopped()
                    if was:
                        row = led.conn.execute(
                            "SELECT set_by, reason FROM flags WHERE name=?", (STOP_FLAG,)
                        ).fetchone()
                        if row is not None:  # who set the switch, and why: the audit of the resume keeps it
                            extra = {
                                "previous_set_by": _clip(str(row["set_by"])),
                                "previous_reason": _clip(str(row["reason"])),
                            }
                        budget.set_flag(STOP_FLAG, "0", actor=sess.actor_id, reason=req.reason)
            except Exception as exc:  # noqa: BLE001
                LOG.error("resume failed with %s", type(exc).__name__)
                raise ConsoleError(
                    503, "ledger_unavailable", ["the control ledger could not be written"]
                ) from None
            return _Done(
                "done" if was else "already_done",
                {"result": "clear"},
                target="kill-switch",
                audit_extra=extra,
            )

        return self._run(
            "resume",
            sess,
            req,
            perform,
            gate=lambda token: self._decide(Operation.stop, sess, token, {"reason": req.reason}),
            fields={"reason_digest": _reason_digest(req.reason)},
            reason=req.reason,
            refresh=lambda r: replace(r, result=self._switch_now()),
        )

    # -- cancel

    def cancel_job(self, sess: Session, req: CancelJobRequest) -> ActionResult:
        def perform() -> _Done:
            from mlops_factory.control.budget import Budget
            from mlops_factory.control.executor import Executor
            from mlops_factory.control.ledger import TERMINAL, Ledger, LedgerError

            try:
                with Ledger(self.paths.control_db) as led:
                    try:
                        before = led.get_job(req.job_id).state
                    except LedgerError:
                        raise ConsoleError(404, "unknown_job", ["no job has this id"]) from None
                    state = Executor(led, self.paths, {}, actor=sess.actor_id).stop_job(
                        req.job_id, reason=req.reason
                    )
                    _settle_hold(led, Budget(led), req.job_id, actor=sess.actor_id)
            except ConsoleError:
                raise
            except Exception as exc:  # noqa: BLE001
                LOG.error("cancel_job failed with %s", type(exc).__name__)
                raise ConsoleError(
                    503, "ledger_unavailable", ["the control ledger could not be written"]
                ) from None
            return _Done(
                "already_done" if before in TERMINAL else "done", {"result": state}, target=req.job_id
            )

        return self._run(
            "cancel_job",
            sess,
            req,
            perform,
            gate=lambda token: self._decide(Operation.cancel_job, sess, token, {"reason": req.reason}),
            fields={"job_id": req.job_id, "reason_digest": _reason_digest(req.reason)},
            reason=req.reason,
            lock=req.job_id,
        )

    def cancel_workflow(self, sess: Session, req: CancelWorkflowRequest) -> ActionResult:
        def perform() -> _Done:
            try:
                answer = self._canceller.cancel(self.paths, req.workflow_id)
            except WorkflowNotFound:
                raise ConsoleError(
                    404, "unknown_workflow", ["Temporal has no workflow with this id"]
                ) from None
            except TemporalUnavailable as exc:
                raise ConsoleError(
                    503, "temporal_unavailable", _reasons([f"the workflow could not be reached: {exc}"])
                ) from None
            return _Done(
                "done" if answer == "cancel_requested" else "already_done",
                {"result": answer},
                target=req.workflow_id,
            )

        return self._run(
            "cancel_workflow",
            sess,
            req,
            perform,
            gate=lambda token: self._decide(Operation.cancel_job, sess, token, {"reason": req.reason}),
            fields={"workflow_id": req.workflow_id, "reason_digest": _reason_digest(req.reason)},
            reason=req.reason,
            lock=req.workflow_id,
        )

    # -- permits

    def _desk(self) -> PermitDesk:
        try:
            return self._desk_factory(self.paths, load_token_hashes(self.paths))
        except ConsoleError:
            raise
        except Exception as exc:  # noqa: BLE001 - a desk that cannot open decides nothing
            LOG.error("permit desk unavailable (%s)", type(exc).__name__)
            raise ConsoleError(503, "permits_unavailable", ["the permit desk cannot be opened"]) from None

    def _may_present(self, sess: Session) -> None:
        """Only the roles the policy lists for `approve_release` may ask for a review packet: asking writes
        the `review_presented` row a permit must name. (The roles are read from the policy; the decision
        of an approval stays with the desk.)"""
        try:
            policy = load_policy(self.paths.root)
        except Exception as exc:  # noqa: BLE001
            LOG.error("operation policy unreadable (%s)", type(exc).__name__)
            raise ConsoleError(503, "policy_unavailable", ["the operation policy cannot be read"]) from None
        rule = policy.operations.get(Operation.approve_release)
        if rule is None or sess.role not in rule.roles:
            raise ConsoleError(
                403,
                "policy_denied",
                [f"role {sess.role.value} may not present a release for approval (approve_release)"],
            )

    def permit_preview(self, sess: Session, req: PermitPreviewRequest) -> PreviewResult:
        """The review packet of one report (what the :8200 page shows), recorded as presented. A human
        session of a role that may approve releases is required; the packet carries digests, verdicts and
        counts only."""
        fields = {"candidate": req.candidate, "evaluation_report": req.evaluation_report}
        detail: dict[str, Any] = {
            "operation": "permit_preview",
            "request_id": req.request_id,
            "request_digest": digest_json(
                {"operation": "permit_preview", "actor": sess.actor_id, "request": fields}
            ),
            **fields,
        }
        with self._named_lock(f"target:preview:{req.candidate}"):
            try:
                if self.runtime.audit is None:
                    raise ConsoleError(503, "audit_unavailable", ["the audit trail is not available"])
                if sess.read_only:
                    raise ConsoleError(
                        403, "read_only_role", [f"the {sess.role.value} role is read-only in the console"]
                    )
                self._may_present(sess)
                self._record_intent(sess, "permit_preview", detail, "")
                packet, settings = self._present(req)
            except ConsoleError as exc:
                self._record_refusal(sess, "permit_preview", exc, detail, None)
                raise
            except Exception as exc:  # noqa: BLE001
                LOG.error("permit_preview failed with %s", type(exc).__name__)
                failed = ConsoleError(500, "internal_error", ["the console could not complete the operation"])
                self._record_refusal(sess, "permit_preview", failed, detail, None)
                raise failed from None
            issuable = packet.verdict == "pass" and not packet.problems
            out = PreviewResult(
                review=packet.digest,
                candidate=packet.candidate,
                evaluation_report=packet.evaluation_report,
                case=packet.case,
                verdict=packet.verdict,
                current_release=packet.rollback_target,
                issuable=issuable,
                problem_count=len(packet.problems),
                problems=tuple(_reasons(packet.problems[:MAX_REASONS])) if packet.problems else (),
                settings_set=settings is not None,
                default_expiry_hours=None if settings is None else settings.default_expiry_hours,
                max_expiry_hours=None if settings is None else settings.max_expiry_hours,
                request_id=req.request_id,
                at=self._now(),
            )
            try:
                self._audit(
                    "allow",
                    sess,
                    {
                        **detail,
                        "outcome": "done",
                        "target": packet.digest,
                        "case": packet.case,
                        "verdict": packet.verdict,
                        "issuable": issuable,
                    },
                    None,
                )
            except Exception as exc:  # noqa: BLE001
                LOG.error("console audit failed for permit_preview (%s)", type(exc).__name__)
                raise ConsoleError(
                    503, "audit_failed", ["the preview was recorded as presented, but the console row failed"]
                ) from None
            return out

    def _present(self, req: PermitPreviewRequest) -> tuple[Any, Any]:
        from mlops_factory.approval.review import warm_explanations

        desk = self._desk()
        try:
            try:
                warm_explanations(desk.paths, desk.model_card, req.candidate)
                packet = desk.review(evaluation_report=req.evaluation_report, candidate=req.candidate)
            except ApprovalError as exc:
                raise _approval_error(exc) from None
            if packet.candidate != req.candidate:
                raise ConsoleError(422, "candidate_mismatch", ["the report evaluates another candidate"])
            return packet, desk.settings(packet.case)
        finally:
            desk.close()

    def permit_issue(self, sess: Session, req: PermitIssueRequest) -> ActionResult:
        fields: dict[str, Any] = {
            "candidate": req.candidate,
            "evaluation_report": req.evaluation_report,
            "review": req.review,
            "permit_case": req.case,
            "expected_current_release": req.expected_current_release,
            "expiry_hours": req.expiry_hours,
        }

        def perform() -> _Done:
            desk = self._desk()
            try:
                request = PermitRequest(
                    idempotency_key=req.request_id,
                    candidate=req.candidate,
                    evaluation_report=req.evaluation_report,
                    target=ReleaseTarget(case=req.case),
                    expected_current_release=req.expected_current_release,
                    review=req.review,
                    expiry_hours=req.expiry_hours,
                )
                try:
                    issued = desk.issue(req.token.get_secret_value(), request)
                except ApprovalError as exc:
                    raise _approval_error(exc) from None
            finally:
                desk.close()
            permit = issued.record.permit
            return _Done(
                "done" if issued.created else "already_done",
                {
                    "permit_id": permit.permit_id,
                    "permit_digest": issued.record.digest,
                    "expires_at": permit.expires_at,
                    "candidate": permit.candidate,
                    "evaluation_report": permit.evaluation_report,
                },
                target=permit.permit_id,
                case=req.case,
            )

        return self._run("permit_issue", sess, req, perform, fields=fields, lock="permit-issue")

    def permit_revoke(self, sess: Session, req: PermitRevokeRequest) -> ActionResult:
        def perform() -> _Done:
            desk = self._desk()
            try:
                try:
                    revoked = desk.revoke(req.token.get_secret_value(), req.permit_id, reason=req.reason)
                except ApprovalError as exc:
                    raise _approval_error(exc) from None
            finally:
                desk.close()
            return _Done(
                "done" if revoked.created else "already_done",
                {"permit_id": req.permit_id, "result": "revoked"},
                target=req.permit_id,
            )

        return self._run(
            "permit_revoke",
            sess,
            req,
            perform,
            fields={"permit_id": req.permit_id, "reason_digest": _reason_digest(req.reason)},
            reason=req.reason,
            lock=req.permit_id,
        )

    # -- review queue

    def review_decide(self, sess: Session, req: ReviewDecideRequest) -> ActionResult:
        def perform() -> _Done:
            from mlops_factory.labeling.models import DecisionRequest, ReviewRefused

            try:
                rdesk = self._review_factory(self.paths, load_token_hashes(self.paths))
            except Exception as exc:  # noqa: BLE001
                LOG.error("review desk unavailable (%s)", type(exc).__name__)
                raise ConsoleError(503, "review_unavailable", ["the review queue cannot be opened"]) from None
            try:
                decision = DecisionRequest(
                    decision_key=req.request_id,
                    expected_revision=req.expected_revision,
                    action=req.action,
                    reason=req.reason,
                )
                try:
                    decided = rdesk.decide(req.token.get_secret_value(), req.item_id, decision, channel="api")
                except ReviewRefused as exc:
                    status = 403 if exc.status == 401 else exc.status
                    raise ConsoleError(status, _code(exc.code), _reasons(exc.reasons)) from None
            finally:
                rdesk.close()
            return _Done(
                "already_done" if decided.replayed else "done",
                {"result": "held" if req.action == "hold" else "rejected"},
                target=req.item_id,
                case=decided.case,
            )

        return self._run(
            "review_decide",
            sess,
            req,
            perform,
            fields={
                "item_id": req.item_id,
                "action": req.action,
                "reason_code": req.reason,
                "expected_revision": req.expected_revision,
            },
            reason=req.reason,
            lock=req.item_id,
        )


# ----------------------------------------------------------------------------- helpers


def _reason_digest(reason: str) -> str:
    return "sha256:" + sha256_hex(reason.encode("utf-8"))


def _code(code: str) -> str:
    return code if re.fullmatch(r"[a-z_]{1,40}", code) else "refused"


def _approval_error(exc: ApprovalError) -> ConsoleError:
    """A desk's refusal as the console's: a failed authentication is 403 (never 401: that means "no
    session" to the screens)."""
    status = 403 if exc.status == 401 else exc.status
    code = "reauthentication_failed" if exc.status == 401 else _code(exc.code)
    return ConsoleError(status, code, _reasons(exc.reasons))


def _settle_hold(led: Any, budget: Any, job_id: str, *, actor: str) -> None:
    """What `stop_all` does for each job it stops: a job that ran is charged its whole hold (conservative),
    a job that never ran gives the hold back. Without this a cancelled job would keep its reservation."""
    import json

    job = led.get_job(job_id)
    if not job.reservation_id or budget.state(job.reservation_id) != "reserved":
        return
    if job.pid is not None:
        amounts = json.loads(
            led.conn.execute(
                "SELECT amounts_json FROM reservations WHERE reservation_id=?", (job.reservation_id,)
            ).fetchone()["amounts_json"]
        )
        budget.settle(job.reservation_id, amounts, actor=actor)
    else:
        budget.release(job.reservation_id, actor=actor, reason="cancelled from the console")


def _flag_set(paths: FactoryPaths) -> bool:
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger

    with Ledger(paths.control_db) as led:
        return Budget(led).stopped()


def _redact(value: Any, token: str | None) -> Any:
    """A copy of an audit detail with the actor's token (and any token-shaped text) removed: the
    detail is built from named fields, so this is the second line of defence."""
    if isinstance(value, dict):
        return {k: _redact(v, token) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(v, token) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, str):
        text = SECRET_LIKE.sub("[redacted]", value)
        return text.replace(token, "[redacted]") if token else text
    return value


def validation_reasons(exc: ValidationError) -> list[str]:
    """Field names and rules only (never an input value), for a request that did not parse."""
    out = []
    for e in exc.errors()[:MAX_REASONS]:
        loc = ".".join(str(x) for x in e.get("loc", ()) if isinstance(x, str) and x.isidentifier())
        if e.get("type") == "extra_forbidden":
            loc = "unknown_field"
        out.append(f"{loc or 'body'}: {re.sub(r'[^a-z_]', '', str(e.get('type', 'invalid')))[:40]}")
    return out


__all__ = [
    "AUDIT_KIND",
    "OPERATIONS",
    "ActionRequest",
    "ActionResult",
    "CancelJobRequest",
    "CancelWorkflowRequest",
    "ConsoleActions",
    "PermitIssueRequest",
    "PermitPreviewRequest",
    "PermitRevokeRequest",
    "PreviewResult",
    "ResumeRequest",
    "ReviewDecideRequest",
    "StopRequest",
    "TemporalCanceller",
    "TemporalUnavailable",
    "WorkflowCanceller",
    "WorkflowNotFound",
    "validation_reasons",
]
