"""What the operations loop's actions do outside the loop (L02).

- **Authority.** Before any operation on a release - when it is decided and again right before it
  is done - the loop asks the operation policy (`contracts/policy/operations.yaml`, C02's
  `policy.decide`) as the registered actor `ops-loop`: its token must be in the project's G03 actor
  registry (`.factory/operator/tokens/actors.json`, the same registry the approval, labeling and
  feedback apps use) with the role `agent`. The token comes from the loop's configuration
  (`FACTORY_OPS_TOKEN` for the CLI); the loop never mints it. As an agent, the loop may roll back only
  through an unexpired standing grant of the case or the case's `pre_authorized` list (the policy
  checks grants only for agents, so registering the loop as a `service` would leave it ungoverned).
  The decision also takes the case's contracts, the kill switch, the current release and the known
  safe releases. What the check proves: the process holding the `ops-loop` token asked, and the
  policy and autonomy contract in force allowed an agent rollback to a release whose permit is not
  revoked. It does not prove that a person approved this rollback (it is pre-authorised), and in the
  `native` profile the token file is logical separation only (same OS user). The only operation the
  loop ever asks for is `rollback`; a `deny` or `inconclusive` is recorded and the incident goes back
  to people.
- **Review requests** go only through `interfaces.labeling` (`open_review_queue(paths, clock=...)` on
  the loop's clock, `ReviewQueue.request`): kind `random_audit`, reason `label_shortage`, the incident
  id and an idempotency key. The loop learns
  counts and the request id. `ReviewQueueUnavailable` (F02 not installed) and `ReviewRequestRefused` are
  recorded as such and hand the incident to people; neither is ever a successful request.
- **Improvement cases** are a W01 improvement request (`requests`, state `Contracted`, the input of the
  experiment loop L01) and the `ImprovementCase` document, written in one transaction. Nothing is
  trained.
- **Rollback** is the release controller's `rollback` (S05): the release the failing one replaced, at
  the route generation the loop saw. The result (operation id, state, release, generation, router
  confirmation) is recorded; the controller's own refusals are recorded as refusals.

A simulated loop (replayed evidence) writes requests, review requests and rollbacks only into a project
marked as a disposable replay copy (O03's `mark_replay_project`); elsewhere it records `not_issued`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.paths import FactoryPaths

ACTOR = "ops-loop"
CLOSED_REQUEST_STATES = frozenset({"Stopped", "Operating", "Restored"})
MAX_REASON = 300


def clip(text: str, n: int = MAX_REASON) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


# ----------------------------------------------------------------------------- authority


@dataclass(frozen=True)
class Authorization:
    outcome: str
    reasons: tuple[str, ...]

    @property
    def allowed(self) -> bool:
        return self.outcome == "allow"

    def as_dict(self) -> dict[str, Any]:
        return {"operation": "rollback", "outcome": self.outcome, "reasons": [clip(r) for r in self.reasons]}


def authorize_rollback(
    paths: FactoryPaths,
    case: str,
    *,
    target: str | None,
    token: str | None,
    now: datetime | None = None,
) -> Authorization:
    """The operation policy's decision on a rollback to `target` asked by the registered actor
    `ops-loop` (role `agent`) with `token` (see the module docstring for what it proves)."""
    from mlops_factory.approval.permits import PermitStore
    from mlops_factory.contracts.base import Role
    from mlops_factory.contracts.contracts import AutonomyContract
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.policy.decide import (
        ActorClaim,
        OperationRequest,
        PolicyContext,
        decide,
        load_case_contracts,
        load_policy,
    )
    from mlops_factory.runtime import releases

    try:
        policy = load_policy(paths.root)
        contracts = load_case_contracts(paths.root, case)
    except (OSError, ValueError) as exc:
        return Authorization("inconclusive", (f"policy or contracts unreadable: {type(exc).__name__}",))
    autonomy = contracts.get("autonomy")
    cur = releases.current_record(paths, case)
    safe: set[str] = set()
    if target is not None:
        hist = {r.release_id: r for r in releases.history(paths, case)}
        rec = hist.get(target)
        if rec is not None:
            permits = PermitStore.open(paths)
            try:
                if not permits.is_revoked(rec.permit_id):
                    safe.add(target)
            finally:
                permits.close()
    with Ledger(paths.control_db) as led:
        stopped = Budget(led).stopped()
    from mlops_factory.approval.tokens import load_token_hashes

    ctx = PolicyContext(
        policy=policy,
        autonomy=autonomy if isinstance(autonomy, AutonomyContract) else None,
        now=now or datetime.now(UTC),
        token_hashes=load_token_hashes(paths),
        contracts=list(contracts.values()),
        stopped=stopped,
        current_release=None if cur is None else cur.release_id,
        known_safe_releases=frozenset(safe),
    )
    req = OperationRequest(
        operation="rollback",
        actor=ActorClaim(ACTOR, Role.agent, token),
        case=case,
        evidence={"known_safe_release": target},
    )
    d = decide(req, ctx)
    return Authorization(d.outcome, d.reasons)


# ----------------------------------------------------------------------------- review requests


ReviewOpener = Callable[[FactoryPaths, Callable[[], datetime]], Any]
"""(paths, clock) -> a `ReviewQueue`; the clock is the loop's (virtual) time of the request."""


def default_review_queue(paths: FactoryPaths, clock: Callable[[], datetime]) -> Any:
    from mlops_factory.interfaces.labeling import open_review_queue

    return open_review_queue(paths, clock=clock)


def request_review(
    opener: ReviewOpener,
    paths: FactoryPaths,
    *,
    case: str,
    prediction_ids: tuple[str, ...],
    incident: str,
    request_key: str,
    at: datetime,
) -> dict[str, Any]:
    """Ask the review queue for a random-audit sample of the given predictions (label shortage). The
    queue is opened on the loop's clock (`at`): a replay's virtual time, never the wall clock."""
    from mlops_factory.interfaces.labeling import (
        ReviewQueueUnavailable,
        ReviewRequest,
        ReviewRequestRefused,
    )

    if not prediction_ids:
        return {"status": "refused", "reason": "no unlabelled prediction to review"}
    try:
        queue = opener(paths, lambda: at)
    except ReviewQueueUnavailable as exc:
        return {"status": "unavailable", "reason": clip(str(exc))}
    try:
        result = queue.request(
            ReviewRequest(
                case=case,
                kind="random_audit",
                prediction_ids=prediction_ids,
                reason="label_shortage",
                requested_by=ACTOR,
                incident_id=incident,
                request_key=request_key,
            )
        )
    except ReviewQueueUnavailable as exc:
        return {"status": "unavailable", "reason": clip(str(exc))}
    except ReviewRequestRefused as exc:
        return {"status": "refused", "reason": clip(str(exc))}
    finally:
        close = getattr(queue, "close", None)
        if close is not None:
            close()
    return {
        "status": "done",
        "request_id": str(result.request_id),
        "enqueued": int(result.enqueued),
        "skipped": {str(k): int(v) for k, v in dict(result.skipped).items()},
        "replayed": bool(result.replayed),
        "asked": len(prediction_ids),
    }


# ----------------------------------------------------------------------------- improvement requests


def request_state(conn: Any, request_id: str) -> tuple[str, str] | None:
    row = conn.execute("SELECT state, case_id FROM requests WHERE request_id=?", (request_id,)).fetchone()
    return None if row is None else (str(row["state"]), str(row["case_id"]))


def open_cases(conn: Any, request_ids: list[str]) -> int:
    n = 0
    for rid in request_ids:
        st = request_state(conn, rid)
        if st is not None and st[0] not in CLOSED_REQUEST_STATES:
            n += 1
    return n


def insert_request(led: Any, request_id: str, case: str) -> None:
    """The W01 improvement request, inside the caller's transaction (the ledger's own audit event)."""
    now = led.now()
    led.conn.execute("INSERT INTO requests VALUES (?,?, 'Contracted', 0, ?, ?)", (request_id, case, now, now))
    led._append_event("request", request_id, "created", ACTOR, to_state="Contracted", detail={"by": ACTOR})


# ----------------------------------------------------------------------------- replay copies


def replay_project(paths: FactoryPaths) -> bool:
    """The project is marked as a disposable replay copy (O03's `mark_replay_project`)."""
    from mlops_factory.monitoring.scenarios.replay import REPLAY_PROJECT_FILE

    marker: Path = paths.factory / "replays" / REPLAY_PROJECT_FILE
    return marker.is_file()


__all__ = [
    "ACTOR",
    "CLOSED_REQUEST_STATES",
    "Authorization",
    "authorize_rollback",
    "clip",
    "default_review_queue",
    "insert_request",
    "open_cases",
    "replay_project",
    "request_review",
    "request_state",
]
