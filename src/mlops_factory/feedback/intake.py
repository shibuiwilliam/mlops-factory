"""The authenticated feedback intake of the operations API and the CLI (F01).

`FeedbackIntake.submit(token, body, channel=...)`:

1. the token identifies one actor (`approval.tokens.identify`, constant-time); none: 401, and the
   refusal row keeps no client-chosen identifier (only a digest of the body);
2. the actor's role must be one the operation policy allows for `append_feedback` (service,
   reviewer, data owner); otherwise 403 before anything about the prediction is looked up;
3. the body is a `FeedbackSubmission` (strict; unknown fields are counted, never named or echoed);
4. for a recorded prediction, `policy.decide` re-checks the actor with the case's autonomy contract,
   the contracts' unknowns and the kill switch (deny: 403, inconclusive: 409);
5. the ledger matches, stores, quarantines or refuses it (`FeedbackLedger.append`).

A prediction whose record does not verify is 409 `prediction_unverifiable`; a control ledger that
cannot be used (locked, unreadable) is 503 `store_unavailable`. Every refusal is a row of codes and
identifiers in `feedback_refusals` (best effort); no answer, error or record contains the label, an
input, or a body value. Labels are stored only in the ledger.

`decide_coverage(token, case, policy, reason=...)` records a human coverage decision: only a token of
a data owner or evaluation owner, never a bare `Actor`, and not while the kill switch is on.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.base import Operation
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.model import OperationPolicy

from .ledger import COVERAGE_ROLES, CoverageDecision, FeedbackLedger
from .models import Actor, AppendResult, Channel, FeedbackRefused, FeedbackSubmission, validation_reasons
from .predictions import PredictionUnverifiable
from .rules import CoveragePolicy

TokenHashes = Mapping[str, tuple[str, Any]]
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_.:\-]{0,127}")


def _identifier(value: Any) -> str | None:
    return value if isinstance(value, str) and _IDENTIFIER.fullmatch(value) else None


def _body_digest(body: Any) -> str | None:
    """A digest of an unauthenticated body (never its values)."""
    from mlops_factory.canonical import CanonicalError, digest_json

    try:
        return digest_json(body)
    except (CanonicalError, TypeError, ValueError, RecursionError):
        return None


class FeedbackIntake:
    """Authentication, policy and the ledger, for one project."""

    def __init__(
        self,
        paths: FactoryPaths,
        *,
        tokens: TokenHashes,
        policy: OperationPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
        ledger: FeedbackLedger | None = None,
    ) -> None:
        from mlops_factory.policy.decide import load_policy

        self.paths = paths
        self.tokens = dict(tokens)
        self.policy = policy or load_policy(paths.root)
        self.clock = clock or (lambda: datetime.now(UTC))
        self._owns = ledger is None
        self.ledger = ledger or FeedbackLedger.open(paths, clock=self.clock)

    def close(self) -> None:
        if self._owns:
            self.ledger.close()

    def __enter__(self) -> FeedbackIntake:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def now(self) -> datetime:
        return self.clock().astimezone(UTC)

    def _stopped(self) -> bool:
        try:
            with self.ledger._lock:
                row = self.ledger.conn.execute("SELECT value FROM flags WHERE name='stop'").fetchone()
        except sqlite3.Error:
            return True  # the kill switch cannot be read: treat as stopped (fail closed)
        stopped: bool = row is not None and row["value"] == "1"
        return stopped

    def submit(self, token: str | None, body: Any, *, channel: Channel = "api") -> AppendResult:
        """Authenticate, authorize and append one submission (FeedbackRefused otherwise)."""
        now = self.now()
        try:
            return self._submit(token, body, channel=channel, now=now)
        except FeedbackRefused:
            raise
        except sqlite3.Error as exc:
            raise self.ledger.refuse(
                503,
                "store_unavailable",
                [f"the control ledger cannot be used now ({type(exc).__name__}); retry later"],
                channel=channel,
                actor=None,
                at=now,
            ) from None

    def _submit(self, token: str | None, body: Any, *, channel: Channel, now: datetime) -> AppendResult:
        from mlops_factory.approval.tokens import identify
        from mlops_factory.policy.decide import (
            ActorClaim,
            OperationRequest,
            PolicyContext,
            decide,
            load_case_contracts,
        )

        ids = body if isinstance(body, Mapping) else {}
        fid, pid = _identifier(ids.get("feedback_id")), _identifier(ids.get("prediction_id"))

        def refuse(status: int, code: str, reasons: list[str], actor: Actor) -> FeedbackRefused:
            return self.ledger.refuse(
                status,
                code,
                reasons,
                channel=channel,
                actor=actor,
                feedback_id=fid,
                prediction_id=pid,
                at=now,
            )

        who = identify(token, self.tokens)
        if who is None:  # nothing the client chose is kept: only a digest of what was sent
            raise self.ledger.refuse(
                401,
                "unauthenticated",
                ["authentication failed: missing or unknown token"],
                channel=channel,
                actor=None,
                content_digest=_body_digest(body),
                at=now,
            )
        actor = Actor(who[0], who[1])
        rule = self.policy.operations.get(Operation.append_feedback)
        if rule is None or actor.role not in rule.roles:
            raise refuse(403, "forbidden", [f"role {actor.role.value} may not append feedback"], actor)
        if not isinstance(body, Mapping):
            raise refuse(422, "invalid_request", ["the body must be a JSON object"], actor)
        try:
            sub = FeedbackSubmission.model_validate(dict(body))
        except ValidationError as exc:
            raise refuse(422, "invalid_request", validation_reasons(exc), actor) from None
        try:
            pred = self.ledger.prediction(sub.prediction_id)
        except PredictionUnverifiable:
            raise refuse(
                409, "prediction_unverifiable", ["the prediction's record does not verify"], actor
            ) from None
        if pred is not None:
            try:
                contracts = load_case_contracts(self.paths.root, pred.case)
            except Exception:  # noqa: BLE001 - unreadable contracts block the operation (inconclusive)
                raise refuse(
                    409, "inconclusive", [f"the {pred.case} contracts cannot be read"], actor
                ) from None
            autonomy = contracts.get("autonomy")
            ctx = PolicyContext(
                policy=self.policy,
                autonomy=autonomy,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]  # an AutonomyContract (load_case_contracts)
                now=now,
                token_hashes=self.tokens,
                contracts=list(contracts.values()),
                stopped=self._stopped(),
            )
            claim = ActorClaim(actor.actor_id, actor.role, token)
            evidence = {"prediction_ref": sub.prediction_id}
            decision = decide(
                OperationRequest(Operation.append_feedback.value, claim, case=pred.case, evidence=evidence),
                ctx,
            )
            if decision.outcome == "deny":
                raise refuse(403, "forbidden", list(decision.reasons), actor)
            if decision.outcome == "inconclusive":
                raise refuse(409, "inconclusive", list(decision.reasons), actor)
        return self.ledger.append(sub, actor, channel=channel, now=now)

    def decide_coverage(
        self,
        token: str | None,
        case: str,
        policy: CoveragePolicy,
        *,
        reason: str,
        channel: Channel = "cli",
    ) -> CoverageDecision:
        """Record a human decision on the case's minimum label coverage: the token must resolve to a
        data owner or evaluation owner, the kill switch must be off, and the request must be valid
        (FeedbackRefused otherwise, with a refusal row of the given channel)."""
        from mlops_factory.approval.tokens import identify

        now = self.now()
        try:
            who = identify(token, self.tokens)
            if who is None:
                raise self.ledger.refuse(
                    401,
                    "unauthenticated",
                    ["authentication failed: missing or unknown token"],
                    channel=channel,
                    actor=None,
                    at=now,
                )
            actor = Actor(who[0], who[1])

            def refuse(status: int, code: str, reasons: list[str]) -> FeedbackRefused:
                return self.ledger.refuse(status, code, reasons, channel=channel, actor=actor, at=now)

            if actor.role not in COVERAGE_ROLES:
                raise refuse(
                    403,
                    "forbidden",
                    [f"role {actor.role.value} may not decide the coverage policy (data / evaluation owner)"],
                )
            if self._stopped():
                raise refuse(403, "forbidden", ["kill switch active: no new decisions"])
            problems = []
            if case not in CASES:
                problems.append("case: not a known case")
            if not reason.strip() or len(reason) > 500:
                problems.append("reason: 1..500 characters")
            if not math.isfinite(policy.min_coverage):
                problems.append("min_coverage: not finite")
            if problems:
                raise refuse(422, "invalid_request", problems)
            return self.ledger._record_coverage_decision(case, policy, actor, reason=reason, now=now)
        except sqlite3.Error as exc:
            raise self.ledger.refuse(
                503,
                "store_unavailable",
                [f"the control ledger cannot be used now ({type(exc).__name__}); retry later"],
                channel=channel,
                actor=None,
                at=now,
            ) from None
