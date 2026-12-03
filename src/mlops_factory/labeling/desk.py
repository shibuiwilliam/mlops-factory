"""Authenticated reviewer operations on the review queue (F02): present an item, decide, export.

Every operation starts with the token (`approval.tokens.identify`, constant time): none or unknown is
401 and the refusal keeps no client-chosen identifier; a role the operation policy does not allow for
`review` (only `reviewer`) is 403, before anything about an item is looked up. Then
`policy.decide(review)` re-checks the actor with the case's autonomy contract, the contracts' unknowns
and the kill switch (deny 403, inconclusive 409).

- `present(token, item_id)`: the item with its input when it is referenceable (`inputs`), the model
  output (the AI prediction, shown apart from any human judgement), the state and revision. The
  presentation is audited (`item_presented`: position, input digest, input status; never the input).
- `decide(token, item_id, request)`: one decision, compare-and-set on the revision the reviewer saw
  (409 `stale_revision` when someone else decided first), idempotent by `decision_key`. `label` and
  `correct` write a feedback version to F01 through its public intake (`FeedbackIntake.submit`, source
  `review`, the reviewer and role, `rv-<item>-r<revision>`): a correction is the next version of the
  prediction's label thread, never an overwrite. `second_review` by another reviewer confirms or
  disputes the current label without writing it; `hold` and `reject` take a closed reason code.
  A label is taken only from a reviewer to whom the input was shown (`input_not_shown`).
- `export(token, case)`: the label dataset (`export.py`), for a reviewer or a data owner.

The rebuilt input lives in the returned view only; no record, audit entry, error or log holds it.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from filelock import FileLock
from pydantic import ValidationError

from mlops_factory.canonical import canonical_bytes, digest_json, format_utc, loads_strict, sha256_hex
from mlops_factory.contracts.base import Operation, Role
from mlops_factory.feedback.intake import FeedbackIntake
from mlops_factory.feedback.ledger import Thread
from mlops_factory.feedback.models import FeedbackRefused, validation_reasons
from mlops_factory.feedback.predictions import PredictionUnverifiable
from mlops_factory.feedback.rules import InvalidLabel, LabelRule, RuleUnavailable
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.model import OperationPolicy

from . import audit, signals
from .inputs import Binding, ResolvedInput
from .models import (
    NEEDS_INPUT,
    REASONS,
    Channel,
    Decision,
    DecisionRequest,
    DecisionResult,
    Item,
    QueueDesign,
    ReviewRefused,
)
from .store import ReviewStore

TokenHashes = Mapping[str, tuple[str, Any]]
EXPORT_ROLES = (Role.reviewer, Role.data_owner)
# estimates are aggregates of human labels: human roles that read quality only (never agent / service)
UNAUTH_WINDOW = timedelta(minutes=1)
ESTIMATE_ROLES = (
    Role.reviewer,
    Role.data_owner,
    Role.evaluation_owner,
    Role.business_owner,
    Role.model_operator,
)


@dataclass(frozen=True)
class Reviewer:
    actor_id: str
    role: Role


@dataclass(frozen=True)
class ItemView:
    """What one authenticated reviewer sees. `input.record` is the input itself: render it for this
    response only."""

    item: Item
    input: ResolvedInput = field(repr=False)
    output: dict[str, Any] | None = field(repr=False)  # the model's output (the AI prediction)
    rule: LabelRule | None
    label_versions: int
    label_head_source: str | None
    reviewer: Reviewer


class ReviewDesk:
    """The reviewer side of the queue for one project (one store, one F01 intake)."""

    def __init__(
        self,
        paths: FactoryPaths,
        *,
        tokens: TokenHashes,
        policy: OperationPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
        intake: FeedbackIntake | None = None,
        design: QueueDesign | None = None,
    ) -> None:
        from mlops_factory.policy.decide import load_policy

        self.paths = paths
        self.tokens = dict(tokens)
        self.policy = policy or load_policy(paths.root)
        self.clock = clock or (lambda: datetime.now(UTC))
        self._owns_intake = intake is None
        self.intake = intake or FeedbackIntake(
            paths, tokens=self.tokens, policy=self.policy, clock=self.clock
        )
        try:
            self.store = ReviewStore.open(paths, clock=self.clock, design=design, ledger=self.intake.ledger)
        except BaseException:
            if self._owns_intake:
                self.intake.close()
            raise
        self.ledger = self.intake.ledger
        # unauthenticated refusals are counted and audited at most once per UNAUTH_WINDOW (and at
        # close): a token-free client cannot grow the audit chain one entry per request
        self._unauth_lock = threading.Lock()
        self._unauth_count = 0
        self._unauth_since: datetime | None = None
        self._unauth_written: datetime | None = None

    def close(self) -> None:
        with suppress(sqlite3.Error):
            self._flush_unauthenticated(force=True)
        self.store.close()
        if self._owns_intake:
            self.intake.close()

    def __enter__(self) -> ReviewDesk:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def now(self) -> datetime:
        return self.clock().astimezone(UTC)

    # ------------------------------------------------------------------ authentication and policy

    def _refuse(
        self, status: int, code: str, reasons: list[str], kind: str, **audit_fields: Any
    ) -> ReviewRefused:
        with suppress(sqlite3.Error):
            self.store.record_audit(kind, outcome="deny", detail={"code": code}, **audit_fields)
        return ReviewRefused(status, code, reasons)

    def authenticate(self, token: str | None, *, roles: tuple[Role, ...] | None = None) -> Reviewer:
        """The actor of a token whose role may review (or one of `roles`); 401 / 403 otherwise."""
        from mlops_factory.approval.tokens import identify

        who = identify(token, self.tokens)
        if who is None:  # nothing the client chose is kept; counted, not one audit entry per request
            self._count_unauthenticated()
            raise ReviewRefused(401, "unauthenticated", ["authentication failed: missing or unknown token"])
        actor = Reviewer(who[0], Role(who[1]))
        if roles is None:
            rule = self.policy.operations.get(Operation.review)
            allowed = rule is not None and actor.role in rule.roles
        else:
            allowed = actor.role in roles
        if not allowed:
            raise self._refuse(
                403,
                "forbidden",
                [f"role {actor.role.value} may not review items (reviewer only)"]
                if roles is None
                else [f"role {actor.role.value} may not do this ({', '.join(r.value for r in roles)})"],
                "access_refused",
                actor_id=actor.actor_id,
                actor_role=actor.role.value,
            )
        return actor

    def _count_unauthenticated(self) -> None:
        with self._unauth_lock:
            if self._unauth_count == 0:
                self._unauth_since = self.now()
            self._unauth_count += 1
        with suppress(sqlite3.Error):
            self._flush_unauthenticated(force=False)

    def _flush_unauthenticated(self, *, force: bool) -> None:
        """One `access_refused` entry with the number of unauthenticated refusals since the last one:
        at the first refusal of a window, then at most once per UNAUTH_WINDOW, and at close."""
        now = self.now()
        with self._unauth_lock:
            due = self._unauth_written is None or now - self._unauth_written >= UNAUTH_WINDOW
            if self._unauth_count == 0 or not (force or due):
                return
            count, since = self._unauth_count, self._unauth_since
            self._unauth_count, self._unauth_since, self._unauth_written = 0, None, now
        self.store.record_audit(
            "access_refused",
            outcome="deny",
            detail={
                "code": "unauthenticated",
                "count": count,
                "since": format_utc(since) if since is not None else None,
            },
        )

    def _authorize(self, actor: Reviewer, token: str | None, item: Item) -> None:
        """`policy.decide(review)` with the case's contracts and the kill switch."""
        from mlops_factory.policy.decide import (
            ActorClaim,
            OperationRequest,
            PolicyContext,
            decide,
            load_case_contracts,
        )

        fields = {
            "actor_id": actor.actor_id,
            "actor_role": actor.role.value,
            "case": item.case,
            "item_id": item.item_id,
        }
        try:
            contracts = load_case_contracts(self.paths.root, item.case)
        except Exception:  # noqa: BLE001 - unreadable contracts block the operation
            raise self._refuse(
                409, "inconclusive", [f"the {item.case} contracts cannot be read"], "access_refused", **fields
            ) from None
        ctx = PolicyContext(
            policy=self.policy,
            autonomy=contracts.get("autonomy"),  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]  # an AutonomyContract
            now=self.now(),
            token_hashes=self.tokens,
            contracts=list(contracts.values()),
            stopped=self.store.stopped(),
        )
        claim = ActorClaim(actor.actor_id, actor.role, token)
        req = OperationRequest(
            Operation.review.value, claim, case=item.case, evidence={"review_item": item.item_id}
        )
        decision = decide(req, ctx)
        if decision.outcome == "deny":
            raise self._refuse(403, "forbidden", list(decision.reasons), "access_refused", **fields)
        if decision.outcome == "inconclusive":
            raise self._refuse(409, "inconclusive", list(decision.reasons), "access_refused", **fields)

    def _item(self, actor: Reviewer, item_id: str) -> Item:
        item = self.store.item(item_id) if isinstance(item_id, str) and len(item_id) <= 64 else None
        if item is None:
            raise self._refuse(
                404,
                "unknown_item",
                ["no review item has this id"],
                "access_refused",
                actor_id=actor.actor_id,
                actor_role=actor.role.value,
            )
        return item

    # ------------------------------------------------------------------ reading

    def _rule(self, case: str) -> LabelRule | None:
        try:
            return self.ledger.rule(case)
        except RuleUnavailable:
            return None

    def _resolve(self, item: Item) -> tuple[ResolvedInput, dict[str, Any] | None]:
        pos = item.position
        binding = Binding(pos.split, pos.row_id, pos.split_manifest)
        try:
            pred = self.ledger.prediction(item.prediction_id)
        except PredictionUnverifiable:
            return ResolvedInput("unverifiable", "prediction_unverifiable", binding), None
        if pred is None or pred.state != "ok" or pred.output is None:
            return ResolvedInput("unverifiable", "prediction_unavailable", binding), None
        if pred.input_digest != pos.input_digest or digest_json(pred.output) != item.ai_output_digest:
            return ResolvedInput("unverifiable", "prediction_changed", binding), None
        rule = self._rule(item.case)
        if rule is None:
            return ResolvedInput("unverifiable", "rule_unavailable", binding), pred.output
        resolved = self.store.resolver.resolve(pred, binding, now=self.now(), retention=rule.retention)
        return resolved, pred.output

    def present(self, token: str | None, item_id: str, *, channel: Channel = "api") -> ItemView:
        actor = self.authenticate(token)
        item = self._item(actor, item_id)
        self._authorize(actor, token, item)
        return self._present(actor, item, channel)

    def present_next(
        self, token: str | None, case: str, kind: str | None, *, channel: Channel = "api"
    ) -> ItemView:
        """The oldest open or disputed item of `case` (and `kind`), presented. Held items are skipped
        (they wait for context; the overview lists them to open by id)."""
        actor = self.authenticate(token)
        waiting = self.store.items(case if isinstance(case, str) else None, kind, waiting=True)
        ready = [it for it in waiting if it.state != "held"]
        if not ready:
            raise ReviewRefused(
                404,
                "queue_empty",
                [f"no open item in this queue ({len(waiting)} held; open them from the overview)"],
            )
        item = ready[0]
        self._authorize(actor, token, item)
        return self._present(actor, item, channel)

    def _present(self, actor: Reviewer, item: Item, channel: Channel) -> ItemView:
        resolved, output = self._resolve(item)
        thread = self.ledger.thread(item.prediction_id)
        self.store.record_audit(
            "item_presented",
            outcome="allow",
            actor_id=actor.actor_id,
            actor_role=actor.role.value,
            case=item.case,
            item_id=item.item_id,
            subject=item.position.input_digest,
            detail={
                "revision": item.revision,
                "state": item.state,
                "input_status": resolved.status,
                "input_detail": resolved.detail,
                "split": item.position.split,
                "row_id": item.position.row_id,
                "ai_output_digest": item.ai_output_digest,
                "channel": channel,
            },
        )
        return ItemView(
            item=item,
            input=resolved,
            output=output,
            rule=self._rule(item.case),
            label_versions=len(thread.versions),
            label_head_source=thread.head.source if thread.head is not None else None,
            reviewer=actor,
        )

    # ------------------------------------------------------------------ deciding

    def parse(self, body: Mapping[str, Any], *, item_id: str, from_form: bool) -> DecisionRequest:
        """The decision of a JSON body or a review form (422 without echoing a value)."""
        data = dict(body)
        if from_form:
            item = self.store.item(item_id)
            rule = self._rule(item.case) if item is not None else None
            known = ("decision_key", "expected_revision", "action", "label", "reason")
            extra = sum(1 for k in data if k not in known)
            if extra:  # counted, never named: a client could put anything into a field name
                raise ReviewRefused(
                    422, "invalid_request", [f"{extra} unexpected field(s); allowed: {', '.join(known)}"]
                )
            data = {k: data.get(k) for k in known}
            rev = data.get("expected_revision")
            data["expected_revision"] = (
                int(rev) if isinstance(rev, str) and rev.isdigit() and len(rev) < 7 else rev
            )
            for k in ("label", "reason"):
                if data.get(k) == "":
                    data[k] = None
            if data.get("label") is not None and rule is not None:
                try:
                    data["label"] = signals.parse_form_label(rule, data["label"])
                except InvalidLabel as exc:
                    raise ReviewRefused(422, "invalid_label", [str(exc)]) from None
        try:
            return DecisionRequest.model_validate(data)
        except ValidationError as exc:
            reasons = [r.replace("submission", "decision") for r in validation_reasons(exc)]
            raise ReviewRefused(422, "invalid_request", reasons) from None

    def decide(
        self,
        token: str | None,
        item_id: str,
        body: DecisionRequest | Mapping[str, Any],
        *,
        channel: Channel = "api",
        from_form: bool = False,
    ) -> DecisionResult:
        """One decision (see the module docstring). Under the item's lock: pending intents of the item
        whose feedback version was written are completed first (crash recovery); a resend of a
        decision key returns the stored decision, or resumes its own pending intent by resending
        exactly the recorded feedback submission."""
        actor = self.authenticate(token)
        item = self._item(actor, item_id)
        self._authorize(actor, token, item)
        fields = {
            "actor_id": actor.actor_id,
            "actor_role": actor.role.value,
            "case": item.case,
            "item_id": item.item_id,
        }

        def refuse(status: int, code: str, reasons: list[str]) -> ReviewRefused:
            return self._refuse(status, code, reasons, "decision_refused", **fields)

        try:
            req = (
                body
                if isinstance(body, DecisionRequest)
                else self.parse(body, item_id=item_id, from_form=from_form)
            )
        except ReviewRefused as exc:
            raise refuse(exc.status, exc.code, exc.reasons) from None
        rule = self._rule(item.case)
        if rule is None:
            raise refuse(409, "rule_unavailable", [f"no label rule for case {item.case} (contract)"])
        allowed_reasons = REASONS.get(req.action)
        if allowed_reasons is None and req.reason is not None:
            raise refuse(422, "invalid_request", [f"reason: {req.action} takes no reason"])
        if allowed_reasons is not None and req.reason not in allowed_reasons:
            raise refuse(422, "invalid_request", [f"reason: one of {', '.join(allowed_reasons)}"])
        needs_label = req.action in NEEDS_INPUT
        if needs_label != (req.label is not None):
            raise refuse(
                422,
                "invalid_request",
                [f"label: {'required' if needs_label else 'not taken'} for {req.action}"],
            )
        label: Any = None
        if needs_label:
            try:
                label = rule.normalize(req.label)
            except InvalidLabel as exc:
                raise refuse(422, "invalid_label", [str(exc)]) from None
        content_digest = digest_json(
            {
                "item_id": item.item_id,
                "expected_revision": req.expected_revision,
                "action": req.action,
                "label": label,
                "reason": req.reason,
                "actor_id": actor.actor_id,
            }
        )
        lock_dir = self.paths.locks / "review"
        lock_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(lock_dir / f"{item.item_id}.lock")):
            self._reconcile(item.item_id)
            found = self.store.decision_by_key(req.decision_key)
            if found is not None:
                if found[0] != item.item_id or found[1] != content_digest:
                    raise refuse(
                        409, "decision_key_reused", ["this decision key was used for another decision"]
                    )
                self.store.record_audit(
                    "decision_replayed", outcome="recorded", subject=req.decision_key, **fields
                )
                return DecisionResult(item.item_id, item.case, found[2], replayed=True)
            item = self.store.item(item.item_id) or item
            pending = self.store.intent_by_key(req.decision_key)
            if pending is not None:
                if pending["item_id"] != item.item_id or pending["content_digest"] != content_digest:
                    raise refuse(
                        409, "decision_key_reused", ["this decision key was used for another decision"]
                    )
                if int(pending["revision"]) != item.revision + 1:
                    raise refuse(
                        409,
                        "stale_revision",
                        [f"the item changed since it was shown (now revision {item.revision}); reopen it"],
                    )
                return self._complete(token, pending, refuse)  # resume this decision's own intent
            if item.revision != req.expected_revision:
                raise refuse(
                    409,
                    "stale_revision",
                    [f"the item changed since it was shown (now revision {item.revision}); open it again"],
                )
            shown = self.store.presented(item.item_id, actor.actor_id)
            if shown is None:
                raise refuse(409, "not_presented", ["open the item before deciding on it"])
            if needs_label:
                resolved, _ = self._resolve(item)
                if not resolved.shown or shown.detail.get("input_status") != "shown":
                    raise refuse(
                        409,
                        "input_not_shown",
                        [
                            "the input was not shown to this reviewer (or is no longer referenceable): "
                            "it cannot be labelled from it"
                        ],
                    )
            intent = self._intent(actor, item, req, label, content_digest, channel, refuse)
            self.store.insert_intent(intent)
            return self._complete(token, self.store.intent_by_key(req.decision_key) or intent, refuse)

    def _intent(
        self,
        actor: Reviewer,
        item: Item,
        req: DecisionRequest,
        label: Any,
        content_digest: str,
        channel: Channel,
        refuse: Callable[[int, str, list[str]], ReviewRefused],
    ) -> dict[str, Any]:
        """The decision fixed before anything is written: its state, and the exact F01 submission
        (feedback id from the decision key, observed time, version and what it corrects)."""
        now = self.now()
        revision = item.revision + 1
        pred = self.ledger.prediction(item.prediction_id)
        output = pred.output if pred is not None and pred.output is not None else {}
        thread = self.ledger.thread(item.prediction_id)
        state, write, parties = _plan(req.action, req.reason, item, thread, label, actor, refuse)
        feedback_id = feedback_json = None
        if write:
            version = thread.head.version + 1 if thread.head is not None else 1
            corrects = thread.head.feedback_id if thread.head is not None else None
            feedback_id = (
                f"rv-{item.item_id.removeprefix('ri-')}-r{revision}-"
                + sha256_hex(req.decision_key.encode())[:10]
            )
            body = {
                "feedback_id": feedback_id,
                "prediction_id": item.prediction_id,
                "label": req.label,
                "source": "review",
                "observed_at": format_utc(now),
                "version": version,
                "corrects": corrects,
            }
            feedback_json = canonical_bytes(body).decode()
        mine = signals.model_label(item.case, output)
        agrees = None if mine is None or label is None else bool(mine == label)
        return {
            "decision_key": req.decision_key,
            "item_id": item.item_id,
            "case": item.case,
            "revision": revision,
            "content_digest": content_digest,
            "action": req.action,
            "state_after": state,
            "reason_code": req.reason,
            "label_json": None if label is None else canonical_bytes(label).decode(),
            "label_digest": None if label is None else digest_json(label),
            "feedback_id": feedback_id,
            "feedback_json": feedback_json,
            "ai_output_digest": item.ai_output_digest,
            "ai_agrees": None if agrees is None else int(agrees),
            "parties_json": canonical_bytes(sorted(parties)).decode(),
            "reviewer_id": actor.actor_id,
            "reviewer_role": actor.role.value,
            "channel": channel,
            "created_at": format_utc(now),
            "created_epoch": now.timestamp(),
        }

    def _complete(
        self,
        token: str | None,
        intent: Mapping[str, Any],
        refuse: Callable[[int, str, list[str]], ReviewRefused],
    ) -> DecisionResult:
        """Write the intent's feedback version (exactly the recorded submission; a resend of an
        already written one is answered from F01's ledger), then record the decision."""
        feedback: tuple[str, int, str | None] | None = None
        if intent["feedback_json"] is not None:
            body = loads_strict(intent["feedback_json"])
            try:
                result = self.intake.submit(token, body, channel=intent["channel"])
            except FeedbackRefused as exc:
                raise refuse(exc.status, exc.code, list(exc.reasons)) from None
            if result.outcome != "recorded" or result.version is None:
                raise refuse(409, "feedback_not_recorded", [f"the feedback ledger answered {result.outcome}"])
            feedback = (body["feedback_id"], result.version, result.event_digest)
        decision = self._record_decision(intent, feedback, recovered=False)
        return DecisionResult(intent["item_id"], self._case_of(intent), decision, replayed=False)

    def _case_of(self, intent: Mapping[str, Any]) -> str:
        if intent.get("case"):
            return str(intent["case"])
        item = self.store.item(intent["item_id"])
        return item.case if item is not None else ""

    def _reconcile(self, item_id: str) -> int:
        """Complete the item's pending intents whose feedback version F01 already holds (a crash or an
        error between the two writes); the others stay abandoned (nothing was written for them)."""
        item = self.store.item(item_id)
        if item is None:
            return 0
        done = 0
        for intent in self.store.pending_intents(item_id):
            if int(intent["revision"]) != item.revision + 1 or intent["feedback_id"] is None:
                continue
            written = next(
                (
                    v
                    for v in self.ledger.thread(item.prediction_id).versions
                    if v.feedback_id == intent["feedback_id"]
                ),
                None,
            )
            if written is None or written.actor_id != intent["reviewer_id"]:
                continue
            self._record_decision(
                intent, (written.feedback_id, written.version, written.event_digest), recovered=True
            )
            item = self.store.item(item_id) or item
            done += 1
        return done

    def _record_decision(
        self, intent: Mapping[str, Any], feedback: tuple[str, int, str | None] | None, *, recovered: bool
    ) -> Decision:
        """Insert the decision of an intent and its audit entry (one transaction)."""
        label = None if intent["label_json"] is None else loads_strict(intent["label_json"])
        decision = Decision(
            revision=int(intent["revision"]),
            decision_key=intent["decision_key"],
            action=intent["action"],
            state_after=intent["state_after"],
            reason_code=intent["reason_code"],
            label=label,
            label_digest=intent["label_digest"],
            feedback_id=feedback[0] if feedback else None,
            feedback_version=feedback[1] if feedback else None,
            feedback_event_digest=feedback[2] if feedback else None,
            ai_output_digest=intent["ai_output_digest"],
            ai_agrees=None if intent["ai_agrees"] is None else bool(intent["ai_agrees"]),
            reviewer_id=intent["reviewer_id"],
            reviewer_role=intent["reviewer_role"],
            channel=intent["channel"],
            decided_at=intent["created_at"],
        )
        now = self.now()
        item = self.store.item(intent["item_id"])
        with self.store.tx() as conn:
            entry = audit.append(
                conn,
                "decision",
                outcome="recorded",
                at=now,
                actor_id=decision.reviewer_id,
                actor_role=decision.reviewer_role,
                case=item.case if item is not None else None,
                item_id=intent["item_id"],
                subject=decision.feedback_event_digest or decision.label_digest,
                detail={
                    **{k: v for k, v in decision.public().items() if k not in ("reviewer", "reviewer_role")},
                    "parties": loads_strict(intent["parties_json"]),
                    "recovered": recovered,
                },
            )
            conn.execute(
                "INSERT INTO review_decisions(item_id, revision, decision_key, content_digest, action,"
                " state_after, reason_code, label_json, label_digest, feedback_id, feedback_version,"
                " feedback_event_digest, ai_output_digest, ai_agrees, reviewer_id, reviewer_role, channel,"
                " decided_at, decided_epoch, audit_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    intent["item_id"],
                    decision.revision,
                    decision.decision_key,
                    intent["content_digest"],
                    decision.action,
                    decision.state_after,
                    decision.reason_code,
                    intent["label_json"],
                    decision.label_digest,
                    decision.feedback_id,
                    decision.feedback_version,
                    decision.feedback_event_digest,
                    decision.ai_output_digest,
                    intent["ai_agrees"],
                    decision.reviewer_id,
                    decision.reviewer_role,
                    decision.channel,
                    decision.decided_at,
                    float(intent["created_epoch"]),
                    entry.hash,
                ),
            )
        return decision

    # ------------------------------------------------------------------ estimates and export

    def estimate(self, token: str | None, case: str) -> dict[str, Any]:
        """Aggregates for a human role that reads quality (never the agent or a service)."""
        from .estimates import estimate

        self.authenticate(token, roles=ESTIMATE_ROLES)
        try:
            return estimate(self.store, case)
        except RuleUnavailable:
            raise ReviewRefused(
                409, "rule_unavailable", [f"no label rule for case {case} (contract)"]
            ) from None

    def export(self, token: str | None, case: str, *, channel: Channel = "api") -> dict[str, Any]:
        from .export import export_labels

        actor = self.authenticate(token, roles=EXPORT_ROLES)
        if self.store.stopped():
            raise self._refuse(
                403,
                "forbidden",
                ["kill switch active: no export"],
                "access_refused",
                actor_id=actor.actor_id,
                actor_role=actor.role.value,
                case=case,
            )
        return export_labels(
            self.store, case, actor_id=actor.actor_id, actor_role=actor.role.value, channel=channel
        )


def dispute_parties(item: Item, head_actor: str) -> set[str]:
    """Who took part in the item's current dispute: the author of the current label and the second
    reviewers who disagreed with it since the last label or correction."""
    parties = {head_actor}
    for d in reversed(item.decisions):
        if d.action in ("label", "correct"):
            parties.add(d.reviewer_id)
            break
        if d.action == "second_review":
            parties.add(d.reviewer_id)
    return parties


def _plan(
    action: str,
    reason: str | None,
    item: Item,
    thread: Thread,
    label: Any,
    actor: Reviewer,
    refuse: Callable[[int, str, list[str]], ReviewRefused],
) -> tuple[str, bool, set[str]]:
    """(state after, whether a feedback version is written, the dispute's parties) of one decision.

    - `label` only on a prediction without any label version (open / held item); a label from any
      source (another system's, an earlier review's) is never overwritten by a blind label: confirm
      it with `second_review` or change it with `correct` and a reason (409 `already_labelled`);
    - `second_review` of the current label by someone who did not write it (labelled item, or an
      open / held item whose prediction carries another source's label);
    - `correct` with `mislabel` (a new version), or with `adjudication` on a disputed item by a
      reviewer who is neither the author of the label nor a second reviewer of the dispute;
    - `hold` / `reject` on open or held items only."""
    state = item.state

    def not_allowed() -> ReviewRefused:
        return refuse(409, "action_not_allowed", [f"{action} is not possible in state {state}"])

    if action in ("hold", "reject"):
        if state not in ("open", "held"):
            raise not_allowed()
        return ("held" if action == "hold" else "rejected"), False, set()
    if state == "rejected":
        raise not_allowed()
    if thread.versions and thread.status == "incomplete":
        raise refuse(
            409, "label_thread_incomplete", ["the prediction's label thread is incomplete; retry later"]
        )
    head = thread.head if thread.status == "labelled" else None
    if action == "label":
        if state not in ("open", "held"):
            raise not_allowed()
        if thread.versions:
            raise refuse(
                409,
                "already_labelled",
                [
                    f"the prediction already has a label (version {len(thread.versions)}, source "
                    f"{thread.versions[-1].source}): confirm it with a second review or correct it "
                    "with a reason"
                ],
            )
        return "labelled", True, set()
    if head is None:
        raise refuse(409, "no_current_label", ["the prediction has no current label to review"])
    if action == "second_review":
        if state not in ("open", "held", "labelled"):
            raise not_allowed()
        authors = {head.actor_id} | {
            d.reviewer_id for d in item.decisions if d.action in ("label", "correct")
        }
        if actor.actor_id in authors:
            raise refuse(409, "same_reviewer", ["a second review needs another reviewer"])
        return ("confirmed" if label == head.label else "disputed"), False, set()
    # correct
    if state == "disputed":
        if reason != "adjudication":
            raise refuse(422, "invalid_request", ["reason: a disputed item is settled by an adjudication"])
        parties = dispute_parties(item, head.actor_id)
        if actor.actor_id in parties:
            raise refuse(
                409,
                "party_to_dispute",
                ["an adjudication comes from a reviewer who is not party to the dispute"],
            )
        if label == head.label:
            return "confirmed", False, parties
        return "labelled", True, parties
    if reason == "adjudication":
        raise refuse(422, "invalid_request", ["reason: adjudication settles a disputed item only"])
    if label == head.label:
        raise refuse(409, "no_change", ["the label is already the current label"])
    return "labelled", True, set()
