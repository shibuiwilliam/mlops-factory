"""The operation decision function (C02).

`decide()` returns allow / deny / inconclusive with reasons. It is pure: all
facts (tokens, current release, revocations, stop flag, clock) come in through
`PolicyContext`, so the same function backs the controller, hooks and tests.
Missing evidence never becomes `allow` (docs/design/09-feedback-human.md).
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from mlops_factory.contracts.base import FactoryModel, Operation, Role, blocked_operations
from mlops_factory.contracts.contracts import AutonomyContract
from mlops_factory.contracts.manifests import ReleasePermit
from mlops_factory.contracts.registry import load_document, parse_document
from mlops_factory.pathrules import is_secret, match_any, normalize_rel
from mlops_factory.policy.model import OperationPolicy

Outcome = Literal["allow", "deny", "inconclusive"]


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    reasons: tuple[str, ...]
    operation: str
    actor_id: str | None = None

    @property
    def allowed(self) -> bool:
        return self.outcome == "allow"


@dataclass(frozen=True)
class ActorClaim:
    actor_id: str
    role: Role
    token: str | None


@dataclass
class OperationRequest:
    operation: str
    actor: ActorClaim
    case: str | None = None
    paths: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    permit: ReleasePermit | None = None


@dataclass
class PolicyContext:
    policy: OperationPolicy
    autonomy: AutonomyContract | None
    now: datetime
    token_hashes: Mapping[str, tuple[str, Role]] = field(default_factory=dict)  # actor -> (sha256, role)
    contracts: Iterable[FactoryModel] = ()
    stopped: bool = False
    current_release: str | None = None
    route_generation: int | None = None
    revoked_permits: frozenset[str] = frozenset()
    known_safe_releases: frozenset[str] = frozenset()


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _authenticate(req: OperationRequest, ctx: PolicyContext) -> str | None:
    rec = ctx.token_hashes.get(req.actor.actor_id)
    if rec is None or req.actor.token is None:
        return "authentication: unknown actor or missing token"
    expected, role = rec
    if not hmac.compare_digest(expected, hash_token(req.actor.token)):
        return "authentication: token mismatch"
    if role != req.actor.role:
        return f"authentication: actor is registered as {role.value}, not {req.actor.role.value}"
    return None


def _active_grants(req: OperationRequest, ctx: PolicyContext, op: Operation) -> tuple[list[Any], list[str]]:
    if ctx.autonomy is None:
        return [], []
    active, expired = [], []
    for g in ctx.autonomy.standing_grants:
        if g.actor_role != req.actor.role or op not in g.operations:
            continue
        if g.scope.cases and req.case not in g.scope.cases:
            continue
        if g.granted_at > ctx.now:
            continue  # not valid yet
        if g.expires_at is not None and g.expires_at <= ctx.now:
            expired.append(g.id)
        else:
            active.append(g)
    return active, expired


def decide(req: OperationRequest, ctx: PolicyContext) -> Decision:
    def out(outcome: Outcome, *reasons: str) -> Decision:
        return Decision(outcome, tuple(reasons), req.operation, req.actor.actor_id)

    try:
        op = Operation(req.operation)
    except ValueError:
        return out("deny", f"unknown operation {req.operation!r}")
    rule = ctx.policy.operations.get(op)
    if rule is None:
        return out("deny", f"operation {op.value} is not in policy v{ctx.policy.version}")

    if (why := _authenticate(req, ctx)) is not None:
        return out("deny", why)

    if ctx.stopped and not rule.allowed_while_stopped:
        return out("deny", "kill switch active: only stop/inspection operations are allowed")

    pre_authorized = ctx.autonomy is not None and op.value in ctx.autonomy.pre_authorized
    grants, expired = _active_grants(req, ctx, op)
    role_ok = req.actor.role in rule.roles
    if req.actor.role == Role.agent:
        # the agent acts only through an unexpired standing grant or a pre-authorized
        # operation, and never outside the roles the policy lists for the operation
        role_ok = role_ok and (bool(grants) or pre_authorized)
    if not role_ok:
        if expired:
            return out("deny", f"grant expired: {', '.join(expired)}")
        return out("deny", f"role {req.actor.role.value} may not {op.value}")

    reasons: list[str] = []
    # path scope (case-folded, see pathrules)
    if rule.agent_paths_checked and req.actor.role == Role.agent:
        if not req.paths:
            return out("inconclusive", "missing evidence: paths")
        if grants and not any(g.scope.paths for g in grants):
            return out("deny", "grant has no path scope")
    if req.paths:
        allowed_globs = [p for g in grants for p in g.scope.paths]
        protected = list(ctx.autonomy.protected_paths) if ctx.autonomy else []
        for raw in req.paths:
            rel = normalize_rel(raw)
            if rel is None:
                return out("deny", f"path outside project: {raw}")
            if is_secret(rel, ctx.policy.secret_globs):
                return out("deny", f"path is secret material: {rel}")
            if rule.denies_acceptance_data and match_any(rel, ctx.policy.acceptance_data_globs):
                return out("deny", f"acceptance data is not readable by {op.value}: {rel}")
            if req.actor.role == Role.agent and rule.agent_paths_checked:
                if match_any(rel, protected):
                    return out("deny", f"protected path: {rel}")
                if not match_any(rel, allowed_globs):
                    return out("deny", f"path not in granted scope: {rel}")
    # egress
    if rule.egress_checked:
        allowed_domains = set(ctx.autonomy.allowed_egress_domains) if ctx.autonomy else set()
        for g in grants:
            allowed_domains |= set(g.scope.domains)
        for d in req.domains:
            if d.lower() not in allowed_domains:
                return out("deny", f"domain not allowed: {d}")

    # contracts with unknown values block their operations
    for doc in ctx.contracts:
        if paths := blocked_operations(doc).get(op):
            reasons.append(f"blocked by unknown contract values: {', '.join(paths)}")
    if reasons:
        return out("inconclusive", *reasons)

    # required evidence
    # absent or None is missing; 0/False are values (e.g. route generation 0, a failed report)
    missing = [r for r in rule.requires if req.evidence.get(r) is None]
    if op == Operation.deploy and req.permit is None:
        missing.append("permit")
    if missing:
        return out("inconclusive", f"missing evidence: {', '.join(sorted(set(missing)))}")

    if op == Operation.approve_release and req.evidence.get("evaluation_report_pass") is not True:
        return out("deny", "evaluation report is not a pass")

    if op == Operation.deploy and (req.case is None or ctx.route_generation is None):
        return out("inconclusive", "deploy needs the target case and the current route generation")

    if op == Operation.deploy and req.permit is not None:
        p = req.permit
        if p.issued_at > ctx.now:
            return out("deny", f"permit {p.permit_id} is not valid yet")
        if p.permit_id in ctx.revoked_permits:
            return out("deny", f"permit {p.permit_id} revoked")
        if p.expires_at <= ctx.now:
            return out("deny", f"permit {p.permit_id} expired")
        if p.candidate != req.evidence.get("candidate"):
            return out("deny", "candidate differs from the approved candidate")
        if p.target.case != req.case:
            return out("deny", "permit target case mismatch")
        if p.expected_current_release != ctx.current_release:
            return out("deny", "current release differs from the one the permit expected; re-evaluate")
        if (
            ctx.route_generation is not None
            and req.evidence.get("expected_route_generation") != ctx.route_generation
        ):
            return out("deny", "route generation changed")

    if op == Operation.rollback and req.evidence.get("known_safe_release") not in ctx.known_safe_releases:
        return out("deny", "rollback target is not a known safe release")

    protected_change = op in (Operation.change_contract, Operation.change_evaluator, Operation.change_budget)
    if protected_change and req.evidence.get("new_version_and_acceptance") is not True:
        return out("deny", "protected changes need a new version and an independent acceptance check")

    return out("allow", "granted" if grants else ("pre-authorized" if pre_authorized else "role permitted"))


# ------------------------------------------------------------------ loading


def load_policy(root: Path) -> OperationPolicy:
    from mlops_factory.contracts.registry import read_document

    return OperationPolicy.model_validate(read_document(root / "contracts/policy/operations.yaml"))


def load_case_contracts(root: Path, case: str) -> dict[str, FactoryModel]:
    out: dict[str, FactoryModel] = {}
    for kind in ("business", "data", "experiment", "evaluation", "deployment", "autonomy"):
        out[kind] = load_document(root / "contracts/cases" / case / f"{kind}.yaml")
        if getattr(out[kind], "case", None) != case:
            raise ValueError(f"{case}/{kind}.yaml declares case {getattr(out[kind], 'case', None)!r}")
    return out


def parse_permit(data: dict[str, Any]) -> ReleasePermit:
    doc = parse_document(data, expect=ReleasePermit)
    assert isinstance(doc, ReleasePermit)
    return doc
