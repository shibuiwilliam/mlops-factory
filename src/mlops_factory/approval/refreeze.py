"""Re-freezing a holdout for a renamed case: a person's decision after an independent recomputation (V14).

    factory evaluation refreeze --case <case> [--holdout sha256:...]

ADR-0086 renames the six cases to `<case>_demo`. The evaluator now identifies a holdout by the case's *old*
name (`caseids.holdout_case`), so a renamed case keeps its holdout, the count of used candidates and the cap
of 10. But the evaluator's source changed for that (a new evaluator version, `intake.HOLDOUT_CASE_RULE`), and
a holdout stays pinned to the evaluator that first admitted it (`evaluator_pin:<holdout>`), so it is refused
(`evaluator_changed`) until an evaluation_owner re-pins it. That re-pin is this command. It is not an
acceptance evaluation and it never runs a candidate.

Order, each step before the next; a refusal at any step writes no pin and no freeze record:

1. an agent session is refused before anything else (the token is not even asked for, G05);
2. the person is authenticated (operator token) and must be an `evaluation_owner` that the approval policy
   allows for `change_evaluator` (`tokens.HumanOperation.refreeze`); the decision is audited either way;
3. the case's recorded holdout is read from the intake ledger (its records under either name of the case);
4. the holdout is recomputed from the data: the acceptance rows are read by the case's evaluator adapter, the
   identity is computed with the evaluator (`holdout_identity`, which maps the case through `holdout_case`)
   and once more by a separate path in this module (the old name, the canonical JSON, a SHA-256); the
   identities, the row count and the digest of the acceptance file must all equal what was recorded. The
   digest of the sorted row-id set is computed too; when an earlier re-freeze recorded one, it must equal it;
5. only then the live evaluator is checked and the policy decides: the loaded evaluator must be the hashed
   source of the running package (as for an acceptance run), and the same `change_evaluator` decision as
   `acceptance.repin_evaluator` applies (`policy.decide` with the evidence `holdout`, `evaluator` and
   `new_version_and_acceptance`, true here because the recomputation matched; the kill switch counts);
6. the live evaluator is exported (the stored bundle is re-hashed against the source) and the pin is moved to
   it in one ledger transaction with an audit event `holdout_refrozen` (`Intake.refreeze`, which looks at the
   pin and the records again inside the transaction, so two callers make one event). The event names counts
   and digests, never a row id. The result lists the previous and the live evaluator digest and the members
   that differ, so the person sees what is being pinned.

Append-only: intake rows, reports, candidates and the earlier evaluator bundle are not touched; the previous
pin stays in the audit chain. Candidates frozen under the old evaluator or code are not re-frozen here: a
candidate is frozen again by `factory candidate freeze` under the new case name (ADR-0086, impact).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlops_factory import caseids
from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json
from mlops_factory.control.budget import Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation import acceptance as ac
from mlops_factory.evaluation import bundle as eb
from mlops_factory.evaluation.cases import AcceptanceDataError, CaseNotSupported
from mlops_factory.evaluation.intake import (
    HOLDOUT_CASE_RULE,
    HOLDOUT_KIND,
    EvaluationRefused,
    Intake,
    IntakeRecord,
    holdout_identity,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import ActorClaim, OperationRequest, PolicyContext, decide, load_policy

from .tokens import (
    HumanActor,
    HumanOperation,
    OperationRefused,
    authorize_human,
    load_token_hashes,
    refusal_recorded,
    refuse_agent_session,
)

if TYPE_CHECKING:
    from mlops_factory.evaluation.cases import CaseAdapter

ROW_SET_KIND = "factory.row-set/v1"
EVENT = "holdout_refrozen"


class RefreezeRefused(OperationRefused):
    """The recomputation did not match, or there is nothing to re-freeze: nothing was frozen."""


@dataclass(frozen=True)
class Recomputation:
    """What the data gives now: digests and counts only (never a row id)."""

    case: str  # the case name given, as the person typed it
    holdout_case: str  # the name the identity is computed from
    holdout: str  # the evaluator's `holdout_identity`
    independent: str  # the same identity by the separate path of this module
    row_set: str  # digest of the sorted row ids
    rows: int
    acceptance_file: str  # digest of the acceptance file's bytes


@dataclass(frozen=True)
class Refrozen:
    case: str
    holdout: str
    rows: int
    row_set: str
    previous_evaluator: str | None
    evaluator: str
    changed: bool  # False: the holdout was already pinned to the live evaluator, nothing was written
    actor: str
    previous_layout: str | None = None  # the earlier bundle's version, when it still verifies
    live_layout: str = eb.LAYOUT
    changed_members: tuple[str, ...] = ()  # evaluator members whose digests differ (empty: not known)

    def view(self) -> dict[str, Any]:
        return {
            "refrozen": self.changed,
            "case": self.case,
            "holdout": self.holdout,
            "rows": self.rows,
            "row_set": self.row_set,
            "previous_evaluator": self.previous_evaluator,
            "evaluator": self.evaluator,
            "previous_layout": self.previous_layout,
            "live_layout": self.live_layout,
            "changed_members": list(self.changed_members),
            "identity_rule": HOLDOUT_CASE_RULE,
            "actor": self.actor,
        }


def independent_identity(old_name: str, row_ids: list[str]) -> str:
    """The holdout identity by a path of its own: the old name, canonical JSON, SHA-256 (not `digest_json`).

    A second computation of what `holdout_identity` gives, so that a change of either shows as a mismatch."""
    body = canonical_bytes({"case": old_name, "row_ids": sorted(row_ids), "kind": HOLDOUT_KIND})
    return "sha256:" + hashlib.sha256(body).hexdigest()


def row_set_digest(row_ids: list[str]) -> str:
    return digest_json({"kind": ROW_SET_KIND, "row_ids": sorted(row_ids)})


def recompute(paths: FactoryPaths, case: str, *, adapter: CaseAdapter | None = None) -> Recomputation:
    """Read the case's acceptance rows with the evaluator's adapter and recompute the holdout from them.

    Writes nothing. Raises `RefreezeRefused` (`unknown_case`, `case_not_supported`, `acceptance_data`)."""
    try:
        old = caseids.holdout_case(case)
        active = caseids.active(case)
    except caseids.CaseIdError as exc:
        raise RefreezeRefused("unknown_case", str(exc)) from exc
    if adapter is None:
        from mlops_factory.evaluation.case_adapters import adapter_for

        try:
            adapter = adapter_for(active)
        except CaseNotSupported as exc:
            raise RefreezeRefused("case_not_supported", str(exc)) from exc
    try:
        data = adapter.read_rows(paths)
        ids = list(adapter.row_ids(data))
    except AcceptanceDataError as exc:
        raise RefreezeRefused("acceptance_data", f"the acceptance rows cannot be read: {exc}") from exc
    if not ids:
        raise RefreezeRefused("acceptance_data", "the acceptance split has no rows")
    try:
        holdout = holdout_identity(case, ids)
    except ValueError as exc:
        raise RefreezeRefused("acceptance_data", f"the acceptance row ids are not a set: {exc}") from exc
    return Recomputation(
        case=case,
        holdout_case=old,
        holdout=holdout,
        independent=independent_identity(old, ids),
        row_set=row_set_digest(ids),
        rows=len(ids),
        acceptance_file=digest_bytes(data),
    )


def _recorded(paths: FactoryPaths, case: str, holdout: str | None) -> tuple[str, list[IntakeRecord]]:
    """The holdout whose records this case's candidates left, and those records (oldest first)."""
    try:
        names = [caseids.legacy_name(case), caseids.canonical(case)]
    except caseids.CaseIdError as exc:
        raise RefreezeRefused("unknown_case", str(exc)) from exc
    with Ledger(paths.control_db) as led:
        records = Intake(led).records(cases=names)
    if holdout is not None:
        records = [r for r in records if r.holdout == holdout]
    holdouts = sorted({r.holdout for r in records})
    if not holdouts:
        raise RefreezeRefused(
            "nothing_recorded",
            f"no evaluation was admitted for case {case}"
            + (f" on holdout {holdout}" if holdout else "")
            + ": there is no frozen holdout to re-freeze",
        )
    if len(holdouts) > 1:
        raise RefreezeRefused(
            "ambiguous_holdout",
            f"case {case} has {len(holdouts)} recorded holdouts; name one with --holdout: {holdouts}",
        )
    return holdouts[0], records


def _previous_row_set(paths: FactoryPaths, holdout: str) -> str | None:
    with Ledger(paths.control_db) as led:
        events = [e for e in led.events(holdout) if e["kind"] == EVENT]
    if not events:
        return None
    detail = events[-1].get("detail") or {}
    value = detail.get("row_set") if isinstance(detail, Mapping) else None
    return value if isinstance(value, str) else None


def _mismatches(
    now: Recomputation, holdout: str, records: list[IntakeRecord], previous_row_set: str | None
) -> list[str]:
    out: list[str] = []
    if now.holdout != now.independent:
        out.append("the evaluator's identity and the independent recomputation differ")
    if now.holdout != holdout:
        out.append("the recomputed holdout identity differs from the recorded one")
    out += [
        f"admission {r.intake_id} recorded {r.inputs.get('rows')} rows, the data has {now.rows}"
        for r in records
        if r.inputs.get("rows") != now.rows
    ]
    newest = records[-1]
    if newest.inputs.get("acceptance_file") != now.acceptance_file:
        out.append("the acceptance file differs from the one of the latest admission")
    if previous_row_set is not None and previous_row_set != now.row_set:
        out.append("the row-id set differs from the one of the earlier re-freeze")
    return out


def refreeze_holdout(
    paths: FactoryPaths,
    *,
    case: str,
    who: HumanActor,
    token: str | None,
    holdout: str | None = None,
    adapter: CaseAdapter | None = None,
    evaluator_root: Path | None = None,
) -> Refrozen:
    """Re-pin the case's holdout to the live evaluator when the independent recomputation matches and the
    policy allows `change_evaluator`.

    `who` is an authenticated evaluation_owner and `token` is the token that authenticated it
    (`run_refreeze` authenticates; the policy decision authenticates it again, as `repin_evaluator` does).
    Nothing is written before the match and the decision; a refusal carries reasons (counts and names, no
    values) and is recorded in the approval audit."""
    operation = HumanOperation.refreeze
    subject = recorded_subject(case, holdout)

    def refuse(code: str, message: str) -> OperationRefused:
        return refusal_recorded(paths, operation, RefreezeRefused(code, message), who=who, subject=subject)

    try:
        recorded, records = _recorded(paths, case, holdout)
        subject = recorded  # from here on the audit names the holdout
        now = recompute(paths, case, adapter=adapter)
        problems = _mismatches(now, recorded, records, _previous_row_set(paths, recorded))
        if problems:
            raise RefreezeRefused("recompute_mismatch", "; ".join(problems))
    except RefreezeRefused as exc:
        raise refusal_recorded(paths, operation, exc, who=who, subject=subject) from None
    live = eb.evaluator_digest(evaluator_root)
    with Ledger(paths.control_db) as led:
        pin = Intake(led).pin(recorded)
    if pin is not None and pin.evaluator == live:
        return Refrozen(case, recorded, now.rows, now.row_set, pin.evaluator, live, False, who.actor_id)
    # the evaluator being pinned is the one that runs: its source is the hashed source, loaded unmodified
    if not eb.is_default_root(evaluator_root):
        raise refuse(
            "evaluator_changed", "the evaluator to pin is not the running package's evaluator"
        ) from None
    try:
        ac._require_evaluator_runtime()
    except EvaluationRefused as exc:
        raise refuse("evaluator_changed", exc.detail) from None
    live_members = eb.member_digests(evaluator_root)
    previous_members: dict[str, str] | None = None
    previous_layout: str | None = None
    if pin is not None:
        try:
            previous_members = eb.verify_bundle(paths, pin.evaluator)
            previous_layout = eb.bundle_layout(paths, pin.evaluator)
        except eb.EvaluatorBundleError:
            previous_members = (
                None  # the earlier bundle is gone or does not verify: the member list is unknown
            )
    changed = () if previous_members is None else eb.changed_members(previous_members, live_members)
    # the same decision as `acceptance.repin_evaluator`: a human role, a new version, an independent check
    request = OperationRequest(
        "change_evaluator",
        ActorClaim(who.actor_id, who.role, token),
        case=now.holdout_case,
        evidence={"holdout": recorded, "evaluator": live, "new_version_and_acceptance": True},
    )
    with Ledger(paths.control_db) as led:
        context = PolicyContext(
            policy=load_policy(paths.root),
            autonomy=None,
            now=datetime.now(UTC),
            token_hashes=load_token_hashes(paths),
            stopped=Budget(led).stopped(),
        )
        decision = decide(request, context)
        if not decision.allowed:
            reasons = "; ".join(decision.reasons)
            led.record(
                "holdout",
                recorded,
                "evaluator_repin_denied",
                who.actor_id,
                role=who.role.value,
                evaluator=live,
                reason=reasons,
            )
    if not decision.allowed:
        raise refuse("policy_denied", "; ".join(decision.reasons)) from None
    try:
        eb.export_bundle(
            paths, evaluator_root
        )  # stores the live evaluator and re-hashes it against the source
    except eb.EvaluatorBundleError as exc:
        raise refuse("evaluator_bundle", f"the live evaluator does not verify: {exc}") from None
    detail = {
        "case": case,
        "holdout_case": now.holdout_case,
        "rows": now.rows,
        "row_set": now.row_set,
        "acceptance_file": now.acceptance_file,
        "admissions": len(records),
        "identity_rule": HOLDOUT_CASE_RULE,
        "approved_role": who.role.value,
        "changed_members": list(changed),
    }
    with Ledger(paths.control_db) as led:
        new, did = Intake(led).refreeze(
            recorded,
            live,
            actor=f"{who.actor_id} ({who.role.value})",
            reason="re-freeze after the independent recomputation of the holdout matched",
            detail=detail,
        )
    previous = pin.evaluator if pin is not None else None
    return Refrozen(
        case,
        recorded,
        now.rows,
        now.row_set,
        previous if did else (new.evaluator if new else previous),
        live,
        did,
        who.actor_id,
        previous_layout,
        eb.LAYOUT,
        changed,
    )


def recorded_subject(case: str, holdout: str | None) -> str:
    return holdout or f"case:{case}"


def run_refreeze(
    paths: FactoryPaths,
    *,
    case: str,
    holdout: str | None,
    actor: str | None,
    token: str | Callable[[], str] | None,
    adapter: CaseAdapter | None = None,
    evaluator_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Refrozen:
    """`factory evaluation refreeze`: refuse an agent session, authenticate an evaluation_owner, then
    `refreeze_holdout`. Raises `OperationRefused` (the reason code; never a token)."""
    subject = recorded_subject(case, holdout)
    refuse_agent_session(paths, HumanOperation.refreeze, subject=subject, environ=environ)
    given: list[str] = []
    offered: str | Callable[[], str] | None = token
    if isinstance(token, str):
        given.append(token)
    elif token is not None:
        read = token

        def obtain() -> str:
            given.append(read())
            return given[-1]

        offered = obtain

    who = authorize_human(
        paths,
        HumanOperation.refreeze,
        offered,
        claimed_actor=actor,
        subject=subject,
        detail={"case": case},
        environ=environ,
    )
    return refreeze_holdout(
        paths,
        case=case,
        who=who,
        token=given[0] if given else None,
        holdout=holdout,
        adapter=adapter,
        evaluator_root=evaluator_root,
    )


__all__ = [
    "EVENT",
    "Recomputation",
    "RefreezeRefused",
    "Refrozen",
    "independent_identity",
    "recompute",
    "refreeze_holdout",
    "row_set_digest",
    "run_refreeze",
]
