"""X18 (G03): a deploy with an expired, revoked or swapped permit is refused, and the reason and the
digests involved are recorded in the approval audit.

The project is the G03 test template (`testing.kits.approval`): a temporary anomaly project from synthetic
fixture readings whose candidates were evaluated through the G02 intake (structure checks only)."""

from __future__ import annotations

import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.approval.audit import AuditEntry
from mlops_factory.approval.permits import PermitCheck, check_permit, revoked_permit_ids
from mlops_factory.canonical import canonical_bytes, format_utc
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.contracts import AutonomyContract
from mlops_factory.contracts.manifests import ReleaseTarget
from mlops_factory.contracts.registry import load_document
from mlops_factory.lineage.toy import flip_byte
from mlops_factory.policy.decide import ActorClaim, OperationRequest, PolicyContext, decide
from mlops_factory.testing.kits.approval import (
    CASE,
    T0,
    TARGET,
    Template,
    contract_file,
    shared_template,
    world,
)


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    return shared_template(tmp_path_factory)


def test_expired_revoked_or_swapped_permits_are_refused(template: Template, tmp_path: Path) -> None:
    w = world(template, tmp_path)
    c1, c2, c3 = w.candidates
    operator = w.tokens["operator"]
    hour = T0 + timedelta(hours=1)
    with w.desk() as desk:
        conn = desk.store.conn
        desk.set_settings(operator, case=CASE, default_expiry_hours=24, max_expiry_hours=72)
        p1 = w.approve(desk, c1, key="x18-first-release")  # first release: no current release
        pid1, r1 = p1.permit.permit_id, p1.permit.evaluation_report
        denied = 0

        def check(pid: str, *, candidate: str = c1, current: str | None = None, **kw: Any) -> PermitCheck:
            return check_permit(
                w.paths,
                pid,
                candidate=candidate,
                target=kw.pop("target", TARGET),
                current_release=current,
                now=kw.pop("now", hour),
                **kw,
            )

        def refused(fragment: str, pid: str = pid1, **kw: Any) -> AuditEntry:
            nonlocal denied
            res = check(pid, **kw)
            assert not res.allowed and any(fragment in r for r in res.reasons), res.reasons
            denied += 1
            last = desk.audit.entries(kind="deploy_check")[-1]
            assert (last.outcome, last.permit_id, last.case) == ("deny", pid, kw.get("target", TARGET).case)
            assert any(fragment in r for r in last.detail["reasons"])
            assert last.detail["candidate"] == kw.get("candidate", c1)  # the digest that was asked for
            return last

        assert check(pid1).allowed  # control: the bound values pass

        # expiry window
        e = refused(f"expired at {format_utc(T0 + timedelta(hours=24))}", now=T0 + timedelta(hours=24))
        assert (e.subject, e.detail["approved_candidate"], e.detail["approved_evaluation_report"]) == (
            p1.digest,
            c1,
            r1,
        )
        refused("is not valid before", now=T0 - timedelta(minutes=1))

        # another candidate, report or target than the approved ones
        e = refused("differs from the approved candidate", candidate=c2)
        assert (e.detail["candidate"], e.detail["approved_candidate"]) == (c2, c1)
        other_report = w.save_forged(c1, reasons=["another evaluation of the same candidate"])
        e = refused("differs from the approved report", evaluation_report=other_report)
        assert e.detail["evaluation_report"] == other_report
        refused("differs from the permit's target", target=ReleaseTarget(case="fraud_demo"))

        # an old baseline's permit: c1 was approved as the first release; after rel-anomaly-1 it is stale
        refused("but the permit was approved against none (first release)", current="rel-anomaly-1")
        w.releases.current[CASE] = "rel-anomaly-1"
        p2 = w.approve(desk, c2, key="x18-second-release")
        pid2 = p2.permit.permit_id
        assert p2.permit.expected_current_release == "rel-anomaly-1"
        assert check(pid2, candidate=c2, current="rel-anomaly-1").allowed
        # a concurrent release moved the route first
        e = refused(
            "the current release is rel-anomaly-2, but the permit was approved against rel-anomaly-1",
            pid=pid2,
            candidate=c2,
            current="rel-anomaly-2",
        )
        assert (e.detail["current_release"], e.detail["expected_current_release"]) == (
            "rel-anomaly-2",
            "rel-anomaly-1",
        )

        # the model was swapped after approval: the approved bundle no longer verifies
        flip = flip_byte(w.bundle_file(c1))
        e = refused("the approved candidate failed verification")
        assert any("candidate_changed" in r for r in e.detail["reasons"])  # G02: the evidence is stale too
        flip.restore()
        # the evaluation report changed or disappeared after approval
        f = w.report_file(r1)
        original = f.read_bytes()
        f.write_bytes(original.replace(b'"verdict":"pass"', b'"verdict":"fail"', 1))
        refused("the approved evaluation report no longer loads")
        f.unlink()
        refused("the approved evaluation report no longer loads")
        f.write_bytes(original)
        # the evaluation contract was swapped after approval
        ev = contract_file(w.root, "evaluation")
        contract = ev.read_bytes()
        ev.write_bytes((ev.parent / "history" / "evaluation.v1.yaml").read_bytes())
        e = refused("the evaluation contract changed after the evaluation")
        assert any("contract_changed" in r for r in e.detail["reasons"])
        ev.write_bytes(contract)
        # the kill switch is on
        conn.execute(
            "INSERT INTO flags(name, value, set_by, reason, updated_at)"
            " VALUES ('stop', '1', 'operator', 'x18', ?)",
            (format_utc(T0),),
        )
        refused("kill switch active")
        conn.execute("DELETE FROM flags WHERE name='stop'")
        e = refused("unknown permit", pid="permit-0000000000000000")
        assert e.subject is None and e.detail["approved_candidate"] is None
        assert check(pid1).allowed  # restored evidence passes again

        # the policy's deploy decision uses the same revocations
        autonomy = load_document(contract_file(w.root, "autonomy"), expect=AutonomyContract)
        assert isinstance(autonomy, AutonomyContract)

        def policy_deploy() -> tuple[str, tuple[str, ...]]:
            ctx = PolicyContext(
                policy=desk.policy,
                autonomy=autonomy,
                now=hour,
                token_hashes=w.hashes(),
                current_release=None,
                route_generation=0,
                revoked_permits=revoked_permit_ids(w.paths),
            )
            req = OperationRequest(
                "deploy",
                ActorClaim("svc", Role.service, w.tokens["svc"]),
                case=CASE,
                evidence={"candidate": c1, "expected_route_generation": 0},
                permit=p1.permit,
            )
            d = decide(req, ctx)
            return d.outcome, d.reasons

        assert policy_deploy()[0] == "allow"

        # revoked: refused from now on, by the check and by the policy
        rev = desk.revoke(operator, pid1, reason="x18: a data issue was found after approval")
        assert rev.created and rev.revocation.revoked_by == "operator"
        e = refused(f"permit {pid1} was revoked")
        assert e.subject == p1.digest
        assert not desk.revoke(operator, pid1, reason="again").created
        outcome, reasons = policy_deploy()
        assert outcome == "deny" and f"permit {pid1} revoked" in reasons[0]
        # resending the original issue request returns the revoked permit; it is not re-activated
        replay = desk.issue(operator, p1.request)
        assert not replay.created and replay.record.revoked
        refused("was revoked")
        # a revocation cannot be removed; bypassing the trigger, the audit entry still revokes it
        with pytest.raises(sqlite3.IntegrityError, match="final"):
            conn.execute("DELETE FROM permit_revocations WHERE permit_id=?", (pid1,))
        assert desk.verify() == []  # the chain and every bound row are intact up to here
        conn.execute("DROP TRIGGER permit_revocations_no_delete")
        conn.execute("DELETE FROM permit_revocations WHERE permit_id=?", (pid1,))
        refused("was revoked")
        assert pid1 in revoked_permit_ids(w.paths)

        # a permit row rewritten after issue to name another candidate
        p3 = w.approve(desk, c3, key="x18-third-release")
        pid3 = p3.permit.permit_id
        assert check(pid3, candidate=c3, current="rel-anomaly-1").allowed
        conn.execute("DROP TRIGGER release_permits_no_update")
        forged = p3.permit.model_copy(update={"candidate": c2})
        conn.execute(
            "UPDATE release_permits SET permit_json=?, candidate=?, permit_digest=? WHERE permit_id=?",
            (canonical_bytes(forged).decode(), c2, forged.content_digest(), pid3),
        )
        refused(
            "the issue record in the approval audit does not match this permit",
            pid=pid3,
            candidate=c2,
            current="rel-anomaly-1",
        )
        # a permit row inserted without the desk (no issue record)
        fake = p3.permit.model_copy(update={"permit_id": "permit-forged00000001", "candidate": c2})
        conn.execute(
            "INSERT INTO release_permits(permit_id, idempotency_key, request_digest, request_json, case_id,"
            " candidate, evaluation_report, expected_current_release, review_digest, permit_json,"
            " permit_digest, approved_by, issued_at, expires_at, audit_hash)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                fake.permit_id,
                "forged-key-0001",
                p3.request.review,
                canonical_bytes(p3.request).decode(),
                CASE,
                c2,
                fake.evaluation_report,
                fake.expected_current_release,
                p3.request.review,
                canonical_bytes(fake).decode(),
                fake.content_digest(),
                "operator",
                format_utc(fake.issued_at),
                format_utc(fake.expires_at),
                "0" * 64,
            ),
        )
        refused(
            "no issue record in the approval audit", pid=fake.permit_id, candidate=c2, current="rel-anomaly-1"
        )
        problems = desk.verify()
        assert f"permit {pid3}: the issue record in the approval audit does not match this permit" in problems
        assert f"permit {fake.permit_id}: the permit has no issue record in the approval audit" in problems

        # every deploy check is audited with its outcome, reasons and the digests involved
        checks = desk.audit.entries(kind="deploy_check")
        denies = [x for x in checks if x.outcome == "deny"]
        assert len(denies) == denied and all(x.detail["reasons"] for x in denies)
        assert all(not x.detail["reasons"] for x in checks if x.outcome == "allow")
        assert {x.detail["candidate"] for x in checks} == {c1, c2, c3}
        for x in checks:
            assert {"approved_candidate", "evaluation_report", "current_release", "target"} <= set(x.detail)
