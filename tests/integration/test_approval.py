"""G03: human release permits bound to digests, target, current release and expiry.

The project is a temporary anomaly project (synthetic fixture readings: structure checks only, never
performance evidence) built once per session (`testing.kits.approval`): its candidates were evaluated
through the G02 intake, so their reports are current acceptance evidence. Each test works on its own
copy. Labels and rows are never loaded into assertions.
"""

from __future__ import annotations

import html
import inspect
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from mlops_factory.approval.app import create_app, serve
from mlops_factory.approval.permits import (
    MAX_EXPIRY_HOURS,
    Forbidden,
    IdempotencyConflict,
    InvalidRequest,
    PermitDesk,
    PermitRefused,
    PermitStore,
    SettingsRequired,
    Unauthenticated,
    check_permit,
)
from mlops_factory.approval.review import build_review
from mlops_factory.approval.tokens import load_token_hashes, registry_path
from mlops_factory.canonical import digest_json
from mlops_factory.cli.main import app as factory_cli
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.contracts import AutonomyContract
from mlops_factory.contracts.manifests import Approver, ReleasePermit
from mlops_factory.contracts.registry import load_document
from mlops_factory.evaluation.acceptance import evidence_problems, run_acceptance
from mlops_factory.evaluation.bundle import REQUIRED_MEMBERS, package_root
from mlops_factory.interfaces.evaluation import load_report
from mlops_factory.lineage.docs import DocStore
from mlops_factory.lineage.freeze import load_candidate
from mlops_factory.lineage.toy import flip_byte
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.policy.decide import ActorClaim, OperationRequest, PolicyContext, decide, hash_token
from mlops_factory.testing.kits.approval import (
    CASE,
    T0,
    TARGET,
    ApprovalWorld,
    Template,
    contract_file,
    shared_template,
    world,
    write_evaluation_contract,
)


@pytest.fixture(autouse=True)
def _outside_agent_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    """A person's commands refuse inside an agent session (G05); the tests may be run from one."""
    for var, _ in ENV_REFUSALS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    return shared_template(tmp_path_factory)


@pytest.fixture
def w(template: Template, tmp_path: Path) -> ApprovalWorld:
    return world(template, tmp_path)


def _settings(w: ApprovalWorld, desk: PermitDesk, default: float = 24, maximum: float = 72) -> None:
    desk.set_settings(w.tokens["operator"], case=CASE, default_expiry_hours=default, max_expiry_hours=maximum)


def _reasons(exc: pytest.ExceptionInfo[Exception]) -> str:
    return " | ".join(getattr(exc.value, "reasons", ()))


def _audit_text(desk: PermitDesk) -> str:
    rows = desk.store.conn.execute("SELECT * FROM approval_audit ORDER BY seq").fetchall()
    return "\n".join(repr(tuple(r)) for r in rows)


def _cell(value: float | None) -> str:
    """How the page prints a number: verbatim (shortest repr), or `unknown` when undefined."""
    return "unknown" if value is None else repr(value)


def _copy_evaluator(dest: Path) -> Path:
    """An identical copy of the running evaluator source (the X19 pattern): changing the copy is
    "changing the live evaluator" without touching the repository."""
    src = package_root()
    for rel in REQUIRED_MEMBERS:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / rel, dest / rel)
    return dest


def test_permit_binds_digests_target_release_and_expiry(w: ApprovalWorld) -> None:
    c1, c2 = w.candidates[:2]
    operator = w.tokens["operator"]
    with w.desk() as desk:
        _settings(w, desk)
        r1 = w.report_of(c1)
        packet = desk.review(evaluation_report=r1)

        # the reviewer is shown the candidate, the evaluation, the Model Card and the rollback target
        assert packet.problems == () and packet.candidate == c1 and packet.verdict == "pass"
        assert packet.model_card is not None
        assert c1 in packet.model_card and "Verdict: **pass**" in packet.model_card
        assert f"(report `{r1}`)" in packet.model_card
        assert packet.rollback_target is None  # first release: nothing to restore
        assert packet.fallback and "503" in packet.fallback  # deployment contract's fallback is shown
        stored = load_report(w.paths, r1)
        assert packet.weak_slices == tuple(x.name for x in stored.slices if x.verdict != "pass")
        assert packet.report == stored and evidence_problems(w.paths, r1) == []
        assert desk.audit.has("review_presented", subject=packet.digest)

        res = desk.issue(operator, w.request(c1, r1, packet.digest, key="issue-c1-first"))
        p = res.record.permit
        assert res.created
        assert (p.candidate, p.evaluation_report, p.target, p.expected_current_release) == (
            c1,
            r1,
            TARGET,
            None,
        )
        assert p.approved_by == Approver(actor_id="operator", role=Role.model_operator)
        assert (p.issued_at, p.expires_at) == (T0, T0 + timedelta(hours=24))  # standing default
        assert res.record.digest == p.content_digest()
        # the permit is a lineage document that S05's release manifest can reference
        assert DocStore.for_paths(w.paths).get(res.record.digest, ReleasePermit) == p

        issued = desk.audit.entries(kind="permit_issued")
        assert len(issued) == 1
        e = issued[0]
        assert (e.permit_id, e.subject, e.actor_id, e.actor_role) == (
            p.permit_id,
            res.record.digest,
            "operator",
            "model_operator",
        )
        assert (e.detail["candidate"], e.detail["evaluation_report"], e.detail["review"]) == (
            c1,
            r1,
            packet.digest,
        )
        assert (
            e.detail["model_card"] == packet.model_card_digest
            and e.detail["expected_current_release"] is None
        )

        # the deploy-time check accepts exactly the bound values
        ok = check_permit(
            w.paths,
            p.permit_id,
            candidate=c1,
            target=TARGET,
            current_release=None,
            now=T0 + timedelta(hours=1),
            evaluation_report=r1,
        )
        assert ok.allowed and ok.reasons == () and ok.permit == p and ok.permit_digest == res.record.digest

        # a later permit is bound to the release that is current at its review
        w.releases.current[CASE] = "rel-anomaly-1"
        r2 = w.report_of(c2)
        p2_packet = desk.review(evaluation_report=r2)
        assert p2_packet.rollback_target == "rel-anomaly-1" and p2_packet.problems == ()
        with pytest.raises(PermitRefused) as info:  # it must name the current release it expects
            desk.issue(operator, w.request(c2, r2, p2_packet.digest, key="issue-c2-none"))
        assert "the current release is rel-anomaly-1, not the expected none" in _reasons(info)
        with pytest.raises(PermitRefused) as info:  # longer than the standing maximum
            desk.issue(
                operator,
                w.request(
                    c2, r2, p2_packet.digest, key="issue-c2-long", expected="rel-anomaly-1", expiry_hours=100
                ),
            )
        assert "exceeds the standing maximum 72h" in _reasons(info)
        unshown = desk.review(evaluation_report=r2, record=False)
        assert unshown.digest == p2_packet.digest
        p2 = desk.issue(
            operator,
            w.request(c2, r2, p2_packet.digest, key="issue-c2-ok", expected="rel-anomaly-1", expiry_hours=6),
        ).record.permit
        assert (p2.candidate, p2.evaluation_report, p2.expected_current_release) == (c2, r2, "rel-anomaly-1")
        assert p2.expires_at == T0 + timedelta(hours=6)

        # the evidence must be unchanged since it was presented: here the current release moved
        w.releases.current[CASE] = "rel-anomaly-2"
        with pytest.raises(PermitRefused) as info:
            desk.issue(
                operator,
                w.request(c2, r2, p2_packet.digest, key="issue-c2-stale", expected="rel-anomaly-2"),
            )
        assert "evidence changed since it was reviewed" in _reasons(info)
        # and it must have been presented at all
        fresh = desk.review(evaluation_report=r2, record=False)
        with pytest.raises(PermitRefused) as info:
            desk.issue(
                operator, w.request(c2, r2, fresh.digest, key="issue-c2-unseen", expected="rel-anomaly-2")
            )
        assert "never presented for review" in _reasons(info)
        assert [x.permit.permit_id for x in desk.permits()] == [p.permit_id, p2.permit_id]


def test_agent_cannot_approve_itself(w: ApprovalWorld) -> None:
    c = w.candidates[0]

    # one token per actor; the registry keeps only hashes and roles, readable by the owner only
    reg = registry_path(w.paths)
    assert stat.S_IMODE(reg.stat().st_mode) == 0o600
    text = reg.read_text()
    assert len(set(w.tokens.values())) == len(w.tokens)
    for token in w.tokens.values():
        assert token not in text
    hashes = load_token_hashes(w.paths)
    assert hashes["claude"] == (hash_token(w.tokens["claude"]), Role.agent)
    assert hashes["operator"] == (hash_token(w.tokens["operator"]), Role.model_operator)

    with pytest.raises(ValidationError, match="human role"):
        Approver(actor_id="claude", role=Role.agent)
    with pytest.raises(ValidationError, match="human role"):
        Approver(actor_id="svc", role=Role.service)

    with w.desk() as desk:
        _settings(w, desk)
        r = w.report_of(c)
        packet = desk.review(evaluation_report=r)
        req = w.request(c, r, packet.digest, key="issue-self-0001")

        # the agent's own token: refused by the Approver rule and by the policy
        with pytest.raises(Forbidden) as info:
            desk.issue(w.tokens["claude"], req)
        why = _reasons(info)
        assert "role agent may not approve: release permits need a human role" in why
        assert "policy deny: role agent may not approve_release" in why
        with pytest.raises(Forbidden) as info:
            desk.issue(w.tokens["svc"], req)
        assert "role service may not approve" in _reasons(info)
        # the agent cannot pass as an operator: no token, a name instead of a token, a variant
        for token in (None, "", "operator", w.tokens["claude"] + "x", w.tokens["operator"][:-1]):
            with pytest.raises(Unauthenticated):
                desk.issue(token, req)
        # nor through the policy with an operator role claim on its own token
        autonomy = load_document(contract_file(w.root, "autonomy"), expect=AutonomyContract)
        assert isinstance(autonomy, AutonomyContract)
        ctx = PolicyContext(policy=desk.policy, autonomy=autonomy, now=T0, token_hashes=hashes)
        evidence = {"candidate": c, "evaluation_report_pass": True}
        claim = ActorClaim("claude", Role.model_operator, w.tokens["claude"])
        d = decide(OperationRequest("approve_release", claim, case=CASE, evidence=evidence), ctx)
        assert d.outcome == "deny" and "registered as agent" in d.reasons[0]
        claim = ActorClaim("operator", Role.model_operator, w.tokens["claude"])
        d = decide(OperationRequest("approve_release", claim, case=CASE, evidence=evidence), ctx)
        assert d.outcome == "deny" and "token mismatch" in d.reasons[0]

        # the agent can neither answer the standing settings nor revoke a permit
        with pytest.raises(Forbidden):
            desk.set_settings(w.tokens["claude"], case=CASE, default_expiry_hours=100, max_expiry_hours=168)
        assert desk.permits() == []
        refused = {(e.actor_id, e.actor_role) for e in desk.audit.entries(kind="issue_refused")}
        assert {("claude", "agent"), ("svc", "service"), (None, None)} <= refused

        # the human operator approves the same request
        res = desk.issue(w.tokens["operator"], req)
        assert res.created and res.record.permit.approved_by.role == Role.model_operator
        pid = res.record.permit.permit_id
        with pytest.raises(Forbidden) as info:
            desk.revoke(w.tokens["claude"], pid, reason="the agent wants to undo the human decision")
        assert "role agent may not revoke_permit" in _reasons(info)
        assert desk.get(pid).revocation is None

        # no token (nor its hash) is ever written to the audit
        audit = _audit_text(desk)
        for token in w.tokens.values():
            assert token not in audit and hash_token(token) not in audit


def test_permit_requires_passing_evaluation_and_no_blocking_unknowns(w: ApprovalWorld) -> None:
    c1, c2 = w.candidates[:2]
    r1, r2 = w.report_of(c1), w.report_of(c2)
    operator = w.tokens["operator"]
    evaluation = contract_file(w.root, "evaluation")
    fixture_contract = evaluation.read_bytes()
    with w.desk() as desk:
        _settings(w, desk)

        def refused(report: str, *, candidate: str = c1, key: str) -> str:
            packet = desk.review(evaluation_report=report, candidate=candidate, target=TARGET)
            with pytest.raises(PermitRefused) as info:
                desk.issue(operator, w.request(candidate, report, packet.digest, key=key))
            return _reasons(info)

        # a passing (and current) report of another candidate does not approve this one
        assert evidence_problems(w.paths, r2) == []
        assert "evaluates another candidate" in refused(r2, key="issue-other")
        # a report that is not in the store, or whose file changed after it was saved
        why = refused(digest_json({"no": "report"}), key="issue-missing")
        assert "cannot be loaded" in why and "report_unavailable" in why
        f = w.report_file(r1)
        original = f.read_bytes()
        f.write_bytes(original.replace(b'"verdict":"pass"', b'"verdict":"fail"', 1))
        assert "does not match its content" in refused(r1, key="issue-altered-report")
        f.write_bytes(original)
        # a candidate whose bundle no longer verifies
        flip = flip_byte(w.bundle_file(c1))
        why = refused(r1, key="issue-flipped")
        assert "candidate failed verification" in why and "candidate_changed" in why
        flip.restore()

        # fail and inconclusive verdicts of the intake (new contract versions in this copy)
        ap = next(m for m in load_report(w.paths, r1).metrics if m.name == "average_precision")
        assert ap.ci_high is not None
        write_evaluation_contract(w.root, version=4, absolute_floor=round((ap.ci_high + 1.0) / 2, 4))
        failed = run_acceptance(w.paths, c1, request_id="req-g03-s3-fail")
        assert failed.report.verdict == "fail" and evidence_problems(w.paths, failed.report_digest) == []
        why = refused(failed.report_digest, key="issue-fail")
        assert "evaluation verdict is fail, not pass" in why
        assert "policy deny: evaluation report is not a pass" in why
        # the earlier pass was judged under the previous contract version
        why = refused(r1, key="issue-old-contract")
        assert "the evaluation contract changed after the evaluation" in why and "contract_changed" in why
        write_evaluation_contract(
            w.root, version=5, absolute_floor=0.001, min_samples={"positives": 500, "negatives": 500}
        )
        held = run_acceptance(w.paths, c1, request_id="req-g03-s3-inconclusive")
        assert held.report.verdict == "inconclusive"
        assert "evaluation verdict is inconclusive, not pass" in refused(held.report_digest, key="issue-held")

        # the contract the pass was judged under is current again: the same report is approved
        evaluation.write_bytes(fixture_contract)
        assert evidence_problems(w.paths, r1) == []
        packet = desk.review(evaluation_report=r1)
        assert packet.problems == ()
        assert desk.issue(operator, w.request(c1, r1, packet.digest, key="issue-intact")).created

        # the anomaly business contract as it is in the repository: the loss assumption is unknown
        shutil.copyfile(w.root.parent / "business.undecided.yaml", contract_file(w.root, "business"))
        b, rb = w.template.blocked, w.template.blocked_report
        packet = desk.review(evaluation_report=rb)
        assert packet.verdict == "pass" and evidence_problems(w.paths, rb) == []
        assert packet.blocking_unknowns == ("business.loss_assumptions[0].value",)
        assert packet.problems == ("blocked by unknown contract values: business.loss_assumptions[0].value",)
        with pytest.raises(PermitRefused) as info:
            desk.issue(operator, w.request(b, rb, packet.digest, key="issue-unknown"))
        why = _reasons(info)
        assert "blocked by unknown contract values: business.loss_assumptions[0].value" in why
        assert "policy inconclusive: blocked by unknown contract values: $.loss_assumptions[0].value" in why

        assert [x.permit.candidate for x in desk.permits()] == [c1]
        entries = desk.audit.entries(kind="issue_refused")
        assert len(entries) == 8 and {e.detail["status"] for e in entries} == {422}
        assert {e.detail["candidate"] for e in entries} == {c1, b} and all(
            e.detail["reasons"] for e in entries
        )
        assert entries[-1].detail["evaluation_report"] == rb


def test_permit_resend_returns_existing_result(w: ApprovalWorld) -> None:
    c = w.candidates[0]
    operator = w.tokens["operator"]
    with w.desk() as desk:
        _settings(w, desk)
        r = w.report_of(c)
        packet = desk.review(evaluation_report=r)
        req = w.request(c, r, packet.digest, key="issue-resend-1")
        first = desk.issue(operator, req)
        again = desk.issue(operator, req)
        assert first.created and not again.created and again.record == first.record

        # a later resend, also after the standing default changed, returns the original permit
        w.clock.advance(hours=2)
        desk.set_settings(operator, case=CASE, default_expiry_hours=6, max_expiry_hours=72)
        later = desk.issue(operator, req)
        assert later.record == first.record and later.record.permit.expires_at == T0 + timedelta(hours=24)
        with w.desk() as other:  # another process
            assert other.issue(operator, req).record == first.record

        # the same key with other content (or by another actor) is refused; nothing new is stored
        for conflicting, token in (
            (req.model_copy(update={"expiry_hours": 6.0}), operator),
            (req.model_copy(update={"expected_current_release": "rel-anomaly-1"}), operator),
            (req, w.tokens["owner"]),
        ):
            with pytest.raises(IdempotencyConflict):
                desk.issue(token, conflicting)
        assert [x.permit.permit_id for x in desk.permits()] == [first.record.permit.permit_id]
        assert len(desk.audit.entries(kind="permit_issued")) == 1
        assert len(desk.audit.entries(kind="issue_replayed")) == 3
        conflicts = [e for e in desk.audit.entries(kind="issue_refused") if e.detail["status"] == 409]
        assert len(conflicts) == 3 and {e.permit_id for e in conflicts} == {first.record.permit.permit_id}

        # concurrent resends of a new request (separate connections) create exactly one permit
        packet = desk.review(evaluation_report=r)
        req2 = w.request(c, r, packet.digest, key="issue-resend-2")
        results: list[object] = []

        def send() -> None:
            with w.desk() as d:
                results.append(d.issue(operator, req2))

        threads = [threading.Thread(target=send) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        ids = {res.record.permit.permit_id for res in results}  # type: ignore[attr-defined]
        assert len(results) == 4 and len(ids) == 1
        assert sum(res.created for res in results) == 1  # type: ignore[attr-defined]
        assert len(desk.permits()) == 2

        # over HTTP: 201 for the first send, 200 with the same permit for the resend
        req3 = w.request(c, r, packet.digest, key="issue-resend-http")
        with TestClient(create_app(desk), base_url="http://127.0.0.1") as client:
            headers = {"Authorization": f"Bearer {operator}"}
            one = client.post("/permits", json=req3.model_dump(mode="json"), headers=headers)
            two = client.post("/permits", json=req3.model_dump(mode="json"), headers=headers)
        assert (one.status_code, two.status_code) == (201, 200)
        assert one.json()["permit"] == two.json()["permit"] and two.json()["created"] is False


def test_standing_settings_are_not_asked_again(w: ApprovalWorld) -> None:
    c1, c2 = w.candidates[:2]
    operator = w.tokens["operator"]
    autonomy = load_document(contract_file(w.root, "autonomy"), expect=AutonomyContract)
    with w.desk() as desk:
        assert desk.needs_settings(CASE) and desk.settings(CASE) is None
        r1 = w.report_of(c1)
        packet = desk.review(evaluation_report=r1)
        with pytest.raises(SettingsRequired):  # asked once, before the first permit of the case
            desk.issue(operator, w.request(c1, r1, packet.digest, key="issue-settings-1"))

        # only the owner of the autonomy contract's release-permits decision answers it
        for token in (w.tokens["claude"], w.tokens["svc"], w.tokens["owner"]):
            with pytest.raises(Forbidden):
                desk.set_settings(token, case=CASE, default_expiry_hours=12, max_expiry_hours=48)
        with pytest.raises(Unauthenticated):
            desk.set_settings(None, case=CASE, default_expiry_hours=12, max_expiry_hours=48)
        for default, maximum in ((50, 48), (12, MAX_EXPIRY_HOURS + 1)):
            with pytest.raises(InvalidRequest):
                desk.set_settings(operator, case=CASE, default_expiry_hours=default, max_expiry_hours=maximum)

        first = desk.set_settings(operator, case=CASE, default_expiry_hours=12, max_expiry_hours=48)
        s = first.settings
        assert first.changed and first.version == 1
        assert s.decided_by == Approver(actor_id="operator", role=Role.model_operator)
        assert s.autonomy_contract == autonomy.content_digest() and s.allowed_environments == ["local"]
        assert not desk.needs_settings(CASE)
        p1 = desk.issue(operator, w.request(c1, r1, packet.digest, key="issue-settings-1")).record.permit
        assert p1.expires_at - p1.issued_at == timedelta(hours=12)
        same = desk.set_settings(operator, case=CASE, default_expiry_hours=12, max_expiry_hours=48)
        assert not same.changed and same.version == 1 and same.settings == s

    with w.desk() as desk:  # a new process: the settings are kept, nothing is asked again
        assert not desk.needs_settings(CASE) and desk.settings(CASE) == s
        w.clock.advance(hours=1)
        r2 = w.report_of(c2)
        packet = desk.review(evaluation_report=r2)
        p2 = desk.issue(operator, w.request(c2, r2, packet.digest, key="issue-settings-2")).record.permit
        assert p2.expires_at - p2.issued_at == timedelta(hours=12)

        # a change is an audited operator action that adds a version
        changed = desk.set_settings(operator, case=CASE, default_expiry_hours=6, max_expiry_hours=48)
        assert changed.changed and changed.version == 2 and desk.settings(CASE) == changed.settings
        log = desk.audit.entries(kind="settings_changed")
        assert [e.detail["version"] for e in log] == [1, 2]
        assert (
            log[1].detail["previous"] == s.content_digest()
            and log[1].subject == changed.settings.content_digest()
        )
        assert {(e.actor_id, e.actor_role) for e in log} == {("operator", "model_operator")}
        refusals = desk.audit.entries(kind="settings_refused")
        assert {e.actor_role for e in refusals} == {
            "agent",
            "service",
            "business_owner",
            "model_operator",
            None,
        }
        with pytest.raises(sqlite3.IntegrityError, match="versioned"):
            desk.store.conn.execute("UPDATE approval_settings SET settings_json='{}' WHERE version=1")
        assert desk.verify() == []


def test_audit_trail_is_append_only_and_tamper_evident(w: ApprovalWorld) -> None:
    c = w.candidates[0]
    with w.desk() as desk:
        _settings(w, desk)
        rec = w.approve(desk, c, key="issue-audit-1")
        pid = rec.permit.permit_id
        assert desk.check(pid, candidate=c, target=TARGET, current_release=None, now=T0).allowed
        desk.revoke(w.tokens["operator"], pid, reason="audit test")
        kinds = [e.kind for e in desk.audit.entries()]
        assert kinds == [
            "settings_changed",
            "review_presented",
            "permit_issued",
            "deploy_check",
            "permit_revoked",
        ]
        assert desk.verify() == []
        conn = desk.store.conn

        # append-only and immutable for ordinary writes
        for stmt in (
            "UPDATE approval_audit SET outcome='allow' WHERE kind='permit_revoked'",
            "DELETE FROM approval_audit WHERE seq=1",
            "UPDATE release_permits SET expires_at='2099-01-01T00:00:00.000000Z'",
            "DELETE FROM release_permits",
            "DELETE FROM permit_revocations",
        ):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(stmt)

        # tampering that bypasses the triggers is detected
        for trig in ("approval_audit_no_update", "approval_audit_no_delete"):
            conn.execute(f"DROP TRIGGER {trig}")
        issued = desk.audit.entries(kind="permit_issued")[0]
        row = dict(conn.execute("SELECT * FROM approval_audit WHERE seq=?", (issued.seq,)).fetchone())
        forged = row["detail_json"].replace(c, digest_json({"another": "candidate"}))
        conn.execute("UPDATE approval_audit SET detail_json=? WHERE seq=?", (forged, issued.seq))
        assert f"seq {issued.seq}: entry content does not match its hash" in desk.verify()
        swapped = desk.check(pid, candidate=c, target=TARGET, current_release=None, now=T0)
        assert "the issue record in the approval audit does not match this permit" in swapped.reasons
        conn.execute("UPDATE approval_audit SET detail_json=? WHERE seq=?", (row["detail_json"], issued.seq))

        # removing an entry in the middle breaks the chain at the next entry
        middle = desk.audit.entries(kind="review_presented")[0]
        saved = dict(conn.execute("SELECT * FROM approval_audit WHERE seq=?", (middle.seq,)).fetchone())
        conn.execute("DELETE FROM approval_audit WHERE seq=?", (middle.seq,))
        assert any(p.startswith(f"seq {middle.seq + 1}: chain link broken") for p in desk.verify())
        cols = ", ".join(saved)
        conn.execute(
            f"INSERT INTO approval_audit({cols}) VALUES ({', '.join('?' * len(saved))})", list(saved.values())
        )

        assert desk.verify() == []
        # truncating the tail to hide the revocation leaves an intact prefix, but the revocation row
        # names its audit entry, so the truncation is found (and the permit stays revoked)
        revoked = desk.audit.entries(kind="permit_revoked")[0]
        conn.execute("DELETE FROM approval_audit WHERE seq>=?", (revoked.seq,))
        assert desk.verify() == [f"permit_revoked {pid}: the row has no matching audit entry"]
        assert desk.store.is_revoked(pid)

        # a forged entry appended without the chain is detected
        conn.execute(
            "INSERT INTO approval_audit(ts, kind, outcome, actor_id, actor_role, case_id, permit_id, subject,"
            " detail_json, prev_hash, hash) VALUES ('2026-11-16T09:00:00.000000Z', 'permit_revoked', 'allow',"
            " 'operator', 'model_operator', 'anomaly_demo', ?, NULL, '{}', ?, ?)",
            (pid, "0" * 64, "f" * 64),
        )
        problems = desk.verify()
        assert any("chain link broken" in p for p in problems)
        assert any("entry content does not match its hash" in p for p in problems)

        audit = _audit_text(desk)
        for token in w.tokens.values():
            assert token not in audit


def test_review_page_shows_evidence_and_requires_operator_token(w: ApprovalWorld) -> None:
    c = w.candidates[0]
    r = w.report_of(c)
    stored = load_report(w.paths, r)
    model_id = load_candidate(w.paths, c).model_id
    acceptance = w.paths.operator / "acceptance" / CASE / "acceptance.parquet"
    product_ids = set(pd.read_parquet(acceptance, columns=["Product ID"])["Product ID"].astype(str))
    seen: list[str] = []

    def ok(resp_text: str) -> None:
        seen.append(resp_text)

    with w.desk() as desk, TestClient(create_app(desk), base_url="http://127.0.0.1") as client:
        page = client.get("/review", params={"report": r})
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert "default-src 'none'" in page.headers["content-security-policy"]
        assert page.headers["cache-control"] == "no-store"
        body = page.text
        ok(body)
        packet = desk.review(evaluation_report=r, record=False)
        weak = ", ".join(x.name for x in stored.slices if x.verdict != "pass") or "none found by the slices"
        for shown in (
            c,  # candidate
            r,  # evaluation report
            '<strong class="ok">pass</strong>',  # verdict
            *(  # every metric with its interval and count, copied verbatim from the stored report
                f"<code>{m.name}</code></td><td>{_cell(m.value)}</td><td>{_cell(m.ci_low)}</td>"
                f"<td>{_cell(m.ci_high)}</td><td>{m.n}</td>"
                for m in stored.metrics
            ),
            *(f"<code>{x.name}</code></td><td>{x.verdict}</td>" for x in stored.slices),
            f"Known weaknesses: {weak}",
            "None: this would be the first release",  # rollback target
            html.escape(packet.fallback or ""),
            f"# Model Card: anomaly_demo / `{model_id}`",  # the Model Card itself
            f"Review digest: <code>{packet.digest}</code>",
        ):
            assert shown in body, shown
        assert desk.audit.has("review_presented", subject=packet.digest)
        assert product_ids and not any(x in body for x in product_ids)  # aggregates only, no rows
        assert 'type="password" name="token" autocomplete="off">' in body
        index = client.get("/")
        assert index.status_code == 200 and f"/review?report={r.replace(':', '%3A')}" in index.text

        # standing settings: operator token required
        settings = {"default_expiry_hours": 24, "max_expiry_hours": 72}
        assert client.post(f"/settings/{CASE}", json=settings).status_code == 401
        agent = client.post(
            f"/settings/{CASE}", json=settings, headers={"Authorization": f"Bearer {w.tokens['claude']}"}
        )
        assert agent.status_code == 403
        form_settings = client.post(f"/settings/{CASE}", data={**settings, "token": w.tokens["operator"]})
        assert form_settings.status_code == 201 and form_settings.json()["version"] == 1
        ok(form_settings.text)

        req = w.request(c, r, packet.digest, key="issue-http-json").model_dump(mode="json")
        no_token = client.post("/permits", json=req)
        assert no_token.status_code == 401 and no_token.headers["www-authenticate"] == "Bearer"
        wrong = client.post(
            "/permits", json=req, headers={"Authorization": "Bearer fct_not-a-real-token-value"}
        )
        assert wrong.status_code == 401 and "fct_not-a-real-token-value" not in wrong.text
        for actor in ("claude", "svc"):
            resp = client.post("/permits", json=req, headers={"Authorization": f"Bearer {w.tokens[actor]}"})
            assert resp.status_code == 403, actor
            ok(resp.text)
        assert desk.permits() == []
        issued = client.post(
            "/permits", json=req, headers={"Authorization": f"Bearer {w.tokens['operator']}"}
        )
        assert issued.status_code == 201
        ok(issued.text)
        pid = issued.json()["permit"]["permit_id"]
        assert (
            issued.json()["permit"]["candidate"] == c
            and issued.json()["permit"]["approved_by"]["role"] == "model_operator"
        )

        # the page's own form, as a browser submits it, with the token typed in
        page = client.get("/review", params={"report": r}).text
        hidden = dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)">', page))
        form = {k: html.unescape(v) for k, v in hidden.items()} | {
            "expiry_hours": "",
            "token": w.tokens["operator"],
        }
        assert client.post("/permits", data={**form, "token": w.tokens["claude"]}).status_code == 403
        via_form = client.post("/permits", data=form)
        assert via_form.status_code == 201 and via_form.json()["permit"]["expected_current_release"] is None
        ok(via_form.text)

        # revoke: operator token required
        assert client.post(f"/permits/{pid}/revoke", json={"reason": "x"}).status_code == 401
        agent_revoke = client.post(
            f"/permits/{pid}/revoke",
            json={"reason": "undo"},
            headers={"Authorization": f"Bearer {w.tokens['claude']}"},
        )
        assert agent_revoke.status_code == 403
        revoked = client.post(
            f"/permits/{pid}/revoke", data={"reason": "operator decision", "token": w.tokens["operator"]}
        )
        assert revoked.status_code == 201 and revoked.json()["revocation"]["revoked_role"] == "model_operator"
        status = client.get(f"/permits/{pid}")
        assert status.status_code == 200 and status.json()["revoked"]["reason"] == "operator decision"
        ok(status.text)
        assert client.get("/permits/permit-unknown").status_code == 404

        # browser misuse is refused before any operation
        evil = client.post(
            "/permits",
            json=req,
            headers={"Authorization": f"Bearer {w.tokens['operator']}", "Origin": "http://evil.example"},
        )
        assert evil.status_code == 403 and evil.json()["error"] == "cross_origin"
        cross = client.post("/permits", data=form, headers={"Sec-Fetch-Site": "cross-site"})
        assert cross.status_code == 403
        assert (
            client.get("/review", params={"report": r}, headers={"Host": "evil.example"}).status_code == 400
        )
        plain = client.post(
            "/permits",
            content=b"x",
            headers={"Content-Type": "text/plain", "Authorization": f"Bearer {w.tokens['operator']}"},
        )
        assert plain.status_code == 415
        assert client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404

        # no response ever contains a token
        seen += [index.text, no_token.text, wrong.text, agent.text, agent_revoke.text, evil.text, page]
        for text in seen:
            for token in w.tokens.values():
                assert token not in text

    with pytest.raises(ValueError, match=r"127\.0\.0\.1 only"):
        serve(desk, port=8299, host="0.0.0.0")


DEPLOY_CHECK = (
    "import json, sys\n"
    "from datetime import datetime\n"
    "from pathlib import Path\n"
    "import mlops_factory\n"
    "from mlops_factory.approval.permits import check_permit\n"
    "from mlops_factory.contracts.manifests import ReleaseTarget\n"
    "from mlops_factory.paths import FactoryPaths\n"
    "res = check_permit(FactoryPaths(Path(sys.argv[1])), sys.argv[2], candidate=sys.argv[3],\n"
    "                   target=ReleaseTarget(case='anomaly_demo'), current_release=None,\n"
    "                   now=datetime.fromisoformat(sys.argv[4]))\n"
    "print(json.dumps({'package': mlops_factory.__file__, 'allowed': res.allowed, 'reasons': res.reasons}))\n"
)
EVIDENCE_PREFIX = "acceptance evidence is not current: "


def _codes(reasons: list[str]) -> set[str]:
    """G02 reason codes of the evidence reasons."""
    return {
        r.removeprefix(EVIDENCE_PREFIX).split(":", 1)[0] for r in reasons if r.startswith(EVIDENCE_PREFIX)
    }


def _project_env(w: ApprovalWorld, actor: str | None = None) -> dict[str, str]:
    """The project's own copy of the package first on PYTHONPATH (the X19 approach)."""
    env = {k: v for k, v in os.environ.items() if k != "FACTORY_OPERATOR_TOKEN"}
    env |= {"PYTHONPATH": str(w.root / "src"), "FACTORY_PROJECT_ROOT": str(w.root)}
    if actor is not None:
        env["FACTORY_OPERATOR_TOKEN"] = w.tokens[actor]
    return env


def _run(w: ApprovalWorld, argv: list[str], actor: str | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        argv, cwd=w.root, env=_project_env(w, actor), capture_output=True, text=True, timeout=600
    )
    for token in w.tokens.values():
        assert token not in proc.stdout and token not in proc.stderr
    return proc


def _factory(w: ApprovalWorld, *args: str, actor: str | None = None) -> tuple[int, str, str]:
    proc = _run(w, [sys.executable, "-m", "mlops_factory.cli.main", *args], actor)
    return proc.returncode, proc.stdout, proc.stderr


def _last_json(text: str) -> dict[str, Any]:
    """The last JSON line of a stream that may also carry library log lines."""
    line = next(x for x in reversed(text.splitlines()) if x.startswith("{"))
    out: dict[str, Any] = json.loads(line)
    return out


def _deploy_check(w: ApprovalWorld, permit_id: str, candidate: str) -> dict[str, Any]:
    """`check_permit` as the release controller runs it: in the project's own code."""
    now = (T0 + timedelta(hours=1)).isoformat()  # within the permit's window (the desk's clock)
    proc = _run(w, [sys.executable, "-c", DEPLOY_CHECK, str(w.root), permit_id, candidate, now])
    assert proc.returncode == 0, proc.stderr[-1500:]
    out = _last_json(proc.stdout)
    assert Path(out["package"]).resolve() == (w.root / "src" / "mlops_factory" / "__init__.py").resolve()
    return out


@pytest.mark.timeout(900)  # five subprocesses run the project's copy of the package
def test_permit_refuses_unadmitted_or_stale_evaluation_evidence(w: ApprovalWorld, tmp_path: Path) -> None:
    """Regression (G02 integration): a stored report file is not evidence by itself, nor is a report
    produced with a test hook, and evidence made stale by an evaluator change refuses both a new
    permit and the deploy of a valid one, through the code that actually runs."""
    c0, c1 = w.candidates[:2]
    r0, r1 = w.report_of(c0), w.report_of(c1)
    spare, hooked = w.template.spares
    operator = w.tokens["operator"]
    # the permit API has no evaluator-source hook at all
    for fn in (check_permit, PermitDesk.__init__, PermitStore.__init__, PermitStore.open, build_review):
        assert "evaluator_root" not in inspect.signature(fn).parameters, fn
    with w.desk() as desk:
        _settings(w, desk)

        # (a) a passing report written with save_report that never went through the intake
        forged = w.save_forged(c0)
        assert load_report(w.paths, forged).verdict == "pass"  # the file alone looks valid
        packet = desk.review(evaluation_report=forged)
        assert "not_from_intake" in _codes(list(packet.problems))
        with pytest.raises(PermitRefused) as info:
            desk.issue(operator, w.request(c0, forged, packet.digest, key="issue-forged-report"))
        assert "not_from_intake" in _reasons(info)
        (e,) = desk.audit.entries(kind="issue_refused")
        assert e.detail["evaluation_report"] == forged and "not_from_intake" in _codes(e.detail["reasons"])

        # (a') a report the intake produced with a test hook (an identical copy of the evaluator)
        hook = run_acceptance(
            w.paths, hooked, request_id="req-g03-hook", evaluator_root=_copy_evaluator(tmp_path / "copy")
        )
        packet = desk.review(evaluation_report=hook.report_digest)
        with pytest.raises(PermitRefused) as info:
            desk.issue(operator, w.request(hooked, hook.report_digest, packet.digest, key="issue-hooked"))
        assert "non_default_evaluator" in _reasons(info)
        # the intake's report of the candidate is current evidence and is approved
        permit = w.approve(desk, c0, key="issue-intake-report").permit
        assert permit.evaluation_report == r0
        pid = permit.permit_id

    # (b) the project runs its own copy of the package (identical so far): its deploy check passes
    shutil.copytree(
        package_root(),
        w.root / "src" / "mlops_factory",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    current = _deploy_check(w, pid, c0)
    assert current["allowed"] is True, current["reasons"]

    # the evaluator changes during a trial of the same request: a relaxed rule in the code that runs
    gate = w.root / "src" / "mlops_factory" / "evaluation" / "gate.py"
    original = gate.read_text()
    edited = original.replace("if rel.low >= 0:", "if True:")
    assert edited != original
    gate.write_text(edited)
    try:
        # an acceptance is a person's command (G05): without a token it is refused before the evaluation
        code, out, err = _factory(w, "acceptance", "--candidate", spare, "--request-id", w.requests[0])
        assert (code, out) == (64, "") and "FACTORY_OPERATOR_TOKEN" in err
        code, out, _ = _factory(
            w, "acceptance", "--candidate", spare, "--request-id", w.requests[0], actor="operator"
        )
        assert (code, json.loads(out).get("reason_codes")) == (1, ["evaluator_changed"])
        # the permit itself is still valid, but its evidence is stale: the deploy is refused
        stale = _deploy_check(w, pid, c0)
        assert stale["allowed"] is False
        assert all(r.startswith(EVIDENCE_PREFIX) for r in stale["reasons"]), stale["reasons"]
        assert {"evaluator_changed", "request_tainted"} <= _codes(stale["reasons"])
        # and no other candidate is approved on evidence of the evaluator that was replaced: the
        # operator confirms the review (shown here by the test process: the same evidence and digest)
        # and `factory permit issue`, running the project's code, refuses
        with w.desk() as desk:
            review = desk.review(evaluation_report=r1).digest
        code, _, err = _factory(w, "permit", "issue", "--report", r1, "--review", review, actor="operator")
        refusal = _last_json(err)
        assert code == 1 and refusal["error"] == "permit_refused"
        assert "evaluator_changed" in _codes(refusal["reasons"])
    finally:
        gate.write_text(original)
    # restoring the evaluator does not revive the tainted request's evidence
    after = _deploy_check(w, pid, c0)
    assert after["allowed"] is False
    assert "request_tainted" in _codes(after["reasons"]) and "evaluator_changed" not in _codes(
        after["reasons"]
    )

    # every decision is in the approval audit with the evidence reasons; the evidence is kept
    with w.desk() as desk:
        checks = desk.audit.entries(kind="deploy_check")
        assert [x.outcome for x in checks] == ["allow", "deny", "deny"]
        assert {"evaluator_changed", "request_tainted"} <= _codes(checks[1].detail["reasons"])
        last = desk.audit.entries(kind="issue_refused")[-1]
        assert last.detail["evaluation_report"] == r1 and "evaluator_changed" in _codes(
            last.detail["reasons"]
        )
        assert [x.permit.permit_id for x in desk.permits()] == [pid]
    assert w.report_file(r0).is_file()


def test_permit_cli_never_prints_tokens(w: ApprovalWorld) -> None:
    c = w.candidates[0]
    r = w.report_of(c)
    runner = CliRunner()
    base_env = {"FACTORY_PROJECT_ROOT": str(w.root)}

    def run(*args: str, actor: str | None = "operator") -> tuple[int, str, str]:
        env = dict(base_env)
        if actor is not None:
            env["FACTORY_OPERATOR_TOKEN"] = w.tokens[actor]
        res = runner.invoke(factory_cli, ["permit", *args], env=env)
        out, err = res.stdout, res.stderr
        for token in w.tokens.values():
            assert token not in out and token not in err, args
            assert hash_token(token) not in out and hash_token(token) not in err, args
        return res.exit_code, out, err

    assert run("settings", "--case", CASE)[0] == 1  # not set yet
    code, out, _ = run("settings", "--case", CASE, "--default-expiry-hours", "24", "--max-expiry-hours", "72")
    assert code == 0 and json.loads(out)["version"] == 1
    code, out, _ = run("show", "--report", r)
    review = json.loads(out)
    assert code == 0 and review["candidate"] == c and review["problems"] == []
    code, out, err = run("issue", "--report", r, "--review", review["review"], actor="claude")
    assert code == 1 and json.loads(err)["error"] == "forbidden"
    code, out, _ = run("issue", "--report", r, "--review", review["review"])
    issued = json.loads(out)
    assert code == 0 and issued["created"] is True and issued["permit"]["candidate"] == c
    code, out, _ = run("issue", "--report", r, "--review", review["review"])  # resend
    assert code == 0 and json.loads(out)["created"] is False
    pid = issued["permit"]["permit_id"]
    code, out, _ = run("get", pid, actor=None)
    assert code == 0 and json.loads(out)["revoked"] is None
    code, out, err = run("revoke", pid, "--reason", "cli test", actor="svc")
    assert code == 1 and json.loads(err)["error"] == "forbidden"
    code, out, _ = run("revoke", pid, "--reason", "cli test")
    assert code == 0 and json.loads(out)["revocation"]["revoked_role"] == "model_operator"
    code, out, _ = run("verify", actor=None)
    assert (code, out.strip()) == (0, "approval audit ok")
    # a token is shown only by actor-add, and only in an interactive terminal (not here), with or
    # without an operator token in the environment
    for actor in (None, "operator"):
        code, out, err = run("actor-add", "--actor-id", "someone", "--role", "model_operator", actor=actor)
        assert code == 64 and "interactive terminal" in err
    assert load_token_hashes(w.paths).keys() == w.tokens.keys()
