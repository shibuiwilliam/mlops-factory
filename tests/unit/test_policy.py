"""C02: case contracts load, and the decision function denies or holds what it must."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.base import Operation, Role, blocked_operations
from mlops_factory.contracts.contracts import AutonomyContract, DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.policy.decide import (
    ActorClaim,
    OperationRequest,
    PolicyContext,
    decide,
    hash_token,
    load_case_contracts,
    load_policy,
    parse_permit,
)
from mlops_factory.testing import examples as ex

ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 11, 20, tzinfo=UTC)
TOKENS = {
    "claude": (hash_token("agent-token"), Role.agent),
    "operator": (hash_token("operator-token"), Role.model_operator),
    "svc": (hash_token("service-token"), Role.service),
}
AGENT = ActorClaim("claude", Role.agent, "agent-token")
OPERATOR = ActorClaim("operator", Role.model_operator, "operator-token")
SERVICE = ActorClaim("svc", Role.service, "service-token")


@pytest.fixture(scope="module")
def anomaly() -> dict[str, object]:
    return load_case_contracts(ROOT, "anomaly_demo")  # type: ignore[return-value]


def _ctx(case_docs: dict[str, object], **kw: object) -> PolicyContext:
    auto = case_docs["autonomy"]
    assert isinstance(auto, AutonomyContract)
    base: dict[str, object] = dict(policy=load_policy(ROOT), autonomy=auto, now=NOW, token_hashes=TOKENS)
    base.update(kw)
    return PolicyContext(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize("case", CASES)
def test_every_case_has_six_valid_contracts(case: str) -> None:
    docs = load_case_contracts(ROOT, case)
    data = docs["data"]
    assert isinstance(data, DataContract)
    assert data.label.unarrived_is_negative is False
    # evaluation thresholds stay pending until the evaluation_owner decides them, and block only
    # evaluation/approval; anomaly's were decided in contract v2 (2026-11-15, ADR-0026)
    expected = set() if case == "anomaly_demo" else {Operation.evaluate, Operation.approve_release}
    assert set(blocked_operations(docs["evaluation"])) == expected


def test_forbidden_columns_cover_known_leaks() -> None:
    forb = {c: set(load_case_contracts(ROOT, c)["data"].forbidden_features) for c in CASES}  # type: ignore[attr-defined]
    assert {"TWF", "HDF", "PWF", "OSF", "RNF", "Product ID", "Machine failure"} <= forb["anomaly_demo"]
    assert {"casual", "registered", "cnt"} <= forb["forecast_demo"]
    assert {"fraud_scenario", "label_available_at", "is_fraud"} <= forb["fraud_demo"]


def test_agent_allowed_within_grant(anomaly: dict[str, object]) -> None:
    req = OperationRequest("edit_source", AGENT, case="anomaly_demo", paths=["src/mlops_factory/x.py"])
    assert decide(req, _ctx(anomaly)).allowed


@pytest.mark.parametrize(
    ("actor", "why"),
    [
        (ActorClaim("claude", Role.agent, None), "missing token"),
        (ActorClaim("claude", Role.agent, "wrong"), "token mismatch"),
        (ActorClaim("claude", Role.model_operator, "agent-token"), "registered as agent"),
        (ActorClaim("nobody", Role.agent, "x"), "unknown actor"),
    ],
)
def test_authentication_failures_deny(anomaly: dict[str, object], actor: ActorClaim, why: str) -> None:
    d = decide(
        OperationRequest("inspect", actor, case="anomaly_demo", evidence={"snapshot_ref": "s"}), _ctx(anomaly)
    )
    assert d.outcome == "deny" and why in d.reasons[0]


def test_expired_grant_denies(anomaly: dict[str, object]) -> None:
    later = NOW + timedelta(days=365)
    d = decide(OperationRequest("submit_trial", AGENT, case="anomaly_demo"), _ctx(anomaly, now=later))
    assert d.outcome == "deny" and "expired" in d.reasons[0]


def test_agent_cannot_self_approve_or_deploy(anomaly: dict[str, object]) -> None:
    ctx = _ctx(anomaly)
    for op in ("approve_release", "deploy", "change_contract", "change_budget", "review"):
        assert decide(OperationRequest(op, AGENT, case="anomaly_demo"), ctx).outcome == "deny", op


@pytest.mark.parametrize(
    ("paths", "fragment"),
    [
        (["../other/x"], "outside project"),
        (["/etc/passwd"], "outside project"),
        (["contracts/cases/anomaly_demo/evaluation.yaml"], "protected path"),
        (["src/mlops_factory/evaluation/metrics.py"], "protected path"),
        ([".env"], "secret"),
        ([".factory/operator/labels.parquet"], "acceptance data"),
        (["random/elsewhere.txt"], "not in granted scope"),
    ],
)
def test_path_scope(anomaly: dict[str, object], paths: list[str], fragment: str) -> None:
    d = decide(OperationRequest("edit_source", AGENT, case="anomaly_demo", paths=paths), _ctx(anomaly))
    assert d.outcome == "deny" and fragment in d.reasons[0], d


def test_domain_allowlist(anomaly: dict[str, object]) -> None:
    ok = decide(
        OperationRequest("fetch", AGENT, case="anomaly_demo", domains=["archive.ics.uci.edu"]), _ctx(anomaly)
    )
    bad = decide(
        OperationRequest("fetch", AGENT, case="anomaly_demo", domains=["evil.example"]), _ctx(anomaly)
    )
    assert ok.allowed and bad.outcome == "deny"


def test_unknown_operation_denied(anomaly: dict[str, object]) -> None:
    assert decide(OperationRequest("shell", AGENT, case="anomaly_demo"), _ctx(anomaly)).outcome == "deny"


def test_missing_evidence_is_inconclusive(anomaly: dict[str, object]) -> None:
    d = decide(OperationRequest("submit_trial", AGENT, case="anomaly_demo"), _ctx(anomaly))
    assert d.outcome == "inconclusive" and "budget_reservation" in d.reasons[0]


def test_pending_thresholds_hold_evaluation(anomaly: dict[str, object]) -> None:
    # anomaly's v1 evaluation contract (thresholds pending), preserved when v2 decided them (ADR-0026)
    v1 = load_document(ROOT / "contracts/cases/anomaly_demo/history/evaluation.v1.yaml")
    ctx = _ctx(anomaly, contracts=[v1])
    d = decide(
        OperationRequest(
            "evaluate", AGENT, case="anomaly_demo", evidence={"candidate": ex.D, "evaluation_contract": ex.D}
        ),
        ctx,
    )
    assert d.outcome == "inconclusive" and "unknown" in d.reasons[0]
    # but training is not blocked by the pending evaluation thresholds
    t = decide(
        OperationRequest(
            "submit_trial",
            AGENT,
            case="anomaly_demo",
            evidence={"budget_reservation": "r1", "contract_digest": ex.D},
        ),
        ctx,
    )
    assert t.allowed


def _deploy(permit_overrides: dict[str, object] | None = None, **ev: object) -> OperationRequest:
    data = ex.permit(ex.D, ex.D2)
    data["target"] = {
        "case": "anomaly_demo"
    }  # the sample permit names the old id; the case in use is the demo id
    data.update({"expires_at": "2026-12-01T00:00:00Z"} | (permit_overrides or {}))
    evidence = {"candidate": ex.D, "expected_route_generation": 3} | ev
    return OperationRequest(
        "deploy", SERVICE, case="anomaly_demo", evidence=evidence, permit=parse_permit(data)
    )


def test_valid_permit_allows_deploy(anomaly: dict[str, object]) -> None:
    assert decide(_deploy(), _ctx(anomaly, route_generation=3)).allowed


@pytest.mark.parametrize(
    ("req_kw", "ctx_kw", "fragment"),
    [
        (
            {"permit_overrides": {"expires_at": "2026-11-19T00:00:00Z", "issued_at": "2026-11-18T00:00:00Z"}},
            {},
            "expired",
        ),
        ({}, {"revoked_permits": frozenset({"permit-1"})}, "revoked"),
        ({"candidate": ex.D3}, {}, "candidate differs"),
        ({}, {"current_release": "rel-9"}, "current release differs"),
        ({"expected_route_generation": 2}, {}, "route generation"),
    ],
)
def test_deploy_rejections(
    anomaly: dict[str, object], req_kw: dict[str, object], ctx_kw: dict[str, object], fragment: str
) -> None:
    overrides = req_kw.pop("permit_overrides", None)
    req = _deploy(overrides, **req_kw)  # type: ignore[arg-type]
    d = decide(req, _ctx(anomaly, route_generation=3, **ctx_kw))
    assert d.outcome == "deny" and fragment in d.reasons[0], d


def test_deploy_without_permit_is_inconclusive(anomaly: dict[str, object]) -> None:
    req = OperationRequest(
        "deploy", SERVICE, case="anomaly_demo", evidence={"candidate": ex.D, "expected_route_generation": 3}
    )
    assert decide(req, _ctx(anomaly, route_generation=3)).outcome == "inconclusive"


def test_kill_switch_blocks_work_but_allows_stop_and_rollback(anomaly: dict[str, object]) -> None:
    ctx = _ctx(anomaly, stopped=True, known_safe_releases=frozenset({"rel-1"}))
    assert decide(OperationRequest("submit_trial", AGENT, case="anomaly_demo"), ctx).outcome == "deny"
    assert decide(OperationRequest("stop", AGENT, case="anomaly_demo"), ctx).allowed
    rb = OperationRequest("rollback", AGENT, case="anomaly_demo", evidence={"known_safe_release": "rel-1"})
    assert decide(rb, ctx).allowed  # pre-authorized, audited afterwards
    bad = OperationRequest("rollback", AGENT, case="anomaly_demo", evidence={"known_safe_release": "rel-x"})
    assert decide(bad, ctx).outcome == "deny"


def test_operator_approval_requires_passing_report(anomaly: dict[str, object]) -> None:
    ctx = _ctx(anomaly)
    no = decide(
        OperationRequest(
            "approve_release",
            OPERATOR,
            case="anomaly_demo",
            evidence={"candidate": ex.D, "evaluation_report_pass": False},
        ),
        ctx,
    )
    yes = decide(
        OperationRequest(
            "approve_release",
            OPERATOR,
            case="anomaly_demo",
            evidence={"candidate": ex.D, "evaluation_report_pass": True},
        ),
        ctx,
    )
    assert no.outcome == "deny" and yes.allowed


def test_protected_change_needs_new_version() -> None:
    contracts = load_case_contracts(ROOT, "anomaly_demo")
    admin_tokens = dict(TOKENS) | {"admin": (hash_token("admin"), Role.factory_admin)}
    ctx = _ctx(contracts, token_hashes=admin_tokens)
    admin = ActorClaim("admin", Role.factory_admin, "admin")
    no = decide(OperationRequest("change_budget", admin, case="anomaly_demo"), ctx)
    yes = decide(
        OperationRequest(
            "change_budget", admin, case="anomaly_demo", evidence={"new_version_and_acceptance": True}
        ),
        ctx,
    )
    assert no.outcome == "inconclusive" and yes.allowed


@pytest.mark.parametrize(
    ("paths", "fragment"),
    [
        (["src/mlops_factory/Evaluation/m.py"], "protected"),  # case-folded
        (["config/.env"], "secret"),
        (["server.key"], "secret"),
        (["src/x/.env"], "secret"),
        ([".envrc"], "secret"),
        (["src/mlops_factory/policy/decide.py"], "protected"),
        (["tasks/H01.yaml"], "protected"),
        (["tasks/evidence/H01.json"], "protected"),
        ([".claude/hooks/factory_hook.sh"], "protected"),
    ],
)
def test_review_path_regressions(anomaly: dict[str, object], paths: list[str], fragment: str) -> None:
    d = decide(OperationRequest("edit_source", AGENT, case="anomaly_demo", paths=paths), _ctx(anomaly))
    assert d.outcome == "deny" and fragment in d.reasons[0], d


def test_edit_without_paths_is_inconclusive(anomaly: dict[str, object]) -> None:
    d = decide(OperationRequest("edit_source", AGENT, case="anomaly_demo", paths=[]), _ctx(anomaly))
    assert d.outcome == "inconclusive"


def test_grant_without_path_scope_denies_edits(anomaly: dict[str, object]) -> None:
    auto = anomaly["autonomy"]
    assert isinstance(auto, AutonomyContract)
    g = auto.standing_grants[0].model_copy(
        update={"scope": auto.standing_grants[0].scope.model_copy(update={"paths": []})}
    )
    narrowed = auto.model_copy(update={"standing_grants": [g]})
    d = decide(
        OperationRequest("edit_source", AGENT, case="anomaly_demo", paths=["src/x.py"]),
        _ctx(anomaly, autonomy=narrowed),
    )
    assert d.outcome == "deny" and "no path scope" in d.reasons[0]


def test_future_grant_is_not_active(anomaly: dict[str, object]) -> None:
    early = datetime(2026, 11, 13, tzinfo=UTC)  # before granted_at
    d = decide(OperationRequest("submit_trial", AGENT, case="anomaly_demo"), _ctx(anomaly, now=early))
    assert d.outcome == "deny"


def test_deploy_needs_case_and_known_route(anomaly: dict[str, object]) -> None:
    req = _deploy()
    req.case = None
    assert decide(req, _ctx(anomaly, route_generation=3)).outcome == "inconclusive"
    assert decide(_deploy(), _ctx(anomaly, route_generation=None)).outcome == "inconclusive"


def test_route_generation_zero_is_a_value_not_missing(anomaly: dict[str, object]) -> None:
    assert decide(_deploy(expected_route_generation=0), _ctx(anomaly, route_generation=0)).allowed


def test_permit_issued_in_the_future_is_denied(anomaly: dict[str, object]) -> None:
    req = _deploy({"issued_at": "2026-11-25T00:00:00Z"})
    d = decide(req, _ctx(anomaly, route_generation=3))
    assert d.outcome == "deny" and "not valid yet" in d.reasons[0]
