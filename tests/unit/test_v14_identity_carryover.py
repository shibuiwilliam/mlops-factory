"""V14 (M20, ADR-0086): a renamed case keeps its holdout, and a person re-pins it after a recomputation.

V14-S1  The holdout identity is computed from the case's old name (`caseids.holdout_case`), so the same set of
        row ids gives the same identity under `anomaly` and `anomaly_demo`; the count of used candidates and
        the cap of 10 are shared; another set of rows is another holdout; names that are not built-in cases
        are refused; today's identities are bit-identical to what they were before V14 (golden values taken
        from the code of the commit before the change).
V14-S2  `factory evaluation refreeze` (here `approval.refreeze.run_refreeze` and the command) refuses an agent
        session and every caller that is not an authenticated evaluation_owner, refuses when the independent
        recomputation of the holdout does not match what was recorded (nothing is frozen), and when it matches
        pins the holdout to the live evaluator append-only: earlier intake rows, reports and files keep their
        bytes, and the audit says who did it and on which digests.

Row ids stay in the test: the assertions compare digests, counts and names, and check that no row id reaches
an audit entry or a refusal message.
"""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any, cast

import pytest
import typer
import yaml
from typer.testing import CliRunner

from mlops_factory import caseids
from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.cli import evaluation_app
from mlops_factory.approval.refreeze import (
    EVENT,
    RefreezeRefused,
    independent_identity,
    recompute,
    row_set_digest,
    run_refreeze,
)
from mlops_factory.approval.tokens import OperationRefused, register_actor
from mlops_factory.canonical import digest_bytes
from mlops_factory.contracts.base import Role
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation import acceptance as ac
from mlops_factory.evaluation import bundle as eb
from mlops_factory.evaluation.cases import CaseAdapter
from mlops_factory.evaluation.intake import (
    HOLDOUT_CAP,
    EvaluationRefused,
    HoldoutCaseRefused,
    Intake,
    holdout_identity,
)
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.paths import FactoryPaths

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "mlops_factory"
OLD = ("anomaly", "fraud", "forecast", "recommendation", "vision", "nlp")
NEW = tuple(f"{c}_demo" for c in OLD)
TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"
PIN_BEFORE = "sha256:" + "1" * 64  # an evaluator digest of "before the change" (only a name for the pin)
ROWS = ("r-17", "r-03", "r-41", "r-09", "r-22")
CANARY = "SECRET-ROW-ID-7"

# identities computed by the code of the commit before V14 (`holdout_identity(case, rows)` there)
GOLDEN = {
    ("fraud", ("tx-1", "tx-2")): "sha256:8ac186c80a4e611168192aa3d85e0302136bbc3745a5de12bf6a999b8aa4b959",
    (
        "anomaly",
        ("r1", "r2", "r3"),
    ): "sha256:1f660144210a2d05303269adc7004237fd29251ae47be1e003c5f2e03566531f",
}


@pytest.fixture(autouse=True)
def _a_persons_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    for var, _ in ENV_REFUSALS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    monkeypatch.setattr(sys, "stdin", None)  # a test never reads a real terminal


# ======================================================================================== S1: identity


def _by_hand(case: str, ids: list[str]) -> str:
    """The identity as the formula of before V14 gives it, written out here and not read from the module."""
    body = {"case": case, "kind": "factory.holdout/v1", "row_ids": sorted(ids)}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize(("old", "new"), list(zip(OLD, NEW, strict=True)))
def test_s1_the_same_rows_have_the_same_identity_under_either_name(old: str, new: str) -> None:
    assert holdout_identity(new, ROWS) == holdout_identity(old, ROWS) == _by_hand(old, list(ROWS))
    # the order of the rows does not matter, as before
    assert holdout_identity(new, list(reversed(ROWS))) == holdout_identity(old, ROWS)


def test_s1_the_identities_of_todays_names_are_what_they_were_before_the_change() -> None:
    for (case, rows), golden in GOLDEN.items():
        assert holdout_identity(case, rows) == golden
        assert holdout_identity(f"{case}_demo", rows) == golden  # and the new name has it too
    for case in OLD:
        assert holdout_identity(case, ROWS) == _by_hand(case, list(ROWS))


def test_s1_other_rows_or_another_case_are_another_holdout() -> None:
    base = holdout_identity("fraud_demo", ROWS)
    assert holdout_identity("fraud_demo", [*ROWS, "r-99"]) != base
    assert holdout_identity("fraud_demo", ROWS[:-1]) != base
    assert holdout_identity("fraud_demo", [*ROWS[:-1], "r-98"]) != base
    assert holdout_identity("anomaly_demo", ROWS) != base  # the same rows of another case
    assert len({holdout_identity(c, ROWS) for c in NEW}) == 6
    with pytest.raises(ValueError, match="unique"):
        holdout_identity("fraud_demo", ["a", "a"])


@pytest.mark.parametrize(
    "name",
    [
        "",
        " anomaly",
        "anomaly ",
        "Anomaly",
        "ANOMALY_DEMO",
        "anomaly-demo",
        "anomaly_demo_demo",
        "anomaly_demo/../fraud",
        "../anomaly",
        "anomaly\x00",
        "аnomaly",  # a Cyrillic "а" first
        "anomaly_demo\n",
        "unknown_demo",
        "forecast_",
    ],
)
def test_s1_names_that_are_not_built_in_cases_are_refused(name: str) -> None:
    with pytest.raises(caseids.CaseIdError):
        holdout_identity(name, ROWS)
    with pytest.raises(ValueError):
        holdout_identity(name, ROWS)


def test_s1_a_name_that_is_not_text_is_refused() -> None:
    for bad in (None, 7, b"anomaly", ["anomaly"]):
        with pytest.raises(caseids.CaseIdError):
            holdout_identity(cast("str", bad), ROWS)


def test_s1_every_caller_goes_through_the_one_function_and_nobody_builds_an_identity_itself() -> None:
    for rel in ("evaluation/acceptance.py", "evaluation/recheck.py", "isolation/evaluate.py"):
        tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
        imported = [
            a.name
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.module == "mlops_factory.evaluation.intake"
            for a in n.names
        ]
        defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "holdout_identity"
        ]
        assert "holdout_identity" in imported and "holdout_identity" not in defined, rel
        assert calls, rel
    literal_owners = sorted(
        p.relative_to(SRC).as_posix()
        for p in SRC.rglob("*.py")
        if "factory.holdout/v1" in p.read_text(encoding="utf-8")
    )
    assert literal_owners == ["evaluation/intake.py"]


# ---- the count of used candidates and the cap of 10 are carried over


def _project(base: Path) -> FactoryPaths:
    root = base / "proj"
    (root / "contracts" / "policy").mkdir(parents=True)
    (root / "tasks").mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "p"\n\n[tool.mlops-factory]\nroot = true\n')
    shutil.copy(REPO / "contracts/policy/operations.yaml", root / "contracts/policy/operations.yaml")
    paths = FactoryPaths(root).ensure()
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FactoryPaths:
    p = _project(tmp_path)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(p.root))
    return p


def _admit(
    paths: FactoryPaths,
    *,
    case: str,
    n: int,
    rows: tuple[str, ...] = ROWS,
    data: bytes = b"acceptance rows",
    evaluator: str = PIN_BEFORE,
) -> Any:
    """One admission of a (fake) candidate `n` on the holdout of `rows`, as `case` names it."""
    with Ledger(paths.control_db) as led:
        return Intake(led).admit(
            candidate="sha256:" + f"{n:064x}",
            evaluation_contract="sha256:" + "c" * 64,
            case=case,
            request_id=f"req-{n}",  # one candidate per request: only the holdout's cap is in play
            holdout=holdout_identity(case, rows),
            baseline=None,
            evaluator=evaluator,
            inputs={"rows": len(rows), "acceptance_file": digest_bytes(data)},
            actor="evaluator",
        )


def _count(paths: FactoryPaths, holdout: str) -> int:
    with Ledger(paths.control_db) as led:
        return Intake(led).holdout_count(holdout)


@pytest.mark.parametrize(("old", "new"), [("anomaly", "anomaly_demo"), ("nlp", "nlp_demo")])
def test_s1_nine_used_under_the_old_name_leave_one_under_the_new_name(
    paths: FactoryPaths, old: str, new: str
) -> None:
    for n in range(1, HOLDOUT_CAP):
        adm = _admit(paths, case=old, n=n)
        assert adm.created and adm.record.holdout_seq == n
    holdout = holdout_identity(old, ROWS)
    assert _count(paths, holdout) == 9 == _count(paths, holdout_identity(new, ROWS))
    tenth = _admit(paths, case=new, n=10)
    assert tenth.created and tenth.record.holdout_seq == 10 and tenth.record.holdout == holdout
    assert tenth.record.case == new  # the record keeps the name it was admitted under
    # the eleventh is refused whichever name asks
    for n, case in ((11, new), (12, old)):
        with pytest.raises(EvaluationRefused) as refused:
            _admit(paths, case=case, n=n)
        assert refused.value.reason == "holdout_limit"
    assert _count(paths, holdout) == 10  # a refusal uses no slot


def test_s1_the_count_carries_over_from_the_new_name_to_the_old_one_too(paths: FactoryPaths) -> None:
    for n in range(1, 6):
        _admit(paths, case="fraud_demo", n=n)
    for n in range(6, 11):
        assert _admit(paths, case="fraud", n=n).record.holdout_seq == n
    with pytest.raises(EvaluationRefused) as refused:
        _admit(paths, case="fraud_demo", n=11)
    assert refused.value.reason == "holdout_limit"
    with Ledger(paths.control_db) as led:
        by_case = [r.case for r in Intake(led).records(holdout=holdout_identity("fraud", ROWS))]
    assert by_case == ["fraud_demo"] * 5 + ["fraud"] * 5


def test_s1_other_rows_start_a_new_count_and_the_other_name_does_not_inherit_it(paths: FactoryPaths) -> None:
    for n in range(1, 11):
        _admit(paths, case="anomaly", n=n)
    other_rows = (*ROWS[:-1], "r-new")
    fresh = _admit(paths, case="anomaly_demo", n=11, rows=other_rows)
    assert fresh.created and fresh.record.holdout_seq == 1
    assert fresh.record.holdout != holdout_identity("anomaly", ROWS)
    # the same rows of another case are another holdout as well
    assert _admit(paths, case="fraud_demo", n=12).record.holdout_seq == 1


def test_s1_a_case_that_is_not_built_in_can_not_obtain_an_identity() -> None:
    with pytest.raises(caseids.CaseIdError):
        holdout_identity("anomaly_demo2", ROWS)


def test_s1_a_corrupt_case_name_is_a_clean_refusal_for_callers_that_handle_refusals() -> None:
    """acceptance, recheck and the isolated evaluation catch `EvaluationRefused`, not `CaseIdError`."""
    for name in ("", "anomaly_demo2", "ANOMALY", None):
        with pytest.raises(EvaluationRefused) as refused:
            holdout_identity(cast("str", name), ROWS)
        assert refused.value.reason == "case_not_supported" and isinstance(refused.value, HoldoutCaseRefused)
        assert isinstance(refused.value, caseids.CaseIdError)


# ======================================================================================== S2: refreeze


class _Adapter:
    """The acceptance data of a case: row ids from a file's bytes. Row ids never leave the test."""

    def __init__(self, ids: tuple[str, ...], data: bytes = b"acceptance rows") -> None:
        self.ids, self.data = ids, data

    def read_rows(self, paths: FactoryPaths) -> bytes:
        return self.data

    def row_ids(self, rows: bytes) -> tuple[str, ...]:
        return self.ids


def _adapter(ids: tuple[str, ...] = ROWS, data: bytes = b"acceptance rows") -> CaseAdapter:
    return cast("CaseAdapter", _Adapter(ids, data))


def _people(paths: FactoryPaths) -> dict[str, str]:
    actors = {f"p-{r.value}": r for r in Role if r not in (Role.agent, Role.service)}
    actors |= {"claude": Role.agent, "serving": Role.service}
    return {a: register_actor(paths, a, r) for a, r in actors.items()}


def _state(paths: FactoryPaths) -> dict[str, Any]:
    """What a refreeze may add to and what it must not touch: pin, intake rows, events, files."""
    with Ledger(paths.control_db) as led:
        intake = Intake(led)
        records = [r.__dict__ for r in intake.records()]
        pins = {r.holdout: (p.evaluator, p.set_by) for r in intake.records() if (p := intake.pin(r.holdout))}
        events = [(e["seq"], e["kind"]) for e in led.events()]
    files = {
        p.relative_to(paths.factory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths.factory.rglob("*"))
        if p.is_file() and not p.name.startswith("control.sqlite") and "tokens" not in p.parts
    }
    return {"records": records, "pins": pins, "events": events, "files": files}


def _audit(paths: FactoryPaths) -> list[Any]:
    conn = connect(paths.control_db)
    try:
        trail = AuditTrail(conn)
        assert trail.verify() == []
        return trail.entries()
    finally:
        conn.close()


def _everything(paths: FactoryPaths) -> str:
    conn = sqlite3.connect(f"file:{paths.control_db}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return "\n".join(repr(row) for t in tables for row in conn.execute(f"SELECT * FROM {t}"))
    finally:
        conn.close()


def _world(paths: FactoryPaths) -> tuple[dict[str, str], str]:
    """One admission of case `anomaly` (old name), pinned to an earlier evaluator, a stored report file."""
    tokens = _people(paths)
    adm = _admit(paths, case="anomaly", n=1)
    report = paths.factory / "reports" / "evaluation" / "reports" / "old-report.json"
    report.parent.mkdir(parents=True)
    report.write_bytes(b'{"verdict": "pass", "evaluator": "' + PIN_BEFORE.encode() + b'"}')
    return tokens, str(adm.record.holdout)


def _refreeze(paths: FactoryPaths, token: Any, **kw: Any) -> Any:
    args: dict[str, Any] = {
        "case": "anomaly_demo",
        "holdout": None,
        "actor": None,
        "token": token,
        "adapter": _adapter(),
    }
    return run_refreeze(paths, **{**args, **kw})


def test_s2_the_owner_refreezes_after_a_match_and_nothing_old_is_changed(paths: FactoryPaths) -> None:
    tokens, holdout = _world(paths)
    before = _state(paths)
    live = eb.evaluator_digest()
    assert live != PIN_BEFORE and before["pins"][holdout][0] == PIN_BEFORE

    result = _refreeze(paths, tokens["p-evaluation_owner"])

    assert result.changed and result.holdout == holdout and result.rows == len(ROWS)
    assert result.previous_evaluator == PIN_BEFORE and result.evaluator == live
    assert result.row_set == row_set_digest(list(ROWS))
    after = _state(paths)
    # the pin moved to the live evaluator, whose bundle is stored and verifies
    assert after["pins"][holdout][0] == live and eb.bundle_layout(paths, live) == eb.LAYOUT
    # append-only: the intake rows and every old file are byte for byte as they were
    assert after["records"] == before["records"]
    assert {k: v for k, v in after["files"].items() if k in before["files"]} == before["files"]
    assert all(k.startswith("objects/") for k in after["files"].keys() - before["files"].keys())
    kinds = [k for _s, k in after["events"][len(before["events"]) :]]
    assert kinds == [EVENT, "evaluator_repinned"]
    with Ledger(paths.control_db) as led:
        assert led.verify_chain() == []
        event = next(e for e in led.events(holdout) if e["kind"] == EVENT)
    assert event["actor"].startswith("p-evaluation_owner")
    detail = event["detail"]
    assert detail["previous"] == PIN_BEFORE and detail["evaluator"] == live
    assert detail["case"] == "anomaly_demo" and detail["holdout_case"] == "anomaly"
    assert (detail["rows"], detail["row_set"]) == (len(ROWS), row_set_digest(list(ROWS)))
    assert detail["acceptance_file"] == digest_bytes(b"acceptance rows")
    # the approval audit names the authenticated person; no row id and no token is in anything recorded
    allowed = [e for e in _audit(paths) if e.kind == "human_operation_authorized" and e.outcome == "allow"]
    assert [(e.actor_id, e.actor_role, e.detail["operation"]) for e in allowed] == [
        ("p-evaluation_owner", "evaluation_owner", "evaluation_refreeze")
    ]
    text = _everything(paths)
    assert not [r for r in ROWS if r in text]
    assert not [t for t in tokens.values() if t in text]
    # the carried-over count: the next admission, under the new name, is the second on this holdout
    nxt = _admit(paths, case="anomaly_demo", n=2, evaluator=live)
    assert nxt.record.holdout == holdout and nxt.record.holdout_seq == 2


def test_s2_a_second_refreeze_changes_nothing(paths: FactoryPaths) -> None:
    tokens, _holdout = _world(paths)
    _refreeze(paths, tokens["p-evaluation_owner"], case="anomaly")  # the old name works as well
    before = _state(paths)
    again = _refreeze(paths, tokens["p-evaluation_owner"])
    assert not again.changed and again.previous_evaluator == again.evaluator
    assert _state(paths) == before


@pytest.mark.parametrize("marker", [var for var, _ in ENV_REFUSALS])
def test_s2_an_agent_session_is_refused_before_anything_else(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, marker: str
) -> None:
    tokens, _holdout = _world(paths)
    before = _state(paths)
    monkeypatch.setenv(marker, "1")
    asked: list[str] = []

    def token() -> str:
        asked.append("asked")
        return tokens["p-evaluation_owner"]  # a valid owner's token: the marker is the only reason

    with pytest.raises(OperationRefused) as refused:
        _refreeze(paths, token)
    assert refused.value.code == "inside_agent_session" and marker in refused.value.message
    assert asked == [] and _state(paths) == before
    last = _audit(paths)[-1]
    assert (last.kind, last.outcome, last.detail["reason_code"]) == (
        "human_operation_refused",
        "deny",
        "inside_agent_session",
    )


def test_s2_only_an_authenticated_evaluation_owner_may_refreeze(paths: FactoryPaths) -> None:
    tokens, holdout = _world(paths)
    before = _state(paths)
    # the policy lists factory_admin for change_evaluator too; the command narrows it to the owner alone
    policy = yaml.safe_load((REPO / "contracts/policy/operations.yaml").read_text())
    assert set(policy["operations"]["change_evaluator"]["roles"]) == {"evaluation_owner", "factory_admin"}
    cases = [
        ("p-business_owner", "role_not_allowed"),
        ("p-data_owner", "role_not_allowed"),
        ("p-model_operator", "role_not_allowed"),
        ("p-factory_admin", "role_not_allowed"),
        ("p-reviewer", "role_not_allowed"),
        ("claude", "self_approval"),
        ("serving", "self_approval"),
    ]
    for actor, code in cases:
        with pytest.raises(OperationRefused) as refused:
            _refreeze(paths, tokens[actor])
        assert refused.value.code == code, actor
        assert tokens[actor] not in str(refused.value)
        assert _state(paths) == before, actor
    for offered in (None, "fct_" + "0" * 43, "p-evaluation_owner"):  # nobody, an unknown token, a name
        with pytest.raises(OperationRefused) as unauth:
            _refreeze(paths, offered)
        assert unauth.value.code == "unauthenticated"
        assert _state(paths) == before
    # a label that differs from the authenticated actor is refused too
    with pytest.raises(OperationRefused) as mismatch:
        _refreeze(paths, tokens["p-evaluation_owner"], actor="somebody-else")
    assert mismatch.value.code == "actor_mismatch" and _state(paths) == before
    assert _state(paths)["pins"][holdout][0] == PIN_BEFORE
    refusals = [e for e in _audit(paths) if e.kind == "human_operation_refused"]
    assert len(refusals) == len(cases) + 4 and not [e for e in _audit(paths) if e.outcome == "allow"]


def test_s2_a_recomputation_that_does_not_match_freezes_nothing(paths: FactoryPaths) -> None:
    tokens, holdout = _world(paths)
    before = _state(paths)
    owner = tokens["p-evaluation_owner"]
    wrong = {
        "one row replaced": _adapter((*ROWS[:-1], CANARY)),
        "a row added": _adapter((*ROWS, CANARY)),
        "a row missing": _adapter(ROWS[:-1]),
        "the acceptance file changed": _adapter(ROWS, data=b"other acceptance rows"),
    }
    for label, adapter in wrong.items():
        with pytest.raises(RefreezeRefused) as refused:
            _refreeze(paths, owner, adapter=adapter)
        assert refused.value.code == "recompute_mismatch", label
        assert refused.value.exit_code == 1
        assert not [r for r in (*ROWS, CANARY) if r in refused.value.message], label
        assert _state(paths) == before, label  # no pin, no event, no file, no stored evaluator
    refused_in_audit = [
        e for e in _audit(paths) if e.kind == "human_operation_refused" and e.subject == holdout
    ]
    assert len(refused_in_audit) == len(wrong)
    assert {e.detail["reason_code"] for e in refused_in_audit} == {"recompute_mismatch"}
    text = _everything(paths)
    assert CANARY not in text and not [r for r in ROWS if r in text]
    assert not (paths.objects.exists() and any(paths.objects.iterdir()))  # the evaluator was not exported


def test_s2_nothing_to_refreeze_an_unknown_or_an_ambiguous_case(paths: FactoryPaths) -> None:
    tokens, holdout = _world(paths)
    owner = tokens["p-evaluation_owner"]
    before = _state(paths)
    for case, code in (("fraud_demo", "nothing_recorded"), ("ghost", "unknown_case"), ("", "unknown_case")):
        with pytest.raises(RefreezeRefused) as refused:
            _refreeze(paths, owner, case=case)
        assert refused.value.code == code, case
    with pytest.raises(RefreezeRefused) as other:
        _refreeze(paths, owner, holdout="sha256:" + "9" * 64)
    assert other.value.code == "nothing_recorded"
    assert _state(paths) == before
    # two recorded holdouts of one case: it has to be named, and then only that one is re-pinned
    second = _admit(paths, case="anomaly_demo", n=2, rows=("x-1", "x-2")).record.holdout
    assert second != holdout
    with pytest.raises(RefreezeRefused) as ambiguous:
        _refreeze(paths, owner)
    assert ambiguous.value.code == "ambiguous_holdout"
    done = _refreeze(paths, owner, holdout=second, adapter=_adapter(("x-1", "x-2")))
    assert done.changed and done.holdout == second
    pins = _state(paths)["pins"]
    assert pins[holdout][0] == PIN_BEFORE and pins[second][0] == eb.evaluator_digest()


def test_s2_the_independent_path_agrees_with_the_evaluator_and_would_notice_a_difference() -> None:
    for old, new in zip(OLD, NEW, strict=True):
        assert (
            independent_identity(old, list(ROWS)) == holdout_identity(new, ROWS) == _by_hand(old, list(ROWS))
        )
        # the new name is never what the independent path is given: a path that used it would differ
        assert independent_identity(new, list(ROWS)) != holdout_identity(new, ROWS)


def test_s2_recompute_reads_the_data_and_writes_nothing(paths: FactoryPaths) -> None:
    before = _state(paths)
    now = recompute(paths, "recommendation_demo", adapter=_adapter())
    assert now.holdout == now.independent == holdout_identity("recommendation", ROWS)
    assert (now.holdout_case, now.rows, now.acceptance_file) == (
        "recommendation",
        len(ROWS),
        digest_bytes(b"acceptance rows"),
    )
    with pytest.raises(RefreezeRefused) as empty:
        recompute(paths, "fraud", adapter=_adapter(()))
    assert empty.value.code == "acceptance_data"
    with pytest.raises(RefreezeRefused) as dup:
        recompute(paths, "fraud", adapter=_adapter(("a", "a")))
    assert dup.value.code == "acceptance_data"
    assert _state(paths) == before


# ---- the command line


def test_s2_the_command_refuses_without_a_person_and_inside_an_agent_session(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens, _holdout = _world(paths)
    before = _state(paths)
    runner = CliRunner()
    parent = typer.Typer()  # what `cli/commands/evaluation.py` does: mount the group under its name
    parent.add_typer(evaluation_app, name="evaluation")
    argv = ["evaluation", "refreeze", "--case", "anomaly_demo"]

    no_token = runner.invoke(parent, argv)  # no variable and no terminal: nothing to authenticate
    assert no_token.exit_code == 64
    for actor in ("p-model_operator", "p-factory_admin", "claude"):
        res = runner.invoke(parent, argv, env={TOKEN_ENV: tokens[actor]})
        assert res.exit_code == 1, actor
        assert tokens[actor] not in res.output
    # the owner passes authentication; the temporary project has no acceptance data, so nothing is frozen
    owner = runner.invoke(parent, argv, env={TOKEN_ENV: tokens["p-evaluation_owner"]})
    assert owner.exit_code == 1
    assert json.loads(owner.stderr)["error"] in {"acceptance_data", "case_not_supported"}
    assert tokens["p-evaluation_owner"] not in owner.output
    monkeypatch.setenv("FACTORY_AGENT_SESSION", "1")
    inside = runner.invoke(parent, argv, env={TOKEN_ENV: tokens["p-evaluation_owner"]})
    assert inside.exit_code == 1 and json.loads(inside.stderr)["error"] == "inside_agent_session"
    assert _state(paths)["pins"] == before["pins"] and _state(paths)["files"] == before["files"]
    assert not [k for _s, k in _state(paths)["events"] if k in (EVENT, "evaluator_repinned")]


def test_s2_the_group_is_mounted_by_a_module_of_cli_commands_and_runs_no_acceptance() -> None:
    names = {c.name for c in evaluation_app.registered_commands}
    assert names == {"refreeze"}  # the only command of the group: nothing here evaluates a candidate
    source = (SRC / "approval" / "refreeze.py").read_text(encoding="utf-8")
    for forbidden in ("run_acceptance", "acceptance.evaluate", "load_predictor", "_run("):
        assert forbidden not in source


# ---- the policy decision, the live evaluator and what the person sees


def _evaluator_copy(base: Path, edit: str | None = "evaluation/gate.py") -> Path:
    """A copy of the evaluator's source tree with one member edited: not the running evaluator."""
    root = base / "pkg"
    for rel in eb.evaluator_files():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SRC / rel, target)
    if edit is not None:
        with (root / edit).open("a", encoding="utf-8") as fh:
            fh.write("\n# edited\n")
    return root


def test_s2_an_evaluator_that_is_not_the_running_one_is_refused_and_nothing_is_written(
    paths: FactoryPaths, tmp_path: Path
) -> None:
    tokens, _holdout = _world(paths)
    before = _state(paths)
    edited = _evaluator_copy(tmp_path)
    assert eb.evaluator_digest(edited) != eb.evaluator_digest()  # a member's digest differs
    with pytest.raises(RefreezeRefused) as refused:
        _refreeze(paths, tokens["p-evaluation_owner"], evaluator_root=edited)
    assert refused.value.code == "evaluator_changed"
    assert _state(paths) == before  # no pin, no event, no stored bundle
    last = _audit(paths)[-1]
    assert (last.kind, last.outcome, last.detail["reason_code"]) == (
        "human_operation_refused",
        "deny",
        "evaluator_changed",
    )


def test_s2_a_loaded_evaluator_that_is_not_its_hashed_source_is_refused(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens, _holdout = _world(paths)
    before = _state(paths)
    monkeypatch.setattr(ac, "_evaluator_runtime_problems", lambda: ["metric auc is replaced"])
    with pytest.raises(RefreezeRefused) as refused:
        _refreeze(paths, tokens["p-evaluation_owner"])
    assert refused.value.code == "evaluator_changed" and "auc" in refused.value.message
    assert _state(paths) == before


def test_s2_the_policy_decision_applies_the_kill_switch_and_writes_no_pin(paths: FactoryPaths) -> None:
    tokens, holdout = _world(paths)
    with Ledger(paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "1", actor="operator", reason="test stop")
    before = _state(paths)
    with pytest.raises(RefreezeRefused) as refused:
        _refreeze(paths, tokens["p-evaluation_owner"])
    assert refused.value.code == "policy_denied" and "kill switch" in refused.value.message
    after = _state(paths)
    assert after["pins"] == before["pins"] and after["records"] == before["records"]
    assert after["files"] == before["files"]  # the evaluator was not exported
    kinds = [k for _s, k in after["events"][len(before["events"]) :]]
    assert kinds == ["evaluator_repin_denied"]  # what `repin_evaluator` records for a denial
    assert after["pins"][holdout][0] == PIN_BEFORE


def test_s2_the_result_names_the_previous_and_the_live_evaluator_and_the_members_that_differ(
    paths: FactoryPaths, tmp_path: Path
) -> None:
    tokens = _people(paths)
    earlier = _evaluator_copy(tmp_path)
    previous = eb.export_bundle(paths, earlier)  # an earlier evaluator: its gate.py differs
    _admit(paths, case="anomaly", n=1, evaluator=previous)
    result = _refreeze(paths, tokens["p-evaluation_owner"])
    live = eb.evaluator_digest()
    assert result.changed and result.previous_evaluator == previous and result.evaluator == live
    assert result.changed_members == ("evaluation/gate.py",)
    assert (result.previous_layout, result.live_layout) == (eb.LAYOUT, eb.LAYOUT)
    view = result.view()
    assert view["previous_evaluator"] == previous and view["evaluator"] == live
    assert view["changed_members"] == ["evaluation/gate.py"]
    assert not [r for r in ROWS if r in json.dumps(view)]
    with Ledger(paths.control_db) as led:
        event = next(e for e in led.events() if e["kind"] == EVENT)
    assert event["detail"]["changed_members"] == ["evaluation/gate.py"]


def test_s2_two_refreezes_of_one_holdout_make_one_event(paths: FactoryPaths) -> None:
    _tokens, holdout = _world(paths)
    live = eb.evaluator_digest()
    detail = {"case": "anomaly_demo"}

    def refreeze() -> tuple[Any, bool]:
        with Ledger(paths.control_db) as led:
            return Intake(led).refreeze(holdout, live, actor="owner", reason="test", detail=detail)

    first, second = refreeze(), refreeze()  # the second looks again inside its transaction
    assert (first[0].evaluator, first[1]) == (live, True)
    assert (second[0].evaluator, second[1]) == (live, False)
    with Ledger(paths.control_db) as led:
        kinds = [e["kind"] for e in led.events(holdout)]
    assert kinds.count(EVENT) == 1 and kinds.count("evaluator_repinned") == 1


def test_s2_concurrent_refreezes_make_one_event(paths: FactoryPaths) -> None:
    _tokens, holdout = _world(paths)
    live = eb.evaluator_digest()
    start = threading.Barrier(4)
    results: list[bool] = []

    def refreeze() -> None:
        with Ledger(paths.control_db) as led:
            intake = Intake(led)
            start.wait()
            results.append(intake.refreeze(holdout, live, actor="owner", reason="t", detail={})[1])

    threads = [threading.Thread(target=refreeze) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == [False, False, False, True]
    with Ledger(paths.control_db) as led:
        kinds = [e["kind"] for e in led.events(holdout)]
        assert led.verify_chain() == []
    assert kinds.count(EVENT) == 1


def test_s2_a_holdout_without_records_is_not_pinned_by_a_refreeze(paths: FactoryPaths) -> None:
    _world(paths)
    before = _state(paths)
    unknown = "sha256:" + "7" * 64
    with Ledger(paths.control_db) as led:
        pin, did = Intake(led).refreeze(unknown, eb.evaluator_digest(), actor="o", reason="t", detail={})
    assert pin is None and did is False
    assert _state(paths) == before
