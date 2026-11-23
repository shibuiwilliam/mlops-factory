"""Q04-S1: the coverage table never reports more than the evidence supports.

A fake project (task files, evidence summaries, a traceability table) is built in a temporary directory;
the current source digest is injected, except in the last test, which takes a real snapshot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.tasks import TaskSpec
from mlops_factory.harness.evidence import CommandResult, EvidenceRecord, ScenarioResult
from mlops_factory.report.coverage import (
    HUMAN_SCHEMA,
    CoverageReport,
    HumanDecisions,
    build_coverage,
    expand,
    parse_traceability,
)
from mlops_factory.report.limits import limit

REPO = Path(__file__).resolve().parents[2]
CURRENT = digest_json({"source": "current"})
OLD = digest_json({"source": "old"})
SPEC_DIGEST = digest_json({"spec": 1})

TRACE = """# t

| 要求 | 主実装 | 受入証拠 |
|---|---|---|
| Alpha | A01 | proof a |
| Beta | A01–A02、B01 | proof b |
| Human-in-the-loop | C01 | proof c |
| Gamma | Z01–Z02 | proof z |

## 最終報告に含めるもの
"""


def _task(root: Path, tid: str, status: str, **extra: Any) -> None:
    doc = {
        "schema_version": "factory.task/v1",
        "id": tid,
        "title": f"task {tid}",
        "milestone": "M5",
        "depends_on": [],
        "status": status,
        "kind": "feature",
        "owner_role": "agent",
        "allowed_paths": [f"src/{tid}/**"],
        "inputs": ["docs/x.md"],
        "outputs": ["something"],
        "acceptance_scenarios": [{"id": f"{tid}-S1", "description": "d", "checks": ["tests/x.py"]}],
        "verify_commands": [{"name": "pytest", "kind": "pytest", "args": ["tests/x.py"]}],
        "evidence_refs": [f"tasks/evidence/{tid}.json"] if status == "done" else [],
        **extra,
    }
    TaskSpec.model_validate(doc)
    (root / "tasks").mkdir(parents=True, exist_ok=True)
    (root / "tasks" / f"{tid}.yaml").write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")


def _evidence(
    root: Path, tid: str, *, digest: str = CURRENT, passed: bool = True, task: str | None = None, **extra: Any
) -> dict[str, Any]:
    rec = EvidenceRecord(
        schema_version="factory.evidence/v1",
        task=task or tid,
        kind="verify",
        task_spec_digest=SPEC_DIGEST,
        source_digest=digest,
        git_head=None,
        git_dirty=None,
        started_at="2026-11-19T00:00:00Z",  # type: ignore[arg-type]
        ended_at="2026-11-19T00:01:00Z",  # type: ignore[arg-type]
        commands=[
            CommandResult(name="pytest", argv=["pytest"], exit_code=0 if passed else 1, duration_seconds=1)
        ],
        scenarios=[
            ScenarioResult(
                id=f"{tid}-S1",
                status="pass" if passed else "fail",
                tests_matched=3,
                tests_passed=3 if passed else 2,
                not_passed=[] if passed else ["tests/x.py::t"],
            )
        ],
        status="pass" if passed else "fail",
    )
    data: dict[str, Any] = rec.model_dump(mode="json")
    data["local_evidence_ref"] = f".factory/evidence/{tid}/verify.json"
    data.update(extra)
    p = root / "tasks" / "evidence" / f"{tid}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data), encoding="utf-8")
    return data


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "docs" / "dev" / "plan").mkdir(parents=True)
    (tmp_path / "docs" / "dev" / "plan" / "traceability.md").write_text(TRACE, encoding="utf-8")
    return tmp_path


def _cov(root: Path, **kw: Any) -> CoverageReport:
    return build_coverage(root, current_digest=kw.pop("current_digest", CURRENT), **kw)


def _row(cov: CoverageReport, name: str):  # type: ignore[no-untyped-def]
    return next(r for r in cov.rows if r.requirement == name)


def _all_good(root: Path) -> None:
    for tid in ("A01", "A02", "B01", "C01"):
        _task(root, tid, "done")
        _evidence(root, tid)


def test_verified_only_with_done_task_valid_current_evidence(root: Path) -> None:
    _all_good(root)
    cov = _cov(root, human=HumanDecisions())
    assert _row(cov, "Alpha").status == "verified"
    assert _row(cov, "Alpha").reasons == ()
    assert _row(cov, "Beta").status == "verified"
    assert cov.inconsistencies() == []
    # the same table with a human decision missing is not verified (below); here Gamma has no tasks at all
    assert _row(cov, "Gamma").status == "not_done"
    assert "Z01 is not defined" in " ".join(_row(cov, "Gamma").reasons)


def test_unfinished_tasks_are_not_verified_and_say_why(root: Path) -> None:
    _all_good(root)
    _task(root, "A02", "todo")
    _task(root, "B01", "in_progress")
    cov = _cov(root, human=HumanDecisions())
    beta = _row(cov, "Beta")
    assert beta.status == "partial"  # A01 verified, A02 todo, B01 in progress
    reasons = " ".join(beta.reasons)
    assert "A02 is todo" in reasons and "B01 is in progress" in reasons
    assert _row(cov, "Alpha").status == "verified"  # A01 is untouched

    _task(root, "A01", "todo")
    _task(root, "A02", "blocked")
    cov = _cov(root, human=HumanDecisions())
    assert _row(cov, "Alpha").status == "not_done"
    assert {t.task: t.status for t in _row(cov, "Beta").tasks} == {
        "A01": "not_done",
        "A02": "not_done",
        "B01": "partial",
    }


def test_done_without_evidence_is_not_verified(root: Path) -> None:
    _all_good(root)
    (root / "tasks" / "evidence" / "A01.json").unlink()
    cov = _cov(root, human=HumanDecisions())
    alpha = _row(cov, "Alpha")
    assert alpha.status == "partial"
    assert "marked done but tasks/evidence/A01.json does not exist" in alpha.reasons[0]
    assert alpha.tasks[0].task_status == "done"  # the flag alone changes nothing


@pytest.mark.parametrize(
    ("mutate", "expect"),
    [
        ("stale", "is stale"),
        ("other_task", "is the evidence of A02"),
        ("failed", "does not show a pass"),
        ("forged_pass", "not a valid evidence record"),
        ("not_json", "not a valid evidence record"),
        ("array", "not a valid evidence record"),
    ],
)
def test_tampered_or_stale_evidence_is_not_verified(root: Path, mutate: str, expect: str) -> None:
    _all_good(root)
    path = root / "tasks" / "evidence" / "A01.json"
    if mutate == "stale":
        _evidence(root, "A01", digest=OLD)
    elif mutate == "other_task":
        _evidence(root, "A01", task="A02")
    elif mutate == "failed":
        _evidence(root, "A01", passed=False)
    elif mutate == "forged_pass":
        data = _evidence(root, "A01", passed=False)
        data["status"] = "pass"  # the file claims pass; its own scenarios and commands say fail
        path.write_text(json.dumps(data), encoding="utf-8")
    elif mutate == "not_json":
        path.write_text("{ nope", encoding="utf-8")
    else:
        path.write_text("[]", encoding="utf-8")
    cov = _cov(root, human=HumanDecisions())
    alpha = _row(cov, "Alpha")
    assert alpha.status == "partial"
    assert expect in alpha.reasons[0]
    assert cov.inconsistencies() == []
    assert _row(cov, "Beta").status == "partial"  # a stale A01 weakens every row that names it


def test_source_change_after_verification_demotes_a_verified_row(root: Path) -> None:
    _all_good(root)
    assert _row(_cov(root, human=HumanDecisions()), "Alpha").status == "verified"
    changed = _cov(root, current_digest=digest_json({"source": "edited later"}), human=HumanDecisions())
    alpha = _row(changed, "Alpha")
    assert alpha.status == "partial"
    assert "verify it again" in alpha.reasons[0]


def test_code_digest_ignores_bookkeeping_but_only_when_the_evidence_records_it(root: Path) -> None:
    _all_good(root)
    code = digest_json({"code": 1})
    _evidence(root, "A01", digest=OLD, code_digest=code)  # whole-source digest differs: tasks/ was rewritten
    cov = _cov(root, current_code_digest=code, human=HumanDecisions())
    assert _row(cov, "Alpha").status == "verified"
    other = _cov(root, current_code_digest=digest_json({"code": 2}), human=HumanDecisions())
    assert _row(other, "Alpha").status == "partial"
    assert "code digest differs" in _row(other, "Alpha").reasons[0]
    _evidence(root, "A01", digest=OLD)  # no code digest recorded: the strict whole-source rule applies
    assert _row(_cov(root, current_code_digest=code, human=HumanDecisions()), "Alpha").status == "partial"


def test_pending_human_decision_blocks_verified(root: Path, tmp_path: Path) -> None:
    _all_good(root)
    cov = _cov(root, human=HumanDecisions())
    hitl = _row(cov, "Human-in-the-loop")
    assert hitl.status == "human_pending"
    assert "human decision pending" in hitl.reasons[0]

    def decisions(by: dict[str, str] | None, status: str = "confirmed") -> HumanDecisions:
        decision: dict[str, Any] = {"requirement": "Human-in-the-loop", "status": status}
        if by is not None:
            decision["decided_by"] = by
        doc = {"schema_version": HUMAN_SCHEMA, "decisions": [decision]}
        path = root / "docs" / "user" / "human_decisions.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")
        return HumanDecisions.load(path)

    # an agent's (or a service's, or an anonymous) confirmation does not count
    for by in (
        {"actor_id": "claude", "role": "agent"},
        {"actor_id": "svc", "role": "service"},
        {"role": "reviewer"},
    ):
        row = _row(_cov(root, human=decisions(by)), "Human-in-the-loop")
        assert row.status == "human_pending", by
    assert "self-approval" in " ".join(
        _row(
            _cov(root, human=decisions({"actor_id": "claude", "role": "agent"})), "Human-in-the-loop"
        ).reasons
    )
    # a named human role does
    ok = _row(
        _cov(root, human=decisions({"actor_id": "yusuke", "role": "business_owner"})), "Human-in-the-loop"
    )
    assert ok.status == "verified"
    # and a recorded pending decision on a verified requirement holds it back again
    held = _row(_cov(root, human=decisions(None, status="pending")), "Human-in-the-loop")
    assert held.status == "human_pending"


def test_waiting_human_task_is_human_pending_and_other_failures_win(root: Path) -> None:
    _all_good(root)
    _task(root, "A02", "waiting_human")
    cov = _cov(root, human=HumanDecisions())
    beta = _row(cov, "Beta")
    assert beta.status == "human_pending"  # A01, B01 verified; A02 waits for a person
    assert "waits for a human decision" in " ".join(beta.reasons)
    _task(root, "B01", "todo")
    assert _row(_cov(root, human=HumanDecisions()), "Beta").status == "partial"  # a missing task is worse


def test_out_of_scope_rows_state_the_limit_and_are_never_verified(root: Path) -> None:
    _all_good(root)
    cov = _cov(root, human=HumanDecisions())
    oos = [r for r in cov.rows if r.status == "out_of_scope"]
    assert {r.requirement for r in oos} >= {"法令・規制への準拠", "因果効果", "実利用者のCTR向上"}
    assert limit("no_guarantee_causal").text in " ".join(_row(cov, "因果効果").reasons)
    assert cov.counts()["out_of_scope"] == len(oos)
    md = cov.markdown()
    assert "| Alpha | **verified** |" in md and "| 因果効果 | **out_of_scope** |" in md
    assert "Z01 is not defined" in md  # the reason is in the table, not only in the data


def test_forged_rows_are_detected(root: Path) -> None:
    _all_good(root)
    cov = _cov(root, human=HumanDecisions())
    gamma = _row(cov, "Gamma")
    forged = CoverageReport(
        tuple(
            r
            if r is not gamma
            else type(r)(r.requirement, r.implementation, r.evidence_text, "verified", (), r.tasks)
            for r in cov.rows
        ),
        cov.source_digest,
    )
    assert any("Gamma: verified" in x for x in forged.inconsistencies())
    silent = CoverageReport(
        tuple(
            r
            if r is not gamma
            else type(r)(r.requirement, r.implementation, r.evidence_text, "partial", (), r.tasks)
            for r in cov.rows
        ),
        cov.source_digest,
    )
    assert any("without a reason" in x for x in silent.inconsistencies())


def test_traceability_cells_expand_and_the_real_table_is_fully_readable() -> None:
    assert expand("H01–H05、C01、U01-U02") == (["H01", "H02", "H03", "H04", "H05", "C01", "U01", "U02"], [])
    ids, bad = expand("B01、what、S09–S01、X01–Y03")
    assert ids == ["B01"] and bad == ["what", "S09–S01", "X01–Y03"]
    rows = parse_traceability((REPO / "docs/dev/plan/traceability.md").read_text(encoding="utf-8"))
    assert len(rows) >= 25
    for requirement, impl, _proof in rows:
        ids, unreadable = expand(impl)
        assert ids and not unreadable, (requirement, impl)
        for tid in ids:  # every named task exists as a definition
            assert (REPO / "tasks" / f"{tid}.yaml").is_file(), (requirement, tid)


def test_real_snapshot_digest_decides_currency(tmp_path: Path) -> None:
    from mlops_factory.snapshot import take_snapshot

    proj = tmp_path / "proj"
    (proj / "docs" / "dev" / "plan").mkdir(parents=True)
    (proj / "docs" / "dev" / "plan" / "traceability.md").write_text(TRACE, encoding="utf-8")
    (proj / "pyproject.toml").write_text('[project]\nname="p"\n[tool.mlops-factory]\nroot = true\n')
    (proj / "src").mkdir()
    (proj / "src" / "m.py").write_text("x = 1\n")
    for tid in ("A01", "A02", "B01", "C01"):
        _task(proj, tid, "done")
    digest = take_snapshot(proj).digest
    for tid in ("A01", "A02", "B01", "C01"):
        _evidence(proj, tid, digest=take_snapshot(proj).digest)
    assert digest != take_snapshot(proj).digest  # writing evidence changed the snapshot: tasks/ is source
    cov = build_coverage(proj, human=HumanDecisions())
    assert _row(cov, "Alpha").status == "partial"  # so the strict rule needs evidence from the final state
    # the evidence lives under tasks/, so a whole-source digest can never match what is written after it:
    # evidence that records a code digest (the snapshot without task bookkeeping) can
    code = take_snapshot(proj).code_digest
    for tid in ("A01", "A02", "B01", "C01"):
        data = json.loads((proj / "tasks" / "evidence" / f"{tid}.json").read_text())
        data["code_digest"] = code
        (proj / "tasks" / "evidence" / f"{tid}.json").write_text(json.dumps(data))
    assert _row(build_coverage(proj, human=HumanDecisions()), "Alpha").status == "verified"
    (proj / "src" / "m.py").write_text("x = 2\n")  # the code changes after verification
    changed = build_coverage(proj, human=HumanDecisions())
    assert _row(changed, "Alpha").status == "partial"
    assert "code digest differs" in _row(changed, "Alpha").reasons[0]
    (proj / "src" / "m.py").write_text("x = 1\n")
    (proj / "tasks" / "A01.yaml").write_text((proj / "tasks" / "A01.yaml").read_text() + "# bookkeeping\n")
    assert _row(build_coverage(proj, human=HumanDecisions()), "Alpha").status == "verified"


# ------------------------------------------------------------------------------------ regression cover

CODE = digest_json({"code": "current"})
OLD_CODE = digest_json({"code": "old"})


def _stale_a01(root: Path) -> None:
    """A01's own evidence is valid and passing but not on the current code (and has no code digest)."""
    _task(root, "A01", "done", depends_on=[])
    _evidence(root, "A01", digest=OLD)


def _regression(
    root: Path, *, status: str = "done", milestone: str = "M5", needs: list[str] | None = None, **ev: Any
) -> None:
    _task(root, "T04", status, kind="regression", milestone=milestone, depends_on=needs or ["A01"])
    # a task that is not done may still have an evidence file lying around (an earlier or abandoned run)
    _evidence(root, "T04", **{"digest": OLD, "code_digest": CODE, **ev})


def _alpha(root: Path):  # type: ignore[no-untyped-def]
    return _row(_cov(root, current_code_digest=CODE, human=HumanDecisions()), "Alpha")


def test_regression_on_the_current_code_verifies_a_task_and_says_so(root: Path) -> None:
    _stale_a01(root)
    assert _alpha(root).status == "partial"  # no regression yet
    _regression(root)
    alpha = _alpha(root)
    assert alpha.status == "verified"
    assert "verified by regression T04" in alpha.reasons[0]
    assert alpha.tasks[0].status == "verified" and "T04" in alpha.tasks[0].reason
    assert (
        "verified by regression T04"
        in _cov(root, current_code_digest=CODE, human=HumanDecisions()).markdown()
    )
    # the task's own current evidence needs no regression and says nothing about one
    _evidence(root, "A01", digest=OLD, code_digest=CODE)
    own = _alpha(root)
    assert own.status == "verified" and own.reasons == ()


@pytest.mark.parametrize(
    ("why", "regression"),
    [
        ("stale", {"code_digest": OLD_CODE}),
        ("failing", {"passed": False}),
        ("no_code_digest", {"code_digest": None}),
        ("not_done", {"status": "in_progress"}),
        ("not_done_todo", {"status": "todo"}),
        ("wrong_evidence_task", {"task": "A02"}),
    ],
)
def test_a_regression_that_is_stale_failing_or_unrecorded_covers_nothing(
    root: Path, why: str, regression: dict[str, Any]
) -> None:
    _stale_a01(root)
    _regression(root, **regression)
    alpha = _alpha(root)
    assert alpha.status == "partial", why
    assert "is stale" in alpha.reasons[0] and "no passing regression task" in alpha.reasons[0]
    assert "verified by regression" not in " ".join(alpha.reasons)


def test_a_feature_task_with_current_evidence_is_not_a_regression(root: Path) -> None:
    _stale_a01(root)
    _task(root, "T04", "done", depends_on=["A01"])  # kind: feature
    _evidence(root, "T04", digest=OLD, code_digest=CODE)
    assert _alpha(root).status == "partial"


def test_regression_covers_its_closure_and_earlier_milestones_only(root: Path) -> None:
    # in the dependency closure (transitively), whatever the milestone
    _task(root, "A01", "done", milestone="M5", depends_on=[])
    _evidence(root, "A01", digest=OLD)
    _task(root, "A02", "done", milestone="M5", depends_on=["A01"])
    _evidence(root, "A02", digest=OLD)
    _task(root, "B01", "done", milestone="M3", depends_on=[])
    _evidence(root, "B01", digest=OLD)
    _task(root, "C01", "done", milestone="M5", depends_on=[])
    _evidence(root, "C01", digest=OLD)
    _regression(root, milestone="M4", needs=["A02"])
    cov = _cov(root, current_code_digest=CODE, human=HumanDecisions())
    by = {t.task: t.status for r in cov.rows for t in r.tasks}
    assert by["A01"] == "verified" and by["A02"] == "verified"  # closure: T04 -> A02 -> A01
    assert by["B01"] == "verified"  # M3 is earlier than the regression's M4
    assert by["C01"] == "partial"  # M5 is later than M4 and not in the closure
    assert _row(cov, "Human-in-the-loop").status == "partial"


def test_a_regression_never_relaxes_the_other_conditions(root: Path) -> None:
    _stale_a01(root)
    _regression(root)
    assert _alpha(root).status == "verified"
    # task not done: nothing to verify, however good the regression is
    _task(root, "A01", "todo")
    assert _alpha(root).status == "not_done"
    _task(root, "A01", "in_progress")
    assert _alpha(root).status == "partial"
    _task(root, "A01", "waiting_human")
    assert _alpha(root).status == "human_pending"
    # missing, invalid, failing or foreign evidence of the task itself
    _task(root, "A01", "done")
    (root / "tasks" / "evidence" / "A01.json").unlink()
    missing = _alpha(root)
    assert missing.status == "partial" and "does not exist" in missing.reasons[0]
    (root / "tasks" / "evidence" / "A01.json").write_text("{ nope")
    assert "not a valid evidence record" in _alpha(root).reasons[0]
    _evidence(root, "A01", digest=OLD, passed=False)
    assert "does not show a pass" in _alpha(root).reasons[0]
    _evidence(root, "A01", digest=OLD, task="A02")
    assert "is the evidence of A02" in _alpha(root).reasons[0]


def test_a_regression_does_not_remove_a_pending_human_decision(root: Path) -> None:
    for tid in ("A01", "C01"):
        _task(root, tid, "done")
        _evidence(root, tid, digest=OLD)
    _regression(root, needs=["A01", "C01"])
    cov = _cov(root, current_code_digest=CODE, human=HumanDecisions())
    assert _row(cov, "Alpha").status == "verified"
    hitl = _row(cov, "Human-in-the-loop")
    assert hitl.status == "human_pending"  # its task is verified by the regression; the person has not acted
    assert any("verified by regression T04" in r for r in hitl.reasons)
    assert any("human decision pending" in r for r in hitl.reasons)
    # a pending decision on the task itself holds it back as well
    held = _cov(root, current_code_digest=CODE, human=HumanDecisions(pending={"A01": "owner has not signed"}))
    assert _row(held, "Alpha").status == "human_pending"
