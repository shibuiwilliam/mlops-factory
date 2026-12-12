"""Q04: the final-acceptance tooling (report, cards, case driver, offline replay, Claude spend cap).

Fast fakes stand in for the real steps; the real child-process paths (a killed driver, `wait4`, the offline
smoke replay) use small real processes. No network and no Claude CLI.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import textwrap
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.canonical import digest_bytes, digest_json
from mlops_factory.contracts.manifests import EvaluationReport, MetricResult, SliceResult
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.lineage.freeze import FrozenCandidate, attach_evidence, freeze
from mlops_factory.lineage.model_card import collect_evidence
from mlops_factory.lineage.toy import ToyProject, build_toy_project
from mlops_factory.report import claude_spend
from mlops_factory.report.cards import (
    ReportCardError,
    eda_aggregates,
    find_evaluation,
    outcome_of,
    write_case_cards,
)
from mlops_factory.report.casedriver import (
    MAX_ATTEMPTS,
    STEPS,
    CaseDriver,
    CommandRunner,
    DriverError,
    StepResult,
    claude_visible,
    offline_env,
    offline_replay,
)
from mlops_factory.report.coverage import CoverageReport, CoverageRow, TaskCheck
from mlops_factory.report.limits import MANDATORY_LIMITS, Limit
from mlops_factory.report.render import (
    EvidenceFile,
    ReportInputs,
    ReportRefused,
    render_report,
)

REPO = Path(__file__).resolve().parents[2]
CANARY = "CANARY-7f3a9c-RAW-ROW"
NOT_RUN = "**未実施**"  # the literal the report must use, not the renderer's own constant


# ------------------------------------------------------------------------------------------- report


def _coverage(verified: bool = True) -> CoverageReport:
    ok = TaskCheck("A01", "verified", "", "done", "tasks/evidence/A01.json", "sha256:" + "a" * 64)
    open_ = TaskCheck("B01", "partial", "B01 is in progress", "in_progress")
    rows = [CoverageRow("Alpha", "A01", "proof", "verified", (), (ok,))]
    if not verified:
        rows.append(CoverageRow("Beta", "B01", "proof", "partial", ("B01 is in progress",), (open_,)))
    return CoverageReport(tuple(rows), "sha256:" + "c" * 64)


def test_report_refuses_to_render_without_mandatory_limits() -> None:
    full = render_report(ReportInputs(coverage=_coverage()))
    for lim in MANDATORY_LIMITS:
        assert lim.text in full  # every mandatory limit is stated

    for dropped in MANDATORY_LIMITS:
        kept = [x for x in MANDATORY_LIMITS if x.id != dropped.id]
        with pytest.raises(ReportRefused, match=dropped.id):
            render_report(ReportInputs(coverage=_coverage(), limits=kept))

    # a limit that is present under the right id but with a weakened text is not the limit
    weak = [Limit(x.id, "なし") if x.id == "native_isolation" else x for x in MANDATORY_LIMITS]
    with pytest.raises(ReportRefused, match="native_isolation"):
        render_report(ReportInputs(coverage=_coverage(), limits=weak))
    with pytest.raises(ReportRefused):
        render_report(ReportInputs(coverage=_coverage(), limits=[]))

    # a coverage row that claims more than its task checks support is refused too
    forged = CoverageReport(
        (CoverageRow("Alpha", "B01", "proof", "verified", (), (TaskCheck("B01", "partial", "x"),)),),
        "sha256:" + "c" * 64,
    )
    with pytest.raises(ReportRefused, match="verified but B01 is partial"):
        render_report(ReportInputs(coverage=forged))


def test_missing_evidence_is_rendered_as_not_run(tmp_path: Path) -> None:
    text = render_report(ReportInputs(coverage=_coverage(verified=False)), root=tmp_path)
    # design and measurement are separate parts
    assert text.index("## 1. 設計") < text.index("## 2. 実測") < text.index("## 4. 限界")
    measured = text[text.index("## 2. 実測") : text.index("## 3.")]
    for title in ("負荷・資源・再現性の実測", "故障試験", "隔離・セキュリティ検査", "実Claudeの費用"):
        section = measured[measured.index(title) :].split("###")[0]
        assert NOT_RUN in section, title
    for case in (
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
        "vision_demo",
        "nlp_demo",
    ):
        assert f"| {case} | {NOT_RUN} |" in text  # no card
        assert f"#### {case}\n\n{NOT_RUN}" in text  # no case run
    assert "この報告は全要求の完了を示さない" in text
    assert "**partial** Beta：B01 is in progress" in text

    # evidence that exists is shown with its digest and its scalar facts; the rest stays not run (`NOT_RUN`)
    ev = tmp_path / "faults.json"
    payload = {
        "scenarios": 22,
        "passed": 21,
        "worst": {"recovery_seconds": 1.5},
        "x y": "hidden",
        "note": CANARY,
    }
    ev.write_text(json.dumps(payload))
    shown = render_report(
        ReportInputs(coverage=_coverage(), fault_tests=EvidenceFile("故障試験（crashと整合性）", ev, "Q01")),
        root=tmp_path,
    )
    fault = shown[shown.index("### 故障試験") : shown.index("### 隔離")]
    assert digest_bytes(ev.read_bytes()) in fault
    assert "| `scenarios` | 22 |" in fault and "| `worst.recovery_seconds` | 1.5 |" in fault
    assert "x y" not in fault  # keys that are not identifiers are not copied
    assert NOT_RUN in shown[shown.index("### 負荷") : shown.index("### 故障試験")]

    # unreadable evidence is not run, never an empty success
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json")
    again = render_report(
        ReportInputs(coverage=_coverage(), measurements=EvidenceFile("負荷・資源・再現性の実測", bad, "Q03"))
    )
    assert "証拠を読めない" in again


# ------------------------------------------------------------------------------------------- cards


def _report(toy: ToyProject, fc: FrozenCandidate, verdict: str, reasons: list[str]) -> EvaluationReport:
    contract = load_document(toy.contracts_dir / "evaluation.yaml")
    return EvaluationReport(
        schema_version="factory.evaluation/v1",
        candidate=fc.digest,
        evaluation_contract=contract.content_digest(),
        evaluator=digest_json({"toy": "evaluator"}),
        data_manifest=toy.split.content_digest(),
        predictions=digest_json({"toy": "predictions"}),
        baseline_candidate=None,
        metrics=[
            MetricResult(name="average_precision", value=0.398761, ci_low=0.351234, ci_high=0.447771, n=57)
        ],
        slices=[
            SliceResult(
                name="type_l",
                metrics=[
                    MetricResult(name="average_precision", value=0.377712, ci_low=0.3, ci_high=0.44, n=31)
                ],
                verdict="inconclusive",
            )
        ],
        verdict=verdict,  # type: ignore[arg-type]
        reasons=reasons,
        isolation="native_logical",
        created_at=datetime(2026, 11, 14, 3, 0, tzinfo=UTC),
    )


def _plant_canary(toy: ToyProject) -> None:
    """Raw rows, labels and an over-full EDA profile: none of it may reach a card."""
    for p in [*toy.paths.raw.rglob("*.csv"), *toy.paths.factory.rglob("*.csv")]:
        with p.open("a", encoding="utf-8") as fh:
            fh.write(f"{CANARY}-row,9.9,9.9,9.9,1\n")
    eda = toy.paths.reports / "eda" / "anomaly_demo"
    eda.mkdir(parents=True, exist_ok=True)
    profile = {
        "schema_version": "factory.eda/v1",
        "case": "anomaly_demo",
        "splits": ["train", "dev"],
        "sections": {
            "train": {
                "profile": {
                    "rows": 120,
                    "duplicate_rows": 0,
                    "columns": {"x1": {"missing": 2}, "x2": {"missing": 3}},
                    "sample_rows": [{"text": CANARY}],
                },
                "positive_rate": 0.0833,
                "label_name": CANARY,
                "examples": [CANARY],
                "nested": {"row": CANARY},
                f"{CANARY}_key": 7,
            },
            "dev": {"profile": {"rows": 60, "duplicate_rows": 1, "columns": {}}, "alert_rate": 0.05},
        },
    }
    (eda / "profile.json").write_text(json.dumps(profile))


@pytest.fixture
def frozen(tmp_path: Path) -> tuple[ToyProject, FrozenCandidate]:
    toy = build_toy_project(tmp_path, model="npz")
    fc = freeze(toy.paths, toy.inputs, toy.tracking)
    return toy, fc


def test_cards_are_generated_from_evidence_and_leak_no_raw_data(
    frozen: tuple[ToyProject, FrozenCandidate], tmp_path: Path
) -> None:
    toy, fc = frozen
    _plant_canary(toy)
    cases = {
        "pass": ("configuration passes", "配備の許可ではない", "candidate_passed"),
        "fail": ("average_precision is not above the baseline", "現状維持", "rejected_keep_current"),
        "inconclusive": ("the interval contains the baseline", "現状維持", "inconclusive_keep_current"),
    }
    seen = {}
    for verdict, (reason, words, decision) in cases.items():
        report = _report(toy, fc, verdict, [reason])
        ev = collect_evidence(toy.paths, fc.digest, toy.tracking, evaluation=report)
        out = tmp_path / f"cards-{verdict}"
        cards = write_case_cards(toy.paths, ev, out)
        model, data = cards.model_card.read_text(), cards.data_card.read_text()
        assert cards.outcome.decision == decision
        assert f"- 結論：`{decision}`" in model and words in model
        # metrics and the interval are copied from the report; the verdict and its reasons too
        assert "| `average_precision` | 0.398761 | 0.351234 | 0.447771 | 57 |" in model
        assert f"- 判定：**{verdict}**" in model and f"- {reason}" in model
        assert report.content_digest() in model
        # known limits of the case are stated
        assert "既知の限界" in model and "native" in model and "公開benchmark" in model
        # the data card comes from the contract, the manifests and the EDA aggregates (train/dev only)
        assert f"| `{toy.split.content_digest()}`" in data or toy.split.content_digest() in data
        assert "| `train` | 120 |" in data and "| `duplicate_rows` | 1 |" in data
        assert "| `missing_cells` | 5 |" in data and "| `positive_rate` | 0.0833 |" in data
        seen[verdict] = (model, data)
        for p in out.rglob("*"):
            if p.is_file():
                assert CANARY not in p.read_text(), p  # raw rows, labels, EDA free text never appear
    assert "- 結論：`candidate_passed`" not in seen["fail"][0]

    # a card without an evaluation says so and keeps the current model
    ev0 = collect_evidence(toy.paths, fc.digest, toy.tracking)
    c0 = write_case_cards(toy.paths, ev0, tmp_path / "cards-none")
    assert "**未実施**" in c0.model_card.read_text() and "現状維持" in c0.model_card.read_text()
    assert c0.outcome.decision == "not_evaluated"

    # deterministic: the same evidence gives the same bytes (nothing is typed into the generator)
    again = write_case_cards(
        toy.paths,
        collect_evidence(
            toy.paths,
            fc.digest,
            toy.tracking,
            evaluation=_report(toy, fc, "fail", ["average_precision is not above the baseline"]),
        ),
        tmp_path / "again",
    )
    assert (
        again.model_card.read_bytes()
        == (tmp_path / "cards-fail" / "anomaly_demo" / "model-card.md").read_bytes()
    )

    # evidence that changes changes the card
    report = _report(toy, fc, "fail", ["x"])
    moved = report.model_copy(
        update={
            "metrics": [MetricResult(name="average_precision", value=0.1111, ci_low=0.1, ci_high=0.12, n=57)]
        }
    )
    ev_moved = collect_evidence(
        toy.paths, fc.digest, toy.tracking, evaluation=EvaluationReport.model_validate(moved.model_dump())
    )
    text = write_case_cards(toy.paths, ev_moved, tmp_path / "moved").model_card.read_text()
    assert "| `average_precision` | 0.1111 | 0.1 | 0.12 | 57 |" in text

    # the evaluation of a candidate is found in the lineage store
    attach_evidence(toy.paths, _report(toy, fc, "inconclusive", ["r"]))
    found = find_evaluation(toy.paths, fc.digest)
    assert found is not None and found.verdict == "inconclusive"
    assert outcome_of(found).decision == "inconclusive_keep_current"


def test_eda_profile_is_read_through_a_whitelist_and_never_the_acceptance_split() -> None:
    agg = eda_aggregates(
        {
            "sections": {
                "train": {
                    "rows_seen": 5,
                    "ratio": 0.5,
                    "flag": True,
                    "text": CANARY,
                    "bad key": 1,
                    "d": {"a": 1},
                },
                "dev": {"profile": {"rows": 3, "duplicate_rows": 0, "columns": {"c": {"missing": "x"}}}},
                "other": {"rows": 9},
            }
        }
    )
    assert agg == {
        "train": {"rows_seen": 5, "ratio": 0.5, "flag": True},
        "dev": {"rows": 3, "duplicate_rows": 0},
    }
    with pytest.raises(ReportCardError, match="acceptance"):
        eda_aggregates({"sections": {"train": {}, "acceptance": {"rows": 1}}})
    with pytest.raises(ReportCardError, match="acceptance"):
        eda_aggregates({"splits": ["train", "acceptance"], "sections": {"train": {}}})


# ------------------------------------------------------------------------------------------- driver


class Fake:
    """A step runner that records calls and answers from a script."""

    def __init__(self, script: dict[tuple[str, int], Any] | None = None) -> None:
        self.calls: list[str] = []
        self.script = script or {}

    def __call__(self, case: str, step: str) -> StepResult:
        self.calls.append(step)
        n = self.calls.count(step)
        what = self.script.get((step, n))
        if isinstance(what, BaseException):
            raise what
        if what == "wait":
            return StepResult(75, 0.5, 120.0, digest_bytes(b"waiting"), waiting_human="no release permit")
        if what == "fail":
            return StepResult(2, 0.1, 50.0, digest_bytes(b"boom"))
        return StepResult(0, 1.25, 64.5, digest_bytes(f"{step}-{n}".encode()))


@pytest.fixture
def ledger(tmp_path: Path):  # type: ignore[no-untyped-def]
    with Ledger(tmp_path / "control.sqlite") as led:
        yield led


def test_case_driver_stops_at_waiting_human_and_resumes(ledger: Ledger, tmp_path: Path) -> None:
    fake = Fake({("demo", 1): "wait"})
    driver = CaseDriver(ledger, fake)
    first = driver.run("nlp_demo")
    assert first.state == "waiting_human" and first.exit_code == 75
    assert fake.calls == ["setup", "doctor", "fetch", "check", "demo"]  # acceptance did not start
    assert "demo" in first.reason and "approve" in first.next_action
    states = {s.step: s.state for s in first.steps}
    assert states == {
        "setup": "done", "doctor": "done", "fetch": "done", "check": "done",
        "demo": "waiting_human", "acceptance": "pending",
    }  # fmt: skip

    # still waiting: nothing runs until a person has recorded an approval
    again = driver.run("nlp_demo")
    assert again.state == "waiting_human" and fake.calls == ["setup", "doctor", "fetch", "check", "demo"]

    # an agent, a service or an unknown role cannot approve; nor can an empty id; nor a step not waiting
    for who, role in (("claude", "agent"), ("svc", "service"), ("x", "root")):
        with pytest.raises(DriverError):
            driver.approve("nlp_demo", "demo", actor_id=who, role=role)
    with pytest.raises(DriverError, match="id of the person"):
        driver.approve("nlp_demo", "demo", actor_id=" ", role="business_owner")
    with pytest.raises(DriverError, match="not waiting"):
        driver.approve("nlp_demo", "fetch", actor_id="yusuke", role="business_owner")
    assert driver.run("nlp_demo").state == "waiting_human" and fake.calls.count("demo") == 1

    # the driver is another object over the same ledger (a restart): the state is not in this process
    ledger2 = Ledger(tmp_path / "control.sqlite")
    try:
        CaseDriver(ledger2, fake).approve(
            "nlp_demo", "demo", actor_id="yusuke", role="business_owner", note="reviewed"
        )
        done = CaseDriver(ledger2, fake).run("nlp_demo")
    finally:
        ledger2.close()
    assert done.state == "completed" and done.exit_code == 0
    # finished steps were not repeated; the waiting step ran again; the rest ran once
    assert fake.calls == ["setup", "doctor", "fetch", "check", "demo", "demo", "acceptance"]

    # every attempt is in the ledger with its exit code, time, RSS and output digest
    jobs = {j.idempotency_key: j for j in ledger.jobs() if j.operation == "report.case_step"}
    assert len(jobs) == 7
    demo1 = jobs["final:nlp_demo:lite:demo#1"]
    assert (demo1.state, demo1.failure_class, demo1.exit_code) == ("cancelled", "waiting_human", 75)
    demo2 = jobs["final:nlp_demo:lite:demo#2"]
    assert demo2.state == "succeeded" and demo2.exit_code == 0
    assert demo2.result == {
        "exit_code": 0, "duration_seconds": 1.25, "peak_rss_mib": 64.5,
        "output_digest": digest_bytes(b"demo-2"), "waiting_human": None,
    }  # fmt: skip
    assert all(j.pid == os.getpid() for j in jobs.values())
    kinds = [
        (e["kind"], e["actor"])
        for e in ledger.events("final:nlp_demo:lite:demo")
        if e["entity"] == "case_step"
    ]
    assert kinds == [
        ("waiting_human", "case-driver"),
        ("approved", "yusuke"),
    ]  # the audit trail names the person
    assert ledger.verify_chain() == []

    # a completed case stays completed: running again does nothing
    assert driver.run("nlp_demo").state == "completed" and fake.calls.count("setup") == 1
    # another case is independent
    assert (
        CaseDriver(ledger, fake).run("vision_demo").state == "waiting_human" or fake.calls.count("setup") == 2
    )


def test_case_driver_gate_failure_cap_and_kill_switch(ledger: Ledger) -> None:
    # a gate before a step: nothing runs for it until a human approves
    fake = Fake()
    gated = CaseDriver(ledger, fake, approval_before=("acceptance",))
    r = gated.run("fraud_demo")
    assert r.state == "waiting_human" and fake.calls == list(STEPS[:-1])
    assert "approval required before this step" in r.reason
    assert gated.run("fraud_demo").state == "waiting_human" and len(fake.calls) == 5
    gated.approve("fraud_demo", "acceptance", actor_id="yusuke", role="model_operator")
    assert (
        gated.run("fraud_demo").state == "completed"
        and fake.calls[-1] == "acceptance"
        and len(fake.calls) == 6
    )
    with pytest.raises(DriverError):
        CaseDriver(ledger, fake, approval_before=("nonsense",))

    # a failed step stops the run and is not retried without being asked; the cap bounds the retries
    fail = Fake({("fetch", 1): "fail", ("fetch", 2): "fail", ("fetch", 3): "fail"})
    d = CaseDriver(ledger, fail)
    r = d.run("vision_demo")
    assert r.state == "failed" and r.exit_code == 1 and fail.calls == ["setup", "doctor", "fetch"]
    assert d.run("vision_demo").state == "failed" and fail.calls == ["setup", "doctor", "fetch"]
    assert "not retried without --retry" in d.run("vision_demo").reason
    assert d.run("vision_demo", retry_failed=True).state == "failed" and fail.calls.count("fetch") == 2
    assert (
        d.run("vision_demo", retry_failed=True).state == "failed"
        and fail.calls.count("fetch") == MAX_ATTEMPTS
    )
    capped = d.run("vision_demo", retry_failed=True)
    assert capped.state == "failed" and "attempts used" in capped.reason
    assert fail.calls.count("fetch") == MAX_ATTEMPTS  # the cap held

    # a runner that raises is a failed attempt with no payload in the ledger
    boom = CaseDriver(ledger, Fake({("setup", 1): RuntimeError("secret-looking " + "x" * 400)}))
    assert boom.run("forecast_demo").state == "failed"
    job = next(j for j in ledger.jobs() if j.idempotency_key == "final:forecast_demo:lite:setup#1")
    assert job.failure_class == "runner_error" and len(job.result["error"]) < 200  # type: ignore[index]

    # the kill switch stops a run before any step starts, and clearing it lets the run continue
    budget = Budget(ledger)
    budget.set_flag(STOP_FLAG, "1", actor="operator", reason="test")
    fresh = Fake()
    stopped = CaseDriver(ledger, fresh).run("recommendation_demo")
    assert stopped.state == "stopped" and stopped.exit_code == 77 and fresh.calls == []
    budget.set_flag(STOP_FLAG, "0", actor="operator", reason="clear")
    assert CaseDriver(ledger, fresh).run("recommendation_demo").state == "completed"


def test_case_driver_resumes_after_interruption_and_after_a_hard_kill(ledger: Ledger, tmp_path: Path) -> None:
    # Ctrl-C inside a step: the attempt is recorded lost, the next run continues from that step
    fake = Fake({("fetch", 1): KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        CaseDriver(ledger, fake).run("anomaly_demo")
    lost = next(j for j in ledger.jobs() if j.idempotency_key == "final:anomaly_demo:lite:fetch#1")
    assert (lost.state, lost.failure_class) == ("lost", "interrupted")
    status = CaseDriver(ledger, fake).status("anomaly_demo")
    assert status.state == "incomplete" and "fetch" in status.reason
    resumed = CaseDriver(ledger, fake).run("anomaly_demo")
    assert resumed.state == "completed"
    assert fake.calls == ["setup", "doctor", "fetch", "fetch", "check", "demo", "acceptance"]

    # a process that dies in the middle of a step (no cleanup at all): its job stays `running`
    db = tmp_path / "killed.sqlite"
    calls = tmp_path / "calls.log"
    script = tmp_path / "child.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os, sys
            from pathlib import Path
            from mlops_factory.control.ledger import Ledger
            from mlops_factory.report.casedriver import CaseDriver, StepResult

            def runner(case, step):
                Path({str(calls)!r}).open("a").write(step + "\\n")
                if step == "check":
                    os._exit(9)  # killed mid-step: no handler, no ledger update
                return StepResult(0, 0.1, 10.0, "sha256:" + "0" * 64)

            CaseDriver(Ledger(Path({str(db)!r})), runner).run("fraud_demo")
            """
        ),
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 9, proc.stderr
    with Ledger(db) as led:
        stuck = next(j for j in led.jobs() if j.idempotency_key == "final:fraud_demo:lite:check#1")
        assert stuck.state == "running" and stuck.pid is not None and stuck.pid != os.getpid()
        assert CaseDriver(led, Fake()).status("fraud_demo").state == "incomplete"  # reading repairs nothing

        def runner2(case: str, step: str) -> StepResult:
            calls.open("a").write(step + "+\n")
            return StepResult(0, 0.1, 10.0, "sha256:" + "1" * 64)

        result = CaseDriver(led, runner2).run("fraud_demo")
        assert result.state == "completed"
        assert calls.read_text().split() == [
            "setup",
            "doctor",
            "fetch",
            "check",
            "check+",
            "demo+",
            "acceptance+",
        ]
        repaired = led.get_job(stuck.job_id)
        assert (repaired.state, repaired.failure_class) == ("lost", "interrupted")
        assert next(s for s in result.steps if s.step == "check").attempts == 2
        assert led.verify_chain() == []


def test_command_runner_measures_real_steps(tmp_path: Path) -> None:
    def py(code: str):  # type: ignore[no-untyped-def]
        return lambda case: [sys.executable, "-c", code]

    waiting_line = (
        "import json,time; "
        "print(json.dumps({'state':'waiting_human','reasons':['no permit'],'deployed':False}), flush=True); "
    )
    running_line = "import json,time; print(json.dumps({'state':'running','deployed':True}), flush=True); "
    runner = CommandRunner(
        tmp_path,
        {
            "ok": py("import sys; sys.stdout.write('hello'); b = bytearray(40*1024*1024); sys.exit(0)"),
            "bad": py("import sys; sys.exit(3)"),
            "demo": py(waiting_line + "time.sleep(60)"),
            "up": py(running_line + "time.sleep(60)"),
            "slow": py("import time; time.sleep(60)"),
        },
        tmp_path / "logs",
        env={"PATH": os.environ["PATH"]},
        service_steps=frozenset({"demo", "up", "slow"}),
        service_timeout_seconds=1.0,
        stop_grace_seconds=5.0,
    )
    ok = runner("c", "ok")
    assert ok.exit_code == 0 and ok.duration_seconds > 0 and (ok.peak_rss_mib or 0) > 30
    assert ok.output_digest == digest_bytes(b"hello")  # the digest of the output; the output stays in the log
    assert runner("c", "bad").exit_code == 3
    waiting = runner("c", "demo")
    assert (
        waiting.waiting_human == "no permit"
    )  # the service was stopped; the wait is reported, not a success
    up = runner("c", "up")
    assert up.exit_code == 0 and up.waiting_human is None
    slow = runner("c", "slow")
    assert slow.exit_code == 124
    missing = runner("c", "acceptance")  # no command for the step: a person must provide its input
    assert missing.waiting_human and missing.exit_code == 64


# ------------------------------------------------------------------------------------------- offline


def test_offline_replay_needs_no_claude(ledger: Ledger, tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sentinel = tmp_path / "claude-was-called"
    fake_claude = bin_dir / "claude"
    fake_claude.write_text(f"#!/bin/sh\ntouch {sentinel}\nexit 0\n")
    fake_claude.chmod(fake_claude.stat().st_mode | stat.S_IXUSR)
    base = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "ANTHROPIC_API_KEY": "sk-test-not-real",
    }
    assert claude_visible(base)  # the fake is on the caller's PATH

    env = offline_env(base)
    assert not claude_visible(env)  # the child cannot find it
    assert str(bin_dir) not in env["PATH"].split(os.pathsep)
    assert env["FACTORY_NO_NETWORK"] == "1" and env["HF_HUB_OFFLINE"] == "1"
    assert not any(k.startswith(("ANTHROPIC_", "CLAUDE")) for k in env)

    # replaying with an environment that still sees Claude is refused before anything starts
    with pytest.raises(DriverError, match="Claude CLI is visible"):
        offline_replay(ledger, REPO, "anomaly_demo", env=base, log_dir=tmp_path / "logs")

    # the child process really cannot see it...
    probe = CommandRunner(
        REPO,
        {
            "probe": lambda case: [
                sys.executable,
                "-c",
                "import shutil,sys; sys.exit(1 if shutil.which('claude') else 0)",
            ]
        },
        tmp_path / "logs",
        env=env,
    )
    assert probe("anomaly_demo", "probe").exit_code == 0

    # ...and the real smoke path (train, freeze, predict on the fixture) completes without it
    result = offline_replay(ledger, REPO, "anomaly_demo", env=env, log_dir=tmp_path / "logs")
    assert result.state == "completed", result.reason
    (step,) = result.steps
    assert step.step == "smoke" and step.state == "done" and step.exit_code == 0
    assert step.output_digest and (step.peak_rss_mib or 0) > 10
    log = next((tmp_path / "logs").glob("anomaly_demo-smoke-*.log")).read_text()
    assert '"candidate"' in log and "sha256:" in log
    assert not sentinel.exists()  # Claude was never invoked
    # replayed once, recorded once: the replay is a ledger job like any other step
    assert (
        offline_replay(ledger, REPO, "anomaly_demo", env=env, log_dir=tmp_path / "logs").state == "completed"
    )
    assert len(list((tmp_path / "logs").glob("anomaly_demo-smoke-*.log"))) == 1


# ------------------------------------------------------------------------------------------- spend


def test_claude_spend_is_capped_by_the_ledger(ledger: Ledger) -> None:
    budget = Budget(ledger)
    with pytest.raises(claude_spend.SpendRefused, match=r"at most 2\.0"):
        claude_spend.install_cap(budget, 3.0)  # the cap cannot be raised by the tool
    with pytest.raises(claude_spend.SpendRefused):
        claude_spend.install_cap(budget, 0)
    # no cap installed yet: nothing may be reserved (information missing is a refusal)
    with pytest.raises(claude_spend.SpendRefused, match="no budget defined"):
        claude_spend.reserve(ledger, budget, label="L01", estimate_usd=0.5, key="k0", actor="main")
    claude_spend.install_cap(budget)

    l01 = claude_spend.reserve(
        ledger, budget, label="L01-experiment-loop", estimate_usd=1.2, key="k1", actor="main"
    )
    same = claude_spend.reserve(
        ledger, budget, label="L01-experiment-loop", estimate_usd=1.2, key="k1", actor="main"
    )
    assert (
        same.reservation.reservation_id == l01.reservation.reservation_id
    )  # retried call: one hold, not two
    with pytest.raises(claude_spend.SpendRefused, match="exceeds"):
        claude_spend.reserve(ledger, budget, label="L03-compare", estimate_usd=1.0, key="k2", actor="main")
    for bad in (0, -0.5, 2.5):
        with pytest.raises(claude_spend.SpendRefused):
            claude_spend.reserve(ledger, budget, label="x", estimate_usd=bad, key=f"bad{bad}", actor="main")
    l03 = claude_spend.reserve(ledger, budget, label="L03-compare", estimate_usd=0.8, key="k3", actor="main")
    with pytest.raises(claude_spend.SpendRefused):  # 1.2 + 0.8 = 2.0 is the cap: not a cent more
        claude_spend.reserve(ledger, budget, label="extra", estimate_usd=0.01, key="k4", actor="main")
    assert claude_spend.summary(ledger, budget)["held_or_used_usd_estimated"] == pytest.approx(2.0)

    # settling records what ran (model, run reference) and the estimate used, once
    assert claude_spend.settle(
        ledger, budget, l01, used_usd=1.1, model="claude-test-1", run_ref="loop:L01:r1", actor="main"
    )
    assert not claude_spend.settle(
        ledger, budget, l01, used_usd=1.1, model="claude-test-1", run_ref="loop:L01:r1", actor="main"
    )
    s = claude_spend.summary(ledger, budget)
    assert s["held_or_used_usd_estimated"] == pytest.approx(1.9) and s["within_cap"] is True
    assert s["runs"] == [
        {
            "label": "L01-experiment-loop",
            "model": "claude-test-1",
            "run_ref": "loop:L01:r1",
            "used_usd_estimated": 1.1,
            "cost_known": True,
        }
    ]
    assert "not billed" in s["note"]

    # the 0.1 that was not used is free again; a hold that never ran is released and can be reused
    freed = claude_spend.reserve(ledger, budget, label="retry", estimate_usd=0.1, key="k5", actor="main")
    assert claude_spend.release(ledger, budget, freed, reason="did not start", actor="main") == "released"
    again = claude_spend.reserve(ledger, budget, label="retry", estimate_usd=0.1, key="k6", actor="main")
    assert again.reservation.reservation_id != freed.reservation.reservation_id

    # a run whose cost is unknown poisons paid reservations until an operator records it
    claude_spend.release(ledger, budget, again, reason="unused", actor="main")
    claude_spend.settle(
        ledger, budget, l03, used_usd=None, model="claude-test-1", run_ref="loop:L03:r1", actor="main"
    )
    after = claude_spend.summary(ledger, budget)
    assert after["unknown_cost"] == ["llm_usd_estimated"] and after["runs"][-1]["cost_known"] is False
    with pytest.raises(claude_spend.SpendRefused, match="unknown"):
        claude_spend.reserve(ledger, budget, label="more", estimate_usd=0.01, key="k7", actor="main")

    # refusals and holds are in the audit log; no prompt or transcript is
    events = [e for e in ledger.events() if e["entity"] == "claude_spend"]
    assert {e["kind"] for e in events} >= {"refused", "reserved", "settled", "released"}
    blob = json.dumps(events)
    assert "prompt" not in blob and "transcript" not in blob
    assert ledger.verify_chain() == []

    # the kill switch refuses new holds too
    budget2 = Budget(ledger)
    budget2.set_flag(STOP_FLAG, "1", actor="operator", reason="stop")
    with pytest.raises(claude_spend.SpendRefused, match="kill switch"):
        claude_spend.reserve(ledger, budget2, label="k", estimate_usd=0.01, key="k8", actor="main")


# ------------------------------------------------------------------------------------------- CLI


def test_report_cli_commands_work_on_a_project_and_refuse_what_they_must(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from mlops_factory.report.cli import report_app

    proj = tmp_path / "proj"
    (proj / "docs" / "dev" / "plan").mkdir(parents=True)
    (proj / "docs" / "dev" / "plan" / "traceability.md").write_text(
        "| 要求 | 主実装 | 受入証拠 |\n|---|---|---|\n| Alpha | A01 | proof |\n", encoding="utf-8"
    )
    (proj / "pyproject.toml").write_text('[project]\nname="p"\n[tool.mlops-factory]\nroot = true\n')
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(proj))
    runner = CliRunner()

    res = runner.invoke(report_app, ["coverage", "--json"])
    assert res.exit_code == 0, res.output
    cov = json.loads(res.output)
    alpha = next(r for r in cov["rows"] if r["requirement"] == "Alpha")
    assert alpha["status"] == "not_done" and "A01 is not defined" in alpha["reasons"][0]
    assert runner.invoke(report_app, ["coverage", "--strict"]).exit_code == 1  # not everything is verified

    out = proj / "report.md"
    res = runner.invoke(report_app, ["render", "--out", str(out), "--cards-dir", str(proj / "cards")])
    assert res.exit_code == 0, res.output
    text = out.read_text()
    assert NOT_RUN in text and "この報告は全要求の完了を示さない" in text
    for lim in MANDATORY_LIMITS:
        assert lim.text in text

    # a recorded state is shown without running anything; an agent's approval is refused
    status = runner.invoke(report_app, ["case", "--case", "nlp_demo", "--status"])
    assert json.loads(status.output)["state"] == "incomplete" and status.exit_code == 1
    refused = runner.invoke(
        report_app, ["case", "--case", "nlp_demo", "--approve", "demo", "--by", "claude", "--role", "agent"]
    )
    assert refused.exit_code == 1 and "cannot approve" in refused.output
    assert runner.invoke(report_app, ["case", "--case", "nlp_demo", "--approve", "demo"]).exit_code == 64
