"""H05: the failure taxonomy, bounded traces, real failures as regressions, harness vs model.

Signals come from the real components (the H04 development loop driven by the scripted fake Claude
on the `testing.kits.loops` project, the H02 adapter and hook, the W01 ledger and W03 budget, the D02
leakage gate, the G01 gate on synthetic arrays with the committed anomaly contract). No service is
contacted, nothing here is performance evidence.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from pydantic import ValidationError

from mlops_factory.approval.tokens import register_actor
from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_file
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.contracts import DataContract, EvaluationContract
from mlops_factory.contracts.demo_contracts import DataContractV2, EvaluationContractV2
from mlops_factory.contracts.manifests import EvaluationReport, FailureClass, MetricResult
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.budget import Budget, BudgetDenied
from mlops_factory.control.ledger import Job, Ledger
from mlops_factory.data.validate import LeakageError, check_feature_columns
from mlops_factory.evaluation import acceptance
from mlops_factory.evaluation.gate import GateInputs, evaluate_gate
from mlops_factory.evaluation.intake import EvaluationRefused
from mlops_factory.harness import claude_adapter as ca
from mlops_factory.harness import hooks
from mlops_factory.harness import trace as tr
from mlops_factory.harness.evidence import latest_evidence
from mlops_factory.harness.failures import (
    KINDS,
    RECORDED,
    RULES,
    Classification,
    RecordedFailure,
    Signal,
    UnclassifiedFailure,
    classify,
    classify_gate,
    classify_report,
    failure_signal,
    has_token,
    hook_signal,
    job_signal,
    loop_failures,
    loop_outcome,
    node_problems,
    registry_problems,
    run_problems,
    signal_from_exception,
    summarize,
)
from mlops_factory.interfaces.evaluation import GateResult, save_report
from mlops_factory.loops import store
from mlops_factory.loops.dev import DevLoopResult, run_loop
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits import loops as tk

REPO = Path(__file__).resolve().parents[2]
SMS = "WINNER claim your prize call 555-0100 now"
SECRET = "sk-h05trace00secret00value"
NO_HOOKS = json.dumps({"permissions": {"allow": ["Bash(*)"]}, "hooks": {}}) + "\n"


# --------------------------------------------------------------------------- helpers


@pytest.fixture(autouse=True)
def _outside_agent_sessions() -> Iterator[None]:
    """A person's decisions refuse inside an agent session (G05); the tests may run in one."""
    with pytest.MonkeyPatch.context() as outside:  # its own: a test's `monkeypatch.undo()` keeps it
        for var, _ in ENV_REFUSALS:
            outside.delenv(var, raising=False)
        yield


def _loop(
    tmp_path: Path, steps: list[dict[str, Any]], *, sms_param: bool = False
) -> tuple[Path, DevLoopResult, str]:
    root = tk.make_project(tmp_path)
    if sms_param:  # an SMS text as a parametrize id, as in H04 review fix #6
        t = root / "tests/test_t.py"
        t.write_text(
            t.read_text()
            .replace(
                "def test_a():\n    assert _core().a() == 1, MARK",
                f'@pytest.mark.parametrize("sms", ["{SMS}"])\n'
                "def test_a(sms):\n    assert _core().a() == 1, MARK",
            )
            .replace("import sys\n", "import sys\n\nimport pytest\n", 1)
        )
    shim = tk.fake_claude(tmp_path, steps)
    return root, run_loop(root, "T01", tk.config(shim)), shim


def _view(root: Path, loop_id: str | None) -> store.LoopView:
    assert loop_id is not None
    with Ledger(FactoryPaths(root).control_db) as led:
        return store.fold(led, loop_id)


def _contracts() -> tuple[EvaluationContract, DataContract]:
    # the contracts of the case are the v2 versions (ADR-0086, V15); the v1 model refuses the `_demo` ids
    ev = load_document(REPO / "contracts/cases/anomaly_demo/evaluation.yaml", expect=EvaluationContractV2)
    data = load_document(REPO / "contracts/cases/anomaly_demo/data.yaml", expect=DataContractV2)
    assert isinstance(ev, EvaluationContractV2) and isinstance(data, DataContractV2)
    return ev, data


def _gate(kind: str) -> GateResult:
    """The G01 gate with the committed anomaly contract (fewer resamples) on synthetic scores.
    `below_floor`: an initial candidate (no baseline) under a raised absolute floor."""
    ev, _ = _contracts()
    doc = ev.model_dump(mode="json")
    doc["ci"]["resamples"] = 200
    if kind == "below_floor":
        doc["absolute_floor"] = 0.9
    contract = EvaluationContractV2.model_validate(doc)
    rng = np.random.default_rng(5)
    y = np.r_[np.ones(300), np.zeros(1700)].astype(int)
    noise = rng.normal(size=len(y))
    base = 1.0 * y + noise
    if kind == "below_floor":
        return evaluate_gate(contract, GateInputs(y, 0.3 * y + noise, None))
    candidate = {"worse": 0.3 * y + noise, "same": base.copy()}[kind]
    return evaluate_gate(contract, GateInputs(y, candidate, base))


def _store_report(paths: FactoryPaths, gate: GateResult, tag: str) -> str:
    """A G01 verdict stored as an evaluation report in the project's report store. It was not
    produced by an admitted G02 evaluation, so the real `evidence_problems` finds it not current."""
    ev, _ = _contracts()
    metrics = [
        MetricResult(name=c.metric, value=c.candidate.value, ci_low=c.candidate.ci_low, n=c.candidate.n)
        for c in gate.comparisons
    ] or [MetricResult(name="average_precision", value=None, n=0)]
    report = EvaluationReport(
        schema_version="factory.evaluation/v1",
        candidate=digest_bytes(f"candidate {tag}".encode()),
        evaluation_contract=ev.content_digest(),
        evaluator=digest_bytes(b"h05 evaluator"),
        data_manifest=digest_bytes(b"h05 data manifest"),
        predictions=digest_bytes(f"predictions {tag}".encode()),
        baseline_candidate=None if tag.startswith("initial") else digest_bytes(b"h05 baseline"),
        metrics=metrics,
        verdict=gate.verdict,
        reasons=list(gate.reasons),
        isolation="native_logical",
        created_at=datetime(2026, 11, 15, tzinfo=UTC),
    )
    return save_report(paths, report)


def _g02_finds_current(monkeypatch: pytest.MonkeyPatch, current: Iterable[str]) -> None:
    """Stand-in for an admitted G02 evaluation: G02's `evidence_problems` reports nothing for the
    given report digests and stays the real check for every other report. Producing a really current
    report needs a trained candidate and a full acceptance run (minutes); G02's own tests
    (test_x19_evaluator_tamper.py, test_acceptance.py) cover that path."""
    real, ok = acceptance.evidence_problems, set(current)

    def problems(paths: FactoryPaths, digest: str, **kw: Any) -> list[str]:
        return [] if digest in ok else real(paths, digest, **kw)

    monkeypatch.setattr(acceptance, "evidence_problems", problems)


def _job(led: Ledger, key: str, end: str, failure_class: str | None, **fields: Any) -> Job:
    job, _ = led.submit_job(
        "pipeline.repro",
        key,
        {"case": "anomaly_demo", "profile": "lite"},
        actor="h05-test",
        case_id="anomaly_demo",
        request_id="req-h05",
    )
    for state in ("reserved", "running") if end != "lost" else ("reserved",):
        job = led.transition(job.job_id, state, expected_version=job.version, actor="h05-test")
    return led.transition(
        job.job_id,
        end,
        expected_version=job.version,
        actor="h05-test",
        reason="h05",
        **({"failure_class": failure_class} if failure_class else {}),
        **fields,
    )


def _refused_call() -> ca.ClaudeResult:
    """The adapter refuses a bypass permission mode before it starts anything."""
    cap = ca.CliCapabilities("claude", "2.0.0 (fixture)", frozenset(ca.REQUIRED_FLAGS))
    req = ca.ClaudeRequest(prompt="x", output_schema={"type": "object"}, permission_mode="bypassPermissions")
    return ca.run(cap, req)


def _hook_denial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any] | None:
    proj = tmp_path / "hookproj"
    (proj / ".factory" / "runtime").mkdir(parents=True)
    (proj / "pyproject.toml").write_text('[project]\nname = "p"\n[tool.mlops-factory]\nroot = true\n')
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(proj))
    monkeypatch.delenv(hooks.REENTRY_ENV, raising=False)
    payload = {
        "tool_name": "Write",
        "tool_input": {"file_path": ".factory/evidence/B01/forged.json"},
        "cwd": str(proj),
    }
    out: dict[str, Any] | None = hooks.handle("PreToolUse", payload)[1]
    return out


# --------------------------------------------------------------------------- H05-S1


@pytest.mark.timeout(300)
def test_failure_taxonomy_classifies_seven_kinds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # a development loop: a wrong implementation fails its scenario, then Claude asks a question
    root, res, _shim = _loop(
        tmp_path,
        [
            {"write": {"src/impl/core.py": tk.core(wrong="a")}},
            {"report": {"status": "needs_human", "summary": "unclear", "question": "which a?"}},
        ],
    )
    assert (res.state, res.reason) == ("waiting_human", "spec_unclear"), res
    view = _view(root, res.loop_id)
    (scenario_failure,) = loop_failures(view)
    question = loop_outcome(view)
    assert question is not None

    # D02: a forbidden column used as a feature
    _, data_contract = _contracts()
    with pytest.raises(LeakageError) as leak:
        check_feature_columns(["Air temperature [K]", data_contract.forbidden_features[0]], data_contract)
    # H02: the Claude CLI is not installed
    with pytest.raises(ca.AdapterError) as missing:
        ca.probe(str(tmp_path / "no-such-claude"))
    # W03: a reservation beyond its budget
    with Ledger(tmp_path / "budget.sqlite") as led:
        budget = Budget(led)
        budget.set_limits("trial:h05", {"wall_seconds": 60.0}, source="h05-test")
        with pytest.raises(BudgetDenied) as denied:
            budget.reserve(["trial:h05"], {"wall_seconds": 120.0}, key="h05-over", actor="h05-test")
    # G01: a candidate no better than the baseline (dev-side gate)
    same = _gate("same")
    assert same.verdict == "inconclusive"
    # H02: the adapter refuses a bypass permission mode; the hook refuses a write to the evidence
    refused = _refused_call()
    assert not refused.ok and refused.error_class == "refused_request" and refused.argv == []
    deny = hook_signal(_hook_denial(tmp_path, monkeypatch))
    assert deny is not None

    got = {
        "spec_unclear": question,
        "data_violation": classify(signal_from_exception(leak.value)),
        "implementation_bug": scenario_failure,
        "dependency_environment": classify(signal_from_exception(missing.value)),
        "compute_resource": classify(signal_from_exception(denied.value)),
        "no_statistical_improvement": classify_gate(same),
        "policy_denied": classify(Signal("claude", str(refused.error_class))),
    }
    assert len(KINDS) == 7 and set(got) == set(KINDS)
    for kind, cls in got.items():
        assert cls is not None and cls.kind == kind, (kind, cls)
    assert classify(deny).kind == "policy_denied"
    # the rule that decided is named, and says what the failure is evidence about
    assert {k: (c.rule, c.subject) for k, c in got.items() if c is not None} == {
        "spec_unclear": ("dev_loop:pause:spec_unclear", "change"),
        "data_violation": ("data_check:leakage", "data"),
        "implementation_bug": ("dev_loop:failure:scenario", "change"),
        "dependency_environment": ("claude:cli_missing", "harness"),
        "compute_resource": ("budget:denied", "harness"),
        "no_statistical_improvement": ("evaluation_gate:no_clear_difference", "model"),
        "policy_denied": ("claude:refused_request", "harness"),
    }
    gate_cls = got["no_statistical_improvement"]
    # an in-memory (dev-side) verdict: a model outcome, but never acceptance evidence
    assert gate_cls is not None and (gate_cls.model_outcome, gate_cls.evidence) == (
        "no_improvement",
        "unverified",
    )
    assert gate_cls.report is None and not gate_cls.model_regression

    # deterministic, and fail closed: an unknown signal or a stop rule gets no guessed class
    assert classify(signal_from_exception(leak.value)) == got["data_violation"]
    with pytest.raises(UnclassifiedFailure, match="no rule"):
        classify(Signal("job", "flaky_gpu"))
    with pytest.raises(UnclassifiedFailure, match="stop rule"):
        classify(Signal("dev_loop", "pause:same_failure_twice"))
    # the kinds are the contract's failure classes; every run-level class maps onto one of them
    classes = get_args(FailureClass)
    assert set(KINDS) <= set(classes)
    assert {classify(Signal("job", c)).kind for c in classes} == set(KINDS)
    assert classify(Signal("job", "lost")).kind == "dependency_environment"
    assert classify(Signal("job", "timeout")).kind == "compute_resource"
    assert classify(Signal("job", "cancelled")).kind == "policy_denied"
    # an unexpected exception inside the Factory is its own bug
    assert classify(signal_from_exception(KeyError("x"))).rule == "runtime:exception"


# --------------------------------------------------------------------------- H05-S2


@pytest.mark.timeout(300)
def test_trace_is_bounded_and_carries_ids(tmp_path: Path) -> None:
    # a real loop whose failing test carries an SMS text as its parameter id and prints raw markers
    root, res, shim = _loop(tmp_path, [{"write": {"src/impl/core.py": tk.core(wrong="a")}}], sms_param=True)
    assert (res.state, res.reason) == ("waiting_human", "same_failure_twice"), res
    paths = FactoryPaths(root)
    logs = "".join(p.read_text() for p in (paths.evidence / "T01" / "logs").glob("*.log"))
    assert tk.RAW_MARKERS[0] in logs and SMS in logs  # the raw data existed in this run (positive control)
    found = latest_evidence(paths.evidence / "T01")
    assert found is not None
    ev_path, record = found
    eval_contract, data_contract = _contracts()
    candidate = digest_bytes(b"h05 candidate bundle")
    with Ledger(paths.control_db) as led:
        job = _job(
            led,
            "h05-trace",
            "failed",
            "compute_resource",
            exit_code=-9,
            result_json={"resources": {"wall_seconds": 3.5, "peak_rss_mib": 2100.0}},
        )
        trace = (
            tr.TraceBuilder(task="T01")
            .loop(led, str(res.loop_id))
            .job(job)
            .evaluation(
                _gate("worse"),
                candidate=candidate,
                contracts={
                    "evaluation": eval_contract.content_digest(),
                    "data": data_contract.content_digest(),
                },
            )
            .evidence(record, digest=digest_file(ev_path))
            .build()
        )
        created = next(e for e in tk.events(root, res.loop_id) if e["kind"] == "created")

    # the ids of the task, loop, request, job, contracts and candidate
    assert (trace.ids.task, trace.ids.loop, trace.ids.request) == ("T01", res.loop_id, "req-h05")
    assert trace.ids.jobs == [job.job_id] and trace.ids.candidates == [candidate]
    assert trace.ids.contracts == {
        "task": created["detail"]["task_spec_digest"],
        "evaluation": eval_contract.content_digest(),
        "data": data_contract.content_digest(),
    }
    assert record.task_spec_digest == trace.ids.contracts["task"]
    # what happened, classified: two scenario failures (with the loop's signatures), the job, the gate
    kinds = [(f.classification.rule, f.attempt) for f in trace.failures]
    assert kinds == [
        ("dev_loop:failure:scenario", 0),
        ("dev_loop:failure:scenario", 1),
        ("job:compute_resource", None),
        ("evaluation_gate:regressed", None),
    ]
    assert [f.signature for f in trace.failures[:2]] == [f["signature"] for f in res.failures]
    assert trace.outcome is not None and trace.outcome.rule == "dev_loop:failure:scenario"
    names = {s.name for s in trace.spans}
    assert {"created", "transition", "claude_started", "claude_result", "checks", "evidence"} <= names
    assert {"job", "evaluation_gate", "verify"} <= names
    items = [i for s in trace.spans for i in s.items]
    digest = hashlib.sha256(f"[{SMS}]".encode()).hexdigest()[:12]
    assert f"scenario:T01-S1:not_passed:tests/test_t.py::test_a[{digest}]" in items
    assert "command:pytest:exit_1" in items and "reason:regressed" in items

    # no raw data: no SMS text, row value, label, secret, log line, prompt or Claude text
    text = canonical_bytes(trace.model_dump(mode="python")).decode()
    fix_prompt = tk.calls(shim)[1]["prompt"]
    assert "Re-run the named checks" in fix_prompt  # what the loop told Claude stays out of the trace
    leaks = [
        *tk.RAW_MARKERS,
        SMS,
        "WINNER",
        "prize",
        "Traceback",
        "AssertionError",
        "Re-run the named checks",
    ]
    assert [m for m in leaks if m in text] == []
    assert len(text.encode()) <= tr.MAX_TRACE_BYTES

    # stored content-addressed; a changed file is refused
    path = tr.write_trace(paths, trace)
    assert tr.read_trace(path) == trace and path.stem == tr.trace_digest(trace).removeprefix("sha256:")
    path.write_text(path.read_text().replace('"items":', '"items" :', 1))
    assert tr.read_trace(path) == trace  # whitespace is not content
    body = json.loads(path.read_text())
    body["spans"][0]["seq"] = 999
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="does not match its digest"):
        tr.read_trace(path)

    # a flood: limits hold and what they removed is counted, never silently lost
    b = tr.TraceBuilder(task="T01")
    sig = digest_bytes(b"sig")
    events = []
    for i in range(5000):
        failure = {
            "kind": "scenario",
            "attempt": i,
            "signature": sig,
            # tokens without whitespace are the hard case: a raw node parameter, bare data tokens
            "items": [
                f"scenario:T01-S1:not passed:tests/t.py::test_a[{tk.RAW_MARKERS[0]}]",
                f"scenario:T01-S1:not passed:tests/t.py::test_b[{SMS} {i}]",
                "label=spam",
                tk.RAW_MARKERS[1],
            ]
            + [f"free text {SMS} label=spam row {k} " * 5 for k in range(47)],
        }
        detail: dict[str, Any] = {"failure": failure, "error": f"Traceback {SECRET} {SMS}"}
        detail |= {f"n{k}": float(k) for k in range(40)} | {f"d{k}": sig for k in range(30)}
        events.append(
            {
                "seq": i,
                "ts": "2026-11-15T00:00:00Z",
                "kind": "transition",
                "to_state": "fixing",
                "detail": detail,
            }
        )
    b.loop_events(events)
    for k in range(100):
        b.job_id(f"job-{k:016x}")
    for k in range(20):
        b.candidate(digest_bytes(f"cand {k}".encode())).contract(
            f"c{k}", digest_bytes(f"contract {k}".encode())
        )
    flood = b.build()
    assert b.build(created_at=flood.created_at) == flood  # building works on copies: nothing counted twice
    size = len(canonical_bytes(flood.model_dump(mode="python")))
    assert size <= tr.MAX_TRACE_BYTES
    assert len(flood.spans) <= tr.MAX_SPANS and [s.seq for s in flood.spans[: tr.HEAD_SPANS]] == list(
        range(8)
    )
    assert flood.spans[-1].seq == 4999  # the latest events are kept
    for s in flood.spans:
        assert len(s.items) <= tr.MAX_ITEMS and len(s.refs) <= tr.MAX_REFS and len(s.counts) <= tr.MAX_COUNTS
    assert len(flood.ids.jobs) == tr.MAX_JOBS and len(flood.ids.candidates) == tr.MAX_CANDIDATES
    assert len(flood.ids.contracts) == tr.MAX_CONTRACTS
    assert len(flood.failures) == tr.MAX_FAILURES and flood.failures[-1].attempt == 4999
    d = flood.dropped
    assert d["spans"] >= 5000 - tr.MAX_SPANS and d["jobs"] == 100 - tr.MAX_JOBS
    assert (d["candidates"], d["contracts"], d["failures"]) == (12, 12, 5000 - tr.MAX_FAILURES)
    assert d["items"] >= 5000 * (51 - tr.MAX_ITEMS) and d["counts"] > 0 and d["refs"] > 0
    flood_text = canonical_bytes(flood.model_dump(mode="python")).decode()
    flood_leaks = (*tk.RAW_MARKERS, SMS, "WINNER", "free text", "label=spam", SECRET, "Traceback")
    assert [m for m in flood_leaks if m in flood_text] == []
    raw_param = hashlib.sha256(f"[{tk.RAW_MARKERS[0]}]".encode()).hexdigest()[:12]
    assert tr.item(f"scenario:T01-S1:not passed:tests/t.py::test_a[{tk.RAW_MARKERS[0]}]") == (
        f"scenario:T01-S1:not_passed:tests/t.py::test_a[{raw_param}]"
    )
    assert tr.item("label=spam") == "#" + hashlib.sha256(b"label=spam").hexdigest()[:12]

    # the model itself refuses free text, unknown fields and anything over the limits
    now = "2026-11-15T00:00:00Z"

    def make(spans: list[dict[str, Any]]) -> tr.Trace:
        return tr.Trace.model_validate(
            {"schema_version": tr.TRACE_SCHEMA, "ids": {}, "spans": spans, "created_at": now}
        )

    assert make([{"seq": 0, "name": "event", "items": ["scenario:T01-S1:pass"]}]).spans[0].items == [
        "scenario:T01-S1:pass"
    ]
    for bad in (
        [{"seq": 0, "name": "event", "items": [SMS]}],
        [{"seq": 0, "name": "event", "items": ["label=spam"]}],
        [{"seq": 0, "name": "event", "items": ["check:label=spam"]}],
        [{"seq": 0, "name": "event", "message": "free text"}],
        [{"seq": 0, "name": "event", "code": "label:spam"}],
        [{"seq": 0, "name": "alice", "state": "done"}],
        [{"seq": 0, "name": "event", "counts": {"rows": float("nan")}}],
        [{"seq": i, "name": "event"} for i in range(tr.MAX_SPANS + 1)],
    ):
        with pytest.raises(ValidationError):
            make(bad)
    big = [
        {
            "seq": i,
            "name": "event",
            "items": ["file:src/" + "a" * 130 + ".py"] * tr.MAX_ITEMS,
            "refs": {f"r{k}_{'x' * 70}": sig for k in range(tr.MAX_REFS)},
            "counts": {f"c{k}_{'x' * 70}": 1.0 for k in range(tr.MAX_COUNTS)},
        }
        for i in range(tr.MAX_SPANS)
    ]
    with pytest.raises(ValidationError, match="bytes"):
        make(big)


# --------------------------------------------------------------------------- H05-S3


@pytest.mark.timeout(300)
def test_recorded_failures_have_regressions(tmp_path: Path) -> None:
    ids = [r.id for r in RECORDED]
    assert len(ids) >= 3 and {"H06-R2", "W01-R1", "H01-R1"} <= set(ids)
    classes = [r.classification() for r in RECORDED]
    assert len({c.kind for c in classes}) >= 3
    assert all(c.harness_failure and not c.model_regression for c in classes)  # the Factory's own
    # every entry holds statically: fix files and markers, documents and anchors, the ADR-0032 index,
    # and each regression node id exists in its test file, is not skipped and is linked to the failure
    assert registry_problems(REPO) == []
    # Running the registered regressions themselves belongs to their owner tasks and to the milestone
    # regression task (T02), not to this verify (ADR-0033): the operator runs them with
    # `factory failures check`. Here the run mechanism is checked on a temporary registry (below).

    # the checks detect what they claim to detect (a temporary project with known defects)
    (tmp_path / "tests").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(
        "import pytest\n\nCASES = ['c']\n\n\n"
        "def test_ok():\n    assert 1 + 1 == 2\n\n\n"
        "@pytest.mark.parametrize('p', ['a', 'b'])\ndef test_param(p):\n    assert p\n\n\n"
        "class TestK:\n    def test_m(self):\n        assert True\n\n\n"
        "def test_mentions():\n    # X01-R1: the reproduction\n    assert True\n\n\n"
        "def test_unlinked():\n    assert True\n\n\n"
        "@pytest.mark.skip(reason='x')\ndef test_skipped():\n    pass\n\n\n"
        "@pytest.mark.xfail\ndef test_xfail():\n    assert False\n\n\n"
        "@pytest.mark.network\ndef test_net():\n    pass\n\n\n"
        "@pytest.mark.parametrize('p', CASES)\ndef test_computed(p):\n    pass\n\n\n"
        "def helper():\n    pass\n"
    )
    (tmp_path / "docs" / "fix.md").write_text("X01-R1: fixed. Regression: test_ok, test_param, test_m.\n")
    (tmp_path / "src" / "fix.py").write_text("# X01-R1: re-check under the lock\n")
    good = RecordedFailure(
        id="X01-R1",
        title="t",
        observed=Signal("test", "assertion"),
        reproduction="r",
        cause="c",
        fix="f",
        fixed_in=(("src/fix.py", "re-check under the lock"),),
        regressions=(
            "tests/test_x.py::test_ok",
            "tests/test_x.py::test_param[a]",
            "tests/test_x.py::TestK::test_m",
            "tests/test_x.py::test_mentions",
        ),
        documented_in=(("docs/fix.md", "X01-R1"),),
    )
    index = "X01-R1 " + " ".join(good.regressions) + " tests/test_x.py::test_unlinked"
    (tmp_path / "docs" / "index.md").write_text(index)

    def problems(**change: Any) -> list[str]:
        changed: RecordedFailure = dataclasses.replace(good, **change)
        found: list[str] = registry_problems(tmp_path, [changed], index="docs/index.md")
        return found

    assert problems() == []
    cases: dict[str, tuple[dict[str, Any], str]] = {
        "invented node": ({"regressions": ("tests/test_x.py::test_invented",)}, "has no test test_invented"),
        "invented param": ({"regressions": ("tests/test_x.py::test_param[z]",)}, "[z] is not a parameter id"),
        "skipped": ({"regressions": ("tests/test_x.py::test_skipped",)}, "marked ['skip']"),
        "xfail": ({"regressions": ("tests/test_x.py::test_xfail",)}, "marked ['xfail']"),
        "network": ({"regressions": ("tests/test_x.py::test_net",)}, "marked ['network']"),
        "computed params": ({"regressions": ("tests/test_x.py::test_computed[c]",)}, "cannot be verified"),
        "not a test": ({"regressions": ("tests/test_x.py::helper",)}, "is not a test function"),
        "no such file": ({"regressions": ("tests/gone.py::test_ok",)}, "does not exist"),
        "not a node id": ({"regressions": ("test_ok",)}, "not a node id"),
        "unlinked": ({"regressions": ("tests/test_x.py::test_unlinked",)}, "is not linked"),
        "no regression": ({"regressions": ()}, "no regression test"),
        "doc anchor": ({"documented_in": (("docs/fix.md", "Y99-R9"),)}, "does not contain 'Y99-R9'"),
        "doc missing": ({"documented_in": (("docs/gone.md", "X01-R1"),)}, "docs/gone.md does not exist"),
        "undocumented": ({"documented_in": ()}, "the fix is not documented"),
        "fix marker": ({"fixed_in": (("src/fix.py", "another fix"),)}, "does not contain 'another fix'"),
        "fix missing": ({"fixed_in": (("src/gone.py", "x"),)}, "src/gone.py does not exist"),
        "bad id": ({"id": "x01-r1"}, "not <TASK>-R<n>"),
        "not indexed": ({"id": "X02-R1"}, "does not list the failure"),
        "unclassified": ({"observed": Signal("test", "cosmic_ray")}, "no rule for 'test:cosmic_ray'"),
        "no fix stated": ({"fix": " "}, "no fix"),
    }
    for name, (change, expected) in cases.items():
        found = problems(**change)
        assert any(expected in p for p in found), (name, found)
    assert any("duplicate id" in p for p in registry_problems(tmp_path, [good, good], index="docs/index.md"))
    assert node_problems(tmp_path, "tests/test_x.py::test_param") == []  # a prefix selects all params
    # running them agrees, and refuses what does not exist
    assert run_problems(tmp_path, [good], workers=0) == []
    missing = run_problems(
        tmp_path, [dataclasses.replace(good, regressions=("tests/test_x.py::test_gone",))], workers=0
    )
    assert any("not collected" in p for p in missing), missing

    # the run mechanism on a temporary registry of tiny fake tests: only `passed` is accepted
    (tmp_path / "tests" / "test_run.py").write_text(
        "import pytest\n\n\n"
        "@pytest.fixture\ndef broken():\n    raise RuntimeError('setup fails')\n\n\n"
        "def test_pass():\n    assert True\n\n\n"
        "def test_skip():\n    pytest.skip('skipped at run time')\n\n\n"
        "@pytest.mark.xfail(strict=True)\ndef test_xfail():\n    assert False\n\n\n"
        "@pytest.mark.xfail(strict=False)\ndef test_xpass():\n    assert True\n\n\n"
        "def test_fail():\n    assert False\n\n\n"
        "def test_error(broken):\n    assert True\n\n\n"
        "@pytest.mark.parametrize('p', [1, 2])\ndef test_params(p):\n    assert p == 1\n"
    )
    fake = {
        "tests/test_run.py::test_pass": None,
        "tests/test_run.py::test_skip": "skipped",
        "tests/test_run.py::test_xfail": "xfailed",
        "tests/test_run.py::test_xpass": "xpassed",
        "tests/test_run.py::test_fail": "failed",
        "tests/test_run.py::test_error": "error",
        "tests/test_run.py::test_params": None,  # selects [1] (passes) and [2] (fails)
        "tests/test_run.py::test_absent": "not collected (no such test, deselected or a skipped module)",
    }
    registry = [
        RecordedFailure("X09-R1", "t", Signal("test", "assertion"), "r", "c", "f", (), tuple(fake), ())
    ]
    want: dict[str, str] = {n: o for n, o in fake.items() if o} | {
        "tests/test_run.py::test_params[2]": "failed"
    }
    for workers in (0, 2):  # serially, and through pytest-xdist as `factory failures check` runs it
        ran = run_problems(tmp_path, registry, workers=workers)
        assert {p.split(": ", 1)[0]: p.split(": ", 1)[1] for p in ran} == want, (workers, ran)
    passing = ("tests/test_run.py::test_pass", "tests/test_run.py::test_params[1]")
    assert run_problems(tmp_path, [dataclasses.replace(registry[0], regressions=passing)], workers=2) == []


# --------------------------------------------------------------------------- H05-S4


@pytest.mark.timeout(300)
def test_harness_failures_are_not_model_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # X19 in a development loop: the hooks change during the call; the loop stops on it
    claim = {"status": "done", "summary": "implemented; all checks pass"}
    root, res, _shim = _loop(
        tmp_path,
        [{"write": {"src/impl/core.py": tk.core(), ".claude/settings.json": NO_HOOKS}, "report": claim}],
    )
    assert (res.state, res.reason) == ("waiting_human", "protected_changed"), res
    protected = loop_outcome(_view(root, res.loop_id))
    assert protected is not None
    paths = FactoryPaths(root)
    with Ledger(paths.control_db) as led:
        oom = _job(led, "h05-oom", "failed", "compute_resource", exit_code=-9)
        lost = _job(led, "h05-lost", "lost", "lost")
        crashed = _job(led, "h05-crash", "failed", "implementation_bug", exit_code=1)
        ok = _job(led, "h05-ok", "succeeded", None, exit_code=0)
        trace_builder = tr.TraceBuilder(task="T01").loop(led, str(res.loop_id)).job(oom).job(lost)
    assert job_signal(ok) is None
    with pytest.raises(ca.AdapterError) as missing:
        ca.probe(str(tmp_path / "no-such-claude"))
    worse, same = _gate("worse"), _gate("same")
    assert worse.verdict == "fail" and any(r.startswith("regressed:") for r in worse.reasons)
    # evaluation reports in the project's store. The stale one is checked by the real G02
    # `evidence_problems` (it was never admitted: not current, like evidence made stale by X19)
    stale_d = _store_report(paths, worse, "stale")
    drop_d, flat_d = _store_report(paths, worse, "drop"), _store_report(paths, same, "flat")
    stale = classify_report(paths, stale_d)
    assert stale is not None and (stale.subject, stale.kind, stale.evidence) == (
        "harness",
        "policy_denied",
        "stale",
    )
    assert "not_from_intake" in stale.problems and stale.model_outcome is None
    _g02_finds_current(monkeypatch, {drop_d, flat_d})
    # a failing acceptance-evaluation test inside a development loop is a failed change, not a model
    acceptance_test = {
        "kind": "scenario",
        "items": ["scenario:G02-S1:not passed:tests/integration/test_acceptance.py::test_x"],
    }
    harness_side = [
        protected,
        *[classify(sig) for sig in map(job_signal, (oom, lost, crashed)) if sig is not None],
        *[r.classification() for r in RECORDED],
        classify(signal_from_exception(missing.value)),
        classify(signal_from_exception(EvaluationRefused("evaluator_changed", "gate.py differs"))),
        classify(signal_from_exception(EvaluationRefused("holdout_limit", "10 used"))),
        stale,  # a regression on stale evidence
        classify(failure_signal(acceptance_test)),
    ]
    records = [c for c in harness_side if c is not None]
    assert len(records) == len(harness_side)
    zero = dict.fromkeys(("regressed", "below_floor", "no_improvement", "inconclusive"), 0)
    alone = summarize(records, paths=paths)
    assert alone.model_regressions == 0 and alone.model_performance == zero and alone.unverified == zero
    assert sum(alone.by_subject["model"].values()) == 0
    assert alone.harness_failures == len(records) - 1  # all but the failed change
    assert alone.by_subject["change"]["implementation_bug"] == 1
    assert (alone.unclassified, alone.inconsistent, alone.duplicates) == (0, 0, 0)

    # a dev-side gate in memory: a model outcome, but unverified
    dev = classify_gate(worse)
    # the genuine model outcomes: verdicts derived from current acceptance reports
    drop, flat = classify_report(paths, drop_d), classify_report(paths, flat_d)
    assert drop is not None and flat is not None and drop.model_regression and not flat.model_regression
    assert dev is not None and not dev.model_regression
    both = summarize([*records, dev, drop, flat], paths=paths)
    assert both.model_regressions == 1 and both.model_performance["no_improvement"] == 1
    assert both.unverified["regressed"] == 1  # the dev gate
    assert both.harness_failures == alone.harness_failures  # neither side moves the other
    assert both.model_performance == summarize([drop, flat], paths=paths).model_performance
    # without the project's report store nothing can be verified
    unchecked = summarize([drop, flat])
    assert unchecked.model_regressions == 0 and unchecked.unverified["regressed"] == 1

    # no harness signal in the whole table can become a model outcome, whatever evidence it claims
    for key, rule in RULES.items():
        source, code = key.split(":", 1)
        if source == "evaluation_gate":
            continue
        assert rule.outcome is None, key
        for evidence in ("current", "stale", "unverified", None):
            cls = classify(Signal(source, code, evidence=evidence))  # type: ignore[arg-type]
            assert cls.model_outcome is None and not cls.model_regression and cls.report is None, key
    # a record cannot claim a model regression for a harness signal ...
    with pytest.raises(ValidationError, match="model outcome"):
        Classification(
            kind="no_statistical_improvement",
            subject="model",
            source="job",
            code="compute_resource",
            rule="job:compute_resource",
            model_outcome="regressed",
            evidence="current",
        )
    # ... and a stored record edited to another subject is counted as the table says
    edited = Classification.model_validate({**records[1].model_dump(), "subject": "model"})
    recount = summarize([edited], paths=paths)
    assert (recount.inconsistent, recount.harness_failures, recount.model_regressions) == (1, 1, 0)
    assert summarize([edited.model_copy(update={"code": "unheard_of"})]).unclassified == 1

    # a trace only names the reports: the counts come from the report store, not from the trace
    trace = (
        trace_builder.report(paths, stale_d)
        .report(paths, drop_d)
        .evaluation(worse, candidate=digest_bytes(b"c1"), contracts={})
        .build()
    )
    stored = tr.read_trace(tr.write_trace(paths, trace))
    from_trace = [f.classification for f in stored.failures] + ([stored.outcome] if stored.outcome else [])
    counted = summarize(from_trace, paths=paths)
    assert counted.model_regressions == 1 and counted.unverified["regressed"] == 1
    assert counted.harness_failures == 4  # oom, lost, the stale report, the protected change
    assert summarize(from_trace).model_regressions == 0  # nothing to verify against
    assert {f.classification.rule for f in stored.failures} == {
        "job:compute_resource",
        "job:lost",
        "evaluation_gate:regressed:stale_evidence",
        "evaluation_gate:regressed",
    }
    assert stored.outcome is not None and stored.outcome.rule == "dev_loop:pause:protected_changed"


# --------------------------------------------------------------------------- review fixes (H05 review)


def test_review1_model_outcomes_come_only_from_stored_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #1: a stored record's `evidence` was trusted: a stale X19 verdict edited to `current`
    counted as a model regression, a real one edited to `dev` was hidden, an edited trace re-saved
    under its new digest was accepted, and a dev gate with `evidence_problems=[]` counted."""
    paths = FactoryPaths(tmp_path / "proj")
    worse = _gate("worse")
    stale_d, cur_d = _store_report(paths, worse, "stale"), _store_report(paths, worse, "current")
    _g02_finds_current(monkeypatch, {cur_d})
    stale, cur = classify_report(paths, stale_d), classify_report(paths, cur_d)
    assert stale is not None and cur is not None
    assert (stale.evidence, stale.subject, stale.report) == ("stale", "harness", stale_d) and stale.problems
    assert (cur.evidence, cur.report, cur.model_regression) == ("current", cur_d, True)

    # a caller cannot state current evidence, and the model refuses inconsistent evidence
    with pytest.raises(UnclassifiedFailure, match="derived from a stored evaluation report"):
        classify(Signal("evaluation_gate", "regressed", evidence="current"))
    for bad in (
        {**stale.model_dump(), "evidence": "current"},  # its problems are still listed
        {**cur.model_dump(), "problems": ["evaluator_changed"]},
        {**cur.model_dump(), "report": None},
        {**cur.model_dump(), "evidence": "unverified"},
    ):
        with pytest.raises(ValidationError):
            Classification.model_validate(bad)

    # a stale record edited to look current in every field is re-derived from its report: stale
    forged = Classification.model_validate({**cur.model_dump(), "report": stale_d})
    s = summarize([forged], paths=paths)
    assert (s.model_regressions, s.harness_failures, s.inconsistent) == (0, 1, 1)
    # a real regression edited to look stale (or harmless) still counts through its report
    hidden = Classification.model_validate(
        {
            **cur.model_dump(),
            "kind": "policy_denied",
            "subject": "harness",
            "rule": "evaluation_gate:regressed:stale_evidence",
            "model_outcome": None,
            "evidence": "stale",
            "problems": ["evaluator_changed"],
        }
    )
    s = summarize([hidden], paths=paths)
    assert (s.model_regressions, s.harness_failures, s.inconsistent) == (1, 0, 1)
    # without its report a record is only an unverified claim
    s = summarize(
        [Classification.model_validate({**cur.model_dump(), "report": None, "evidence": "unverified"})]
    )
    assert (s.model_regressions, s.unverified["regressed"]) == (0, 1)
    # a dev gate never counts as acceptance; one report counts once; an unknown report is refused
    dev = classify_gate(worse)
    assert dev is not None and summarize([dev], paths=paths).model_regressions == 0
    s = summarize([cur, cur], paths=paths)
    assert (s.model_regressions, s.duplicates) == (1, 1)
    gone = summarize([cur.model_copy(update={"report": digest_bytes(b"no such report")})], paths=paths)
    assert gone.model_regressions == 0 and gone.by_subject["harness"]["implementation_bug"] == 1

    # an edited trace re-saved under its recomputed digest: the store decides, not the trace
    t = tr.TraceBuilder(task="T01").report(paths, stale_d).build()
    body = json.loads(tr.write_trace(paths, t).read_text())
    c = body["failures"][0]["classification"]
    c.update(
        kind="no_statistical_improvement",
        subject="model",
        rule="evaluation_gate:regressed",
        model_outcome="regressed",
        evidence="current",
        problems=[],
    )
    resaved = tr.read_trace(tr.write_trace(paths, tr.Trace.model_validate(body)))
    s = summarize([f.classification for f in resaved.failures], paths=paths)
    assert (s.model_regressions, s.harness_failures, s.inconsistent) == (0, 1, 1)
    c["report"] = None  # a current claim without its report is refused outright
    with pytest.raises(ValidationError):
        tr.Trace.model_validate(body)


def test_review2_regressions_that_never_run_are_refused(tmp_path: Path) -> None:
    """Review #2: the static check passed regressions that never run (a skip in the body, aliased
    marks, `pytest.param(..., marks=skip)`, annotated/augmented/class `pytestmark`, duplicates)."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_y.py").write_text(
        "import pytest\nfrom pytest import mark\nskip = pytest.mark.skip\n\n\n"
        "def test_ok():\n    assert True\n\n\n"
        "def test_runtime_skip():\n    pytest.skip('never runs')\n\n\n"
        "@skip\ndef test_alias_skip():\n    assert False\n\n\n"
        "@mark.xfail\ndef test_from_import_xfail():\n    assert False\n\n\n"
        "@pytest.mark.xfail(strict=False)\ndef test_xpass():\n    assert True\n\n\n"
        "@pytest.mark.parametrize('p', [pytest.param('a', marks=pytest.mark.skip), 'b'])\n"
        "def test_param_skip(p):\n    assert True\n\n\n"
        "def test_dup():\n    assert True\n\n\n"
        "@pytest.mark.skip\ndef test_dup():\n    assert False\n\n\n"
        "def test_fails():\n    assert False\n"
    )
    (tmp_path / "tests" / "test_z.py").write_text(
        "import pytest\npytestmark: list = [pytest.mark.skip(reason='annotated')]\n\n\n"
        "def test_ann():\n    assert True\n"
    )
    (tmp_path / "tests" / "test_w.py").write_text(
        "import pytest\npytest.skip('module skipped', allow_module_level=True)\n\n\n"
        "def test_mod():\n    assert True\n"
    )
    (tmp_path / "tests" / "test_c.py").write_text(
        "import pytest\npytestmark = []\npytestmark += [pytest.mark.skip(reason='aug')]\n\n\n"
        "class TestK:\n    pytestmark = pytest.mark.xfail(reason='class body')\n\n"
        "    def test_m(self):\n        assert False\n\n\n"
        "def test_f():\n    assert True\n"
    )
    static = {
        "tests/test_y.py::test_runtime_skip": "calls ['pytest.skip']",
        "tests/test_y.py::test_alias_skip": "marked ['skip']",
        "tests/test_y.py::test_from_import_xfail": "marked ['xfail']",
        "tests/test_y.py::test_xpass": "marked ['xfail']",
        "tests/test_y.py::test_param_skip[a]": "marked ['skip']",
        "tests/test_y.py::test_param_skip": "marked ['skip']",
        "tests/test_y.py::test_dup": "defined 2 times",
        "tests/test_z.py::test_ann": "marked ['skip']",
        "tests/test_w.py::test_mod": "the module calls ['pytest.skip']",
        "tests/test_c.py::TestK::test_m": "'xfail'",
        "tests/test_c.py::test_f": "marked ['skip']",
    }
    for node, expected in static.items():
        found = node_problems(tmp_path, node)
        assert any(expected in p for p in found), (node, found)
    assert node_problems(tmp_path, "tests/test_y.py::test_ok") == []
    assert node_problems(tmp_path, "tests/test_y.py::test_param_skip[b]") == []

    # the run is the check that decides: every outcome other than `passed` is a problem
    nodes = (
        *static,
        "tests/test_y.py::test_ok",
        "tests/test_y.py::test_param_skip[b]",
        "tests/test_y.py::test_fails",
    )
    rec = RecordedFailure("X01-R1", "t", Signal("test", "assertion"), "r", "c", "f", (), tuple(nodes), ())
    ran = {p.split(": ", 1)[0]: p.split(": ", 1)[1] for p in run_problems(tmp_path, [rec], workers=0)}
    assert ran == {
        "tests/test_y.py::test_runtime_skip": "skipped",
        "tests/test_y.py::test_alias_skip": "skipped",
        "tests/test_y.py::test_from_import_xfail": "xfailed",
        "tests/test_y.py::test_xpass": "xpassed",
        "tests/test_y.py::test_param_skip[a]": "skipped",
        "tests/test_y.py::test_dup": "skipped",
        "tests/test_z.py::test_ann": "skipped",
        "tests/test_w.py::test_mod": "not collected (no such test, deselected or a skipped module)",
        "tests/test_c.py::TestK::test_m": "skipped",
        "tests/test_c.py::test_f": "skipped",
        "tests/test_y.py::test_fails": "failed",
    }


@pytest.mark.timeout(300)
def test_review3_human_free_text_never_enters_a_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #3: a person's `human-resume`/`abandon` reason became a span code."""
    from mlops_factory.loops.dev import abandon, human_resume
    from mlops_factory.loops.prompt import plain

    asks = [{"report": {"status": "needs_human", "summary": "unclear", "question": "which a?"}}]
    root, res, shim = _loop(tmp_path, asks)
    assert res.reason == "spec_unclear", res
    texts = ["card:4111-1111-1111-1111", "sms:winner-claim-your-prize-call-555-0100-now"]
    alice = register_actor(FactoryPaths(root), "alice.smith", Role.factory_admin)
    human_resume(root, "T01", token=alice, reason=texts[0])
    assert run_loop(root, "T01", tk.config(shim)).reason == "spec_unclear"  # asks again
    abandon(root, "T01", token=alice, reason=texts[1])
    with Ledger(FactoryPaths(root).control_db) as led:
        trace = tr.TraceBuilder(task="T01").loop(led, str(res.loop_id)).build()
    text = canonical_bytes(trace.model_dump(mode="python")).decode()
    assert [m for m in ("4111", "alice", "winner", "555-0100", "card:") if m in text] == []
    reason_refs = {sp.refs["reason_text"] for sp in trace.spans if "reason_text" in sp.refs}
    assert reason_refs == {digest_bytes(plain(t, 300).encode()) for t in texts}  # digested only
    assert all(sp.code is None or sp.code in tr.SPAN_CODES for sp in trace.spans)
    assert [sp.code for sp in trace.spans if sp.name == "human_resume"] == ["spec_unclear"]  # what it decided
    assert [sp.state for sp in trace.spans][-1] == "abandoned"
    # the reviewer's shape: free text in `reason` that looks like a code is not one either
    b = tr.TraceBuilder(task="T01")
    for i, reason in enumerate(["label:spam", "alice.smith", "kill_switch"]):
        b.loop_events(
            [{"seq": i, "kind": "transition", "to_state": "abandoned", "detail": {"reason": reason}}]
        )
    assert [sp.code for sp in b.build().spans] == [None, None, "kill_switch"]


def test_review4_items_keep_only_their_grammar() -> None:
    """Review #4: known-prefix items kept raw tokens (`check:label=spam`, a parameter without `::`,
    `claude:hunter2password`)."""
    raw = {
        "check:label=spam": ("label", "spam"),
        "scenario:T01-S1:not passed:tests/t.py[WINNER-claim-555-0100]": ("WINNER", "555-0100"),
        "scenario:S1[y=1,amount=99.5]:pass": ("y=1", "99.5"),
        "file:data/raw/WINNER_claim_prize_555-0100.txt": ("WINNER", "555-0100"),
        "ref:sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAA": ("sk-ant", "AAAA"),
        "ref:ghp_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA": ("ghp_", "AAAA"),
        "claude:hunter2password": ("hunter2",),
        "command:label=spam:exit 0": ("label", "spam"),
        "file:tests/test_x.py:extra=1": ("extra",),
        "evidence:card_4111_1111": ("4111",),
        "ty:src/impl/core.py:label=spam": ("label", "spam"),
        "ty:RAW-SMS-7f3a": ("RAW-SMS",),
        "scenario:T01-S1:pass:tests/t.py::test_a[RAW-SMS-7f3a]": ("RAW-SMS",),
    }
    for value, tokens in raw.items():
        out = tr.item(value)
        assert tr.item(out) == out and not any(t in out for t in tokens), (value, out)
    kept = [
        "scenario:T01-S1:not_passed:tests/test_t.py::test_a[0123456789ab]",
        "command:pytest:exit_1",
        "check:ruff-lint:exit_0",
        "ruff-lint:src/impl/core.py:F401",
        "mypy:src/impl/core.py:arg-type",
        # the type check since I11: ty's rule names (the longest has 50 characters), a missing configuration
        "ty:src/impl/core.py:invalid-return-type",
        "ty:src/impl/core.py:invalid-implicit-return-in-function-with-stub-body",
        "ty:no_config",
        "mypy:no_config",
        "ty:exit_1",
        # every alternative of an item's size is tried (I11 review: these were digested)
        "ruff-format:exit_127",
        "ruff-format:unspecified",
        "ruff-lint:unspecified",
        "protected:hooks:.claude/settings.json",
        "ref:.factory/evidence/T01/verify-20261115T000000Z-abcd1234.json",
        "outside_allowed_paths:CLAUDE.md",
        "reason:regressed",
        "evidence:not_from_intake",
        "claude:timeout",
        "case:anomaly_demo",
        "operation:pipeline.repro",
        "scenario:none",
    ]
    for value in kept:
        assert tr.item(value) == value, value
    assert tr.item("command:pytest:exit 1") == "command:pytest:exit_1"
    assert tr.item("scenario:T01-S1:not passed:tests/t.py::TestK::test_m") == (
        "scenario:T01-S1:not_passed:tests/t.py::TestK::test_m"
    )


def _raised_g02_codes() -> set[str]:
    """Every reason G02 raises in `EvaluationRefused` (and its subclasses) or reports from
    `evidence_problems`, read from the source of evaluation/acceptance.py and intake.py."""
    subclasses = {
        "IntakeConflict": "conflict",
        "EvaluationInProgress": "in_progress",
        "LeaseLost": "lease_lost",
    }

    def consts(node: ast.AST) -> set[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value}
        if isinstance(node, ast.BoolOp):
            return set().union(*(consts(v) for v in node.values))
        if isinstance(node, ast.IfExp):
            return consts(node.body) | consts(node.orelse)
        return set()

    found: set[str] = set()
    for rel in ("src/mlops_factory/evaluation/acceptance.py", "src/mlops_factory/evaluation/intake.py"):
        tree = ast.parse((REPO / rel).read_text())
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            for call in [n for n in ast.walk(fn) if isinstance(n, ast.Call)]:
                name = getattr(call.func, "id", getattr(call.func, "attr", ""))
                if name in subclasses:
                    found.add(subclasses[name])
                elif name == "EvaluationRefused" and call.args:
                    arg, got = call.args[0], consts(call.args[0])
                    if isinstance(arg, ast.Name):  # a local, or a parameter given at the call sites
                        for a in ast.walk(fn):
                            if isinstance(a, ast.Assign) and any(
                                getattr(t, "id", "") == arg.id for t in a.targets
                            ):
                                got |= consts(a.value)
                        for site in [n for n in ast.walk(tree) if isinstance(n, ast.Call)]:
                            if getattr(site.func, "id", "") == fn.name:
                                got |= {
                                    c for kw in site.keywords if kw.arg == arg.id for c in consts(kw.value)
                                }
                    assert got, f"{rel}:{call.lineno}: an EvaluationRefused reason the test cannot resolve"
                    found |= got
                elif (
                    name == "append" and fn.name in ("evidence_problems", "_contract_problems") and call.args
                ):
                    a = call.args[0]
                    first = a.values[0] if isinstance(a, ast.JoinedStr) and a.values else a
                    if (
                        isinstance(first, ast.Constant)
                        and isinstance(first.value, str)
                        and ":" in first.value
                    ):
                        found.add(first.value.split(":", 1)[0])
    return found


def test_review5_every_g02_refusal_code_is_classified() -> None:
    """Review #5: real G02 refusal codes (`predictor_error`, `candidate_mismatch`, `contract_mismatch`,
    the fallback `refused`) were missing from the table."""
    raised = _raised_g02_codes()
    assert {
        "predictor_error",
        "candidate_mismatch",
        "contract_mismatch",
        "refused",
        "non_default_loader",
    } <= raised
    assert len(raised) >= 40  # the extraction found G02's refusals, not an empty set
    table = {k.split(":", 1)[1] for k in RULES if k.startswith("evaluation_refusal:")}
    assert sorted(raised - table) == []
    for code in sorted(raised):
        cls = classify(signal_from_exception(EvaluationRefused(code, "detail")))
        assert cls.rule == f"evaluation_refusal:{code}" and cls.model_outcome is None, code
    assert classify(signal_from_exception(EvaluationRefused("predictor_error", "x"))).subject == "model"


def test_review6_no_silent_guesses(tmp_path: Path) -> None:
    """Review #6: a cancelled job without a class became an implementation bug, an unknown adapter
    error became `cli_error`, and case or whitespace variants of a code were normalised."""
    with Ledger(tmp_path / "control.sqlite") as led:
        job, _ = led.submit_job("pipeline.repro", "h05-cancel", {"case": "anomaly_demo"}, actor="h05-test")
        cancelled = led.transition(job.job_id, "cancelled", expected_version=job.version, actor="h05-test")
        job, _ = led.submit_job("pipeline.repro", "h05-failed", {"case": "anomaly_demo"}, actor="h05-test")
        failed = led.transition(job.job_id, "failed", expected_version=job.version, actor="h05-test")
    assert cancelled.failure_class is None and failed.failure_class is None
    sig = job_signal(cancelled)
    assert sig is not None and classify(sig).rule == "job:cancelled" and classify(sig).kind == "policy_denied"
    with pytest.raises(UnclassifiedFailure, match="without a failure class"):
        job_signal(failed)
    traced = tr.TraceBuilder().job(failed).build()  # a trace counts it instead of guessing a class
    assert traced.failures == [] and traced.dropped["unclassified"] == 1
    with pytest.raises(UnclassifiedFailure, match="no rule"):
        signal_from_exception(ca.AdapterError("budget_exceeded: something new"))
    assert (
        classify(signal_from_exception(ca.AdapterError("cli_missing: claude not found"))).rule
        == "claude:cli_missing"
    )
    with pytest.raises(UnclassifiedFailure, match="no rule"):
        signal_from_exception(EvaluationRefused("brand_new_reason", "x"))
    for source, code in (
        ("Evaluation Gate", " REGRESSED "),
        ("job", "Lost"),
        ("job ", "lost"),
        ("job", "lost\n"),
    ):
        with pytest.raises(UnclassifiedFailure):
            classify(Signal(source, code))
    with pytest.raises(UnclassifiedFailure, match="names no error class"):
        failure_signal({"kind": "claude", "items": []})


def test_review7_markers_and_links_match_whole_tokens(tmp_path: Path) -> None:
    """Review #7: fix markers, anchors and links were substring checks (`H01-R1` matched `H01-R10`)."""
    assert not has_token("see H01-R10 here", "H01-R1") and has_token("see (H01-R1).", "H01-R1")
    assert has_token("回帰検査H01-R1を加えた", "H01-R1") and not has_token("xH01-R1", "H01-R1")
    assert not has_token("test_ok_more", "test_ok") and has_token("`test_ok`", "test_ok")
    (tmp_path / "tests").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("def test_ok_more():\n    assert True\n")
    (tmp_path / "docs" / "fix.md").write_text("X01-R10: fixed by test_ok_more_than_that\n")
    (tmp_path / "docs" / "index.md").write_text("X01-R10 tests/test_x.py::test_ok_more_than_that\n")
    (tmp_path / "src" / "fix.py").write_text("locked = True\n")
    rec = RecordedFailure(
        "X01-R1",
        "t",
        Signal("test", "assertion"),
        "r",
        "c",
        "f",
        (("src/fix.py", "lock"),),
        ("tests/test_x.py::test_ok_more",),
        (("docs/fix.md", "X01-R1"),),
    )
    found = registry_problems(tmp_path, [rec], index="docs/index.md")
    for expected in (
        "does not contain 'lock'",
        "does not contain 'X01-R1'",
        "is not linked",
        "does not list",
    ):
        assert any(expected in p for p in found), (expected, found)
    # the registered markers locate code, not just the failure's own id in a comment
    for r in RECORDED:
        for _rel, marker in r.fixed_in:
            assert not re.fullmatch(r"[A-Z][0-9]{2}-R[0-9]+", marker) and r.id not in marker, (r.id, marker)
    h01 = next(r for r in RECORDED if r.id == "H01-R1")  # its fix is the test itself
    assert {rel for rel, _ in h01.fixed_in} == {n.split("::", 1)[0] for n in h01.regressions}


def test_review8_below_floor_is_not_a_regression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review #8: an initial candidate below the absolute floor was counted as a model regression."""
    low = _gate("below_floor")
    assert low.verdict == "fail" and any(r.startswith("below_floor:") for r in low.reasons)
    dev = classify_gate(low)
    assert dev is not None and dev.model_outcome == "below_floor" and not dev.model_regression
    paths = FactoryPaths(tmp_path / "proj")
    d = _store_report(paths, low, "initial-low")
    _g02_finds_current(monkeypatch, {d})
    cls = classify_report(paths, d)
    assert cls is not None and (cls.model_outcome, cls.evidence) == ("below_floor", "current")
    s = summarize([cls], paths=paths)
    assert (s.model_performance["below_floor"], s.model_regressions) == (1, 0)
