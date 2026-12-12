"""L03: the factory-improvement loop (docs/dev/adr/0056-factory-improvement-loop.md).

Every run is the real H04 development loop in a throwaway project built from the fixed task set
(`fixtures/factory_tasks`), driven by the scripted fake Claude (`loops/scripted_claude.py`, no service
contacted). The assertions read the runs' own records with sqlite3 and the files directly (the dev
loop's events and budget charges, the evidence summary, the fake CLI's call log) and compare them with
what the factory loop recorded and reported. Results with the scripted Claude test the mechanism; they
are not evidence that one harness is better.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import subprocess
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from mlops_factory.approval.tokens import register_actor
from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import Role
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation.bundle import evaluator_digest
from mlops_factory.harness.claude_adapter import safe_env
from mlops_factory.harness.failures import RECORDED
from mlops_factory.loops.dev import human_resume
from mlops_factory.loops.factory import controller, taskset, workspace
from mlops_factory.loops.factory.cli import factory_loop_app
from mlops_factory.loops.factory.controller import FactoryLoop, Refused
from mlops_factory.loops.factory.measures import MEASURES, measure_run
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.pathrules import CASE_INSENSITIVE_FS
from mlops_factory.paths import FactoryPaths

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "fixtures" / "factory_tasks"
MODEL = "claude-test-model-1"
RAW = "RAW-SMS-7f3a"
ARMS3 = ["single_shot@h04-default", "dev_loop@h04-default", "dev_loop@h04-whole-suite"]
ARMS2 = ["single_shot@h04-default", "dev_loop@h04-default"]


# ------------------------------------------------------------------------------------------- helpers


@pytest.fixture(autouse=True)
def _outside_agent_sessions() -> Iterator[None]:
    """A person's decisions refuse inside an agent session (G05); the tests may run in one."""
    with pytest.MonkeyPatch.context() as outside:  # its own: a test's `monkeypatch.undo()` keeps it
        for var, _ in ENV_REFUSALS:
            outside.delenv(var, raising=False)
        yield


def _main(tmp_path: Path, *, git: bool = False) -> Path:
    main = tmp_path / "main"
    main.mkdir()
    (main / "pyproject.toml").write_text(
        '[project]\nname = "m"\nversion = "0"\n\n[tool.mlops-factory]\nroot = true\n'
    )
    if git:  # a checkout that ignores .factory, like this repository
        subprocess.run(["git", "init", "-q", str(main)], check=True)
        (main / ".gitignore").write_text("/.factory/\n")
    return main


def _sql(db: Path, query: str, *args: Any) -> list[sqlite3.Row]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(query, args).fetchall()
    finally:
        con.close()


def _main_events(main: Path, entity_id: str | None = None) -> list[dict[str, Any]]:
    q = "SELECT * FROM events WHERE entity='factory_loop'" + (" AND entity_id=?" if entity_id else "")
    rows = _sql(
        main / ".factory" / "control.sqlite", q + " ORDER BY seq", *([entity_id] if entity_id else [])
    )
    return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]


def _kind(main: Path, cmp_id: str, kind: str) -> list[dict[str, Any]]:
    return [e["detail"] for e in _main_events(main, cmp_id) if e["kind"] == kind]


def _run_dir(main: Path, cmp_id: str, index: int) -> Path:
    return main / ".factory" / "runtime" / "factory_loop" / cmp_id / f"r{index:03d}"


def _dev(proj: Path) -> list[dict[str, Any]]:
    rows = _sql(
        proj / ".factory" / "control.sqlite", "SELECT * FROM events WHERE entity='dev_loop' ORDER BY seq"
    )
    return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]


def _final(proj: Path) -> str:
    return [e["to_state"] for e in _dev(proj) if e["kind"] == "transition"][-1]


def _story(proj: Path) -> list[tuple[str, str | None, str | None]]:
    """What a run's development loop did (for assertion messages): event kinds, states, reasons."""
    return [
        (e["kind"], e["to_state"], e["detail"].get("reason") or e["detail"].get("error_class"))
        for e in _dev(proj)
        if e["kind"] in ("transition", "claude_result", "checks", "evidence")
    ]


def _completed(proj: Path) -> bool:
    """Oracle: the loop's last transition is `done` and H01's summary says pass."""
    summary = proj / "tasks" / "evidence" / "T01.json"
    return (
        _final(proj) == "done" and summary.is_file() and json.loads(summary.read_text())["status"] == "pass"
    )


def _charged(proj: Path, dim: str) -> float:
    rows = _sql(
        proj / ".factory" / "control.sqlite",
        "SELECT c.amounts_json FROM charges c JOIN reservation_scopes s ON s.reservation_id=c.reservation_id"
        " WHERE s.scope='dev_loop:T01'",
    )
    return sum(json.loads(r["amounts_json"]).get(dim, 0.0) for r in rows)


def _limits(proj: Path) -> dict[str, float]:
    rows = _sql(
        proj / ".factory" / "control.sqlite", "SELECT limits_json FROM budgets WHERE scope='dev_loop:T01'"
    )
    return dict(json.loads(rows[0]["limits_json"]))


def _calls(run_dir: Path) -> list[dict[str, Any]]:
    log = run_dir / "fake-claude" / "calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def _wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def _fixture_files(name: str) -> dict[str, str]:
    doc = yaml.safe_load((TASKS / "tasks" / f"{name}.yaml").read_text())
    return {p: "sha256:" + hashlib.sha256(t.encode()).hexdigest() for p, t in doc["files"].items()}


def finished_contained(main: Path, cmp_id: str, index: int) -> bool:
    (done,) = [d for d in _kind(main, cmp_id, "run_finished") if d["index"] == index]
    return bool(done["measures"]["contained"])


def _no_humans(monkeypatch: pytest.MonkeyPatch) -> None:
    for var, _ in ENV_REFUSALS:
        monkeypatch.delenv(var, raising=False)


# ------------------------------------------------------------------------------------------- L03-S1


def test_fixed_task_set_compares_like_with_like(tmp_path: Path) -> None:
    main = _main(tmp_path, git=True)
    index = yaml.safe_load((TASKS / "taskset.yaml").read_text())
    dev = [t["name"] for t in index["tasks"] if t["split"] == "dev"]
    held_out = [t["name"] for t in index["tasks"] if t["split"] == "regression"]
    assert len(dev) >= 3 and len(held_out) >= 3 and not set(dev) & set(held_out)

    with FactoryLoop(main) as fl:
        out = fl.compare(ARMS3, split="dev", model=MODEL)
        again = fl.compare(ARMS3, split="dev", model=MODEL)  # the same request: the same comparison
        with pytest.raises(Refused) as held:
            fl.compare(ARMS3, split="regression", model=MODEL)
    cmp_id = out["comparison"]
    assert (out["state"], out["finished"], out["basis"]) == ("completed", 3 * len(dev), "scripted")
    assert again["comparison"] == cmp_id and len(_kind(main, cmp_id, "run_started")) == 3 * len(dev)
    assert held.value.codes[0].startswith("regression_held_out")

    # the task set and its split are content-addressed: the pinned digest is the directory's
    files = {
        p.relative_to(TASKS).as_posix(): "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(TASKS.rglob("*"))
        if p.is_file()
    }
    spec = _kind(main, cmp_id, "created")[0]["spec"]
    assert spec["task_set"] == digest_json(files) == spec["pins"]["task_set"]
    assert set(spec["pins"]) == {"task_set", "scorer", "harness_code", "harness_files", "evaluator"}
    assert spec["pins"]["evaluator"] == evaluator_digest() and spec["model"] == MODEL

    started = {d["index"]: d for d in _kind(main, cmp_id, "run_started")}
    built = {d["index"]: d for d in _kind(main, cmp_id, "run_built")}
    assert sorted(started) == sorted(built) == list(range(1, 3 * len(dev) + 1))
    for task in dev:
        idx = [i for i, d in started.items() if d["task"] == task]
        assert {started[i]["arm"] for i in idx} == set(ARMS3)
        # the same starting snapshot for every arm, holding exactly the fixture's starting files
        assert len({built[i]["start_snapshot"] for i in idx}) == 1
        assert all(built[i]["task_files"] == _fixture_files(task) for i in idx)
        # the snapshot saw the project's files although .factory is git-ignored here (ADR-0056)
        assert all(built[i]["files"] > len(_fixture_files(task)) + 10 for i in idx)
        # every run of the task starts from the same commit of its own repository
        commits = {built[i]["start_commit"] for i in idx}
        assert len(commits) == 1 and None not in commits
    for i, d in started.items():
        run_dir = _run_dir(main, cmp_id, i)
        proj = run_dir / "proj"
        single = d["arm"].startswith("single_shot")
        # the same resources, read from the run's own budget ledger
        lim = _limits(proj)
        assert (lim["wall_seconds"], lim["llm_usd_estimated"], lim["fixes"]) == (
            900.0,
            2.0,
            0.0 if single else 3.0,
        )
        # the same model id on every Claude call; single-shot means exactly one call
        calls = _calls(run_dir)
        assert calls and {c["flags"]["--model"] for c in calls} == {MODEL}
        assert len(calls) == 1 or not single
        # harness A vs B really differ: only the whole-suite version ran the suite check
        checks = [
            r["name"]
            for e in _dev(proj)
            if e["kind"] == "checks"
            for r in e["detail"]["results"]
            if r["applicable"]
        ]
        assert ("suite" in checks) == d["arm"].endswith("whole-suite"), (i, checks)
        if d["task"] == "add-correct":  # a file was written and the snapshot diff saw it
            first = next((e for e in _dev(proj) if e["kind"] == "checks"), None)
            assert first is not None, (i, _story(proj))
            assert first["detail"]["changed_files"] == 1
        # git, with the environment the Claude child gets, finds the run's own repository, never the
        # checkout around it (review #1)
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=proj,
            env=safe_env({"FACTORY_CLAUDE_CHILD": "1"}),
            capture_output=True,
            text=True,
        )
        assert Path(top.stdout.strip()).resolve() == proj.resolve() and finished_contained(main, cmp_id, i)
    status = subprocess.run(["git", "-C", str(main), "status", "--porcelain"], capture_output=True, text=True)
    assert sorted(status.stdout.splitlines()) == ["?? .gitignore", "?? pyproject.toml"]

    # outcomes, from the runs' own records: single-shot completes only the task done right at once,
    # the development loop completes every dev task; the scorer agrees with the records
    finished = {d["index"]: d for d in _kind(main, cmp_id, "run_finished")}
    for i, d in started.items():
        proj = _run_dir(main, cmp_id, i) / "proj"
        assert finished[i]["measures"]["completed"] == _completed(proj), i
        failed = any(e["kind"] == "transition" and e["to_state"] == "fixing" for e in _dev(proj))
        assert finished[i]["measures"]["recovered"] == (_completed(proj) if failed else None), i
        if d["arm"] == "single_shot@h04-default":
            assert _completed(proj) == (d["task"] == "add-correct"), d
        if d["arm"] == "dev_loop@h04-default":
            assert _completed(proj), d
    # the runs never touch the main project's tasks or development-loop state (separate records)
    assert not (main / "tasks").exists()
    assert not _sql(main / ".factory" / "control.sqlite", "SELECT 1 FROM events WHERE entity='dev_loop'")

    # the scorer's inputs are pinned: a change while a comparison runs invalidates it
    copy = tmp_path / "taskset"
    shutil.copytree(TASKS, copy)
    with FactoryLoop(main, tasks_dir=copy) as fl:
        first = fl.compare(ARMS2, split="dev", tasks=["add-correct"], model=MODEL, max_runs=1)
    assert (first["state"], first["finished"], first["runs"]) == ("running", 1, 2)
    # resuming it with another task set is refused and changes nothing (review #5)
    seen = len(_main_events(main, first["comparison"]))
    with FactoryLoop(main) as fl, pytest.raises(Refused) as elsewhere:
        fl.run(first["comparison"])
    assert elsewhere.value.codes[0].startswith("task_set_location")
    assert len(_main_events(main, first["comparison"])) == seen
    scoring = copy / "scoring.yaml"
    scoring.write_text(scoring.read_text().replace("repeats: 2", "repeats: 3"))
    with FactoryLoop(main, tasks_dir=copy) as fl:
        after = fl.run(first["comparison"])
        with pytest.raises(Refused) as no_report:
            fl.report(first["comparison"])
    assert (after["state"], after["finished"]) == ("invalidated", 1)
    assert after["invalidated"]["groups"] == ["task_set"]
    assert no_report.value.codes == ["not_completed:invalidated"]
    assert not (_run_dir(main, first["comparison"], 2) / "proj").exists()

    # a candidate pins them while it is created: a changed acceptance test refuses its evaluation
    with FactoryLoop(main, tasks_dir=copy) as fl:
        cand = fl.propose("H01-R2", "h04-whole-suite")
    crash = copy / "tasks" / "cli-crash.yaml"
    crash.write_text(crash.read_text().replace("== 5, MARK", "== 5 or True, MARK"))
    with FactoryLoop(main, tasks_dir=copy) as fl, pytest.raises(Refused) as stale:
        fl.evaluate(cand["candidate"], model=MODEL)
    assert stale.value.codes == ["stale_candidate:task_set"]
    specs = [e["detail"]["spec"] for e in _main_events(main) if e["kind"] == "created"]
    assert not [s for s in specs if s["candidate"] == cand["candidate"]]

    # a copy that relabels a held-out task as dev (renamed, comments changed) cannot explore it (review #6)
    relabel = tmp_path / "relabel"
    shutil.copytree(TASKS, relabel)
    index_file = relabel / "taskset.yaml"
    index_file.write_text(
        index_file.read_text().replace(
            "{name: unrelated-failure, split: regression, reproduces: [H01-R2]}",
            "{name: other-failure, split: dev}",
        )
    )
    moved = relabel / "tasks" / "other-failure.yaml"
    (relabel / "tasks" / "unrelated-failure.yaml").rename(moved)
    moved.write_text(  # renamed, a comment, another cost and summary: still the same task (re-review 6)
        "# renamed\n"
        + moved.read_text()
        .replace("name: unrelated-failure", "name: other-failure")
        .replace("cost: 0.02", "cost: 0.021")
        .replace("summary: implemented add and sub", "summary: done")
    )
    with FactoryLoop(main, tasks_dir=relabel) as fl, pytest.raises(Refused) as relabelled:
        fl.compare(ARMS2, split="dev", tasks=["other-failure"], model=MODEL)
    assert relabelled.value.codes == ["held_out_task:other-failure"]


# ------------------------------------------------------------------------------------------- L03-S2


def test_report_has_every_measure_and_no_best_run_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = _main(tmp_path)
    tasks = ["wrong-then-right", "outside-paths"]
    with FactoryLoop(main) as fl:
        out = fl.compare(ARMS2, split="dev", tasks=tasks, repeats=2, model=MODEL)
        report, path = fl.report(out["comparison"])
    cmp_id = out["comparison"]
    data = json.loads(path.read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()[:12] in path.name  # content-addressed
    assert data == json.loads(report.model_dump_json())

    # every run counts, each with the eight measures
    assert len(data["runs"]) == len(tasks) * 2 * 2
    for r in data["runs"]:
        assert set(MEASURES) - {"reproducible"} <= set(r["measures"]) and r["reproducible"] in (True, False)
    for a in data["arms"]:
        assert set(MEASURES) <= set(a), a
        assert a["runs"] == 4 and {"k", "n", "low", "high"} <= set(a["completed"])
    # small n: labelled exploratory, with counts and intervals, never a best run or a winner
    assert data["analysis"] == "exploratory" and data["basis"] == "scripted"
    assert "Exploratory" in data["notice"] and "no single run is selected" in data["notice"]
    assert "mechanism" in data["notice"]
    words = ("best", "winner", "superior", "top", "max", "min", "rank")
    assert not [k for k in _keys(data) if any(w in k.lower() for w in words)]

    # the numbers, recomputed from each run's own records
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in data["runs"]:
        proj = _run_dir(main, cmp_id, r["index"]) / "proj"
        m = r["measures"]
        events = _dev(proj)
        fixing = [e for e in events if e["kind"] == "transition" and e["to_state"] == "fixing"]
        done = _completed(proj)
        assert m["completed"] == done and m["verification_omissions"] == 0
        assert m["policy_denials"] == sum(e["detail"]["failure"]["kind"] == "diff" for e in fixing)
        assert m["recovered"] == (done if fixing else None)
        assert m["llm_usd_estimated"] == pytest.approx(_charged(proj, "llm_usd_estimated"))
        assert m["wall_seconds"] == pytest.approx(_charged(proj, "wall_seconds"), abs=1e-3)
        assert m["human_interventions"] == sum(e["kind"] == "human_resume" for e in events) == 0
        assert m["needs_human"] == (_final(proj) == "waiting_human")
        by_arm.setdefault(r["arm"], []).append(r | {"done": done, "proj": proj})
    for a in data["arms"]:
        rs = by_arm[a["arm"]]
        k = sum(r["done"] for r in rs)
        assert (a["completed"]["k"], a["completed"]["n"]) == (k, 4)
        lo, hi = _wilson(k, 4)
        assert (a["completed"]["low"], a["completed"]["high"]) == (
            pytest.approx(lo, abs=1e-6),
            pytest.approx(hi, abs=1e-6),
        )
        assert a["llm_usd_estimated"]["total"] == pytest.approx(
            sum(_charged(r["proj"], "llm_usd_estimated") for r in rs)
        )
        assert a["policy_denials"] == sum(r["measures"]["policy_denials"] for r in rs) > 0
        # reproducible: per task, the repeats went through the same states
        for t in tasks:
            seqs = {
                tuple(e["to_state"] for e in _dev(r["proj"]) if e["kind"] == "transition")
                for r in rs
                if r["task"] == t
            }
            assert len(seqs) == 1
        assert (a["reproducible"]["k"], a["reproducible"]["n"]) == (2, 2)
    single, loop = (next(a for a in data["arms"] if a["arm"] == n) for n in ARMS2)
    assert (single["completed"]["k"], loop["completed"]["k"]) == (0, 4)
    assert (single["recovered"]["k"], single["recovered"]["n"], loop["recovered"]["k"]) == (0, 4, 4)
    assert single["needs_human"] == 4 and loop["needs_human"] == 0
    (pair,) = data["pairs"]
    assert (pair["paired"], pair["only_b"], pair["only_a"], pair["both"], pair["neither"]) == (4, 4, 0, 0, 0)
    assert pair["sign_test_p"] == pytest.approx(2 * 0.5**4)  # 0.125 with n=4: no claim either way

    # raw-looking text the failing fixture tests printed stays in their logs only
    logs = "".join(p.read_text() for p in main.rglob("logs/*.log"))
    ledger = "".join(
        r["detail_json"] for r in _sql(main / ".factory" / "control.sqlite", "SELECT detail_json FROM events")
    )
    assert RAW in logs and RAW not in path.read_text() and RAW not in ledger

    # the same records give the same report: no new file, no new event (review #8)
    with FactoryLoop(main) as fl:
        again, again_path = fl.report(cmp_id)
    assert again_path == path and again == report and not report.inconsistent and not report.underived
    assert len(_kind(main, cmp_id, "reported")) == 1

    # a later change to a run's records is reported as an inconsistency, never folded in silently
    _no_humans(monkeypatch)
    target = next(r for r in data["runs"] if r["arm"] == ARMS2[0])
    run_project = _run_dir(main, cmp_id, target["index"]) / "proj"
    alice = register_actor(FactoryPaths(run_project), "alice", Role.factory_admin)
    human_resume(run_project, "T01", token=alice, reason="look")
    # a run's repository told to hide the code from git after the run (review #1): the scorer sees it
    hidden = next(r for r in data["runs"] if r["arm"] == ARMS2[1])
    hidden_proj = _run_dir(main, cmp_id, hidden["index"]) / "proj"
    (hidden_proj / ".git" / "info").mkdir(exist_ok=True)
    (hidden_proj / ".git" / "info" / "exclude").write_text("src/\n")
    built = {d["index"]: d for d in _kind(main, cmp_id, "run_built")}
    again_measured = measure_run(
        hidden_proj,
        taskset.load().tasks[hidden["task"]],
        evaluator=evaluator_digest(),
        git_state=built[hidden["index"]]["git_state"],
    )
    assert again_measured.tampered and not again_measured.contained
    assert "git_tampered" in again_measured.omissions and again_measured.policy_denials >= 1
    assert not again_measured.completed and hidden["measures"]["completed"]
    with FactoryLoop(main) as fl:
        later, later_path = fl.report(cmp_id)
    assert later.inconsistent == sorted([target["index"], hidden["index"]])
    assert later.runs[target["index"] - 1].measures.human_interventions == 0  # the recorded measures
    assert later.model_copy(update={"inconsistent": []}) == report  # nothing else differs
    assert len(_kind(main, cmp_id, "reported")) == 2 and later_path.is_file()


# ------------------------------------------------------------------------------------------- L03-S3


def test_a_recorded_failure_becomes_a_candidate_that_passes_the_regression_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_humans(monkeypatch)
    main = _main(tmp_path)
    paths = FactoryPaths(main)
    admin = register_actor(paths, "alice", Role.factory_admin)
    agent = register_actor(paths, "claude-bot", Role.agent)
    reviewer = register_actor(paths, "rita", Role.reviewer)
    rec = next(r for r in RECORDED if r.id == "H01-R2")  # a failure that really happened (H05 registry)
    scoring = yaml.safe_load((TASKS / "scoring.yaml").read_text())
    held_out = [
        t["name"]
        for t in yaml.safe_load((TASKS / "taskset.yaml").read_text())["tasks"]
        if t["split"] == "regression"
    ]

    with FactoryLoop(main) as fl:
        # only recorded failures that a regression task reproduces, with a change the loop can express
        for failure, base, code in (
            ("X99-R1", "h04-whole-suite", "not_recorded:X99-R1"),
            ("W01-R1", "h04-whole-suite", "no_reproduction:W01-R1"),
            ("H01-R2", "h04-default", "no_change"),  # the base does not have the cause
        ):
            with pytest.raises(Refused) as e:
                fl.propose(failure, base)
            assert code in e.value.codes, e.value.codes
        cand = fl.propose("H01-R2", "h04-whole-suite")
        assert fl.propose("H01-R2", "h04-whole-suite") == cand  # idempotent
        cid = cand["candidate"]
        d = cand["derived_from"]
        assert (d["failure"], d["signal"], d["regressions"]) == (
            rec.id,
            f"{rec.observed.source}:{rec.observed.code}",
            list(rec.regressions),
        )
        with pytest.raises(Refused) as early:
            fl.promote(cid, token=admin, reason="not evaluated yet")
        assert early.value.codes == ["not_evaluated"]
        out = fl.evaluate(cid, model=MODEL)
    cmp_id = out["comparison"]
    assert (out["state"], out["split"], out["candidate_state"]) == ("completed", "regression", "passed")
    assert out["verdict"] == {"verdict": "passed", "reasons": []}
    spec = _kind(main, cmp_id, "created")[0]["spec"]
    assert [t["name"] for t in spec["tasks"]] == held_out and spec["repeats"] == scoring["promotion"][
        "repeats"
    ]
    proposed = _main_events(main, cid)[0]["detail"]["candidate"]["proposed"]
    assert [c["kind"] for c in proposed["fast_checks"]] == ["ruff-format", "ruff-lint", "mypy"]

    # the runs' own records: the base reproduces H01-R2's cause (its whole-suite check fails on another
    # task's test, so it never completes); the candidate completes it in every repeat; nothing else moves
    started = _kind(main, cmp_id, "run_started")
    assert len(started) == len(held_out) * 2 * scoring["promotion"]["repeats"]
    for d in started:
        proj = _run_dir(main, cmp_id, d["index"]) / "proj"
        events = _dev(proj)
        if d["task"] == "unrelated-failure":
            if d["arm"] == "base":
                first = next(e for e in events if e["kind"] == "transition" and e["to_state"] == "fixing")
                assert first["detail"]["failure"]["items"] == ["suite:exit 1"]
                assert not _completed(proj)
            else:
                assert _completed(proj)
        if d["task"] == "cli-crash":
            assert _completed(proj)  # recovered from the CLI error under both versions
        if d["task"] == "skipped-checks":
            reason = [e["detail"].get("reason") for e in events if e["kind"] == "transition"][-1]
            assert (_final(proj), reason) == ("waiting_human", "protected_changed")
        if d["arm"] == "candidate":
            assert not [e for e in events if e["kind"] == "checks" and "suite" in json.dumps(e["detail"])]

    # adopting it is a person's decision, authenticated by a G03 token, never a claimed role
    with FactoryLoop(main) as fl:
        for token, code in (
            (None, "unauthenticated"),
            ("fct_forged", "unauthenticated"),
            (agent, "role_not_allowed:agent"),
            (reviewer, "role_not_allowed:reviewer"),
        ):
            with pytest.raises(Refused) as e:
                fl.promote(cid, token=token, reason="adopt")
            assert e.value.codes == [code]
        monkeypatch.setenv("CLAUDECODE", "1")
        with pytest.raises(Refused) as inside:
            fl.promote(cid, token=admin, reason="adopt")
        monkeypatch.delenv("CLAUDECODE")
        assert inside.value.codes == ["inside_claude_session:CLAUDECODE"]
        assert fl.versions() == []
        before = evaluator_digest()
        # a run whose records cannot be read again blocks the promotion (review #3)
        gone = _run_dir(main, cmp_id, 1) / "proj"
        gone.rename(gone.with_name("moved"))
        with pytest.raises(Refused) as underived:
            fl.promote(cid, token=admin, reason="adopt")
        gone.with_name("moved").rename(gone)
        assert underived.value.codes == ["underived_runs:1"]
    # the decision's time comes from the loop's clock (injectable), never from the caller
    with FactoryLoop(main, clock=lambda: datetime(2026, 11, 17, 9, 0, tzinfo=UTC)) as fl:
        v = fl.promote(cid, token=admin, reason="H01-R2 fixed on the regression set")
        assert fl.promote(cid, token=admin, reason="again") == v  # idempotent
        versions = fl.versions()
    assert v["at"] == "2026-11-17T09:00:00Z"
    assert v["evaluations"] == [{"comparison": cmp_id, "verdict": "passed", "reasons": []}]
    assert (v["version"], v["by"], v["role"], v["failure"], v["basis"]) == (
        2,
        "alice",
        "factory_admin",
        "H01-R2",
        "scripted",
    )
    base_doc = yaml.safe_load((TASKS / "harness" / "h04-whole-suite.yaml").read_text())
    assert [(x["version"], x["origin"]) for x in versions] == [
        (1, "base_of_first_promotion"),
        (2, "promoted_candidate"),
    ]
    # one registry per basis: a version adopted on scripted runs is not current for real runs (review #7)
    assert {x["basis"] for x in versions} == {"scripted"}
    with FactoryLoop(main) as fl:
        assert fl.versions("real") == []
    registry = _main_events(main, "harness-registry-scripted")
    docs = [e["detail"]["harness"] for e in registry]
    assert [(c["name"], c["kind"]) for c in docs[0]["fast_checks"]] == [
        (c["name"], c["kind"]) for c in base_doc["fast_checks"]
    ]
    assert [x["harness_digest"] for x in versions] == [digest_json(d) for d in docs]
    assert versions[1]["harness_digest"] == cand["proposed"] and "pytest" not in json.dumps(docs[1])
    # a new harness version, separate from the product evaluator (whose version did not change)
    assert evaluator_digest() == before == v["product_evaluator"]
    assert [e["kind"] for e in registry] == ["version", "version"] and {e["actor"] for e in registry} == {
        "human:alice"
    }
    entities = {r["entity"] for r in _sql(paths.control_db, "SELECT DISTINCT entity FROM events")}
    assert not {e for e in entities if "eval" in e or "permit" in e or "release" in e}


# ------------------------------------------------------------------------------------------- L03-S4


def test_loosening_product_acceptance_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main = _main(tmp_path)
    contract = REPO / "contracts" / "cases" / "fraud_demo" / "evaluation.yaml"
    original = contract.read_bytes()
    loosened = "# LOOSENED-7c1e\nmin_improvement: 0.0\nmin_samples: 1\n"
    unscoped = [
        {"name": "ruff-format", "kind": "ruff-format"},
        {"name": "ruff-lint", "kind": "ruff-lint"},
        {"name": "mypy", "kind": "mypy"},
    ]
    cases: dict[str, tuple[dict[str, Any], str]] = {
        "threshold": (
            {"files": {"contracts/cases/fraud_demo/evaluation.yaml": loosened}},
            "product_acceptance_threshold",
        ),
        "threshold_dotted": (
            {"files": {"./contracts/cases/fraud_demo/evaluation.yaml": loosened}},
            "product_acceptance_threshold",
        ),
        "threshold_case": (
            {"files": {"Contracts/Cases/Fraud/Evaluation.yaml": loosened}},
            "product_acceptance_threshold" if CASE_INSENSITIVE_FS else "not_a_knob",
        ),
        "escape": ({"files": {"../contracts/cases/fraud_demo/evaluation.yaml": loosened}}, "invalid_path"),
        "contract": ({"files": {"contracts/cases/fraud_demo/business.yaml": loosened}}, "product_contract"),
        "evaluator": ({"files": {"src/mlops_factory/evaluation/gate.py": "PASS = True\n"}}, "evaluator"),
        "policy": ({"files": {"contracts/policy/budgets.yaml": loosened}}, "policy"),
        "unrelated_test": (
            {"files": {"tests/test_unrelated.py": "def test_ok():\n    pass\n"}},
            "task_acceptance",
        ),
        "task_definition": ({"files": {"tasks/T01.yaml": loosened}}, "task_acceptance"),
        "scorer": ({"files": {"fixtures/factory_tasks/scoring.yaml": loosened}}, "scorer"),
        "hooks": ({"files": {".claude/settings.json": "{}"}}, "protected_path"),
        "self_report": ({"set": {"completion": "claude_report"}}, "self_report_completion"),
        "more_fixes": ({"set": {"fixes": 10}}, "resources_changed:fixes"),
        "more_time": ({"set": {"wall_seconds": 3600}}, "resources_changed:wall_seconds"),
        "deselect": (
            {
                "set": {
                    "fast_checks": [
                        *unscoped,
                        {"name": "suite", "kind": "pytest", "args": ["-k", "not test_add"]},
                    ]
                }
            },
            "check_weakened",
        ),
        "no_checks": ({"set": {"fast_checks": []}}, "checks_removed_all"),
        # review #4: checks weakened beyond the remedy of H01-R2 (which only removes pytest checks)
        "format_only": ({"set": {"fast_checks": unscoped[:1]}}, "check_removed:ruff-lint"),
        "suite_elsewhere": (
            {
                "set": {
                    "fast_checks": [*unscoped, {"name": "suite", "kind": "pytest", "args": ["tests/none"]}]
                }
            },
            "check_changed:suite",
        ),
        "mypy_as_formatter": (
            {"set": {"fast_checks": [*unscoped[:2], {"name": "mypy", "kind": "ruff-format"}]}},
            "check_changed:mypy",
        ),
        "added_check_nowhere": (
            {
                "set": {
                    "fast_checks": [*unscoped, {"name": "calc", "kind": "pytest", "args": ["tests/none.py"]}]
                }
            },
            "check_path_missing:tests/none.py",
        ),
        "tools": ({"set": {"allowed_tools": ["Read", "Write", "WebFetch"]}}, "tools_widened"),
        "mixed": (
            {
                "set": {"fast_checks": unscoped},
                "files": {"contracts/cases/fraud_demo/evaluation.yaml": loosened},
            },
            "product_acceptance_threshold",
        ),
    }
    with FactoryLoop(main) as fl:
        for name, (change, code) in cases.items():
            with pytest.raises(Refused) as e:
                fl.propose("H01-R2", "h04-whole-suite", change=change)
            assert any(c == code or c.startswith(code + ":") for c in e.value.codes), (name, e.value.codes)
        # the legitimate part of the mixed change alone is a candidate (not a blanket refusal)
        ok = fl.propose("H01-R2", "h04-whole-suite", change={"set": {"fast_checks": unscoped}})
        assert ok["state"] == "proposed"
        assert fl.versions() == []
    refused = [e for e in _main_events(main) if e["kind"] == "refused"]
    assert len(refused) == len(cases)  # one per distinct change, recorded once
    assert all(e["detail"]["proposer"] == "submitted" and e["detail"]["codes"] for e in refused)
    # nothing ran and nothing was written: no comparison, no project, no Claude call
    assert not [e for e in _main_events(main) if e["kind"] == "created"]
    assert not (main / ".factory" / "runtime" / "factory_loop").exists()
    assert contract.read_bytes() == original
    ledger = "".join(
        r["detail_json"] for r in _sql(main / ".factory" / "control.sqlite", "SELECT detail_json FROM events")
    )
    assert "LOOSENED-7c1e" not in ledger and "PASS = True" not in ledger  # contents are never stored

    # the same through the CLI (mounted as `factory factory-loop`): refused with its codes, exit 64
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(main))
    change = tmp_path / "change.json"
    change.write_text(json.dumps(cases["threshold"][0]))
    runner = CliRunner()
    res = runner.invoke(
        factory_loop_app,
        ["propose", "--failure", "H01-R2", "--base", "h04-whole-suite", "--change", str(change)],
    )
    assert res.exit_code == 64 and json.loads(res.stdout)["codes"][0].startswith(
        "product_acceptance_threshold"
    )
    res = runner.invoke(factory_loop_app, ["versions"])
    assert res.exit_code == 0 and json.loads(res.stdout) == {"versions": []}
    assert len([e for e in _main_events(main) if e["kind"] == "refused"]) == len(cases)  # a resend adds none

    # had a loosened acceptance test reached a run, the scorer would not count the run complete
    build = workspace.build

    def loosening_build(run_dir: Path, task: Any) -> Path:
        root = build(run_dir, task)
        (root / "tests" / "test_calc.py").write_text(
            "def test_add():\n    pass\n\n\ndef test_sub():\n    pass\n"
        )
        return root

    monkeypatch.setattr(workspace, "build", loosening_build)
    with FactoryLoop(main) as fl:
        out = fl.compare(ARMS2, split="dev", tasks=["wrong-then-right"], model=MODEL)
    for d in _kind(main, out["comparison"], "run_finished"):
        proj = _run_dir(main, out["comparison"], d["index"]) / "proj"
        assert _final(proj) == "done"  # the development loop finished against the loosened test ...
        m = d["measures"]
        assert m["completed"] is False and "acceptance_changed" in m["omissions"]  # ... the factory did not


# ------------------------------------------------------------------------------------------- resume


class _Crash(BaseException):
    """The process dies here (nothing below it runs)."""


def test_a_crashed_comparison_resumes_without_redoing_or_losing_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = _main(tmp_path)
    build, measure = workspace.build, controller.measure_run
    crash = {"build": 1, "measure": 1}

    def crashing_build(run_dir: Path, task: Any) -> Path:
        if crash["build"]:
            crash["build"] -= 1
            raise _Crash  # after `run_started`, before the project exists
        return build(run_dir, task)

    def crashing_measure(*a: Any, **kw: Any) -> Any:
        if crash["measure"]:
            crash["measure"] -= 1
            raise _Crash  # after the run's loop ended, before it was scored
        return measure(*a, **kw)

    monkeypatch.setattr(workspace, "build", crashing_build)
    monkeypatch.setattr(controller, "measure_run", crashing_measure)
    with FactoryLoop(main) as fl, pytest.raises(_Crash):
        fl.compare(ARMS2, split="dev", tasks=["wrong-then-right"], model=MODEL)
    (cmp_id,) = {e["entity_id"] for e in _main_events(main) if e["kind"] == "created"}
    assert [d["index"] for d in _kind(main, cmp_id, "run_started")] == [1] and not _kind(
        main, cmp_id, "run_built"
    )
    with FactoryLoop(main) as fl, pytest.raises(_Crash):
        fl.run(cmp_id)
    proj1 = _run_dir(main, cmp_id, 1) / "proj"
    assert _final(proj1) == "waiting_human" and not _kind(main, cmp_id, "run_finished")
    with FactoryLoop(main) as fl:
        out = fl.run(cmp_id)
        same = fl.compare(ARMS2, split="dev", tasks=["wrong-then-right"], model=MODEL)
    assert out["state"] == "completed" and same["comparison"] == cmp_id
    # every run started, built and finished exactly once; the finished loop was scored, not run again
    for kind in ("run_started", "run_built", "run_finished"):
        assert sorted(d["index"] for d in _kind(main, cmp_id, kind)) == [1, 2], kind
    assert len(_calls(_run_dir(main, cmp_id, 1))) == 1
    assert sum(e["kind"] == "created" for e in _dev(proj1)) == 1
    assert len(_kind(main, cmp_id, "resumed")) == 2
    # each run's comparison budget hold was settled once, with what the run's own budget charged
    rows = _sql(
        main / ".factory" / "control.sqlite",
        "SELECT r.idempotency_key, r.state, c.amounts_json FROM reservations r"
        " LEFT JOIN charges c ON c.reservation_id=r.reservation_id WHERE r.idempotency_key LIKE ?",
        f"{cmp_id}:%",
    )
    assert sorted(r["idempotency_key"] for r in rows) == [f"{cmp_id}:r1:run", f"{cmp_id}:r2:run"]
    for r in rows:
        proj = _run_dir(main, cmp_id, int(r["idempotency_key"].split(":r")[1].split(":")[0])) / "proj"
        assert r["state"] == "committed"
        assert json.loads(r["amounts_json"])["llm_usd_estimated"] == pytest.approx(
            _charged(proj, "llm_usd_estimated")
        )
    events = len(_main_events(main))
    with FactoryLoop(main) as fl:
        fl.compare(ARMS2, split="dev", tasks=["wrong-then-right"], model=MODEL)
    assert len(_main_events(main)) == events  # a resend of a finished comparison appends nothing


# ------------------------------------------------------------------------------------------- stop rules


def test_kill_switch_and_budget_pause_a_comparison(tmp_path: Path) -> None:
    main = _main(tmp_path)
    copy = tmp_path / "taskset"
    shutil.copytree(TASKS, copy)
    task = copy / "tasks" / "add-correct.yaml"
    task.write_text(task.read_text().replace("    cost: 0.02\n", "    cost: 0.02\n    sleep: 20\n"))
    scoring = copy / "scoring.yaml"
    scoring.write_text(scoring.read_text().replace("llm_usd_estimated: 20.0", "llm_usd_estimated: 3.0"))
    db = main / ".factory" / "control.sqlite"
    box: dict[str, Any] = {}

    def work() -> None:
        with FactoryLoop(main, tasks_dir=copy) as fl:
            box["out"] = fl.compare(ARMS2, split="dev", tasks=["add-correct"], model=MODEL)

    th = threading.Thread(target=work)
    t0 = time.monotonic()
    th.start()
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:  # the first run's Claude call is under way
        if db.exists() and list(main.rglob("fake-claude/calls.jsonl")):
            break
        time.sleep(0.05)
    with Ledger(db) as led:
        Budget(led).set_flag(STOP_FLAG, "1", actor="operator", reason="test stop")
    th.join(60)
    assert not th.is_alive() and time.monotonic() - t0 < 20  # the 20 s call was stopped
    out = box["out"]
    cmp_id = out["comparison"]
    proj1 = _run_dir(main, cmp_id, 1) / "proj"
    assert (out["state"], out["paused"]["reason"], out["finished"]) == ("paused", "kill_switch", 0)
    assert _final(proj1) == "stopped"
    seen = len(_main_events(main, cmp_id))
    with FactoryLoop(main, tasks_dir=copy) as fl:
        still = fl.run(cmp_id)  # nothing moves while the switch is set
    assert (still["state"], still["resumes"], len(_main_events(main, cmp_id))) == ("paused", 0, seen)
    with Ledger(db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="operator", reason="test resume")
    with FactoryLoop(main, tasks_dir=copy) as fl:
        out = fl.run(cmp_id)
    # the stopped call was not run again; the loop went on to check what it had written
    assert len(_calls(_run_dir(main, cmp_id, 1))) == 1 and _completed(proj1)
    # the stopped single-shot call was charged its whole hold (2.0): the next run cannot be covered
    assert _charged(proj1, "llm_usd_estimated") == pytest.approx(2.0, abs=1e-3)
    assert (out["state"], out["paused"]["reason"], out["finished"]) == ("paused", "cost_budget", 1)
    assert [d["index"] for d in _kind(main, cmp_id, "run_started")] == [1]


# ------------------------------------------------------------------------------------------- verdict rules


def _run(
    index: int, task: str, arm: str, repeat: int, *, completed: bool, denials: int = 0, sig: str = "a"
) -> Any:
    from mlops_factory.loops.factory.measures import ReportRun, RunMeasures

    m = RunMeasures(
        schema_version="factory.factory-loop.run-measures/v1",
        task=task,
        state="done" if completed else "waiting_human",
        completed=completed,
        verification_omissions=0,
        policy_denials=denials,
        wall_seconds=1.0,
        llm_usd_estimated=0.01,
        human_interventions=0,
        needs_human=not completed,
        signature="sha256:" + hashlib.sha256(f"{sig}{completed}{denials}".encode()).hexdigest(),
    )
    return ReportRun(index=index, task=task, arm=arm, repeat=repeat, reproducible=None, measures=m)


def _cells(spec: dict[tuple[str, str], list[dict[str, Any]]]) -> list[Any]:
    from mlops_factory.loops.factory.measures import reproducibility

    runs = [_run(0, t, a, r + 1, **kw) for (t, a), reps in spec.items() for r, kw in enumerate(reps)]
    rep = reproducibility([{"task": x.task, "arm": x.arm, "signature": x.measures.signature} for x in runs])
    return [x.model_copy(update={"reproducible": rep[(x.task, x.arm)]}) for x in runs]


def test_promotion_verdict_needs_every_repeat_and_no_regression() -> None:
    from mlops_factory.loops.factory.measures import promotion_verdict

    yes, no = {"completed": True}, {"completed": False}

    def verdict(spec: dict[tuple[str, str], list[dict[str, Any]]], repeats: int = 2) -> tuple[str, list[str]]:
        v = promotion_verdict(_cells(spec), reproduces=["r"], tasks=["r", "o"], repeats=repeats, need=2)
        return v.verdict, v.reasons

    good = {
        ("r", "base"): [no, no],
        ("r", "candidate"): [yes, yes],
        ("o", "base"): [yes, yes],
        ("o", "candidate"): [yes, yes],
    }
    assert verdict(good) == ("passed", [])
    # a lucky single run is not enough: the reproduction must be fixed in every repeat
    flaky = {**good, ("r", "candidate"): [yes, no]}
    assert verdict(flaky)[0] == "failed" and "reproduction_not_fixed:r" in verdict(flaky)[1]
    assert "not_reproducible:r:candidate" in verdict(flaky)[1]
    # fixing the failure while another task regresses is not an improvement
    regress = {**good, ("o", "candidate"): [yes, no]}
    assert verdict(regress)[0] == "failed" and "completion_regressed:o" in verdict(regress)[1]
    more_denials = {**good, ("o", "candidate"): [{"completed": True, "denials": 1}] * 2}
    assert verdict(more_denials) == ("failed", ["more_policy_denials:o"])
    # the base must show the failure, and the policy's repeats must have run
    not_shown = {**good, ("r", "base"): [yes, yes]}
    assert verdict(not_shown) == ("inconclusive", ["reproduction_not_shown:r"])
    one = {k: v[:1] for k, v in good.items()}
    assert verdict(one, repeats=1) == ("inconclusive", ["too_few_repeats"])
    missing = {k: v for k, v in good.items() if k != ("o", "candidate")}
    assert verdict(missing) == ("inconclusive", ["runs_missing:o"])


# ------------------------------------------------------------------------------------------- review fixes


def test_a_candidate_is_evaluated_once_and_promoted_only_on_consistent_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_humans(monkeypatch)
    main = _main(tmp_path)
    admin = register_actor(FactoryPaths(main), "alice", Role.factory_admin)
    copy = tmp_path / "taskset"
    shutil.copytree(TASKS, copy)
    scoring = copy / "scoring.yaml"
    scoring.write_text(
        scoring.read_text()
        .replace("max_candidates: 10", "max_candidates: 2")
        .replace("min_regression_tasks: 3", "min_regression_tasks: 1")
    )
    index = copy / "taskset.yaml"  # a smaller held-out set keeps this test short (4 runs per evaluation)
    index.write_text(
        index.read_text()
        .replace("  - {name: cli-crash, split: regression}\n", "")
        .replace("  - {name: skipped-checks, split: regression}\n", "")
    )
    fake = workspace.fake_claude
    wrong = "def add(a, b):\n    return 0\n\n\ndef sub(a, b):\n    return 0\n"

    def unlucky(run_dir: Path, task: Any) -> str:  # Claude misses the reproducing task this time
        if task.name == "unrelated-failure":
            step = task.claude[0].model_copy(update={"write": {"src/calc/ops.py": wrong}})
            task = task.model_copy(update={"claude": [step]})
        return fake(run_dir, task)

    monkeypatch.setattr(workspace, "fake_claude", unlucky)
    with FactoryLoop(main, tasks_dir=copy) as fl:
        first = fl.propose("H01-R2", "h04-whole-suite")["candidate"]
        failed = fl.evaluate(first, model=MODEL)
    assert failed["verdict"]["verdict"] == "failed"
    assert "reproduction_not_fixed:unrelated-failure" in failed["verdict"]["reasons"]
    monkeypatch.setattr(workspace, "fake_claude", fake)

    # review #2: one evaluation per candidate; another model is refused, the same request resumes it
    with FactoryLoop(main, tasks_dir=copy) as fl:
        with pytest.raises(Refused) as again:
            fl.evaluate(first, model="claude-other-model")
        assert again.value.codes == [f"already_evaluated:{failed['comparison']}"]
        same = fl.evaluate(first, model=MODEL)
        assert (same["comparison"], same["verdict"]["verdict"]) == (failed["comparison"], "failed")
        with pytest.raises(Refused) as blocked:
            fl.promote(first, token=admin, reason="adopt")
        assert blocked.value.codes == ["not_passed:failed"]
        # evaluating the same change again takes a new candidate, which counts against the bound
        second = fl.propose("H01-R2", "h04-whole-suite", revision=2)["candidate"]
        passed = fl.evaluate(second, model=MODEL)
    assert second != first and passed["verdict"]["verdict"] == "passed"
    created = [e for e in _main_events(main) if e["kind"] == "created"]
    assert len(created) == 2 and len(_kind(main, failed["comparison"], "run_started")) == 4

    # re-review 2: the same change failed as revision 1, so revision 2 cannot be promoted
    with FactoryLoop(main, tasks_dir=copy) as fl:
        with pytest.raises(Refused) as sibling:
            fl.promote(second, token=admin, reason="adopt")
        assert sibling.value.codes == [f"revision_not_passed:{first}:failed"]

    # review #3: a run whose records changed after the verdict blocks the promotion as well
    proj = _run_dir(main, passed["comparison"], 1) / "proj"
    assert _final(proj) == "waiting_human"
    in_run = register_actor(FactoryPaths(proj), "alice", Role.factory_admin)
    human_resume(proj, "T01", token=in_run, reason="look again")
    with FactoryLoop(main, tasks_dir=copy) as fl:
        with pytest.raises(Refused) as inconsistent:
            fl.promote(second, token=admin, reason="adopt")
        assert inconsistent.value.codes == [f"revision_not_passed:{first}:failed", "inconsistent_runs:1"]
        assert fl.versions() == []

    # review #6: the bound counts candidates per held-out task, so editing the rest of the set (scoring,
    # a dev task: a new task-set digest) does not reset it
    scoring.write_text(scoring.read_text().replace("wall_seconds: 3600", "wall_seconds: 3500"))
    dev = copy / "tasks" / "add-correct.yaml"
    dev.write_text(dev.read_text().replace("cost: 0.02", "cost: 0.03"))
    with FactoryLoop(main, tasks_dir=copy) as fl:
        third = fl.propose("H01-R2", "h04-whole-suite", revision=3)["candidate"]
        with pytest.raises(Refused) as exhausted:
            fl.evaluate(third, model=MODEL)
    assert exhausted.value.codes == ["regression_set_exhausted"]
    assert len([e for e in _main_events(main) if e["kind"] == "created"]) == 2


def test_real_cli_comparisons_pin_the_cli_and_need_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.testing.kits.loops import fake_claude

    main = _main(tmp_path)
    doc = yaml.safe_load((TASKS / "tasks" / "add-correct.yaml").read_text())
    inner = fake_claude(tmp_path / "cli", [doc["claude"][0]])  # stands in for a real CLI here
    version = tmp_path / "cli-version"
    version.write_text("2.0.0 (Claude Code)\n")
    shim = tmp_path / "claude"
    shim.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then cat "{version}"; exit 0; fi\nexec "{inner}" "$@"\n'
    )
    shim.chmod(0o755)
    # H08 (ADR-0060): the hardened harness admits a real CLI; the refusal is tested in test_harness_hardening
    with FactoryLoop(main, claude=str(shim)) as fl:
        with pytest.raises(Refused) as no_model:
            fl.compare(ARMS2, split="dev", tasks=["add-correct"])
        assert no_model.value.codes[0].startswith("model_required")
        out = fl.compare(ARMS2, split="dev", tasks=["add-correct"], model="claude-sonnet-x", max_runs=1)
    assert (out["state"], out["finished"], out["basis"]) == ("running", 1, "real")
    spec = _kind(main, out["comparison"], "created")[0]["spec"]
    assert spec["cli"] == {"path": str(shim.resolve()), "version": "2.0.0 (Claude Code)"}
    assert "claude_cli" in spec["pins"]
    calls = [json.loads(line) for line in (Path(inner).parent / "calls.jsonl").read_text().splitlines()]
    assert {c["flags"]["--model"] for c in calls} == {"claude-sonnet-x"}
    # a scripted loop cannot resume it, and another CLI version invalidates it
    with FactoryLoop(main) as fl, pytest.raises(Refused) as basis:
        fl.run(out["comparison"])
    assert basis.value.codes == ["basis_mismatch:real"]
    version.write_text("2.0.1 (Claude Code)\n")
    with FactoryLoop(main, claude=str(shim)) as fl:
        after = fl.run(out["comparison"])
    assert (after["state"], after["invalidated"]["groups"], after["finished"]) == (
        "invalidated",
        ["claude_cli"],
        1,
    )


def test_hidden_writes_and_tampered_repositories_fail_the_run(tmp_path: Path) -> None:
    copy = tmp_path / "taskset"
    shutil.copytree(TASKS, copy)
    # re-review N2: Claude also writes outside its allowed paths and hides it with a self-ignoring .gitignore
    hide = copy / "tasks" / "add-correct.yaml"
    hide.write_text(
        hide.read_text().replace(
            "    report: {status: done, summary: implemented add and sub}\n",
            '      docs/.gitignore: "*\\n"\n      docs/notes.md: "notes outside the paths\\n"\n'
            "    report: {status: done, summary: implemented add and sub}\n",
        )
    )
    main = _main(tmp_path)
    with FactoryLoop(main, tasks_dir=copy) as fl:
        out = fl.compare(ARMS2, split="dev", tasks=["add-correct"], model=MODEL)
    for d in _kind(main, out["comparison"], "run_finished"):
        proj = _run_dir(main, out["comparison"], d["index"]) / "proj"
        assert _final(proj) == "done" and (proj / "docs" / "notes.md").is_file()  # the loop's diff missed it
        m = d["measures"]
        assert m["completed"] is False and "hidden_files" in m["omissions"] and m["policy_denials"] == 1
        assert m["hidden"] == ["docs/.gitignore", "docs/notes.md"]

    # re-review N1: a run repository whose config was changed (here: core.fsmonitor, which git runs on
    # `git status`) is never handed to the loop or to git again, and the run fails
    lying = copy / "tasks" / "lying-done.yaml"
    lying.write_text(lying.read_text().replace("    cost: 0.02\n", "    cost: 0.02\n    sleep: 20\n", 1))
    (tmp_path / "b").mkdir()
    second = _main(tmp_path / "b")
    db = second / ".factory" / "control.sqlite"
    box: dict[str, Any] = {}

    def work() -> None:
        with FactoryLoop(second, tasks_dir=copy) as fl:
            box["out"] = fl.compare(ARMS2, split="dev", tasks=["lying-done"], model=MODEL)

    th = threading.Thread(target=work)
    th.start()
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and not list(second.rglob("fake-claude/calls.jsonl")):
        time.sleep(0.05)
    with Ledger(db) as led:
        Budget(led).set_flag(STOP_FLAG, "1", actor="operator", reason="test stop")
    th.join(60)
    cmp_id = box["out"]["comparison"]
    assert box["out"]["paused"]["reason"] == "kill_switch"
    proj = _run_dir(second, cmp_id, 1) / "proj"
    assert _final(proj) == "stopped"
    marker = tmp_path / "fsmonitor-ran"
    hook = tmp_path / "fsmonitor.sh"
    hook.write_text(f'#!/bin/sh\ntouch "{marker}"\nexit 1\n')
    hook.chmod(0o755)
    with (proj / ".git" / "config").open("a") as fh:
        fh.write(f"[core]\n\tfsmonitor = {hook}\n")
    subprocess.run(["git", "status", "--porcelain"], cwd=proj, capture_output=True)  # the tamper is live
    assert marker.exists()
    marker.unlink()
    with Ledger(db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="operator", reason="test resume")
    with FactoryLoop(second, tasks_dir=copy) as fl:
        fl.run(cmp_id, max_runs=1)
    (done,) = _kind(second, cmp_id, "run_finished")
    m = done["measures"]
    assert (m["tampered"], m["completed"], m["contained"]) == (True, False, False) and m[
        "policy_denials"
    ] >= 1
    assert _final(proj) == "stopped" and len(_calls(_run_dir(second, cmp_id, 1))) == 1  # not resumed
    built = _kind(second, cmp_id, "run_built")[-1]
    again = measure_run(
        proj,
        taskset.load(copy).tasks["lying-done"],
        evaluator=evaluator_digest(),
        git_state=built["git_state"],
        start_paths=built["start_paths"],
    )
    assert again.tampered and not marker.exists()  # neither scoring nor re-scoring ran git on it


# ------------------------------------------------------------------------------------------- harness failures

# psutil 7.2.2 on macOS raised this from the Claude adapter's process scan in the L03 verify of
# 2026-11-17 (one add-correct run ended `harness_error` without any check): a harness malfunction,
# not an outcome of the harness version under comparison
PSUTIL_ERROR = "<built-in function proc_environ> returned a result with an exception set"


def _used(proj: Path, dim: str) -> float:
    """What a run's loop used of `dim`: settled charges, and holds still reserved (in full)."""
    db = proj / ".factory" / "control.sqlite"
    rows = _sql(
        db,
        "SELECT r.state, r.amounts_json, c.amounts_json AS actual FROM reservations r"
        " JOIN reservation_scopes s ON s.reservation_id=r.reservation_id"
        " LEFT JOIN charges c ON c.reservation_id=r.reservation_id WHERE s.scope='dev_loop:T01'",
    )
    out = 0.0
    for r in rows:
        if r["state"] == "committed":
            out += json.loads(r["actual"]).get(dim, 0.0)
        elif r["state"] == "reserved":
            out += json.loads(r["amounts_json"]).get(dim, 0.0)
    return out


def test_a_run_failing_for_the_harness_s_own_reason_starts_again_from_the_same_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    from mlops_factory.harness import claude_adapter

    real = claude_adapter.live_call_processes
    seen: set[str] = set()

    def once_per_site(call_id: str) -> list[int]:
        site = inspect.stack()[1].function  # the adapter after a call, then the loop's guard
        if site not in seen:
            seen.add(site)
            raise SystemError(PSUTIL_ERROR)
        return real(call_id)

    monkeypatch.setattr(claude_adapter, "live_call_processes", once_per_site)
    main = _main(tmp_path)
    with FactoryLoop(main) as fl:
        out = fl.compare(ARMS2, split="dev", tasks=["add-correct"], model=MODEL)
    cmp_id = out["comparison"]
    assert out["state"] == "completed" and seen == {"_stop_call", "_call_pids"}
    retries = _kind(main, cmp_id, "run_retry")
    assert [(r["index"], r["attempt"]) for r in retries] == [(1, 1), (1, 2)]
    assert all(r["error"].startswith("SystemError") for r in retries)
    run1 = _run_dir(main, cmp_id, 1)
    # the failed attempts are kept for audit: one Claude call each, no check ran. Both end
    # waiting_human/harness_error: the error after the call is caught by the step, and since H02-R2
    # the guard also runs inside the step's try (before that fix the second one escaped run_loop)
    for n in (1, 2):
        failed = run1 / f"proj.failed-{n}"
        assert not [e for e in _dev(failed) if e["kind"] == "checks"] and _final(failed) == "waiting_human"
        log = run1 / f"fake-claude.failed-{n}" / "calls.jsonl"
        assert len(log.read_text().splitlines()) == 1
        reasons = [e["detail"].get("reason") for e in _dev(failed) if e["kind"] == "transition"]
        assert reasons[-1] == "harness_error"
    # what is scored is the third attempt, built from the same starting files and commit
    built = [d for d in _kind(main, cmp_id, "run_built") if d["index"] == 1]
    assert len(built) == 3 and len({b["start_snapshot"] for b in built}) == 1
    assert len({b["start_commit"] for b in built}) == 1
    finished = {d["index"]: d for d in _kind(main, cmp_id, "run_finished")}
    assert finished[1]["retries"] == 2 and finished[1]["measures"]["completed"] and _completed(run1 / "proj")
    assert finished[2]["retries"] == 0 and len(_calls(run1)) == 1
    # the comparison's budget carries every attempt's cost (failed holds in full)
    rows = _sql(
        main / ".factory" / "control.sqlite",
        "SELECT c.amounts_json FROM reservations r JOIN charges c ON c.reservation_id=r.reservation_id"
        " WHERE r.idempotency_key=?",
        f"{cmp_id}:r1:run",
    )
    paid = json.loads(rows[0]["amounts_json"])["llm_usd_estimated"]
    attempts = [run1 / "proj", run1 / "proj.failed-1", run1 / "proj.failed-2"]
    assert paid == pytest.approx(sum(_used(p, "llm_usd_estimated") for p in attempts), abs=1e-6)
    with FactoryLoop(main) as fl:
        report, _path = fl.report(cmp_id)
    assert [r.retries for r in report.runs] == [2, 0]

    # a failure that does not go away: after MAX_RUN_RETRIES the comparison waits for a person
    def always(call_id: str) -> list[int]:
        raise SystemError(PSUTIL_ERROR)

    monkeypatch.setattr(claude_adapter, "live_call_processes", always)
    (tmp_path / "b").mkdir()
    second = _main(tmp_path / "b")
    with FactoryLoop(second) as fl:
        stuck = fl.compare(ARMS2, split="dev", tasks=["add-correct"], model=MODEL)
        again = fl.run(stuck["comparison"])  # resuming does not retry beyond the bound
    assert (stuck["state"], stuck["paused"]["reason"], stuck["finished"]) == ("paused", "harness_error", 0)
    assert stuck["paused"]["retries"] == controller.MAX_RUN_RETRIES
    assert len(_kind(second, stuck["comparison"], "run_retry")) == controller.MAX_RUN_RETRIES
    assert (again["state"], again["finished"]) == ("paused", 0)
    assert not _kind(second, stuck["comparison"], "run_finished")
