"""A06-S1 (M11): the `factory quick` commands: arguments, one line of JSON, exit codes, list, show, report.

A06-S1  `run` needs --data and --target (unless --resume), checks every option and answers with ONE line of
        JSON (run id, whether the run directory was created, state, task, primary metric, the test values of
        the final model and of the baselines, verdicts, the report location, steps, warnings, exit code,
        reason). Exit codes: 0 succeeded, 1 refused or failed, 64 usage error, 73 another training holds the
        lease, 75 stopped by the kill switch, 3 outside a project. A refusal before the run exists creates no
        run directory. stdout holds the JSON and nothing else; stderr is one reason code at most; an
        unexpected exception is reported by its class name only. `list`, `show` and `report` read a run
        from its id; `--resume` continues a stopped run (alone) and returns a succeeded run's stored result.
        Importing the CLI stays light.

The mounted app is a wrapper that mimics `cli/main.py` (`app.add_typer(quick_app, name="quick")`); the real
`main.py` line is the orchestrator's. Two real runs (a CLI run and an API run stopped by the kill switch and
resumed through the CLI) are the only slow parts.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import cli as quick_cli
from mlops_factory.quick import pipeline
from mlops_factory.quick.cli import OUTPUT_KEYS, quick_app
from mlops_factory.quick.ids import RUN_ID_RE, QuickPaths, new_run_id
from mlops_factory.quick.manifest import RunManifest, RunStore, atomic_write_bytes
from mlops_factory.quick.request import QuickRequest
from mlops_factory.runtime import exclusive

CANARY = "CANARY_a06cli"
ROOT_ENV = "FACTORY_PROJECT_ROOT"
SAFE_REASON = r"^quick: [a-z_]+( [A-Za-z_]+)?$"

app = typer.Typer()
app.add_typer(quick_app, name="quick")


class Result:
    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.out, self.err = code, out, err

    @property
    def json(self) -> dict[str, Any]:
        lines = self.out.splitlines()
        assert len(lines) == 1, self.out  # ONE line on stdout
        payload = json.loads(lines[0])
        assert isinstance(payload, dict)
        assert lines[0] == json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
        return payload


def invoke(root: Path | None, *args: str) -> Result:
    env: dict[str, str | None] = {
        "FACTORY_NO_NETWORK": "1",
        "FACTORY_QUICK_DISABLE_BOOSTERS": "1",
        ROOT_ENV: None if root is None else str(root),
    }
    result = CliRunner().invoke(app, ["quick", *args], env=env, catch_exceptions=False)
    return Result(result.exit_code, result.stdout, result.stderr)


def make_project(tmp: Path, name: str = "proj") -> Path:
    root = tmp / name
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    return root


def frame(n: int = 120, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "kind": rng.choice([f"{CANARY}-u", f"{CANARY}-v"], size=n),
            "y": 2 * x1 - x2 + 0.3 * rng.normal(size=n),
            "label": (x1 > 0).astype(int),
        }
    )


def write_csv(root: Path, name: str = "d.csv", **frame_kw: Any) -> Path:
    path = root / name
    frame(**frame_kw).to_csv(path, index=False)
    return path


def quick_dirs(root: Path) -> list[str]:
    base = root / ".factory" / "quick"
    return sorted(p.name for p in base.iterdir()) if base.exists() else []


def set_kill_switch(root: Path, value: str) -> None:
    with Ledger(FactoryPaths(root).control_db) as led:
        Budget(led).set_flag(STOP_FLAG, value, actor="test", reason="a06 cli test")


@pytest.fixture
def proj(tmp_path: Path) -> Path:
    root = make_project(tmp_path)
    write_csv(root)
    return root


def assert_refusal(
    r: Result, code: int, reason: str, *, created: bool = False, state: str | None = None
) -> dict[str, Any]:
    payload = r.json
    assert r.code == code and payload["exit_code"] == code and payload["reason"] == reason
    assert set(payload) == set(OUTPUT_KEYS)
    assert payload["run_created"] is created
    # a refusal about a run that exists shows the state the run is really in
    assert payload["state"] == (state or ("stopped" if code == 75 else "failed"))
    assert r.err.strip().startswith(f"quick: {reason}") and len(r.err.splitlines()) == 1
    return payload


# ======================================================================================= usage errors (64)


def test_s1_run_needs_data_and_target_unless_it_resumes(proj: Path) -> None:
    for args in ([], ["--target", "y"], ["--data", str(proj / "d.csv")]):
        r = invoke(proj, "run", *args)
        assert_refusal(r, 64, "invalid_argument")
    assert quick_dirs(proj) == []


@pytest.mark.parametrize(
    "args",
    [
        ["--trials", "0"],
        ["--trials", "201"],
        ["--minutes", "0"],
        ["--minutes", "31"],  # over the lite profile's 30 minutes
        ["--seed", "-1"],
        ["--profile", "huge"],
        ["--task", "weird"],
        ["--exclude", "y"],  # the target cannot be excluded
        ["--time-column", "y"],  # nor be the time column
    ],
)
def test_s1_an_option_out_of_range_or_of_a_bad_combination_is_a_usage_error(
    proj: Path, args: list[str]
) -> None:
    r = invoke(proj, "run", "--data", str(proj / "d.csv"), "--target", "y", *args)
    assert_refusal(r, 64, "invalid_argument")
    assert quick_dirs(proj) == []  # a 64 never creates the run directory


def test_s1_time_and_group_columns_cannot_be_used_together(proj: Path) -> None:
    r = invoke(
        proj,
        "run",
        "--data",
        str(proj / "d.csv"),
        "--target",
        "y",
        "--time-column",
        "x1",
        "--group-column",
        "x2",
    )
    assert_refusal(r, 64, "time_group_conflict")
    assert quick_dirs(proj) == []


@pytest.mark.parametrize(
    "extra",
    [["--target", "nope"], ["--exclude", "nope"], ["--time-column", "nope"], ["--group-column", "nope"]],
)
def test_s1_a_column_that_is_not_in_the_header_is_a_usage_error(proj: Path, extra: list[str]) -> None:
    args = ["--data", str(proj / "d.csv"), "--target", "y", *extra]
    r = invoke(proj, "run", *args)
    payload = assert_refusal(r, 64, "column_not_found")
    assert "nope" not in r.out + r.err and payload["run_id"] is not None  # the name is not echoed
    assert quick_dirs(proj) == []


@pytest.mark.parametrize(
    "args",
    [
        ["--task", "regression", "--metric", "roc_auc"],
        ["--metric", "bogus"],
        ["--task", "auto", "--metric", "x"],
    ],
)
def test_s1_a_metric_the_task_does_not_allow_is_a_usage_error(proj: Path, args: list[str]) -> None:
    r = invoke(proj, "run", "--data", str(proj / "d.csv"), "--target", "y", *args)
    assert_refusal(r, 64, "metric_not_allowed")
    assert quick_dirs(proj) == []


def test_s1_resume_stands_alone_and_needs_a_known_run(proj: Path) -> None:
    rid = new_run_id()
    for other in (
        ["--data", "x.csv"],
        ["--target", "y"],
        ["--trials", "3"],
        ["--exclude", "a"],
        ["--seed", "1"],
    ):
        assert_refusal(invoke(proj, "run", "--resume", rid, *other), 64, "resume_with_args")
    assert_refusal(invoke(proj, "run", "--resume", "not-a-run-id"), 64, "run_not_found")
    r = invoke(proj, "run", "--resume", rid)  # well formed, but there is no such run
    payload = assert_refusal(r, 64, "run_not_found")
    assert payload["run_id"] == rid
    bad = invoke(proj, "run", "--resume", f"{CANARY} ../x")
    assert bad.json["run_id"] is None and CANARY not in bad.out + bad.err  # an argument is not echoed back
    assert quick_dirs(proj) == []


def test_s1_a_value_that_is_not_a_number_is_a_click_usage_error(proj: Path) -> None:
    result = CliRunner().invoke(
        app,
        ["quick", "run", "--data", "d.csv", "--target", "y", "--trials", "many"],
        env={ROOT_ENV: str(proj)},
    )
    assert result.exit_code == 2  # Click's code; `cli.main.main` turns every usage error into 64
    assert not result.stdout.strip().startswith("{")


# ======================================================================================= 1, 3, 73, 75


def test_s1_an_input_that_is_refused_is_exit_1_and_creates_no_run(proj: Path) -> None:
    link = proj / "link.csv"
    link.symlink_to(proj / "d.csv")
    txt = proj / "d.txt"
    txt.write_text("a,b\n1,2\n", encoding="utf-8")
    inside = proj / ".factory" / "data"
    inside.mkdir(parents=True)
    shutil.copy(proj / "d.csv", inside / "d.csv")
    for path in (link, txt, inside / "d.csv", proj / "missing.csv"):
        r = invoke(proj, "run", "--data", str(path), "--target", "y")
        payload = assert_refusal(r, 1, "path_refused")
        assert str(path.name) not in r.out + r.err and payload["task"] is None and payload["steps"] is None
    assert quick_dirs(proj) == []


def test_s1_outside_a_project_is_exit_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no pyproject with the project marker above a temporary directory
    for args in (
        ["run", "--data", "d.csv", "--target", "y"],
        ["list"],
        ["show", new_run_id()],
        ["report", new_run_id()],
        ["run", "--resume", new_run_id()],
    ):
        r = invoke(None, *args)
        assert r.code == 3 and r.json["exit_code"] == 3 and r.json["reason"] == "outside_project"
        assert r.json["run_created"] is False and r.err.strip() == "quick: outside_project"
    # a usage error is found before the project is looked for
    assert invoke(None, "run", "--target", "y").code == 64


def test_s1_a_training_in_progress_is_exit_73_and_creates_no_run(proj: Path) -> None:
    with exclusive.hold(FactoryPaths(proj), "training", detail="another"):
        r = invoke(proj, "run", "--data", str(proj / "d.csv"), "--target", "y")
    assert_refusal(r, 73, "lease_busy")
    assert quick_dirs(proj) == []
    with exclusive.hold(FactoryPaths(proj), "load_test", detail="another"):  # a load test excludes it too
        assert invoke(proj, "run", "--data", str(proj / "d.csv"), "--target", "y").code == 73
    assert quick_dirs(proj) == []


def test_s1_the_kill_switch_is_exit_75_and_creates_no_run(proj: Path) -> None:
    set_kill_switch(proj, "1")
    r = invoke(proj, "run", "--data", str(proj / "d.csv"), "--target", "y")
    payload = assert_refusal(r, 75, "kill_switch_set")
    assert payload["state"] == "stopped" and RUN_ID_RE.fullmatch(
        payload["run_id"]
    )  # an id was drawn, no run made
    assert quick_dirs(proj) == []
    with Ledger(FactoryPaths(proj).control_db) as led:
        events = [e for e in led.events(payload["run_id"]) if e["entity"] == "quick_run"]
    assert [e["kind"] for e in events] == ["stopped"] and events[0]["detail"]["run_created"] is False


def test_s1_a_run_that_fails_is_exit_1_with_its_reason_and_its_run(proj: Path) -> None:
    one_class = proj / "one.csv"
    frame().assign(y=1).to_csv(one_class, index=False)
    r = invoke(proj, "run", "--data", str(one_class), "--target", "y", "--trials", "2", "--minutes", "1")
    payload = assert_refusal(r, 1, "single_class", created=True)
    assert RUN_ID_RE.fullmatch(payload["run_id"]) and quick_dirs(proj) == [payload["run_id"]]
    assert (
        payload["test_value"] is None and payload["report"] is None and payload["warnings"] == 1
    )  # small_data
    assert [s["state"] for s in payload["steps"]][:3] == ["done", "failed", "pending"]
    # `show` reads the same failed run; `--resume` does not continue it (1, not_resumable)
    shown = invoke(proj, "show", payload["run_id"])
    assert shown.code == 0 and shown.json["state"] == "failed" and shown.json["reason"] == "single_class"
    again = invoke(proj, "run", "--resume", payload["run_id"])
    assert_refusal(again, 1, "not_resumable", created=True)


def test_s1_an_unexpected_exception_is_reported_by_its_class_name_only(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise RuntimeError(f"{CANARY} secret cell value")

    monkeypatch.setattr(pipeline, "run_quick", boom)
    r = invoke(proj, "run", "--data", str(proj / "d.csv"), "--target", "y")
    payload = r.json
    assert r.code == 1 and payload["reason"] == "internal_error" and payload["state"] == "failed"
    assert payload["exception"] == "RuntimeError" and payload["exit_code"] == 1
    assert CANARY not in r.out + r.err and "secret" not in r.out + r.err
    assert r.err.strip() == "quick: internal_error RuntimeError"


# ======================================================================================= a real run


@pytest.fixture(scope="module")
def cli_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Result]:
    """A real regression run through `quick run` (the only slow call of the CLI tests)."""
    root = make_project(tmp_path_factory.mktemp("a06cli"))
    csv = write_csv(root, "reg.csv", n=240)  # a test split of 36 rows: enough for a verdict
    return root, invoke(root, "run", "--data", str(csv), "--target", "y", "--trials", "2", "--minutes", "1")


def test_s1_run_prints_one_json_line_with_the_run_and_exits_0(cli_run: tuple[Path, Result]) -> None:
    root, r = cli_run
    payload = r.json
    assert (
        r.code == 0 and r.err == "" and set(payload) == set(OUTPUT_KEYS)
    )  # silent on stderr when it succeeds
    run_id = payload["run_id"]
    assert RUN_ID_RE.fullmatch(run_id) and run_id.startswith(datetime.now().strftime("%Y%m%d"))
    assert payload["run_created"] is True and payload["state"] == "succeeded" and payload["exit_code"] == 0
    assert (
        payload["task"] == "regression" and payload["primary_metric"] == "mae" and payload["reason"] is None
    )
    for key in ("test_value", "dummy_value", "linear_value"):
        assert isinstance(payload[key], float) and payload[key] >= 0
    assert payload["best_family"] in {"hgb", "ridge", "linear_baseline"}
    assert payload["verdict_vs_dummy"] in {"better", "worse", "no_detectable_difference", "inconclusive"}
    assert payload["verdict_vs_dummy"] == "better"  # the target is a clean function of x1 and x2
    assert [s["step"] for s in payload["steps"]] == list(quick_dirs_steps()) and {
        s["state"] for s in payload["steps"]
    } == {"done"}
    assert isinstance(payload["warnings"], int)
    assert payload["report"] == f".factory/reports/quick/{run_id}/report.md"
    assert payload["summary"] == f".factory/reports/quick/{run_id}/summary.json"
    assert (root / payload["report"]).is_file() and (root / payload["summary"]).is_file()
    # nothing of the table or of the file's place leaves: not a value, not the data path
    assert CANARY not in r.out and "reg.csv" not in r.out and str(root) not in r.out
    assert quick_dirs(root) == [run_id]


def quick_dirs_steps() -> tuple[str, ...]:
    from mlops_factory.quick.results import STEP_NAMES

    return STEP_NAMES


def test_s1_show_list_and_resume_read_a_run_from_its_id(cli_run: tuple[Path, Result]) -> None:
    root, ran = cli_run
    run_id = ran.json["run_id"]
    shown = invoke(root, "show", run_id)
    assert shown.code == 0 and shown.err == ""
    expect = dict(ran.json)
    assert shown.json == expect  # `show` says what `run` said (nothing about the invocation differs)
    listed = invoke(root, "list")
    payload = listed.json
    assert listed.code == 0 and payload["count"] == 1 and payload["limit"] == 20 and payload["exit_code"] == 0
    (row,) = payload["runs"]
    assert row["run_id"] == run_id and row["state"] == "succeeded"
    assert row["task"] == "regression" and row["primary_metric"] == "mae" and row["created_at"]
    # `--resume` of a succeeded run returns the stored result and runs nothing
    before = sorted(str(p) for p in (root / ".factory" / "quick" / run_id).rglob("*"))
    again = invoke(root, "run", "--resume", run_id)
    assert again.code == 0 and again.json == ran.json
    assert sorted(str(p) for p in (root / ".factory" / "quick" / run_id).rglob("*")) == before
    assert invoke(root, "show", new_run_id()).code == 64
    assert_refusal(invoke(root, "show", "bad"), 64, "run_not_found")


def test_s1_report_rebuilds_the_report_and_excludes_a_running_run(cli_run: tuple[Path, Result]) -> None:
    root, ran = cli_run
    run_id = ran.json["run_id"]
    report_dir = root / ".factory" / "reports" / "quick" / run_id
    before = {p.name: p.read_bytes() for p in report_dir.rglob("*") if p.is_file()}
    shutil.rmtree(report_dir)
    rebuilt = invoke(root, "report", run_id)
    assert rebuilt.code == 0 and rebuilt.err == "" and rebuilt.json["report"] == ran.json["report"]
    assert {p.name: p.read_bytes() for p in report_dir.rglob("*") if p.is_file()} == before
    assert rebuilt.json["run_created"] is True and rebuilt.json["exit_code"] == 0
    assert CANARY not in rebuilt.out
    # the shared lock `quick-<run id>.lock` is held (a run is executing): 73, nothing is written
    with pipeline.run_lock(QuickPaths(FactoryPaths(root), run_id)):
        busy = invoke(root, "report", run_id)
        assert_refusal(busy, 73, "lease_busy", created=True, state="succeeded")
        assert busy.json["run_id"] == run_id
        assert invoke(root, "run", "--resume", run_id).code == 73
    assert_refusal(invoke(root, "report", new_run_id()), 64, "run_not_found")
    assert_refusal(invoke(root, "report", "x"), 64, "run_not_found")


def test_s1_a_stopped_run_is_resumed_by_its_id(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    csv = write_csv(root, "reg.csv")

    def raise_the_switch(name: str) -> None:
        if name == "split":
            set_kill_switch(root, "1")

    qr = pipeline.run_quick(
        FactoryPaths(root),
        QuickRequest(data=str(csv), target="y", trials=2, minutes=1),
        before_step=raise_the_switch,
    )
    run_id = qr.run_id
    assert qr.outcome.state == "stopped" and qr.outcome.exit_code == 75
    shown = invoke(root, "show", run_id)  # a stopped run is shown as it is
    assert shown.code == 0 and shown.json["state"] == "stopped" and shown.json["reason"] == "kill_switch_set"
    assert [s["state"] for s in shown.json["steps"]] == ["done", "done"] + ["pending"] * 8
    assert shown.json["test_value"] is None and shown.json["report"] is None
    listed = invoke(root, "list").json["runs"]
    assert [(r["run_id"], r["state"], r["task"]) for r in listed] == [(run_id, "stopped", "regression")]
    # still stopped: the resume is refused with 75 and the run is kept
    held = invoke(root, "run", "--resume", run_id)
    payload = assert_refusal(held, 75, "kill_switch_set", created=True)
    assert payload["run_id"] == run_id and quick_dirs(root) == [run_id]
    set_kill_switch(root, "0")
    resumed = invoke(root, "run", "--resume", run_id)
    assert resumed.code == 0 and resumed.json["state"] == "succeeded" and resumed.json["run_id"] == run_id
    assert resumed.json["test_value"] is not None and resumed.json["report"] is not None
    assert (root / resumed.json["report"]).is_file() and quick_dirs(root) == [run_id]


# ======================================================================================= review fixes


class Crash(BaseException):  # a process that dies: not an Exception, so nothing handles it
    pass


def _crash_before(step: str) -> Any:
    def hook(name: str) -> None:
        if name == step:
            raise Crash

    return hook


@pytest.mark.parametrize(
    "args",
    [
        ["--data", "d.csv", "--target", "y", "--trials", "0"],
        ["--data", "d.csv", "--target", "y", "--minutes", "0"],
        ["--data", "d.csv", "--target", "y", "--task", "bogus"],
        ["--data", "d.csv", "--target", "y", "--time-column", "a", "--group-column", "b"],
        ["--data", "d.csv"],
        [],
        ["--data", "d.csv", "--target", "nope"],
    ],
)
def test_s1_every_refusal_before_the_launch_shows_the_run_id_it_drew(proj: Path, args: list[str]) -> None:
    # design 18 section 4.1: a run that stops before it starts still has its id (run_created false)
    first, second = invoke(proj, "run", *args), invoke(proj, "run", *args)
    for r in (first, second):
        payload = r.json
        assert r.code in (1, 64) and payload["run_created"] is False
        assert RUN_ID_RE.fullmatch(payload["run_id"]), payload
    assert first.json["run_id"] != second.json["run_id"]
    assert quick_dirs(proj) == []  # an id, not a directory


def test_s1_outside_a_project_a_new_run_still_shows_its_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    r = invoke(None, "run", "--data", "d.csv", "--target", "y")
    assert r.code == 3 and RUN_ID_RE.fullmatch(r.json["run_id"]) and r.json["run_created"] is False
    assert invoke(None, "list").json["run_id"] is None  # no run is being made: no id


def test_s1_a_relative_data_path_is_stored_absolute_and_a_resume_does_not_need_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_project(tmp_path)
    write_csv(root, "rel.csv")
    (root / "link.csv").symlink_to(root / "rel.csv")
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(root)
    # a symlink is still refused through a relative path (abspath, not realpath), and nothing is created
    refused = invoke(root, "run", "--data", "link.csv", "--target", "y")
    assert_refusal(refused, 1, "path_refused")
    assert quick_dirs(root) == []
    # killed before the intake finished: the request is stored, the intake has not run
    original = pipeline.run_quick

    def killed(fpaths: Any, request: Any, **kw: Any) -> Any:
        return original(fpaths, request, before_step=_crash_before("intake"), **kw)

    monkeypatch.setattr(pipeline, "run_quick", killed)
    with pytest.raises(Crash):
        invoke(root, "run", "--data", "rel.csv", "--target", "y", "--trials", "2", "--minutes", "1")
    monkeypatch.setattr(pipeline, "run_quick", original)
    (run_id,) = quick_dirs(root)
    store = RunStore(QuickPaths(FactoryPaths(root), run_id))
    manifest = store.read_manifest()
    assert manifest.state == "running" and manifest.done_steps() == []
    assert store.read_request().data == os.path.abspath(root / "rel.csv")  # absolute, as typed from `root`
    # nothing the design keeps out of manifest.json: no path, no column name
    text = (root / ".factory" / "quick" / run_id / "manifest.json").read_text(encoding="utf-8")
    assert "rel.csv" not in text and str(root) not in text
    # resumed from another directory: the run goes on (the relative path would not be found here)
    monkeypatch.chdir(other)
    resumed = invoke(root, "run", "--resume", run_id)
    assert resumed.code == 0 and resumed.json["state"] == "succeeded" and resumed.json["run_id"] == run_id
    assert resumed.json["steps"] == [{"step": s, "state": "done"} for s in quick_dirs_steps()]


def test_s1_report_before_final_says_not_ready_with_the_real_state_and_a_busy_run_is_running(
    tmp_path: Path,
) -> None:
    root = make_project(tmp_path)
    csv = write_csv(root, "reg.csv")
    request = QuickRequest(data=str(csv), target="y", trials=2, minutes=1)
    with pytest.raises(Crash):
        pipeline.run_quick(FactoryPaths(root), request, before_step=_crash_before("split"))
    (crashed,) = quick_dirs(root)

    def stop_at_split(name: str) -> None:
        if name == "split":
            set_kill_switch(root, "1")

    stopped = pipeline.run_quick(FactoryPaths(root), request, before_step=stop_at_split)
    set_kill_switch(root, "0")
    assert stopped.outcome.state == "stopped"
    for run_id, state in ((crashed, "running"), (stopped.run_id, "stopped")):
        r = invoke(root, "report", run_id)
        payload = r.json
        assert r.code == 1 and payload["reason"] == "not_ready" and payload["exit_code"] == 1
        assert payload["state"] == state and payload["run_created"] is True and payload["run_id"] == run_id
        assert [s["state"] for s in payload["steps"]][:2] == ["done", "done"] and payload["report"] is None
        assert r.err.strip() == "quick: not_ready"
        assert not (root / ".factory" / "reports" / "quick" / run_id).exists()  # nothing was written
    # a run that is `running` and busy (the per-run lock is held) is reported as running, not as failed
    paths = QuickPaths(FactoryPaths(root), crashed)
    with pipeline.run_lock(paths):
        for args in (["report", crashed], ["run", "--resume", crashed]):
            busy = invoke(root, *args)
            payload = busy.json
            assert busy.code == 73 and payload["reason"] == "lease_busy" and payload["run_created"] is True
            assert payload["state"] == "running" and payload["run_id"] == crashed
    # both are still resumable: nothing above changed them
    assert RunStore(paths).read_manifest().state == "running"


def test_s1_the_wall_seconds_of_a_step_are_stored_once_per_step(tmp_path: Path) -> None:
    paths = QuickPaths(FactoryPaths(make_project(tmp_path)), new_run_id())
    paths.create_run_dirs()
    pipeline._add_resources(paths, "tune", 5.0)
    pipeline._add_resources(paths, "features", 1.0)
    first = pipeline._read_resources(paths)
    pipeline._add_resources(paths, "tune", 5.0)  # the step ran again after a crash before its checkpoint
    assert pipeline._read_resources(paths) == first and first[0] == pytest.approx(6.0)
    pipeline._add_resources(paths, "tune", 7.0)  # the new run of the step replaces the old note
    assert pipeline._read_resources(paths)[0] == pytest.approx(8.0)


# ======================================================================================= list


def _fake_run(root: Path, when: datetime, *, state: str = "failed") -> str:
    """A stored run (manifest and request only) made at `when`, for the order of `list`."""
    paths = QuickPaths(FactoryPaths(root), new_run_id(when))
    paths.create_run_dirs()
    request = QuickRequest(data="d.csv", target="y")
    manifest = RunManifest.new(paths.run_id, request, now=when.strftime("%Y-%m-%dT%H:%M:%S.000000Z"))
    store = RunStore(paths)
    store.create(request, manifest)
    reason = None if state == "succeeded" else "single_class"
    store.update_manifest(lambda m: m.with_state(state, reason=reason))  # type: ignore[arg-type]
    return paths.run_id


def test_s1_list_shows_the_runs_newest_first_from_the_manifests(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    assert invoke(root, "list").json["runs"] == []  # no `.factory/quick` yet
    oldest = _fake_run(root, datetime(2026, 1, 5, 9, 0, 0), state="failed")
    middle = _fake_run(root, datetime(2026, 3, 1, 8, 0, 0), state="stopped")
    newest = _fake_run(root, datetime(2026, 3, 1, 17, 30, 0), state="succeeded")
    (root / ".factory" / "quick" / "not-a-run").mkdir()  # not a run: ignored
    (root / ".factory" / "quick" / "stray.txt").write_text("x", encoding="utf-8")
    r = invoke(root, "list")
    runs = r.json["runs"]
    assert [x["run_id"] for x in runs] == [newest, middle, oldest]
    assert [x["state"] for x in runs] == ["succeeded", "stopped", "failed"]
    assert r.json["count"] == 3 and all(x["task"] is None for x in runs)  # nothing was run: no task to show
    limited = invoke(root, "list", "--limit", "2").json
    assert [x["run_id"] for x in limited["runs"]] == [newest, middle] and limited["limit"] == 2
    assert_refusal(invoke(root, "list", "--limit", "0"), 64, "invalid_argument")
    # a manifest that does not verify is listed as unreadable, last among its date, and does not stop the list
    broken = _fake_run(root, datetime(2026, 3, 1, 12, 0, 0))
    atomic_write_bytes(
        root / ".factory" / "quick" / broken / "manifest.json", b'{"digest": "x", "body": {}}\n'
    )
    again = invoke(root, "list").json["runs"]
    assert [x["run_id"] for x in again][:1] == [newest] and broken in [x["run_id"] for x in again]
    entry = next(x for x in again if x["run_id"] == broken)
    assert entry["state"] == "unreadable" and entry["reason"] == "run_corrupt"
    # `show` of it is exit 1 run_corrupt, by reason only
    assert_refusal(invoke(root, "show", broken), 1, "run_corrupt", created=True)


# ======================================================================================= the module


def _child(code: str) -> dict[str, bool]:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={"FACTORY_NO_NETWORK": "1", "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert isinstance(loaded, dict)
    return loaded


def test_s1_importing_the_cli_and_the_pipeline_stays_light() -> None:
    banned = (
        "mlflow",
        "matplotlib",
        "matplotlib.pyplot",
        "xgboost",
        "lightgbm",
        "torch",
        "mlops_factory.tabular",
        "mlops_factory.orchestration.ledger",
        "mlops_factory.control.ledger",
    )
    for module, extra in (
        ("mlops_factory.quick.cli", ("pandas", "numpy", "sklearn", "optuna")),
        ("mlops_factory.quick.pipeline", ()),
    ):
        loaded = _child(
            f"""
            import json, sys
            import {module}
            names = {banned + extra!r}
            print(json.dumps({{m: (m in sys.modules) for m in names}}))
            """
        )
        assert not [m for m, present in loaded.items() if present], (module, loaded)


def test_s1_the_module_has_no_dev_import_pickle_or_network() -> None:
    for module in (quick_cli, pipeline):
        source = Path(str(module.__file__)).read_text(encoding="utf-8")
        for forbidden in (
            "mlops_factory.testing",
            "mlops_factory.harness",
            "import pickle",
            "joblib",
            "requests",
        ):
            assert forbidden not in source, (module.__name__, forbidden)
        assert "http://" not in source and "https://" not in source


def test_s1_the_four_commands_and_the_options_of_run_exist() -> None:
    names = {c.name or (c.callback.__name__ if c.callback else "") for c in quick_app.registered_commands}
    assert names == {"run", "list", "show", "report"}
    result = CliRunner().invoke(app, ["quick", "run", "--help"])
    assert result.exit_code == 0
    for option in (
        "--data",
        "--target",
        "--task",
        "--time-column",
        "--group-column",
        "--exclude",
        "--metric",
        "--trials",
        "--minutes",
        "--seed",
        "--profile",
        "--resume",
    ):
        assert option in result.stdout, option
