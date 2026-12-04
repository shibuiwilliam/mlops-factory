"""I12 (ADR-0078): the timing tool and the baseline report.

S1 runs the tool with fake commands in temporary projects (no real test suite is run here); where the
real commands matter, they are built or read, never run. S2 reads the committed report: the baseline
values, the conditions, and the file counts recomputed from the git history.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import psutil
import pytest
import typer
import yaml

from mlops_factory.contracts.tasks import OFFLINE_MARKER_EXPR

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "dev" / "timing.py"
COMMITTED = ROOT / "docs" / "dev" / "report" / "m13-speed.md"
ADR = ROOT / "docs" / "dev" / "adr" / "0078-development-speed-and-ty.md"
CLI = "mlops_factory.cli.main"
# the baseline's marker expression (a record of the tree before M13: kept as it was)
MARK = "not network and not real_claude and not isolated"
# what the tool runs today: the one offline expression (G06 added the real-agent markers)
MARK_NOW = OFFLINE_MARKER_EXPR

# The baseline is a record of the tree BEFORE the changes of M13, so what it must hold is written here
# and does not follow the current commands: the static checks of `factory check`, the console check, the
# regression pytest, `factory check` and the pytest of one console screen task.
STATIC_AT_BASELINE = ("ruff-format", "ruff-lint", "mypy", "schema-drift")
REQUIRED_STEPS = (
    *STATIC_AT_BASELINE,
    "console-check",
    "regression-pytest",
    "factory-check",
    "screen-task-pytest",
)
WORKERS_AT_BASELINE = {"regression-pytest": 8, "factory-check": 8, "screen-task-pytest": 4}
TIERS = {"unit", "property", "integration", "security", "scenarios"}


def _load_tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("i12_timing_tool", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


timing = _load_tool()
# the head of a script run in a child process that imports the tool
IMPORT_TOOL = f"""import importlib.util, sys
spec = importlib.util.spec_from_file_location("t", {str(TOOL)!r})
t = importlib.util.module_from_spec(spec)
sys.modules["t"] = t
spec.loader.exec_module(t)
"""


# ------------------------------------------------------------- helpers


def _git(root: Path, *args: str) -> str:
    base = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    base += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    return subprocess.run([*base, *args], cwd=root, check=True, capture_output=True, text=True).stdout


def _commit(root: Path, files: dict[str, str], message: str) -> str:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)
    return _git(root, "rev-parse", "HEAD").strip()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    _git(root, "init", "-q")
    _commit(root, {".gitignore": ".factory/\nconsole/node_modules/\nmarks/\n", "a.txt": "a\n"}, "first")
    (root / "marks").mkdir()
    return root


@pytest.fixture
def short_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, seconds in (
        ("SAMPLE_INTERVAL_S", 0.2),
        ("SETTLE_S", 0.5),
        ("INTERRUPT_GRACE_S", 20.0),  # only used up when the command itself ignores the interrupt
        ("TERMINATE_GRACE_S", 1.0),
        ("KILL_GRACE_S", 5.0),
    ):
        monkeypatch.setattr(timing, name, seconds)


def _python_step(name: str, code: str) -> Any:
    return timing.Step(name, lambda ctx: timing.Command([sys.executable, "-c", code]))


def _run(root: Path, catalog: dict[str, Any], *args: str, required: Sequence[str] | None = None) -> int:
    argv = ["--root", str(root), "measure", *args]
    groups = {"all": tuple(catalog if required is None else required)}
    return int(timing.main(argv, catalog=catalog, groups=groups))


def _report(root: Path) -> Path:
    return root / "docs" / "dev" / "report" / "m13-speed.md"


def _data(root: Path) -> dict[str, Any]:
    return dict(timing.read_report_data(_report(root)))


def _runs(root: Path, label: str = "baseline") -> list[dict[str, Any]]:
    return list(_data(root)["measurements"][label]["runs"])


def _steps(root: Path, label: str = "baseline") -> dict[str, dict[str, Any]]:
    return dict(timing.latest_steps(_data(root)["measurements"][label]))


def _row(text: str, first_cell: str) -> list[str]:
    """The cells of the first table row of `text` that starts with `first_cell`."""
    for line in text.splitlines():
        if line.startswith(f"| {first_cell} |"):
            return [c.strip() for c in line.strip("|").split(" | ")]
    raise AssertionError(f"no row {first_cell!r}")


def _wait_for(predicate: Any, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "timed out while waiting"
        time.sleep(0.05)


def _written(path: Path) -> bool:
    return path.is_file() and path.read_text() != ""


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def _assert_all_gone(*pid_files: Path) -> None:
    pids = [int(p.read_text()) for p in pid_files]
    try:
        _wait_for(lambda: all(_gone(p) for p in pids), 10)
    finally:
        for pid in pids:  # never leave a sleeper behind, also when the assertion fails
            if not _gone(pid):
                os.kill(pid, signal.SIGKILL)


def _spawn(mark: str, *, ignore_signals: bool = False) -> str:
    """Code that starts a long running child in its OWN session and writes its pid to marks/<mark>."""
    child = "import time; time.sleep(120)"
    if ignore_signals:
        child = (
            "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN);"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
            f"open('marks/{mark}.ready', 'w').write('x'); time.sleep(120)"
        )
    return (
        "import pathlib, subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', {child!r}], start_new_session=True)\n"
        f"pathlib.Path('marks/{mark}').write_text(str(p.pid))\n"
    )


# ------------------------------------------------------------- I12-S1: measuring


def test_s1_only_the_selected_step_runs_and_is_recorded_with_its_conditions(project: Path) -> None:
    catalog = {
        "slow": _python_step(
            "slow",
            "import os, pathlib, time; time.sleep(0.4);"
            "pathlib.Path('marks/slow').write_text(os.environ.get('FACTORY_NO_NETWORK', 'unset'))",
        ),
        "other": _python_step("other", "import pathlib; pathlib.Path('marks/other').write_text('ran')"),
    }
    head = _git(project, "rev-parse", "HEAD").strip()
    before = datetime.now().astimezone().replace(microsecond=0)

    assert _run(project, catalog, "--label", "baseline", "--steps", "slow") == 0

    assert (project / "marks/slow").read_text() == "1", "the measured command must run offline"
    assert not (project / "marks/other").exists(), "an unselected step ran"
    steps = _steps(project)
    assert list(steps) == ["slow"]
    step = steps["slow"]
    assert step["status"] == "ok" and step["exit_code"] == 0 and step["timed_out"] is False
    assert 0.4 <= step["wall_seconds"] < 60
    assert step["processes"]["left_running"] == [] and step["processes"]["unstopped"] == []
    assert step["source_digest_before"].startswith("sha256:")
    assert step["source_digest_after"] == step["source_digest_before"]
    assert timing.step_problem(step) is None
    conditions = step["conditions"]
    assert conditions["git_head"] == head
    assert conditions["git_dirty"] is False and conditions["git_dirty_files"] == 0
    assert conditions["cpu_count"] == os.cpu_count()
    assert conditions["python"] == ".".join(str(v) for v in sys.version_info[:3])
    assert len(conditions["load_before"]) == 3 and len(conditions["load_after"]) == 3
    assert datetime.fromisoformat(conditions["measured_at"]) >= before

    run = _runs(project)[0]
    assert run["workers"] == 8, "the default worker count of the task"
    assert run["source_changed_during_run"] is False and run["selected"] == ["slow"]
    saved = json.loads((project / ".factory/reports/m13-speed/runs" / run["run_id"] / "run.json").read_text())
    assert saved["steps"] == run["steps"]
    row = _row(_report(project).read_text(encoding="utf-8"), "`slow`")
    assert row[1:4] == ["成功", f"{step['wall_seconds']:.1f}", "0"]


def test_s1_a_dirty_tree_and_a_source_change_during_a_step_are_recorded(project: Path) -> None:
    (project / "uncommitted.txt").write_text("x\n")
    catalog = {"edit": _python_step("edit", "import pathlib; pathlib.Path('a.txt').write_text('changed')")}

    assert _run(project, catalog, "--label", "baseline", "--steps", "edit") == 0

    step = _steps(project)["edit"]
    assert step["conditions"]["git_dirty"] is True and step["conditions"]["git_dirty_files"] == 1
    assert step["source_digest_before"] != step["source_digest_after"]
    assert "sourceの変化" in timing.step_problem(step), "such a timing is not used in a comparison"
    assert _runs(project)[0]["source_changed_during_run"] is True
    assert "実行中のsource snapshotの変化: あり" in _report(project).read_text(encoding="utf-8")


def test_s1_failed_timed_out_and_unrunnable_commands_are_failures_without_a_timing(
    project: Path, short_grace: None
) -> None:
    def unavailable(ctx: Any) -> Any:
        raise timing.StepUnavailable("not configured here")

    catalog = {
        "fails": _python_step("fails", "raise SystemExit(7)"),
        "hangs": _python_step("hangs", "import time; time.sleep(120)"),
        "missing": timing.Step("missing", lambda ctx: timing.Command(["no-such-command-i12"])),
        "unavailable": timing.Step("unavailable", unavailable),
        "after": _python_step("after", "pass"),
    }

    code = _run(project, catalog, "--label", "baseline", "--steps", "all", "--timeout", "10")

    assert code == 1
    steps = _steps(project)
    for name in ("fails", "hangs", "missing", "unavailable"):
        assert steps[name]["status"] == "failed", name
        assert steps[name]["wall_seconds"] is None, f"{name}: a failure is never a timing"
        assert steps[name]["exit_code"] not in (None, 0), name
        assert timing.step_problem(steps[name]) is not None, name
    assert steps["fails"]["exit_code"] == 7 and steps["fails"]["timed_out"] is False
    assert steps["hangs"]["timed_out"] is True and steps["hangs"]["elapsed_seconds"] >= 10
    assert steps["hangs"]["exit_code"] == -signal.SIGINT, "cut short by the interrupt that comes first"
    assert steps["missing"]["exit_code"] == 127 and steps["unavailable"]["exit_code"] == 127
    assert "not configured here" in steps["unavailable"]["reason"]
    assert steps["after"]["status"] == "ok", "a failure does not stop the following steps"
    text = _report(project).read_text(encoding="utf-8")
    assert _row(text, "`fails`")[1:4] == ["失敗", "-", "7"]
    assert _row(text, "`hangs`")[1:3] == ["失敗（期限切れ）", "-"]


# ------------------------------------------------------------- I12-S1: nothing is left running


def test_s1_a_timeout_runs_the_cleanup_and_stops_children_in_their_own_sessions(
    project: Path, short_grace: None
) -> None:
    code = (
        _spawn("plain")
        + _spawn("stubborn", ignore_signals=True)
        + "try:\n    time.sleep(120)\n"
        + "except KeyboardInterrupt:\n    pathlib.Path('marks/cleanup').write_text('ran')\n    raise\n"
    )

    assert (
        _run(project, {"s": _python_step("s", code)}, "--label", "x", "--steps", "s", "--timeout", "10") == 1
    )

    assert (project / "marks/cleanup").read_text() == "ran", "SIGINT comes first, so cleanup code runs"
    assert (project / "marks/stubborn.ready").is_file()
    _assert_all_gone(project / "marks/plain", project / "marks/stubborn")
    step = _steps(project, "x")["s"]
    assert step["timed_out"] is True and step["wall_seconds"] is None
    assert len(step["processes"]["left_running"]) == 2, step["processes"]
    assert step["processes"]["unstopped"] == []
    assert "道具が止めた過程" in _report(project).read_text(encoding="utf-8")


def test_s1_a_command_that_ends_and_leaves_a_process_behind_has_it_stopped_and_recorded(
    project: Path, short_grace: None
) -> None:
    code = _spawn("server") + "time.sleep(3)\n"

    assert _run(project, {"s": _python_step("s", code)}, "--label", "x", "--steps", "s") == 0

    _assert_all_gone(project / "marks/server")
    step = _steps(project, "x")["s"]
    assert step["status"] == "ok"
    assert 3 <= step["wall_seconds"] < 60, "stopping the leftover is not part of the timing"
    assert len(step["processes"]["left_running"]) == 1 and step["processes"]["unstopped"] == []
    assert str(project) not in json.dumps(step["processes"]), "names only, no command lines"


def _driver(project: Path, steps_code: str, selected: str, setup: str = "") -> subprocess.Popen[bytes]:
    """The tool in a child process with a fake catalog, so signals can be sent to it."""
    driver = project / "marks" / "driver.py"
    driver.write_text(
        IMPORT_TOOL
        + "import signal\n"
        + "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
        + "t.SAMPLE_INTERVAL_S, t.SETTLE_S, t.TERMINATE_GRACE_S = 0.2, 0.5, 1.0\n"
        + setup
        + f"catalog = {steps_code}\n"
        + f"argv = ['--root', {str(project)!r}, 'measure', '--label', 'x', '--steps', {selected!r}]\n"
        + "raise SystemExit(t.main(argv, catalog=catalog, groups={}))\n",
        encoding="utf-8",
    )
    return subprocess.Popen([sys.executable, str(driver)], cwd=project, stdout=subprocess.DEVNULL)


def _two_steps(first: str) -> str:
    return (
        f"{{'long': t.Step('long', lambda c: t.Command([sys.executable, '-c', {first!r}])),\n"
        "  'next': t.Step('next', lambda c: t.Command([sys.executable, '-c', 'pass']))}"
    )


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_s1_an_interrupt_stops_every_process_and_records_the_failure(project: Path, signum: int) -> None:
    code = (
        _spawn("nested")
        + "import os\npathlib.Path('marks/pid').write_text(str(os.getpid()))\ntime.sleep(120)\n"
    )
    tool = _driver(project, _two_steps(code), "long,next")
    try:
        _wait_for(lambda: _written(project / "marks/pid") and _written(project / "marks/nested"))
        time.sleep(1)  # let the tool sample the processes at least once
        tool.send_signal(signum)
        assert tool.wait(timeout=90) == 130
    finally:
        if tool.poll() is None:
            tool.kill()
            tool.wait()
    _assert_all_gone(project / "marks/pid", project / "marks/nested")
    steps = _steps(project, "x")
    assert list(steps) == ["long"], "nothing runs after an interrupt"
    assert steps["long"]["status"] == "failed" and steps["long"]["interrupted"] is True
    assert steps["long"]["wall_seconds"] is None and steps["long"]["exit_code"] not in (None, 0)
    assert _runs(project, "x")[0]["interrupted"] is True


def test_s1_further_signals_during_the_cleanup_do_not_lose_the_report(project: Path) -> None:
    code = (
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGINT, lambda *a: pathlib.Path('marks/sigint').write_text('x'))\n"
        "pathlib.Path('marks/pid').write_text(str(os.getpid()))\n"
        "while True:\n    time.sleep(0.1)\n"
    )
    tool = _driver(project, _two_steps(code), "long,next", "t.INTERRUPT_GRACE_S = 4.0\n")
    try:
        _wait_for(lambda: _written(project / "marks/pid"))
        tool.send_signal(signal.SIGHUP)
        _wait_for(lambda: (project / "marks/sigint").is_file())  # the cleanup has begun
        for again in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT, signal.SIGTERM):
            tool.send_signal(again)
            time.sleep(0.2)
        assert tool.wait(timeout=90) == 130
    finally:
        if tool.poll() is None:
            tool.kill()
            tool.wait()
    _assert_all_gone(project / "marks/pid")
    step = _steps(project, "x")["long"]
    assert step["interrupted"] is True and step["processes"]["unstopped"] == []
    assert _runs(project, "x")[0]["ended_at"]


# ------------------------------------------------------------- I12-S1: the run reaches the report


def test_s1_the_report_is_updated_also_when_the_tool_itself_fails(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    real = timing.substeps

    def broken(output: str) -> Any:
        calls.append(output)
        if len(calls) == 2:
            raise ZeroDivisionError("a bug in the tool")
        return real(output)

    monkeypatch.setattr(timing, "substeps", broken)
    catalog = {name: _python_step(name, "pass") for name in ("one", "two", "three")}

    with pytest.raises(ZeroDivisionError):
        _run(project, catalog, "--label", "x", "--steps", "all")

    steps = _steps(project, "x")
    assert steps["one"]["status"] == "ok" and steps["one"]["wall_seconds"] > 0
    assert steps["two"]["status"] == "failed" and steps["two"]["wall_seconds"] is None
    assert "three" not in steps


def test_s1_an_unreadable_directory_in_a_cache_does_not_stop_the_run(project: Path) -> None:
    locked = project / ".mypy_cache" / "locked"
    locked.mkdir(parents=True)
    (locked / "f").write_text("x")
    (project / ".mypy_cache" / "readable").write_bytes(b"12345")
    locked.chmod(0)
    try:
        assert _run(project, {"s": _python_step("s", "pass")}, "--label", "x", "--steps", "s") == 0
    finally:
        locked.chmod(0o700)
    assert _runs(project, "x")[0]["caches_after"][".mypy_cache"] == {"bytes": 5, "files": 1}


def test_s1_a_run_that_missed_the_report_can_be_imported_once(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def full_disk(*args: Any, **kwargs: Any) -> None:
        raise OSError("no space left")

    catalog = {"s": _python_step("s", "pass")}
    with monkeypatch.context() as patched:
        patched.setattr(timing, "update_report", full_disk)
        assert _run(project, catalog, "--label", "baseline", "--steps", "s") == 2
    assert not _report(project).exists()
    (run_dir,) = (project / ".factory/reports/m13-speed/runs").iterdir()
    assert f"import --run {run_dir.name}" in capsys.readouterr().out

    argv = ["--root", str(project), "import", "--run", run_dir.name]
    assert timing.main(argv) == 0
    assert timing.main(argv) == 0, "importing again changes nothing"

    runs = _runs(project)
    assert [r["run_id"] for r in runs] == [run_dir.name] and "report_error" not in runs[0]
    assert runs[0]["steps"][0]["status"] == "ok"
    assert timing.main(["--root", str(project), "import", "--run", "../x"]) == 2
    assert timing.main(["--root", str(project), "import", "--run", "20260101T000000-00000000"]) == 2


def test_s1_the_record_of_a_killed_run_is_imported_as_it_was_saved(project: Path) -> None:
    catalog = {"s": _python_step("s", "pass")}
    assert _run(project, catalog, "--label", "x", "--steps", "s") == 0
    run = _runs(project, "x")[0]
    saved = project / ".factory/reports/m13-speed/runs" / run["run_id"] / "run.json"
    cut = {**run, "ended_at": None, "caches_after": None, "load_after": None}
    cut.update(source_digest_after=None, source_changed_during_run=None)
    saved.write_text(json.dumps(cut))
    _report(project).unlink()

    assert timing.main(["--root", str(project), "import", "--run", run["run_id"]]) == 0

    assert _runs(project, "x") == [cut]
    assert "終了の記録なし" in _report(project).read_text(encoding="utf-8")


def test_s1_pieces_accumulate_the_last_attempt_wins_and_hand_written_text_is_kept(project: Path) -> None:
    flaky = "import pathlib; raise SystemExit(5 if pathlib.Path('marks/break').exists() else 0)"
    catalog = {"one": _python_step("one", flaky), "two": _python_step("two", "pass")}
    assert _run(project, catalog, "--label", "baseline", "--steps", "one") == 0
    report = _report(project)
    report.write_text(report.read_text(encoding="utf-8") + "\n手で書いた所見。\n", encoding="utf-8")
    assert _run(project, catalog, "--label", "baseline", "--steps", "two") == 0
    assert _run(project, catalog, "--label", "after", "--steps", "two") == 0
    assert set(_steps(project)) == {"one", "two"}
    assert set(_steps(project, "after")) == {"two"}

    (project / "marks" / "break").write_text("x")
    assert _run(project, catalog, "--label", "baseline", "--steps", "one") == 1

    one = _steps(project)["one"]
    assert one["attempts"] == 2 and one["status"] == "failed" and one["wall_seconds"] is None
    history = [s for r in _runs(project) for s in r["steps"] if s["name"] == "one"]
    assert [s["status"] for s in history] == ["ok", "failed"], "the earlier attempt stays in the record"
    text = report.read_text(encoding="utf-8")
    assert text.count("手で書いた所見。") == 1
    assert text.count(timing.BEGIN) == 1 and text.count(timing.END) == 1
    assert timing.main(["--root", str(project), "render"]) == 0
    assert report.read_text(encoding="utf-8") == text, "rendering the same data changes nothing"


def test_s1_a_baseline_is_not_mixed_from_two_sources(project: Path) -> None:
    catalog = {name: _python_step(name, f"open('marks/{name}', 'a').write('x')") for name in ("one", "two")}
    assert _run(project, catalog, "--label", "baseline", "--steps", "one") == 0
    # the report and other records are not the source: writing them does not block the next piece
    (project / "docs/dev/handoff").mkdir(parents=True)
    (project / "docs/dev/handoff/note.md").write_text("n\n")
    assert _run(project, catalog, "--label", "baseline", "--steps", "two") == 0

    (project / "a.txt").write_text("the code changed\n")
    assert _run(project, catalog, "--label", "baseline", "--steps", "one") == 2
    assert (project / "marks/one").read_text() == "x", "refused before anything ran"
    assert len(_runs(project)) == 2
    assert _run(project, catalog, "--label", "after", "--steps", "one") == 0, "other labels are free"

    assert _run(project, catalog, "--label", "baseline", "--steps", "one", "--restart") == 0

    measurements = _data(project)["measurements"]
    assert [s["name"] for r in measurements["baseline"]["runs"] for s in r["steps"]] == ["one"]
    (old,) = [k for k in measurements if k.startswith("baseline-superseded-")]
    assert len(measurements[old]["runs"]) == 2, "the earlier runs are kept"
    assert _run(project, catalog, "--label", "after", "--steps", "one", "--restart") == 2


def test_s1_a_baseline_selection_that_could_not_pass_its_own_report_check_is_refused(project: Path) -> None:
    names = ("quick", "regression-pytest", "factory-check")
    catalog = {n: _python_step(n, f"open('marks/{n}', 'w').write('x')") for n in names}

    code = _run(project, catalog, "--label", "baseline", "--steps", "regression-pytest")

    assert code == 2 and not (project / "marks/regression-pytest").exists()
    assert _run(project, catalog, "--label", "baseline", "--steps", "quick") == 0
    assert _run(project, catalog, "--label", "baseline", "--steps", "regression-pytest,factory-check") == 0
    # every required step now has a usable value: one of them can be measured again alone
    assert _run(project, catalog, "--label", "baseline", "--steps", "factory-check") == 0


def test_s1_a_broken_report_is_refused_before_anything_runs(project: Path) -> None:
    report = _report(project)
    report.parent.mkdir(parents=True)
    report.write_text("# a report somebody wrote, without the markers\n", encoding="utf-8")
    catalog = {"one": _python_step("one", "import pathlib; pathlib.Path('marks/ran').write_text('x')")}

    assert _run(project, catalog, "--label", "baseline", "--steps", "one") == 2

    assert report.read_text(encoding="utf-8") == "# a report somebody wrote, without the markers\n"
    assert not (project / "marks/ran").exists()
    assert _run(project, catalog, "--label", "baseline", "--steps", "nothing") == 2


def test_s1_cache_growth_is_measured_and_links_are_not_followed(project: Path) -> None:
    outside = project.parent / "outside"
    outside.mkdir()
    (outside / "big").write_bytes(b"x" * 100_000)
    code = (
        "import os, pathlib;"
        "d = pathlib.Path('console/node_modules/.vitest-cache/sub'); d.mkdir(parents=True);"
        "(d / 'f').write_bytes(b'x' * 5000);"
        f"os.symlink({str(outside)!r}, d / 'link');"
        "pathlib.Path('.mypy_cache').mkdir(); pathlib.Path('.mypy_cache/c').write_bytes(b'y' * 700)"
    )

    assert _run(project, {"grow": _python_step("grow", code)}, "--label", "baseline", "--steps", "grow") == 0

    run = _runs(project)[0]
    cache = "console/node_modules/.vitest-cache"
    grown = run["caches_after"][cache]["bytes"] - run["caches_before"][cache]["bytes"]
    assert 5000 <= grown < 5000 + 1000, "the link itself may count, its target must not"
    assert run["caches_after"][cache]["files"] == 2
    assert run["steps"][0]["cache_growth_bytes"][cache] == grown
    assert run["steps"][0]["cache_growth_bytes"][".mypy_cache"] == 700
    assert set(run["caches_before"]) >= {cache, "console/dist", ".mypy_cache", ".ruff_cache"}


def test_s1_test_counts_and_inner_steps_are_taken_from_the_output(project: Path) -> None:
    (project / "marks" / "test_tiny.py").write_text(
        "def test_a():\n    assert True\n\ndef test_b():\n    assert False\n", encoding="utf-8"
    )
    printed = "\\n".join(
        [
            "[ok  ] ruff-format      0.4s",
            "[FAIL] mypy            12.5s",
            "      [ok  ] indented-output 9.9s",
            "[----] build      not run",
        ]
    )
    pytest_argv = [sys.executable, "-m", "pytest", "-q", "-c", os.devnull, "--rootdir=marks"]
    catalog = {
        "tests": timing.Step("tests", lambda c: timing.Command([*pytest_argv, "marks/test_tiny.py"])),
        "check": _python_step("check", f"print('{printed}')"),
    }

    assert _run(project, catalog, "--label", "baseline", "--steps", "all") == 1

    steps = _steps(project)
    assert steps["tests"]["tests"] == {"failed": 1, "passed": 1}
    assert steps["tests"]["status"] == "failed" and steps["tests"]["wall_seconds"] is None
    assert steps["check"]["substeps"] == [
        {"name": "ruff-format", "status": "ok", "seconds": 0.4},
        {"name": "mypy", "status": "failed", "seconds": 12.5},
        {"name": "build", "status": "not_run", "seconds": None},
    ]


def test_s1_a_second_measurement_is_refused_and_only_children_are_inside_one(project: Path) -> None:
    probe = IMPORT_TOOL + (
        "import json, pathlib\n"
        f"found = t.inside_measurement(pathlib.Path({str(project)!r}))\n"
        "pathlib.Path('marks/inside').write_text(json.dumps(found))\n"
    )
    catalog = {"probe": _python_step("probe", probe), "unused": _python_step("unused", "pass")}
    assert timing.inside_measurement(project) is None
    assert _run(project, catalog, "--label", "after", "--steps", "probe") == 0
    found = json.loads((project / "marks/inside").read_text())
    assert found["label"] == "after" and found["selected"] == ["probe"] and found["pid"] == os.getpid()
    assert timing.inside_measurement(project) is None, "the lock is released after the run"

    holder_code = IMPORT_TOOL + (
        "import pathlib, time\n"
        f"with t.measurement_lock(pathlib.Path({str(project)!r}), 'baseline', ['probe']):\n"
        "    pathlib.Path('marks/held').write_text('x'); time.sleep(120)\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", holder_code], cwd=project)
    try:
        _wait_for(lambda: (project / "marks/held").is_file())
        (project / "marks/inside").unlink()
        assert timing.inside_measurement(project) is None, "an unrelated run is not inside the measurement"
        assert _run(project, catalog, "--label", "after", "--steps", "probe") == 3
        assert not (project / "marks/inside").exists()
    finally:
        holder.kill()
        holder.wait()


# ------------------------------------------------------------- I12-S1: one source for the commands


@functools.cache
def _real_catalog() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    probe = timing.probe_factory_check(ROOT)
    catalog, groups = timing.build_catalog(probe)
    return probe, catalog, groups


def _built(name: str, tmp: Path, root: Path = ROOT) -> Any:
    return _real_catalog()[1][name].build(timing.Context(root, 8, tmp, "Y36"))


def _verify_args(task: str, kind: str) -> list[list[str]]:
    spec = yaml.safe_load((ROOT / "tasks" / f"{task}.yaml").read_text(encoding="utf-8"))
    return [[str(a) for a in c["args"]] for c in spec["verify_commands"] if c["kind"] == kind]


def _check_options() -> set[str]:
    from mlops_factory.cli import main as cli

    command = typer.main.get_command(cli.app).commands["check"]  # type: ignore[attr-defined]
    return {opt for param in command.params for opt in param.opts}


def test_s1_the_static_set_is_exactly_what_factory_check_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Holds before and after I05 adds `--static` and after I11 changes the type checker."""
    from mlops_factory.cli import main as cli

    probe, _, groups = _real_catalog()
    assert probe.has_static is ("--static" in _check_options())
    if probe.has_static:
        assert tuple(groups["static"]) == ("factory-check-static",)
        assert "--static" in _built("factory-check-static", tmp_path).argv
        return
    ran: dict[str, list[str]] = {}

    def capture(name: str, argv: list[str], root: Path) -> tuple[str, int, float, str]:
        ran[name] = ["<tmp>" if i and argv[i - 1] == "--tmp" else a for i, a in enumerate(argv)]
        return name, 0, 0.0, ""

    monkeypatch.setattr(cli, "_run_check", capture)
    monkeypatch.chdir(ROOT)
    with pytest.raises(typer.Exit):
        cli.check(workers="8", fast=False)

    expected = {name: argv for name, argv in ran.items() if "pytest" not in argv}
    ours = {
        name: ["<tmp>" if a == str(tmp_path) else a for a in _built(name, tmp_path).argv]
        for name in groups["static"]
    }
    assert ours == expected
    (fast,) = [argv for argv in ran.values() if "pytest" in argv]
    assert _built("unit-property", tmp_path).argv == fast


def test_s1_the_default_selection_is_the_required_set() -> None:
    probe, catalog, groups = _real_catalog()
    selected = [s.name for s in timing.select_steps("all", catalog, groups)]
    assert selected == [
        *groups["static"],
        "console-check",
        "regression-pytest",
        "factory-check",
        "screen-task-pytest",
    ]
    if not probe.has_static:
        assert sorted(selected) == sorted(REQUIRED_STEPS), "the steps the baseline report must hold"
    assert not set(groups["layers"]) & set(selected), "the layer steps are optional"


def test_s1_the_static_flag_is_found_in_the_help_text() -> None:
    assert timing.has_static_flag("│ --static    --no-static   <bool>  static checks only │")
    assert timing.has_static_flag("\x1b[1m--static\x1b[0m")
    assert not timing.has_static_flag("--workers <str>  --static-analysis  --fast  statically")


CHECK_STEPS = (
    ("ruff-lint", ("ruff", "check", "src")),
    ("ty", ("ty", "check")),
    ("schema-drift", ("py", "-m", CLI, "schema", "check", "--tmp", "@tmp@")),
    ("pytest-fast", ("py", "-m", "pytest", "-q", "-n", "@workers@", "--dist", "worksteal", "tests/unit")),
)


def test_s1_the_catalog_follows_factory_check_of_the_tree(tmp_path: Path) -> None:
    context = timing.Context(ROOT, 6, tmp_path, "Y36")
    catalog, groups = timing.build_catalog(timing.FactoryCheck(False, CHECK_STEPS))
    assert groups["static"] == ("ruff-lint", "ty", "schema-drift")
    assert groups["all"][:3] == groups["static"]
    assert catalog["ty"].build(context).argv == ["ty", "check"]
    assert catalog["schema-drift"].build(context).argv[-1] == str(tmp_path)
    fast = catalog["unit-property"].build(context)
    assert fast.argv == ["py", "-m", "pytest", "-q", "-n", "6", "--dist", "worksteal", "tests/unit"]
    assert fast.workers == 6
    with pytest.raises(timing.StepUnavailable):
        catalog["factory-check-static"].build(context)
    with pytest.raises(timing.TimingError):
        timing.build_catalog(timing.FactoryCheck(False, (), "unreadable"))

    catalog, groups = timing.build_catalog(timing.FactoryCheck(True, CHECK_STEPS))
    assert groups["static"] == ("factory-check-static",)
    assert groups["all"] == (
        "factory-check-static",
        "console-check",
        "regression-pytest",
        "factory-check",
        "screen-task-pytest",
    )
    (static_args,) = [a for a in _verify_args("T13", "factory") if "--static" in a]
    command = catalog["factory-check-static"].build(context)
    assert command.argv == [sys.executable, "-m", CLI, *static_args]


def test_s1_the_regression_step_runs_the_pytest_verify_command_of_the_regression_task(tmp_path: Path) -> None:
    command = _built("regression-pytest", tmp_path)
    (args,) = _verify_args("T13", "pytest")
    argv = command.argv
    assert argv[:3] == [sys.executable, "-m", "pytest"]
    start = argv.index(args[0], argv.index("-m", 3) + 2)
    assert argv[start : start + len(args)] == args
    assert argv[argv.index("-m", 3) + 1] == MARK_NOW
    assert argv[start + len(args) :] == [f"--junitxml={command.junit}"]
    assert command.task == "T13"


def test_s1_the_regression_step_records_the_summed_test_time_of_each_tier(project: Path) -> None:
    body = "import time\n\ndef test_one():\n    time.sleep(0.3)\n"
    _commit(
        project,
        {
            "tasks/T13.yaml": (ROOT / "tasks/T13.yaml").read_text(encoding="utf-8"),
            "tests/unit/test_u.py": body + "\ndef test_two():\n    pass\n",
            "tests/integration/test_i.py": body,
        },
        "two tiers",
    )
    step = _real_catalog()[1]["regression-pytest"]

    assert _run(project, {step.name: step}, "--label", "x", "--steps", step.name) == 0

    record = _steps(project, "x")[step.name]
    assert record["tests"] == {"passed": 3} and record["task"] == "T13"
    assert record["conditions"]["workers"] == int(_verify_args("T13", "pytest")[0][1])
    tiers = record["tier_test_seconds"]
    assert {k: v["tests"] for k, v in tiers.items()} == {"integration": 1, "unit": 2}
    assert tiers["unit"]["seconds"] >= 0.3 and tiers["integration"]["seconds"] >= 0.3
    text = _report(project).read_text(encoding="utf-8")
    assert "壁時計ではない" in text and _row(text.split("所要時間の和（JUnit")[1], "`regression-pytest`")


def test_s1_the_layer_steps_cover_every_tier_offline(tmp_path: Path) -> None:
    covered: set[str] = set()
    for name in ("unit-property", "integration-security-scenarios"):
        argv = _built(name, tmp_path).argv
        assert argv[argv.index("-m", 3) + 1] == MARK_NOW
        covered |= {a for a in argv if a.startswith("tests/")}
    dirs = (p for p in (ROOT / "tests").iterdir() if p.is_dir())
    tiers = {f"tests/{p.name}" for p in dirs if any(p.rglob("test_*.py"))}  # tests/support is not a tier
    assert covered >= tiers


def test_s1_a_screen_task_step_runs_the_tests_its_verify_selects(tmp_path: Path) -> None:
    command = _built("screen-task-pytest", tmp_path)
    targets = [a for a in command.argv if a.startswith("tests/")]
    assert targets and all((ROOT / t.split("::")[0]).is_file() for t in targets)
    (args,) = _verify_args("Y36", "pytest")
    assert command.workers == int(args[args.index("-n") + 1]) and command.task == "Y36"


def test_s1_the_report_never_holds_interpreter_temporary_or_home_paths(tmp_path: Path) -> None:
    argv = [sys.executable, "-m", "x", str(tmp_path / "t"), str(ROOT / "src"), str(Path.home() / "h")]
    shown = timing.display_command(argv, ROOT, tmp_path)
    assert shown == "python -m x '<tmp>/t' ./src '~/h'"


# ------------------------------------------------------------- I12-S1: files one change touches


def _nav(*paths: str) -> str:
    items = "".join(f'  {{ path: "{p}", label: "x", task: null }},\n' for p in paths)
    return f"export const NAV = [\n{items}];\n"


def _two_screen_commits(project: Path) -> tuple[str, str]:
    base = _commit(
        project,
        {
            "console/src/nav.ts": _nav("/a"),
            "console/src/x.ts": "export const x = 1;\n",
            "docs/guide.md": "画面は 1 画面です。\n",
            "docs/other.md": "11 画面と v1.1 views は別の数。\n",
            "tests/test_x.py": "assert pages == 1 * 2\n",
            "tasks/T.yaml": "note: 1 画面\n",
            "docs/dev/report/old.md": "1 画面\n",
        },
        "one screen",
    )
    head = _commit(
        project,
        {
            "console/src/nav.ts": _nav("/a", "/b"),
            "console/src/x.ts": "export const x = 2;\n",
            "console/src/B.tsx": "export const B = 1;\n",
            "docs/guide.md": "画面は 2 画面です。\n",
            "docs/other.md": "12 画面と v1.2 views は別の数。\n",
            "tests/test_x.py": "assert pages == 2 * 2\n",
            "tasks/T.yaml": "note: 2 画面\n",
            "docs/dev/report/old.md": "2 画面\n",
        },
        "second screen",
    )
    return base, head


def test_s1_file_counts_come_from_the_commits_by_the_stated_rules(project: Path) -> None:
    base, head = _two_screen_commits(project)
    argv = ["--root", str(project), "history", "--label", "baseline", "--screen-commit", head]
    argv += ["--fact-range", f"{base}:{head}:1", "--fact-commit", head]

    assert timing.main(argv) == 0

    impact = _data(project)["measurements"]["baseline"]["change_impact"]
    screen = impact["screen_additions"][0]
    assert screen["commit"] == head and screen["parent"] == base
    assert screen["added_screens"] == ["/b"]
    assert screen["modified_console_src"] == 2 and screen["modified_tests"] == 1
    # nav.ts, x.ts, the test and three documents; the task file is a record and the new file is not "modified"
    assert screen["modified_existing_files"] == 6
    assert screen["added_files"] == 1 and screen["by_area"]["tasks"]["M"] == 1
    assert screen["modified_per_screen"] == 6.0
    changed, recorded = impact["fact_changes"]
    assert changed["files"] == ["docs/guide.md", "tests/test_x.py"], "records and other numbers excluded"
    assert changed["file_count"] == 2
    assert recorded["file_count"] == 7
    spread = impact["fact_spread"]
    assert spread["commit"] == head and spread["screen_count"] == 2
    assert spread["files"] == ["docs/guide.md", "tests/test_x.py"]
    text = _report(project).read_text(encoding="utf-8")
    assert _row(text, f"`{head[:12]}`")[1:5] == ["/b", "6", "2", "1"]


def test_s1_history_after_the_change_needs_explicit_revisions(project: Path) -> None:
    _, head = _two_screen_commits(project)
    after = ["--root", str(project), "history", "--label", "after"]

    assert timing.main(after) == 2, "the default commits describe the state before the change"
    assert not _report(project).exists()
    assert timing.main([*after, "--rev", head]) == 0

    impact = _data(project)["measurements"]["after"]["change_impact"]
    assert impact["screen_additions"] == [] and impact["fact_changes"] == []
    assert impact["fact_spread"]["commit"] == head
    assert "画面を足したcommitは指定されていない" in _report(project).read_text(encoding="utf-8")


def test_s1_a_commit_that_adds_no_screen_is_refused(project: Path) -> None:
    _commit(project, {"console/src/nav.ts": _nav("/a")}, "nav")
    same = _commit(project, {"a.txt": "b\n"}, "no screen")
    with pytest.raises(timing.TimingError, match="adds no screen"):
        timing.screen_addition(project, same)


# ------------------------------------------------------------- fake records


def _command_line(name: str) -> str:
    python = f"python -m {CLI}"
    screen = " ".join(_screen_checks())
    return {
        "ruff-format": "ruff format --check src tests",
        "ruff-lint": "ruff check src tests",
        "mypy": "python -m mypy",
        "schema-drift": f"{python} schema check --tmp '<tmp>'",
        "console-check": f"{python} console-check",
        "factory-check": f"{python} check --workers 8",
        "factory-check-static": f"{python} check --static --workers 8",
        "regression-pytest": "python -m pytest -q -p mlops_factory.harness.pytest_report "
        f"-m '{MARK}' -n 8 tests '--junitxml=<tmp>/j.xml'",
        "screen-task-pytest": "python -m pytest -q -p mlops_factory.harness.pytest_report "
        f"-m '{MARK}' -n 4 {screen}",
    }.get(name, name)


def _screen_checks() -> list[str]:
    spec = yaml.safe_load((ROOT / "tasks/Y36.yaml").read_text(encoding="utf-8"))
    return sorted({c for s in spec["acceptance_scenarios"] for c in s["checks"]})


PYTEST_FAKES = ("regression-pytest", "screen-task-pytest")
SOURCE = "sha256:" + "a" * 64


def _fake_step(
    name: str,
    seconds: float | None,
    *,
    growth_mib: float = 0,
    source: str = SOURCE,
    source_after: str | None = None,
    **tests: int,
) -> dict[str, Any]:
    ok = seconds is not None
    step = timing.new_record(name, 3600)
    step.update(
        command=_command_line(name),
        task={"regression-pytest": "T13", "factory-check-static": "T13", "screen-task-pytest": "Y36"}.get(
            name
        ),
        status="ok" if ok else "failed",
        reason=None if ok else "nonzero_exit",
        exit_code=0 if ok else 1,
        wall_seconds=seconds,
        source_digest_before=source,
        source_digest_after=source_after or source,
        conditions={
            "measured_at": "2026-12-01T00:00:00+09:00",
            "git_head": "0" * 40,
            "git_dirty": False,
            "git_dirty_files": 0,
            "cpu_count": 18,
            "workers": WORKERS_AT_BASELINE.get(name),
            "python": "3.12.0",
            "load_before": [1.0, 1.0, 1.0],
            "load_after": [2.0, 2.0, 2.0],
        },
        cache_growth_bytes={timing.VITEST_CACHE: int(growth_mib * 2**20)},
    )
    if name in PYTEST_FAKES:
        step["tests"] = tests or {"passed": 100}
    if name == "regression-pytest":
        step["tier_test_seconds"] = {tier: {"tests": 20, "seconds": 1.0} for tier in sorted(TIERS)}
    return step


def _fake_data(**labels: list[dict[str, Any]]) -> dict[str, Any]:
    sizes = {name: {"bytes": 0, "files": 0} for name in timing.CACHE_DIRS}
    measurements = {}
    for index, (label, steps) in enumerate(labels.items()):
        run = {
            "run_id": f"20260101T00000{index}-00000000",
            "label": label,
            "started_at": "s",
            "ended_at": "e",
            "interrupted": False,
            "machine": {"platform": "p", "memory_gib": 64.0},
            "screen_task": "Y36",
            "source_digest_before": SOURCE,
            "source_changed_during_run": False,
            "caches_before": sizes,
            "caches_after": sizes,
            "steps": steps,
        }
        measurements[label] = {"runs": [run], "change_impact": None}
    return {"schema_version": timing.SCHEMA, "measurements": measurements}


# ------------------------------------------------------------- I12-S1: comparison with the targets

REGRESSION = "全件回帰の壁時計"
SCREEN = "コンソールの画面taskのfeature verifyのpytest"
CACHE = "テストで増えるVitestのcache"


def _compared(**changes: dict[str, Any]) -> dict[str, list[str]]:
    """The target rows for a baseline and an after measurement; `changes` replaces steps by name:
    {"after": {name: step or None}}."""
    labels = {
        "baseline": {
            "regression-pytest": _fake_step("regression-pytest", 2800.0),
            "factory-check": _fake_step("factory-check", 906.0),
            "screen-task-pytest": _fake_step("screen-task-pytest", 370.0),
            "console-check": _fake_step("console-check", 80.0, growth_mib=100),
        },
        "after": {
            "regression-pytest": _fake_step("regression-pytest", 2000.0),
            "factory-check-static": _fake_step("factory-check-static", 8.0),
            "screen-task-pytest": _fake_step("screen-task-pytest", 140.0),
            "console-check": _fake_step("console-check", 70.0),
        },
    }
    for label, replaced in changes.items():
        labels[label].update(replaced)
    data = _fake_data(**{k: [s for s in v.values() if s is not None] for k, v in labels.items()})
    text = timing.render(data)
    return {name: _row(text, name)[2:] for name in (REGRESSION, SCREEN, CACHE)}


def test_s1_the_same_data_is_compared_with_the_targets_of_the_adr() -> None:
    adr = ADR.read_text(encoding="utf-8")
    assert "40分以下" in adr and "150秒以下" in adr
    rows = _compared()
    assert rows[REGRESSION] == ["61.8分", "33.5分", "達成（1回の測定）"]
    assert rows[SCREEN] == ["370.0秒", "140.0秒", "達成（1回の測定）"]
    assert rows[CACHE] == ["+100.0 MiB", "+0.0 MiB", "達成（1回の測定）"]
    slow = _compared(after={"screen-task-pytest": _fake_step("screen-task-pytest", 151.0)})
    assert slow[SCREEN] == ["370.0秒", "151.0秒", "未達"]


@pytest.mark.parametrize(
    ("label", "step", "why"),
    [
        ("after", None, "使える値の無い工程"),
        ("after", {"seconds": None}, "使える値の無い工程"),
        ("after", {"seconds": 2000.0, "source_after": "sha256:" + "b" * 64}, "使える値の無い工程"),
        ("after", {"seconds": 2000.0, "source": "sha256:" + "b" * 64}, "source digestが違う"),
        ("after", {"seconds": 2000.0, "passed": 90, "failed": 1}, "使える値の無い工程"),
    ],
)
def test_s1_a_target_is_unmeasured_unless_every_step_is_usable_from_one_source(
    label: str, step: dict[str, Any] | None, why: str
) -> None:
    made = None if step is None else _fake_step("regression-pytest", step.pop("seconds"), **step)
    rows = _compared(**{label: {"regression-pytest": made}})
    for name in (REGRESSION, CACHE):
        assert rows[name][1] == "未測定", name
        assert rows[name][2].startswith("未測定") and why in rows[name][2], rows[name]
    assert rows[SCREEN][2] == "達成（1回の測定）", "the screen target needs its own step only"


def test_s1_a_target_is_not_met_without_a_usable_baseline() -> None:
    rows = _compared(baseline={"regression-pytest": None})
    assert rows[REGRESSION][:2] == ["未測定", "33.5分"]
    assert rows[REGRESSION][2].startswith("未測定（基準値が無く")


@pytest.mark.parametrize(
    ("tests", "said"),
    [
        ({"passed": 99}, "通過が減った 100→99"),
        ({"passed": 100, "skipped": 2}, "skippedが増えた 0→2"),
        ({"passed": 101, "xfailed": 1}, "xfailedが増えた 0→1"),
        ({"passed": 100, "deselected": 3}, "deselectedが増えた 0→3"),
    ],
)
def test_s1_a_target_is_not_met_when_checking_was_lost_and_the_report_says_so(
    tests: dict[str, int], said: str
) -> None:
    rows = _compared(after={"screen-task-pytest": _fake_step("screen-task-pytest", 100.0, **tests)})
    assert rows[SCREEN][2].startswith("達成としない") and said in rows[SCREEN][2]
    assert rows[CACHE][2].startswith("達成としない") and said in rows[CACHE][2]
    assert rows[REGRESSION][2] == "達成（1回の測定）"


def test_s1_growth_of_one_step_is_not_hidden_by_another_that_shrank_the_cache() -> None:
    rows = _compared(
        after={
            "console-check": _fake_step("console-check", 70.0, growth_mib=-500),
            "regression-pytest": _fake_step("regression-pytest", 2000.0, growth_mib=3),
        }
    )
    assert rows[CACHE][1:] == ["+3.0 MiB", "未達"]


# ------------------------------------------------------------- I12-S2: the check of a baseline report


class Problem(NamedTuple):
    kind: str  # "unmeasured": no usable value yet; "integrity": the record cannot be trusted
    step: str | None
    message: str


def _command_problem(name: str, command: str) -> str | None:
    """Is `command` what step `name` of the baseline runs? (Facts of the tree before the changes.)"""
    words = shlex.split(command or "")
    if name not in PYTEST_FAKES:
        return None if command == _command_line(name) else f"not the command of {name}: {command!r}"
    narrowing = ("-k", "--deselect", "--ignore", "--lf", "--last-failed", "--sw", "-x", "--maxfail", "--co")
    if words[:4] != ["python", "-m", "pytest", "-q"] or any(w.startswith(narrowing) for w in words):
        return f"not a full pytest run: {command!r}"
    if "-n" not in words or words[words.index("-n") + 1] != str(WORKERS_AT_BASELINE[name]):
        return f"wrong worker count: {command!r}"
    if words.count("-m") != 2 or words[words.index("-m", 3) + 1] != MARK:
        return f"wrong marker selection: {command!r}"
    targets = [w for w in words if w == "tests" or w.startswith("tests/")]
    if name == "regression-pytest":
        return None if targets == ["tests"] else f"not the whole test directory: {targets}"
    missing = [c for c in _screen_checks() if c.split("::")[0] not in targets and c not in targets]
    return f"the screen task's scenario tests are missing: {missing}" if missing or not targets else None


def _has_conditions(c: Mapping[str, Any]) -> bool:
    try:
        return bool(
            datetime.fromisoformat(c["measured_at"]).tzinfo
            and re.fullmatch(r"[0-9a-f]{40}", c["git_head"] or "")
            and isinstance(c["git_dirty"], bool)
            and c["cpu_count"] > 0
            and c["python"]
            and len(c["load_before"]) == 3
            and len(c["load_after"]) == 3
        )
    except (KeyError, TypeError, ValueError):
        return False


def baseline_problems(text: str, root: Path) -> list[Problem]:
    """Why a report does not record the baseline and its conditions (empty: it does)."""
    _, section, _ = timing.split_report(text)
    found = re.search(r"^```json\n(.*?)\n```$", section, re.M | re.S)
    if not found:
        return [Problem("integrity", None, "the report has no JSON record")]
    data = json.loads(found.group(1))
    problems: list[Problem] = []

    def bad(step: str | None, message: str, kind: str = "integrity") -> None:
        problems.append(Problem(kind, step, message))

    if section != timing.render(data):
        bad(None, "the generated section differs from its JSON (edited by hand?)")
    if "共有のMacでの1回の測定" not in text:
        bad(None, "the report does not say it is one measurement on a shared Mac")
    baseline = data["measurements"].get("baseline") or {"runs": []}
    for run in baseline["runs"]:
        saved_path = root / ".factory/reports/m13-speed/runs" / run["run_id"] / "run.json"
        if saved_path.is_file():
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            keys = ("run_id", "label", "screen_task", "source_digest_before", "steps")
            if any(saved.get(k) != run.get(k) for k in keys):
                bad(None, f"run {run['run_id']} differs from its run.json")
    latest = timing.latest_steps(baseline)
    sources = set()
    for name in REQUIRED_STEPS:
        step = latest.get(name)
        if step is None:
            bad(name, f"{name}: not measured", "unmeasured")
            continue
        if not _has_conditions(step["conditions"]):
            bad(name, f"{name}: conditions are missing")
            continue
        seconds, tests = step["wall_seconds"], step["tests"] or {}
        before = step["source_digest_before"]
        if step["status"] != "ok" or step["exit_code"] != 0 or not seconds or seconds <= 0:
            bad(name, f"{name}: the last attempt is not a valid timing", "unmeasured")
        elif not before or before != step["source_digest_after"]:
            bad(name, f"{name}: the source changed during the step", "unmeasured")
        elif tests.get("failed") or tests.get("errors"):
            bad(name, f"{name}: tests failed", "unmeasured")
        else:
            sources.add(before)
            if wrong := _command_problem(name, step["command"]):
                bad(name, f"{name}: {wrong}")
            workers = WORKERS_AT_BASELINE.get(name)
            if workers and step["conditions"]["workers"] != workers:
                bad(name, f"{name}: measured with {step['conditions']['workers']} workers")
            if name in PYTEST_FAKES and not tests.get("passed"):
                bad(name, f"{name}: no count of passed tests")
            if name == "regression-pytest" and not set(step["tier_test_seconds"] or {}) >= TIERS:
                bad(name, f"{name}: the summed test time of a tier is missing")
            run = next(r for r in baseline["runs"] if r["run_id"] == step["run_id"])
            if name == "screen-task-pytest" and (step["task"], run["screen_task"]) != ("Y36", "Y36"):
                bad(name, f"{name}: not the screen task Y36")
            if f"| `{name}` | 成功 | {seconds:.1f} |" not in section:
                bad(name, f"{name}: its value is not in the table")
    if len(sources) > 1:
        bad(None, "the steps were measured on different sources")
    return problems


def tolerated(problems: Sequence[Problem], measuring: Mapping[str, Any] | None) -> list[Problem]:
    """The problems that remain. Only inside a running BASELINE measurement, and only for the steps it
    selected, a value that does not exist yet (or is about to be replaced) is not a problem."""
    if measuring is None or measuring.get("label") != "baseline":
        return list(problems)
    return [p for p in problems if not (p.kind == "unmeasured" and p.step in measuring["selected"])]


def _complete_baseline(**replaced: Any) -> list[dict[str, Any]]:
    steps = {name: _fake_step(name, 10.0) for name in REQUIRED_STEPS}
    steps.update({name.replace("_", "-"): step for name, step in replaced.items()})
    return [s for s in steps.values() if s is not None]


def _as_report(data: dict[str, Any]) -> str:
    return f"共有のMacでの1回の測定\n{timing.BEGIN}{timing.render(data)}{timing.END}\n"


def _messages(steps: list[dict[str, Any]], root: Path) -> str:
    return " / ".join(p.message for p in baseline_problems(_as_report(_fake_data(baseline=steps)), root))


def test_s2_a_complete_baseline_passes_and_an_empty_one_does_not(tmp_path: Path) -> None:
    assert baseline_problems(_as_report(_fake_data(baseline=_complete_baseline())), tmp_path) == []
    empty = baseline_problems(_as_report(timing.empty_data()), tmp_path)
    assert [p.step for p in empty] == list(REQUIRED_STEPS)
    assert {p.kind for p in empty} == {"unmeasured"}


@pytest.mark.parametrize(
    ("name", "change", "said"),
    [
        ("mypy", None, "mypy: not measured"),
        ("screen-task-pytest", None, "screen-task-pytest: not measured"),
        ("factory-check", {"status": "failed", "wall_seconds": None, "exit_code": 1}, "not a valid timing"),
        ("console-check", {"source_digest_after": "sha256:" + "b" * 64}, "source changed during the step"),
        (
            "ruff-lint",
            {"source_digest_before": "sha256:" + "b" * 64, "source_digest_after": "sha256:" + "b" * 64},
            "different sources",
        ),
        ("regression-pytest", {"tests": {"passed": 5, "failed": 1}}, "tests failed"),
        ("regression-pytest", {"tests": None}, "no count of passed tests"),
        ("regression-pytest", {"tier_test_seconds": None}, "summed test time"),
        ("mypy", {"command": "echo ok"}, "not the command of mypy"),
        ("factory-check", {"command": f"python -m {CLI} check --static --workers 8"}, "not the command"),
        ("regression-pytest", {"command": "python -m pytest -q -n 8 tests/unit"}, "marker selection"),
        (
            "regression-pytest",
            {"command": f"python -m pytest -q -p x -m '{MARK}' -n 8 tests -k fast"},
            "not a full pytest run",
        ),
        (
            "screen-task-pytest",
            {"command": f"python -m pytest -q -p x -m '{MARK}' -n 4 tests/unit/test_y04_views.py"},
            "scenario tests are missing",
        ),
        ("screen-task-pytest", {"task": "H15"}, "not the screen task Y36"),
        ("ruff-format", {"conditions": {}}, "conditions are missing"),
    ],
)
def test_s2_a_mixed_or_invented_baseline_is_rejected(
    tmp_path: Path, name: str, change: dict[str, Any] | None, said: str
) -> None:
    steps = {s["name"]: s for s in _complete_baseline()}
    if change is None:
        del steps[name]
    else:
        steps[name].update(change)
    assert said in _messages(list(steps.values()), tmp_path)


def test_s2_a_hand_edited_report_and_a_record_unlike_its_run_json_are_rejected(tmp_path: Path) -> None:
    data = _fake_data(baseline=_complete_baseline())
    good = _as_report(data)
    edited = good.replace("| 成功 | 10.0 |", "| 成功 | 1.0 |", 1)
    assert any("edited by hand" in p.message for p in baseline_problems(edited, tmp_path))
    unsaid = good.replace("共有のMacでの1回の測定", "測定")
    assert any("shared Mac" in p.message for p in baseline_problems(unsaid, tmp_path))

    run = data["measurements"]["baseline"]["runs"][0]
    saved = tmp_path / ".factory/reports/m13-speed/runs" / run["run_id"] / "run.json"
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps(run))
    assert baseline_problems(good, tmp_path) == []
    saved.write_text(json.dumps({**run, "steps": run["steps"][:-1]}))
    assert any("differs from its run.json" in p.message for p in baseline_problems(good, tmp_path))


def test_s2_only_a_running_baseline_measurement_is_excused_and_only_for_missing_values() -> None:
    missing = Problem("unmeasured", "factory-check", "factory-check: not measured")
    other = Problem("unmeasured", "console-check", "console-check: not measured")
    wrong = Problem("integrity", "factory-check", "factory-check: conditions are missing")
    whole = Problem("integrity", None, "edited by hand")
    problems = [missing, other, wrong, whole]
    running = {"pid": 1, "label": "baseline", "selected": ["factory-check"]}
    assert tolerated(problems, None) == problems
    assert tolerated(problems, {**running, "label": "after"}) == problems
    assert tolerated(problems, running) == [other, wrong, whole]


# ------------------------------------------------------------- I12-S2: the committed report


def test_s2_until_a_baseline_exists_the_check_accepts_the_commands_the_tool_builds(tmp_path: Path) -> None:
    """The baseline check must not reject what the baseline run records. Once the report holds a baseline,
    the test below checks the recorded commands themselves, and the tree may have moved on."""
    data = timing.read_report_data(COMMITTED)
    if (data["measurements"].get("baseline") or {}).get("runs"):
        return
    for name in REQUIRED_STEPS:
        command = timing.display_command(_built(name, tmp_path).argv, ROOT, tmp_path)
        assert _command_problem(name, command) is None, name


def test_s2_the_committed_report_holds_the_baseline_and_its_conditions() -> None:
    assert COMMITTED.is_file(), "docs/dev/report/m13-speed.md is missing"
    text = COMMITTED.read_text(encoding="utf-8")
    assert "/Users/" not in text and "/home/" not in text
    problems = tolerated(baseline_problems(text, ROOT), timing.inside_measurement(ROOT))
    assert not problems, (
        "docs/dev/report/m13-speed.md lacks a usable baseline (run `uv run --offline --frozen python "
        "scripts/dev/timing.py measure --label baseline --steps all`):\n"
        + "\n".join(p.message for p in problems)
    )


def test_s2_the_committed_file_counts_are_reproduced_from_the_git_history() -> None:
    data = timing.read_report_data(COMMITTED)
    impact = (data["measurements"].get("baseline") or {}).get("change_impact")
    assert impact, "the report has no file counts: run `scripts/dev/timing.py history --label baseline`"
    again = timing.history_section(ROOT, impact["fact_spread"]["commit"])
    for key in ("screen_additions", "fact_changes", "fact_spread", "excluded_records"):
        assert impact[key] == again[key], key
    first = impact["screen_additions"][0]
    # ADR-0078 states these for the first three screens of M12: 53 console files and 34 test files
    assert first["commit"].startswith("157f3b7")
    assert (len(first["added_screens"]), first["modified_console_src"], first["modified_tests"]) == (
        3,
        53,
        34,
    )
    count = impact["fact_changes"][0]
    assert count["id"] == "console-screen-count" and count["file_count"] == len(count["files"]) > 0
