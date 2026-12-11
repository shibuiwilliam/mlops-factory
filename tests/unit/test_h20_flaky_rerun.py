"""H20: only the failed tests of a pytest command run once more, serially, and both runs are on record.

The project verified here is a throwaway one. Its tests count their own runs in a directory outside the
project, so "fails the first time, passes the second" does not touch the sources under verification.
"""

from __future__ import annotations

import copy
import json
import subprocess
import textwrap
import types
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from mlops_factory.harness import rerun
from mlops_factory.harness import tasks as ht
from mlops_factory.harness.evidence import EvidenceRecord, judge
from mlops_factory.harness.tasks import TaskError, complete, load_task, verify
from mlops_factory.report.coverage import _read_evidence

FILE = "tests/test_t.py"
SUFFIX = " [serial rerun of failed]"

# `runs(name)` records one run of a test with the xdist worker it ran in ("-" outside a worker) and
# returns how many times it has run, this one included.
HEADER = """
import os
from pathlib import Path

import pytest

LOG = Path({log!r})


def runs(name):
    with (LOG / name).open("a") as fh:
        fh.write(os.environ.get("PYTEST_XDIST_WORKER", "-") + "\\n")
    return len((LOG / name).read_text().splitlines())
"""

PASSING = """
def test_ok():
    runs("ok")
"""

FLAKY = """
def test_flaky():
    assert runs("flaky") > 1
"""

BROKEN = """
def test_broken():
    runs("broken")
    assert False
"""


def _new_project(tmp_path: Path) -> Path:
    root = tmp_path / "p"
    (root / "tasks").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "docs/dev/plan").mkdir(parents=True)
    (root / "docs/dev/plan/m0.md").write_text("# M0\n\n## T01: first\n")
    (root / "pyproject.toml").write_text('[project]\nname="p"\n[tool.mlops-factory]\nroot = true\n')
    (tmp_path / "log").mkdir()
    return root


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return _new_project(tmp_path)


def _tests(root: Path, *bodies: str) -> None:
    header = HEADER.format(log=str(root.parent / "log"))
    (root / FILE).write_text(header + "".join(textwrap.dedent(b) for b in bodies))


def _task(
    root: Path,
    *,
    checks: list[str] | None = None,
    args: list[str] | None = None,
    kind: str = "feature",
) -> None:
    spec = {
        "schema_version": "factory.task/v1",
        "id": "T01",
        "title": "t",
        "milestone": "M0",
        "depends_on": [],
        "status": "todo",
        "kind": kind,
        "owner_role": "agent",
        "allowed_paths": ["src/**"],
        "inputs": [],
        "outputs": ["x"],
        "acceptance_scenarios": [{"id": "T01-S1", "description": "d", "checks": checks or [FILE]}],
        "verify_commands": [{"name": "pytest", "kind": "pytest", "args": args or [FILE]}],
    }
    (root / "tasks" / "T01.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))


def _log(root: Path, name: str) -> list[str]:
    path = root.parent / "log" / name
    return path.read_text().splitlines() if path.exists() else []


def _no_rerun(record: EvidenceRecord) -> None:
    assert record.status == "fail"
    assert len(record.commands) == 1
    assert record.commands[0].retried_by is None and record.commands[0].failed_tests == []
    assert record.flaky_rerun == []


# ----------------------------------------------------------------------------- H20-S1


def test_a_flaky_failure_passes_on_the_serial_rerun_and_both_runs_are_recorded(project: Path) -> None:
    _tests(project, PASSING, FLAKY)
    _task(project, args=["-n", "2", FILE])
    out = verify(project, "T01")
    rec = out.record
    assert rec.status == "pass", rec.reasons
    first, second = rec.commands
    assert (first.name, first.exit_code, first.retried_by) == ("pytest", 1, "pytest" + SUFFIX)
    assert first.failed_tests == [f"{FILE}::test_flaky"]
    assert (second.name, second.exit_code) == ("pytest" + SUFFIX, 0)
    assert second.argv[second.argv.index("--") + 1 :] == [f"{FILE}::test_flaky"]
    assert second.passed_tests == [f"{FILE}::test_flaky"]
    assert second.argv[second.argv.index("-n") + 1] == "0"
    assert second.argv[0] == first.argv[0]
    assert second.argv[second.argv.index("-m", 3) + 1] == first.argv[first.argv.index("-m", 3) + 1]
    assert rec.flaky_rerun == [f"{FILE}::test_flaky"]
    # only the failed test ran again, and outside any xdist worker
    assert len(_log(project, "ok")) == 1
    workers = _log(project, "flaky")
    assert len(workers) == 2 and workers[0].startswith("gw") and workers[1] == "-"
    # the scenario takes the re-run's outcome for that test and keeps the other
    assert (rec.scenarios[0].tests_matched, rec.scenarios[0].tests_passed) == (2, 2)
    # each command has its own log
    assert first.log_ref and second.log_ref and first.log_ref != second.log_ref
    assert "1 failed" in (project / first.log_ref).read_text()
    assert "1 passed" in (project / second.log_ref).read_text()

    summary = json.loads(complete(project, "T01").read_text())
    assert load_task(project, "T01").status == "done"
    assert summary["flaky_rerun"] == [f"{FILE}::test_flaky"]
    assert [c["name"] for c in summary["commands"]] == ["pytest", "pytest" + SUFFIX]
    # the coverage report reads the committed summary with the new fields
    evidence, problem = _read_evidence(project, load_task(project, "T01"))
    assert problem is None and evidence is not None


def test_a_regression_task_reruns_up_to_the_limit_including_odd_ids(project: Path) -> None:
    body = """
    @pytest.mark.parametrize("n", range(9))
    def test_many(n):
        assert runs(f"many-{n}") > 1

    @pytest.mark.parametrize("v", ["a b::c -k"])
    def test_odd(v):
        assert runs("odd") > 1

    def test_ok():
        pass
    """
    _tests(project, body)
    _task(project, checks=["tests/"], args=["tests"], kind="regression")
    rec = verify(project, "T01").record
    assert rec.status == "pass", rec.reasons
    assert len(rec.flaky_rerun) == rerun.RERUN_LIMIT
    assert f"{FILE}::test_odd[a b::c -k]" in rec.flaky_rerun
    assert len(_log(project, "many-0")) == 2


def test_a_command_that_passes_the_first_time_is_not_run_again(project: Path) -> None:
    _tests(project, PASSING)
    _task(project)
    rec = verify(project, "T01").record
    assert rec.status == "pass", rec.reasons
    assert len(rec.commands) == 1 and rec.commands[0].retried_by is None
    assert rec.flaky_rerun == [] and len(_log(project, "ok")) == 1


def test_a_project_without_xdist_still_verifies(project: Path) -> None:
    with (project / "pyproject.toml").open("a") as fh:
        fh.write('[tool.pytest.ini_options]\naddopts = "-p no:xdist"\n')
    _tests(project, PASSING)
    _task(project)
    rec = verify(project, "T01").record
    assert rec.status == "pass", rec.reasons


@pytest.mark.parametrize("workers", ["0", "1"])
def test_a_module_teardown_error_charged_to_another_test_is_not_run_again(
    project: Path, workers: str
) -> None:
    body = """
    LEAKS = []

    @pytest.fixture(scope="module")
    def no_leak():
        yield
        assert LEAKS == [], "leaked"

    def test_leaks(no_leak):
        LEAKS.append(1)

    def test_unrelated():
        pass
    """
    _tests(project, body)
    # run alone, `test_unrelated` never sets up the fixture that checks for the leak
    _task(project, args=["-n", workers, FILE])
    _no_rerun(verify(project, "T01").record)


@pytest.mark.parametrize("phase", ["setup", "teardown"])
def test_an_error_beside_a_flaky_failure_forbids_the_rerun(project: Path, phase: str) -> None:
    before, after = (
        ('assert runs("fixture") > 1', "pass") if phase == "setup" else ("pass", 'assert runs("fixture") > 1')
    )
    body = f"""
    @pytest.fixture
    def noisy():
        {before}
        yield
        {after}

    def test_noisy(noisy):
        pass
    """
    _tests(project, FLAKY, body)
    _task(project)
    rec = verify(project, "T01").record
    _no_rerun(rec)
    assert rec.commands[0].error_count == 1


def test_ids_of_another_rootdir_are_not_run_again(project: Path) -> None:
    # a nested ini file makes `plugins/x` the rootdir, so its failed id names another file from the root
    (project / "plugins/x/tests").mkdir(parents=True)
    (project / "plugins/x/pytest.ini").write_text("[pytest]\naddopts = -p no:cacheprovider\n")
    (project / "plugins/x/tests/test_t.py").write_text("def test_f():\n    assert False\n")
    _tests(project, "def test_f():\n    runs('root')\n")
    _task(project, args=["plugins/x/tests"], checks=["tests/"], kind="regression")
    _no_rerun(verify(project, "T01").record)
    assert _log(project, "root") == []


@pytest.mark.parametrize("hook", ["pytest_sessionfinish", "pytest_runtestloop", "pytest_terminal_summary"])
@pytest.mark.parametrize("workers", ["0", "2"])
def test_a_project_hook_that_can_fail_the_session_forbids_the_rerun(
    project: Path, hook: str, workers: str
) -> None:
    # a gate of the whole session may not fire when only the failed test runs
    gates = {
        "pytest_sessionfinish": """
            def pytest_sessionfinish(session, exitstatus):
                if len(session.items) > 1:
                    session.exitstatus = 1
            """,
        "pytest_runtestloop": """
            def pytest_runtestloop(session):
                pass
            """,
        "pytest_terminal_summary": """
            def pytest_terminal_summary(terminalreporter):
                pass
            """,
    }
    (project / "tests/conftest.py").write_text(textwrap.dedent(gates[hook]))
    _tests(project, PASSING, FLAKY)
    _task(project, args=["-n", workers, "tests"], checks=["tests/"], kind="regression")
    _no_rerun(verify(project, "T01").record)


def test_a_conftest_without_session_hooks_does_not_forbid_the_rerun(project: Path) -> None:
    (project / "tests/conftest.py").write_text("def pytest_configure(config):\n    pass\n")
    _tests(project, PASSING, FLAKY)
    _task(project, args=["-n", "2", "tests"], checks=["tests/"], kind="regression")
    rec = verify(project, "T01").record
    assert rec.status == "pass", rec.reasons
    assert rec.flaky_rerun == [f"{FILE}::test_flaky"]


def test_the_rerun_options_drop_targets_and_distribution_only() -> None:
    args = ["-n", "4", "--dist", "loadgroup", "-n8", "--numprocesses=2", "--max-worker-restart", "0"]
    args += ["-W", "error::UserWarning", "--timeout=60", "-vv", "tests/unit", "plugins/x/tests"]
    assert rerun.rerun_options(args) == ["-W", "error::UserWarning", "--timeout=60", "-vv", "-n", "0"]


def test_evidence_written_before_h20_loads_and_judges_as_before(project: Path) -> None:
    _tests(project, PASSING, BROKEN)
    _task(project)
    new = verify(project, "T01").record.model_dump(mode="json")
    old = copy.deepcopy(new)
    del old["flaky_rerun"]
    old["commands"] = old["commands"][:1]
    for key in ("retried_by", "failed_tests", "passed_tests"):
        del old["commands"][0][key]
    loaded = EvidenceRecord.model_validate(old)
    status, reasons = judge(loaded.commands, loaded.scenarios, require_scenarios=True, protected_mismatch=[])
    assert status == "fail" and "command pytest exited 1" in reasons
    old["status"] = "pass"
    with pytest.raises(ValidationError, match="claims pass"):
        EvidenceRecord.model_validate(old)


# ----------------------------------------------------------------------------- H20-S2


def test_a_failure_that_repeats_stays_failed_with_both_runs_recorded(project: Path) -> None:
    _tests(project, PASSING, FLAKY, BROKEN)
    _task(project)
    rec = verify(project, "T01").record
    assert rec.status == "fail"
    first, second = rec.commands
    assert (first.exit_code, second.exit_code) == (1, 1)
    assert first.failed_tests == [f"{FILE}::test_broken", f"{FILE}::test_flaky"]
    assert second.passed_tests == [f"{FILE}::test_flaky"]
    assert rec.flaky_rerun == []  # a re-run that did not pass excuses nothing
    assert "command pytest exited 1" in rec.reasons
    assert rec.scenarios[0].not_passed == [f"{FILE}::test_broken"]
    assert len(_log(project, "broken")) == 2  # once more, not until it passes
    with pytest.raises(TaskError, match="do not pass"):
        complete(project, "T01")


def test_more_failures_than_the_limit_are_not_run_again(project: Path) -> None:
    body = """
    @pytest.mark.parametrize("n", range(11))
    def test_many(n):
        assert runs(f"many-{n}") > 1
    """
    _tests(project, body)
    _task(project)
    _no_rerun(verify(project, "T01").record)
    assert len(_log(project, "many-0")) == 1


def test_a_skip_in_the_rerun_is_not_a_pass(project: Path) -> None:
    body = """
    def test_gone():
        if runs("gone") > 1:
            pytest.skip("not this time")
        assert False
    """
    _tests(project, PASSING, body)
    # no scenario looks at the skipped test: only the command rule can refuse it
    _task(project, checks=[f"{FILE}::test_ok"], kind="regression", args=["tests"])
    rec = verify(project, "T01").record
    assert rec.status == "fail"
    assert [c.exit_code for c in rec.commands] == [1, 0]
    assert rec.commands[1].passed_tests == [] and rec.flaky_rerun == []
    assert rec.scenarios[0].status == "pass"
    assert rec.reasons == ["command pytest exited 1"]


def test_a_timed_out_command_is_not_run_again(project: Path) -> None:
    body = """
    import time

    def test_slow():
        time.sleep(60)
    """
    _tests(project, FLAKY, body)
    _task(project)
    rec = verify(project, "T01", timeout=2).record
    assert rec.commands[0].exit_code == 124
    _no_rerun(rec)


def test_a_rerun_that_runs_out_of_the_shared_deadline_fails(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tests(project, FLAKY)
    _task(project)
    given: list[float] = []

    def run(argv: list[str], **kw: Any) -> Any:
        given.append(kw["timeout"])
        if "--" in argv:
            raise subprocess.TimeoutExpired(argv, kw["timeout"])
        return subprocess.run(argv, **kw)

    fake = types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(ht, "subprocess", fake)
    rec = verify(project, "T01", timeout=300).record
    assert rec.status == "fail"
    assert [c.exit_code for c in rec.commands] == [1, 124]
    assert len(given) == 2 and given[1] < given[0] <= 300  # one deadline for both runs
    assert rec.flaky_rerun == []


@pytest.mark.parametrize(("workers", "code"), [("0", 2), ("2", 1)])
def test_a_collection_error_is_not_run_again(project: Path, workers: str, code: int) -> None:
    _tests(project, FLAKY)
    (project / "tests/test_broken_import.py").write_text("import nothing_of_this_name_h20\n")
    _task(project, args=["-n", workers, "tests"], checks=["tests/"], kind="regression")
    rec = verify(project, "T01").record
    # under xdist a collection error exits 1, like a failed test
    assert rec.commands[0].exit_code == code
    _no_rerun(rec)


def test_tests_a_crashed_worker_never_ran_forbid_the_rerun(project: Path) -> None:
    body = """
    def test_crash():
        if runs("crash") == 1:
            os._exit(3)

    def test_later():
        runs("later")
    """
    _tests(project, body)
    _task(project, args=["-n", "1", "--max-worker-restart=0", FILE])
    rec = verify(project, "T01").record
    assert rec.commands[0].exit_code == 1 and _log(project, "later") == []
    _no_rerun(rec)


def test_a_source_change_during_the_run_forbids_the_rerun(project: Path) -> None:
    body = """
    def test_writes():
        (Path(__file__).parent / "made.txt").write_text(str(runs("writes")))
        assert False
    """
    _tests(project, body)
    _task(project)
    rec = verify(project, "T01").record
    _no_rerun(rec)
    assert len(_log(project, "writes")) == 1
    assert any("source changed during verification" in r for r in rec.reasons)


def _edits() -> dict[str, Any]:
    def first(key: str, value: Any) -> Any:
        return lambda d: d["commands"][0].__setitem__(key, value)

    def second(key: str, value: Any) -> Any:
        return lambda d: d["commands"][1].__setitem__(key, value)

    def other_target(d: dict[str, Any]) -> None:
        d["commands"][1]["argv"][-1] = f"{FILE}::test_ok"

    def no_rerun_command(d: dict[str, Any]) -> None:
        del d["commands"][1]

    return {
        "unmarked": first("retried_by", None),
        "other_name": first("retried_by", "ruff"),
        "not_exit_1": first("exit_code", 2),
        "timeout": first("exit_code", 124),
        "no_ids": first("failed_tests", []),
        "more_ids": first("failed_tests", [f"{FILE}::test_flaky", f"{FILE}::test_other"]),
        "not_a_test_id": first("failed_tests", [FILE]),
        "rerun_failed": second("exit_code", 1),
        "rerun_renamed": second("name", "pytest again"),
        "rerun_not_passed": second("passed_tests", []),
        "rerun_other_target": other_target,
        "rerun_removed": no_rerun_command,
        "had_errors": first("error_count", 1),
        "rerun_had_errors": second("error_count", 1),
        "list_hidden": lambda d: d.__setitem__("flaky_rerun", []),
    }


@pytest.fixture(scope="module")
def flaky_record(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = _new_project(tmp_path_factory.mktemp("h20"))
    _tests(root, PASSING, FLAKY)
    _task(root)
    record = verify(root, "T01").record
    assert record.status == "pass", record.reasons
    return record.model_dump(mode="json")


@pytest.mark.parametrize("edit", sorted(_edits()))
def test_a_record_that_only_claims_the_rerun_is_rejected(flaky_record: dict[str, Any], edit: str) -> None:
    doc = copy.deepcopy(flaky_record)
    EvidenceRecord.model_validate(doc)  # the untouched record is accepted
    _edits()[edit](doc)
    with pytest.raises(ValidationError):
        EvidenceRecord.model_validate(doc)
