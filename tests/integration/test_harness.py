"""H01: verification evidence cannot be faked, and failures propagate."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
import yaml

from mlops_factory.canonical import digest_file
from mlops_factory.harness.evidence import CommandResult, ScenarioResult, judge, map_scenarios
from mlops_factory.harness.tasks import TaskError, complete, load_task, status_markdown, verify
from mlops_factory.testing.netguard import NetworkBlocked

PROJECT = Path(__file__).resolve().parents[2]

TESTS = textwrap.dedent("""
    def test_ok(): assert True
    def test_ok2(): assert 1 + 1 == 2
""")
MIXED = textwrap.dedent("""
    import pytest
    def test_bad(): assert False
    @pytest.mark.skip(reason="not run")
    def test_skipped(): pass
""")


def _task(
    tid: str, checks: list[str], *, deps: list[str] | None = None, protected: dict[str, str] | None = None
) -> dict[str, object]:
    return {
        "schema_version": "factory.task/v1",
        "id": tid,
        "title": "t",
        "milestone": "M0",
        "depends_on": deps or [],
        "status": "todo",
        "owner_role": "agent",
        "allowed_paths": ["src/**"],
        "inputs": [],
        "outputs": ["x"],
        "acceptance_scenarios": [{"id": f"{tid}-S1", "description": "d", "checks": checks}],
        "verify_commands": [
            {"name": "pytest", "kind": "pytest", "args": sorted({c.split("::")[0] for c in checks})}
        ],
        "protected_digests": protected or {},
    }


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "p"
    (root / "tasks").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "docs/dev/plan").mkdir(parents=True)
    (root / "docs/dev/plan/m0.md").write_text("# M0\n\n## T01: first\n\n## T02: second\n")
    (root / "pyproject.toml").write_text('[project]\nname="p"\n[tool.mlops-factory]\nroot = true\n')
    (root / "tests/test_t.py").write_text(TESTS)
    (root / "tests/test_mixed.py").write_text(MIXED)
    return root


def _write(root: Path, spec: dict[str, object]) -> None:
    (root / "tasks" / f"{spec['id']}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))


def test_passing_task_completes(project: Path) -> None:
    _write(project, _task("T01", ["tests/test_t.py::test_ok", "tests/test_t.py::test_ok2"]))
    out = verify(project, "T01")
    assert out.record.status == "pass", out.record.reasons
    summary = complete(project, "T01")
    assert load_task(project, "T01").status == "done"
    assert json.loads(summary.read_text())["status"] == "pass"
    assert "| T01 | first |" in status_markdown(project)


def test_done_releases_the_tasks_claim(project: Path) -> None:
    """A done task keeps no claim: a stale claim refused a later task's claim over the same paths
    (M3, E02 after E01; ADR-0014 practice log 17)."""
    from mlops_factory.harness.parallel import claim, claims_dir

    spec = _task("T01", ["tests/test_t.py::test_ok", "tests/test_t.py::test_ok2"])
    spec["allowed_paths"] = ["src/area/**", "tests/test_t.py"]
    _write(project, spec)
    claim(project, load_task(project, "T01"), "impl-t01")
    assert (claims_dir(project) / "T01.json").exists()
    assert verify(project, "T01").record.status == "pass"
    complete(project, "T01")
    assert not (claims_dir(project) / "T01.json").exists()


def test_failing_scenario_cannot_complete(project: Path) -> None:
    _write(project, _task("T01", ["tests/test_t.py::test_ok", "tests/test_mixed.py::test_bad"]))
    out = verify(project, "T01")
    assert out.record.status == "fail"
    with pytest.raises(TaskError, match=r"do not pass|latest evidence is fail"):
        complete(project, "T01")
    assert load_task(project, "T01").status == "todo"


def test_skipped_test_is_not_a_pass(project: Path) -> None:
    _write(project, _task("T01", ["tests/test_mixed.py::test_skipped"]))
    out = verify(project, "T01")
    assert out.record.status == "fail"
    assert "tests/test_mixed.py::test_skipped" in out.record.scenarios[0].not_passed


def test_scenario_matching_no_test_is_an_empty_report(project: Path) -> None:
    _write(project, _task("T01", ["tests/test_t.py::test_missing"]))
    rec = verify(project, "T01").record
    assert rec.status == "fail" and any("no test ran" in r for r in rec.reasons)


def test_source_change_after_verify_requires_reverify(project: Path) -> None:
    _write(project, _task("T01", ["tests/test_t.py::test_ok"]))
    assert verify(project, "T01").record.status == "pass"
    (project / "tests/test_t.py").write_text(TESTS + "\n# edited\n")
    with pytest.raises(TaskError, match="source changed"):
        complete(project, "T01")


def test_dependency_must_be_done(project: Path) -> None:
    _write(project, _task("T01", ["tests/test_t.py::test_ok"]))
    _write(project, _task("T02", ["tests/test_t.py::test_ok"], deps=["T01"]))
    assert verify(project, "T02").record.status == "pass"
    with pytest.raises(TaskError, match="dependencies not done"):
        complete(project, "T02")


def test_protected_digest_change_fails(project: Path) -> None:
    guard = project / "guarded.txt"
    guard.write_text("v1")
    _write(project, _task("T01", ["tests/test_t.py::test_ok"], protected={"guarded.txt": digest_file(guard)}))
    assert verify(project, "T01").record.status == "pass"
    guard.write_text("v2")
    rec = verify(project, "T01").record
    assert rec.status == "fail" and rec.protected_mismatch == ["guarded.txt"]


def test_judge_rules() -> None:
    ok = CommandResult(name="c", argv=["x"], exit_code=0, duration_seconds=0)
    bad = CommandResult(name="c", argv=["x"], exit_code=1, duration_seconds=0)
    scen = map_scenarios({"T01-S1": ["a"]}, {"a": "passed"})
    assert judge([ok], scen, require_scenarios=True, protected_mismatch=[])[0] == "pass"
    assert judge([bad], scen, require_scenarios=True, protected_mismatch=[])[0] == "fail"
    assert judge([ok], [], require_scenarios=True, protected_mismatch=[])[0] == "fail"
    errored = [ScenarioResult(id="T01-S1", status="fail", tests_matched=1, tests_passed=0, not_passed=["a"])]
    assert judge([ok], errored, require_scenarios=True, protected_mismatch=[])[0] == "fail"


def _cli(*args: str, cwd: Path = PROJECT) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.parametrize(
    "args",
    [
        ["smoke", "--case", "future"],
        ["candidate", "freeze", "--case", "future", "--request-id", "r", "--reservation-id", "b"],
        ["eval", "propose-thresholds", "--case", "future"],
    ],
)
def test_unimplemented_entry_points_exit_69(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    # The case entry points resolve the case adapter through `mlops_factory.cases` (ADR-0034); a
    # registered case without an adapter package ("future" stands in for one once all six exist)
    # exits 69 instead of succeeding. acceptance (G02), demo (S04) and loop (H04) are implemented.
    from typer.testing import CliRunner

    import mlops_factory.cases as cases
    from mlops_factory.cli.main import app

    monkeypatch.setattr(cases, "CASES", (*cases.CASES, "future"))
    # the `--case` check (V17, `caseargs`) refuses an id that is none of the six before any command runs;
    # lift it for "future" so that this test still reaches the exit-69 path of an adapter-less case
    import mlops_factory.caseargs as caseargs

    monkeypatch.setattr(caseargs, "parse_case", lambda value, **_kw: value)
    out = CliRunner().invoke(app, args)
    assert out.exit_code == 69, out.output
    assert "not implemented yet" in out.output and "U02" in out.output


def test_cli_outside_project_is_boundary_error(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "FACTORY_PROJECT_ROOT"}
    out = subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", "snapshot"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 3


def test_make_propagates_failures() -> None:
    no_task = subprocess.run(
        ["make", "-s", "verify"], cwd=PROJECT, capture_output=True, text=True, timeout=120
    )
    assert no_task.returncode != 0 and "TASK=<ID> is required" in no_task.stderr
    unknown = subprocess.run(
        ["make", "-s", "verify", "TASK=Z99"], cwd=PROJECT, capture_output=True, text=True, timeout=600
    )
    assert unknown.returncode != 0 and "no definition" in unknown.stderr


def test_offline_guard_blocks_internet_but_not_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACTORY_NO_NETWORK", "1")
    from mlops_factory.testing import netguard

    netguard.install()
    with pytest.raises(NetworkBlocked):
        socket.create_connection(("192.0.2.1", 80), timeout=1)  # TEST-NET-1, never routable
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        with socket.create_connection(server.getsockname(), timeout=2):
            pass


def test_forged_pass_evidence_is_refused(project: Path) -> None:
    """Review fix: `complete()` re-judges contents instead of trusting `status`."""
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.snapshot import take_snapshot

    _write(project, _task("T01", ["tests/test_t.py::test_ok"]))
    rec = verify(project, "T01").record
    forged = rec.model_dump(mode="json")
    forged["commands"][0]["exit_code"] = 1  # a failing run ...
    forged["status"] = "pass"  # ... relabelled as pass
    forged["source_digest"] = take_snapshot(project).digest
    ev_dir = FactoryPaths(project).evidence / "T01"
    (ev_dir / "verify-99999999T999999999999Z-forged00.json").write_text(json.dumps(forged))
    with pytest.raises(Exception, match="claims pass"):
        complete(project, "T01")


def test_dependency_needs_evidence_not_just_yaml_status(project: Path) -> None:
    dep = _task("T01", ["tests/test_t.py::test_ok"])
    dep["status"] = "done"
    dep["evidence_refs"] = ["tasks/evidence/T01.json"]  # claimed, but no summary exists
    _write(project, dep)
    _write(project, _task("T02", ["tests/test_t.py::test_ok"], deps=["T01"]))
    assert verify(project, "T02").record.status == "pass"
    with pytest.raises(TaskError, match="dependencies not done"):
        complete(project, "T02")


@pytest.mark.parametrize("arg", ["--deselect=tests/test_t.py::test_ok", "-k", "--ignore=tests", "-p", "-x"])
def test_verify_commands_cannot_drop_tests(arg: str) -> None:
    from pydantic import ValidationError

    from mlops_factory.contracts.tasks import VerifyCommand

    with pytest.raises(ValidationError):
        VerifyCommand(name="pytest", kind="pytest", args=["tests", arg])


def test_one_deadline_covers_all_verify_commands(project: Path) -> None:
    # H04 review 5: the timeout applied to each command, so three hanging commands took 3x the cap.
    (project / "tests/test_slow.py").write_text("import time\ndef test_hang(): time.sleep(60)\n")
    spec = _task("T01", ["tests/test_slow.py::test_hang"])
    spec["verify_commands"] = [
        {"name": f"pytest-{i}", "kind": "pytest", "args": ["tests/test_slow.py"]} for i in range(3)
    ]
    _write(project, spec)
    t0 = time.monotonic()
    rec = verify(project, "T01", timeout=8).record
    assert time.monotonic() - t0 < 40
    assert rec.status == "fail" and [c.exit_code for c in rec.commands] == [124, 124, 124]
    assert all("verify deadline" in (c.output_tail or "") for c in rec.commands)


def test_sources_changed_during_verification_fail_the_evidence(project: Path) -> None:
    # A command (or a process left behind) that rewrites a source file while verify runs.
    (project / "src").mkdir()
    (project / "src/app.py").write_text("VALUE = 1\n")
    (project / "tests/test_rewrite.py").write_text(
        "from pathlib import Path\n"
        "def test_rewrites():\n"
        "    p = Path(__file__).parents[1] / 'src/app.py'\n"
        "    p.write_text('VALUE = 2\\n')\n"
    )
    _write(project, _task("T01", ["tests/test_rewrite.py::test_rewrites"]))
    rec = verify(project, "T01").record
    assert rec.status == "fail"
    assert any(r.startswith("source changed during verification") for r in rec.reasons)
    with pytest.raises(TaskError, match=r"latest evidence is fail|source changed"):
        complete(project, "T01")


def test_two_verify_runs_in_one_second_keep_their_own_logs(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H01-R3: the log file name had second resolution, so a second verify of the same task within
    the same second overwrote the first run's log, and the first evidence's `log_ref` then showed the
    other run's output (seen in T03 as test_loop_runs_a_task_to_done_with_fake_claude: the failing
    attempt's log was gone). Each run now gets its own prefix and logs are created exclusively."""
    import mlops_factory.harness.tasks as ht

    fixed = ht.now_utc()
    monkeypatch.setattr(ht, "now_utc", lambda: fixed)  # both runs start in the same instant
    test = project / "tests/test_mark.py"
    test.write_text("def test_mark():\n    print('RUN-ONE')\n    assert False\n")
    _write(project, _task("T01", ["tests/test_mark.py::test_mark"]))
    first = verify(project, "T01").record
    test.write_text("def test_mark():\n    print('RUN-TWO')\n")
    second = verify(project, "T01").record
    assert first.status == "fail" and second.status == "pass"
    one, two = first.commands[0].log_ref, second.commands[0].log_ref
    assert one != two
    assert "RUN-ONE" in (project / one).read_text() and "RUN-TWO" not in (project / one).read_text()
    second_log = (project / two).read_text()
    assert "RUN-ONE" not in second_log and "1 passed" in second_log


def test_planted_bytecode_does_not_replace_the_source(project: Path) -> None:
    # H04 review 2: a .pyc compiled from correct code, carrying the wrong source's mtime and size in
    # its header, ran instead of the wrong source; the snapshot excludes __pycache__.
    import importlib.util
    from importlib._bootstrap_external import _code_to_timestamp_pyc  # type: ignore[attr-defined]

    pkg = project / "src/pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    wrong = pkg / "core.py"
    wrong.write_text("def answer():\n    return 2\n")
    (project / "tests/test_core.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))\n"
        "from pkg.core import answer\n"
        "def test_answer(): assert answer() == 1\n"
    )
    st = wrong.stat()
    code = compile("def answer():\n    return 1\n", str(wrong), "exec")
    planted = Path(importlib.util.cache_from_source(str(wrong)))
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.write_bytes(bytes(_code_to_timestamp_pyc(code, int(st.st_mtime), st.st_size)))
    _write(project, _task("T01", ["tests/test_core.py::test_answer"]))
    rec = verify(project, "T01").record
    assert rec.status == "fail", "the planted bytecode ran instead of the source"
    assert "tests/test_core.py::test_answer" in rec.scenarios[0].not_passed
