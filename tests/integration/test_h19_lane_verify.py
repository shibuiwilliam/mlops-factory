"""H19 (ADR-0089 decisions 1 and 2): verification lanes and `task done --at`.

Each test builds a throwaway git project. The environment build is replaced by a `python` that execs the
interpreter of this test run (no uv, no network); the verification itself is the real `factory verify`
started by the lane's default runner, unless a test says otherwise.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner, Result

from mlops_factory.canonical import digest_file
from mlops_factory.cli.main import app
from mlops_factory.control.ledger import Ledger
from mlops_factory.harness import lanes
from mlops_factory.harness import tasks as harness
from mlops_factory.harness.evidence import latest_evidence

GIT_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
}
VALUE_TEST = """\
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_value():
    assert (ROOT / "src/pkg/value.py").read_text() == "VALUE = 1\\n"
    flag = ROOT / ".factory/data/flag"  # a runtime input: absent or "ok"
    assert not flag.exists() or flag.read_text() == "ok"
"""


def git(root: Path, *args: str) -> str:
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")}, **GIT_ENV}
    proc = subprocess.run(
        ["git", "-C", str(root), *args], env=env, capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def commit(root: Path, message: str = "change") -> str:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)
    return git(root, "rev-parse", "HEAD")


def task_doc(task_id: str, **over: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": "factory.task/v1",
        "id": task_id,
        "title": task_id,
        "milestone": "M23",
        "depends_on": [],
        "status": "todo",
        "kind": "feature",
        "owner_role": "agent",
        "allowed_paths": ["src/pkg/**", "tests/test_value.py"],
        "inputs": ["x"],
        "outputs": ["x"],
        "acceptance_scenarios": [
            {"id": f"{task_id}-S1", "description": "value", "checks": ["tests/test_value.py"]}
        ],
        "verify_commands": [{"name": "pytest", "kind": "pytest", "args": ["tests/test_value.py"]}],
    }
    return {**doc, **over}


def write_task(root: Path, task_id: str, **over: Any) -> None:
    write(root, f"tasks/{task_id}.yaml", yaml.safe_dump(task_doc(task_id, **over), sort_keys=False))


@pytest.fixture(autouse=True)
def lanes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Lanes of these tests stay in the test's own directory (the default location has its own tests)."""
    home = tmp_path.resolve() / "lanes"
    monkeypatch.setenv(lanes.LANES_ENV, str(home))
    return home


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = (tmp_path / "project").resolve()
    write(root, ".gitignore", "/.factory/\n.venv/\n__pycache__/\nnode_modules/\n")
    write(
        root,
        "pyproject.toml",
        '[project]\nname = "fixture"\nversion = "0"\n\n[tool.pytest.ini_options]\n\n'
        "[tool.mlops-factory]\nroot = true\n",
    )
    write(root, "src/pkg/value.py", "VALUE = 1\n")
    write(root, "tests/test_value.py", VALUE_TEST)
    write(root, "docs/note.md", "one\n")
    write(root, "docs/dev/plan/status.md", "generated\n")
    write(root, "src/mlops_factory/cli/main.py", "# the command line, a shared file\n")
    write_task(root, "D01", status="done", evidence_refs=["tasks/evidence/D01.json"])
    write(root, "tasks/evidence/D01.json", json.dumps({"task": "D01", "status": "pass"}))
    write_task(root, "X01", depends_on=["D01"])
    write_task(root, "R01", kind="regression", allowed_paths=[], depends_on=["D01"])
    git(root, "init", "-q", "-b", "main")
    commit(root, "base")
    return root


def fake_sync(lane: Path) -> tuple[int, str]:
    """The lane's environment: a `python` that is the interpreter of this test run."""
    python = write(lane, ".venv/bin/python", f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o755)
    return 0, ""


def lane_verify(root: Path, task_id: str = "X01", **kw: Any) -> lanes.LaneOutcome:
    kw.setdefault("sync", fake_sync)
    kw.setdefault("log", lambda _msg: None)
    return lanes.verify_in_lane(root, task_id, **kw)


def real_then(root: Path, before: Callable[[Path], None]) -> lanes.Runner:
    def run(lane: Path, task_id: str) -> tuple[int, str]:
        before(lane)
        return lanes.default_runner(root, lane, task_id)

    return run


def assert_no_lane(root: Path) -> None:
    d = lanes.lanes_dir(root)
    assert not d.exists() or list(d.iterdir()) == []
    assert git(root, "worktree", "list", "--porcelain").count("worktree ") == 1


def evidence_files(root: Path, task_id: str = "X01") -> list[Path]:
    return sorted((root / ".factory" / "evidence" / task_id).glob("verify-*.json"))


def summary_of(root: Path, task_id: str = "X01") -> dict[str, Any]:
    return json.loads((root / "tasks" / "evidence" / f"{task_id}.json").read_text())


# ----------------------------------------------------------------------------- the lane (H19-S1)


def test_lane_verifies_the_commit_while_the_project_tree_is_edited(project: Path) -> None:
    rev = git(project, "rev-parse", "HEAD")
    seen: list[str] = []

    def edit_the_project(lane: Path) -> None:
        seen.append((lane / "src/pkg/value.py").read_text())
        write(project, "src/pkg/value.py", "VALUE = 2\n")
        write(project, "src/pkg/new_module.py", "BROKEN(\n")

    out = lane_verify(project, runner=real_then(project, edit_the_project))
    assert out.record.status == "pass", out.record.reasons
    assert (out.exit_code, out.rev) == (0, rev)
    assert (out.record.git_head, out.record.git_dirty) == (rev, False)
    assert seen == ["VALUE = 1\n"]
    assert (project / "src/pkg/value.py").read_text() == "VALUE = 2\n"
    # the evidence is the project's now: record, side file and the logs it refers to
    assert out.path.parent == project / ".factory" / "evidence" / "X01"
    assert latest_evidence(out.path.parent) == (out.path, out.record)
    assert out.path.with_name(out.path.name + harness.SIDECAR_SUFFIX).is_file()
    assert all((project / str(c.log_ref)).is_file() for c in out.record.commands)
    assert out.record.commands[0].argv[0] != str(project / ".venv" / "bin" / "python")
    assert not out.lane.exists()
    assert_no_lane(project)


def test_lane_gets_the_listed_inputs_and_never_the_operator(project: Path) -> None:
    for name in lanes.RUNTIME_INPUTS:
        write(project, f".factory/{name}/sub/file", name)
    secret = write(project, ".factory/operator/tokens/person", "secret")
    for other in ("runtime/claims/c.json", "temporal/db", "evidence/X99/old.json", "mlflow/db", "lanes/o/f"):
        write(project, f".factory/{other}", "x")
    (project / ".factory/data/absolute").symlink_to(secret)
    (project / ".factory/data/directory").symlink_to(secret.parent, target_is_directory=True)
    (project / ".factory/data/relative").symlink_to("../operator/tokens/person")
    (project / ".factory/data/inner").symlink_to("sub/file")
    write(project, "console/node_modules/dep/index.js", "export {}\n")
    with Ledger(project / ".factory/control.sqlite") as led:
        led.record("note", "n1", "made", "controller", value=1)
    seen: dict[str, Any] = {}

    def inspect(lane: Path) -> None:
        fp = lane / ".factory"
        seen["top"] = sorted(p.name for p in fp.iterdir() if not p.name.startswith("control.sqlite"))
        seen["inputs"] = {n: (fp / n / "sub/file").read_text() for n in lanes.RUNTIME_INPUTS}
        reached = []
        for dirpath, dirs, files in os.walk(lane, followlinks=True):
            reached += [os.path.realpath(os.path.join(dirpath, n)) for n in (*dirs, *files)]
        seen["operator"] = [r for r in reached if r.startswith(str(secret.parent.parent))]
        seen["inner"] = (fp / "data/inner").read_text()
        modules = lane / "console/node_modules"
        seen["modules"] = (modules.is_symlink(), (modules / "dep/index.js").read_text())
        with Ledger(fp / "control.sqlite") as led:
            seen["events"] = [e["kind"] for e in led.events("n1")]
            led.record("note", "n1", "lane-only", "controller")
        (fp / "data/sub/file").write_text("changed in the lane")
        (modules / "dep/index.js").write_text("changed in the lane")

    out = lane_verify(project, runner=real_then(project, inspect))
    assert out.record.status == "pass", out.record.reasons
    assert seen["top"] == sorted(lanes.RUNTIME_INPUTS)
    assert seen["inputs"] == {n: n for n in lanes.RUNTIME_INPUTS}
    assert seen["operator"] == []
    assert seen["inner"] == "data"
    assert seen["modules"] == (False, "export {}\n")
    assert seen["events"] == ["made"]
    # copies: the project's state is what it was
    assert (project / ".factory/data/sub/file").read_text() == "data"
    assert (project / "console/node_modules/dep/index.js").read_text() == "export {}\n"
    with Ledger(project / ".factory/control.sqlite") as led:
        assert [e["kind"] for e in led.events("n1")] == ["made"]
    assert secret.read_text() == "secret"


def test_input_directory_that_is_the_operator_directory_is_refused(project: Path) -> None:
    write(project, ".factory/operator/tokens/person", "secret")
    (project / ".factory/data").symlink_to("operator", target_is_directory=True)
    with pytest.raises(harness.TaskError, match="operator"):
        lane_verify(project)
    assert_no_lane(project)


def test_lane_environment_has_no_path_into_the_project(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane = lanes.lanes_dir(project) / "L"
    inside = [str(project / ".venv/bin"), str(project / "console/node_modules/.bin")]
    monkeypatch.setenv("PATH", os.pathsep.join([*inside, "/usr/bin", "/bin"]))
    monkeypatch.setenv("VIRTUAL_ENV", str(project / ".venv"))
    env = lanes.lane_env(project, lane)
    assert env["PATH"].split(os.pathsep) == [str(lane / ".venv/bin"), "/usr/bin", "/bin"]
    assert "VIRTUAL_ENV" not in env
    assert env["FACTORY_NO_NETWORK"] == "1"


def test_default_sync_is_offline_and_frozen_in_the_lane(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = tmp_path / "uv-called"
    uv = write(tmp_path, "tools/uv", f'#!/bin/sh\necho "$PWD $*" > {shlex.quote(str(called))}\n')
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(uv.parent), "/usr/bin", "/bin"]))
    lane = (tmp_path / "lane").resolve()
    lane.mkdir()
    assert lanes.default_sync(project, lane) == (0, "")
    assert called.read_text().strip() == f"{lane} sync --offline --frozen --all-groups"


def test_several_lanes_exist_at_once(project: Path) -> None:
    together: list[int] = []
    inner: list[lanes.LaneOutcome] = []

    def second(_lane: Path) -> None:
        def look(_other: Path) -> None:
            together.append(len(list(lanes.lanes_dir(project).iterdir())))

        inner.append(lane_verify(project, runner=real_then(project, look)))

    outer = lane_verify(project, runner=real_then(project, second))
    assert together == [2]
    assert (outer.record.status, inner[0].record.status) == ("pass", "pass")
    assert outer.lane != inner[0].lane
    assert len(evidence_files(project)) == 2
    assert_no_lane(project)


def test_keep_leaves_the_lane(project: Path) -> None:
    messages: list[str] = []
    out = lane_verify(project, keep=True, log=messages.append)
    assert (out.lane / "src/pkg/value.py").is_file()
    assert any("lane kept" in m and str(out.lane) in m for m in messages)
    git(project, "worktree", "remove", "--force", str(out.lane))


def test_a_failing_lane_brings_failing_evidence_back_and_is_removed(project: Path) -> None:
    write(project, "src/pkg/value.py", "VALUE = 3\n")
    rev = commit(project)
    out = lane_verify(project)
    assert out.record.status == "fail" and out.exit_code != 0
    assert (out.record.git_head, out.path.is_file()) == (rev, True)
    assert_no_lane(project)


def test_lane_is_removed_when_building_or_running_fails(project: Path) -> None:
    with pytest.raises(harness.TaskError, match="could not be built"):
        lane_verify(project, sync=lambda _lane: (1, "no wheel in the cache"))
    assert_no_lane(project)
    with pytest.raises(harness.TaskError, match="wrote no evidence"):
        lane_verify(project, runner=lambda _lane, _task: (2, "crashed"))
    assert_no_lane(project)

    def interrupted(lane: Path, _task: str) -> tuple[int, str]:
        write(lane, ".factory/evidence/X01/logs/partial.log", "half")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        lane_verify(project, runner=interrupted)
    assert (project / ".factory/evidence/X01/logs/partial.log").read_text() == "half"
    assert_no_lane(project)


def test_evidence_brought_back_never_overwrites(project: Path) -> None:
    write(project, ".factory/evidence/X01/logs/same.log", "the project's")

    def leave_log(lane: Path) -> None:
        write(lane, ".factory/evidence/X01/logs/same.log", "the lane's")

    lane_verify(project, runner=real_then(project, leave_log))
    assert (project / ".factory/evidence/X01/logs/same.log").read_text() == "the project's"


@pytest.mark.parametrize("rel", ["src/pkg/value.py", "src/pkg/untracked.py"])
def test_lane_refuses_uncommitted_own_paths(project: Path, rel: str) -> None:
    write(project, rel, "VALUE = 9\n")
    with pytest.raises(harness.TaskError, match=Path(rel).name):
        lane_verify(project)
    assert_no_lane(project)
    assert evidence_files(project) == []


def test_lane_does_not_need_a_clean_tree_outside_the_own_paths(project: Path) -> None:
    write(project, "docs/note.md", "being edited by someone else\n")
    assert lane_verify(project).record.status == "pass"


def test_lane_refuses_a_git_configuration_that_runs_commands(project: Path, tmp_path: Path) -> None:
    marker = tmp_path / "filter-ran"
    git(project, "config", "filter.x.smudge", f"touch {shlex.quote(str(marker))}; cat")
    write(project, ".gitattributes", "* filter=x\n")
    with pytest.raises(harness.TaskError, match="unsafe git configuration"):
        lane_verify(project)
    assert not marker.exists()
    assert not lanes.lanes_dir(project).exists()


def test_lane_runs_no_checkout_hook(project: Path, tmp_path: Path) -> None:
    marker = tmp_path / "hook-ran"
    hook = write(project, ".git/hooks/post-checkout", f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\n")
    hook.chmod(0o755)
    assert lane_verify(project).record.status == "pass"
    assert not marker.exists()


@pytest.mark.parametrize("rev", ["no-such-rev", "--help", ""])
def test_a_name_that_is_not_a_commit_is_refused(project: Path, rev: str) -> None:
    with pytest.raises(harness.TaskError, match="does not name a commit"):
        lane_verify(project, rev=rev)
    with pytest.raises(harness.TaskError, match="does not name a commit"):
        harness.complete(project, "X01", at=rev)


# ----------------------------------------------------------------------------- where lanes live (H19-S1)


def mode_of(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.fixture
def temp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The default location, with a temporary directory of this test's own."""
    shared = tmp_path.resolve() / "tmpdir"
    shared.mkdir()
    monkeypatch.delenv(lanes.LANES_ENV)
    monkeypatch.setattr(tempfile, "tempdir", str(shared))
    return shared


def test_lanes_are_private_and_outside_the_project_by_default(project: Path, temp_root: Path) -> None:
    out = lane_verify(project)
    assert out.record.status == "pass", out.record.reasons
    assert out.lane.parent == lanes.lanes_dir(project)
    assert out.lane.parent.parent == temp_root / "mlops-factory-lanes"
    assert not out.lane.is_relative_to(project)
    assert mode_of(out.lane.parent) == mode_of(out.lane.parent.parent) == 0o700
    assert not (project / ".factory" / "lanes").exists()
    # one directory per project
    assert lanes.lanes_dir(project.parent / "another") != lanes.lanes_dir(project)
    assert_no_lane(project)


def test_the_lanes_directory_can_be_chosen(project: Path, lanes_home: Path) -> None:
    out = lane_verify(project)
    assert out.lane.parent == lanes_home
    assert mode_of(lanes_home) == 0o700


@pytest.mark.parametrize("where", ["", ".factory/lanes", "src/lanes", "SRC/Lanes", "relative/lanes"])
def test_lanes_inside_the_project_or_relative_are_refused(
    project: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    value = where if where.startswith("relative") else str(project / where)
    monkeypatch.setenv(lanes.LANES_ENV, value)
    with pytest.raises(harness.TaskError, match=r"inside the project|absolute path"):
        lane_verify(project)
    assert git(project, "worktree", "list", "--porcelain").count("worktree ") == 1
    assert not (project / ".factory" / "lanes").exists()


def test_a_temporary_directory_inside_the_project_is_refused(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(lanes.LANES_ENV)
    monkeypatch.setattr(tempfile, "tempdir", str(project / ".factory"))
    with pytest.raises(harness.TaskError, match="inside the project"):
        lane_verify(project)


@pytest.mark.parametrize("level", ["shared", "project"])
def test_a_planted_link_is_refused(project: Path, temp_root: Path, tmp_path: Path, level: str) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    target = lanes.lanes_dir(project)
    link = target.parent if level == "shared" else target
    link.parent.mkdir(mode=0o700, exist_ok=True)
    link.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(harness.TaskError, match="is a link"):
        lane_verify(project)
    assert list(elsewhere.iterdir()) == []


def test_a_chosen_directory_that_links_into_the_project_is_refused(project: Path, lanes_home: Path) -> None:
    lanes_home.symlink_to(project / "src", target_is_directory=True)
    with pytest.raises(harness.TaskError, match="inside the project"):
        lane_verify(project)


def test_a_directory_others_can_write_is_refused(project: Path, lanes_home: Path) -> None:
    lanes_home.mkdir()
    lanes_home.chmod(0o777)
    with pytest.raises(harness.TaskError, match="writable by others"):
        lane_verify(project)
    assert list(lanes_home.iterdir()) == []


def test_a_directory_of_another_user_is_refused(
    project: Path, lanes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lanes_home.mkdir(mode=0o700)
    me = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: me + 1)
    with pytest.raises(harness.TaskError, match="not owned by the current user"):
        lane_verify(project)
    assert list(lanes_home.iterdir()) == []


# ----------------------------------------------------------------------------- done --at (H19-S2)


def test_done_at_records_the_revision_after_other_files_moved_on(project: Path) -> None:
    rev = lane_verify(project).rev
    write(project, "docs/note.md", "two\n")
    commit(project, "another task")
    write(project, "docs/other.md", "uncommitted\n")
    with pytest.raises(harness.TaskError, match="source changed after verification"):
        harness.complete(project, "X01")
    summary = harness.complete(project, "X01", at=rev[:10])
    data = json.loads(summary.read_text())
    assert (data["verified_at_rev"], data["git_head"], data["status"]) == (rev, rev, "pass")
    assert data["local_evidence_ref"].startswith(".factory/evidence/X01/verify-")
    assert harness.load_task(project, "X01").status == "done"


def test_done_without_at_records_no_revision(project: Path) -> None:
    assert harness.verify(project, "X01").record.status == "pass"
    harness.complete(project, "X01")
    assert "verified_at_rev" not in summary_of(project)


def test_done_at_refuses_a_revision_outside_the_history_of_head(project: Path) -> None:
    git(project, "checkout", "-q", "-b", "side")
    write(project, "docs/note.md", "side\n")
    side = commit(project, "side")
    assert lane_verify(project, rev=side).record.status == "pass"
    git(project, "checkout", "-q", "main")
    with pytest.raises(harness.TaskError, match="not an ancestor of HEAD"):
        harness.complete(project, "X01", at=side)
    assert harness.load_task(project, "X01").status == "todo"


@pytest.mark.parametrize("how", ["modified", "untracked", "deleted", "committed"])
def test_done_at_refuses_a_feature_whose_own_paths_changed(project: Path, how: str) -> None:
    rev = lane_verify(project).rev
    name = "value.py"
    if how == "modified":
        write(project, "src/pkg/value.py", "VALUE = 1  # later\n")
    elif how == "untracked":
        name = "later.py"
        write(project, "src/pkg/later.py", "X = 1\n")
    elif how == "deleted":
        (project / "src/pkg/value.py").unlink()
    else:
        write(project, "src/pkg/value.py", "VALUE = 1  # later\n")
        commit(project, "later")
    with pytest.raises(harness.TaskError, match=f"paths changed.*{name}"):
        harness.complete(project, "X01", at=rev)
    assert harness.load_task(project, "X01").status == "todo"


def test_done_at_refuses_undone_dependencies(project: Path) -> None:
    rev = lane_verify(project).rev
    write_task(project, "D01", status="todo")
    with pytest.raises(harness.TaskError, match="dependencies not done"):
        harness.complete(project, "X01", at=rev)


def test_done_at_needs_evidence_of_that_revision(project: Path) -> None:
    first = git(project, "rev-parse", "HEAD")
    with pytest.raises(harness.TaskError, match="no verify evidence"):
        harness.complete(project, "X01", at=first)
    lane_verify(project)
    write(project, "docs/note.md", "two\n")
    second = commit(project)
    with pytest.raises(harness.TaskError, match="no verify evidence"):
        harness.complete(project, "X01", at=second)
    harness.complete(project, "X01", at=first)


def test_done_at_does_not_take_evidence_of_a_dirty_tree(project: Path) -> None:
    write(project, "docs/note.md", "uncommitted\n")
    out = harness.verify(project, "X01")
    assert (out.record.status, out.record.git_dirty) == ("pass", True)
    with pytest.raises(harness.TaskError, match="no verify evidence"):
        harness.complete(project, "X01", at="HEAD")


def test_done_at_takes_the_latest_evidence_of_the_revision(project: Path) -> None:
    rev = lane_verify(project).rev
    write(project, ".factory/data/flag", "broken")
    assert lane_verify(project).record.status == "fail"
    with pytest.raises(harness.TaskError, match="do not pass"):
        harness.complete(project, "X01", at=rev)


def test_done_at_does_not_look_past_an_unreadable_newer_record(project: Path) -> None:
    rev = lane_verify(project).rev
    write(project, ".factory/evidence/X01/verify-99999999T000000000000Z-00000000.json", "{")
    with pytest.raises(harness.TaskError, match="unreadable evidence"):
        harness.complete(project, "X01", at=rev)


def test_done_at_keeps_the_task_definition_check(project: Path) -> None:
    rev = lane_verify(project).rev
    write_task(project, "X01", depends_on=["D01"], title="changed afterwards")
    with pytest.raises(harness.TaskError, match="task definition changed"):
        harness.complete(project, "X01", at=rev)


def test_done_at_records_a_regression_at_its_revision(project: Path) -> None:
    rev = lane_verify(project, "R01").rev
    write(project, "src/pkg/value.py", "VALUE = 5\n")
    commit(project, "development goes on")
    harness.complete(project, "R01", at=rev)
    assert summary_of(project, "R01")["verified_at_rev"] == rev


def test_a_directory_that_is_not_its_own_work_tree_has_no_revisions(project: Path, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    shutil.copytree(project, plain, ignore=shutil.ignore_patterns(".git", ".factory"))
    with pytest.raises(harness.TaskError, match="not the top of its own git work tree"):
        harness.complete(plain, "X01", at="HEAD")


# ----------------------------------------------------------------------------- done --at: review fixes
# Each of these was accepted by the first version of `done --at` although the code was not verified.


def complete_other_task(root: Path, task_id: str) -> None:
    assert harness.verify(root, task_id).record.status == "pass"
    harness.complete(root, task_id)


def refused(root: Path, task_id: str, at: str, match: str) -> None:
    with pytest.raises(harness.TaskError, match=match):
        harness.complete(root, task_id, at=at)
    assert harness.load_task(root, task_id).status != "done"


def test_done_at_refuses_a_regression_verified_before_its_dependency_was_done(project: Path) -> None:
    write_task(project, "R01", kind="regression", allowed_paths=[], depends_on=["D01", "X01"])
    early = commit(project, "X01 is not done yet")
    assert lane_verify(project, "R01").record.status == "pass"
    write(project, "src/pkg/feature.py", "X = 1\n")
    commit(project, "X01 implemented after the regression ran")
    complete_other_task(project, "X01")
    commit(project, "X01 done")
    refused(project, "R01", early, "dependencies were not done at.*X01")


def test_done_at_refuses_a_feature_verified_before_its_dependency_was_done(project: Path) -> None:
    write_task(project, "D01", status="todo", allowed_paths=["src/dep/**"])
    early = commit(project, "D01 is not done yet")
    assert lane_verify(project).record.status == "pass"
    write(project, "src/dep/api.py", "CHANGED_INTERFACE = True\n")
    write_task(project, "D01", status="done", evidence_refs=["tasks/evidence/D01.json"])
    commit(project, "D01 implemented afterwards")
    refused(project, "X01", early, "dependencies were not done at.*D01")


def test_done_at_refuses_evidence_that_does_not_record_a_dependency(project: Path) -> None:
    out = lane_verify(project)
    data = json.loads(out.path.read_text())
    data["dependencies"] = {}
    out.path.write_text(json.dumps(data))
    harness.write_lane_marker(out.path, "X01", out.rev, digest_file(out.path))
    refused(project, "X01", out.rev, "dependencies were not done at.*D01")


def test_the_lane_marks_the_evidence_it_brings_back(project: Path) -> None:
    out = lane_verify(project)
    marker = json.loads(out.path.with_name(out.path.name + ".lane").read_text())
    assert marker == {
        "schema_version": "factory.lane-evidence/v1",
        "task": "X01",
        "rev": out.rev,
        "evidence_sha256": digest_file(out.path),
    }
    # the marker is not mistaken for an evidence record
    assert latest_evidence(out.path.parent) == (out.path, out.record)


def test_done_at_never_takes_an_in_place_verification(project: Path) -> None:
    out = harness.verify(project, "X01")
    assert (out.record.status, out.record.git_dirty) == ("pass", False)
    assert out.record.git_head == git(project, "rev-parse", "HEAD")
    refused(project, "X01", "HEAD", "no verify evidence from a lane")


@pytest.mark.parametrize("hidden_by", ["assume-unchanged", "info-exclude"])
def test_done_at_is_not_fooled_by_a_tree_git_calls_clean(project: Path, hidden_by: str) -> None:
    """The commit fails its test; the work tree passes it, and git does not show the difference."""
    write(project, "src/other.py", "OK = False\n")
    needed = "src/other.py" if hidden_by == "assume-unchanged" else "src/local.py"
    write(
        project,
        "tests/test_value.py",
        "from pathlib import Path\n\n\ndef test_value():\n"
        f'    assert "True" in (Path(__file__).parents[1] / "{needed}").read_text()\n',
    )
    rev = commit(project, "the commit fails the test")
    assert lane_verify(project, "R01").record.status == "fail"
    if hidden_by == "assume-unchanged":
        git(project, "update-index", "--assume-unchanged", needed)
    else:
        write(project, ".git/info/exclude", needed + "\n")
    write(project, needed, "OK = True\n")
    out = harness.verify(project, "R01")
    assert (out.record.status, out.record.git_dirty, out.record.git_head) == ("pass", False, rev)
    refused(project, "R01", rev, "did not pass|do not pass")


@pytest.mark.parametrize("what", ["evidence", "marker-rev", "marker-task"])
def test_done_at_refuses_lane_evidence_that_was_changed(project: Path, what: str) -> None:
    out = lane_verify(project)
    marker = out.path.with_name(out.path.name + ".lane")
    if what == "evidence":
        out.path.write_text(out.path.read_text() + " ")
    else:
        data = json.loads(marker.read_text())
        data["rev" if what == "marker-rev" else "task"] = "0" * 40 if what == "marker-rev" else "R01"
        marker.write_text(json.dumps(data))
    refused(project, "X01", out.rev, "changed after the lane brought it back")


def test_a_newer_failing_run_in_place_at_the_revision_still_refuses(project: Path) -> None:
    rev = lane_verify(project).rev
    write(project, ".factory/data/flag", "broken")
    assert harness.verify(project, "X01").record.status == "fail"
    refused(project, "X01", rev, "did not pass")


def test_done_at_refuses_after_a_lane_failed_at_a_later_commit(project: Path) -> None:
    old = lane_verify(project).rev
    write(project, "docs/note.md", "a change that breaks X01\n")
    head = commit(project, "later")
    write(project, ".factory/data/flag", "broken")
    assert lane_verify(project).record.status == "fail"
    (project / ".factory/data/flag").unlink()
    refused(project, "X01", old, f"failed at {head[:12]}")
    # running the old commit again does not make the later failure go away
    assert lane_verify(project, rev=old).record.status == "pass"
    refused(project, "X01", old, f"failed at {head[:12]}")
    # a later pass of that commit (or of one after it) does
    assert lane_verify(project).record.status == "pass"
    harness.complete(project, "X01", at=old)


def test_a_failure_on_a_commit_that_does_not_descend_from_the_revision_does_not_refuse(
    project: Path,
) -> None:
    write(project, "docs/note.md", "before\n")
    before = git(project, "rev-parse", "HEAD")
    rev = commit(project, "the revision")
    assert lane_verify(project).record.status == "pass"
    write(project, ".factory/data/flag", "broken")
    assert lane_verify(project, rev=before).record.status == "fail"
    harness.complete(project, "X01", at=rev)


def shared_task(root: Path) -> None:
    write_task(
        root,
        "X01",
        depends_on=["D01"],
        allowed_paths=["src/mlops_factory/cli/main.py", "tests/test_value.py"],
    )
    commit(root, "X01 works in a shared file")


def test_lane_refuses_an_uncommitted_shared_file_of_the_task(project: Path) -> None:
    shared_task(project)
    write(project, "src/mlops_factory/cli/main.py", "# the work, not committed\n")
    with pytest.raises(harness.TaskError, match=r"cli/main\.py"):
        lane_verify(project)
    assert_no_lane(project)


def test_done_at_refuses_when_a_shared_file_of_the_task_changed(project: Path) -> None:
    shared_task(project)
    rev = lane_verify(project).rev
    write(project, "src/mlops_factory/cli/main.py", "# something else\n")
    refused(project, "X01", rev, "changed after.*cli/main.py")
    commit(project, "committed")
    refused(project, "X01", rev, "changed after.*cli/main.py")


def test_task_records_listed_by_a_task_do_not_block_done_at(project: Path) -> None:
    write_task(project, "X01", depends_on=["D01"], allowed_paths=["tasks/**", "src/pkg/**"])
    commit(project, "X01 lists tasks/**")
    rev = lane_verify(project).rev
    write(project, "tasks/evidence/D01.json", json.dumps({"task": "D01", "status": "pass", "n": 1}))
    harness.complete(project, "X01", at=rev)


def test_lane_checks_out_everything_even_with_a_sparse_work_tree(project: Path) -> None:
    git(project, "config", "core.sparseCheckout", "true")
    write(project, ".git/info/sparse-checkout", "/*\n!/docs/\n")
    seen: list[bool] = []
    lane_verify(
        project, runner=real_then(project, lambda lane: seen.append((lane / "docs/note.md").is_file()))
    )
    assert seen == [True]


# ----------------------------------------------------------------------------- the command line


@pytest.fixture
def factory(project: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Result]:
    """`factory ...` in the project, with the lanes' environment built as in these tests."""
    monkeypatch.chdir(project)
    monkeypatch.delenv("FACTORY_PROJECT_ROOT", raising=False)
    monkeypatch.setattr(lanes, "default_sync", lambda _root, lane: fake_sync(lane))
    return lambda *args: CliRunner().invoke(app, list(args))


@pytest.mark.parametrize("extra", [["--rev", "HEAD"], ["--keep"]])
def test_cli_rev_and_keep_need_lane(project: Path, factory: Callable[..., Result], extra: list[str]) -> None:
    res = factory("verify", "X01", *extra)
    assert res.exit_code == 64, res.output
    assert "need --lane" in res.output
    assert evidence_files(project) == []


def test_cli_verify_lane(project: Path, factory: Callable[..., Result]) -> None:
    res = factory("verify", "X01", "--lane")
    assert res.exit_code == 0, res.output
    assert "status=pass" in res.output and "lane: " in res.output
    assert len(evidence_files(project)) == 1
    assert_no_lane(project)


def test_cli_verify_lane_takes_rev_and_keep(project: Path, factory: Callable[..., Result]) -> None:
    first = git(project, "rev-parse", "HEAD")
    write(project, "docs/note.md", "two\n")
    commit(project)
    res = factory("verify", "X01", "--lane", "--rev", first, "--keep")
    assert res.exit_code == 0, res.output
    assert json.loads(evidence_files(project)[0].read_text())["git_head"] == first
    (kept,) = lanes.lanes_dir(project).iterdir()
    assert (kept / "docs/note.md").read_text() == "one\n"
    git(project, "worktree", "remove", "--force", str(kept))


def test_cli_verify_lane_reports_a_refusal(project: Path, factory: Callable[..., Result]) -> None:
    res = factory("verify", "X01", "--lane", "--rev", "no-such-rev")
    assert res.exit_code == 1
    assert "verify error" in res.output and "does not name a commit" in res.output


def test_cli_verify_without_lane_runs_in_place(project: Path, factory: Callable[..., Result]) -> None:
    res = factory("verify", "X01")
    assert res.exit_code == 0, res.output
    assert "lane: " not in res.output
    assert not evidence_files(project)[0].with_name(evidence_files(project)[0].name + ".lane").exists()


def test_cli_task_done_at(project: Path, factory: Callable[..., Result]) -> None:
    assert factory("verify", "X01", "--lane").exit_code == 0
    rev = git(project, "rev-parse", "HEAD")
    for bad in ("no-such-rev", ""):
        res = factory("task", "done", "X01", "--at", bad)
        assert res.exit_code == 1 and "refused" in res.output, res.output
    res = factory("task", "done", "X01", "--at", rev)
    assert res.exit_code == 0, res.output
    assert summary_of(project)["verified_at_rev"] == rev
    assert (project / "docs/dev/plan/status.md").read_text() != "generated\n"
