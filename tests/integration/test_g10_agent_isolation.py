"""G10-S1: an isolated dev loop imports only the changes inside the task's allowed paths (ADR-0080,
design 20 §3.5).

The agent (the scripted fake Claude) works in a throwaway copy of the sources under the OS boundary; the
controller applies its changes to the project only when every one is acceptable. A change outside the allowed
paths, to a protected path, of bytecode, or a link lands nowhere, and the loop stops for a person.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mlops_factory.agents import worktree
from mlops_factory.harness.tasks import load_task
from mlops_factory.loops.dev import run_loop
from mlops_factory.testing.kits import loops as tk


def _events(root: Path, loop_id: str | None, kind: str) -> list[dict[str, object]]:
    return [e for e in tk.events(root, loop_id) if e["kind"] == kind]


def _config(shim: str) -> object:
    return tk.config(shim, isolation="worktree", agent_state=(Path(shim).parent,))


# ------------------------------------------------------------------ the loop


def test_an_isolated_loop_runs_a_task_to_done(tmp_path: Path) -> None:
    root = tk.make_project(tmp_path, tk.task_spec())
    before = (root / "src/impl/core.py").exists()
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}, "cost": 0.02}])
    res = run_loop(root, "T01", _config(shim))  # type: ignore[arg-type]
    assert (res.state, res.reason) == ("done", None), res
    assert load_task(root, "T01").status == "done"
    assert (root / "src/impl/core.py").read_text() == tk.core() and not before
    # the call ran in the copy, not in the project
    call = tk.calls(shim)[0]
    settings = Path(call["flags"]["--settings"])
    assert root.resolve() not in settings.resolve().parents and settings.name == "loop-settings.json"
    trees = _events(root, res.loop_id, "isolated_tree")
    imports = _events(root, res.loop_id, "isolated_import")
    assert len(trees) == 1 and trees[0]["detail"]["network"] == "https"  # type: ignore[index]
    assert imports[0]["detail"]["paths"] == ["src/impl/core.py"]  # type: ignore[index]
    assert imports[0]["detail"]["refused"] == []  # type: ignore[index]
    # the throwaway tree is gone after a clean import
    assert not settings.parent.parent.exists()


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"docs/notes.md": "x\n"}, "outside_allowed"),
        ({"tasks/T01.yaml": "id: T01\n"}, "outside_allowed"),
        ({".agents/skills/x/SKILL.md": "x\n"}, "outside_allowed"),
        ({"src/impl/core.cpython-312.pyc": "x"}, "forbidden_file"),
        ({"src/impl/evil.pth": "import os\n"}, "forbidden_file"),
        ({"src/impl/.env": "TOKEN=x\n"}, "not_source"),
    ],
)
def test_a_change_outside_the_rules_lands_nowhere(tmp_path: Path, extra: dict[str, str], reason: str) -> None:
    root = tk.make_project(tmp_path, tk.task_spec())

    def sources() -> dict[str, bytes]:  # the task file's status is the loop's own record, not the agent's
        return {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file()
            and ".factory" not in p.parts
            and p.relative_to(root).as_posix() != "tasks/T01.yaml"
        }

    before = sources()
    task_before = load_task(root, "T01").model_dump(exclude={"status"})
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core(), **extra}, "cost": 0.02}])
    res = run_loop(root, "T01", _config(shim))  # type: ignore[arg-type]
    assert (res.state, res.reason) == ("waiting_human", "isolation_refused"), res
    # nothing was applied: not the allowed file either (all or nothing)
    assert sources() == before
    assert not (root / "src/impl/core.py").exists()
    assert load_task(root, "T01").model_dump(exclude={"status"}) == task_before
    imp = _events(root, res.loop_id, "isolated_import")[0]["detail"]
    assert imp["applied"] == 0  # type: ignore[index]
    assert any(r.endswith(f":{reason}") for r in imp["refused"]), imp  # type: ignore[index, union-attr]
    assert load_task(root, "T01").status != "done"


def test_bytecode_in_a_cache_directory_never_lands(tmp_path: Path) -> None:
    """A crafted `.pyc` under `__pycache__` is not a change the import sees: it stays in the tree."""
    root = tk.make_project(tmp_path, tk.task_spec())
    pyc = "src/impl/__pycache__/core.cpython-312.pyc"
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core(), pyc: "x"}, "cost": 0.02}])
    res = run_loop(root, "T01", _config(shim))  # type: ignore[arg-type]
    assert res.state == "done" and (root / "src/impl/core.py").exists()
    assert not (root / pyc).exists() or (root / pyc).read_bytes() != b"x"


def test_the_default_loop_is_not_isolated(tmp_path: Path) -> None:
    """Claude Code's loop stays as it was unless isolation is asked for (ADR-0080 decision 6)."""
    root = tk.make_project(tmp_path, tk.task_spec())
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}, "cost": 0.02}])
    res = run_loop(root, "T01", tk.config(shim))
    assert res.state == "done"
    assert tk.calls(shim)[0]["flags"]["--settings"] == str(root / ".claude" / "loop-settings.json")
    assert _events(root, res.loop_id, "isolated_tree") == []


# ------------------------------------------------------------------ the import itself


def _tree(tmp_path: Path) -> tuple[Path, worktree.Worktree]:
    root = tk.make_project(tmp_path, tk.task_spec())
    return root, worktree.create(root, tmp_path / "wt")


def test_the_copy_holds_sources_only(tmp_path: Path) -> None:
    root, wt = _tree(tmp_path)
    (root / ".factory" / "operator").mkdir(parents=True)
    (root / ".factory" / "operator" / "token").write_text("secret")
    (root / ".env").write_text("KEY=x\n")
    wt2 = worktree.create(root, tmp_path / "wt2")
    assert not (wt2.path / ".factory").exists() and not (wt2.path / ".env").exists()
    assert (wt.path / "tasks" / "T01.yaml").is_file() and "tasks/T01.yaml" in wt.baseline
    with pytest.raises(ValueError, match="outside the project"):
        worktree.create(root, root / "inside")


def test_a_protected_path_is_refused_even_if_allowed(tmp_path: Path) -> None:
    root, wt = _tree(tmp_path)
    for rel in (".claude/settings.json", "tasks/T01.yaml", "CLAUDE.md", "AGENTS.md", ".codex/hooks.json"):
        p = wt.path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("weakened\n")
    res = worktree.import_changes(root, wt, ["**"])
    assert not res.ok and res.applied == []
    assert {why for _, why in res.refused} == {"protected"}
    assert (root / ".claude/settings.json").read_text() != "weakened\n"


def test_a_link_or_a_deleted_protected_file_is_refused(tmp_path: Path) -> None:
    root, wt = _tree(tmp_path)
    (wt.path / "src/impl").mkdir(parents=True, exist_ok=True)
    (wt.path / "src/impl/link.py").symlink_to("/etc/hosts")
    res = worktree.import_changes(root, wt, ["src/impl/**"])
    assert res.refused == [("src/impl/link.py", "symlink")]
    os.unlink(wt.path / "src/impl/link.py")
    (wt.path / "tasks/T01.yaml").unlink()
    res = worktree.import_changes(root, wt, ["**"])
    assert res.refused == [("tasks/T01.yaml", "protected")] and (root / "tasks/T01.yaml").is_file()


def test_accepted_changes_add_modify_and_delete(tmp_path: Path) -> None:
    root, wt = _tree(tmp_path)
    (root / "src/impl/old.py").write_text("old\n")
    wt = worktree.create(root, tmp_path / "wt3")
    (wt.path / "src/impl/core.py").write_text("new\n")
    (wt.path / "src/impl/old.py").unlink()
    (wt.path / "tests/test_t.py").write_text("changed\n")
    res = worktree.import_changes(root, wt, ["src/impl/**", "tests/test_t.py"])
    assert res.ok and sorted((c.path, c.kind) for c in res.applied) == [
        ("src/impl/core.py", "added"),
        ("src/impl/old.py", "deleted"),
        ("tests/test_t.py", "modified"),
    ]
    assert (root / "src/impl/core.py").read_text() == "new\n" and not (root / "src/impl/old.py").exists()
    # caches the agent's tools leave are not changes
    (wt.path / ".pytest_cache").mkdir()
    (wt.path / ".pytest_cache" / "x").write_text("x")
    assert all(c.path != ".pytest_cache/x" for c in worktree.changes(wt))
    assert json.loads(json.dumps([c.path for c in worktree.changes(wt)])) is not None


# ------------------------------------------------------------------ G10 review regressions


def test_nothing_is_imported_while_a_process_of_the_call_survives(tmp_path: Path) -> None:
    """A leftover process could swap a checked file for a link after the check: the import waits for none."""
    root = tk.make_project(tmp_path, tk.task_spec())
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}, "daemon": 30, "cost": 0.02}])
    res = run_loop(root, "T01", _config(shim))  # type: ignore[arg-type]
    assert (res.state, res.reason) == ("waiting_human", "stray_processes"), res
    assert not (root / "src/impl/core.py").exists()
    assert _events(root, res.loop_id, "isolated_import") == []


def test_a_case_only_rename_is_a_collision_not_a_deletion(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    (root / "src/impl/a.py").write_text("keep\n")
    wt = worktree.create(root, tmp_path / "wt-case")
    (wt.path / "src/impl/a.py").rename(wt.path / "src/impl/A.py")
    res = worktree.import_changes(root, wt, ["src/impl/**"])
    assert not res.ok and any(w == "path_collision" for _, w in res.refused), res.refused
    assert (root / "src/impl/a.py").read_text() == "keep\n"


def test_a_directory_in_the_way_refuses_everything_before_anything_is_written(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    (root / "src/impl/pkg").mkdir(parents=True)
    (root / "src/impl/pkg/x.py").write_text("x\n")
    wt = worktree.create(root, tmp_path / "wt-dir")
    (wt.path / "src/impl/aaa.py").write_text("first\n")  # sorts before the conflict
    os.unlink(wt.path / "src/impl/pkg/x.py")
    (wt.path / "src/impl/pkg").rmdir()
    (wt.path / "src/impl/pkg").write_text("now a file\n")
    res = worktree.import_changes(root, wt, ["src/impl/**"])
    assert not res.ok and ("src/impl/pkg", "path_conflict") in res.refused
    assert not (root / "src/impl/aaa.py").exists()  # all or nothing
    assert not list((root / "src/impl").glob(".*factory-import*"))


def test_the_bytes_checked_are_the_bytes_written_and_modes_are_kept(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    (root / "src/impl/run.sh").write_text("#!/bin/sh\n")
    os.chmod(root / "src/impl/run.sh", 0o755)
    wt = worktree.create(root, tmp_path / "wt-mode")
    (wt.path / "src/impl/run.sh").write_text("#!/bin/sh\necho 2\n")
    os.chmod(wt.path / "src/impl/run.sh", 0o4755)  # setuid never lands
    res = worktree.import_changes(root, wt, ["src/impl/**"])
    assert res.ok
    assert (root / "src/impl/run.sh").read_text() == "#!/bin/sh\necho 2\n"
    assert (root / "src/impl/run.sh").stat().st_mode & 0o7777 == 0o755


def test_a_file_swapped_for_a_link_is_never_followed(tmp_path: Path) -> None:
    root, _ = _tree(tmp_path)
    (root / ".factory/operator").mkdir(parents=True)
    (root / ".factory/operator/token").write_text("OPERATOR-SECRET")
    wt = worktree.create(root, tmp_path / "wt-link")
    (wt.path / "src/impl").mkdir(parents=True, exist_ok=True)
    (wt.path / "src/impl/x.py").symlink_to(root / ".factory/operator/token")
    res = worktree.import_changes(root, wt, ["src/impl/**"])
    assert not res.ok and not (root / "src/impl/x.py").exists()
    assert "OPERATOR-SECRET" not in "".join(
        p.read_text() for p in (root / "src").rglob("*.py") if p.is_file()
    )


def test_the_loop_leaves_no_tree_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tempfile

    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))  # this test's trees only (workers run in parallel)
    root = tk.make_project(tmp_path, tk.task_spec())
    shim = tk.fake_claude(tmp_path, [{"exit": "error", "cost": 0.02}])
    res = run_loop(root, "T01", _config(shim))  # type: ignore[arg-type]
    assert len(_events(root, res.loop_id, "isolated_tree")) >= 1
    assert list(temp.glob("factory-agent-*")) == []
