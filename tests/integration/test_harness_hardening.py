"""H08: harness hardening (ADR-0060). Temporary git repositories only; the real repository's `.git` is
never touched and no real Claude CLI runs (the scripted fake stands in for one).

The oracles are independent of the code under test: plain git (as the snapshot ran it before H08,
with an isolated HOME) shows that each planted trap is armed; sentinel files written by the trap
scripts show whether anything ran; digests are recomputed here with hashlib; dirtiness comes from
`git status`; the project's files from `os.walk`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from mlops_factory.approval.tokens import register_actor
from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import Role
from mlops_factory.harness.tasks import child_env, load_task
from mlops_factory.loops import checks, protected
from mlops_factory.loops.checks import DEFAULT_FAST_CHECKS, FastCheck
from mlops_factory.loops.dev import human_resume, run_loop
from mlops_factory.loops.factory import controller, workspace
from mlops_factory.loops.factory.cli import factory_loop_app
from mlops_factory.loops.factory.controller import FactoryLoop, Refused
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.loops.store import LoopError
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import SCHEMA_VERSION, SnapshotRefused, take_snapshot
from mlops_factory.testing.kits import loops as tk

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "fixtures" / "factory_tasks"
ARMS = ["single_shot@h04-default", "dev_loop@h04-default"]
GIT = shutil.which("git") or "git"
IDENTITY = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
}


# ------------------------------------------------------------------------------------------ helpers


NO_HOME = Path("/nonexistent-h08-home")


@pytest.fixture(autouse=True)
def _outside_agent_sessions() -> Iterator[None]:
    """A person's decisions refuse inside an agent session (G05); the tests may run in one."""
    with pytest.MonkeyPatch.context() as outside:  # its own: a test's `monkeypatch.undo()` keeps it
        for var, _ in ENV_REFUSALS:
            outside.delenv(var, raising=False)
        yield


def _plain_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """The pre-H08 snapshot's git environment (the caller's, no overrides), without the user's or the
    system's git configuration (a HOME that does not exist)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        HOME=str(NO_HOME), XDG_CONFIG_HOME=str(NO_HOME / ".config"), GIT_CONFIG_NOSYSTEM="1", **IDENTITY
    )
    env.update(extra or {})
    return env


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [GIT, "-C", str(root), *args],
        env=env or _plain_env(),
        capture_output=True,
        timeout=60,
        check=False,
    )


def _repo(root: Path, files: dict[str, str] | None = None) -> Path:
    """A repository (no hooks) with one commit of `files`."""
    root.mkdir(parents=True, exist_ok=True)
    assert _git(root, "init", "-q", "--template=", ".").returncode == 0
    for rel, text in ({"a.txt": "a\n", "src/m.py": "x = 1\n"} if files is None else files).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    assert _git(root, "add", "-A").returncode == 0
    assert _git(root, "commit", "-q", "--no-verify", "-m", "start").returncode == 0
    return root


def _trap(where: Path, name: str, *, passthrough: bool = False) -> tuple[Path, Path]:
    """A script that appends to a sentinel file when run (a filter also passes its input through)."""
    sentinel = where / f"{name}.ran"
    script = where / f"{name}.sh"
    tail = "exec cat\n" if passthrough else "exit 1\n"
    script.write_text(f'#!/bin/sh\necho "$0" >> "{sentinel}"\n{tail}')
    script.chmod(0o755)
    return script, sentinel


def _touch(path: Path) -> None:
    """Change a tracked file's stat data so the next `git status` refreshes (and writes) the index."""
    st = path.stat()
    os.utime(path, (st.st_atime + 5, st.st_mtime + 5))


def _append_config(gitdir: Path, text: str) -> None:
    with (gitdir / "config").open("a") as fh:
        fh.write(text)


PRE_H08_LISTING = ("ls-files", "-z", "--cached", "--others", "--exclude-standard")
PRE_H08_STATUS = ("status", "--porcelain", "-z", "--", ".")


# --------------------------------------------------------------------------- H08-S1


def _case_fsmonitor(tmp: Path) -> tuple[Path, Path, tuple[str, ...], dict[str, str] | None]:
    root = _repo(tmp / "r")
    hook, sentinel = _trap(tmp, "fsmonitor")
    _append_config(root / ".git", f'[core]\n\tfsmonitor = "{hook}"\n')
    return root, sentinel, PRE_H08_LISTING, None


def _case_hookspath(tmp: Path) -> tuple[Path, Path, tuple[str, ...], dict[str, str] | None]:
    root = _repo(tmp / "r")
    hook, sentinel = _trap(tmp, "index-hook")
    hooks = tmp / "hooks"
    hooks.mkdir()
    shutil.copy2(hook, hooks / "post-index-change")
    _append_config(root / ".git", f'[core]\n\thooksPath = "{hooks}"\n')
    _touch(root / "a.txt")
    return root, sentinel, PRE_H08_STATUS, None


def _case_filter(tmp: Path) -> tuple[Path, Path, tuple[str, ...], dict[str, str] | None]:
    # the attribute is committed while the driver is undefined (pass-through); then the config names it
    root = _repo(tmp / "r", {".gitattributes": "*.txt filter=trap\n", "a.txt": "a\n"})
    script, sentinel = _trap(tmp, "filter", passthrough=True)
    _append_config(root / ".git", f'[filter "Trap"]\n\tclean = "{script}"\n')
    _append_config(root / ".git", '[filter "trap"]\n' + f'\tclean = "{script}"\n')
    (root / "a.txt").write_text("b\n")  # same size: git must read (and clean) the content to compare
    return root, sentinel, PRE_H08_STATUS, None


def _case_include(tmp: Path) -> tuple[Path, Path, tuple[str, ...], dict[str, str] | None]:
    root = _repo(tmp / "r")
    hook, sentinel = _trap(tmp, "included")
    extra = tmp / "extra.cfg"
    extra.write_text(f'[core]\n\tfsmonitor = "{hook}"\n')
    _append_config(root / ".git", f'[include]\n\tpath = "{extra}"\n')
    return root, sentinel, PRE_H08_LISTING, None


def _case_includeif(tmp: Path) -> tuple[Path, Path, tuple[str, ...], dict[str, str] | None]:
    root = _repo(tmp / "r")
    hook, sentinel = _trap(tmp, "included-if")
    extra = tmp / "extra.cfg"
    extra.write_text(f'[core]\n\tfsmonitor = "{hook}"\n')
    _append_config(root / ".git", f'[includeIf "gitdir:{root.resolve()}/"]\n\tpath = "{extra}"\n')
    return root, sentinel, PRE_H08_LISTING, None


def _case_gitfile(tmp: Path) -> tuple[Path, Path, tuple[str, ...], dict[str, str] | None]:
    # `.git` is a `gitdir:` file naming a git directory elsewhere, whose config names the hook
    elsewhere = _repo(tmp / "elsewhere")
    root = tmp / "r"
    root.mkdir()
    for rel in ("a.txt", "src/m.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(elsewhere / rel, root / rel)
    (root / ".git").write_text(f"gitdir: {elsewhere / '.git'}\n")
    hook, sentinel = _trap(tmp, "gitfile")
    _append_config(elsewhere / ".git", f'[core]\n\tfsmonitor = "{hook}"\n')
    return root, sentinel, PRE_H08_LISTING, None


def _case_gitlink(tmp: Path) -> tuple[Path, Path, tuple[str, ...], dict[str, str] | None]:
    # `.git` is a symbolic link to another repository's git directory
    elsewhere = _repo(tmp / "elsewhere")
    root = tmp / "r"
    root.mkdir()
    (root / "a.txt").write_text("a\n")
    (root / ".git").symlink_to(elsewhere / ".git")
    hook, sentinel = _trap(tmp, "gitlink")
    _append_config(elsewhere / ".git", f'[core]\n\tfsmonitor = "{hook}"\n')
    return root, sentinel, PRE_H08_LISTING, None


UNSAFE_CASES = {
    "fsmonitor": (_case_fsmonitor, ["core.fsmonitor"]),
    "hookspath": (_case_hookspath, ["core.hookspath"]),
    "filter": (_case_filter, ["filter.*.clean"]),
    "include": (_case_include, ["core.fsmonitor", "include.path"]),
    "includeif": (_case_includeif, ["core.fsmonitor", "includeif.*.path"]),
    "gitfile": (_case_gitfile, ["core.fsmonitor"]),
    "gitlink": (_case_gitlink, ["core.fsmonitor"]),
}


def _safe_but_armed(
    tmp: Path, case: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, dict[str, str]]:
    """Work trees whose own config is clean, with a trap the caller's environment or the default hooks
    directory would spring: (root, sentinel, plain-git env that springs it)."""
    root = _repo(tmp / "r")
    if case == "default-hooks-dir":  # no config key: the hook sits where git looks by default
        hook, sentinel = _trap(tmp, "default-hook")
        (root / ".git" / "hooks").mkdir()
        shutil.copy2(hook, root / ".git" / "hooks" / "post-index-change")
        _touch(root / "a.txt")
        return root, sentinel, _plain_env()
    hook, sentinel = _trap(tmp, case)
    if case == "user-config":  # the user's global config names the hook
        home = tmp / "user-home"
        home.mkdir()
        (home / ".gitconfig").write_text(f'[core]\n\tfsmonitor = "{hook}"\n')
        extra = {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}
    else:  # caller-env: GIT_* variables of the calling process redirect git and inject config
        other = _repo(tmp / "other", {"other.txt": "o\n"})
        extra = {
            "GIT_DIR": str(other / ".git"),
            "GIT_WORK_TREE": str(other),
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "core.fsmonitor",
            "GIT_CONFIG_VALUE_0": str(hook),
        }
    for k, v in extra.items():
        monkeypatch.setenv(k, v)
    return root, sentinel, _plain_env(extra)


@pytest.mark.parametrize(
    "case", [*UNSAFE_CASES, "default-hooks-dir", "user-config", "caller-env"], ids=lambda c: c
)
def test_snapshot_never_runs_repository_configured_commands(
    tmp_path: Path, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if case in UNSAFE_CASES:
        build, reasons = UNSAFE_CASES[case]
        root, sentinel, oracle_args, _ = build(tmp_path)
        # the trap is armed: the git call the pre-H08 snapshot made runs the configured command
        _git(root, *oracle_args)
        assert sentinel.exists(), f"{case}: plain git did not run the trap (the test would prove nothing)"
        sentinel.unlink()
        _touch(root / "a.txt")
        with pytest.raises(SnapshotRefused) as refused:
            take_snapshot(root)
        # refused with the reason (key shapes only: no value, no subsection name such as "Trap")
        assert list(refused.value.reasons) == reasons
        assert "Trap" not in str(refused.value) and str(tmp_path) not in str(refused.value)
        assert not sentinel.exists(), f"{case}: the snapshot ran the configured command"
        return
    root, sentinel, env = _safe_but_armed(tmp_path, case, monkeypatch)
    args = PRE_H08_STATUS if case == "default-hooks-dir" else PRE_H08_LISTING
    subprocess.run([GIT, "-C", str(root), *args], env=env, capture_output=True, timeout=60, check=False)
    assert sentinel.exists(), f"{case}: plain git did not run the trap"
    sentinel.unlink()
    _touch(root / "a.txt")
    snap = take_snapshot(root)  # inspected (the work tree's own config is clean) without running it
    assert not sentinel.exists(), f"{case}: the snapshot ran a command"
    assert sorted(f["path"] for f in snap.files) == ["a.txt", "src/m.py"]  # this work tree, not another
    head = subprocess.run([GIT, "-C", str(root), "rev-parse", "HEAD"], env=_plain_env(), capture_output=True)
    assert snap.git_head == head.stdout.decode().strip() and snap.git_dirty is False
    assert not sentinel.exists()


def _blob(rel: str, data: bytes, mode: str = "644") -> dict[str, Any]:
    return {"path": rel, "sha256": "sha256:" + hashlib.sha256(data).hexdigest(), "mode": mode}


def test_ordinary_repositories_keep_their_snapshot_digest(tmp_path: Path) -> None:
    """ADR-0001's digest of an ordinary repository is what it was: the same files (tracked plus
    untracked, not ignored), excluded with the same reasons, the same digest; dirtiness agrees with
    `git status` in each state."""
    files = {
        "pyproject.toml": b"[project]\nname = 'x'\n",
        "src/a.py": b"a = 1\n",
        "run.sh": b"#!/bin/sh\necho hi\n",
        ".gitignore": b"build/\n*.log\n",
        ".env": b"TOKEN=abc\n",
        "data/raw.csv": b"a,b\n1,2\n",
        "fixtures/small.csv": b"a\n1\n",
    }
    root = tmp_path / "r"
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    (root / "run.sh").chmod(0o755)
    (root / "link").symlink_to("src/a.py")
    _repo(root, {})
    (root / "src/new.py").write_bytes(b"n = 2\n")  # untracked, not ignored
    (root / "build").mkdir()
    (root / "build/out.bin").write_bytes(b"z")
    (root / "x.log").write_bytes(b"log")
    (root / "src/__pycache__").mkdir()
    (root / "src/__pycache__/a.cpython-312.pyc").write_bytes(b"pyc")
    vendor = root / "vendor"
    vendor.mkdir()
    _git(vendor, "init", "-q")

    snap = take_snapshot(root)

    expected = sorted(
        [
            _blob("pyproject.toml", files["pyproject.toml"]),
            _blob("src/a.py", files["src/a.py"]),
            _blob("run.sh", files["run.sh"], "755"),
            _blob(".gitignore", files[".gitignore"]),
            _blob("fixtures/small.csv", files["fixtures/small.csv"]),
            _blob("src/new.py", b"n = 2\n"),
            {
                "path": "link",
                "sha256": "sha256:" + hashlib.sha256(b"src/a.py").hexdigest(),
                "mode": "120000",
                "symlink_target": "src/a.py",
            },
        ],
        key=lambda f: f["path"],
    )
    assert snap.files == expected
    assert snap.digest == digest_json({"schema_version": SCHEMA_VERSION, "files": expected})
    assert {e["path"]: e["reason"] for e in snap.excluded} == {
        ".env": "secret",
        "data/raw.csv": "data",
        "src/__pycache__/a.cpython-312.pyc": "cache",
        "vendor/": "nested-repo",
        "build/": "git-ignored",
        "x.log": "git-ignored",
    }
    # the listing is the one the pre-H08 snapshot made with plain git
    plain = _git(root, *PRE_H08_LISTING).stdout.decode().split("\0")
    assert {p for p in plain if p} == {f["path"] for f in snap.files} | {
        e["path"] for e in snap.excluded if e["reason"] != "git-ignored"
    }

    def status() -> bool:
        return bool(_git(root, *PRE_H08_STATUS).stdout)

    assert snap.git_dirty is True and status() is True  # the untracked files
    shutil.rmtree(vendor)
    states = [
        (
            "committed",
            lambda: (_git(root, "add", "-A"), _git(root, "commit", "-q", "--no-verify", "-m", "2")),
        ),
        ("modified", lambda: (root / "src/a.py").write_bytes(b"a = 9\n")),
        ("restored", lambda: (root / "src/a.py").write_bytes(b"a = 1\n")),
        ("mode", lambda: (root / "run.sh").chmod(0o644)),
        ("mode back", lambda: (root / "run.sh").chmod(0o755)),
        ("staged", lambda: ((root / "src/a.py").write_bytes(b"a = 3\n"), _git(root, "add", "src/a.py"))),
        ("unstaged back", lambda: (root / "src/a.py").write_bytes(b"a = 1\n")),
        ("reset", lambda: _git(root, "reset", "-q")),
        ("deleted", lambda: (root / "src/new.py").unlink()),
    ]
    seen = []
    for name, change in states:
        change()
        got = take_snapshot(root).git_dirty
        assert got == status(), name
        seen.append(got)
    assert seen == [False, True, False, True, False, True, True, False, True]


# --------------------------------------------------------------------------- H08-S2

GIT_CHANGES = {
    "config": (lambda hook: {"append": {".git/config": f'[core]\n\tfsmonitor = "{hook}"\n'}}, ".git/config"),
    "hooks": (
        lambda hook: {"write": {".git/hooks/post-index-change": f'#!/bin/sh\n"{hook}"\n'}},
        ".git/hooks/post-index-change",
    ),
    "info": (lambda hook: {"write": {".git/info/exclude": "src/\n"}}, ".git/info/exclude"),
}


@pytest.mark.parametrize("change", sorted(GIT_CHANGES))
def test_git_control_files_are_protected_during_a_loop(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the loop settings every loop hands Claude deny writes to .git, in the sandbox and to the edit tools
    settings = json.loads((REPO / ".claude" / "loop-settings.json").read_text())
    assert settings["sandbox"]["enabled"] is True and settings["sandbox"]["allowUnsandboxedCommands"] is False
    assert "./.git" in settings["sandbox"]["filesystem"]["denyWrite"]
    assert "Edit(./.git/**)" in settings["permissions"]["deny"]

    root = tk.make_git_project(tmp_path)
    hook, sentinel = _trap(tmp_path, "planted")
    write, key = GIT_CHANGES[change]
    step = write(hook)
    step["write"] = {"src/impl/core.py": tk.core(), **step.get("write", {})}
    shim = tk.fake_claude(tmp_path, [step])
    before = (root / ".git" / "config").read_bytes()

    res = run_loop(root, "T01", tk.config(shim))

    # the change made during the Claude call stops the loop before any check (and before any git)
    assert (res.state, res.reason) == ("waiting_human", "protected_changed"), res
    assert res.detail["groups"] == {"git": [key]}
    kinds = [e["kind"] for e in tk.events(root, res.loop_id)]
    assert "checks" not in kinds and "evidence" not in kinds
    assert load_task(root, "T01").status != "done"
    (call,) = tk.calls(shim)
    given = json.loads(Path(call["flags"]["--settings"]).read_text())  # what this Claude call was given
    assert "./.git" in given["sandbox"]["filesystem"]["denyWrite"]
    assert "Edit(./.git/**)" in given["permissions"]["deny"]
    assert not sentinel.exists()
    # a human cannot continue on top of the change; once restored, the loop finishes without calling again
    alice = register_actor(FactoryPaths(root), "alice", Role.reviewer)
    with pytest.raises(LoopError, match="protected files differ"):
        human_resume(root, "T01", token=alice, reason="looked at it")
    if change == "config":
        (root / ".git" / "config").write_bytes(before)
    else:
        (root / key).unlink()
    human_resume(root, "T01", token=alice, reason="restored the git control file")
    done = run_loop(root, "T01", tk.config(shim))
    assert (done.state, done.loop_id, len(tk.calls(shim))) == ("done", res.loop_id, 1)
    assert not sentinel.exists()


def test_git_control_pins_follow_pointers_and_links(tmp_path: Path) -> None:
    """The `git` group of a linked work tree (`.git` file), a `.git` link and a submodule repository."""
    main = _repo(tmp_path / "main")
    assert _git(main, "worktree", "add", "-q", str(tmp_path / "wt")).returncode == 0
    wt = tmp_path / "wt"
    pinned = protected.git_control(wt)
    assert pinned[".git"] == "sha256:" + hashlib.sha256((wt / ".git").read_bytes()).hexdigest()
    assert ".git/@common/config" in pinned and ".git/commondir" in pinned
    _append_config(main / ".git", "[core]\n\tfsmonitor = /x\n")  # the common config of both work trees
    assert protected.changed({"git": pinned}, {"git": protected.git_control(wt)}) == {
        "git": [".git/@common/config"]
    }
    link = tmp_path / "link"
    link.mkdir()
    (link / ".git").symlink_to(main / ".git")
    linked = protected.git_control(link)
    assert linked[".git"] == f"symlink:{main / '.git'}" and ".git/config" in linked
    module = main / ".git" / "modules" / "lib"
    (module / "hooks").mkdir(parents=True)
    (module / "HEAD").write_text("ref: refs/heads/main\n")
    (module / "config").write_text("[core]\n")
    (module / "hooks" / "pre-commit").write_text("#!/bin/sh\n")
    (main / ".git" / "objects" / "info").mkdir(parents=True, exist_ok=True)
    (main / ".git" / "objects" / "info" / "alternates").write_text("/elsewhere/objects\n")
    got = protected.git_control(main)
    assert {
        ".git/modules/lib/config",
        ".git/modules/lib/hooks/pre-commit",
        ".git/objects/info/alternates",
    } <= set(got)
    assert not any(k.startswith((".git/refs", ".git/logs", ".git/index")) for k in got)
    # a task may not claim .git: the protected patterns overlap it
    assert protected.protected_overlap(main, [".git/hooks/**"])


# --------------------------------------------------------------------------- H08-S3


def _bytecode(root: Path) -> list[str]:
    out = []
    for dirpath, _dirs, names in os.walk(root):
        for n in names:
            rel = Path(dirpath, n).relative_to(root).as_posix()
            if "__pycache__" in rel.split("/") or n.endswith((".pyc", ".pyo")):
                out.append(rel)
    return out


def test_fast_checks_write_no_bytecode_and_a_second_attempt_completes(tmp_path: Path) -> None:
    suite = FastCheck("suite", "pytest", ("tests/test_t.py",))
    # without the fix pytest writes bytecode here (the oracle that the check below is not vacuous)
    probe = tk.make_project(tmp_path / "probe")
    (probe / "src/impl/core.py").write_text(tk.core(wrong="a"))
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-m", checks.OFFLINE_MARKERS, "tests/test_t.py"],
        cwd=probe,
        env=child_env(),
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert any(p.startswith("tests/__pycache__/") for p in _bytecode(probe))
    # the pytest fast check: fails on the wrong code and leaves no bytecode
    direct = tk.make_project(tmp_path / "direct")
    (direct / "src/impl/core.py").write_text(tk.core(wrong="a"))
    result = suite.run(direct, ["src/impl/core.py"], 120)
    assert (result.failed, result.items) == (True, ["suite:exit 1"])
    assert _bytecode(direct) == [] and protected.forbidden_files(direct) == {}

    # in a loop: the first attempt fails the pytest fast check, the second completes (not refused)
    root = tk.make_project(tmp_path)
    shim = tk.fake_claude(
        tmp_path,
        [{"write": {"src/impl/core.py": tk.core(wrong="a")}}, {"write": {"src/impl/core.py": tk.core()}}],
    )
    res = run_loop(root, "T01", tk.config(shim, fast_checks=(*DEFAULT_FAST_CHECKS, suite)))
    assert (res.state, res.reason, res.attempts) == ("done", None, 2), res
    failures = [e["detail"]["failure"] for e in tk.events(root, res.loop_id) if e.get("to_state") == "fixing"]
    assert [(f["kind"], f["items"]) for f in failures] == [("fast", ["suite:exit 1"])]
    fast = [
        e["detail"]
        for e in tk.events(root, res.loop_id)
        if e["kind"] == "checks" and e["detail"]["step"] == "fast_checks"
    ]
    assert [[r["exit_code"] for r in f["results"] if r["name"] == "suite"] for f in fast] == [[1], [0]]
    assert load_task(root, "T01").status == "done"


# --------------------------------------------------------------------------- H08-S4


def test_nested_project_in_an_ignored_directory_is_walked(tmp_path: Path) -> None:
    outer = _repo(tmp_path / "checkout", {".gitignore": "/ignored/\n", "README.md": "outer\n"})
    root = tk.make_project(outer / "ignored")  # checkout/ignored/proj, inside a directory it ignores
    # the oracle: git answers for the outer checkout and lists nothing (the pre-H08 snapshot was empty)
    assert _git(root, *PRE_H08_LISTING).stdout == b""
    (root / "linked").symlink_to("src")  # a link to a directory is part of the snapshot, not dropped

    snap = take_snapshot(root)

    walked = set()
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (".git", ".venv", ".factory")]
        walked |= {Path(dirpath, n).relative_to(root).as_posix() for n in names}
    listed = {f["path"] for f in snap.files} | {e["path"] for e in snap.excluded}
    assert listed == walked | {"linked"} and len(snap.files) > 10
    assert {"pyproject.toml", "tests/test_t.py", "tasks/T01.yaml"} <= {f["path"] for f in snap.files}
    assert not any(p.startswith(("README", "../")) for p in listed)  # nothing of the outer checkout
    link = next(f for f in snap.files if f["path"] == "linked")
    assert (link["mode"], link["symlink_target"]) == ("120000", "src")
    assert (snap.git_head, snap.git_dirty) == (None, None)
    # a project in a directory the checkout does not ignore is walked too (git answers for the outer one)
    plain = tk.make_project(outer / "kept")
    assert {"pyproject.toml", "tests/test_t.py"} <= {f["path"] for f in take_snapshot(plain).files}
    assert "README.md" not in {f["path"] for f in take_snapshot(plain).files}

    # the loop's diff check sees what Claude changed (with an empty snapshot it saw nothing)
    (root / "linked").unlink()
    shim = tk.fake_claude(
        tmp_path,
        [
            {"write": {"src/impl/core.py": tk.core(), "docs/notes.md": "outside the allowed paths\n"}},
            {"delete": ["docs/notes.md"]},
        ],
    )
    res = run_loop(root, "T01", tk.config(shim))
    assert (res.state, res.attempts) == ("done", 2), res
    failures = [e["detail"]["failure"] for e in tk.events(root, res.loop_id) if e.get("to_state") == "fixing"]
    assert [(f["kind"], f["items"]) for f in failures] == [
        ("diff", ["changed outside the allowed paths:docs/notes.md"])
    ]
    created = next(e for e in tk.events(root, res.loop_id) if e["kind"] == "created")
    assert created["detail"]["snapshot_digest"] != digest_json(
        {"schema_version": SCHEMA_VERSION, "files": []}
    )


# --------------------------------------------------------------------------- H08-S5


def _main(tmp_path: Path) -> Path:
    main = tmp_path / "main"
    main.mkdir()
    (main / "pyproject.toml").write_text(
        '[project]\nname = "m"\nversion = "0"\n\n[tool.mlops-factory]\nroot = true\n'
    )
    return main


def _cli_shim(tmp_path: Path) -> tuple[Path, Path]:
    """Stands in for a real CLI: `--version` from a file, every call played by the scripted fake."""
    doc = yaml.safe_load((TASKS / "tasks" / "add-correct.yaml").read_text())
    inner = tk.fake_claude(tmp_path / "cli", [doc["claude"][0]])
    version = tmp_path / "cli-version"
    version.write_text("2.0.0 (Claude Code)\n")
    shim = tmp_path / "claude"
    shim.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then cat "{version}"; exit 0; fi\nexec "{inner}" "$@"\n'
    )
    shim.chmod(0o755)
    return shim, Path(inner).parent / "calls.jsonl"


def _weak_settings(tmp_path: Path) -> Path:
    settings = json.loads((REPO / ".claude" / "loop-settings.json").read_text())
    settings["sandbox"]["filesystem"]["denyWrite"] = [
        p for p in settings["sandbox"]["filesystem"]["denyWrite"] if p != "./.git"
    ]
    weak = tmp_path / "weak-loop-settings.json"
    weak.write_text(json.dumps(settings))
    return weak


def test_factory_loop_admits_a_real_cli_only_with_the_hardened_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory import snapshot

    main = _main(tmp_path)
    shim, calls = _cli_shim(tmp_path)
    real_sources = workspace.layer_sources
    weak = _weak_settings(tmp_path)
    missing = {
        "loop_settings_allow_git_writes": lambda: monkeypatch.setattr(
            workspace, "layer_sources", lambda: {**real_sources(), ".claude/loop-settings.json": weak}
        ),
        "snapshot_git_unhardened": lambda: monkeypatch.setattr(snapshot, "GIT_CONFIG_OVERRIDES", ()),
        "snapshot_accepts_unsafe_git_config": lambda: monkeypatch.setattr(snapshot, "UNSAFE_CONFIG", ()),
        "dev_loop_does_not_pin_git_control_files": lambda: monkeypatch.setattr(
            protected, "git_control", lambda root: {}
        ),
        "pytest_fast_check_writes_bytecode": lambda: monkeypatch.setattr(
            checks, "check_env", lambda kind: child_env()
        ),
    }
    assert sorted(missing) == sorted(controller.HARDENING)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(main))
    for what, remove in missing.items():
        remove()
        with pytest.raises(Refused) as blocked:
            FactoryLoop(main, claude=str(shim))
        assert blocked.value.codes == [f"real_cli_blocked:{what}"], what
        res = CliRunner().invoke(
            factory_loop_app,
            ["compare", "--arm", ARMS[0], "--arm", ARMS[1], "--claude", str(shim), "--model", "m"],
        )
        assert res.exit_code == 64 and json.loads(res.stdout)["codes"] == [f"real_cli_blocked:{what}"]
        assert not (main / ".factory").exists() and not calls.exists()  # nothing written, nothing called
        monkeypatch.undo()
        monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(main))
    # the scripted CLI never needed the hardening (it does not write .git)
    remove = missing["loop_settings_allow_git_writes"]
    remove()
    with FactoryLoop(main) as fl:
        assert fl.basis == "scripted"
    monkeypatch.undo()
    # the harness as it is: hardened, so a real CLI is admitted (the shim stands in; no real CLI runs)
    assert controller.hardening_problems() == []
    with FactoryLoop(main, claude=str(shim)) as fl:
        out = fl.compare(ARMS, split="dev", tasks=["add-correct"], model="claude-x", max_runs=1)
    assert (out["basis"], out["finished"]) == ("real", 1)
    logged = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(logged) == 1 and logged[0]["flags"]["--model"] == "claude-x"
