"""Verification lanes: verify a committed version in its own work tree (H19, ADR-0089 decision 1).

`verify` refuses a result when the source changes while its commands run, so a long verification freezes
the project's work tree. A lane is a detached `git worktree` of one commit outside the project (`lanes_dir`:
the temporary directory, or `FACTORY_LANES_DIR`), so lanes do not count against `.factory`'s size limit, with
its own environment (`uv sync --offline --frozen`) and copy-on-write copies of the runtime inputs the
tests read. The ordinary `factory verify <ID>` runs inside it with the lane's interpreter, its evidence is
brought back to the project's `.factory/evidence/<ID>/`, and the lane is removed. The project's work tree
can be edited meanwhile; several lanes can exist at once. `factory task done <ID> --at <rev>` completes a
task from such evidence (`harness.tasks.complete`), and from no other: each record brought back gets a
`.lane` marker with its commit and digest.

What is never copied: `.factory/operator` (the people's tokens and approval keys), `runtime`, `temporal`,
`evidence`, and anything else not listed in `RUNTIME_INPUTS`.

Limits: only committed content is verified; the lane has no `.factory` content beyond the listed inputs
and the ledger copy; a lane is a separate directory, not a sandbox (the same user's files stay readable);
a killed process leaves its lane behind (`git worktree remove --force <dir>`; `git worktree prune` after the
temporary directory was cleared).
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from mlops_factory.canonical import digest_bytes, digest_file
from mlops_factory.harness.evidence import latest_evidence
from mlops_factory.harness.tasks import (
    SIDECAR_SUFFIX,
    TaskError,
    VerifyOutcome,
    changed_in_task,
    child_env,
    load_task,
    resolve_commit,
    write_lane_marker,
)
from mlops_factory.obs.log import tail_text
from mlops_factory.pathrules import resolve_inside
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import git_argv, git_env

# Directories of `.factory` a verification reads as inputs. An allow-list: whatever else the project's
# `.factory` holds (above all `operator/`) does not reach a lane.
RUNTIME_INPUTS: tuple[str, ...] = ("data", "models", "reports", "objects", "lineage")
NODE_MODULES = "console/node_modules"
LANES_ENV = "FACTORY_LANES_DIR"
LANES_PARENT = "mlops-factory-lanes"  # under the temporary directory
SYNC_ARGS: tuple[str, ...] = ("sync", "--offline", "--frozen", "--all-groups")
SYNC_TIMEOUT_SECONDS = 900
GIT_WORKTREE_TIMEOUT_SECONDS = 600
MAX_NAMED = 5

Sync = Callable[[Path], tuple[int, str]]
"""Build the lane's environment: (lane) -> (exit code, output)."""
Runner = Callable[[Path, str], tuple[int, str]]
"""Run the verification inside the lane: (lane, task id) -> (exit code, output)."""


@dataclass
class LaneOutcome(VerifyOutcome):
    """`record` and `path` as of `verify`; `path` is the copy in the project's evidence directory."""

    rev: str
    lane: Path  # removed unless `keep`
    exit_code: int  # of the verification inside the lane


def lanes_dir(root: Path) -> Path:
    """Where this project's lanes go: `FACTORY_LANES_DIR`, else a directory of its own (a digest of the
    project root) under the temporary directory. Never inside the project (its source tree or `.factory`)."""
    chosen = os.environ.get(LANES_ENV)
    if chosen:
        out = Path(chosen)
    else:
        key = digest_bytes(os.fsencode(root.resolve())).removeprefix("sha256:")[:12]
        out = Path(tempfile.gettempdir()).resolve() / LANES_PARENT / key
    if not out.is_absolute():
        raise TaskError(f"{LANES_ENV} must be an absolute path: {chosen!r}")
    if resolve_inside(root, str(out)) is not None:
        raise TaskError(f"lanes may not be inside the project (its source tree or .factory): {out}")
    return out


def _private_dir(path: Path) -> None:
    """Create `path` for this user only, or refuse what is there: in a shared temporary directory another
    user could have planted a link or a directory of theirs, and so the code a lane runs."""
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    except OSError as exc:
        raise TaskError(f"the lanes directory {path} cannot be created: {exc.strerror or exc}") from exc
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise TaskError(f"the lanes directory {path} is a link or not a directory")
    if st.st_uid != os.getuid():
        raise TaskError(f"the lanes directory {path} is not owned by the current user")
    if st.st_mode & 0o022:
        raise TaskError(f"the lanes directory {path} is writable by others (chmod 700 it)")


def _prepare_lanes_dir(root: Path) -> Path:
    out = lanes_dir(root)
    chosen = bool(os.environ.get(LANES_ENV))
    # the default has two levels of ours: the one shared by all projects, then this project's
    levels = [out] if chosen else [out.parent, out]
    levels[0].parent.mkdir(parents=True, exist_ok=True)
    for level in levels:
        _private_dir(level)
    return out


def lane_env(root: Path, lane: Path) -> dict[str, str]:
    """The environment of the lane's processes: `child_env`, with no PATH entry inside the project (its
    environment imports the project's own, editable, sources) and the lane's environment first. The
    inner `verify` passes PATH on to its commands, so this holds for them too."""
    env = child_env()
    env.pop("VIRTUAL_ENV", None)
    inside = root.resolve()
    kept = [
        p
        for p in env.get("PATH", os.defpath).split(os.pathsep)
        if p and not Path(p).resolve().is_relative_to(inside)
    ]
    env["PATH"] = os.pathsep.join([str(lane / ".venv" / "bin"), *kept])
    return env


def _run(argv: list[str], cwd: Path, env: dict[str, str], timeout: float | None = None) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, f"{Path(argv[0]).name}: {exc}"
    return proc.returncode, proc.stdout + proc.stderr


def _git(root: Path, *args: str) -> tuple[int, str]:
    """A hardened git call that writes (worktree add/remove): hooks off, no system or global settings."""
    git = shutil.which("git")
    if git is None:
        return 127, "git is not installed"
    return _run(git_argv(git, root, *args), root, git_env(), GIT_WORKTREE_TIMEOUT_SECONDS)


def _clone_tree(src: Path, dst: Path) -> None:
    """Copy a directory, copy-on-write where the file system can (APFS clones). Links stay links."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        code, _out = _run(["/bin/cp", "-Rc", str(src), str(dst)], src.parent, child_env())
        if code == 0:
            return
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, symlinks=True)


def _drop_links_back(tree: Path, root: Path, lane: Path) -> None:
    """Remove copied links that lead into the project (outside the lane): through one, the lane would read
    what is not copied (`operator/`) or write into the project's runtime state."""
    inside, own = root.resolve(), lane.resolve()
    for dirpath, dirs, files in os.walk(tree):
        for name in (*dirs, *files):
            p = Path(dirpath, name)
            if p.is_symlink():
                target = Path(os.path.realpath(p))
                if target.is_relative_to(inside) and not target.is_relative_to(own):
                    p.unlink()


def _copy_input(root: Path, lane: Path, rel: str) -> None:
    src = root / rel
    if not src.is_dir():
        return
    real, operator = src.resolve(), FactoryPaths(root).operator.resolve()
    if real.is_relative_to(operator) or operator.is_relative_to(real):
        raise TaskError(f"{rel} leads to the operator directory: not copied into a lane")
    _clone_tree(real, lane / rel)
    _drop_links_back(lane / rel, root, lane)


def _copy_ledger(root: Path, lane: Path) -> None:
    """A consistent copy of the control ledger, read through a read-only connection (SQLite's backup API:
    a plain file copy could miss what is still in the write-ahead log)."""
    source = FactoryPaths(root).control_db
    if not source.is_file():
        return
    target = FactoryPaths(lane).control_db
    target.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    try:
        dst = sqlite3.connect(target)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


def copy_runtime_inputs(root: Path, lane: Path) -> None:
    for name in RUNTIME_INPUTS:
        _copy_input(root, lane, f".factory/{name}")
    _copy_ledger(root, lane)
    _copy_input(root, lane, NODE_MODULES)


def _collect_evidence(source: Path, target: Path) -> None:
    """Copy the lane's evidence files into the project's directory, never over an existing file. Each file
    appears at once (written aside, then linked), the records after their logs and side files, so a
    reader never meets half a record."""
    if not source.is_dir():
        return
    files = [p for p in source.rglob("*") if p.is_file() and not p.is_symlink()]
    for src in sorted(files, key=lambda p: (p.suffix == ".json", p.as_posix())):
        dst = target / src.relative_to(source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        aside = dst.parent / f".tmp-{uuid.uuid4().hex}"
        aside.write_bytes(src.read_bytes())
        try:
            os.link(aside, dst)
        except FileExistsError:
            pass
        finally:
            aside.unlink()


def _remove_lane(root: Path, lane: Path, log: Callable[[str], object]) -> None:
    code, _out = _git(root, "worktree", "remove", "--force", str(lane))
    if code != 0 or lane.exists():
        shutil.rmtree(lane, ignore_errors=True)
        _git(root, "worktree", "remove", "--force", str(lane))  # drops git's entry of the gone directory
    if lane.exists():
        log(f"lane could not be removed: {lane}")


def default_sync(root: Path, lane: Path) -> tuple[int, str]:
    """`uv sync --offline --frozen --all-groups` in the lane: from uv's cache and the lane's lock."""
    env = lane_env(root, lane)
    uv = shutil.which("uv", path=env["PATH"]) or "uv"
    return _run([uv, *SYNC_ARGS], lane, env, SYNC_TIMEOUT_SECONDS)


def default_runner(root: Path, lane: Path, task_id: str) -> tuple[int, str]:
    """`factory verify <ID>` with the lane's interpreter, so the lane's sources are what runs. The
    deadline is verify's own."""
    python = str(lane / ".venv" / "bin" / "python")
    return _run([python, "-m", "mlops_factory.cli.main", "verify", task_id], lane, lane_env(root, lane))


def verify_in_lane(
    root: Path,
    task_id: str,
    rev: str = "HEAD",
    keep: bool = False,
    log: Callable[[str], object] = print,
    *,
    sync: Sync | None = None,
    runner: Runner | None = None,
) -> LaneOutcome:
    """Verify `task_id` as commit `rev` has it, in a lane; bring the evidence back.

    Refuses (TaskError) when the paths the task may change (shared files too, not `tasks/**`) are not what
    `rev` has: the lane would verify something else than what the caller sees. `sync` and `runner` replace
    the environment build and the verification command (tests)."""
    root = root.resolve()
    spec = load_task(root, task_id)
    commit = resolve_commit(root, rev)
    stale = changed_in_task(root, commit, spec)
    if stale:
        raise TaskError(
            f"{task_id}: the task's paths differ from {commit[:12]} (a lane verifies committed content "
            f"only): {', '.join(stale[:MAX_NAMED])}"
            + (f" and {len(stale) - MAX_NAMED} more" if len(stale) > MAX_NAMED else "")
        )
    lane = _prepare_lanes_dir(root) / f"{task_id}-{commit[:12]}-{uuid.uuid4().hex[:8]}"

    ev_dir = FactoryPaths(root).evidence / task_id
    try:
        log(f"lane: {lane} at {commit[:12]}")
        # every file of the commit: a sparse setting of the project's work tree would be carried over, and a
        # lane without some files can pass what the commit does not
        add = ("-c", "core.sparseCheckout=false", "worktree", "add", "--detach", "--quiet")
        code, out = _git(root, *add, str(lane), commit)
        if code != 0:
            raise TaskError(f"{task_id}: git worktree add failed: {tail_text(out, 800)}")
        try:
            copy_runtime_inputs(root, lane)
        except (OSError, shutil.Error, sqlite3.Error) as exc:
            raise TaskError(f"{task_id}: copying the runtime inputs failed: {str(exc)[:500]}") from exc
        log("lane: building its environment")
        code, out = sync(lane) if sync else default_sync(root, lane)
        if code != 0:
            raise TaskError(f"{task_id}: the lane's environment could not be built: {tail_text(out, 1500)}")
        log(f"lane: verifying {task_id}")
        lane_ev = FactoryPaths(lane).evidence / task_id
        try:
            exit_code, out = runner(lane, task_id) if runner else default_runner(root, lane, task_id)
        finally:
            _collect_evidence(lane_ev, ev_dir)  # also what an interrupted run left: its logs
        found = latest_evidence(lane_ev)
        if found is None:
            raise TaskError(
                f"{task_id}: the lane's verification wrote no evidence (exit {exit_code}): "
                f"{tail_text(out, 1500)}"
            )
        written, record = found
        path = ev_dir / written.name
        if record.task != task_id or record.git_head != commit:
            raise TaskError(f"{task_id}: the lane's evidence is not about {task_id} at {commit[:12]}")
        if not (path.is_file() and path.with_name(path.name + SIDECAR_SUFFIX).is_file()):
            raise TaskError(f"{task_id}: the lane's evidence could not be brought back to {ev_dir}")
        write_lane_marker(path, task_id, commit, digest_file(written))  # the lane's bytes, not the copy's
        return LaneOutcome(record=record, path=path, rev=commit, lane=lane, exit_code=exit_code)
    finally:
        if keep:
            log(f"lane kept: {lane} (remove with `git worktree remove --force {lane}`)")
        else:
            _remove_lane(root, lane, log)
