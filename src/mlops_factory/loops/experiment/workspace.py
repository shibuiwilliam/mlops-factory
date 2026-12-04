"""The trial workspace and one bounded pipeline trial (L01, J04).

A loop never renders or runs the project's own pipeline: `pipelines/<case>/params.yaml`, its
`pipeline.yaml` and `.factory/work/<case>` stay as they are. Each loop gets a workspace,
`.factory/experiments/<loop>/workspace/`, built once:

- the executed code: a copy of the installed `mlops_factory` package (or, with the gated test hook,
  `code_root`) into `src/mlops_factory/`, without bytecode. Its tree digest (`code_digest`) must equal
  the `executed_code` the loop recorded at creation; the controller checks it before and after every
  trial. Only the code the controller runs in-process (`IN_PROCESS_CODE`) is pinned in the live
  tree. The trial's runner process runs with `PYTHONPATH=<workspace>/src`, which takes precedence over
  the editable install's `.pth` entry, and starts the stage processes with the same code first on their
  path (`runner.run(code_root=...)`), so the code the stage cache hashes (the stage deps under `src/`)
  is the code the stages import. Before every trial the controller checks that a child process with
  that environment imports `mlops_factory` from the workspace (`executed_package`);
- copies of the project's `pyproject.toml`, `uv.lock`, `contracts/` and `pipelines/<case>/`;
- copies of the case's asset manifests and the files they list (raw files, train/dev split files).
  The validate stage digests every file of the split manifest, including the operator's acceptance
  file; that file is a symlink to the project's file, so the holdout is never copied (params cannot
  redirect what a stage reads, and the proposer has no tools);
- `.factory/mlflow` is a symlink to one tracking store shared by the project's experiment
  workspaces (`.factory/experiments/mlflow`). The stage cache lives in the workspace
  (`.factory/work/<case>/.stage-cache`): a stage is a cache hit only when its key (code digests, params,
  input digests) equals the recorded one and its outputs are intact, so outputs of other code are never
  restored (the cache key includes the workspace's copy of `src/`). There is one record per stage and no
  per-code run cache any more: a trial that returns to earlier params, or whose outputs were deleted,
  re-runs the stages that differ (DVC's run cache could restore them without running). The per-code
  caches that loops kept before J04 are never created again; `prune_caches` only removes leftovers;
- its own Temporal state: the trial's runner process starts a dev server for the workspace
  (`<workspace>/.factory/temporal`) on free loopback ports and stops it again, with its own ledger
  (`<workspace>/.factory/control.sqlite`). Nothing is shared with the project's server or ledger.

`bounded` runs one command as the leader of its own session and enforces, while it runs:
- the kill switch (`should_stop`, polled every `poll` seconds) and the wall-time hold;
- the CPU-time hold of the whole session: every member is sampled (the leader's descendants every
  poll, and every process of the session once a second, so reparented grandchildren count too); a
  sum above the hold stops the session (`cpu_exceeded`, failure class `compute_resource`);
- optionally (`rss_limit`, a search loop: the profile's Factory RSS target) the resident memory of the
  whole session at one sampling instant; above the limit the session is stopped (`rss_exceeded`, failure
  class `compute_resource`) and the peak is recorded (`peak_rss_bytes`);
- after the leader ends, members still alive (strays) are stopped and counted.
CPU time is the larger of the sampled sum and the reaped children's rusage. The stage output goes to
a log file in the loop's directory (never into the ledger). The runner child prints its record
(`runner.RESULT_LINE`) there and writes it to a result file the trial reads back.
"""

from __future__ import annotations

import contextlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
from filelock import FileLock, Timeout

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.paths import FactoryPaths

MARKER = "experiment-workspace.json"
TOP_FILES = ("pyproject.toml", "uv.lock", ".python-version")
EXCLUSIVE_ENV = ("FACTORY_EXCLUSIVE_TOKEN", "FACTORY_EXCLUSIVE_ROOT")
TRANSIENT_PATTERNS = (
    "Unable to acquire lock",
    "database is locked",
    "Resource temporarily unavailable",
    "Too many open files",
    "Connection reset",
    "Temporary failure",
    "BlockingIOError",
)
RESOURCE_PATTERNS = ("MemoryError", "Cannot allocate memory", "No space left on device")
DATA_PATTERNS = ("does not match its manifest", "files changed", "not lag-only columns", "missing columns")
SCAN_SECONDS = 1.0


class WorkspaceError(RuntimeError):
    pass


def experiments_dir(paths: FactoryPaths) -> Path:
    return paths.factory / "experiments"


def loop_dir(paths: FactoryPaths, lid: str) -> Path:
    return experiments_dir(paths) / lid


def rel(paths: FactoryPaths, p: Path) -> str:
    return p.relative_to(paths.factory).as_posix()


def package_root() -> Path:
    """The directory of the `mlops_factory` package this process runs."""
    import mlops_factory

    return Path(mlops_factory.__file__).resolve().parent


def _code_files(root: Path) -> list[Path]:
    out = []
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if not name.endswith((".pyc", ".pyo")):
                out.append(Path(dirpath, name))
    return out


def code_digest(root: Path) -> str:
    """Digest of a package tree: relative path -> SHA-256 of every file except bytecode."""
    return digest_json({p.relative_to(root).as_posix(): digest_file(p) for p in _code_files(root)})


# The package code the controller itself runs in this process (dev comparison, scope check, budget,
# ledger, contracts, prompts, the adapter, the case's evaluation features), as package-relative paths:
# a directory means its `.py` files at any depth. Trials run the workspace's copy instead (pinned
# by `code_digest` and checked before every trial), so only these files are pinned in the live tree;
# an edit elsewhere in the package (another task's module, a note file) does not stop a loop.
IN_PROCESS_CODE: tuple[str, ...] = (
    "__init__.py",
    "canonical.py",
    "paths.py",
    "profiles.py",  # the profile's trial cap and RSS target drive a search loop's limits
    "pathrules.py",
    "snapshot.py",
    "contracts/",
    "control/",
    "evaluation/",
    "interfaces/",
    "obs/",
    "loops/__init__.py",
    "loops/experiment/",
    "harness/__init__.py",
    "harness/claude_adapter.py",
    "agents/__init__.py",
    "agents/supervisor.py",  # the adapter's process supervision moved here (G08): timeout, kill, strays
    "pipelines/__init__.py",
    "pipelines/runner.py",
    "orchestration/__init__.py",
    "orchestration/spec.py",
    "orchestration/tuning.py",  # a search loop (N02) links each trial to its pipeline workflow
    "tuning/",  # a search loop (N02) runs the study, the search space and the dev-only objective in-process
    "cases/__init__.py",
)
CASE_IN_PROCESS = ("__init__.py", "features.py", "report.py")


def in_process_files(root: Path, case: str) -> list[Path]:
    """The `.py` files of `IN_PROCESS_CODE` (and the case's evaluation modules) below `root`."""
    out: set[Path] = set()
    entries = (*IN_PROCESS_CODE, *(f"cases/{case}/{m}" for m in CASE_IN_PROCESS))
    for entry in entries:
        target = root / entry
        if entry.endswith("/"):
            if target.is_dir():
                out |= {p for p in target.rglob("*.py") if "__pycache__" not in p.parts}
        elif target.is_file():
            out.add(target)
    return sorted(out)


def in_process_digest(root: Path, case: str) -> str:
    return digest_json({p.relative_to(root).as_posix(): digest_file(p) for p in in_process_files(root, case)})


def _acceptance_file(rel_path: str) -> bool:
    name = Path(rel_path).name
    return rel_path.startswith("operator/") or "acceptance" in name


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


LEGACY_CACHE_DIR = "dvc-cache"
"""The per-code run caches loops kept before J04 (`.factory/experiments/dvc-cache/<code digest>`). Nothing
creates them any more; `prune_caches` still removes what an earlier version left, so the space is freed."""


def cache_dir(paths: FactoryPaths, code: str) -> Path:
    """A pre-J04 per-code cache directory (see `LEGACY_CACHE_DIR`)."""
    return experiments_dir(paths) / LEGACY_CACHE_DIR / code.removeprefix("sha256:")[:16]


def build(
    project: Path, ws: Path, case: str, params: Mapping[str, Any], *, code_root: Path, code: str
) -> dict[str, Any]:
    """Create the loop's workspace once (an interrupted build is redone). Returns its marker."""
    marker = ws / ".factory" / MARKER
    if marker.is_file():
        data: dict[str, Any] = json.loads(marker.read_text(encoding="utf-8"))
        return data
    src_paths = FactoryPaths(project)
    shared = experiments_dir(src_paths)
    tmp = ws.with_name(ws.name + ".partial")
    for d in (tmp, ws):
        if d.exists():
            shutil.rmtree(d)
    tmp.mkdir(parents=True)
    for name in TOP_FILES:
        if (project / name).is_file():
            _copy(project / name, tmp / name)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
    shutil.copytree(code_root, tmp / "src" / "mlops_factory", ignore=ignore, symlinks=False)
    copied = code_digest(tmp / "src" / "mlops_factory")
    if copied != code:
        shutil.rmtree(tmp)
        raise WorkspaceError("the executed code changed between the loop's pin and the workspace copy")
    if (project / "contracts").is_dir():
        shutil.copytree(project / "contracts", tmp / "contracts", ignore=ignore)
    pipe = project / "pipelines" / case
    if pipe.is_dir():
        shutil.copytree(pipe, tmp / "pipelines" / case)
    wpaths = FactoryPaths(tmp).ensure()
    linked = 0
    for asset in params["assets"]:
        man_path = src_paths.data / "manifests" / f"{asset}.manifest.json"
        _copy(man_path, wpaths.data / "manifests" / man_path.name)
        man = json.loads(man_path.read_text(encoding="utf-8"))
        split = man["kind"] == "split"
        base, wbase = (
            (src_paths.factory, wpaths.factory) if split else (src_paths.raw / asset, wpaths.raw / asset)
        )
        for f in man["files"]:
            src, dst = base / f["path"], wbase / f["path"]
            if split and _acceptance_file(f["path"]):
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(src.resolve(), dst)  # digested by validate, never copied
                linked += 1
            else:
                _copy(src, dst)
    (shared / "mlflow").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(wpaths.mlflow)
    os.symlink((shared / "mlflow").resolve(), wpaths.mlflow, target_is_directory=True)
    body = {
        "case": case,
        "project": str(project.resolve()),
        "built_at": datetime.now(UTC).isoformat(),
        "acceptance_links": linked,
        "code_digest": copied,
    }
    (wpaths.factory / MARKER).write_text(json.dumps(body, sort_keys=True), encoding="utf-8")
    os.replace(tmp, ws)
    return body


def prune_caches(paths: FactoryPaths, keep: set[str]) -> list[str]:
    """Delete the pre-J04 per-code caches whose code digest is not in `keep` (the caches open loops
    need). Returns the removed directory names."""
    base = experiments_dir(paths) / LEGACY_CACHE_DIR
    wanted = {cache_dir(paths, d).name for d in keep}
    removed = []
    for d in sorted(base.iterdir()) if base.is_dir() else []:
        if d.is_dir() and d.name not in wanted:
            shutil.rmtree(d)
            removed.append(d.name)
    return removed


def workspace_code(ws: Path) -> str:
    return code_digest(ws / "src" / "mlops_factory")


RUNNER_ENV_ALLOW = ("PATH", "HOME", "LANG", "TMPDIR", "FACTORY_NO_NETWORK")


def stage_env(ws: Path) -> dict[str, str]:
    """The environment of a trial's runner process: a short allowlist (no secrets, no proxy settings
    beyond the loopback rule the runner applies itself), the interpreter's directory first on `PATH`,
    and the workspace's code first on the import path."""
    env = {k: v for k, v in os.environ.items() if k in RUNNER_ENV_ALLOW}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.update({"PYTHONHASHSEED": "0", "MLFLOW_DISABLE_AGENT_HINT": "1"})
    env["PYTHONPATH"] = str((ws / "src").resolve())
    env.update({k: os.environ[k] for k in EXCLUSIVE_ENV if k in os.environ})
    return env


def executed_package(ws: Path) -> Path:
    """Where a stage process of this workspace imports `mlops_factory` from."""
    proc = subprocess.run(
        [sys.executable, "-c", "import mlops_factory, sys; sys.stdout.write(mlops_factory.__file__)"],
        cwd=ws,
        env=stage_env(ws),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise WorkspaceError("a stage process cannot import mlops_factory")
    return Path(proc.stdout.strip()).resolve().parent


# ----------------------------------------------------------------------------- bounded runs


@dataclass
class BoundedRun:
    exit_code: int | None
    wall_seconds: float
    cpu_seconds: float
    interrupted: bool = False
    timed_out: bool = False
    cpu_exceeded: bool = False
    strays: int = 0
    rss_exceeded: bool = False
    peak_rss_bytes: int = 0


class _Session:
    """CPU accounting of every process in the leader's session (reparented ones included)."""

    def __init__(self, leader: int) -> None:
        self.leader = leader
        self.cpu: dict[tuple[int, float], float] = {}
        self._scanned = 0.0
        self.rss = 0  # resident bytes of the session members at the latest sample
        self.peak_rss = 0

    def members(self, scan: bool) -> list[psutil.Process]:
        found: dict[int, psutil.Process] = {}
        with contextlib.suppress(psutil.Error):
            lp = psutil.Process(self.leader)
            found[lp.pid] = lp
            for c in lp.children(recursive=True):
                found[c.pid] = c
        if scan:
            self._scanned = time.monotonic()
            for p in psutil.process_iter():
                if p.pid in found or p.pid == os.getpid():
                    continue
                try:
                    if os.getsid(p.pid) == self.leader:
                        found[p.pid] = p
                except OSError:
                    continue
        return list(found.values())

    def sample(self, *, force_scan: bool = False) -> float:
        scan = force_scan or time.monotonic() - self._scanned >= SCAN_SECONDS
        rss = 0
        for p in self.members(scan):
            try:
                with p.oneshot():
                    key = (p.pid, p.create_time())
                    t = p.cpu_times()
                    rss += int(p.memory_info().rss)
                self.cpu[key] = max(self.cpu.get(key, 0.0), float(t.user + t.system))
            except psutil.Error:
                continue
        self.rss = rss
        self.peak_rss = max(self.peak_rss, rss)
        return sum(self.cpu.values())

    def stop(self, grace: float) -> int:
        """TERM then KILL the process group and every other member of the session."""
        procs = [p for p in self.members(scan=True)]
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.leader, signal.SIGTERM)
        for p in procs:
            with contextlib.suppress(psutil.Error):
                p.terminate()
        _gone, alive = psutil.wait_procs(procs, timeout=grace)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.leader, signal.SIGKILL)
        for p in alive:
            with contextlib.suppress(psutil.Error):
                p.kill()
        psutil.wait_procs(alive, timeout=grace)
        return len(procs)


def _cpu_children() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def bounded(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    log: Path,
    timeout: float,
    cpu_limit: float | None,
    should_stop: Callable[[], bool],
    on_start: Callable[[int, float], None],
    on_poll: Callable[[], None] | None = None,
    poll: float = 0.25,
    grace: float = 3.0,
    rss_limit: int | None = None,
) -> BoundedRun:
    """Run `argv` as a session leader, bounded by the kill switch, wall time, session CPU time and, when
    given, the session's resident memory (`rss_limit`, bytes)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    cpu0, t0 = _cpu_children(), time.monotonic()
    interrupted = timed_out = cpu_exceeded = rss_exceeded = False
    strays = 0
    with log.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        session = _Session(proc.pid)
        try:
            on_start(proc.pid, psutil.Process(proc.pid).create_time())
        except psutil.Error:
            on_start(proc.pid, 0.0)
        except BaseException:
            session.stop(grace)
            proc.wait()
            raise
        last_beat = time.monotonic()
        while proc.poll() is None:
            used = session.sample()
            if should_stop():
                interrupted = True
            elif time.monotonic() - t0 > timeout:
                timed_out = True
            elif cpu_limit is not None and used > cpu_limit:
                cpu_exceeded = True
            elif rss_limit is not None and session.rss > rss_limit:
                rss_exceeded = True
            if interrupted or timed_out or cpu_exceeded or rss_exceeded:
                session.stop(grace)
                proc.wait()
                break
            if on_poll is not None and time.monotonic() - last_beat > 5.0:
                on_poll()
                last_beat = time.monotonic()
            time.sleep(poll)
        session.sample(force_scan=True)
        left = [p for p in session.members(scan=True) if p.pid != proc.pid]
        if left:  # members that outlived the leader: stopped, never left running
            strays = len(left)
            session.stop(grace)
    wall = time.monotonic() - t0
    cpu = max(sum(session.cpu.values()), _cpu_children() - cpu0, 0.0)
    return BoundedRun(
        proc.returncode,
        wall,
        cpu,
        interrupted,
        timed_out,
        cpu_exceeded,
        strays,
        rss_exceeded=rss_exceeded,
        peak_rss_bytes=session.peak_rss,
    )


@dataclass
class TrialRun:
    exit_code: int | None
    wall_seconds: float
    cpu_seconds: float
    ran: list[str] = field(default_factory=list)
    cache_hits: list[str] = field(default_factory=list)
    interrupted: bool = False
    timed_out: bool = False
    cpu_exceeded: bool = False
    strays: int = 0
    failure_class: str | None = None
    transient: bool = False
    log_ref: str | None = None
    log_digest: str | None = None
    rss_exceeded: bool = False
    peak_rss_bytes: int = 0

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not (
            self.interrupted or self.timed_out or self.cpu_exceeded or self.rss_exceeded
        )

    def record(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "wall_seconds": round(self.wall_seconds, 3),
            "cpu_seconds": round(self.cpu_seconds, 3),
            "ran": self.ran,
            "cache_hits": self.cache_hits,
            "interrupted": self.interrupted,
            "timed_out": self.timed_out,
            "cpu_exceeded": self.cpu_exceeded,
            "rss_exceeded": self.rss_exceeded,
            "peak_rss_bytes": self.peak_rss_bytes,
            "strays": self.strays,
            "failure_class": self.failure_class,
            "transient": self.transient,
            "log_ref": self.log_ref,
            "log_digest": self.log_digest,
        }


def classify(
    exit_code: int | None,
    text: str,
    *,
    timed_out: bool,
    interrupted: bool,
    cpu_exceeded: bool = False,
    rss_exceeded: bool = False,
) -> tuple[str | None, bool]:
    """(failure class of the C01 `RunRecord`, transient?). Only infrastructure faults are transient;
    a schema/data violation, an implementation error, a timeout or a resource exhaustion is not."""
    if interrupted:
        return "cancelled", False
    if timed_out:
        return "timeout", False
    if cpu_exceeded or rss_exceeded:
        return "compute_resource", False
    if exit_code == 0:
        return None, False
    if any(p in text for p in TRANSIENT_PATTERNS):
        return "infrastructure_transient", True
    if exit_code in (-9, 137) or any(p in text for p in RESOURCE_PATTERNS):
        return "compute_resource", False
    if any(p in text for p in DATA_PATTERNS):
        return "data_violation", False
    if exit_code == 69:
        return "dependency_environment", False
    return "implementation_bug", False


def render_params(ws: Path, case: str, params: Mapping[str, Any]) -> None:
    from mlops_factory.pipelines import runner

    runner.render(ws, case, json.loads(json.dumps(dict(params))))


def stop_group(pid: int, create_time: float | None = None, grace: float = 3.0) -> bool:
    """Stop an orphan recorded in the ledger: its process group and every other member of its
    session, only when the pid is still the recorded process (same start time). Without a recorded
    start time its identity cannot be confirmed, and nothing is signalled."""
    if not create_time:
        return False
    try:
        proc = psutil.Process(pid)
        if abs(proc.create_time() - create_time) >= 0.05:
            return False
    except psutil.Error:
        return False
    _Session(pid).stop(grace)
    return True


def _trial_record(result_file: Path) -> dict[str, Any]:
    """The runner child's record ({} when it wrote none: killed, crashed before the end)."""
    try:
        doc = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def repro(
    ws: Path,
    case: str,
    *,
    log: Path,
    timeout: float,
    cpu_limit: float | None,
    should_stop: Callable[[], bool],
    on_start: Callable[[int, float], None],
    on_poll: Callable[[], None] | None = None,
    poll: float = 0.25,
    grace: float = 3.0,
    rss_limit: int | None = None,
) -> TrialRun:
    """One run of the case's pipeline workflow in the workspace, bounded and stoppable (J04).

    The runner (`python -m mlops_factory.pipelines.runner run`) is the session leader: it starts the
    workspace's own Temporal dev server and worker, runs `CasePipelineWorkflow` and stops the server.
    `bounded` signals the whole session (server, worker, stage processes), so the kill switch, the wall
    time and the CPU hold act as they did on `dvc repro`. The controller is the one that decides to
    try again (transient failures only, within its own limits), so the runner is told to start a new
    attempt of a failed workflow and to release the stages whose earlier attempt died (the audited
    `StageCache.clear_marker`, which refuses while a process of that attempt still lives)."""
    paths = FactoryPaths(ws).ensure()
    lock = FileLock(str(paths.locks / f"pipeline-{case}.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return TrialRun(None, 0.0, 0.0, failure_class="infrastructure_transient", transient=True)
    lock.release()  # the stage activity takes it for every stage; this was only the early check
    result_file = paths.work / case / "trial-run.json"
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.unlink(missing_ok=True)
    b = bounded(
        [
            sys.executable,
            "-m",
            "mlops_factory.pipelines.runner",
            "run",
            case,
            "--retry-failed",
            "--release-stale-markers",
            "--code-root",
            str((ws / "src").resolve()),
            "--result-file",
            str(result_file),
        ],
        cwd=ws,
        env=stage_env(ws),
        log=log,
        timeout=timeout,
        cpu_limit=cpu_limit,
        should_stop=should_stop,
        on_start=on_start,
        on_poll=on_poll,
        poll=poll,
        grace=grace,
        **({"rss_limit": rss_limit} if rss_limit is not None else {}),
    )
    text = log.read_text(encoding="utf-8", errors="replace")
    rec = _trial_record(result_file)
    failure, transient = classify(
        b.exit_code,
        text,
        timed_out=b.timed_out,
        interrupted=b.interrupted,
        cpu_exceeded=b.cpu_exceeded,
        rss_exceeded=b.rss_exceeded,
    )
    return TrialRun(
        exit_code=b.exit_code,
        wall_seconds=b.wall_seconds,
        cpu_seconds=b.cpu_seconds,
        ran=[s for s in rec.get("ran", []) if isinstance(s, str)],
        cache_hits=[s for s in rec.get("cache_hits", []) if isinstance(s, str)],
        interrupted=b.interrupted,
        timed_out=b.timed_out,
        cpu_exceeded=b.cpu_exceeded,
        strays=b.strays,
        failure_class=failure,
        transient=transient,
        log_digest=digest_file(log),
        rss_exceeded=b.rss_exceeded,
        peak_rss_bytes=b.peak_rss_bytes,
    )


def store_outputs(project: Path, ws: Path, out_dir: Path, case: str, model: str) -> dict[str, Any]:
    """Copy the trial's dev predictions of `model` into the loop's content-addressed store and
    describe the run that produced them (MLflow run id and trial key from the train stage's record)."""
    import pandas as pd

    wpaths, ppaths = FactoryPaths(ws), FactoryPaths(project)
    pred = wpaths.work / case / "predictions" / model / "dev.parquet"
    train_json = wpaths.work / case / "model" / model / "train.json"
    if not pred.is_file() or not train_json.is_file():
        raise WorkspaceError(f"the trial left no dev predictions or train record for model {model}")
    digest = digest_file(pred)
    dst = out_dir / f"{digest.removeprefix('sha256:')}.parquet"
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        shutil.copyfile(pred, tmp)
        os.replace(tmp, dst)
    if digest_file(dst) != digest:
        raise WorkspaceError("the stored dev predictions do not have the digest of the trial's file")
    doc = json.loads(train_json.read_text(encoding="utf-8"))
    pipeline = _trial_record(wpaths.work / case / "trial-run.json")
    return {
        "predictions": {"ref": rel(ppaths, dst), "digest": digest, "rows": len(pd.read_parquet(dst))},
        "run": {
            "mlflow_run_id": doc.get("mlflow_run_id"),
            "trial_key": doc.get("trial_key"),
            "train_record_digest": digest_file(train_json),
            "tracking": rel(ppaths, experiments_dir(ppaths) / "mlflow"),
        },
        # where the run came from (J04): the Temporal workflow and the stage cache keys of this trial
        "pipeline": {
            "engine": "temporal",
            "workflow_id": pipeline.get("workflow_id"),
            "run_id": pipeline.get("run_id"),
            "disposition": pipeline.get("disposition"),
            "stage_cache_keys": pipeline.get("stage_cache_keys") or {},
        },
    }
