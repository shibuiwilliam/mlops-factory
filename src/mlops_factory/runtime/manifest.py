"""Runtime manifest: the processes this project's local runtime owns (S04).

`.factory/runtime/manifest.json` (`factory.runtime.manifest/v1`) is written atomically (temporary
file, fsync, `os.replace`, under `manifest.lock`) by the supervisor at every step: before a child is
waited for, after it is ready, when the run waits for a human, and when it stops. It records

- the run: id, case, profile, state, ports, the release it serves or why it waits;
- the supervisor: pid and process start time;
- per child: role, pid, process start time, port, URL, log, the environment variable that carries
  the ownership token and the token itself, when it started and when it was ready.

A recorded child counts as ours (`ownership(entry, root) == "owned"`) only if its pid is alive, its
process start time equals the recorded one, its environment carries the recorded token *and* it
belongs to this project: a runtime child's `FACTORY_PROJECT_ROOT`, the MLflow server's private HOME
(`.factory/mlflow/home`), resolved, are this project's. A process that matches everything but the
project is `foreign`: the manifest was copied with the project (`cp -R`), and its processes belong to
the original. The token is a random per-run ownership marker, not a credential (any process of the
same user can read another's environment); it exists so that a pid reused by another program after a
crash or reboot, or a process of another project, is never signalled.

The supervisor is recognised by its holder record (`supervisor.json`: pid, start time, run token,
written while it holds `supervisor.lock`, removed before it releases it) *and* by the recorded pid
having this project's `supervisor.lock` open (`supervisor_alive`). A forged manifest entry that names
another process, or a copied holder record, never matches.

Stopping (`terminate`) signals the child's own process group (every child is started in a new
session) only while the leader is verified; otherwise it signals the verified members one by one.
A process that exited but was not reaped yet by its parent (a zombie) counts as ended: the waits
never depend on who the parent is.

Slot registry (S08, ADR-0052): every serving worker of a case - the one the supervisor starts and
the Blue/Green workers the release controller starts - is a *slot*, recorded in
`.factory/runtime/slots/<case>-<port>.json` (`factory.runtime.slot/v1`, `SlotRecord`) by whoever
starts it and removed by whoever stops it. A controller writes the record *before* it spawns the
worker (an intent with the slot's own token and no pid) and completes it with the pid and process
start time right after; a crash in between leaves an intent whose worker is found again by its token
(`slot_process`). A stop marks the record (`stop_requested_at`) before it signals, so the supervisor
tells a retired worker from a crashed one. The supervisor adopts the live slots of its case into the
runtime manifest (`slots`) and `make stop` stops them; the same ownership checks apply (pid, process
start time, token and project), so a reused pid or another project's worker is never signalled.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import psutil
from filelock import FileLock
from pydantic import Field, StringConstraints, model_validator

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonNegInt,
    PosInt,
    RecordCaseId,
    UtcDateTime,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.tracking.server import TOKEN_ENV as MLFLOW_TOKEN_ENV
from mlops_factory.tracking.server import layout as mlflow_layout

SCHEMA = "factory.runtime.manifest/v1"
TOKEN_ENV = "FACTORY_RUNTIME_TOKEN"  # noqa: S105 - name of the env var carrying an ownership marker
ROOT_ENV = "FACTORY_PROJECT_ROOT"
CREATE_TIME_TOLERANCE_S = 0.05
HISTORY_KEEP = 20

Role = Literal["mlflow", "review", "worker", "router"]
ORDER: tuple[Role, ...] = ("mlflow", "review", "worker", "router")
RunState = Literal["starting", "waiting_human", "running", "stopping", "stopped", "failed"]
End = Literal["stopped", "gone", "not_owned", "foreign", "left_running"]
Ownership = Literal["owned", "foreign", "not_owned", "gone"]
SlotState = Literal["owned", "foreign", "not_owned", "gone", "starting"]
SlotStarter = Literal["supervisor", "release-controller"]
Port = Annotated[int, Field(ge=1, le=65535)]
Token = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
SLOT_SCHEMA = "factory.runtime.slot/v1"
INTENT_GRACE_S = 30.0  # an intent younger than this may still be spawning: never treated as stale


class ManifestError(RuntimeError):
    """The manifest exists but cannot be read: what runs is unknown, so nothing is touched."""


class ProcessEntry(FactoryModel):
    role: Role
    pid: PosInt
    create_time: float
    port: Port
    url: str
    token_env: str
    token: str
    managed: bool = True  # False: adopted (already running before this run); this run leaves it running
    log: str | None = None  # project-relative
    started_at: UtcDateTime
    ready_at: UtcDateTime | None = None
    stopped_at: UtcDateTime | None = None
    end: End | None = None
    exit_code: int | None = None
    candidate: Digest | None = None
    release_id: Identifier | None = None
    started_by: SlotStarter | None = None  # slot workers only (S08): who started it

    def public(self) -> dict[str, Any]:
        """Without the ownership token."""
        d = self.model_dump(mode="json")
        d.pop("token")
        return d


class SupervisorEntry(FactoryModel):
    pid: PosInt
    create_time: float
    started_at: UtcDateTime


class ServedRelease(FactoryModel):
    release_id: Identifier
    candidate: Digest
    route_generation: NonNegInt
    source: Literal["recorded", "permit"]
    permit_id: Identifier | None = None


class Waiting(FactoryModel):
    review_url: str
    reasons: list[str]


class RuntimeManifest(FactoryModel):
    schema_version: Literal["factory.runtime.manifest/v1"] = "factory.runtime.manifest/v1"
    run_id: Identifier
    token: Token
    case: RecordCaseId
    profile: Identifier
    state: RunState
    mlflow: bool
    ports: dict[Role, Port]
    green_port: Port | None = None  # the second slot port (S08); Blue is ports["worker"]
    supervisor: SupervisorEntry
    processes: list[ProcessEntry] = []
    slots: list[ProcessEntry] = []  # S08: the slot workers of the case this run owns (adopted), by port
    release: ServedRelease | None = None
    waiting: Waiting | None = None
    reason: str | None = None  # why the run stopped or failed
    started_at: UtcDateTime
    updated_at: UtcDateTime
    announced_at: UtcDateTime | None = None  # when the URLs of the running stack were printed
    stopped_at: UtcDateTime | None = None
    exit_code: int | None = None

    def entry(self, role: Role) -> ProcessEntry | None:
        return next((p for p in self.processes if p.role == role), None)

    def with_entry(self, entry: ProcessEntry) -> RuntimeManifest:
        others = [p for p in self.processes if p.role != entry.role]
        ordered = sorted([*others, entry], key=lambda p: ORDER.index(p.role))
        return self.update(processes=ordered)

    def update(self, **fields: Any) -> RuntimeManifest:
        data = self.model_dump(mode="python")
        data.update(fields)
        data["updated_at"] = now()
        return RuntimeManifest.model_validate(data)

    def slot(self, port: int) -> ProcessEntry | None:
        return next((s for s in self.slots if s.port == port), None)

    def live_slots(self) -> list[ProcessEntry]:
        return [s for s in self.slots if s.end is None]

    def public(self) -> dict[str, Any]:
        """Without ownership tokens."""
        d = self.model_dump(mode="json")
        d.pop("token")
        d["processes"] = [p.public() for p in self.processes]
        d["slots"] = [s.public() for s in self.slots]
        return d


def now() -> datetime:
    return datetime.now(UTC)


# ----------------------------------------------------------------------------- layout and files


@dataclass(frozen=True)
class RuntimeLayout:
    paths: FactoryPaths

    @property
    def root(self) -> Path:
        return self.paths.runtime

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    @property
    def manifest_lock(self) -> Path:
        return self.root / "manifest.lock"

    @property
    def supervisor_lock(self) -> Path:
        return self.root / "supervisor.lock"

    @property
    def supervisor_holder(self) -> Path:
        return self.root / "supervisor.json"  # who holds supervisor.lock (written under the lock)

    @property
    def history(self) -> Path:
        return self.root / "history"

    @property
    def routes(self) -> Path:
        return self.root / "routes"

    @property
    def slots(self) -> Path:
        return self.root / "slots"  # S08: one record per serving worker (case, port)

    @property
    def slots_lock(self) -> Path:
        return self.root / "slots.lock"

    @property
    def home(self) -> Path:
        return self.root / "home"  # private HOME of the runtime children

    @property
    def logs(self) -> Path:
        return self.paths.logs / "runtime"

    def ensure(self) -> RuntimeLayout:
        for d in (self.root, self.history, self.routes, self.slots, self.home, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        return self


def layout(paths: FactoryPaths) -> RuntimeLayout:
    return RuntimeLayout(paths)


def atomic_write_text(path: Path, text: str) -> None:
    """Write a whole file so readers see the old or the new content, never a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_manifest(paths: FactoryPaths) -> RuntimeManifest | None:
    path = layout(paths).manifest
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ManifestError(f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        return RuntimeManifest.model_validate(json.loads(text))
    except ValueError as exc:
        raise ManifestError(f"{path} is not a valid runtime manifest; nothing was touched") from exc


def write_manifest(paths: FactoryPaths, manifest: RuntimeManifest) -> None:
    lay = layout(paths).ensure()
    with FileLock(str(lay.manifest_lock), timeout=30):
        atomic_write_text(lay.manifest, json.dumps(manifest.model_dump(mode="json"), indent=1) + "\n")


def archive_manifest(paths: FactoryPaths, manifest: RuntimeManifest) -> None:
    """Keep a finished run's manifest under `history/` (the newest `HISTORY_KEEP`)."""
    lay = layout(paths).ensure()
    atomic_write_text(
        lay.history / f"{manifest.run_id}.json", json.dumps(manifest.model_dump(mode="json"), indent=1) + "\n"
    )
    old = sorted(lay.history.glob("run-*.json"), key=lambda p: p.stat().st_mtime)
    for p in old[:-HISTORY_KEEP]:
        p.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- ownership


def _environ(p: psutil.Process) -> dict[str, str] | None:
    try:
        return p.environ()
    except psutil.Error:
        return None


def _same_path(value: str | None, expected: Path) -> bool:
    if not value:
        return False
    try:
        return Path(value).resolve() == expected.resolve()
    except (OSError, RuntimeError):
        return False


def mlflow_home(root: Path) -> Path:
    """The private HOME the R01 server runs with (`tracking.server.server_env`)."""
    return mlflow_layout(FactoryPaths(root).mlflow).home


def in_project(env: dict[str, str], token_env: str, root: Path) -> bool:
    """The environment belongs to a process of the project at `root`: a runtime child's project
    root, or (for the MLflow server, which gets no project root) its private HOME under the project."""
    if token_env == MLFLOW_TOKEN_ENV:
        return _same_path(env.get("HOME"), mlflow_home(root))
    return _same_path(env.get(ROOT_ENV), root)


def carries(p: psutil.Process, token_env: str, token: str, root: Path) -> bool:
    env = _environ(p)
    return env is not None and env.get(token_env) == token and in_project(env, token_env, root)


def same_process(p: psutil.Process, create_time: float) -> bool:
    try:
        return (
            abs(p.create_time() - create_time) <= CREATE_TIME_TOLERANCE_S
            and p.status() != psutil.STATUS_ZOMBIE
        )
    except psutil.Error:
        return False


def ownership(entry: ProcessEntry, root: Path) -> Ownership:
    """`owned` (pid, start time, token and project match), `foreign` (all but the project: a copied
    manifest), `not_owned` (alive, but another start time or token) or `gone`."""
    try:
        p = psutil.Process(entry.pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return "gone"
    except psutil.Error:
        return "gone"
    if not same_process(p, entry.create_time):
        return "not_owned"
    env = _environ(p)
    if env is None or env.get(entry.token_env) != entry.token:
        return "not_owned"
    return "owned" if in_project(env, entry.token_env, root) else "foreign"


def is_owned(entry: ProcessEntry, root: Path) -> bool:
    return ownership(entry, root) == "owned"


def owned_processes(entry: ProcessEntry, root: Path) -> list[psutil.Process]:
    """The leader and its descendants that carry the token in this project. If the leader is gone,
    the members of its process group that still do. Nothing else is ever returned."""
    out: list[psutil.Process] = []
    if is_owned(entry, root):
        leader = psutil.Process(entry.pid)
        out.append(leader)
        with contextlib.suppress(psutil.Error):
            out += [
                c for c in leader.children(recursive=True) if carries(c, entry.token_env, entry.token, root)
            ]
        return out
    for p in psutil.process_iter():
        try:
            if os.getpgid(p.pid) == entry.pid and carries(p, entry.token_env, entry.token, root):
                out.append(p)
        except (OSError, psutil.Error):
            continue
    return out


def token_holders(token: str, root: Path, token_env: str = TOKEN_ENV) -> list[psutil.Process]:
    """Every process of this user that carries the token *in this project* (a sweep after a stop)."""
    uid = os.getuid()
    me = os.getpid()
    out: list[psutil.Process] = []
    for p in psutil.process_iter():
        try:
            if p.pid == me or p.uids().real != uid or p.status() == psutil.STATUS_ZOMBIE:
                continue
            if carries(p, token_env, token, root):
                out.append(p)
        except psutil.Error:
            continue
    return out


def listening(entry: ProcessEntry, root: Path) -> bool:
    """The entry's own processes hold the listening socket on 127.0.0.1:<port>."""
    for p in owned_processes(entry, root):
        try:
            conns = p.net_connections(kind="inet")
        except psutil.Error:
            continue
        for c in conns:
            if (
                c.status == psutil.CONN_LISTEN
                and c.laddr  # ty: ignore[redundant-condition]  # psutil gives an empty tuple for an unbound socket
                and (c.laddr.ip, c.laddr.port) == ("127.0.0.1", entry.port)
            ):
                return True
    return False


def pid_state(pid: int, create_time: float) -> Literal["same", "reused", "gone"]:
    """`gone` (no such process, or a zombie), `same` (same start time) or `reused` (another one)."""
    try:
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return "gone"
    except psutil.Error:
        return "gone"
    return "same" if same_process(p, create_time) else "reused"


# ----------------------------------------------------------------------------- the supervisor


@dataclass(frozen=True)
class Holder:
    pid: int
    create_time: float
    token: str
    run_id: str


def write_holder(paths: FactoryPaths, holder: Holder) -> None:
    """Called by the supervisor while it holds `supervisor.lock`."""
    lay = layout(paths).ensure()
    atomic_write_text(lay.supervisor_holder, json.dumps(holder.__dict__, sort_keys=True) + "\n")


def read_holder(paths: FactoryPaths) -> Holder | None:
    try:
        data = json.loads(layout(paths).supervisor_holder.read_text(encoding="utf-8"))
        return Holder(int(data["pid"]), float(data["create_time"]), str(data["token"]), str(data["run_id"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def remove_holder(paths: FactoryPaths, holder: Holder) -> None:
    if read_holder(paths) == holder:
        layout(paths).supervisor_holder.unlink(missing_ok=True)


def has_open(p: psutil.Process, path: Path) -> bool:
    want = path.resolve()
    try:
        return any(Path(f.path) == want for f in p.open_files())
    except (psutil.Error, OSError):
        return False


def supervisor_alive(paths: FactoryPaths, manifest: RuntimeManifest) -> bool:
    """The recorded supervisor runs this project's runtime: the holder record names its pid, start
    time and run token, the process is alive with that start time, and it has *this project's*
    `supervisor.lock` open (a copied or forged record names a process that does not)."""
    holder = read_holder(paths)
    sup = manifest.supervisor
    if holder is None or (holder.pid, holder.token) != (sup.pid, manifest.token):
        return False
    if abs(holder.create_time - sup.create_time) > CREATE_TIME_TOLERANCE_S:
        return False
    try:
        p = psutil.Process(sup.pid)
    except psutil.Error:
        return False
    return same_process(p, sup.create_time) and has_open(p, layout(paths).supervisor_lock)


# ----------------------------------------------------------------------------- stop


def _running(procs: Iterable[psutil.Process]) -> list[psutil.Process]:
    """Those still running: a zombie (exited, not reaped by its parent yet) has ended."""
    out: list[psutil.Process] = []
    for p in procs:
        try:
            if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                out.append(p)
        except psutil.Error:
            continue
    return out


def wait_ended(procs: Iterable[psutil.Process], timeout: float) -> list[psutil.Process]:
    """Wait up to `timeout` until every process ended; returns those still running. Unlike
    `psutil.wait_procs` it never waits for a parent to reap: a worker the release controller
    started (its parent) can be stopped by the supervisor or `make stop` without waiting for it."""
    deadline = time.monotonic() + timeout
    alive = _running(procs)
    while alive and time.monotonic() < deadline:
        time.sleep(0.05)
        alive = _running(alive)
    return alive


def _signal(entry: ProcessEntry, root: Path, procs: list[psutil.Process], sig: int) -> None:
    if is_owned(entry, root):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if os.getpgid(entry.pid) == entry.pid:
                os.killpg(entry.pid, sig)  # the group created by start_new_session
                return
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.send_signal(sig)


def terminate(
    entry: ProcessEntry,
    root: Path,
    grace_s: float,
    popen: subprocess.Popen[bytes] | None = None,
    *,
    on_signal: Callable[[str], None] | None = None,
) -> End:
    """SIGTERM the entry's processes, wait `grace_s`, then SIGKILL what is left.

    Returns `stopped` (ours, signalled), `gone` (nothing alive), `foreign` (another project's process:
    left untouched) or `not_owned` (the pid is alive but is not ours: left untouched). Our own child
    (`popen`) is reaped through `Popen.wait`."""
    procs = owned_processes(entry, root)
    if not procs:
        if popen is not None:
            with contextlib.suppress(Exception):
                popen.wait(timeout=1)
        state = ownership(entry, root)
        return "gone" if state == "gone" else "foreign" if state == "foreign" else "not_owned"
    if on_signal is not None:
        on_signal(f"{entry.role}: SIGTERM")
    _signal(entry, root, procs, signal.SIGTERM)
    leader_alive = False
    if popen is not None:
        try:
            popen.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            leader_alive = True
        others = [p for p in procs if p.pid != popen.pid]
        alive = wait_ended(others, 0.5 if not leader_alive else 0.1)
    else:
        alive = wait_ended(procs, grace_s)
    if alive or leader_alive:
        if on_signal is not None:
            on_signal(f"{entry.role}: SIGKILL after {grace_s:g}s")
        targets = list(alive)
        if leader_alive:
            with contextlib.suppress(psutil.Error):
                targets.append(psutil.Process(entry.pid))
        _signal(entry, root, targets, signal.SIGKILL)
        wait_ended(alive, 10)
        if popen is not None:
            with contextlib.suppress(Exception):
                popen.wait(timeout=10)
    return "stopped"


def kill_token_holders(
    token: str, root: Path, grace_s: float = 5.0, *, spare: Iterable[int] = ()
) -> list[int]:
    """SIGTERM, then SIGKILL, every process of this project that carries the run's token, except
    the pids in `spare` (slot workers of that run that are adopted, S08)."""
    keep = set(spare)
    procs = [p for p in token_holders(token, root) if p.pid not in keep]
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.terminate()
    alive = wait_ended(procs, grace_s)
    for p in alive:
        with contextlib.suppress(psutil.Error):
            p.kill()
    wait_ended(alive, 5)
    return [p.pid for p in procs]


# ----------------------------------------------------------------------------- slot registry (S08)


class SlotHeld(RuntimeError):
    """The slot's port is recorded for a slot whose worker runs or may still be spawning (or for
    another project's worker): its record is never overwritten."""


class SlotRecord(FactoryModel):
    """One serving worker of a case on one port (see the module docstring). `process` is None
    while the spawn is only intended (the starter writes the record before it spawns). The token
    is always a runtime ownership token (`FACTORY_RUNTIME_TOKEN`, 32 hex): a record can never name
    a job's, MLflow's or any other environment marker."""

    schema_version: Literal["factory.runtime.slot/v1"] = "factory.runtime.slot/v1"
    case: RecordCaseId
    port: Port
    candidate: Digest
    token_env: Literal["FACTORY_RUNTIME_TOKEN"]
    token: Token
    started_by: SlotStarter
    run_id: Identifier | None = None  # the supervisor run that started it (supervisor slots)
    log: str | None = None  # project-relative
    intended_at: UtcDateTime
    process: ProcessEntry | None = None
    stop_requested_at: UtcDateTime | None = None

    @model_validator(mode="after")
    def _process_is_this_slot(self) -> SlotRecord:
        p = self.process
        if p is not None and (
            p.role != "worker"
            or p.port != self.port
            or p.token_env != self.token_env
            or p.token != self.token
            or (p.candidate is not None and p.candidate != self.candidate)
        ):
            raise ValueError("the recorded process is not this slot's worker (role, port, token, candidate)")
        return self

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def entry(self, p: psutil.Process) -> ProcessEntry:
        """The process entry of this slot's worker `p` (found by its token)."""
        return ProcessEntry(
            role="worker",
            pid=p.pid,
            create_time=p.create_time(),
            port=self.port,
            url=self.url,
            token_env=self.token_env,
            token=self.token,
            log=self.log,
            started_at=self.intended_at,
            candidate=self.candidate,
            started_by=self.started_by,
        )


def slot_path(paths: FactoryPaths, case: str, port: int) -> Path:
    if case not in CASES:
        raise ValueError(f"unknown case {case!r}")
    return layout(paths).slots / f"{case}-{int(port)}.json"


def _parse_slot(path: Path) -> SlotRecord | None:
    """A record whose content is valid *and* names the case and port of its file name."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    record: SlotRecord | None = None
    try:
        record = SlotRecord.model_validate(data)
    except ValueError:
        try:  # a record written before S08: the bare process entry of a release-controller slot
            entry = ProcessEntry.model_validate(data)
            if entry.candidate is not None:
                record = SlotRecord(
                    case=path.stem.rsplit("-", 1)[0],  # ty: ignore[invalid-argument-type]
                    port=entry.port,
                    candidate=entry.candidate,
                    token_env=entry.token_env,  # ty: ignore[invalid-argument-type]
                    token=entry.token,
                    started_by="release-controller",
                    log=entry.log,
                    intended_at=entry.started_at,
                    process=entry.model_copy(update={"started_by": "release-controller"}),
                )
        except ValueError:
            return None
    if record is None or path.name != f"{record.case}-{record.port}.json":
        return None
    return record


def read_slot(paths: FactoryPaths, case: str, port: int) -> SlotRecord | None:
    """The record of the slot (None if there is none, or it cannot be read or is not valid for
    its file: then nothing is adopted or signalled because of it)."""
    return _parse_slot(slot_path(paths, case, port))


def slot_records(paths: FactoryPaths, case: str | None = None) -> list[SlotRecord]:
    """Every readable, valid slot record (of one case), by case and port."""
    d = layout(paths).slots
    if not d.is_dir():
        return []
    out = [r for r in (_parse_slot(p) for p in sorted(d.glob("*.json"))) if r is not None]
    return sorted((r for r in out if case is None or r.case == case), key=lambda r: (r.case, r.port))


def _slots_lock(paths: FactoryPaths) -> FileLock:
    return FileLock(str(layout(paths).ensure().slots_lock), timeout=30)


def _write(paths: FactoryPaths, record: SlotRecord) -> None:
    atomic_write_text(slot_path(paths, record.case, record.port), record.model_dump_json(indent=1) + "\n")


def write_slot(paths: FactoryPaths, record: SlotRecord) -> None:
    """Write (or replace) the record unconditionally. Starters use `claim_slot`; this is for
    tests and repair only."""
    with _slots_lock(paths):
        _write(paths, record)


def claim_slot(paths: FactoryPaths, record: SlotRecord) -> SlotRecord:
    """Write the record of a slot about to start (compare-and-set under `slots.lock`): only if the
    port has no record, or its slot's worker is gone (or the pid was reused). A record whose
    worker runs, may still be spawning, or belongs to another project raises SlotHeld and stays
    as it is - two starters never both believe they own a port."""
    with _slots_lock(paths):
        current = read_slot(paths, record.case, record.port)
        if current is not None:
            state, _entry = slot_process(paths, current)
            if state in ("owned", "starting", "foreign"):
                raise SlotHeld(
                    f"port {record.port} is recorded for another {record.case} slot ({current.started_by}, "
                    f"{state}); its record was not changed"
                )
        _write(paths, record)
    return record


def update_slot(paths: FactoryPaths, record: SlotRecord, **fields: Any) -> SlotRecord | None:
    """Rewrite the slot's record with `fields` if it is still the record of the same slot (same
    token); None if another slot replaced it or it was removed."""
    with _slots_lock(paths):
        current = read_slot(paths, record.case, record.port)
        if current is None or current.token != record.token:
            return None
        new = SlotRecord.model_validate({**current.model_dump(mode="python"), **fields})
        _write(paths, new)
        return new


def remove_slot(paths: FactoryPaths, record: SlotRecord) -> bool:
    """Remove the slot's record if it is still the record of the same slot (same token)."""
    with _slots_lock(paths):
        current = read_slot(paths, record.case, record.port)
        if current is None or current.token != record.token:
            return False
        slot_path(paths, record.case, record.port).unlink(missing_ok=True)
        return True


ROLE_MODULES: dict[str, str] = {
    "review": "mlops_factory.runtime.review",
    "router": "mlops_factory.runtime.router",
    "worker": "mlops_factory.serving.worker",
}


def module_args(p: psutil.Process, module: str) -> list[str] | None:
    """The arguments of `p` if it runs `python [interpreter options] -m <module> ...`, else None
    (`-c` programs and anything else are not it)."""
    try:
        cmd = p.cmdline()
    except psutil.Error:
        return None
    for i in range(1, len(cmd) - 1):
        if cmd[i] == "-m":
            before = cmd[1:i]
            if cmd[i + 1] == module and all(a.startswith("-") and a != "-c" for a in before):
                return cmd[i + 2 :]
            return None
        if not cmd[i].startswith("-") or cmd[i] == "-c":
            return None
    return None


def _option(args: list[str], name: str) -> str | None:
    for i, a in enumerate(args[:-1]):
        if a == name:
            return args[i + 1]
    return None


def is_slot_worker(p: psutil.Process, port: int, candidate: str | None) -> bool:
    """`p` is a serving worker for `candidate` on `port` (its command line, as both starters run it)."""
    args = module_args(p, ROLE_MODULES["worker"])
    if args is None or _option(args, "--port") != str(port):
        return False
    return candidate is None or _option(args, "--candidate") == candidate


def slot_entry_owned(entry: ProcessEntry, root: Path) -> bool:
    """A slot worker entry (of the manifest) is ours: owned (pid, start time, token, project), its
    token is a runtime token, and it is the serving worker of its candidate on its port."""
    if entry.token_env != TOKEN_ENV or not is_owned(entry, root):
        return False
    try:
        return is_slot_worker(psutil.Process(entry.pid), entry.port, entry.candidate)
    except psutil.Error:
        return False


def slot_process(paths: FactoryPaths, record: SlotRecord) -> tuple[SlotState, ProcessEntry | None]:
    """Whose is the slot's worker now: `owned` (with its entry), `foreign`, `not_owned`, `gone`, or
    `starting` (an intent whose worker is not found yet and that may still be spawning).

    A recorded process is judged by `ownership` *and* must be the serving worker of the record's
    candidate on the record's port (else `not_owned`: never signalled, never adopted). An intent
    (no pid recorded: its starter ended between the spawn and the record) is resolved by its
    token: the session leader of this project that carries the slot's token and is that worker."""
    root = paths.root
    if record.process is not None:
        state = ownership(record.process, root)
        if state != "owned":
            return state, None
        try:
            ok = is_slot_worker(psutil.Process(record.process.pid), record.port, record.candidate)
        except psutil.Error:
            return "gone", None
        return ("owned", record.process) if ok else ("not_owned", None)
    for p in token_holders(record.token, root, record.token_env):
        try:
            if os.getpgid(p.pid) == p.pid and is_slot_worker(p, record.port, record.candidate):
                return "owned", record.entry(p)
        except (OSError, psutil.Error):
            continue
    young = (now() - record.intended_at).total_seconds() < INTENT_GRACE_S
    return ("starting" if young else "gone"), None


def complete_slot(paths: FactoryPaths, record: SlotRecord, entry: ProcessEntry) -> SlotRecord:
    """Record the worker found for an intent (unless the record changed meanwhile)."""
    if record.process is not None:
        return record
    done = update_slot(paths, record, process=entry)
    return done if done is not None else record.model_copy(update={"process": entry})


def stop_slot(
    paths: FactoryPaths,
    record: SlotRecord,
    grace_s: float,
    popen: subprocess.Popen[bytes] | None = None,
    *,
    on_signal: Callable[[str], None] | None = None,
) -> End | Literal["starting"]:
    """Stop the slot's worker if it is provably ours and remove its record (also when its worker
    is gone). The record is marked first (`stop_requested_at`), so the supervisor sees a retired
    worker, not a crashed one. Another project's or a reused pid's process, or a process that is
    not the slot's serving worker, is never signalled and its record is left as it is."""
    state, entry = slot_process(paths, record)
    if state == "starting":
        return "starting"
    if state in ("foreign", "not_owned"):
        return state
    marked = update_slot(paths, record, stop_requested_at=now())
    if entry is None:
        if popen is not None:
            with contextlib.suppress(Exception):
                popen.wait(timeout=1)
        end: End = "gone"
    else:
        end = terminate(entry, paths.root, grace_s, popen, on_signal=on_signal)
    if end in ("stopped", "gone"):
        remove_slot(paths, marked or record)
    return end
