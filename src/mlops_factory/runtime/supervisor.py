"""Local runtime supervisor (S04): `make demo` starts it, `make stop` stops it.

    python -m mlops_factory.runtime.supervisor start [--case anomaly] [--profile lite] [--no-mlflow]
        [--mlflow-port 5001] [--review-port 8200] [--worker-port 8101] [--router-port 8000]
        [--ready-timeout-s 300] [--grace-s 15] [--poll-s 2]
    python -m mlops_factory.runtime.supervisor stop [--timeout-s 120]
    python -m mlops_factory.runtime.supervisor restart [start options]
    python -m mlops_factory.runtime.supervisor status

Start (the supervisor stays in the foreground and owns what it starts):
1. Refuse, before anything starts: a second start of this project (`supervisor.lock`; the holder
   writes `supervisor.json` while it holds it), processes an earlier run of this project left running,
   a manifest copied from another project whose processes still run (nothing is touched), the kill
   switch (`factory stop`; cleared by `factory resume`), equal ports, and busy ports (whatever holds a
   busy port is never touched).
2. MLflow (the R01 server; skipped with --no-mlflow; a factory server of this project that already
   runs on the port is used and left running) -> control/review (`runtime.review`) -> worker
   (`serving.worker`) -> router (`runtime.router`). Each starts only after the previous one is ready
   (MLflow `/health`, review `/livez`, worker `/readyz` for the candidate, router `/readyz` for the
   release and its generation) and is checked to be the process listening on its port. Every child
   runs in its own session with this run's ownership token and this project's root in its
   environment and is recorded in the runtime manifest (`runtime.manifest`) before it is waited for.
3. What is served: the case's recorded current release (a restart serves it again; no new release,
   no new permit; refused if its permit was revoked since, the candidate no longer verifies or the
   kill switch is set), else the newest permit that passes G03's `check_permit` against no current
   release. A permit is checked again after its worker is ready, immediately before the release is
   recorded (`runtime.releases`); if it was revoked or expired meanwhile, the worker is stopped and
   nothing is recorded. Without a servable release the run is `waiting_human`: it prints the review URL
   and how to resume, keeps MLflow and the review page up, starts no worker and no router, and
   deploys as soon as a permit is issued and passes the check. Waiting is never reported as a deploy.
   A stop request (signal or kill switch) seen before the worker starts or before the release is
   recorded ends the run without deploying.
4. The URLs are printed (one JSON line on stdout; progress goes to stderr) only when every service
   of the state is ready.

While it runs it watches its children and the kill switch. SIGINT, SIGTERM, SIGHUP, the kill switch
or `stop` stop the router, the worker, the review process and MLflow (only if this run spawned it),
in that order: SIGTERM to each process group, a grace period, SIGKILL; then every process of this
project that still carries the run token. The control DB (prediction records, budgets, release
records), the artifacts and MLflow's store are left as they are.

Slots and the release controller (S08, docs/dev/adr/0052-runtime-release-integration.md):
- Every serving worker of the case is a slot with a record (`runtime.manifest.SlotRecord`): the
  worker this run starts and the Blue/Green workers the release controller (S05) starts. The run
  adopts every live slot of its case into the runtime manifest (`slots`, refreshed while it runs)
  and stops them when it stops; the release controller retires and adopts slots under a running
  supervisor (also the worker this run started), and such an end is not a failure. A slot that ends
  on its own is recorded as `gone`; the run fails only if the route's worker stays gone longer than
  `--slot-grace-s` (the rollback window: a guard or a human may roll back meanwhile).
- At start, an earlier run of this project whose supervisor is gone (this run holds the lock) leaves
  its slot workers to be adopted - never started twice - and its other processes (review, router,
  MLflow it spawned, unrecorded holders of its token) are stopped first; only processes proven ours
  (pid, process start time, token, project) are touched. A route that names another release than
  the release record, or a release operation left by a controller that is gone, is handed to the
  release controller's `reconcile` before anything is served (the route converges to the record).
  The recorded release is then served by an adopted slot if one serves its candidate.

Exit codes: 0 stopped after running, 1 a service failed, 3 project boundary error, 64 usage,
73 busy (already running, busy port, a copied manifest or slot record), 75 stopped while
`waiting_human` (not a deploy), 77 kill switch active, 130 interrupted while starting.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any, Literal, TextIO
from urllib.parse import quote

import psutil
from filelock import FileLock, Timeout

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.cli.case_args import case_type
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.profiles import PROFILES, get_profile
from mlops_factory.runtime import releases
from mlops_factory.runtime.manifest import (
    ORDER,
    ROLE_MODULES,
    ROOT_ENV,
    TOKEN_ENV,
    End,
    Holder,
    ManifestError,
    ProcessEntry,
    Role,
    RuntimeManifest,
    ServedRelease,
    SlotHeld,
    SlotRecord,
    SupervisorEntry,
    Waiting,
    archive_manifest,
    claim_slot,
    complete_slot,
    in_project,
    is_owned,
    is_slot_worker,
    kill_token_holders,
    layout,
    listening,
    module_args,
    now,
    owned_processes,
    ownership,
    pid_state,
    read_holder,
    read_manifest,
    read_slot,
    remove_holder,
    remove_slot,
    same_process,
    slot_entry_owned,
    slot_path,
    slot_process,
    slot_records,
    stop_slot,
    supervisor_alive,
    terminate,
    token_holders,
    update_slot,
    write_holder,
    write_manifest,
)
from mlops_factory.tracking.env import NO_TELEMETRY, merge_no_proxy
from mlops_factory.tracking.server import port_in_use

LOOPBACK = "127.0.0.1"
EXIT_OK, EXIT_FAIL, EXIT_ROOT, EXIT_USAGE = 0, 1, 3, 64
EXIT_BUSY, EXIT_WAITING_HUMAN, EXIT_STOPPED, EXIT_INTERRUPTED = 73, 75, 77, 130
CHILD_PORT_IN_USE = 75  # serving.worker and runtime.router exit code for a port that is in use
ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "TMPDIR", "TZ")
STOP_FLAG = "stop"  # control/budget.py kill switch
DEFAULT_READY_TIMEOUT_S = 300.0  # the host can be heavily loaded (ADR-0003)
DEFAULT_GRACE_S = 15.0  # above the worker's graceful shutdown (inference timeout + 1 s)
DEFAULT_POLL_S = 2.0
DEFAULT_SLOT_GRACE_S = 30.0  # the anomaly deployment contract's initial rollback SLO
RECONCILE_RETRY_S = 1.0
MAX_REASON = 400


@dataclass(frozen=True)
class Ports:
    """Explicit loopback ports (docs/design/07-serving.md). `worker` is the Blue slot; `green` is
    the Green slot the release controller uses (S05) - the supervisor never binds it itself unless
    Blue is held by a slot serving another release (S08)."""

    mlflow: int = 5001
    review: int = 8200
    worker: int = 8101  # the Blue slot
    router: int = 8000
    green: int = 8102  # the Green slot

    def of(self, role: Role) -> int:
        port: int = getattr(self, role)
        return port

    @property
    def slots(self) -> tuple[int, int]:
        return (self.worker, self.green)


@dataclass(frozen=True)
class StartOptions:
    case: str = "anomaly_demo"
    profile: str = "lite"
    ports: Ports = field(default_factory=Ports)
    mlflow: bool = True
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S
    grace_s: float = DEFAULT_GRACE_S
    poll_s: float = DEFAULT_POLL_S
    slot_grace_s: float = DEFAULT_SLOT_GRACE_S

    @property
    def roles(self) -> tuple[Role, ...]:
        return ORDER if self.mlflow else tuple(r for r in ORDER if r != "mlflow")


@dataclass(frozen=True)
class Choice:
    """The release to serve."""

    candidate: str
    release_id: str
    route_generation: int
    source: Literal["recorded", "permit"]
    permit_id: str | None = None
    permit_digest: str | None = None
    evaluation_report: str | None = None
    target: Any = None  # the permit's ReleaseTarget (permit choices)


class StartFailure(RuntimeError):
    code = EXIT_FAIL


class PortBusy(StartFailure):
    """A port was taken after the preflight check (or a foreign server answers on it)."""

    code = EXIT_BUSY


class Refused(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class _Interrupt(BaseException):
    """Raised to end the start-up at once: by the signal handler while services start, and when a
    stop request is seen before a worker starts or a release is recorded."""


def http_get_json(port: int, path: str, timeout: float = 2.0) -> tuple[int, Any]:
    """GET http://127.0.0.1:<port><path> without proxies; (0, None) if nothing answers."""
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Host": f"{LOOPBACK}:{port}", "Accept": "application/json"})
        resp = conn.getresponse()
        data = resp.read(1 << 20)
        try:
            body = json.loads(data)
        except ValueError:
            body = None
        return resp.status, body
    except (OSError, http.client.HTTPException):
        return 0, None
    finally:
        conn.close()


def kill_switch_active(paths: FactoryPaths) -> bool:
    with Ledger(paths.control_db) as led:
        row = led.conn.execute("SELECT value FROM flags WHERE name=?", (STOP_FLAG,)).fetchone()
    stopped: bool = row is not None and row["value"] == "1"
    return stopped


def _clip(text: str) -> str:
    return text if len(text) <= MAX_REASON else text[: MAX_REASON - 3] + "..."


def _runs_runtime(p: psutil.Process) -> bool:
    """`p` runs one of the runtime's modules (review, router, serving worker)."""
    return any(module_args(p, m) is not None for m in ROLE_MODULES.values())


def _our_child(pid: int, create_time: float) -> bool:
    """This process spawned `pid` (it is our direct child) and it is the recorded process."""
    try:
        p = psutil.Process(pid)
        return p.ppid() == os.getpid() and same_process(p, create_time)
    except psutil.Error:
        return False


def project_mlflow(paths: FactoryPaths) -> Any:
    """The factory MLflow server of *this project* that runs now: `server.json` names it (pid, start
    time, token) and its private HOME is this project's. A copied `server.json` naming another
    project's server is not it."""
    from mlops_factory.tracking import server as srv

    handle = srv.read_state(paths.mlflow)
    if handle is None or not srv.is_owned(handle):
        return None
    try:
        env = psutil.Process(handle.pid).environ()
    except psutil.Error:
        return None
    return handle if in_project(env, srv.TOKEN_ENV, paths.root) else None


class Supervisor:
    def __init__(
        self,
        paths: FactoryPaths,
        opts: StartOptions,
        *,
        out: TextIO | None = None,
        err: TextIO | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.paths = paths
        self.root = paths.root
        self.opts = opts
        self.lay = layout(paths)
        self.profile = get_profile(opts.profile)
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self.clock = clock or (lambda: datetime.now(UTC))
        self.token = secrets.token_hex(16)
        self.run_id = "run-" + uuid.uuid4().hex[:16]
        self.children: dict[Role, subprocess.Popen[bytes]] = {}
        self.manifest: RuntimeManifest | None = None
        self.phase: Literal["init", "starting", "serving", "stopping"] = "init"
        self.stop_reason: str | None = None
        self.failure: str | None = None
        self.failure_code = EXIT_FAIL
        self.mlflow_started = False
        self._holder: Holder | None = None
        self._fingerprint: Any = None
        self._result: int | None = None
        self._serving_url: str | None = None  # the worker the route names when this run deployed
        self._unserved_since: float | None = None
        self._foreign_polls = 0  # consecutive polls that saw another process on the route's port
        self._known_workers: dict[int, ProcessEntry] = {}  # every slot worker this run adopted
        self.taken_over: dict[str, str] = {}  # what an earlier run of this project left: role -> end
        self._hold: tuple[Any, str, str] | None = None  # (release store, op id, token) while held
        self._last_beat = 0.0
        self._launcher: Any = None  # the ProcessLauncher of the in-run reconcile (its workers are reaped)

    # ------------------------------------------------------------------ output and state

    def say(self, message: str) -> None:
        print(f"runtime: {message}", file=self.err, flush=True)

    def emit(self, record: dict[str, Any]) -> None:
        print(json.dumps(record, sort_keys=True), file=self.out, flush=True)

    def _m(self) -> RuntimeManifest:
        if self.manifest is None:
            raise RuntimeError("the run has no manifest yet")
        return self.manifest

    def _save(self, **fields: Any) -> None:
        self.manifest = self._m().update(**fields)
        write_manifest(self.paths, self.manifest)

    def _save_entry(self, entry: ProcessEntry) -> None:
        self.manifest = self._m().with_entry(entry)
        write_manifest(self.paths, self.manifest)

    def _rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.paths.root.resolve()).as_posix()
        except ValueError:
            return str(path)

    def _tail(self, entry: ProcessEntry, lines: int = 20) -> str:
        if entry.log is None:
            return ""
        try:
            text = (self.paths.root / entry.log).read_text(errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def _urls(self) -> dict[str, str]:
        m = self._m()
        urls: dict[str, str] = {
            e.role: e.url for e in m.processes if e.ready_at is not None and e.end is None
        }
        if "worker" not in urls and self._serving_url is not None and m.state != "waiting_human":
            urls["worker"] = self._serving_url  # an adopted slot (S08)
        router = m.entry("router")
        if router is not None and "router" in urls:
            urls["predict"] = f"{router.url}/v1/{m.case}/predict"
        return urls

    # ------------------------------------------------------------------ run

    def run(self) -> int:
        self.lay.ensure()
        lock = FileLock(str(self.lay.supervisor_lock), timeout=0)
        try:
            lock.acquire()
        except Timeout:
            return self._refuse(Refused(EXIT_BUSY, self._already_running()))
        try:
            me = psutil.Process()
            self._holder = Holder(me.pid, me.create_time(), self.token, self.run_id)
            write_holder(self.paths, self._holder)  # under the lock: `stop` recognises us by it
            try:
                self._preflight()
            except Refused as exc:
                return self._refuse(exc)
            previous = self._install_signals()
            try:
                return self._main()
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        finally:
            if self._holder is not None:
                remove_holder(self.paths, self._holder)
            lock.release()

    def _refuse(self, exc: Refused) -> int:
        self.say(str(exc))
        self.emit({"state": "refused", "exit_code": exc.code, "reason": str(exc), "case": self.opts.case})
        return exc.code

    def _already_running(self) -> str:
        holder = read_holder(self.paths)
        try:
            m = read_manifest(self.paths)
        except ManifestError:
            m = None
        who = f" (supervisor pid {holder.pid}, run {holder.run_id})" if holder else ""
        if m is not None and holder is not None and m.run_id == holder.run_id:
            who = f" (run {m.run_id}, supervisor pid {holder.pid}, state {m.state})"
        return f"the runtime of this project is already running{who}; stop it with `make stop` first"

    def _preflight(self) -> None:
        o = self.opts
        if o.case not in CASES:
            raise Refused(EXIT_USAGE, f"unknown case {o.case!r}")
        ports = {r: o.ports.of(r) for r in o.roles}
        every = [*ports.values(), o.ports.green]
        if any(not 1 <= p <= 65535 for p in every) or len(set(every)) != len(every):
            raise Refused(
                EXIT_USAGE,
                f"the ports must be distinct values 1-65535, got {ports} and green slot {o.ports.green}",
            )
        try:
            prev = read_manifest(self.paths)
        except ManifestError as exc:
            raise Refused(EXIT_BUSY, f"{exc}; check what runs and remove it") from exc
        # S08: the slot workers that run now (records of every case: a slot is never swept as a leftover)
        slots = [(r, *slot_process(self.paths, r)) for r in slot_records(self.paths)]
        foreign_slots = [r for r, state, _ in slots if state == "foreign" and r.case == o.case]
        foreign = [f"slot :{r.port}" for r in foreign_slots]
        files = [self._rel(slot_path(self.paths, r.case, r.port)) for r in foreign_slots]
        leftovers: list[ProcessEntry] = []  # owned runtime processes of an earlier run that are not slots
        recover: list[ProcessEntry] = []  # its owned workers without a slot record (adopted as slots)
        unexpected: list[ProcessEntry] = []  # owned, but not verifiably its runtime processes
        kept = [e for _, s, e in slots if s == "owned" and e is not None]
        slot_pids = {e.pid for e in kept}
        held: set[tuple[str, int]] = {(r.case, r.port) for r, s, _ in slots if s == "owned"}  # live records
        if prev is not None:
            entries = [e for e in prev.processes if e.managed] + [s for s in prev.slots if s.end is None]
            for e in entries:
                state = ownership(e, self.root)
                if state == "foreign":
                    foreign.insert(0, e.role)
                    files.insert(0, self._rel(self.lay.manifest))
                elif state == "owned" and e.pid not in slot_pids:
                    kind = self._leftover_kind(prev, e, held)
                    if kind == "slot":
                        recover.append(e)
                        slot_pids.add(e.pid)
                    elif kind == "service":
                        leftovers.append(e)
                    else:
                        unexpected.append(e)
        if foreign:
            run = prev.run_id if prev is not None else "slot records"
            raise Refused(
                EXIT_BUSY,
                f"the runtime manifest lists processes of another project that still run ({run}: "
                f"{', '.join(dict.fromkeys(foreign))}): it was copied with the project. Nothing was touched; "
                f"stop that runtime from its own project, or remove {' and '.join(dict.fromkeys(files))} "
                "in this copy",
            )
        if unexpected and prev is not None:
            raise Refused(
                EXIT_BUSY,
                f"processes of an earlier run ({prev.run_id}: {', '.join(e.role for e in unexpected)}) "
                "are still running and are not verifiably its runtime processes; stop them with "
                "`make stop` first",
            )
        if kill_switch_active(self.paths):
            raise Refused(
                EXIT_STOPPED,
                "the kill switch is active (`factory stop`); an operator clears it with `factory resume`",
            )
        existing = project_mlflow(self.paths) if o.mlflow else None
        if existing is not None and any(e.role == "mlflow" and e.pid == existing.pid for e in leftovers):
            existing = None  # spawned by the earlier run: stopped below and started again
        if existing is not None and existing.port != o.ports.mlflow:
            raise Refused(
                EXIT_BUSY,
                f"the factory MLflow server already runs on port {existing.port}; pass --mlflow-port "
                f"{existing.port} or stop it with `factory mlflow stop`",
            )
        ours = {e.port for e in [*leftovers, *recover]}  # stopped or adopted below
        ours |= {r.port for r, s, e in slots if s == "owned" and r.case == o.case}
        busy: list[str] = []
        for role, port in ports.items():
            if role == "mlflow" and existing is not None:
                continue  # this project's server: used and left running
            if port in ours:
                continue
            if port_in_use(LOOPBACK, port):
                busy.append(f"{role} port {port}")
        if busy:
            raise Refused(
                EXIT_BUSY,
                f"in use: {', '.join(busy)}; nothing was started and the process holding it was not touched",
            )
        if prev is not None:  # every refusal is behind us: only now is anything touched
            self._take_over(prev, leftovers, recover, spare=[*kept, *recover])
            archive_manifest(self.paths, prev)

    def _leftover_kind(
        self, prev: RuntimeManifest, e: ProcessEntry, held: set[tuple[str, int]]
    ) -> Literal["slot", "service"] | None:
        """What an owned process of an earlier run is, verified beyond its token (S08): `slot` (the
        serving worker of its candidate on its port, a runtime token, no live record on the port),
        `service` (its review or router: the run's token and module; its MLflow server: named by
        `server.json`), else None (it is not touched; the start is refused as in S04)."""
        from mlops_factory.tracking import server as srv

        try:
            p = psutil.Process(e.pid)
        except psutil.Error:
            return None
        if e.role == "mlflow":
            handle = srv.read_state(self.paths.mlflow)
            named = handle is not None and (handle.pid, handle.token) == (e.pid, e.token)
            return "service" if e.token_env == srv.TOKEN_ENV and named else None
        if e.token_env != TOKEN_ENV:
            return None
        if e.role == "worker":
            ok = (
                e.candidate is not None
                and len(e.token) == 32
                and all(c in "0123456789abcdef" for c in e.token)
                and (prev.case, e.port) not in held
                and is_slot_worker(p, e.port, e.candidate)
            )
            return "slot" if ok else None
        if e.token == prev.token and module_args(p, ROLE_MODULES[e.role]) is not None:
            return "service"
        return None

    def _take_over(
        self,
        prev: RuntimeManifest,
        leftovers: list[ProcessEntry],
        recover: list[ProcessEntry],
        *,
        spare: list[ProcessEntry],
    ) -> None:
        """What an earlier run of this project left running (its supervisor is gone: this run holds
        the lock). Its workers without a slot record get one (they are adopted, never started
        twice); its other processes - proven ours by pid, start time, token and project - and the
        unrecorded holders of its token are stopped. Slot workers of every case are spared."""
        for e in recover:
            assert e.candidate is not None
            try:
                claim_slot(
                    self.paths,
                    SlotRecord(
                        case=prev.case,
                        port=e.port,
                        candidate=e.candidate,
                        token_env=TOKEN_ENV,
                        token=e.token,
                        started_by=e.started_by or "supervisor",
                        run_id=prev.run_id,
                        log=e.log,
                        intended_at=e.started_at,
                        process=e.model_copy(update={"started_by": e.started_by or "supervisor"}),
                    ),
                )
            except SlotHeld as exc:
                self.say(f"slot :{e.port}: the worker of run {prev.run_id} is not adopted: {exc}")
                continue
            self.say(f"slot :{e.port}: the worker of run {prev.run_id} (pid {e.pid}) is kept and adopted")
        keep = {e.pid for e in spare}
        for e in spare:
            with contextlib.suppress(psutil.Error):
                keep |= {p.pid for p in owned_processes(e, self.root)}
        for e in sorted(leftovers, key=lambda x: -ORDER.index(x.role)):
            if e.role == "mlflow":
                end = _stop_recorded_mlflow(self.paths, e, self.opts.grace_s)
            else:
                end = terminate(e, self.root, self.opts.grace_s, on_signal=self.say)
            self.taken_over[e.role] = end
            self.say(f"{e.role}: {end} (left running by run {prev.run_id}, whose supervisor is gone)")
        # unrecorded children of that run (spawned, not yet recorded): only runtime modules
        others = {p.pid for p in token_holders(prev.token, self.root) if not _runs_runtime(p)}
        swept = kill_token_holders(prev.token, self.root, spare=keep | others)
        if swept:
            self.taken_over["unrecorded"] = f"{len(swept)} stopped"
            self.say(f"stopped {len(swept)} unrecorded process(es) carrying the token of run {prev.run_id}")

    def _install_signals(self) -> dict[int, Any]:
        if threading.current_thread() is not threading.main_thread():
            return {}
        return {
            sig: signal.signal(sig, self._on_signal) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        }

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        if self.stop_reason is None:
            self.stop_reason = signal.Signals(signum).name
        if self.phase == "starting":
            self.phase = "stopping"
            raise _Interrupt(signum)

    def _abort_if_stopping(self) -> None:
        """A stop request (a signal seen while not starting, or the kill switch) ends the start-up."""
        if self.stop_reason is None and kill_switch_active(self.paths):
            self.stop_reason = "kill switch"
        if self.stop_reason is not None:
            self.phase = "stopping"
            raise _Interrupt(0)

    def _main(self) -> int:
        try:
            self.phase = "starting"
            self._begin()
            if self.opts.mlflow:
                self._start_mlflow()
            self._start_review()
            self._converge_release()  # S08: a route that differs from the record goes to reconcile
            self._sync_slots()  # S08: adopt the slot workers that run now
            choice, reasons = self._select()
            if choice is None:
                self._wait_for_human(reasons)
            else:
                self._serve(choice)
            self._watch()
        except _Interrupt:
            pass
        except StartFailure as exc:
            self.failure = _clip(str(exc).splitlines()[0]) if str(exc) else "start failure"
            self.failure_code = exc.code
            self.say(f"failed: {exc}")
        except Exception as exc:  # noqa: BLE001 - whatever happened, no child may be left behind
            self.failure = _clip(f"unexpected {type(exc).__name__}: {exc}")
            self.say(f"failed: {self.failure}")
        while True:
            try:
                return self._shutdown()
            except _Interrupt:  # a signal in the instant before the shutdown marked itself
                continue

    def _begin(self) -> None:
        me = psutil.Process()
        t = now()
        o = self.opts
        self.manifest = RuntimeManifest(
            run_id=self.run_id,
            token=self.token,
            case=o.case,  # ty: ignore[invalid-argument-type]
            profile=o.profile,
            state="starting",
            mlflow=o.mlflow,
            ports={r: o.ports.of(r) for r in o.roles},
            green_port=o.ports.green,
            supervisor=SupervisorEntry(pid=me.pid, create_time=me.create_time(), started_at=t),
            started_at=t,
            updated_at=t,
        )
        write_manifest(self.paths, self.manifest)
        self.say(f"run {self.run_id}: starting {' -> '.join(o.roles)} for {o.case} (profile {o.profile})")

    # ------------------------------------------------------------------ services

    def _env(self) -> dict[str, str]:
        env = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
        env.update(self.profile.thread_env)
        env.update(NO_TELEMETRY)
        loopback = merge_no_proxy(None)
        env.update(
            {
                "HOME": str(self.lay.home),
                ROOT_ENV: str(self.paths.root),
                TOKEN_ENV: self.token,
                "HF_HUB_OFFLINE": "1",
                "NO_PROXY": loopback,
                "no_proxy": loopback,
            }
        )
        return env

    def _spawn(self, role: Role, argv: list[str], port: int, **extra: Any) -> ProcessEntry:
        if port_in_use(LOOPBACK, port):
            raise PortBusy(f"{role} port {port} was taken after the start checks; it was not touched")
        log_path = self.lay.logs / f"{role}.log"
        with log_path.open("ab") as log:
            log.write(f"--- {now().isoformat()} {self.run_id} {role} port {port}\n".encode())
            log.flush()
            proc = subprocess.Popen(
                argv,
                cwd=self.paths.root,
                env=self._env(),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # its own process group: a stop signals exactly this tree
            )
        self.children[role] = proc
        try:
            create_time = psutil.Process(proc.pid).create_time()
        except psutil.Error as exc:
            proc.wait()
            raise StartFailure(f"{role} exited at once (code {proc.returncode})") from exc
        entry = ProcessEntry(
            role=role,
            pid=proc.pid,
            create_time=create_time,
            port=port,
            url=f"http://{LOOPBACK}:{port}",
            token_env=TOKEN_ENV,
            token=self.token,
            log=self._rel(log_path),
            started_at=now(),
            **extra,
        )
        self._save_entry(entry)  # recorded before it is waited for: a crash now leaves it stoppable
        return entry

    def _await_ready(self, entry: ProcessEntry, path: str, check: Callable[[Any], bool]) -> ProcessEntry:
        proc = self.children[entry.role]
        deadline = time.monotonic() + self.opts.ready_timeout_s
        while True:
            rc = proc.poll()
            if rc is not None:
                kind = PortBusy if rc == CHILD_PORT_IN_USE else StartFailure
                raise kind(
                    f"{entry.role} exited with code {rc} before it was ready; log tail:\n{self._tail(entry)}"
                )
            status, body = http_get_json(entry.port, path)
            if status == 200 and check(body):
                if not listening(entry, self.root):
                    raise PortBusy(f"{entry.role}: another process answered on port {entry.port}")
                ready = entry.model_copy(update={"ready_at": now()})
                self._save_entry(ready)
                self.say(f"{entry.role}: ready")
                return ready
            if time.monotonic() > deadline:
                waited = f"{self.opts.ready_timeout_s:g}s"
                raise StartFailure(f"{entry.role} not ready after {waited}; log tail:\n{self._tail(entry)}")
            self._beat()
            time.sleep(0.2)

    def _stop_child(self, role: Role) -> None:
        """Stop one child this run started (e.g. a worker whose release was not admitted)."""
        entry = self._m().entry(role)
        proc = self.children.pop(role, None)
        if entry is None or entry.end is not None:
            return
        end = terminate(entry, self.root, self.opts.grace_s, proc, on_signal=self.say)
        rc = proc.returncode if proc is not None else None
        self._save_entry(entry.model_copy(update={"stopped_at": now(), "end": end, "exit_code": rc}))
        if role == "worker":
            self._forget_own_slot(entry, end)

    def _forget_own_slot(self, entry: ProcessEntry, end: str) -> None:
        """The worker this run started ended: its slot record goes, its manifest slot is ended."""
        rec = read_slot(self.paths, self.opts.case, entry.port)
        mine = rec is not None and rec.token == entry.token
        if mine and rec is not None and (rec.process is None or rec.process.pid == entry.pid):
            remove_slot(self.paths, rec)
        slot = self._m().slot(entry.port)
        if slot is not None and slot.pid == entry.pid and slot.end is None:
            self._save_slot(slot.model_copy(update={"stopped_at": now(), "end": end}))

    def _save_slot(self, entry: ProcessEntry) -> None:
        others = [s for s in self._m().slots if s.port != entry.port]
        self._save(slots=sorted([*others, entry], key=lambda s: s.port))

    def _start_mlflow(self) -> None:
        from mlops_factory.tracking import server as srv

        port = self.opts.ports.mlflow
        existing = project_mlflow(self.paths)
        if existing is not None:
            if existing.port != port:
                raise PortBusy(f"the factory MLflow server of this project runs on port {existing.port}")
            handle, managed = existing, False
            self.say("mlflow: using the factory MLflow server that already runs (it is left running)")
        else:
            before = srv.read_state(self.paths.mlflow)
            seen = None if before is None else (before.pid, before.create_time)
            self.say("mlflow: starting (this can take a while on a loaded machine)")
            self.mlflow_started = True  # set first: an interrupted start is cleaned up at shutdown
            try:
                handle = srv.start_server(
                    self.paths.mlflow, port=port, ready_timeout_s=self.opts.ready_timeout_s
                )
            except srv.PortInUse as exc:
                raise PortBusy(f"mlflow: {exc}") from exc
            except (srv.ServerError, srv.NotLoopback) as exc:
                raise StartFailure(f"mlflow: {exc}") from exc
            # managed only on evidence that this run spawned it: a new record, naming our own child
            managed = (handle.pid, handle.create_time) != seen and _our_child(handle.pid, handle.create_time)
            if not managed:
                if project_mlflow(self.paths) is None:
                    raise PortBusy(
                        "mlflow: the server that answered is not this project's; it was not touched"
                    )
                self.say("mlflow: another start of this project's server won the race; it is left running")
        entry = ProcessEntry(
            role="mlflow",
            pid=handle.pid,
            create_time=handle.create_time,
            port=handle.port,
            url=handle.url,
            token_env=srv.TOKEN_ENV,
            token=handle.token,
            managed=managed,
            log=self._rel(Path(handle.log)),
            started_at=datetime.fromisoformat(handle.started_at),
        )
        self._save_entry(entry)
        deadline = time.monotonic() + self.opts.ready_timeout_s
        while not srv.health(handle.host, handle.port):  # a borrowed server must answer too
            if time.monotonic() > deadline:
                raise StartFailure(f"mlflow: the server on port {port} is not healthy (left as it is)")
            time.sleep(0.5)
        self._save_entry(entry.model_copy(update={"ready_at": now()}))
        self.say("mlflow: ready")

    def _start_review(self) -> None:
        port = self.opts.ports.review
        argv = [sys.executable, "-I", "-m", "mlops_factory.runtime.review", "--port", str(port)]
        mlflow = self._m().entry("mlflow")
        if mlflow is not None:
            argv += ["--tracking-uri", mlflow.url]
        entry = self._spawn("review", argv, port)
        self._await_ready(entry, "/livez", lambda b: isinstance(b, dict) and b.get("status") == "ok")

    # ------------------------------------------------------------------ what to serve

    def _recorded_problems(self, rec: releases.ReleaseRecord, *, verify: bool) -> list[str]:
        """Why the recorded release may not be served again (none: serve it). An expired permit is not
        a reason: its deploy window ended after a successful deploy; revocation is."""
        from mlops_factory.approval.permits import PermitStore

        problems: list[str] = []
        if kill_switch_active(self.paths):
            problems.append("the kill switch is active: the recorded release is not served")
        store = PermitStore.open(self.paths)
        try:
            found = store.get(rec.permit_id)
            if found is None:
                problems.append(
                    f"the permit {rec.permit_id} of the recorded release {rec.release_id} is unknown"
                )
            elif store.is_revoked(rec.permit_id):
                problems.append(
                    f"the permit {rec.permit_id} of the recorded release {rec.release_id} was revoked; "
                    f"a human decides what serves {rec.case} now (rollback and new releases: S05)"
                )
        finally:
            store.close()
        if verify:
            from mlops_factory.lineage.freeze import verify_candidate

            checked = verify_candidate(self.paths, rec.candidate)
            if not checked.ok:
                problems.append(
                    "the candidate of the recorded release failed verification: "
                    + "; ".join(checked.problems[:3])
                )
        return [_clip(p) for p in problems]

    def _select(self) -> tuple[Choice | None, list[str]]:
        case = self.opts.case
        rec = releases.current_record(self.paths, case)
        if rec is not None:
            problems = self._recorded_problems(rec, verify=True)
            if problems:
                return None, problems
            choice = Choice(
                rec.candidate,
                rec.release_id,
                rec.route_generation,
                "recorded",
                rec.permit_id,
                rec.permit_digest,
                rec.evaluation_report,
            )
            return choice, []
        from mlops_factory.approval.permits import PermitStore

        store = PermitStore.open(self.paths)
        try:
            records = [r for r in reversed(store.records(case)) if not r.revoked]
        finally:
            store.close()
        t = self.clock()
        usable = [
            r
            for r in records
            if r.permit.expected_current_release is None and r.permit.issued_at <= t < r.permit.expires_at
        ]
        reasons: list[str] = []
        if not records:
            reasons.append(f"no release permit for {case} yet")
        elif not usable:
            reasons.append(
                f"no valid permit for a first release of {case} (expired, not yet valid or for a switch)"
            )
        for r in usable:
            p = r.permit
            choice = Choice(
                p.candidate,
                releases.release_id_for(p.candidate),
                0,
                "permit",
                p.permit_id,
                None,
                p.evaluation_report,
                p.target,
            )
            allowed, why, digest = self._check_permit(choice)
            if allowed:
                return replace(choice, permit_digest=digest), []
            reasons += why
        return None, reasons

    def _check_permit(self, choice: Choice) -> tuple[bool, list[str], str | None]:
        """G03's deploy-time check of a permit choice, now (audited either way)."""
        from mlops_factory.approval.permits import check_permit

        assert choice.permit_id is not None
        try:
            chk = check_permit(
                self.paths,
                choice.permit_id,
                candidate=choice.candidate,
                target=choice.target,
                current_release=releases.current_release(self.paths, self.opts.case),
                now=self.clock(),
                evaluation_report=choice.evaluation_report,
            )
        except Exception as exc:  # noqa: BLE001 - a failing check refuses the deploy
            return False, [f"permit {choice.permit_id}: the deploy check failed ({type(exc).__name__})"], None
        if chk.allowed:
            return True, [], chk.permit_digest
        why = f"permit {choice.permit_id} refused at the deploy check: " + "; ".join(chk.reasons[:3])
        return False, [_clip(why)], None

    def _reviewable_report(self) -> str | None:
        """The newest passing acceptance report of a candidate of this case."""
        from mlops_factory.canonical import is_digest
        from mlops_factory.interfaces.evaluation import load_report
        from mlops_factory.lineage.freeze import load_candidate

        store = self.paths.reports / "evaluation" / "reports"
        best: tuple[datetime, str] | None = None
        for f in sorted(store.glob("*.json")) if store.is_dir() else []:
            digest = "sha256:" + f.stem
            if not is_digest(digest):
                continue
            try:
                rep = load_report(self.paths, digest)
                if rep.verdict != "pass" or load_candidate(self.paths, rep.candidate).case != self.opts.case:
                    continue
            except Exception:  # noqa: BLE001, S112 - an unreadable report is not reviewable
                continue
            if best is None or rep.created_at > best[0]:
                best = (rep.created_at, digest)
        return None if best is None else best[1]

    def _permit_fingerprint(self) -> Any:
        from mlops_factory.approval.permits import PermitStore

        store = PermitStore.open(self.paths)
        try:
            permits = tuple((r.permit.permit_id, r.revoked) for r in store.records(self.opts.case))
        finally:
            store.close()
        return permits, releases.current_release(self.paths, self.opts.case)

    def _wait_for_human(self, reasons: list[str]) -> None:
        case = self.opts.case
        report = self._reviewable_report()
        if report is None:
            reasons = [
                *reasons,
                f"no passing acceptance report for {case} yet: run the pipeline, `factory candidate freeze` "
                "and `factory acceptance` first",
            ]
        review = self._m().entry("review")
        assert review is not None
        url = f"{review.url}/review?report={quote(report, safe=':')}" if report else f"{review.url}/"
        resume = (
            f"A human with an operator token reviews the candidate at {url} and issues a release permit "
            "there (or with `factory permit show` / `factory permit issue`). This run keeps waiting and "
            "deploys once the permit passes the deploy check. Stopping it (Ctrl-C or `make stop`) ends "
            f"the wait with exit code {EXIT_WAITING_HUMAN}; `make demo CASE={case}` resumes later."
        )
        self._save(state="waiting_human", waiting=Waiting(review_url=url, reasons=reasons))
        self._end_hold()
        self._fingerprint = self._permit_fingerprint()
        self.phase = "serving"
        self.emit(
            {
                "state": "waiting_human",
                "deployed": False,
                "run_id": self.run_id,
                "case": case,
                "review_url": url,
                "reasons": reasons,
                "resume": resume,
                "urls": self._urls(),
            }
        )
        self.say(f"waiting_human: no servable release for {case}; review at {url}")

    def _not_admitted(self, reasons: list[str]) -> None:
        """The release was not admitted after its worker started: stop the worker, wait for a human."""
        self._stop_child("worker")
        self.say("not deployed: " + "; ".join(reasons))
        self._wait_for_human(reasons)

    def _deploy(self, choice: Choice) -> None:
        self.phase = "starting"
        self._abort_if_stopping()  # a stop that arrived during the selection: never deploy
        case = self.opts.case
        source = (
            f"recorded release {choice.release_id}"
            if choice.source == "recorded"
            else f"permit {choice.permit_id}"
        )
        worker = self._adopted_worker(choice)
        if worker is None:
            intent = self._claim_own_slot(choice.candidate)
            port = intent.port
            self.say(f"worker: starting candidate {choice.candidate} ({source})")
            argv = [sys.executable, "-I", "-m", "mlops_factory.serving.worker"]
            argv += ["--candidate", choice.candidate, "--port", str(port)]
            try:
                worker = self._spawn(
                    "worker",
                    argv,
                    port,
                    candidate=choice.candidate,
                    release_id=choice.release_id,
                    started_by="supervisor",
                )
            except BaseException:
                remove_slot(self.paths, intent)  # nothing was started on it
                raise
            self._record_own_slot(intent, worker)
            worker = self._await_ready(
                worker,
                "/readyz",
                lambda b: (
                    isinstance(b, dict) and b.get("candidate") == choice.candidate and b.get("case") == case
                ),
            )
        self._serving_url = worker.url
        self._abort_if_stopping()  # a stop during warm-up: nothing is recorded
        if choice.source == "permit":
            # the same step as the write: a permit revoked or expired during warm-up is not recorded
            allowed, reasons, digest = self._check_permit(choice)
            if not allowed or digest is None:
                self._not_admitted(reasons or [f"permit {choice.permit_id} has no digest"])
                return
            assert choice.permit_id is not None
            try:
                releases.record_release(
                    self.paths,
                    case=case,
                    candidate=choice.candidate,
                    expected_current=None,
                    recorded_by="supervisor",
                    permit_id=choice.permit_id,
                    permit_digest=digest,
                    route_generation=choice.route_generation,
                    evaluation_report=choice.evaluation_report,
                    release_id=choice.release_id,
                )
            except (releases.ReleaseConflict, releases.ReleaseRefused) as exc:
                self._not_admitted([_clip(f"release not recorded: {exc}")])
                return
            self.say(f"release {choice.release_id} recorded for {case} (permit {choice.permit_id})")
        else:
            rec = releases.current_record(self.paths, case)
            if rec is None or rec.release_id != choice.release_id:
                problems = [f"the current release of {case} changed while the worker started"]
            else:
                problems = self._recorded_problems(rec, verify=False)
            if problems:
                self._not_admitted(problems)
                return
        route = self._publish_route(choice, worker)
        port = self.opts.ports.router
        argv = [
            sys.executable,
            "-I",
            "-m",
            "mlops_factory.runtime.router",
            "--case",
            case,
            "--port",
            str(port),
        ]
        router = self._spawn("router", argv, port, candidate=choice.candidate, release_id=choice.release_id)
        self._await_ready(
            router,
            "/readyz",
            lambda b: (
                isinstance(b, dict)
                and b.get("release_id") == choice.release_id
                and b.get("generation") == route.generation
            ),
        )
        served = ServedRelease(
            release_id=choice.release_id,
            candidate=choice.candidate,
            route_generation=route.generation,
            source=choice.source,
            permit_id=choice.permit_id,
        )
        self._save(state="running", waiting=None, release=served, announced_at=now())
        self._end_hold()  # S08: the release operation ends before the run announces it serves
        self.phase = "serving"
        self.emit(
            {
                "state": "running",
                "deployed": True,
                "run_id": self.run_id,
                "case": case,
                "release_id": choice.release_id,
                "candidate": choice.candidate,
                "route_generation": route.generation,
                "release_source": choice.source,
                "urls": self._urls(),
            }
        )
        self.say(f"running: {case} release {choice.release_id}; stop with Ctrl-C or `make stop`")

    def _serve(self, choice: Choice) -> None:
        """Deploy the choice. A recorded release is served under the case's release operation
        (`_release_lock`); if the record changed while the run waited for it, the choice is made
        again under the hold. A first release (from a permit) needs no hold."""
        if choice.source != "recorded":
            self._deploy(choice)
            return
        with self._release_lock():
            self._sync_slots()
            rec = releases.current_record(self.paths, self.opts.case)
            if rec is None or (rec.release_id, rec.candidate) != (choice.release_id, choice.candidate):
                again, reasons = self._select()
                if again is None:
                    self._wait_for_human(reasons)
                    return
                choice = again
            self._deploy(choice)

    def _adopted_worker(self, choice: Choice) -> ProcessEntry | None:
        """An adopted slot that serves the candidate (S08): it is used, never started twice. One the
        route names comes first; one that is still warming up is waited for."""
        from mlops_factory.runtime import router as rt

        case = self.opts.case
        found = [s for s in self._m().live_slots() if s.candidate == choice.candidate]
        if not found:
            return None
        with contextlib.suppress(rt.RouteError):
            route = rt.read_route(self.paths, case)
            if route is not None:
                found.sort(key=lambda s: s.url != route.upstream)
        deadline = time.monotonic() + self.opts.ready_timeout_s
        while True:
            for slot in found:
                if not is_owned(slot, self.root):
                    continue
                status, body = http_get_json(slot.port, "/readyz")
                ready = (
                    status == 200
                    and isinstance(body, dict)
                    and body.get("candidate") == choice.candidate
                    and body.get("case") == case
                )
                if ready and listening(slot, self.root):
                    self.say(
                        f"worker: the {slot.started_by or 'earlier'} slot on port {slot.port} (pid "
                        f"{slot.pid}) serves {choice.candidate}: adopted, not started again"
                    )
                    return slot
            if not any(is_owned(s, self.root) for s in found):
                return None
            if time.monotonic() > deadline:
                raise StartFailure(
                    f"the slot serving {choice.candidate} was not ready after {self.opts.ready_timeout_s:g}s"
                )
            self._abort_if_stopping()
            self._beat()
            time.sleep(0.2)

    def _worker_port(self) -> int:
        """Blue, unless an adopted slot serving another release holds it and Green is free (S08).
        A port held by anything else is refused by `_spawn` (never touched)."""
        blue, green = self.opts.ports.slots
        held = {s.port for s in self._m().live_slots()}
        return green if blue in held and green not in held else blue

    def _claim_own_slot(self, candidate: str) -> SlotRecord:
        """The record of the worker this run is about to start (S08), claimed before the spawn: a
        port recorded for a live or still spawning slot is never taken over (`claim_slot`); the
        other slot port is tried, else the start is busy (73) and nothing was touched."""
        first = self._worker_port()
        ports = [first, *(p for p in self.opts.ports.slots if p != first)]
        held: list[str] = []
        for port in ports:
            intent = SlotRecord(
                case=self.opts.case,  # ty: ignore[invalid-argument-type]
                port=port,
                candidate=candidate,
                token_env=TOKEN_ENV,
                token=self.token,
                started_by="supervisor",
                run_id=self.run_id,
                log=self._rel(self.lay.logs / "worker.log"),
                intended_at=now(),
            )
            try:
                return claim_slot(self.paths, intent)
            except SlotHeld as exc:
                held.append(str(exc))
        raise PortBusy("no slot port can be claimed: " + "; ".join(held))

    def _record_own_slot(self, intent: SlotRecord, worker: ProcessEntry) -> None:
        """The worker this run started is a slot too (S08): the release controller can retire it."""
        if update_slot(self.paths, intent, process=worker) is None:
            raise StartFailure(f"the slot record of port {worker.port} was replaced while the worker started")
        self._save_slot(worker)
        self._known_workers[worker.pid] = worker

    def _publish_route(self, choice: Choice, worker: ProcessEntry) -> Any:
        """The route of the release: kept as it is when it already names this release at this
        upstream; a new upstream for the same release is a new generation (releases it retains
        elsewhere are kept); a route naming another release was handed to the release
        controller's reconcile before (S08) - if it still does, the start fails."""
        from mlops_factory.runtime import router as rt  # httpx/uvicorn: only when a route is written

        case = self.opts.case
        try:
            current = rt.read_route(self.paths, case)
        except rt.RouteError as exc:
            raise StartFailure(f"route: {exc}") from exc
        if current is not None and (current.release_id, current.candidate) != (
            choice.release_id,
            choice.candidate,
        ):
            raise StartFailure(
                f"route {case} (generation {current.generation}) names release {current.release_id}, not "
                f"{choice.release_id}, and the release controller's reconcile did not converge it; "
                f"see `factory release status --case {case}`"
            )
        if current is not None and current.upstream == worker.url:
            return current
        generation = choice.route_generation if current is None else current.generation + 1
        retained = [] if current is None else [r for r in current.retained if r.upstream != worker.url]
        try:
            return rt.publish_route(
                self.paths,
                case=case,
                generation=generation,
                release_id=choice.release_id,
                candidate=choice.candidate,
                upstream=worker.url,
                expected_generation=None if current is None else current.generation,
                retained=retained,
            )
        except rt.RouteError as exc:
            raise StartFailure(f"route: {exc}") from exc

    # ------------------------------------------------------------------ slots, release controller (S08)

    def _release_controller(self) -> Any:
        from mlops_factory.release.controller import ControllerConfig, ReleaseController
        from mlops_factory.release.slots import ProcessLauncher

        router = self._m().entry("router")
        live_router = router is not None and router.end is None and router.ready_at is not None
        cfg = ControllerConfig(
            case=self.opts.case,
            ports=self.opts.ports.slots,
            router_url=router.url if live_router and router is not None else None,
            ready_timeout_s=self.opts.ready_timeout_s,
            grace_s=self.opts.grace_s,
        )
        if self._launcher is None:
            self._launcher = ProcessLauncher(self.paths, profile=self.opts.profile)
        return ReleaseController(self.paths, cfg, launcher=self._launcher, clock=self.clock)

    def _release_operation(self) -> tuple[bool, bool]:
        """(a release operation of the case is active, its owner is alive)."""
        from mlops_factory.release.store import ReleaseStore

        with ReleaseStore(self.paths) as store:
            op = store.active(self.opts.case)
        return (False, False) if op is None else (True, op.owner_alive())

    def _converge_release(self) -> None:
        """Before anything is served: a route that names another release than the release record,
        or a release operation whose controller is gone, goes to the release controller's
        `reconcile` (the route converges to the record; an unfinished deploy is undone and its
        worker stopped). A live operation is waited for only if the route differs - for as long as
        its owner is alive (its lease bounds a stalled owner); a stop request ends the wait."""
        from mlops_factory.runtime import router as rt

        case = self.opts.case
        attempts = 0
        while True:
            self._abort_if_stopping()
            rec = releases.current_record(self.paths, case)
            try:
                route = rt.read_route(self.paths, case)
            except rt.RouteError as exc:
                raise StartFailure(f"route: {exc}") from exc
            differs = rec is not None and route is not None and route.release_id != rec.release_id
            active, owner_alive = self._release_operation()
            if not differs and (not active or owner_alive):
                return
            if active and owner_alive:  # a controller is at work: wait for it, never interleave
                time.sleep(RECONCILE_RETRY_S)
                continue
            if attempts >= 3:
                raise StartFailure(
                    f"the release controller's reconcile did not make route {case} name the recorded "
                    "release; see `factory release status`"
                )
            attempts += 1
            why = "the route names another release than the record" if differs else "an abandoned operation"
            self.say(f"reconcile ({why}): handed to the release controller")
            for res in self._release_controller().reconcile():
                self.say(f"reconcile: {res.kind} {res.op_id or '-'} -> {res.state}")

    @contextlib.contextmanager
    def _release_lock(self) -> Generator[None]:
        """S08: while this run serves the case's recorded release (adopts or starts its worker,
        publishes the route, starts the router) it holds the case's release operation (kind
        `reconcile`, by the supervisor): a deploy, rollback or reconcile of another process is
        refused meanwhile (`ReleaseBusy`; a rollback waits for it instead, `ReleaseController`), and
        an operation that is live when the run gets here is waited for first - as long as its owner
        is alive, never failing the run on a slow deploy; a stop request ends the wait - and one
        whose controller is gone is handed to `reconcile`. Slots and the route are therefore never
        changed by both at once. Without a recorded release (the first release, from a permit)
        there is nothing to hold: a controller refuses every operation on a case without one."""
        from mlops_factory.release.store import ReleaseBusy, ReleaseStore, running
        from mlops_factory.runtime import router as rt

        case = self.opts.case
        rec = releases.current_record(self.paths, case)
        if rec is None:
            yield
            return
        store = ReleaseStore(self.paths)
        token = uuid.uuid4().hex
        told = False
        attempts = 0
        try:
            while True:
                self._abort_if_stopping()
                rec = releases.current_record(self.paths, case) or rec  # an operation may have moved it
                try:
                    route = rt.read_route(self.paths, case)
                except rt.RouteError:
                    route = None
                try:
                    op = store.begin(
                        case=case,
                        kind="reconcile",
                        candidate=rec.candidate,
                        to_release=rec.release_id,
                        from_release=None if route is None else route.release_id,
                        from_generation=None if route is None else route.generation,
                        permit_id=None,
                        token=token,
                        lease_s=60.0,
                        detail={
                            "by": "supervisor",
                            "run_id": self.run_id,
                            "why": "serve the recorded release",
                        },
                    )
                    break
                except ReleaseBusy as exc:
                    active = store.active(case)
                    if active is not None and not active.owner_alive() and attempts < 3:
                        attempts += 1  # its controller is gone: reconcile takes it over
                        for res in self._release_controller().reconcile():
                            self.say(f"reconcile: {res.kind} {res.op_id or '-'} -> {res.state}")
                        continue
                    if not told:
                        told = True
                        self.say(f"waiting for the live release operation to end: {exc}")
                    time.sleep(0.5)
            self._hold = (store, op.op_id, token)
            self._last_beat = time.monotonic()
            try:
                with running(token):
                    yield
            except BaseException as exc:
                self._end_hold("aborted", _clip(f"supervisor: {type(exc).__name__}: {exc}"))
                raise
            self._end_hold()
        finally:
            self._hold = None
            store.close()

    def _end_hold(self, state: str | None = None, reason: str | None = None) -> None:
        """End the held release operation (before the run announces its state): `completed` when
        the run serves the release, else `aborted` with the reason. If it cannot be ended, its lease
        is released so the next reconcile takes it over."""
        if self._hold is None:
            return
        store, op_id, token = self._hold
        self._hold = None
        m = self._m()
        detail: dict[str, Any] = {"state": m.state}
        if m.release is not None:
            detail.update(release=m.release.release_id, route_generation=m.release.route_generation)
        if state is None:
            state = "completed" if m.state == "running" else "aborted"
            reason = None if state == "completed" else f"not served: {m.state}"
        try:
            store.advance(op_id, token, state, reason=reason, detail=detail)
        except Exception:  # noqa: BLE001 - never left held
            with contextlib.suppress(Exception):
                store.release_lease(op_id, token, "supervisor: the operation could not be ended")

    def _beat(self) -> None:
        """Renew the held release operation's lease while a step waits (at most every second)."""
        if self._hold is None or time.monotonic() - self._last_beat < 1.0:
            return
        store, op_id, token = self._hold
        self._last_beat = time.monotonic()
        if not store.renew(op_id, token):
            raise StartFailure(f"the release operation {op_id} this run held was taken over")

    def _sync_slots(self) -> bool:
        """Adopt the live slots of the case into the manifest and drop those that ended (True if
        the manifest changed). An intent left by a crashed starter is completed when its worker
        is found by its token. A slot adopted earlier stays as long as its record is the same and
        its process is the same (pid and start time): it was verified when adopted and a running
        process's environment and command line do not change, so a failed probe never drops it."""
        m = self._m()
        live: list[ProcessEntry] = []
        for rec in slot_records(self.paths, self.opts.case):
            known = m.slot(rec.port)
            same = known is not None and known.end is None and known.token == rec.token
            if same and known is not None and pid_state(known.pid, known.create_time) == "same":
                live.append(known)
                continue
            state, entry = slot_process(self.paths, rec)
            if state != "owned" or entry is None:
                continue
            if rec.process is None:
                complete_slot(self.paths, rec, entry)
            adopted = entry.model_copy(
                update={
                    "started_by": rec.started_by,
                    "candidate": rec.candidate,
                    "release_id": releases.release_id_for(rec.candidate),
                    "managed": True,
                }
            )
            self._known_workers[adopted.pid] = adopted
            live.append(adopted)
        before = {(s.port, s.pid, s.token) for s in m.live_slots()}
        after = {(s.port, s.pid, s.token) for s in live}
        if before == after:
            return False
        for s in live:
            if (s.port, s.pid, s.token) not in before:
                self.say(f"slot :{s.port}: worker pid {s.pid} ({s.started_by}) adopted, {s.candidate}")
        for s in m.live_slots():
            if (s.port, s.pid, s.token) not in after:
                self.say(f"slot :{s.port}: worker pid {s.pid} ended")
        self._save(slots=sorted(live, key=lambda s: s.port))
        return True

    def _refresh_release(self) -> None:
        """The manifest names the release the record and the route agree on (it changes when the
        release controller deploys or rolls back)."""
        from mlops_factory.runtime import router as rt

        try:
            route = rt.read_route(self.paths, self.opts.case)
        except rt.RouteError:
            return
        rec = releases.current_record(self.paths, self.opts.case)
        if route is None or rec is None or route.release_id != rec.release_id:
            return
        cur = self._m().release
        if cur is not None and (cur.release_id, cur.route_generation) == (rec.release_id, route.generation):
            return
        self._save(
            release=ServedRelease(
                release_id=rec.release_id,
                candidate=rec.candidate,
                route_generation=route.generation,
                source="recorded",
                permit_id=rec.permit_id,
            )
        )

    def _route_unserved(self) -> bool:
        """True if the run must stop now. The route's port must be served by an owned slot worker of
        the route's candidate. If something else listens there on two consecutive polls (the worker
        is gone and another process took the port; a worker this run knew, found by its listening
        socket, is not "something else"), the run fails at once - the router is the first thing it
        stops - so the case's traffic is not answered under this release's name. If nothing
        listens, the run waits `slot_grace_s` for a rollback or reconcile, then fails."""
        from mlops_factory.runtime import router as rt

        try:
            route = rt.read_route(self.paths, self.opts.case)
        except rt.RouteError:
            route = None
        if route is None:
            self._unserved_since = None
            return False
        port = int(route.upstream.rsplit(":", 1)[1])
        served = any(s.port == port and s.candidate == route.candidate for s in self._m().live_slots())
        if served or self._own_listener(port, route.candidate):  # (an ownership probe may fail once)
            self._unserved_since = None
            self._foreign_polls = 0
            return False
        if port_in_use(LOOPBACK, port):
            self._foreign_polls += 1
            if self._foreign_polls < 2:  # seen on two consecutive polls before the run fails
                return False
            self.failure = (
                f"port {port}, which route {route.case} (generation {route.generation}) names for "
                f"{route.candidate}, is held by a process that is not the owned worker of that candidate; "
                "the router is stopped so the traffic does not reach it (that process was not touched)"
            )
            self.say(f"failed: {self.failure}")
            return True
        self._foreign_polls = 0
        if self._unserved_since is None:
            self._unserved_since = time.monotonic()
            self.say(
                f"the route's worker on port {port} is gone; waiting up to {self.opts.slot_grace_s:g}s "
                "for a rollback or reconcile (`factory release rollback|reconcile`)"
            )
            return False
        if time.monotonic() - self._unserved_since < self.opts.slot_grace_s:
            return False
        self.failure = (
            f"the worker the route names (port {port}) is gone and the route did not move within "
            f"{self.opts.slot_grace_s:g}s"
        )
        self.say(f"failed: {self.failure}")
        return True

    def _own_listener(self, port: int, candidate: str) -> bool:
        """The process listening on `port` is a slot worker of `candidate` this run knew (same pid
        and start time, found by its listening socket - no environment read): a failed ownership
        probe is not taken for another process."""
        m = self._m()
        everything = [*m.slots, *m.processes, *self._known_workers.values()]
        known = [e for e in everything if e.role == "worker" and e.port == port]
        for e in known:
            if e.candidate != candidate or pid_state(e.pid, e.create_time) != "same":
                continue
            try:
                conns = psutil.Process(e.pid).net_connections(kind="inet")
            except psutil.Error:
                continue
            if any(
                c.status == psutil.CONN_LISTEN and c.laddr and (c.laddr.ip, c.laddr.port) == (LOOPBACK, port)
                for c in conns
            ):
                return True
        return False

    def _ports_of_live_operation(self) -> set[int]:
        """The slot port a live release operation of another process works on (its worker)."""
        from mlops_factory.release.store import ReleaseStore

        try:
            with ReleaseStore(self.paths) as store:
                op = store.active(self.opts.case)
        except Exception:  # noqa: BLE001 - unknown: nothing is spared
            return set()
        if op is None or op.port is None or op.owner_pid == os.getpid() or not op.owner_alive():
            return set()
        return {op.port}

    def _worker_exited(self, rc: int) -> None:
        """The worker this run started ended: retired by the release controller (its record was
        removed, replaced or marked for a stop) or gone on its own. Neither stops the run."""
        self.children.pop("worker", None)
        entry = self._m().entry("worker")
        if entry is None or entry.end is not None:
            return
        rec = read_slot(self.paths, self.opts.case, entry.port)
        retired = (
            rec is None
            or rec.token != entry.token
            or rec.stop_requested_at is not None
            or (rec.process is not None and rec.process.pid != entry.pid)
        )
        end: End = "stopped" if retired else "gone"
        self._save_entry(entry.model_copy(update={"stopped_at": now(), "end": end, "exit_code": rc}))
        if retired:
            self.say(f"worker: pid {entry.pid} on port {entry.port} was retired by the release controller")
        else:
            self.say(f"worker: pid {entry.pid} on port {entry.port} exited unexpectedly with code {rc}")
        self._forget_own_slot(entry, end)

    def _stop_slots(self) -> dict[str, str]:
        """Stop every slot worker of the case (adopted ones too), and slots started after the last
        refresh; their records go. Only provably owned processes are signalled. When the run failed
        (no stop request), the worker of a live release operation of another process is left to
        that operation (`left_running`); `make stop` stops it."""
        ends: dict[str, str] = {}
        own = self._m().entry("worker")
        updated: list[ProcessEntry] = []
        # a run that failed (no stop request) leaves the worker of a live operation to its owner
        spare = self._ports_of_live_operation() if self.stop_reason is None else set()
        for s in self._m().slots:
            if s.end is not None:
                updated.append(s)
                continue
            if s.port in spare and not (own is not None and own.pid == s.pid):
                ends[str(s.port)] = "left_running"
                updated.append(s.model_copy(update={"end": "left_running"}))
                continue
            rec = read_slot(self.paths, self.opts.case, s.port)
            same = rec is not None and rec.token == s.token
            end: End
            if own is not None and own.pid == s.pid and own.end is not None:
                end = own.end
                if same and rec is not None:
                    remove_slot(self.paths, rec)
            elif same and rec is not None:
                got = stop_slot(self.paths, rec, self.opts.grace_s, self._popen_of(s.pid), on_signal=self.say)
                end = "gone" if got == "starting" else got
            elif slot_entry_owned(s, self.root):  # its record went, its worker is still ours
                end = terminate(s, self.root, self.opts.grace_s, self._popen_of(s.pid), on_signal=self.say)
            else:
                state = ownership(s, self.root)
                end = "not_owned" if state == "owned" else state
            ends[str(s.port)] = end
            updated.append(s.model_copy(update={"stopped_at": now(), "end": end}))
        for rec in slot_records(self.paths, self.opts.case):  # started after the last refresh
            if rec.port in spare or any(u.port == rec.port and u.token == rec.token for u in updated):
                continue
            found, entry = slot_process(self.paths, rec)
            if found != "owned" or entry is None:
                continue
            got = stop_slot(self.paths, rec, self.opts.grace_s, self._popen_of(entry.pid), on_signal=self.say)
            end = "gone" if got == "starting" else got
            ends[str(rec.port)] = end
            updated = [u for u in updated if u.port != rec.port]
            updated.append(entry.model_copy(update={"stopped_at": now(), "end": end, "managed": True}))
        if self.manifest is not None:
            self._save(slots=sorted(updated, key=lambda s: s.port))
        return ends

    def _popen_of(self, pid: int) -> subprocess.Popen[bytes] | None:
        """The Popen of a worker the in-run reconcile spawned (so stopping it also reaps it)."""
        if self._launcher is None:
            return None
        return next((s.popen for s in self._launcher.started if s.entry.pid == pid), None)

    # ------------------------------------------------------------------ watch and stop

    def _mlflow_alive(self) -> bool:
        entry = self._m().entry("mlflow")
        return entry is None or is_owned(entry, self.root)

    def _watch(self) -> None:
        self.phase = "serving"
        last = 0.0
        while self.stop_reason is None:
            for role, proc in list(self.children.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                if role == "worker":  # a slot: retired by the release controller, or gone (S08)
                    self._worker_exited(rc)
                    continue
                self.failure = f"{role} exited unexpectedly with code {rc}"
                self.say(f"failed: {self.failure}")
                return
            if time.monotonic() - last >= self.opts.poll_s:
                last = time.monotonic()
                if not self._mlflow_alive():
                    self.failure = "the MLflow server stopped unexpectedly"
                    self.say(f"failed: {self.failure}")
                    return
                if kill_switch_active(self.paths):
                    self.stop_reason = "kill switch"
                    return
                if self._launcher is not None:
                    self._launcher.reap()  # workers the in-run reconcile started, retired by others
                self._sync_slots()
                if self._m().state == "running":
                    self._refresh_release()
                    if self._route_unserved():
                        return
                if self._m().state == "waiting_human":
                    fingerprint = self._permit_fingerprint()
                    if fingerprint != self._fingerprint:
                        self._fingerprint = fingerprint
                        choice, reasons = self._select()  # (no hold: nothing changes unless it deploys)
                        if self.stop_reason is not None:
                            return  # a stop that arrived during the check: never deploy
                        if kill_switch_active(self.paths):
                            self.stop_reason = "kill switch"
                            return
                        if choice is not None:
                            self.say("a servable release passed its checks: deploying")
                            self._serve(choice)
                        else:
                            waiting = self._m().waiting
                            url = waiting.review_url if waiting else ""
                            self._save(waiting=Waiting(review_url=url, reasons=reasons))
                            self.say("still waiting_human: " + "; ".join(reasons))
            time.sleep(0.2)

    def _stop_mlflow(self) -> str | None:
        from mlops_factory.tracking import server as srv

        entry = self._m().entry("mlflow") if self.manifest else None
        if entry is not None and not entry.managed:
            self._save_entry(entry.model_copy(update={"end": "left_running"}))  # borrowed: never stopped
            return "left_running"
        if not self.mlflow_started:
            return None
        handle = srv.read_state(self.paths.mlflow)
        stopped = False
        if handle is not None and _our_child(handle.pid, handle.create_time):
            stopped = srv.stop_server(self.paths.mlflow, grace_s=self.opts.grace_s)
        # a start interrupted before the server recorded itself: our direct child with our store
        backend = srv.layout(self.paths.mlflow).backend_uri
        for child in psutil.Process().children():
            with contextlib.suppress(psutil.Error):
                if backend in child.cmdline():
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(10)
                    stopped = True
        if stopped:
            end = "stopped"
        elif handle is not None and srv.is_owned(handle):
            end = "left_running"  # a server this run did not spawn is never stopped by it
        else:
            end = "gone"
        if entry is not None:
            self._save_entry(entry.model_copy(update={"stopped_at": now(), "end": end}))
        return end

    def _shutdown(self) -> int:
        if self._result is not None:
            return self._result
        self.phase = "stopping"
        before = self.manifest.state if self.manifest is not None else "starting"
        ends: dict[str, str] = {}
        slot_ends: dict[str, str] = {}
        if self.manifest is not None:
            self._save(state="stopping")
            for role in reversed(ORDER):
                if role == "mlflow":
                    end = self._stop_mlflow()
                    if end is not None:
                        ends[role] = end
                    continue
                entry = self._m().entry(role)
                if entry is not None and entry.end is not None:  # stopped earlier in this run
                    ends[role] = entry.end
                elif entry is not None:
                    proc = self.children.get(role)
                    end = terminate(entry, self.root, self.opts.grace_s, proc, on_signal=self.say)
                    rc = proc.returncode if proc is not None else None
                    self._save_entry(
                        entry.model_copy(update={"stopped_at": now(), "end": end, "exit_code": rc})
                    )
                    ends[role] = end
                if role == "worker":  # S08: every slot worker of the case, adopted ones too
                    slot_ends = self._stop_slots()
        swept = kill_token_holders(self.token, self.root)  # anything of this run not recorded yet
        if swept:
            self.say(f"stopped {len(swept)} unrecorded process(es) carrying this run's token")
        launched = [] if self._launcher is None else [s.popen for s in self._launcher.started if s.popen]
        for proc in [*self.children.values(), *launched]:
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)
        if self.failure is not None:
            code, state = self.failure_code, "failed"
        elif before == "running":
            code, state = EXIT_OK, "stopped"
        elif before == "waiting_human":
            code, state = EXIT_WAITING_HUMAN, "stopped"
        else:
            code, state = EXIT_INTERRUPTED, "stopped"
        reason = self.failure or self.stop_reason or "stopped"
        if self.manifest is not None:
            self._save(state=state, reason=reason, stopped_at=now(), exit_code=code)
        self.emit(
            {
                "state": state,
                "previous_state": before,
                "exit_code": code,
                "reason": reason,
                "run_id": self.run_id,
                "case": self.opts.case,
                "stopped": ends,
                "slots": slot_ends,
            }
        )
        self.say(f"{state} ({reason}); exit code {code}")
        self._result = code
        return code


# ----------------------------------------------------------------------------- stop from outside


@dataclass
class StopReport:
    run_id: str | None
    supervisor: str  # none | stopped | killed | gone | not_owned | not_running
    processes: dict[str, str] = field(default_factory=dict)
    swept: list[int] = field(default_factory=list)
    slots: dict[str, str] = field(default_factory=dict)  # "<case>:<port>" -> how its worker ended (S08)

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "supervisor": self.supervisor,
            "processes": self.processes,
            "swept": len(self.swept),
            "slots": self.slots,
        }

    def lines(self) -> list[str]:
        slots = [f"runtime: slot {key} {end}" for key, end in self.slots.items()]
        if self.run_id is None:
            return ["runtime: no runtime recorded for this project", *slots]
        out = [f"runtime {self.run_id}: supervisor {self.supervisor}"]
        out += [f"runtime {self.run_id}: {role} {end}" for role, end in self.processes.items()]
        return out + slots


def stop_runtime(
    paths: FactoryPaths, *, timeout_s: float = 120.0, grace_s: float = DEFAULT_GRACE_S
) -> StopReport:
    """Stop this project's runtime: SIGTERM to its supervisor (which stops its children in order),
    then every recorded child that is still provably ours, then any process of this project with the
    run token.

    Then every slot worker of the project (S08: the slot records of every case, and the slots the
    manifest lists): Blue/Green workers the release controller started - also without a supervisor -
    are stopped like the supervisor's own.

    Only this project's processes are signalled: a recorded pid that is alive but not ours (reused)
    is `not_owned`, one that belongs to another project (a copied manifest) is `foreign`; neither is
    signalled. Raises ManifestError if the manifest is unreadable (then nothing is touched)."""
    man = read_manifest(paths)
    if man is None:
        return StopReport(None, "none", slots=_stop_slot_records(paths, grace_s))
    root = paths.root
    pid = man.supervisor.pid
    if supervisor_alive(paths, man):
        sup = "stopped"
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)  # only the supervisor: its group may be the user's shell
        try:
            psutil.Process(pid).wait(timeout_s)
        except psutil.NoSuchProcess:
            pass
        except psutil.TimeoutExpired:
            if supervisor_alive(paths, man):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
                sup = "killed"
    else:
        state = pid_state(pid, man.supervisor.create_time)
        sup = {"gone": "gone", "reused": "not_owned", "same": "not_running"}[state]
    with contextlib.suppress(ManifestError):
        man = read_manifest(paths) or man  # the supervisor's own final record
    ends: dict[str, str] = {}
    updated = man
    for entry in reversed(man.processes):
        if entry.role == "mlflow":
            end = _stop_recorded_mlflow(paths, entry, grace_s)
        else:
            end = terminate(entry, root, grace_s)
        if end == "gone" and entry.end is not None:
            end = entry.end  # the supervisor stopped it already
        ends[entry.role] = end
        if entry.end is None:
            updated = updated.with_entry(entry.model_copy(update={"stopped_at": now(), "end": end}))
    swept = kill_token_holders(man.token, root)
    slot_ends = _stop_slot_records(paths, grace_s)
    slots: list[ProcessEntry] = []
    for entry in updated.slots:  # also a listed slot whose record is gone but whose worker is ours
        if entry.end is not None:
            slots.append(entry)
            continue
        key = f"{man.case}:{entry.port}"
        if key in slot_ends and slot_ends[key] in ("stopped", "gone"):
            end = slot_ends[key]
        elif slot_entry_owned(entry, root):  # the serving worker of its slot, provably ours
            end = terminate(entry, root, grace_s)
            slot_ends.setdefault(key, end)
        else:
            owner = ownership(entry, root)
            end = "not_owned" if owner == "owned" else owner
            slot_ends.setdefault(key, end)
        slots.append(entry.model_copy(update={"stopped_at": now(), "end": end}))
    if slots != updated.slots:
        updated = updated.update(slots=slots)
    if not supervisor_alive(paths, updated) and updated.state not in ("stopped", "failed"):
        updated = updated.update(state="stopped", reason="stopped by `stop`", stopped_at=now())
        write_manifest(paths, updated)
    elif updated is not man:
        write_manifest(paths, updated)
    return StopReport(man.run_id, sup, ends, swept, slot_ends)


def _stop_slot_records(paths: FactoryPaths, grace_s: float) -> dict[str, str]:
    """Stop the worker of every slot record of the project that is provably ours (S08); the
    records of stopped or gone workers are removed, others are left as they are."""
    out: dict[str, str] = {}
    for rec in slot_records(paths):
        out[f"{rec.case}:{rec.port}"] = stop_slot(paths, rec, grace_s)
    return out


def _stop_recorded_mlflow(paths: FactoryPaths, entry: ProcessEntry, grace_s: float) -> str:
    from mlops_factory.tracking import server as srv

    if not entry.managed:
        return "left_running"
    state = ownership(entry, paths.root)  # pid, start time, the server's token and this project's HOME
    if state != "owned":
        return state
    handle = srv.read_state(paths.mlflow)
    if handle is not None and (handle.pid, handle.token) == (entry.pid, entry.token):
        return "stopped" if srv.stop_server(paths.mlflow, grace_s=grace_s) else "gone"
    return terminate(entry, paths.root, grace_s)


def status(paths: FactoryPaths) -> dict[str, Any]:
    """The manifest without tokens, with whether each recorded process is still this project's."""
    man = read_manifest(paths)
    if man is None:
        return {"state": "none"}
    view = man.public()
    view["supervisor_alive"] = supervisor_alive(paths, man)
    view["processes"] = [
        {**e.public(), "owned": is_owned(e, paths.root), "ownership": ownership(e, paths.root)}
        for e in man.processes
    ]
    view["slots"] = [
        {**e.public(), "owned": is_owned(e, paths.root), "ownership": ownership(e, paths.root)}
        for e in man.slots
    ]
    view["slot_records"] = [
        {
            "case": r.case,
            "port": r.port,
            "candidate": r.candidate,
            "started_by": r.started_by,
            "pid": None if r.process is None else r.process.pid,
            "state": slot_process(paths, r)[0],
        }
        for r in slot_records(paths)
    ]
    return view


# ----------------------------------------------------------------------------- command line


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.runtime.supervisor", allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("start", "restart"):
        p = sub.add_parser(name)
        p.add_argument("--case", default="anomaly_demo", type=case_type(), choices=CASES)
        p.add_argument("--profile", default="lite", choices=sorted(PROFILES))
        p.add_argument("--no-mlflow", action="store_true", help="do not start the MLflow server")
        d = Ports()
        p.add_argument("--mlflow-port", type=int, default=d.mlflow)
        p.add_argument("--review-port", type=int, default=d.review)
        p.add_argument("--worker-port", type=int, default=d.worker)
        p.add_argument("--router-port", type=int, default=d.router)
        p.add_argument("--green-port", type=int, default=d.green, help="the Green slot (release controller)")
        p.add_argument("--ready-timeout-s", type=float, default=DEFAULT_READY_TIMEOUT_S)
        p.add_argument("--grace-s", type=float, default=DEFAULT_GRACE_S)
        p.add_argument("--poll-s", type=float, default=DEFAULT_POLL_S)
        p.add_argument(
            "--slot-grace-s",
            type=float,
            default=DEFAULT_SLOT_GRACE_S,
            help="how long the route's worker may be gone before the run fails (rollback window)",
        )
    stop = sub.add_parser("stop")
    stop.add_argument("--timeout-s", type=float, default=120.0)
    sub.add_parser("status")
    return ap


def options(args: argparse.Namespace) -> StartOptions:
    return StartOptions(
        case=args.case,
        profile=args.profile,
        ports=Ports(args.mlflow_port, args.review_port, args.worker_port, args.router_port, args.green_port),
        mlflow=not args.no_mlflow,
        ready_timeout_s=args.ready_timeout_s,
        grace_s=args.grace_s,
        poll_s=args.poll_s,
        slot_grace_s=args.slot_grace_s,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        paths = FactoryPaths(find_project_root()).ensure()
    except ProjectRootError as exc:
        print(f"runtime: project boundary error: {exc}", file=sys.stderr)
        return EXIT_ROOT
    if args.command == "status":
        print(json.dumps(status(paths), indent=1, sort_keys=True))
        return EXIT_OK
    if args.command in ("stop", "restart"):
        try:
            report = stop_runtime(paths, timeout_s=getattr(args, "timeout_s", 120.0))
        except ManifestError as exc:
            print(f"runtime: {exc}", file=sys.stderr)
            return EXIT_FAIL
        for line in report.lines():
            print(line, file=sys.stderr)
        if args.command == "stop":
            print(json.dumps(report.as_dict(), sort_keys=True))
            return EXIT_OK
    for name in ("ready_timeout_s", "grace_s", "poll_s", "slot_grace_s"):
        if not getattr(args, name) > 0:
            print(f"runtime: --{name.replace('_', '-')} must be positive", file=sys.stderr)
            return EXIT_USAGE
    return Supervisor(paths, options(args)).run()


if __name__ == "__main__":
    raise SystemExit(main())
