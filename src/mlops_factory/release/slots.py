"""Blue/Green slots: the worker processes a release controller starts, finds and stops (S05, S08).

A slot is one serving worker (`serving.worker`) for one frozen candidate on one loopback port
(Blue `:8101`, Green `:8102` by default). `SlotLauncher` is what the controller needs:

- `start(case, candidate, port)`: start a worker (the port must be free; whatever holds a busy port
  is never touched) and return its `Slot`;
- `find(case, port)`: the slot on that port if its worker still runs and is provably ours - one this
  launcher started earlier (also after the controller process was restarted) or the worker the
  supervisor started (S08: the controller retires it like any other slot), else None.

`ProcessLauncher` (production) runs `python -I -m mlops_factory.serving.worker` in its own session
with the S04 environment allowlist, a private HOME, the project root and an ownership token of its
own. It writes the slot record (`runtime.manifest.SlotRecord`, `.factory/runtime/slots/<case>-<port>.json`)
*before* the spawn (an intent with the token and no pid) and completes it with the pid and process
start time right after, before the worker is waited for. A crash between the spawn and the completed
record (crash point `slot_after_spawn`) leaves an intent whose worker `find` recovers by its token, so
the worker is never orphaned and a second worker is never started for it. The intent is written only
if the port has no record or its worker is gone (`claim_slot`, compare-and-set under the slots lock):
a port recorded for a running or still spawning worker - of the supervisor or another controller - is
`SlotBusy` and its record is never overwritten. A record is only ever believed for the serving worker
of its candidate on its port (`slot_process` checks the command line), never for another process.
Ownership is decided as in S04 (`runtime.manifest.ownership`: pid, process start time, token and
project): a reused pid, another project's process or a copied record is never signalled.

The supervisor adopts every live slot of its case into the runtime manifest; `make stop` and the
supervisor's own stop stop them (S08, ADR-0052). A stop marks the record first, so the supervisor
sees a retired worker, not a crashed one.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Protocol, runtime_checkable

import psutil

from mlops_factory.control.crash import crash_point
from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime.manifest import (
    ROOT_ENV,
    TOKEN_ENV,
    ProcessEntry,
    SlotHeld,
    SlotRecord,
    claim_slot,
    complete_slot,
    is_owned,
    layout,
    now,
    read_manifest,
    read_slot,
    remove_slot,
    slot_path,
    slot_process,
    stop_slot,
    supervisor_alive,
    update_slot,
)
from mlops_factory.tracking.env import NO_TELEMETRY, merge_no_proxy
from mlops_factory.tracking.server import port_in_use

LOOPBACK = "127.0.0.1"
ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "TMPDIR", "TZ")  # as the S04 supervisor
DEFAULT_GRACE_S = 15.0
STARTER = "release-controller"
CRASH_SLOT_AFTER_SPAWN = "slot_after_spawn"  # the worker runs, its record is still only an intent


class SlotBusy(RuntimeError):
    """The slot's port is held by something this launcher does not own; it was not touched."""


class SlotFailed(RuntimeError):
    """The worker could not be started (or exited at once)."""


def upstream_of(port: int) -> str:
    return f"http://{LOOPBACK}:{port}"


@runtime_checkable
class Slot(Protocol):
    port: int
    candidate: str

    @property
    def upstream(self) -> str: ...

    def alive(self) -> bool: ...

    def exit_code(self) -> int | None:
        """The worker's exit code once it ended (None while it runs or when unknown)."""
        ...

    def stop(self, grace_s: float = DEFAULT_GRACE_S) -> str:
        """Stop the worker (graceful, then forced); returns how it ended."""
        ...


@runtime_checkable
class SlotLauncher(Protocol):
    def start(self, case: str, candidate: str, port: int) -> Slot: ...

    def find(self, case: str, port: int) -> Slot | None: ...


def slot_file(paths: FactoryPaths, case: str, port: int) -> Path:
    return slot_path(paths, case, port)


class ProcessSlot:
    def __init__(
        self,
        paths: FactoryPaths,
        case: str,
        record: SlotRecord,
        entry: ProcessEntry,
        popen: subprocess.Popen[bytes] | None,
    ) -> None:
        self.paths = paths
        self.case = case
        self.record = record
        self.entry = entry
        self.popen = popen
        self.port = entry.port
        self.candidate = record.candidate
        self.started_by = record.started_by

    @property
    def upstream(self) -> str:
        return upstream_of(self.port)

    def alive(self) -> bool:
        if self.popen is not None and self.popen.poll() is not None:
            return False
        return is_owned(self.entry, self.paths.root)

    def exit_code(self) -> int | None:
        return None if self.popen is None else self.popen.poll()

    def stop(self, grace_s: float = DEFAULT_GRACE_S) -> str:
        record = (
            self.record
            if self.record.process is not None
            else self.record.model_copy(update={"process": self.entry})
        )
        return str(stop_slot(self.paths, record, grace_s, self.popen))


class ProcessLauncher:
    """Workers as processes of this project (see the module docstring)."""

    def __init__(
        self,
        paths: FactoryPaths,
        *,
        profile: str | None = None,
        extra_args: tuple[str, ...] = (),
        executable: str | None = None,
    ) -> None:
        """`executable` replaces `sys.executable` as the interpreter of the workers (a test runs a stand-in
        worker program through the real launcher, P08); the product leaves it None."""
        self.paths = paths
        self.extra_args = tuple(extra_args)
        self._profile = profile
        self._executable = executable
        self.started: list[ProcessSlot] = []  # the workers this launcher spawned (its owner reaps them)

    def _profile_now(self) -> str:
        """The profile of the running supervisor (its thread limits), else the given one or lite."""
        if self._profile is not None:
            return self._profile
        with contextlib.suppress(Exception):
            man = read_manifest(self.paths)
            if man is not None and supervisor_alive(self.paths, man):
                return man.profile
        return "lite"

    def _env(self, token: str, profile: str) -> dict[str, str]:
        from mlops_factory.profiles import get_profile

        lay = layout(self.paths).ensure()
        env = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
        with contextlib.suppress(Exception):
            env.update(get_profile(profile).thread_env)
        env.update(NO_TELEMETRY)
        loopback = merge_no_proxy(None)
        env.update(
            {
                "HOME": str(lay.home),
                ROOT_ENV: str(self.paths.root),
                TOKEN_ENV: token,
                "HF_HUB_OFFLINE": "1",
                "NO_PROXY": loopback,
                "no_proxy": loopback,
            }
        )
        return env

    def start(self, case: str, candidate: str, port: int) -> ProcessSlot:
        if port_in_use(LOOPBACK, port):
            raise SlotBusy(f"port {port} is in use; whatever holds it was not touched")
        token = secrets.token_hex(16)  # this slot's own: an intent left by a crash is found by it
        lay = layout(self.paths).ensure()
        log_path = lay.logs / f"worker-{case}-{port}.log"
        intent = SlotRecord(
            case=case,  # ty: ignore[invalid-argument-type]
            port=port,
            candidate=candidate,
            token_env=TOKEN_ENV,
            token=token,
            started_by=STARTER,
            log=log_path.relative_to(self.paths.root).as_posix(),
            intended_at=now(),
        )
        try:  # before the spawn (a crash after it leaves a findable intent); never over a live slot
            claim_slot(self.paths, intent)
        except SlotHeld as exc:
            raise SlotBusy(str(exc)) from exc
        argv = [self._executable or sys.executable, "-I", "-m", "mlops_factory.serving.worker"]
        argv += ["--candidate", candidate, "--port", str(port), *self.extra_args]
        try:
            with log_path.open("ab") as log:
                log.write(f"--- {now().isoformat()} release slot {case} port {port}\n".encode())
                log.flush()
                proc = subprocess.Popen(
                    argv,
                    cwd=self.paths.root,
                    env=self._env(token, self._profile_now()),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as exc:
            remove_slot(self.paths, intent)
            raise SlotFailed(f"the worker on port {port} could not be started: {exc}") from exc
        try:
            entry = intent.entry(psutil.Process(proc.pid)).model_copy(update={"started_at": now()})
        except psutil.Error as exc:
            proc.wait()
            remove_slot(self.paths, intent)
            raise SlotFailed(f"worker on port {port} exited at once (code {proc.returncode})") from exc
        crash_point(CRASH_SLOT_AFTER_SPAWN)
        record = update_slot(self.paths, intent, process=entry) or intent.model_copy(
            update={"process": entry}
        )
        slot = ProcessSlot(self.paths, case, record, entry, proc)
        self.started = [s for s in self.started if s.popen is not None and s.popen.poll() is None]
        self.started.append(slot)
        return slot

    def reap(self) -> None:
        """Collect the exit status of spawned workers that ended (also when another process
        stopped them), so none is left as a zombie of this process."""
        self.started = [s for s in self.started if s.popen is not None and s.popen.poll() is None]

    def find(self, case: str, port: int) -> ProcessSlot | None:
        record = read_slot(self.paths, case, port)  # (valid only for the case and port of its file)
        if record is None or (record.case, record.port) != (case, port):
            return None
        state, entry = slot_process(self.paths, record)
        if state != "owned" or entry is None:
            return None
        record = complete_slot(self.paths, record, entry)  # an intent left by a crash: now recorded
        popen = next((s.popen for s in self.started if s.entry.pid == entry.pid), None)
        return ProcessSlot(self.paths, case, record, entry, popen)
