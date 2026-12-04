"""Process supervision of one agent call, shared by every agent adapter (G08, design 20 §3.3).

Taken out of `harness/claude_adapter.py` unchanged (H02, H04 review, ADR-0031): the child runs in its own
process group with a per-call id in its environment (`call_env`); it is reported to the caller as soon as it
exists (`on_start`); a wall-clock timeout stops the whole group and every descendant; and after every call
whatever it left running (its group, and any process still carrying the call id) is stopped and reported as
`stray_pids`. The adapter decides argv, environment and how the output is read; this module only runs it.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Supervised:
    """What one supervised call produced. `returncode` is None when it timed out."""

    call_id: str
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool
    duration_seconds: float
    stray_pids: list[int] = field(default_factory=list)


def kill_tree(proc: subprocess.Popen[str], grace: float = 5.0) -> None:
    """TERM then KILL the whole group *and* every descendant (some may have left the group)."""
    import psutil

    try:
        family = [psutil.Process(proc.pid), *psutil.Process(proc.pid).children(recursive=True)]
    except psutil.Error:
        family = []
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGTERM)
    _gone, alive = psutil.wait_procs(family, timeout=grace)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    for p in alive:
        with contextlib.suppress(psutil.Error):
            p.kill()


def live_call_processes(call_id: str, call_env: str) -> list[int]:
    """Pids of live processes that carry `call_id` in `call_env` (same-UID only; a process that replaced its
    environment or runs a binary whose environment macOS hides is not seen)."""
    import psutil

    out = []
    for p in psutil.process_iter():
        try:
            if p.pid == os.getpid() or p.status() == psutil.STATUS_ZOMBIE:
                continue
            if p.environ().get(call_env) == call_id:
                out.append(p.pid)
        except (psutil.Error, OSError, SystemError):
            # psutil 7.2.2 on macOS raises SystemError from proc_environ for a process whose
            # KERN_PROCARGS2 read fails with errno 0 ("returned a result with an exception set");
            # such a process is unreadable, like AccessDenied (regression H02-R2, found by L03)
            continue
    return out


def group_members(pgid: int) -> list[int]:
    import psutil

    out = []
    for p in psutil.process_iter():
        try:
            if p.pid != os.getpid() and os.getpgid(p.pid) == pgid and p.status() != psutil.STATUS_ZOMBIE:
                out.append(p.pid)
        except (OSError, psutil.Error, SystemError):  # SystemError: see live_call_processes (H02-R2)
            continue
    return out


def stop_call(pgid: int, call_id: str, call_env: str, grace: float = 5.0) -> list[int]:
    """Stop everything the call left running; return the pids that were still alive."""
    stray = set(group_members(pgid)) | set(live_call_processes(call_id, call_env))
    return stop_pids(pgid, sorted(stray), grace)


def stop_pids(pgid: int, stray: list[int], grace: float = 5.0) -> list[int]:
    """TERM the group and each of `stray`, then KILL what is left; return `stray`."""
    import psutil

    if not stray:
        return []
    procs = []
    for pid in stray:
        with contextlib.suppress(psutil.Error):
            procs.append(psutil.Process(pid))
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.terminate()
    _gone, alive = psutil.wait_procs(procs, timeout=grace)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
    for p in alive:
        with contextlib.suppress(psutil.Error):
            p.kill()
    psutil.wait_procs(alive, timeout=grace)
    return stray


def new_call_id() -> str:
    return uuid.uuid4().hex


def supervise(
    argv: list[str],
    *,
    env: Mapping[str, str],
    call_id: str,
    call_env: str,
    stdin_text: str,
    timeout_seconds: float,
    cwd: Path | None = None,
    on_start: Callable[[int, float, str], None] | None = None,
    stop: Callable[[int, str], list[int]] | None = None,
) -> Supervised:
    """Run `argv` once under supervision. `env` must already carry `call_env=call_id`. `on_start(pid,
    create_time, call_id)` runs as soon as the child exists, before stdin is sent; if it raises, the child is
    stopped and the exception propagates. `stop(pgid, call_id)` replaces the after-call cleanup (tests)."""
    if dict(env).get(call_env) != call_id:
        raise ValueError(f"the child environment must carry {call_env}=<call id>")
    stop = stop or (lambda pgid, cid: stop_call(pgid, cid, call_env))
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    if on_start is not None:
        try:
            import psutil

            on_start(proc.pid, psutil.Process(proc.pid).create_time(), call_id)
        except BaseException:
            kill_tree(proc)
            stop(proc.pid, call_id)
            with contextlib.suppress(Exception):
                proc.communicate(timeout=10)
            raise
    try:
        result = _communicate(proc, call_id, stdin_text, timeout_seconds, t0)
    finally:
        stray = stop(proc.pid, call_id)
    result.stray_pids = stray
    return result


def _communicate(
    proc: subprocess.Popen[str], call_id: str, stdin_text: str, timeout_seconds: float, t0: float
) -> Supervised:
    try:
        out, err = proc.communicate(input=stdin_text, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            # an escaped descendant still holds the pipes: stop reading instead of hanging
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
            proc.wait(timeout=10)
        return Supervised(call_id, "", "", None, True, time.perf_counter() - t0)
    return Supervised(call_id, out, err, proc.returncode, False, time.perf_counter() - t0)
