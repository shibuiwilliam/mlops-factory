"""Containing the processes of a plugin run (P09, best effort without an OS sandbox).

The plugin starts in its own session, so `killpg` reaches every process that stays in its process group.
A process that calls `setsid()` (or `setpgid`) leaves the group; it is still found while it runs:

- `sample()`, called every few milliseconds during the run, records every descendant of the plugin
  process (through the parent links, while the parent lives) and every member of its group;
- `contain()`, called once when the run ends for any reason, kills the group, every recorded process that
  still runs (its start time checked, so a reused pid is not killed), and every process of the same user
  started since the run whose environment carries the run's marker (`FACTORY_PLUGIN_RUN`, a random value)
  or whose working directory is inside the run's working directory.

What cannot be contained without an OS sandbox (documented in the package docstring): a process that,
between two samples, leaves the group, clears its environment and changes its directory, or that asks
another long-running process of the same user (launchd, a shell, an agent) to start work for it.
"""

from __future__ import annotations

import contextlib
import os
import signal
from pathlib import Path

import psutil

MARKER_KEY = "FACTORY_PLUGIN_RUN"


class ProcessWatch:
    """Records and finally kills every process of one plugin run (see the module docstring)."""

    def __init__(self, leader: int, marker: str, work_dir: Path, started_at: float) -> None:
        self.leader = leader
        self.marker = marker
        self.work_dir = work_dir.resolve()
        self.started_at = started_at - 1.0  # process start times are rounded; one second of margin
        self.seen: dict[int, float] = {}  # pid -> create time
        self.killed = 0

    def _record(self, proc: psutil.Process) -> None:
        with contextlib.suppress(psutil.Error):
            created = proc.create_time()
            if created >= self.started_at and proc.pid not in (os.getpid(), self.leader):
                self.seen.setdefault(proc.pid, created)

    def sample(self) -> None:
        with contextlib.suppress(psutil.Error):
            for child in psutil.Process(self.leader).children(recursive=True):
                self._record(child)
        for pid in list(self.seen):
            with contextlib.suppress(psutil.Error):
                for child in psutil.Process(pid).children(recursive=True):
                    self._record(child)
        for pid in psutil.pids():
            with contextlib.suppress(OSError):
                if pid != self.leader and os.getpgid(pid) == self.leader:
                    self._record(psutil.Process(pid))

    def _marked(self, proc: psutil.Process) -> bool:
        with contextlib.suppress(psutil.Error):
            if proc.environ().get(MARKER_KEY) == self.marker:
                return True
        with contextlib.suppress(psutil.Error, OSError, ValueError):
            cwd = Path(proc.cwd()).resolve()
            return cwd == self.work_dir or self.work_dir in cwd.parents
        return False

    def contain(self) -> int:
        """Kill everything of the run that still runs; returns how many processes were killed."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.leader, signal.SIGKILL)
        self.sample()
        uid = os.getuid()
        for proc in psutil.process_iter(["pid", "uids", "create_time"]):
            info = proc.info
            uids = info.get("uids")
            created = info.get("create_time")
            if proc.pid in (os.getpid(), self.leader) or proc.pid in self.seen:
                continue
            if uids is None or created is None or uids.real != uid or created < self.started_at:
                continue
            if self._marked(proc):
                self.seen.setdefault(proc.pid, created)
        victims: list[psutil.Process] = []
        for pid, created in self.seen.items():
            with contextlib.suppress(psutil.Error):
                proc = psutil.Process(pid)
                if proc.create_time() == created and proc.is_running():
                    proc.kill()
                    victims.append(proc)
        psutil.wait_procs(victims, timeout=2.0)
        self.killed += len(victims)
        return len(victims)
