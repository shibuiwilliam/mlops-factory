"""Limited job executor and supervisor (W02).

One supervisor process owns the children it starts. For each job it:
- builds argv from a closed operation registry (never a shell string) and an
  environment allowlist (thread caps, job token, private HOME; no cloud
  credentials, no SSH agent, no user home);
- starts the child in its own session/process group, with stdout/stderr in a
  capped log file, and records pid + process start time + a random job token;
- polls wall time, process-tree RSS, log size, output size, heartbeat age,
  cancel requests and the global stop flag; on a violation it sends SIGTERM to
  the group, waits a grace period, then SIGKILLs the group and any descendant;
- classifies the end state (device errors are failures, never a silent CPU
  continuation; an external SIGKILL is an OOM-like resource failure) and
  quarantines partial outputs of anything that did not succeed;
- signals a process only after verifying it is ours (start time *and* token).

Memory checks are polling-based: a short spike above the cap or an OS OOM kill
between polls cannot be prevented, only detected (docs/design/08-harness-loops.md).
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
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

from mlops_factory.canonical import digest_file
from mlops_factory.control.crash import crash_point
from mlops_factory.control.ledger import TERMINAL, Job, LateResultRejected, Ledger, StaleVersion
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import Profile, get_profile

EXIT_DEVICE_ERROR = 86
ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "TMPDIR", "TZ", "FACTORY_CRASH_AT_CHILD")


@dataclass(frozen=True)
class Limits:
    wall_seconds: float = 600
    rss_bytes: int = 2 * 1024**3
    log_bytes: int = 5 * 1024 * 1024
    output_bytes: int = 1024**3
    heartbeat_timeout: float | None = None
    grace_seconds: float = 5.0
    poll_seconds: float = 0.2

    @staticmethod
    def for_profile(profile: Profile) -> Limits:
        return Limits(
            wall_seconds=profile.max_trial_minutes * 60, rss_bytes=int(profile.rss_target_gib * 1024**3)
        )


@dataclass(frozen=True)
class Operation:
    """A registered operation: a module run with `python -m` plus validated arguments."""

    module: str
    allowed_args: frozenset[str] = frozenset()  # option names the payload may set
    needs_heartbeat: bool = False
    result_manifest: bool = False  # success requires out/result.json whose digests verify

    def argv(self, payload: Mapping[str, Any], token: str, job_dir: Path) -> list[str]:
        args = payload.get("args", {})
        if not isinstance(args, Mapping):
            raise ValueError("payload.args must be a mapping")
        out = [sys.executable, "-I", "-m", self.module]
        positional = payload.get("positional", [])
        if not isinstance(positional, list) or not all(isinstance(p, str) for p in positional):
            raise ValueError("payload.positional must be a list of strings")
        for p in positional:
            if p.startswith("-"):
                raise ValueError(f"positional argument looks like an option: {p!r}")
        out += positional
        for k, v in args.items():
            if k not in self.allowed_args:
                raise ValueError(f"argument {k!r} is not allowed for {self.module}")
            if not isinstance(v, str | int | float) or isinstance(v, bool):
                raise ValueError(f"argument {k!r} must be a scalar")
            out += [f"--{k}", str(v)]
        return [*out, "--workdir", str(job_dir), "--job-token", token]


@dataclass
class Outcome:
    state: str
    failure_class: str | None
    exit_code: int | None
    reason: str
    resources: dict[str, float] = field(default_factory=dict)
    quarantined: str | None = None


class NotOwned(RuntimeError):
    pass


def verify_result(out_dir: Path) -> tuple[bool, str]:
    """A job's outputs count only through an atomically written manifest whose digests verify.

    Review fix: absolute/`..` member paths, an empty file map and malformed manifests are
    refused instead of verifying files outside `out/` or crashing the caller."""
    manifest = out_dir / "result.json"
    if not manifest.is_file():
        return False, "no result manifest"
    try:
        data = json.loads(manifest.read_text())
        files = data["files"] if isinstance(data, dict) else None
    except (OSError, ValueError, KeyError):
        return False, "unreadable result manifest"
    if not isinstance(files, dict) or not files:
        return False, "result manifest lists no files"
    for rel, digest in files.items():
        if not isinstance(rel, str) or not isinstance(digest, str):
            return False, "malformed result manifest entry"
        pure = Path(rel)
        if pure.is_absolute() or ".." in pure.parts:
            return False, f"result path escapes the output directory: {rel!r}"
        p = out_dir / rel
        if not p.is_file() or digest_file(p) != digest:
            return False, f"digest mismatch for {rel}"
    return True, f"{len(files)} file(s) verified"


def tree(pid: int) -> list[psutil.Process]:
    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except psutil.Error:
        return []


def tree_rss(procs: Sequence[psutil.Process]) -> int:
    total = 0
    for p in procs:
        with contextlib.suppress(psutil.Error):
            total += p.memory_info().rss
    return total


def dir_bytes(path: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(dirpath, name)).st_size
    return total


def is_owned(pid: int, create_time: float | None, token: str | None) -> bool:
    """A pid is ours only if its start time and its command line token both match."""
    if create_time is None or not token:
        return False
    try:
        p = psutil.Process(pid)
        if abs(p.create_time() - create_time) > 0.05:
            return False
        return token in p.cmdline()
    except psutil.Error:
        return False


class Executor:
    def __init__(
        self,
        ledger: Ledger,
        paths: FactoryPaths,
        operations: Mapping[str, Operation],
        *,
        profile: Profile | None = None,
        actor: str = "executor",
        stop_flag: Callable[[], bool] | None = None,
    ) -> None:
        self.ledger = ledger
        self.paths = paths
        self.operations = dict(operations)
        self.profile = profile or get_profile("lite")
        self.actor = actor
        self.stop_flag = stop_flag or (lambda: False)
        self._interrupted = False

    # ------------------------------------------------------------------ helpers

    def job_dir(self, job_id: str) -> Path:
        return self.paths.jobs / job_id

    def child_env(self, job_dir: Path, token: str) -> dict[str, str]:
        env = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
        home = job_dir / "home"
        home.mkdir(parents=True, exist_ok=True)
        env.update(self.profile.thread_env)
        env.update(
            {
                "HOME": str(home),
                "FACTORY_JOB_TOKEN": token,
                "FACTORY_JOB_DIR": str(job_dir),
                "PYTHONHASHSEED": "0",
                "MLFLOW_DISABLE_TELEMETRY": "true",  # no egress from child jobs (R01 integration)
                "DO_NOT_TRACK": "true",
                "PYTHONDONTWRITEBYTECODE": "1",
                "MLFLOW_DISABLE_AGENT_HINT": "1",
                "HF_HUB_OFFLINE": "1",
                "FACTORY_PROJECT_ROOT": str(self.paths.root),
            }
        )
        return env

    def _signal_group(self, job: Job, sig: int) -> bool:
        if job.pid is None or not is_owned(job.pid, job.pid_create_time, job.job_token):
            return False
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(job.pid, sig)
        return True

    def terminate(self, job: Job, grace: float, proc: subprocess.Popen[bytes] | None = None) -> bool:
        """TERM the group, wait, then KILL the group and every remaining descendant.

        Our own child (`proc`) is reaped only through `Popen.wait`: letting psutil
        reap it would make `Popen.returncode` read 0 after a kill (ECHILD)."""
        if job.pid is None or not is_owned(job.pid, job.pid_create_time, job.job_token):
            return False
        family = tree(job.pid)
        descendants = family[1:] if proc is not None else family
        self._signal_group(job, signal.SIGTERM)
        leader_alive = False
        if proc is not None:
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                leader_alive = True
        _gone, alive = psutil.wait_procs(descendants, timeout=grace if proc is None else 0.5)
        if alive or leader_alive:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(job.pid, signal.SIGKILL)
            for p in alive:
                with contextlib.suppress(psutil.Error):
                    p.kill()
            psutil.wait_procs(alive, timeout=grace)
            if proc is not None:
                proc.wait(timeout=30)
        return True

    def quarantine(self, job_id: str, reason: str) -> str | None:
        src = self.job_dir(job_id) / "out"
        if not src.exists() or not any(src.iterdir()):
            return None
        dest = self.paths.quarantine / job_id
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest = dest.with_name(f"{job_id}-{int(time.time())}")
        shutil.move(str(src), str(dest))
        (dest / "QUARANTINE.json").write_text(
            json.dumps({"job_id": job_id, "reason": reason, "at": datetime.now(UTC).isoformat()})
        )
        return str(dest.relative_to(self.paths.root))

    # ------------------------------------------------------------------ lifecycle

    def start(self, job_id: str) -> tuple[Job, subprocess.Popen[bytes]]:
        job = self.ledger.get_job(job_id)
        if job.state != "reserved":
            raise RuntimeError(f"{job_id} must be reserved before start (is {job.state})")
        if self.stop_flag():
            raise RuntimeError("kill switch active: refusing to start new jobs")
        op = self.operations.get(job.operation)
        if op is None:
            raise RuntimeError(f"operation {job.operation!r} is not registered")
        job_dir = self.job_dir(job_id)
        (job_dir / "out").mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(16)
        argv = op.argv(job.payload, token, job_dir)
        # persist the token before spawning so a crash right after spawn can be reconciled (W04)
        job = self.ledger.update_fields(
            job_id, expected_version=job.version, actor=self.actor, job_token=token
        )
        crash_point("after_token")
        log = (job_dir / "job.log").open("ab")
        try:
            proc = subprocess.Popen(
                argv,
                cwd=job_dir,
                env=self.child_env(job_dir, token),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log.close()
        create_time = psutil.Process(proc.pid).create_time()
        crash_point("after_spawn")
        job = self.ledger.transition(
            job_id,
            "running",
            expected_version=job.version,
            actor=self.actor,
            reason="spawned",
            pid=proc.pid,
            pid_create_time=create_time,
            heartbeat_at=datetime.now(UTC).isoformat(),
        )
        return job, proc

    def supervise(self, job_id: str, proc: subprocess.Popen[bytes], limits: Limits) -> Outcome:
        job = self.ledger.get_job(job_id)
        op = self.operations[job.operation]
        job_dir = self.job_dir(job_id)
        t0 = time.monotonic()
        peak_rss = 0
        violation: tuple[str, str] | None = None  # (failure_class, reason)
        hb_timeout = limits.heartbeat_timeout if (limits.heartbeat_timeout and op.needs_heartbeat) else None
        while proc.poll() is None:
            procs = tree(proc.pid)
            rss = tree_rss(procs)
            peak_rss = max(peak_rss, rss)
            elapsed = time.monotonic() - t0
            if self._interrupted:
                violation = ("cancelled", "supervisor interrupted (SIGINT/SIGTERM)")
            elif self.stop_flag():
                violation = ("cancelled", "kill switch")
            elif self.ledger.get_job(job_id).cancel_requested:
                violation = ("cancelled", "cancel requested")
            elif elapsed > limits.wall_seconds:
                violation = ("timeout", f"wall time {elapsed:.1f}s > {limits.wall_seconds}s")
            elif rss > limits.rss_bytes:
                violation = (
                    "compute_resource",
                    f"process-tree RSS {rss / 2**20:.0f} MiB > {limits.rss_bytes / 2**20:.0f} MiB",
                )
            elif (job_dir / "job.log").stat().st_size > limits.log_bytes:
                violation = ("compute_resource", f"log exceeded {limits.log_bytes} bytes")
            elif dir_bytes(job_dir / "out") > limits.output_bytes:
                violation = ("compute_resource", f"output exceeded {limits.output_bytes} bytes")
            elif hb_timeout is not None:
                hb = job_dir / "heartbeat"
                last = hb.stat().st_mtime if hb.exists() else (time.time() - elapsed)
                if time.time() - last > hb_timeout:
                    violation = ("timeout", f"no heartbeat for {time.time() - last:.1f}s (hang)")
            if violation:
                self.terminate(self.ledger.get_job(job_id), limits.grace_seconds, proc)
                break
            time.sleep(limits.poll_seconds)
        code = proc.wait()
        # reap any descendant that outlived the leader inside our group
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        resources = {
            "wall_seconds": round(time.monotonic() - t0, 3),
            "peak_rss_mib": round(peak_rss / 2**20, 1),
            "log_bytes": float((job_dir / "job.log").stat().st_size),
        }
        return self._finish(job_id, code, violation, resources)

    def _finish(
        self, job_id: str, code: int, violation: tuple[str, str] | None, resources: dict[str, float]
    ) -> Outcome:
        if violation is not None:
            failure, reason = violation
            state = "cancelled" if failure == "cancelled" else "failed"
        elif code == 0 and (self.stop_flag() or self.ledger.get_job(job_id).cancel_requested):
            # review fix: a cancel request (or kill switch) wins over a late exit 0
            state, failure, reason = (
                "cancelled",
                "cancelled",
                "exited 0 after a cancel request; result not adopted",
            )
        elif code == 0:
            state, failure, reason = "succeeded", None, "exit 0"
            op = self.operations.get(self.ledger.get_job(job_id).operation)
            if op is not None and op.result_manifest:
                ok, why = verify_result(self.job_dir(job_id) / "out")
                if not ok:
                    state, failure, reason = "failed", "implementation_bug", f"exit 0 but {why}"
        elif code < 0 and (self.stop_flag() or self.ledger.get_job(job_id).cancel_requested):
            state, failure, reason = "cancelled", "cancelled", f"stopped externally (signal {-code})"
        elif code == EXIT_DEVICE_ERROR:
            state, failure, reason = (
                "failed",
                "device_error",
                "device error: a CPU retry must be a new attempt",
            )
        elif code < 0:
            state, failure, reason = "failed", "compute_resource", f"killed by signal {-code} (OOM-like)"
        else:
            state, failure, reason = "failed", "implementation_bug", f"exit {code}"
        quarantined = None if state == "succeeded" else self.quarantine(job_id, reason)
        for _ in range(5):
            job = self.ledger.get_job(job_id)
            if job.state in TERMINAL:
                break
            try:
                self.ledger.transition(
                    job_id,
                    state,
                    expected_version=job.version,
                    actor=self.actor,
                    reason=reason,
                    exit_code=code,
                    failure_class=failure,
                    result_json={"resources": resources, "quarantined": quarantined},
                )
                break
            except StaleVersion:
                continue
            except LateResultRejected:
                break
        return Outcome(state, failure, code, reason, resources, quarantined)

    def run(self, job_id: str, limits: Limits | None = None) -> Outcome:
        _job, proc = self.start(job_id)
        return self.supervise(job_id, proc, limits or Limits.for_profile(self.profile))

    def install_signal_handlers(self) -> None:
        def handler(signum: int, _frame: Any) -> None:
            self._interrupted = True

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    def stop_job(self, job_id: str, *, reason: str, grace: float = 5.0) -> str:
        """Stop a job we may not be supervising (e.g. from `factory stop` or after a restart).

        The cancel request is written *before* any signal, so a live supervisor that sees
        the child die classifies it as cancelled rather than as an OOM-like kill. Never
        touches a process that is not provably ours: such a job is marked `lost`."""
        job = self.ledger.get_job(job_id)
        if job.state in TERMINAL:
            return job.state
        job = self.ledger.request_cancel(job_id, actor=self.actor, reason=reason)
        if job.state in TERMINAL:
            return job.state
        owned = job.pid is not None and is_owned(job.pid, job.pid_create_time, job.job_token)
        if owned:
            self.terminate(job, grace)
        target = "cancelled" if owned or job.state != "running" else "lost"
        why = reason if target == "cancelled" else f"{reason}; process not provably ours, not signalled"
        deadline = time.monotonic() + grace + 5
        while True:
            job = self.ledger.get_job(job_id)
            if job.state in TERMINAL or job.state == target:
                return job.state  # a live supervisor may have recorded the end first
            if owned and time.monotonic() < deadline and self._supervised_elsewhere(job):
                time.sleep(0.2)
                continue
            try:
                self.ledger.transition(
                    job_id,
                    target,
                    expected_version=job.version,
                    actor=self.actor,
                    reason=why,
                    failure_class="cancelled" if target == "cancelled" else "lost",
                )
            except (StaleVersion, LateResultRejected):
                continue
            if target == "cancelled":
                self.quarantine(job_id, reason)
            return target

    @staticmethod
    def _supervised_elsewhere(job: Job) -> bool:
        """Heuristic: a recent heartbeat/update means another supervisor may still finalize."""
        return job.state == "running"


def proc_operations() -> dict[str, Operation]:
    """The child behaviours from `mlops_factory.testing.procs` as registered operations."""
    return {
        "testing.proc": Operation(
            "mlops_factory.testing.procs", frozenset({"seconds", "mib"}), needs_heartbeat=True
        ),
        "testing.work": Operation(
            "mlops_factory.testing.procs", frozenset({"seconds"}), needs_heartbeat=True, result_manifest=True
        ),
    }
