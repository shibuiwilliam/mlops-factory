"""Separate phase measurements: cold load, warm predict, batch, rollback, RSS and storage (Q03).

Each phase has its own definition, start and end, and none is derived from another:

- **cold load** (`cold_load`): from `Popen` of a worker process to the first `/readyz` 200 that names
  the expected candidate (interpreter start, imports, bundle verification, model load and the
  predictor's warm-up). `first_livez_s` (the HTTP server is up) is recorded separately, so the model's
  share is visible. Polled every `poll_s` (the resolution of the number).
- **warm predict** (`warm_predict`): after readiness, one request at a time (closed loop, no
  concurrency), the first `warmup` requests excluded: the service time of a warm worker, not a load
  result.
- **batch** (`batch_throughput`): `python -m mlops_factory.batch.cli run` (the S03 job, same verified
  Predictor) on a fresh dev-row input; wall time from `Popen` to exit (it includes the process start
  and the model load; the rows make that share small) and rows per second of a `completed` job only.
- **rollback** (`rollback_records`): read from the release controller's own operation records
  (`release_operations`, S05/S08): `recovery_s` is "operation start to the router reporting the new
  generation", recorded by the controller only when the router confirmed it. An unconfirmed or
  unfinished rollback has no time (never estimated here).
- **RSS** (`RssSampler`): the summed resident memory of an explicit set of processes - each verified
  by pid *and* process start time (a reused pid is skipped) with its descendants - sampled every
  `interval_s` while a phase runs; the peak of the per-sample *sum* (not a sum of per-process peaks).
  The bench's own process is never counted (`client_rss_bytes` reports it separately).
  `factory_processes` takes the set from the runtime manifest (supervisor, MLflow, review, worker,
  router and the live slot workers, each verified by `runtime.manifest` ownership).
- **storage** (`storage`): apparent size of the regular files below `.factory` (symlinks not
  followed), per top-level directory, against the profile's cap.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import psutil

from mlops_factory.bench.load import BenchRefused, check_loopback
from mlops_factory.bench.stats import summarize
from mlops_factory.paths import FactoryPaths, dir_size_bytes
from mlops_factory.profiles import GIB, Profile

ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "TMPDIR", "TZ", "FACTORY_NO_NETWORK")
CREATE_TIME_TOLERANCE_S = 0.05


def _iso(epoch: float | None) -> str | None:
    return None if epoch is None else datetime.fromtimestamp(epoch, UTC).isoformat()


def bench_dir(paths: FactoryPaths) -> Path:
    return paths.factory / "bench"


def child_env(paths: FactoryPaths, profile: Profile) -> dict[str, str]:
    """The environment of a process the bench starts: the S04 allowlist, the profile's thread caps,
    no telemetry, a private HOME, this project's root, offline model hubs, loopback without proxy."""
    from mlops_factory.tracking.env import NO_TELEMETRY, merge_no_proxy

    home = bench_dir(paths) / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
    env.update(profile.thread_env)
    env.update(NO_TELEMETRY)
    loopback = merge_no_proxy(None)
    env.update(
        {
            "HOME": str(home),
            "FACTORY_PROJECT_ROOT": str(paths.root),
            "HF_HUB_OFFLINE": "1",
            "NO_PROXY": loopback,
            "no_proxy": loopback,
        }
    )
    return env


def worker_argv(candidate: str, port: int, extra: Sequence[str] = ()) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-m",
        "mlops_factory.serving.worker",
        "--candidate",
        candidate,
        "--port",
        str(port),
        *extra,
    ]


# ----------------------------------------------------------------------------- processes


@dataclass(frozen=True)
class Proc:
    role: str
    pid: int
    create_time: float

    @classmethod
    def of(cls, role: str, pid: int) -> Proc:
        return cls(role, pid, psutil.Process(pid).create_time())


class StartedProcess:
    """A process the bench started in its own session (stopped with its group)."""

    def __init__(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: Path, log: Path) -> None:
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log = log
        with log.open("ab") as fh:
            self.proc = subprocess.Popen(
                list(argv),
                cwd=cwd,
                env=dict(env),
                stdin=subprocess.DEVNULL,
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.started = time.perf_counter()
        try:
            self.create_time = psutil.Process(self.proc.pid).create_time()
        except psutil.Error:
            self.create_time = 0.0

    @property
    def pid(self) -> int:
        return self.proc.pid

    def as_proc(self, role: str) -> Proc:
        return Proc(role, self.pid, self.create_time)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self, grace_s: float = 15.0) -> int | None:
        if self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(grace_s)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(30)
        code: int | None = self.proc.returncode
        return code


def _get(client: httpx.Client, url: str) -> tuple[int, Any]:
    try:
        r = client.get(url)
    except httpx.HTTPError:
        return 0, None
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, None


def cold_load(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    base_url: str,
    expect_candidate: str,
    log: Path,
    timeout_s: float = 300.0,
    poll_s: float = 0.02,
) -> tuple[StartedProcess, dict[str, Any]]:
    """Start a worker and wait for its `/readyz` 200 naming `expect_candidate`. The caller stops the
    returned process. A worker that exits or is not ready in time is a failed phase (no time)."""
    check_loopback(base_url)
    base = base_url.rstrip("/")
    started_at = datetime.now(UTC)
    sp = StartedProcess(argv, env=env, cwd=cwd, log=log)
    livez: float | None = None
    polls = 0
    result: dict[str, Any] = {
        "definition": "Popen of the worker process to its first /readyz 200 naming the candidate",
        "poll_s": poll_s,
        "started_at": started_at.isoformat(),
        "candidate": expect_candidate,
        "pid": sp.pid,
    }
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(2.0, connect=1.0)) as client:
        while True:
            polls += 1
            elapsed = time.perf_counter() - sp.started
            if not sp.alive():
                result.update(state="exited", exit_code=sp.proc.returncode, after_s=round(elapsed, 4))
                break
            if livez is None and _get(client, base + "/livez")[0] == 200:
                livez = time.perf_counter() - sp.started
            status, body = _get(client, base + "/readyz")
            if status == 200 and isinstance(body, dict):
                ready = time.perf_counter() - sp.started
                if body.get("candidate") != expect_candidate:
                    result.update(state="wrong_candidate", after_s=round(ready, 4))
                    break
                result.update(state="ready", cold_load_s=round(ready, 4))
                break
            if isinstance(body, dict) and body.get("status") == "failed":
                result.update(state="warmup_failed", after_s=round(elapsed, 4))
                break
            if elapsed > timeout_s:
                result.update(state="timeout", after_s=round(elapsed, 4))
                break
            time.sleep(poll_s)
    result["first_livez_s"] = None if livez is None else round(livez, 4)
    result["polls"] = polls
    return sp, result


def warm_predict(
    url: str, bodies: Sequence[bytes], *, n: int, warmup: int = 5, timeout_s: float = 30.0
) -> dict[str, Any]:
    """`warmup + n` sequential requests (one at a time); the first `warmup` are excluded."""
    check_loopback(url)
    if n < 1 or warmup < 0 or not bodies:
        raise BenchRefused("warm predict needs n >= 1, warmup >= 0 and bodies")
    lat: list[float] = []
    outcomes: dict[str, int] = {}
    served: dict[str, int] = {}
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(timeout_s, connect=2.0)) as client:
        for i in range(warmup + n):
            body = bodies[i % len(bodies)]
            t0 = time.perf_counter()
            key = ""  # always set below: by the except clause, or from the status
            try:
                r = client.post(url, content=body, headers={"content-type": "application/json"})
                status: int | None = r.status_code
                cand = r.headers.get("x-factory-candidate")
            except httpx.TimeoutException:
                status, cand = None, None
                key = "timeout"
            except httpx.HTTPError:
                status, cand = None, None
                key = "transport_error"
            t1 = time.perf_counter()
            if i < warmup:
                continue
            if status is not None:
                key = "ok" if 200 <= status < 300 else f"http_{status}"
            outcomes[key] = outcomes.get(key, 0) + 1
            if key == "ok":
                lat.append((t1 - t0) * 1000.0)
                served[cand or "unknown"] = served.get(cand or "unknown", 0) + 1
    return {
        "definition": "closed loop, one request at a time, after readiness; warm-up requests excluded",
        "requests": n,
        "warmup_excluded": warmup,
        "outcomes": dict(sorted(outcomes.items())),
        "latency_ok_ms": summarize(lat),
        "served_by": served,
    }


class RssSampler:
    """Sample the summed RSS of verified processes (and their descendants) in a thread."""

    def __init__(
        self, procs: Sequence[Proc] | Callable[[], Sequence[Proc]], *, interval_s: float = 0.25
    ) -> None:
        self._source = procs
        self.interval_s = interval_s
        self.samples = 0
        self.peak_total = 0
        self.peak_by_role: dict[str, int] = {}
        self.pids: dict[int, str] = {}
        self.skipped: dict[int, str] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._me = os.getpid()
        self.client_peak = 0

    def _procs(self) -> Sequence[Proc]:
        return self._source() if callable(self._source) else self._source  # ty: ignore[invalid-explicit-return]

    def sample(self) -> int:
        seen: dict[int, tuple[str, int]] = {}
        for spec in self._procs():
            if spec.pid == self._me:
                raise BenchRefused("the bench's own process is never part of the measured process group")
            try:
                root = psutil.Process(spec.pid)
                if abs(root.create_time() - spec.create_time) > CREATE_TIME_TOLERANCE_S:
                    self.skipped[spec.pid] = "pid reused (another start time)"
                    continue
                members = [root, *root.children(recursive=True)]
            except psutil.Error:
                self.skipped.setdefault(spec.pid, "gone")
                continue
            for m in members:
                if m.pid == self._me or m.pid in seen:
                    continue
                with contextlib.suppress(psutil.Error):
                    seen[m.pid] = (spec.role, int(m.memory_info().rss))
        total = sum(rss for _, rss in seen.values())
        by_role: dict[str, int] = {}
        for pid, (role, rss) in seen.items():
            by_role[role] = by_role.get(role, 0) + rss
            self.pids.setdefault(pid, role)
        self.samples += 1
        self.peak_total = max(self.peak_total, total)
        for role, rss in by_role.items():
            self.peak_by_role[role] = max(self.peak_by_role.get(role, 0), rss)
        with contextlib.suppress(psutil.Error):
            self.client_peak = max(self.client_peak, int(psutil.Process(self._me).memory_info().rss))
        return total

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> RssSampler:
        self.sample()  # fails here (not in the thread) for an invalid process set
        self._thread = threading.Thread(target=self._run, name="bench-rss", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(10)
        self.sample()

    def result(self, profile: Profile | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "definition": "peak over samples of the summed RSS of the listed processes and their descendants",
            "interval_s": self.interval_s,
            "samples": self.samples,
            "peak_total_bytes": self.peak_total,
            "peak_by_role_bytes": dict(sorted(self.peak_by_role.items())),
            "processes": [{"pid": p, "role": r} for p, r in sorted(self.pids.items())],
            "skipped": [{"pid": p, "why": w} for p, w in sorted(self.skipped.items())],
            "client_rss_bytes": self.client_peak,
        }
        if profile is not None:
            target = int(profile.rss_target_gib * GIB)
            out.update(profile=profile.name, rss_target_bytes=target, within_target=self.peak_total <= target)
        return out


def factory_processes(paths: FactoryPaths) -> list[Proc]:
    """The verified processes of this project's runtime (runtime manifest; nothing else)."""
    from mlops_factory.runtime import manifest as rm

    man = rm.read_manifest(paths)
    if man is None:
        return []
    out: list[Proc] = []
    if rm.supervisor_alive(paths, man):
        out.append(Proc("supervisor", man.supervisor.pid, man.supervisor.create_time))
    entries = [(str(e.role), e) for e in man.processes] + [(f"slot-{s.port}", s) for s in man.live_slots()]
    for role, e in entries:
        if e.end is None and all(p.pid != e.pid for p in out) and rm.is_owned(e, paths.root):
            out.append(Proc(role, e.pid, e.create_time))
    return out


# ----------------------------------------------------------------------------- batch


def batch_throughput(
    paths: FactoryPaths,
    *,
    case: str,
    candidate: str,
    records: Sequence[dict[str, Any]],
    profile: Profile,
    chunk_rows: int = 1000,
    interval_s: float = 0.25,
) -> dict[str, Any]:
    """Run the S03 batch job as its own process on the records (fresh row ids) and time it."""
    from mlops_factory.bench.inputs import batch_input

    tmp = bench_dir(paths) / "tmp"
    input_path, rows = batch_input(records, tmp / f"batch-{secrets.token_hex(6)}.parquet")
    argv = [sys.executable, "-I", "-m", "mlops_factory.batch.cli", "run", "--case", case]
    argv += ["--candidate", candidate, "--input", str(input_path), "--chunk-rows", str(chunk_rows)]
    log = bench_dir(paths) / "logs" / "batch.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC)
    try:
        with log.open("ab") as err:
            t0 = time.perf_counter()
            proc = subprocess.Popen(
                argv,
                cwd=paths.root,
                env=child_env(paths, profile),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=err,
                start_new_session=True,
            )
            sampler = RssSampler([Proc.of("batch", proc.pid)], interval_s=interval_s)
            with sampler:
                out, _ = proc.communicate(timeout=3600)
            wall = time.perf_counter() - t0
    finally:
        input_path.unlink(missing_ok=True)
    try:
        doc = json.loads(out.decode("utf-8").strip().splitlines()[-1]) if out else {}
    except (ValueError, IndexError):
        doc = {}
    state = doc.get("state")
    completed = proc.returncode == 0 and state == "completed"
    return {
        "definition": "Popen to exit of `python -m mlops_factory.batch.cli run` (process start, bundle "
        "verification, model load, scoring, checkpoints and publishing)",
        "started_at": started_at.isoformat(),
        "rows": rows,
        "chunk_rows": chunk_rows,
        "exit_code": proc.returncode,
        "state": state,
        "scored_rows": doc.get("rows"),
        "failed_rows": doc.get("failed_rows"),
        "job_key": doc.get("job_key"),
        "output_manifest": doc.get("output_manifest"),
        "wall_s": round(wall, 4),
        "rows_per_s": round(rows / wall, 3) if completed and wall > 0 else None,
        "rss": sampler.result(profile),
    }


# ----------------------------------------------------------------------------- rollback


def rollback_records(
    paths: FactoryPaths, case: str, *, op_ids: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """Rollbacks of `case` from the release controller's own records (oldest first)."""
    from mlops_factory.release.store import ReleaseStore

    out: list[dict[str, Any]] = []
    with ReleaseStore(paths) as store:
        ops = [o for o in store.operations(case) if o.kind == "rollback"]
        if op_ids is not None:
            missing = sorted(set(op_ids) - {o.op_id for o in ops})
            if missing:
                raise BenchRefused(f"no rollback operation {missing[0]} of {case}")
            ops = [o for o in ops if o.op_id in set(op_ids)]
        for op in ops:
            d = op.detail
            confirmed = d.get("router_confirmed") is True
            cold = next(
                (
                    e["detail"].get("cold_start")
                    for e in reversed(store.events(op.op_id))
                    if e["state"] == "green_ready"
                ),
                None,
            )
            rec = d.get("recovery_s") if confirmed else None
            out.append(
                {
                    "op_id": op.op_id,
                    "state": op.state,
                    "router_confirmed": confirmed,
                    "recovery_s": float(rec) if isinstance(rec, int | float) else None,
                    "unconfirmed": None
                    if confirmed
                    else str(d.get("recovery_unconfirmed") or "no router confirmation recorded"),
                    "cold_start": cold,
                    "started_at": _iso(op.started_epoch),
                    "ended_at": _iso(op.ended_epoch),
                    "source": "release_operations.detail.recovery_s (the controller's own record)",
                }
            )
    return out


# ----------------------------------------------------------------------------- storage


def storage(paths: FactoryPaths, profile: Profile) -> dict[str, Any]:
    root = paths.factory
    by_dir: dict[str, int] = {}
    if root.is_dir():
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if child.is_symlink():
                continue
            if child.is_dir():
                by_dir[child.name] = dir_size_bytes(child)
            elif child.is_file():
                by_dir[child.name] = child.stat().st_size
    total = dir_size_bytes(root)
    cap = int(profile.storage_cap_gib * GIB)
    return {
        "definition": "apparent size of the regular files below .factory (symlinks not followed)",
        "factory_bytes": total,
        "by_dir_bytes": by_dir,
        "profile": profile.name,
        "cap_bytes": cap,
        "within_cap": total <= cap,
    }
