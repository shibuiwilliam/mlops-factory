"""The local supervising process of one container job (V09).

    python -I -m mlops_factory.adapters.container.supervise --workdir <job dir> --job-token <token>

`ContainerComputeRunner` registers each container operation as an `executor.Operation` whose command is
this module, so the job is started by today's `Executor.start` (its own session and process group, the job
token on its command line, the pid and start time in the ledger) and watched by `Executor.supervise` (wall
time, the process tree's RSS, `job.log`, the size of `out/`, the cancel request and the kill switch). To the
ledger, `factory stop`, `Controller.reconcile` and the local runner's `reap` a container job is a local job
with a live, provably-ours process: they signal it, adopt it or conclude it exactly as they do any other.

What the container sees of the host (nothing else of the job's directory is mounted, and the spec stays
host-only; the job can read the host paths of these mounts in `/proc/self/mountinfo`, accepted: it learns
names, not access):

    <job>/in/            -> /job/in    read-only (the request's inputs; the host may add files later)
    <job>/out/payload/   -> /job/out   read-write: the job's only writable host directory
    <job>/container/lease/ -> /lease   read-only (the supervisor's lease)
    <project>/src/       -> SOURCE_MOUNT read-only, when the runner mounts it

The top of the host's `out/` therefore holds nothing the job created: `Executor.quarantine` (which moves
`out/` and writes `QUARANTINE.json` into it) and the executor's size polling never meet an entry of the job's
there, also when this process was killed before it could check anything.

This process:

1. reads the spec the runner wrote (`<job dir>/container/spec.json`) and checks it;
2. runs the job's container (`docker run --detach`, the spec's name and labels; the owner label is the
   digest of the job token). A name that is taken is resolved by the labels: a container of this job and
   token is attached (a `created` one, which a `docker run` that timed out between create and start leaves,
   is started; it is never taken for running work); any other container is a conflict (exit
   `EXIT_CONFLICT`, nothing is touched);
3. renews a lease (`<job>/container/lease/alive`) from a dedicated thread every `LEASE_EVERY_S`,
   independently of the docker commands; streams the container's log into its own stdout (`job.log`, whose
   size the executor bounds, as for a local job: `compute_resource`, "log exceeded"); looks at the
   container every `LOOK_EVERY_S`; and walks the payload by directory file descriptors (`scan_outputs`: no
   path length limit, no link followed, every error counted) every `SIZE_EVERY_S`, stopping the job when it
   holds more than `output_bytes` (exit 77) or nests beyond `MAX_DEPTH` levels / `MAX_REL_BYTES` (exit 70);
4. on SIGTERM or SIGINT (the executor's stop of the process group: a cancel, the kill switch, a limit)
   sends TERM to the container, waits `stop_grace` (at most half of the spec's grace, at most 2 s), removes
   it by force, unlinks links and special files in the payload, and exits `EXIT_STOPPED` (143);
5. when the container ends: removes it, unlinks links and special files in the payload (never following
   one, by file descriptors; a directory beyond the bounds is moved up with `renameat` and walked too; any
   of these is a failure), checks the top-level names and the result manifest's names as APFS compares them
   (NFC, case folded: `payload`, `QUARANTINE.json` are reserved; `result.json` must be that exact regular
   file; relative, normal form, no two names that are one file), and only then PUBLISHES the payload: each
   top-level entry is renamed from `out/payload/` to `out/`, so `out/result.json` and the
   outputs are where they are for a local job (`verify_result`, `collect`). Then it exits with the
   container's exit code; a container the kernel's OOM killer ended makes this process end by SIGKILL,
   which the executor records as `compute_resource` (as for a local job).

The container's first process (`WATCHDOG`, under `--init`) runs as root with only CAP_KILL, CAP_SETUID and
CAP_SETGID and `no-new-privileges`; it starts the job as uid/gid 65534 with no supplementary groups and no
capabilities, so the job cannot signal it (nor tini). It kills the job when the lease has not changed for
`spec.lease_seconds` (exit `EXIT_LEASE`, 75: the runner lost track of the job), at the backstop wall time
(wall + grace + 30 s; exit `EXIT_BACKSTOP`, 76), and forwards TERM/INT to the job's process group.

Exit codes of this process's own failures: `EXIT_SPEC` (64, the spec), `EXIT_CONFLICT` (65), `EXIT_DOCKER`
(69, the docker CLI or daemon), `EXIT_OUTPUTS` (70, a link, a special file, a refused name or a tree too
deep in the payload), `EXIT_OUTPUT_SIZE` (77). The runner's executor records 75 as
`infrastructure_transient`, 76 as `timeout`, 77 as `compute_resource`, and 143 after a cancel request or
under the kill switch as `cancelled`. These codes (`RESERVED_EXITS`) come only from this process and the
watchdog: a job's own exit with one of them is reported by the watchdog as `EXIT_NEUTRAL` (1), its code
written to the log; every other nonzero exit is `implementation_bug`,
with the code in the reason (the job's own exit code passes through unchanged: an exit 124 of the job is
the job's).

Only the standard library and `docker.py` (standard library only) are imported, so this starts quickly.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from mlops_factory.adapters.container.docker import (
    JOB_LABEL,
    LABEL,
    LABEL_KEY,
    LEDGER_LABEL,
    OWNER_LABEL,
    REQUEST_LABEL,
    ROLE_LABEL,
    ContainerState,
    Docker,
    DockerUnavailable,
    own_name,
)

SPEC_SCHEMA = "factory.container-spec/v3"
SPEC_DIR = "container"  # below the job dir; never mounted
SPEC_FILE = "spec.json"
LEASE_DIR = "lease"  # below SPEC_DIR; mounted read-only at /lease
LEASE_FILE = "alive"
PAYLOAD_DIR = "payload"  # below out/; the job's only writable host directory
INPUT_DIR = "in"
TOKEN_PLACEHOLDER = "@@FACTORY_JOB_TOKEN@@"  # noqa: S105 - replaced by the job token, not a secret
OWNER_CONTEXT = b"factory.container-owner/v1\x00"
JOB_MOUNT = "/job"
LEASE_MOUNT = "/lease"
JOB_UID = 65534  # nobody:nogroup in Debian
LEASE_EVERY_S = 0.25
LOOK_EVERY_S = 0.2
DOCKER_CALL_S = 60.0
LOG_HEADROOM = 1024 * 1024  # docker's log file may exceed log_bytes by this much (the executor stops first)
EXIT_SPEC = 64
EXIT_CONFLICT = 65
EXIT_DOCKER = 69
EXIT_OUTPUTS = 70
EXIT_LEASE = 75  # the watchdog: the lease ran out (the runner lost track of the job)
EXIT_BACKSTOP = 76  # the watchdog: the backstop wall time passed (the executor's limit did not act)
EXIT_OUTPUT_SIZE = 77  # this process: the payload grew beyond output_bytes
EXIT_STOPPED = 143
# Exit codes only this process and the watchdog may produce: a job's own exit with one of them is reported
# as EXIT_NEUTRAL by the watchdog (its original code is written to the log).
RESERVED_EXITS = frozenset({64, 65, 69, 70, 75, 76, 77, 143})
EXIT_NEUTRAL = 1
SIZE_EVERY_S = 0.5  # the payload's size is looked at this often (at least: 4x the time a look takes)

# The container's first process under tini, as root with CAP_KILL/SETUID/SETGID only: runs the job as an
# unprivileged uid in its own process group (the job cannot signal this process), forwards TERM/INT to it,
# kills it when the lease has not changed for `lease_s` or the backstop time passed.
WATCHDOG = r"""
import os, signal, subprocess, sys, time
RESERVED, NEUTRAL = {reserved}, {neutral}
lease, lease_s, backstop = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
uid, cmd = int(sys.argv[4]), sys.argv[6:]
child = subprocess.Popen(cmd, start_new_session=True, user=uid, group=uid, extra_groups=[])
def kill(sig):
    try:
        os.killpg(child.pid, sig)
    except OSError:
        pass
signal.signal(signal.SIGTERM, lambda *_: kill(signal.SIGTERM))
signal.signal(signal.SIGINT, lambda *_: kill(signal.SIGINT))
start = time.monotonic()
last, seen = None, start
while child.poll() is None:
    try:
        with open(lease) as fh:
            value = fh.read()
    except OSError:
        value = last
    now = time.monotonic()
    if value and value != last:
        last, seen = value, now
    elif now - seen > lease_s or now - start > backstop:
        kill(signal.SIGKILL)
        child.wait()
        sys.exit(75 if now - seen > lease_s else 76)
    time.sleep(0.1)
code = child.returncode
code = code if code >= 0 else 128 - code
if code in RESERVED:
    print(f"watchdog: the job exited {code} (reserved by the runner); reported as {NEUTRAL}", file=sys.stderr)
    code = NEUTRAL
sys.exit(code)
"""
WATCHDOG = WATCHDOG.replace("{reserved}", "{" + ", ".join(map(str, sorted(RESERVED_EXITS))) + "}")
WATCHDOG = WATCHDOG.replace("{neutral}", str(EXIT_NEUTRAL))


SPEC_KEYS = frozenset(
    {
        "schema",
        "job_id",
        "ledger_id",
        "name",
        "image",
        "platform",
        "docker",
        "docker_host",
        "argv",
        "wall_seconds",
        "grace_seconds",
        "rss_bytes",
        "log_bytes",
        "pids_limit",
        "tmpfs_bytes",
        "source",
        "source_mount",
        "lease_seconds",
        "request_digest",
        "output_bytes",
    }
)
MANIFEST = "result.json"
RESERVED_NAMES = frozenset({PAYLOAD_DIR, "QUARANTINE.json"})  # compared as APFS does: NFC, case folded
RESERVED_FOLDED = frozenset(unicodedata.normalize("NFC", n).casefold() for n in RESERVED_NAMES)
MAX_DEPTH = 64  # output directory levels below out/
MAX_REL_BYTES = 1024  # bytes of an output's path below out/ (macOS's PATH_MAX is 1024 for the whole path)


class SpecError(ValueError):
    pass


class Conflict(Exception):
    """A container of the job's name is not this job's (or cannot be inspected)."""


def owner_digest(token: str) -> str:
    """What a container's label shows of the job token (never the token itself)."""
    return "sha256:" + hashlib.sha256(OWNER_CONTEXT + token.encode("ascii")).hexdigest()


def spec_path(job_dir: Path) -> Path:
    return job_dir / SPEC_DIR / SPEC_FILE


def payload_dir(job_dir: Path) -> Path:
    return job_dir / "out" / PAYLOAD_DIR


def read_spec(job_dir: Path) -> dict[str, Any]:
    p = spec_path(job_dir)
    try:
        st = os.lstat(p)
        if not stat.S_ISREG(st.st_mode):
            raise SpecError("the spec is not a regular file")
        doc = json.loads(p.read_text())
    except (OSError, ValueError) as exc:
        raise SpecError(f"the spec is unreadable ({type(exc).__name__})") from None
    if not isinstance(doc, dict) or set(doc) != SPEC_KEYS or doc["schema"] != SPEC_SCHEMA:
        raise SpecError("the spec is malformed")
    if not own_name(str(doc["name"])) or not str(doc["image"]).startswith("sha256:"):
        raise SpecError("the spec names a container or image this project does not own")
    if not isinstance(doc["argv"], list) or not all(isinstance(a, str) for a in doc["argv"]):
        raise SpecError("the spec's argv is malformed")
    return doc


def run_args(spec: dict[str, Any], job_dir: Path, token: str) -> list[str]:
    """The `docker run` arguments of the job's container."""
    grace = max(1, int(float(spec["grace_seconds"]) + 0.999))
    backstop = float(spec["wall_seconds"]) + grace + 30.0  # the executor's wall-time limit acts first
    mounts = [
        f"type=bind,src={job_dir / INPUT_DIR},dst={JOB_MOUNT}/in,readonly",
        f"type=bind,src={payload_dir(job_dir)},dst={JOB_MOUNT}/out",
        f"type=bind,src={job_dir / SPEC_DIR / LEASE_DIR},dst={LEASE_MOUNT},readonly",
    ]
    if spec["source"] is not None:
        mounts.append(f"type=bind,src={spec['source']},dst={spec['source_mount']},readonly")
    args = [
        "run", "--detach", "--pull", "never", "--name", spec["name"],
        "--platform", spec["platform"],
        "--label", LABEL,
        "--label", f"{ROLE_LABEL}=job",
        "--label", f"{LEDGER_LABEL}={spec['ledger_id']}",
        "--label", f"{JOB_LABEL}={spec['job_id']}",
        "--label", f"{OWNER_LABEL}={owner_digest(token)}",
        "--label", f"{REQUEST_LABEL}={spec['request_digest']}",
        "--network", "none",
        "--read-only",
        "--tmpfs", f"/tmp:rw,nosuid,nodev,noexec,size={int(spec['tmpfs_bytes'])},mode=1777",
        "--user", "0:0",  # the watchdog; the job runs as JOB_UID
        "--cap-drop", "ALL",
        "--cap-add", "KILL",
        "--cap-add", "SETUID",
        "--cap-add", "SETGID",
        "--security-opt", "no-new-privileges",
        "--init",
        "--memory", str(int(spec["rss_bytes"])),
        "--memory-swap", str(int(spec["rss_bytes"])),
        "--pids-limit", str(int(spec["pids_limit"])),
        "--log-driver", "json-file",
        "--log-opt", f"max-size={int(spec['log_bytes']) + LOG_HEADROOM}",
        "--log-opt", "max-file=1",
        "--stop-timeout", str(grace),
        "--workdir", "/tmp",
        "--entrypoint", "python3",
    ]  # fmt: skip
    for m in mounts:
        args += ["--mount", m]
    argv = [token if a == TOKEN_PLACEHOLDER else a for a in spec["argv"]]
    lease = f"{LEASE_MOUNT}/{LEASE_FILE}"
    lease_s = str(float(spec["lease_seconds"]))
    watchdog = ["-I", "-c", WATCHDOG, lease, lease_s, str(backstop), str(JOB_UID), "--"]
    return [*args, spec["image"], *watchdog, *argv]


def ours(c: ContainerState, spec: dict[str, Any], token: str) -> bool:
    return (
        c.name == spec["name"]
        and c.image == spec["image"]
        and c.labels.get(LABEL_KEY) == "1"
        and c.labels.get(LEDGER_LABEL) == spec["ledger_id"]
        and c.labels.get(JOB_LABEL) == spec["job_id"]
        and c.labels.get(OWNER_LABEL) == owner_digest(token)
        and c.labels.get(REQUEST_LABEL) == spec["request_digest"]
    )


def launch(docker: Docker, spec: dict[str, Any], job_dir: Path, token: str) -> ContainerState:
    """Run the job's container, or attach to the one this job and token already have (a `created` one is
    started; it is never taken for running work). Raises `Conflict` for another job's container."""
    failure: DockerUnavailable | None = None
    try:
        docker.run(run_args(spec, job_dir, token), timeout=DOCKER_CALL_S)
    except DockerUnavailable as exc:  # a name in use, a timeout after create, or the daemon
        failure = exc
    c = docker.inspect_container(spec["name"], timeout=DOCKER_CALL_S)
    if c is None:
        raise DockerUnavailable(f"docker run did not create the container ({failure})")
    if not ours(c, spec, token):
        raise Conflict("a container of this job's name is not this job's")
    if c.status == "created":
        docker.run(["start", spec["name"]], timeout=DOCKER_CALL_S)
        c = docker.inspect_container(spec["name"], timeout=DOCKER_CALL_S)
        if c is None or c.status == "created":
            raise DockerUnavailable("the created container did not start")
    return c


def renew(lease: Path, n: int) -> None:
    """Rewrite the lease in place (a rename would show the watchdog a missing file for a moment)."""
    with contextlib.suppress(OSError), open(lease, "w") as fh:
        fh.write(str(n))


class Lease:
    """Renews the lease from its own thread, independently of the docker commands of the main loop."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="lease", daemon=True)

    def _run(self) -> None:
        n = 0
        while not self._stop.is_set():
            n += 1
            renew(self.path, n)
            self._stop.wait(LEASE_EVERY_S)

    def __enter__(self) -> Lease:
        renew(self.path, 0)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(2.0)


def stop(docker: Docker, name: str, grace_s: float) -> bool:
    """TERM to the container's init, `grace_s`, then remove it by force (KILL). True when it is gone."""
    with contextlib.suppress(DockerUnavailable):
        docker.kill(name, "TERM", timeout=10.0)
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            c = docker.inspect_container(name, timeout=10.0)
            if c is None or c.ended:
                break
            time.sleep(0.05)
    with contextlib.suppress(DockerUnavailable):
        docker.remove_container(name, timeout=30.0)
        return docker.inspect_container(name, timeout=10.0) is None
    return False


def fold(name: str) -> str:
    """A name as this Mac's case-insensitive APFS compares it (Unicode NFC, then case folding)."""
    return unicodedata.normalize("NFC", name).casefold()


@dataclass
class Scan:
    """What a walk of an output tree found: the bytes of its regular files and why it cannot be trusted."""

    total: int = 0
    problem: str | None = None
    deep: list[tuple[int, str]] = field(default_factory=list)  # (dir fd, name) beyond the bounds

    def fail(self, why: str) -> None:
        self.problem = self.problem or why


def _scan_dir(fd: int, depth: int, rel: int, scan: Scan, unlink: bool) -> None:
    """Walk one directory by its file descriptor (every name is relative to it: no path length limit; a
    link is never followed: `O_NOFOLLOW`, `lstat` by `dir_fd`). Directories beyond `MAX_DEPTH` levels or
    `MAX_REL_BYTES` of relative path are not entered: they are reported (and, with `unlink`, hoisted)."""
    try:
        names = os.listdir(fd)
    except OSError as exc:
        scan.fail(f"an output directory could not be read (errno {exc.errno})")
        return
    for name in names:
        try:
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            continue  # removed meanwhile (only while the container still runs)
        except OSError as exc:
            scan.fail(f"an output could not be examined (errno {exc.errno})")
            continue
        size = rel + len(os.fsencode(name)) + 1
        if stat.S_ISDIR(st.st_mode):
            if depth + 1 > MAX_DEPTH or size > MAX_REL_BYTES:
                scan.fail(f"the outputs nest deeper than {MAX_DEPTH} levels or {MAX_REL_BYTES} bytes of path")
                if unlink:
                    scan.deep.append((os.dup(fd), name))
                continue
            try:
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as exc:
                scan.fail(f"an output directory could not be opened (errno {exc.errno})")
                continue
            try:
                _scan_dir(child, depth + 1, size, scan, unlink)
            finally:
                os.close(child)
        elif stat.S_ISREG(st.st_mode):
            scan.total += st.st_size
            if size > MAX_REL_BYTES:
                scan.fail(f"an output's path is longer than {MAX_REL_BYTES} bytes")
        else:
            scan.fail("the outputs held a symbolic link or a special file (unlinked, not followed)")
            if unlink:
                with contextlib.suppress(OSError):
                    os.unlink(name, dir_fd=fd)


def scan_outputs(root: Path, *, unlink: bool) -> Scan:
    """Walk `root` by file descriptors. With `unlink` (the container is gone), every link and special file
    is unlinked, and every directory beyond the bounds is moved up to `root` (`renameat`, so it never needs
    a long path) and walked in turn: the whole tree is examined with at most `MAX_DEPTH` + 2 descriptors."""
    scan = Scan()
    try:
        top = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return scan
    except OSError as exc:
        scan.fail(f"the output directory is not a directory (errno {exc.errno})")
        if unlink:
            with contextlib.suppress(OSError):
                os.unlink(root)
        return scan
    try:
        pending = [top]
        hoisted = 0
        while pending:
            fd = pending.pop()
            try:
                _scan_dir(fd, 0, 0, scan, unlink)
            finally:
                if fd != top:
                    os.close(fd)
            while scan.deep:
                parent, name = scan.deep.pop()
                try:
                    hoisted += 1
                    new = f".deep-{hoisted}"
                    os.rename(name, new, src_dir_fd=parent, dst_dir_fd=top)
                    pending.append(os.open(new, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=top))
                except OSError as exc:
                    scan.fail(f"a deep output directory could not be moved (errno {exc.errno})")
                finally:
                    os.close(parent)
    finally:
        os.close(top)
    return scan


def check_outputs(out: Path) -> str | None:
    """Unlink every symbolic link and special file below `out` (never following one; any path length; `out`
    itself must be a real directory). Returns why the tree cannot be trusted, or None."""
    return scan_outputs(out, unlink=True).problem


def name_problem(names: list[str]) -> str | None:
    """Why the result manifest's names cannot be published (None: they can). Names are compared as APFS
    compares them (NFC, case folded)."""
    folded = set()
    for name in names:
        path = PurePosixPath(name)
        dots = any(p in (".", "..") for p in name.split("/"))
        if not name or name.startswith("/") or path.as_posix() != name or dots:
            return "the result manifest names an output that is not a relative path in normal form"
        if fold(path.parts[0]) in RESERVED_FOLDED or fold(name) == fold(MANIFEST):
            return "the result manifest names a reserved output (payload, QUARANTINE.json, result.json)"
        folded.add(fold(name))
    if len(folded) != len(names):
        return "the result manifest names two outputs that are one file on this Mac (case, NFC)"
    return None


def entry_problem(payload: Path, entries: list[str]) -> str | None:
    """Why the payload's top-level entries cannot be moved into `out/` (None: they can)."""
    for entry in entries:
        key = fold(entry)
        if key in RESERVED_FOLDED:
            return f"the outputs hold a reserved top-level name ({entry!a})"
        if key == fold(MANIFEST) and (entry != MANIFEST or not (payload / entry).is_file()):
            return "the result manifest is not a regular file named result.json"
    return None


def publish(job_dir: Path) -> str | None:
    """Check the payload and move its top-level entries into `out/` (the container is gone: nothing writes
    the payload any more). Nothing is moved unless every check passed. Returns why it failed, or None."""
    payload = payload_dir(job_dir)
    problem = check_outputs(payload)
    if problem is not None:
        return problem
    try:
        entries = sorted(os.listdir(payload))
    except FileNotFoundError:
        return None
    problem = entry_problem(payload, entries)
    manifest = payload / MANIFEST
    if problem is None and MANIFEST in entries:
        try:
            names = list(json.loads(manifest.read_text())["files"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            names = []  # unreadable: `verify_result` refuses it
        problem = name_problem([str(n) for n in names])
    if problem is not None:
        return problem
    out = job_dir / "out"
    for entry in entries:
        if os.path.lexists(out / entry):
            return f"the outputs hold a duplicate top-level name ({entry!a})"
    for entry in entries:
        os.rename(payload / entry, out / entry)
    os.rmdir(payload)
    return None


def follow_logs(docker: Docker, name: str) -> subprocess.Popen[bytes] | None:
    """`docker logs --follow` into this process's stdout (`job.log`); None when it cannot start."""
    sys.stdout.flush()
    with contextlib.suppress(DockerUnavailable):
        return docker.popen(["logs", "--follow", name], stdout=sys.stdout.fileno())
    return None


def _end_logs(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(5.0)
    if proc.poll() is None:
        proc.kill()
        proc.wait(5.0)


def supervise(job_dir: Path, token: str) -> int:
    try:
        spec = read_spec(job_dir)
    except SpecError as exc:
        print(f"container supervisor: {exc}", flush=True)
        return EXIT_SPEC
    docker = Docker(binary=spec["docker"], host=spec["docker_host"], home=str(job_dir / "home"))
    stopping = threading.Event()

    def on_signal(_sig: int, _frame: object) -> None:
        stopping.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    name = spec["name"]
    stop_grace = max(0.0, min(float(spec["grace_seconds"]) / 2, 2.0))
    logs: subprocess.Popen[bytes] | None = None
    with Lease(job_dir / SPEC_DIR / LEASE_DIR / LEASE_FILE):
        try:
            if stopping.is_set():
                return EXIT_STOPPED
            c = launch(docker, spec, job_dir, token)
            logs = follow_logs(docker, name)
            next_size = 0.0
            while True:
                if time.monotonic() >= next_size:
                    t0 = time.monotonic()
                    found = scan_outputs(payload_dir(job_dir), unlink=False)
                    next_size = time.monotonic() + max(SIZE_EVERY_S, 4 * (time.monotonic() - t0))
                    exceeded = found.total > int(spec["output_bytes"])
                    if exceeded or (found.problem is not None and "nest deeper" in found.problem):
                        why = (
                            f"output size exceeded {spec['output_bytes']} bytes"
                            if exceeded
                            else found.problem
                        )
                        print(f"container supervisor: {why}; stopping the job", flush=True)
                        stop(docker, name, 0.0)
                        _end_logs(logs)
                        check_outputs(payload_dir(job_dir))
                        return EXIT_OUTPUT_SIZE if exceeded else EXIT_OUTPUTS
                if stopping.is_set():
                    gone = stop(docker, name, stop_grace)
                    _end_logs(logs)
                    check_outputs(payload_dir(job_dir))
                    if gone:
                        publish(job_dir)
                    return EXIT_STOPPED
                with contextlib.suppress(DockerUnavailable):
                    seen = docker.inspect_container(name, timeout=DOCKER_CALL_S)
                    if seen is None:
                        print("container supervisor: the container vanished", flush=True)
                        _end_logs(logs)
                        check_outputs(payload_dir(job_dir))
                        return EXIT_DOCKER
                    c = seen
                    if c.status == "created":
                        docker.run(["start", name], timeout=DOCKER_CALL_S)
                if c.ended:
                    break
                stopping.wait(LOOK_EVERY_S)
        except Conflict as exc:
            print(f"container supervisor: {exc}", flush=True)
            return EXIT_CONFLICT
        except DockerUnavailable as exc:
            print(f"container supervisor: docker: {exc}", flush=True)
            gone = stop(docker, name, 0.0)
            _end_logs(logs)
            check_outputs(payload_dir(job_dir))
            if gone:
                publish(job_dir)
            return EXIT_DOCKER
    _end_logs(logs)
    with contextlib.suppress(DockerUnavailable):
        docker.remove_container(name, timeout=DOCKER_CALL_S)
    problem = publish(job_dir)
    if problem is not None:
        print(f"container supervisor: {problem}", flush=True)
        return EXIT_OUTPUTS
    print(f"container supervisor: the container exited {c.exit_code} (oom={c.oom_killed})", flush=True)
    if c.oom_killed:
        os.kill(os.getpid(), signal.SIGKILL)  # recorded by the executor as an OOM-like kill
    return int(c.exit_code if c.exit_code is not None else EXIT_DOCKER)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mlops_factory.adapters.container.supervise")
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--job-token", required=True)
    ns = parser.parse_args(argv)
    return supervise(Path(ns.workdir), ns.job_token)


if __name__ == "__main__":
    raise SystemExit(main())
