"""A ComputeRunner that runs ledger jobs in labelled Linux containers (M17 V09, design 19 §3, §5).

The work runs on this Mac's Docker (Docker Desktop's Linux VM, linux/arm64), in the image of
`container/image.py`, which is built from uv.lock with hash checking and named by its content digest.

Every container job has a LOCAL supervising process. `ContainerComputeRunner` is the local runner
(`adapters.local.LocalComputeRunner`: today's `Executor`, ledger, kill switch and W04 rules) whose registered
operations are wrapped (`ContainerOperation`): the command `Executor.start` spawns for a job is
`python -I -m mlops_factory.adapters.container.supervise --workdir <job dir> --job-token <token>` (its own
session and process group, the job token on its command line, the pid and start time in the ledger), and the
supervisor runs the job's container (`supervise.py`). So, for the ledger and everything that reads it, a
container job is a local job with a live, provably-ours process:

- `Executor.supervise` (in the runner's supervisor thread) enforces the wall time (`timeout`), the size of
  `out/` and of `job.log` (into which the supervisor streams the container's log: `compute_resource`, as for
  a local job), the cancel request and the kill switch, by TERM then KILL of the supervisor's process group;
  the supervisor stops and removes the container on TERM. The RSS the executor watches is the supervisor's
  own (`supervisor_rss_bytes`); the job's memory is the container's cgroup limit (`limits.rss_bytes`, no swap
  beyond it; the kernel's OOM kill is recorded as `compute_resource`).
- `factory stop` (`budget.stop_all` -> `Executor.stop_job`) signals the supervisor exactly as a local job's
  process, so the container stops before the budget hold is settled; `Controller.reconcile` finds the live
  owned pid and adopts the job instead of recording it `lost`; the local runner's `reap` concludes a job whose
  supervisor is gone with W04's rule.
- The token stays in the ledger's `job_token`; `external_run_id` (the MLflow run id) and `result_json` are the
  executor's, as for a local job: the runner writes no record of its own into the ledger.

The container (see `supervise.py`): its name is a function of the ledger and the job id (`container_name`);
its labels are `org.mlops-factory.compute=1`, the ledger, the job, the owner (the digest of the job token) and
the request digest. Only `in/` (read-only), the payload directory `out/payload/` (read-write, seen as
`/job/out`), the lease (read-only) and, when the runner is given one, the project's `src/` (read-only) are
mounted: the spec, the lease directory and the rest of the job's directory are not reachable inside (the
job can learn the host paths of its mounts from `/proc/self/mountinfo`, accepted: it learns names, not
access), and the top of the host's `out/` - where
`Executor.quarantine` moves the directory and writes `QUARANTINE.json` - holds nothing the job created. When
the container ends the supervisor checks the payload without following links and moves its entries to `out/`,
so the outputs and `out/result.json` are where they are for a local job. The container's first process, a
watchdog under `--init`, runs as root with only CAP_KILL, CAP_SETUID and CAP_SETGID and `no-new-privileges`
and starts the job as uid/gid 65534 with no capabilities, so the job cannot signal it; it ends the job when
the supervisor's lease (renewed from a dedicated thread) is not renewed for `lease_seconds`, or at a backstop
wall time. The root file system is read-only, `/tmp` a size-limited `noexec` tmpfs, there is no network, a
pids limit and docker's log size limit (log_bytes + 1 MiB; the executor stops the job at log_bytes first).

The spec of a job (`<job dir>/container/spec.json`, never mounted) is written by `ContainerExecutor.start`
(`prepare`), i.e. only after every check of the local runner's start passed, under its start lock: a refused
submit (another payload, a planned job, the kill switch, ...) leaves no spec. It holds what the supervisor
needs: the image digest, the operation's argv (with `/job` as its work directory, the image's interpreter and
a placeholder for the token), the container's limits, the mounts, the docker binary and endpoint (a local
`unix://` socket only: the settings' `docker_host`, else the current context's endpoint; another endpoint is
`Unsupported`, never replaced by a default; the caller's DOCKER_HOST/DOCKER_CONTEXT are never passed through)
and the request digest. A re-send whose request digest (inputs, limits, env digest) differs from a written
spec is `IdempotencyConflict`.

Promises: the local runner's (`adapters/local/compute.py`), plus: a request with `env_digest` must name this
runner's environment (`Refused` otherwise); a request with `inputs` needs each input as a file `in/<name>` of
the job's directory with that digest (`Refused` when missing, `CorruptData` when the bytes differ); a request
with `heartbeat_timeout_s` is `Unsupported`; a Docker daemon that is not linux/<arch of the image> is
`Unsupported`. The supervisor's own exits are recorded by `ContainerExecutor._finish`: the lease running out
(75) as `infrastructure_transient` (the runner lost track of the job: an infrastructure failure, not the
job's, and not a resource the job used up), the backstop (76) as `timeout`, the payload growing beyond
`output_bytes` (77, the supervisor's own look at it by file descriptors) as `compute_resource`, 143 after a
cancel request or under the kill switch as `cancelled`. These codes are reserved: the watchdog reports a
job's own exit with one of them as 1 (`implementation_bug`; the original code is in `job.log`). `reap` first
removes the containers of this ledger whose supervisor is
gone (no live process carries the job's token, and the owner label matches it) and unlinks links and special
files in such a job's `out/`, then concludes the jobs as the local runner does. Quarantine
(`ContainerExecutor.quarantine`) removes the job's container first.

Only operations declared to run in the image are accepted by the settings (`CONTAINER_OPERATIONS`; none of the
registered production operations today: `pipeline.repro` needs the project tree).

Limits (stated, not hidden):

- A supervisor killed by SIGKILL, stopped (SIGSTOP) or starved for longer than `lease_seconds` loses its job:
  the watchdog ends it (75). Until then the container runs on; the job cannot keep it alive past the lease
  (it cannot signal the watchdog). The exited container stays until `reap` removes it.
- A plain executor (`factory reconcile` adopting the job, the CLI's `factory stop`) records the supervisor's
  exit as it records any exit: 75 and 76 as `implementation_bug`. After a supervisor crash, `factory
  reconcile` may record the job `lost` and move `out/` (with the payload) to the quarantine while the
  container still writes into the payload for up to `lease_seconds`; nothing outside that directory is
  touched.
- `out/` is a bind mount and cannot be size-limited by Docker Desktop: it is bounded by the supervisor's look
  at the payload (by directory file descriptors, so a path longer than macOS's 1024 bytes is still counted;
  every `SIZE_EVERY_S` or slower for a large tree), not by the file system: between two looks the job can
  write what the disk takes in that time. The executor's own size look (`dir_bytes`) cannot see such deep
  paths. An output tree deeper than 64 levels or 1024 bytes of relative path fails the job.
- The job's exit code passes through the supervisor: an exit 124 of the job is `implementation_bug`; the wall
  time is the executor's (`timeout`).
- The stage cache key of a container run carries the runner's `env_digest`; since V09 the local key (and
  `orchestration.ledger.code_digest_of`, so every workflow's current request) names the OS and architecture,
  which invalidated every earlier record and workflow id (accepted).
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psutil
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mlops_factory.adapters.container.docker import (
    JOB_LABEL,
    LEDGER_LABEL,
    NAME_PREFIX,
    OWNER_LABEL,
    Docker,
    DockerEndpointRefused,
    DockerUnavailable,
)
from mlops_factory.adapters.container.image import PYTHON, SOURCE_MOUNT, ImageInfo
from mlops_factory.adapters.container.supervise import (
    EXIT_BACKSTOP,
    EXIT_LEASE,
    EXIT_OUTPUT_SIZE,
    EXIT_STOPPED,
    LEASE_DIR,
    SPEC_DIR,
    SPEC_SCHEMA,
    TOKEN_PLACEHOLDER,
    check_outputs,
    owner_digest,
    payload_dir,
    spec_path,
)
from mlops_factory.adapters.local._calls import BoundedCalls
from mlops_factory.adapters.local.compute import LocalComputeRunner
from mlops_factory.canonical import canonical_bytes, digest_file, digest_json
from mlops_factory.contracts.base import Identifier
from mlops_factory.contracts.manifests import ContainerImage, ExecutionTarget, TargetArch
from mlops_factory.control.budget import Budget
from mlops_factory.control.executor import Executor, Operation, Outcome
from mlops_factory.control.ledger import Job, Ledger, LedgerError
from mlops_factory.orchestration.stagecache import environment_digest
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.compute import ComputeRequest, ComputeStatus
from mlops_factory.ports.errors import (
    CorruptData,
    IdempotencyConflict,
    PortUnavailable,
    Refused,
    Unsupported,
)
from mlops_factory.profiles import Profile

ACTOR = "container-compute-runner"
SUPERVISOR_MODULE = "mlops_factory.adapters.container.supervise"
SUBMIT_SCHEMA = "factory.container-job/v1"
JOB_MOUNT = "/job"
INPUT_DIR = "in"
DOCKER_CALL_S = 60.0
SUPERVISOR_RSS_BYTES = (
    512 * 1024 * 1024
)  # the supervisor and its docker CLI (the job's memory is the cgroup's)
LEASE_SECONDS = 10.0
# Registered production operations (`control.operations.registry`) that can run in the image: none today.
CONTAINER_OPERATIONS: frozenset[str] = frozenset()
NOT_IN_CONTAINER: dict[str, str] = {
    "pipeline.repro": "it runs a case pipeline in the project's exclusive workspace (the project tree, "
    ".factory and the stage cache); a container mounts only the job's directory and src/",
}


def ledger_id(paths: FactoryPaths) -> str:
    """A short name of the ledger (its resolved path), for labels."""
    return digest_json({"control_db": str(paths.control_db.resolve())}).removeprefix("sha256:")[:16]


def container_name(paths: FactoryPaths, job_id: str) -> str:
    """The one container name of a job of this ledger."""
    h = digest_json({"ledger": ledger_id(paths), "job": job_id}).removeprefix("sha256:")[:24]
    return f"{NAME_PREFIX}-job-{h}"


def _process_with_token(token: str) -> psutil.Process | None:
    """A process whose command line carries the job token (W04's `_find_by_token`)."""
    for p in psutil.process_iter(["cmdline"]):
        with contextlib.suppress(psutil.Error):
            if token in (p.info["cmdline"] or []):
                return p
    return None


@dataclass(frozen=True)
class ContainerOperation(Operation):
    """A registered operation run in a container: the executor starts its supervising process. The payload
    is checked by the wrapped operation (`inner`)."""

    inner: Operation | None = None

    def argv(self, payload: Mapping[str, Any], token: str, job_dir: Path) -> list[str]:
        if self.inner is None:
            raise ValueError("a container operation wraps a registered operation")
        self.inner.argv(payload, token, Path(JOB_MOUNT))  # raises ValueError for a payload it refuses
        return [
            sys.executable,
            "-I",
            "-m",
            SUPERVISOR_MODULE,
            "--workdir",
            str(job_dir),
            "--job-token",
            token,
        ]


def wrap(operations: Mapping[str, Operation]) -> dict[str, ContainerOperation]:
    return {
        name: ContainerOperation(SUPERVISOR_MODULE, op.allowed_args, False, op.result_manifest, inner=op)
        for name, op in operations.items()
    }


class ContainerSettings(BaseModel):
    """The `kind: container` form of the compute runner settings (`.factory/operator/compute_runner.yaml`):
    the image pinned by its content digest (`python -m mlops_factory.adapters.container.image status` prints
    it), its architecture, the registered operations that run in it (only `CONTAINER_OPERATIONS`), whether
    the project's `src/` is mounted read-only, and optionally the docker endpoint (a local unix socket)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["factory.compute-runner/v1"]
    kind: Literal["container"]
    image: ContainerImage
    arch: TargetArch = "arm64"
    operations: list[Identifier] = Field(min_length=1)
    mount_source: bool = True
    docker_host: str | None = Field(default=None, pattern=r"^unix:///[A-Za-z0-9._/\-]{1,200}$")

    @model_validator(mode="after")
    def _checked(self) -> ContainerSettings:
        if len(set(self.operations)) != len(self.operations):
            raise ValueError("operations: a name is listed twice")
        for name in self.operations:
            if name in NOT_IN_CONTAINER:
                raise ValueError(f"operations: {name} cannot run in a container: {NOT_IN_CONTAINER[name]}")
            if name not in CONTAINER_OPERATIONS:
                raise ValueError(f"operations: {name} is not declared to run in a container")
        return self


class ContainerExecutor(Executor):
    """Today's executor with three additions for container jobs (control/executor.py is not edited):

    - `start` first writes the job's container spec (`ContainerComputeRunner.prepare`), so a spec exists
      only for a request that passed every check of the start (it runs under the local runner's start lock,
      after them);
    - `quarantine` first removes the job's container (only when it is provably the job's) and unlinks links
      and special files in `out/` (the top of `out/` holds nothing the job created; this is defence in depth);
    - `_finish` records the supervisor's exits that are not the job's own: 75 (the watchdog's lease ran out:
      the runner lost track of the job) as `infrastructure_transient`, 76 (the watchdog's backstop wall time)
      as `timeout`, and 143 after a cancel request or under the kill switch as `cancelled`. A plain executor
      (`factory reconcile` adopting the job, `factory stop`) records them as it records any exit."""

    def __init__(self, *args: Any, runner: ContainerComputeRunner, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.runner = runner

    def start(self, job_id: str) -> tuple[Job, subprocess.Popen[bytes]]:
        self.runner.prepare(self.ledger.get_job(job_id))
        return super().start(job_id)

    def quarantine(self, job_id: str, reason: str) -> str | None:
        with contextlib.suppress(DockerUnavailable, LedgerError):
            self.runner.remove_container(self.ledger.get_job(job_id))
        check_outputs(self.job_dir(job_id) / "out")
        if not (self.job_dir(job_id) / "out").is_dir():
            return None
        return super().quarantine(job_id, reason)

    def _finish(
        self, job_id: str, code: int, violation: tuple[str, str] | None, resources: dict[str, float]
    ) -> Outcome:
        if violation is None:
            if code == EXIT_LEASE:
                violation = (
                    "infrastructure_transient",
                    "the container's lease ran out: its supervising process stopped renewing it (exit 75)",
                )
            elif code == EXIT_BACKSTOP:
                violation = ("timeout", "the container's backstop wall time passed (exit 76)")
            elif code == EXIT_OUTPUT_SIZE:
                violation = (
                    "compute_resource",
                    "output size exceeded (the supervisor's look at the payload)",
                )
            elif code == EXIT_STOPPED and (self.stop_flag() or self.ledger.get_job(job_id).cancel_requested):
                violation = ("cancelled", "stopped on request (exit 143)")
        return super()._finish(job_id, code, violation, resources)


class ContainerComputeRunner(LocalComputeRunner):
    """The ComputeRunner over labelled Docker containers, each watched by a local supervising process."""

    def __init__(
        self,
        paths: FactoryPaths,
        operations: Mapping[str, Operation],
        *,
        image: ContainerImage,
        arch: TargetArch = "arm64",
        source: Path | None = None,
        docker: Docker | None = None,
        calls: BoundedCalls | None = None,
        profile: Profile | None = None,
        actor: str = ACTOR,
        poll_seconds: float = 0.2,
        reap_settle_s: float = 1.0,
        pids_limit: int = 512,
        tmpfs_bytes: int = 256 * 1024 * 1024,
        lease_seconds: float = LEASE_SECONDS,
        supervisor_rss_bytes: int = SUPERVISOR_RSS_BYTES,
    ) -> None:
        if not operations:
            raise ValueError("operations: at least one operation runs in a container")
        if source is not None and not source.is_dir():
            raise ValueError("source: the project's src/ directory")
        super().__init__(
            paths,
            wrap(operations),
            profile=profile,
            actor=actor,
            calls=calls,
            poll_seconds=poll_seconds,
            reap_settle_s=reap_settle_s,
        )
        self.inner = dict(operations)
        self.image = image
        self.target = ExecutionTarget(kind="container", os="linux", arch=arch, image=image)
        self.env_digest = environment_digest(self.target)
        self.source = source.resolve() if source is not None else None
        self.docker = docker or Docker()
        self.pids_limit = pids_limit
        self.tmpfs_bytes = tmpfs_bytes
        self.lease_seconds = lease_seconds
        self.supervisor_rss_bytes = supervisor_rss_bytes
        self._ledger_id = ledger_id(paths)
        self._endpoint: tuple[str, str] | None = None  # (docker binary, endpoint) once checked
        self._endpoint_lock = threading.Lock()
        # the request of each submit in progress, for `prepare`: (job id, thread) -> (request, its digest)
        self._pending: dict[tuple[str, int], tuple[ComputeRequest, str]] = {}
        self._pending_lock = threading.Lock()

    @classmethod
    def from_image(
        cls, paths: FactoryPaths, operations: Mapping[str, Operation], info: ImageInfo, **kw: Any
    ) -> ContainerComputeRunner:
        return cls(paths, operations, image=info.container_image(), arch=info.target().arch, **kw)

    @classmethod
    def from_settings(
        cls,
        paths: FactoryPaths,
        settings: ContainerSettings,
        operations: Mapping[str, Operation],
        **kw: Any,
    ) -> ContainerComputeRunner:
        """The runner the settings describe; `operations` are the registered ones the settings list. The
        project's `src/` (below `paths.root`) is mounted when `mount_source` says so."""
        source = paths.root / "src" if settings.mount_source else None
        kw.setdefault("docker", Docker(host=settings.docker_host))
        return cls(paths, operations, image=settings.image, arch=settings.arch, source=source, **kw)

    def __repr__(self) -> str:
        return f"ContainerComputeRunner(image={self.image.digest!r})"

    # ------------------------------------------------------------------ seams

    def _executor(self, ledger: Ledger) -> Executor:
        return self.new_executor(ledger, Budget(ledger).stopped)

    def new_executor(self, ledger: Ledger, stop_flag: Callable[[], bool]) -> ContainerExecutor:
        return ContainerExecutor(
            ledger,
            self.paths,
            self.operations,
            profile=self.profile,
            actor=self.actor,
            stop_flag=stop_flag,
            runner=self,
        )

    def name(self, job_id: str) -> str:
        return container_name(self.paths, job_id)

    def _job_dir(self, job_id: str) -> Path:
        return self.paths.jobs / job_id

    def _submission(self, request: ComputeRequest) -> tuple[dict[str, Any], str]:
        doc: dict[str, Any] = {
            "schema_version": SUBMIT_SCHEMA,
            "job_id": request.job_id,
            "operation": request.operation,
            "args": dict(request.args),
            "positional": list(request.positional),
            "inputs": dict(sorted(request.inputs.items())),
            "env_digest": self.env_digest,
            "limits": request.limits.model_dump(mode="json"),
            "target": self.target.model_dump(mode="json"),
        }
        return doc, digest_json(doc)

    def _daemon(self) -> tuple[str, str]:
        """The docker binary and endpoint, after checking that the endpoint is a local unix socket and that
        the daemon runs linux/<the image's arch>."""
        with self._endpoint_lock:
            if self._endpoint is None:
                try:
                    endpoint = self.docker.endpoint()
                except DockerEndpointRefused as exc:
                    raise Unsupported(str(exc)) from None
                daemon = self.docker.daemon()
                arch = {"aarch64": "arm64", "amd64": "x86_64"}.get(daemon["arch"], daemon["arch"])
                if daemon["os"] != "linux" or arch != self.target.arch:
                    raise Unsupported(
                        f"the Docker daemon is {daemon['os']}/{daemon['arch']}, the image is "
                        f"linux/{self.target.arch}"
                    )
                self._endpoint = (self.docker.binary(), endpoint)
            return self._endpoint

    # ------------------------------------------------------------------ submit

    def _submit(self, request: ComputeRequest, stop: threading.Event) -> ComputeStatus:
        """The checks that write nothing, then the local runner's submit; the spec is written by
        `ContainerExecutor.start` (`prepare`), only after the local runner's checks passed."""
        if request.limits.heartbeat_timeout_s is not None:
            raise Unsupported(f"{request.job_id}: the container runner does not watch a heartbeat")
        if request.env_digest is not None and request.env_digest != self.env_digest:
            raise Refused(f"{request.job_id}: env_digest names another environment than this runner's image")
        _, request_digest = self._submission(request)
        written = self._read_spec_digest(request.job_id)
        if written is not None and written != request_digest:
            raise IdempotencyConflict(f"{request.job_id}: the request differs from the one started")
        if written is None:
            self._check_inputs(request.job_id, request.inputs)
        local = request.model_copy(
            update={
                "env_digest": None,
                "inputs": {},
                "limits": request.limits.model_copy(update={"rss_bytes": self.supervisor_rss_bytes}),
            }
        )
        key = (request.job_id, threading.get_ident())
        with self._pending_lock:
            self._pending[key] = (request, request_digest)
        try:
            return super()._submit(local, stop)
        finally:
            with self._pending_lock:
                self._pending.pop(key, None)

    def _check_inputs(self, job_id: str, inputs: Mapping[str, str]) -> None:
        """Every input is a file `in/<name>` of the job's directory whose bytes match its digest."""
        base = self._job_dir(job_id) / INPUT_DIR
        for name, digest in sorted(inputs.items()):
            rel = Path(name)
            if not name or rel.is_absolute() or ".." in rel.parts or "," in name:
                raise Refused(f"{job_id}: input name {name!a} is not a relative path")
            p = base / rel
            if p.is_symlink() or not p.is_file():
                raise Refused(f"{job_id}: input {name!a} is not a file in the job's {INPUT_DIR}/")
            if digest_file(p) != digest:
                raise CorruptData(f"{job_id}: input {name!a} does not match its digest")

    def _read_spec_digest(self, job_id: str) -> str | None:
        p = spec_path(self._job_dir(job_id))
        if not p.is_file() or p.is_symlink():
            return None
        try:
            return str(json.loads(p.read_text())["request_digest"])
        except (OSError, ValueError, KeyError, TypeError):
            raise PortUnavailable(f"{job_id}: its container spec is unreadable") from None

    def prepare(self, job: Job) -> None:
        """Write the job's container spec, the payload, input and lease directories, right before the
        executor starts the supervisor (under the local runner's start lock, after its checks). Raises
        RuntimeError (which the local runner reports as `PortUnavailable`, nothing started) when this call
        has no prepared request or the daemon cannot be used."""
        with self._pending_lock:
            pending = self._pending.get((job.job_id, threading.get_ident()))
        if pending is None:
            raise RuntimeError(f"{job.job_id}: no container request was prepared in this call")
        request, request_digest = pending
        try:
            binary, endpoint = self._daemon()
        except DockerUnavailable as exc:
            raise RuntimeError(f"docker: {exc}") from None
        inner = self.inner[job.operation]
        argv = inner.argv(job.payload, TOKEN_PLACEHOLDER, Path(JOB_MOUNT))
        job_dir = self._job_dir(job.job_id)
        if any("," in str(p) for p in (job_dir.resolve(), self.source) if p is not None):
            raise RuntimeError(f"{job.job_id}: a mounted path contains ',' (docker --mount cannot name it)")
        spec = {
            "schema": SPEC_SCHEMA,
            "job_id": job.job_id,
            "ledger_id": self._ledger_id,
            "name": self.name(job.job_id),
            "image": self.image.digest,
            "platform": f"linux/{self.target.arch}",
            "docker": binary,
            "docker_host": endpoint,
            "argv": [PYTHON, *argv[1:]],
            "wall_seconds": request.limits.wall_seconds,
            "grace_seconds": request.limits.grace_seconds,
            "rss_bytes": request.limits.rss_bytes,
            "log_bytes": request.limits.log_bytes,
            "pids_limit": self.pids_limit,
            "tmpfs_bytes": self.tmpfs_bytes,
            "source": str(self.source) if self.source is not None else None,
            "source_mount": SOURCE_MOUNT,
            "lease_seconds": self.lease_seconds,
            "request_digest": request_digest,
            "output_bytes": request.limits.output_bytes,
        }
        spec_dir = job_dir / SPEC_DIR
        (spec_dir / LEASE_DIR).mkdir(parents=True, exist_ok=True, mode=0o700)
        (job_dir / INPUT_DIR).mkdir(exist_ok=True)
        payload_dir(job_dir).mkdir(parents=True, exist_ok=True)
        if spec_path(job_dir).exists():
            if self._read_spec_digest(job.job_id) != request_digest:
                raise RuntimeError(f"{job.job_id}: the request differs from the one prepared")
            return
        tmp = spec_dir / f".spec-{os.getpid()}-{threading.get_ident()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(canonical_bytes(spec))
        try:
            os.link(tmp, spec_path(job_dir))  # never replaces a spec another call wrote first
        except FileExistsError:
            if self._read_spec_digest(job.job_id) != request_digest:
                raise RuntimeError(f"{job.job_id}: the request differs from the one prepared") from None
        finally:
            tmp.unlink()

    # ------------------------------------------------------------------ containers

    def remove_container(self, job: Job) -> bool:
        """Remove the job's container when it is provably the job's (labels: this ledger, the job, the digest
        of the ledger's token). False when there is none, or it is not provably the job's."""
        c = self.docker.inspect_container(self.name(job.job_id), timeout=DOCKER_CALL_S)
        if c is None or not self._provably(job, c.labels):
            return False
        self.docker.remove_container(c.name, timeout=DOCKER_CALL_S)
        return True

    def _provably(self, job: Job, labels: Mapping[str, str]) -> bool:
        return (
            job.job_token is not None
            and labels.get(LEDGER_LABEL) == self._ledger_id
            and labels.get(JOB_LABEL) == job.job_id
            and labels.get(OWNER_LABEL) == owner_digest(job.job_token)
        )

    def _reap(self, stop: threading.Event) -> list[str]:
        try:
            self._remove_orphans()
        except DockerUnavailable as exc:
            raise PortUnavailable(f"reap: docker: {exc}") from None
        return super()._reap(stop)

    def _remove_orphans(self) -> None:
        """Remove this ledger's containers whose supervising process is gone (no live process carries the
        job's token) and that are provably the job's; unlink links and special files in such a job's `out/`
        before the local runner concludes it."""
        with self._ledger() as ledger:
            for name in self.docker.containers({LEDGER_LABEL: self._ledger_id}, timeout=DOCKER_CALL_S):
                c = self.docker.inspect_container(name, timeout=DOCKER_CALL_S)
                if c is None:
                    continue
                try:
                    job = ledger.get_job(c.labels.get(JOB_LABEL, ""))
                except LedgerError:
                    continue  # no such job in this ledger: not ours to judge
                if name != self.name(job.job_id) or not self._provably(job, c.labels):
                    continue
                if _process_with_token(str(job.job_token)) is not None:
                    continue  # its supervisor is alive
                self.docker.remove_container(name, timeout=DOCKER_CALL_S)
            for job in ledger.jobs(states=("reserved", "running")):
                out = self._job_dir(job.job_id) / "out"
                if (
                    job.operation in self.operations
                    and job.job_token
                    and out.is_dir()
                    and not out.is_symlink()
                    and _process_with_token(job.job_token) is None
                ):
                    check_outputs(out)


__all__ = [
    "ACTOR",
    "CONTAINER_OPERATIONS",
    "NOT_IN_CONTAINER",
    "ContainerComputeRunner",
    "ContainerExecutor",
    "ContainerOperation",
    "ContainerSettings",
    "container_name",
    "ledger_id",
    "owner_digest",
]
