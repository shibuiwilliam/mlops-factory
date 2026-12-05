"""The stage cache that replaces DVC's "run only what changed" (J02, ADR-0068 decision 3).

Key = digest of {C03's `stage_cache_key` (code digests, declared params, input digests; upstream outputs
included, so content-addressed reuse works the way DVC's did), the stage's DECLARED OUTPUT SET, and the
numerics environment (Python version, `.python-version`, the profile's thread caps, and since V09 the
operating system and architecture of this machine)}. `uv.lock` is a code dependency of every stage, so it is
part of the key too. A run outside this machine (a container, V09; a remote endpoint, V12) adds its runner's
environment digest (`env_digest`, `environment_digest(target)`: kind, OS, architecture, the image's content
digest, the endpoint id); a local key has no such field.

V09 (key schema v3; every earlier stage cache record misses with `key_changed`, accepted): the environment
facts gained `os` and `arch` (`platform.system()` and `platform.machine()`, normalised: "darwin"/"linux",
"arm64"/"x86_64"), so a record made on macOS never matches a key computed on Linux, or on another
architecture. A container run's key also carries the digest of its execution target, which names the image
by its content digest, so a record from a local run, from a container, or from another image never matches.
`orchestration.ledger.code_digest_of` digests the same facts, so V09 also changed every workflow's code
digest: each case's current request turned stale and its workflow id changed (accepted with the invalidation).

Records live at `.factory/work/<case>/.stage-cache/<stage>.json`:

    {"schema", "stage", "key", "outputs": [{"path", "digest"}], "created_at"}

A lookup is a HIT only if the recorded key equals the requested key, the recorded output PATH SET equals
the declared set exactly (an empty, partial or foreign list is `outputs_mismatch`), AND every recorded
output still exists with the recorded digest. Otherwise it is a MISS with a reason code (`no_record`,
`key_changed`, `outputs_mismatch`, `output_missing`, `output_changed`, `record_unreadable`). A hit is a
replay of an earlier run, never a new run: `RunKind` keeps the two apart.

The same directory holds one in-progress marker per stage (`<stage>.inprogress.json`), created
exclusively before a stage is started. It records its OWNER (pid and process start time) and, once
known, the job id and job token. It ends in one of two ways: the owner removes it when the outcome is
recorded (`end`), or, on any exception between `begin` and `end`, the owner rewrites it as the terminal
state `failed_unrecorded` with a reason code (`resolve`). A marker whose owner is gone while it still
says `running` is `owner_dead` (the worker was killed). None of these states is retried automatically:
`clear_marker(stage, reason)` is the audited, human/controller-only way to release a stage, and it
refuses while the owner or any process carrying the job token is alive. Every `resolve` and
`clear_marker` is appended to `.stage-cache/audit.jsonl`.

All writes are atomic (temp file, fsync, rename, directory fsync) and mode 0600 in a 0700 directory.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import psutil

from mlops_factory.canonical import digest_file, digest_json, is_digest
from mlops_factory.contracts.base import _rel_path as rel_path
from mlops_factory.contracts.manifests import MACHINE_ARCH, ExecutionTarget
from mlops_factory.contracts.pipeline_spec import (
    PipelineSpec,
    PipelineSpecError,
    digest_path,
    stage_cache_key_from_files,
)
from mlops_factory.orchestration.spec import normalise_params
from mlops_factory.paths import FactoryPaths

CACHE_SCHEMA = "factory.stage-cache/v1"
KEY_SCHEMA = "factory.stage-cache.key/v3"  # v3 (V09): the environment facts name the OS and architecture
REMOTE_ENV_FIELD = "runner_environment"  # only in the key of a run outside this machine (P06; V09, V12)
ENVIRONMENT_SCHEMA = "factory.execution-environment/v1"
CACHE_DIR = ".stage-cache"
TOKEN_ENV = "FACTORY_JOB_TOKEN"  # noqa: S105 - the env var name the executor puts the job token in
_NAME = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")
_REASON = re.compile(r"^[a-z0-9_.:\-]{1,40}$")

# lookup / miss reasons
NO_RECORD = "no_record"
KEY_CHANGED = "key_changed"
OUTPUTS_MISMATCH = "outputs_mismatch"
OUTPUT_MISSING = "output_missing"
OUTPUT_CHANGED = "output_changed"
RECORD_UNREADABLE = "record_unreadable"

# marker states
RUNNING = "running"
FAILED_UNRECORDED = "failed_unrecorded"
OWNER_DEAD = "owner_dead"
LIVE = "live"
UNREADABLE = "unreadable"


class StageCacheError(RuntimeError):
    pass


class MarkerOwnerAlive(StageCacheError):
    """`clear_marker` refused: the owner (or a process with the job token) is still alive."""


class RunKind(StrEnum):
    """How a stage's outputs came to be in this delivery. `HIT` is never a new run."""

    HIT = "hit"
    RAN = "ran"


@dataclass(frozen=True)
class OutputRecord:
    path: str
    digest: str


@dataclass(frozen=True)
class CacheRecord:
    stage: str
    key: str
    outputs: tuple[OutputRecord, ...]
    created_at: str

    def digests(self) -> dict[str, str]:
        return {o.path: o.digest for o in self.outputs}


@dataclass(frozen=True)
class Lookup:
    kind: RunKind | None  # RunKind.HIT, or None for a miss (the stage has to run)
    reason: str  # "cache_hit" or the miss reason
    record: CacheRecord | None = None
    detail: tuple[str, ...] = field(default=())

    @property
    def hit(self) -> bool:
        return self.kind is RunKind.HIT


@dataclass(frozen=True)
class MarkerStatus:
    """`state`: none | live | owner_dead | failed_unrecorded | unreadable."""

    state: str
    doc: dict[str, Any] | None = None

    @property
    def blocks(self) -> bool:
        return self.state != "none"


def _check_name(label: str, value: str) -> str:
    if not _NAME.match(value):
        raise StageCacheError(f"invalid {label} name")
    return value


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    _fsync_dir(path.parent)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def process_alive(pid: int, create_time: float | None) -> bool:
    """True if `pid` is the process that started at `create_time` (a reused pid does not count)."""
    if create_time is None:
        return False
    try:
        p = psutil.Process(pid)
        return abs(p.create_time() - create_time) < 0.05 and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def processes_with_token(token: str | None) -> list[psutil.Process]:
    """Processes whose environment carries the job token (the technique `executor.is_owned` relies on
    for its cmdline, applied to the environment so a child that re-parented or called setsid() is still
    found). A process whose environment cannot be read is not matched: that is the stated limit."""
    if not token:
        return []
    me = os.getpid()
    found = []
    for p in psutil.process_iter():
        if p.pid == me:
            continue
        try:
            if p.environ().get(TOKEN_ENV) == token and p.status() != psutil.STATUS_ZOMBIE:
                found.append(p)
        except (psutil.Error, OSError):
            continue
    return found


def host_platform() -> dict[str, str]:
    """This machine's operating system and architecture, in the spelling of `ExecutionTarget`
    (`platform.machine()` says arm64 on macOS and aarch64 on Linux for the same architecture). An unknown
    value is kept as it is (lower case), so it still separates keys."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    return {"os": system, "arch": MACHINE_ARCH.get(machine, machine)}


def environment_digest(target: ExecutionTarget) -> str:
    """The digest of the environment a run outside this machine executes in: its kind, OS, architecture, the
    image's CONTENT digest (the tag in `image.ref` is informative only and is left out, so one image under
    two tags is one environment) and the endpoint id. A local target has none: its environment is the facts
    of `StageCache.environment_facts`."""
    if target.kind == "local":
        raise StageCacheError("a local run has no runner environment digest; its facts are in the key")
    return digest_json(
        {
            "schema": ENVIRONMENT_SCHEMA,
            "kind": target.kind,
            "os": target.os,
            "arch": target.arch,
            "image": target.image.digest if target.image is not None else None,
            "endpoint_id": target.endpoint_id,
        }
    )


class StageCache:
    def __init__(self, root: Path, case: str) -> None:
        self.root = root
        self.case = _check_name("case", case)
        self.paths = FactoryPaths(root)

    @property
    def directory(self) -> Path:
        return self.paths.work / self.case / CACHE_DIR

    def record_path(self, stage: str) -> Path:
        return self.directory / f"{_check_name('stage', stage)}.json"

    def marker_path(self, stage: str) -> Path:
        return self.directory / f"{_check_name('stage', stage)}.inprogress.json"

    @property
    def audit_path(self) -> Path:
        return self.directory / "audit.jsonl"

    # ------------------------------------------------------------------ key

    def environment_facts(self, threads: Mapping[str, str] | None = None) -> dict[str, Any]:
        """What changes numerics without changing a file: interpreter, `.python-version`, thread caps, and
        this machine's operating system and architecture (V09)."""
        pv = self.root / ".python-version"
        return {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "python_version_file": digest_file(pv) if pv.is_file() else None,
            "threads": dict(sorted((threads or {}).items())),
            **host_platform(),
        }

    def key(
        self,
        spec: PipelineSpec,
        stage: str,
        params_doc: Mapping[str, Any],
        *,
        threads: Mapping[str, str] | None = None,
        env_digest: str | None = None,
    ) -> str:
        """The cache key of `stage`: C03's key over files, params and inputs read from the project tree,
        bound to the declared output set and the numerics environment.

        `env_digest` (P06; V09): the `ComputeRequest.env_digest` of a ComputeRunner that runs the stage
        outside this machine (`environment_digest(target)`: the container runner's `env_digest`, V09), whose
        environment the facts above do not describe. It joins the key only then. A local run passes none (the
        local runner refuses a request that carries one)."""
        base = stage_cache_key_from_files(spec, stage, self.root, normalise_params(spec, stage, params_doc))
        doc: dict[str, Any] = {
            "schema": KEY_SCHEMA,
            "stage_key": base,
            "outputs": sorted(spec.stage(stage).outputs),
            "environment": self.environment_facts(threads),
        }
        if env_digest is not None:
            if not is_digest(env_digest):
                raise StageCacheError("env_digest is not a sha256 digest")
            doc[REMOTE_ENV_FIELD] = env_digest
        return digest_json(doc)

    # ------------------------------------------------------------------ records

    def read(self, stage: str) -> CacheRecord | None:
        path = self.record_path(stage)
        if not path.exists():
            return None
        try:
            doc = json.loads(path.read_text())
            if doc["schema"] != CACHE_SCHEMA or doc["stage"] != stage or not is_digest(doc["key"]):
                raise ValueError("shape")
            outs = []
            for o in doc["outputs"]:
                if not is_digest(o["digest"]):
                    raise ValueError("digest")
                outs.append(OutputRecord(rel_path(o["path"]), o["digest"]))
            return CacheRecord(stage, doc["key"], tuple(outs), str(doc["created_at"]))
        except (OSError, ValueError, KeyError, TypeError):
            raise StageCacheError("stage cache record is unreadable") from None

    def lookup(self, stage: str, key: str, declared_outputs: Sequence[str]) -> Lookup:
        """A hit only if the key matches, the recorded paths are exactly the declared outputs, and every
        recorded output is intact."""
        try:
            rec = self.read(stage)
        except StageCacheError:
            return Lookup(None, RECORD_UNREADABLE)
        if rec is None:
            return Lookup(None, NO_RECORD)
        if rec.key != key:
            return Lookup(None, KEY_CHANGED, rec)
        recorded = {o.path for o in rec.outputs}
        if len(rec.outputs) != len(recorded) or recorded != set(declared_outputs):
            return Lookup(None, OUTPUTS_MISMATCH, rec, tuple(sorted(recorded ^ set(declared_outputs))))
        missing, changed = [], []
        for out in rec.outputs:
            target = self.root / out.path
            if not (target.exists() or target.is_symlink()):
                missing.append(out.path)
                continue
            try:
                now = digest_path(self.root, out.path)
            except PipelineSpecError:
                changed.append(out.path)
                continue
            if now != out.digest:
                changed.append(out.path)
        if missing:
            return Lookup(None, OUTPUT_MISSING, rec, tuple(missing))
        if changed:
            return Lookup(None, OUTPUT_CHANGED, rec, tuple(changed))
        return Lookup(RunKind.HIT, "cache_hit", rec)

    def record(self, stage: str, key: str, outputs: Iterable[str]) -> CacheRecord:
        """Record that `stage` produced `outputs` under `key` (digests are computed now)."""
        recs = tuple(OutputRecord(rel_path(p), digest_path(self.root, p)) for p in outputs)
        if not recs:
            raise StageCacheError("a stage records at least one output")
        rec = CacheRecord(stage, key, recs, _now())
        doc = {
            "schema": CACHE_SCHEMA,
            "stage": stage,
            "key": key,
            "outputs": [{"path": o.path, "digest": o.digest} for o in recs],
            "created_at": rec.created_at,
        }
        _atomic_write(self.record_path(stage), json.dumps(doc, indent=1, sort_keys=True).encode())
        return rec

    def forget(self, stage: str) -> None:
        with contextlib.suppress(FileNotFoundError):
            self.record_path(stage).unlink()

    # ------------------------------------------------------------------ in-progress markers

    def _audit(self, action: str, stage: str, reason: str, doc: Mapping[str, Any] | None) -> None:
        entry = {
            "ts": _now(),
            "action": action,
            "stage": stage,
            "reason": reason,
            "marker": {
                k: (doc or {}).get(k) for k in ("key", "attempt", "job_id", "state", "reason", "owner")
            },
            "by_pid": os.getpid(),
        }
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.audit_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "ab") as fh:
            fh.write(json.dumps(entry, sort_keys=True).encode() + b"\n")
            fh.flush()
            os.fsync(fh.fileno())

    def begin(self, stage: str, key: str, attempt: int) -> bool:
        """Create the marker exclusively, owned by this process. False if one exists (an earlier delivery
        did not finish and nobody has cleared it)."""
        path = self.marker_path(stage)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return False
        me = psutil.Process()
        doc = {
            "stage": stage,
            "key": key,
            "attempt": attempt,
            "state": RUNNING,
            "reason": None,
            "job_id": None,
            "job_token": None,
            "owner": {"pid": me.pid, "create_time": me.create_time()},
            "started_at": _now(),
        }
        with os.fdopen(fd, "wb") as fh:
            fh.write(json.dumps(doc, sort_keys=True).encode())
            fh.flush()
            os.fsync(fh.fileno())
        _fsync_dir(path.parent)
        return True

    def marker(self, stage: str) -> dict[str, Any] | None:
        path = self.marker_path(stage)
        if not path.exists():
            return None
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            return {"unreadable": True}
        return doc if isinstance(doc, dict) else {"unreadable": True}

    def marker_status(self, stage: str) -> MarkerStatus:
        doc = self.marker(stage)
        if doc is None:
            return MarkerStatus("none")
        if doc.get("unreadable") or not isinstance(doc.get("owner"), dict):
            return MarkerStatus(UNREADABLE, doc)
        if doc.get("state") == FAILED_UNRECORDED:
            return MarkerStatus(FAILED_UNRECORDED, doc)
        owner = doc["owner"]
        if process_alive(int(owner.get("pid", -1)), owner.get("create_time")):
            return MarkerStatus(LIVE, doc)
        return MarkerStatus(OWNER_DEAD, doc)

    def _update_marker(self, stage: str, **changes: Any) -> dict[str, Any]:
        doc = self.marker(stage)
        if doc is None or doc.get("unreadable"):
            raise StageCacheError("no readable in-progress marker to update")
        doc.update(changes)
        _atomic_write(self.marker_path(stage), json.dumps(doc, sort_keys=True).encode())
        return doc

    def set_marker_job(self, stage: str, job_id: str, job_token: str | None = None) -> None:
        self._update_marker(stage, job_id=job_id, job_token=job_token)

    def set_marker_token(self, stage: str, job_token: str) -> None:
        self._update_marker(stage, job_token=job_token)

    def resolve(self, stage: str, reason: str) -> None:
        """Rewrite the marker as the terminal state `failed_unrecorded` (never leave `running` without a
        live owner). Audited. Does nothing if there is no marker."""
        if not _REASON.match(reason):
            raise StageCacheError("a resolution needs a short reason code")
        if self.marker(stage) is None:
            return
        doc = self._update_marker(stage, state=FAILED_UNRECORDED, reason=reason, resolved_at=_now())
        self._audit("resolve", stage, reason, doc)

    def end(self, stage: str) -> None:
        """The owner's normal removal once the outcome of its delivery is recorded."""
        with contextlib.suppress(FileNotFoundError):
            self.marker_path(stage).unlink()
            _fsync_dir(self.directory)

    def clear_marker(self, stage: str, reason: str) -> bool:
        """Release a stage whose earlier delivery did not finish. For a human or the controller, after
        classifying the case; audited. Refuses (`MarkerOwnerAlive`) while the owner process is alive or
        any process carries the job token. Returns False when there was no marker."""
        if not _REASON.match(reason):
            raise StageCacheError("clearing a marker needs a short reason code")
        status = self.marker_status(stage)
        if status.state == "none":
            return False
        doc = status.doc or {}
        if status.state == LIVE:
            raise MarkerOwnerAlive("the owner of this marker is still running")
        if processes_with_token(doc.get("job_token")):
            raise MarkerOwnerAlive("a process carrying the job token is still running")
        self._audit("clear_marker", stage, reason, doc)
        with contextlib.suppress(FileNotFoundError):
            self.marker_path(stage).unlink()
            _fsync_dir(self.directory)
        return True


__all__ = [
    "FAILED_UNRECORDED",
    "KEY_CHANGED",
    "LIVE",
    "NO_RECORD",
    "OUTPUTS_MISMATCH",
    "OUTPUT_CHANGED",
    "OUTPUT_MISSING",
    "OWNER_DEAD",
    "RECORD_UNREADABLE",
    "TOKEN_ENV",
    "CacheRecord",
    "Lookup",
    "MarkerOwnerAlive",
    "MarkerStatus",
    "OutputRecord",
    "RunKind",
    "StageCache",
    "StageCacheError",
    "environment_digest",
    "host_platform",
    "process_alive",
    "processes_with_token",
]
