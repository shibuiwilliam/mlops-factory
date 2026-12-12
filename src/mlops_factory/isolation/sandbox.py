"""Run a frozen candidate's `predict` in a restricted container (Q02, ADR-0062).

    run_candidate(paths, candidate, records, image_ref=...)  -> CandidateRun (checked outputs)
    stage(paths, candidate, records, dest)                   -> Staged   (lower level)
    run_staged(image_ref, staged, limits)                    -> RawRun   (lower level)

Staging (on the host, trusted):
- the candidate must pass R02 (`require_intact`); its bundle is read once and written to
  `<stage>/candidate/objects/...`, and the copy is verified again (object digest, members, the
  candidate digest of `candidate.json`, the loader file checks: no pickle stream, skops allowlist);
- the code the candidate executes (`CODE_FILES` and the case package) is read once and written to
  `<stage>/candidate/code/`; every file the bundle's source snapshot lists must have the recorded
  digest, and the case package must be exactly the snapshot's (else `candidate_code_changed`);
- the records (features only; the caller builds them without row ids or labels) are written to
  `<stage>/input/records.json`.

Running (`run_staged`): the stage is re-hashed, a container is *created* (never started yet) with
`--network none`, `--read-only`, a size-limited `noexec` tmpfs on /tmp, `--cap-drop ALL`,
`no-new-privileges`, `--ipc none`, PID/CPU/RAM limits, the non-root image user, no logging driver,
and exactly two read-only bind mounts (`/candidate`, `/input`). Its `docker inspect` is checked
against these requirements (`config_problems`); a container the daemon did not restrict as asked
is removed without starting (`container_config`). It is then started attached: stdout is read up to
`Limits.max_stdout(rows)` bytes (more kills the container: `output_size`), stderr is only counted
and hashed (never stored, returned or logged), and the wall time is bounded (`timeout`). After the
run the stage is re-hashed again (a change while it ran is `candidate_changed`). The container is
created with `--rm` and removed by name in any case.

The outputs are parsed once from the bounded bytes (strict JSON), copied into plain values and
checked against the frozen output schema from the verified bundle (`check_outputs`). Nothing the
container writes is read from disk: there is no writable mount.

Never passed to the container: labels, row ids, the operator area, tokens, the Docker socket,
`DOCKER_HOST`, the host environment or home. The docker CLI itself gets only its own settings
(`image.docker_env`).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlops_factory.canonical import CanonicalError, digest_bytes, loads_strict
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation.cases import (
    CoverageError,
    OutputSchemaError,
    check_outputs,
    output_fields,
    plain_outputs,
)
from mlops_factory.lineage.docs import LineageError
from mlops_factory.lineage.freeze import (
    FreezeRefused,
    bundle_members,
    bundle_object_digest,
    check_artifact_file,
    require_intact,
)
from mlops_factory.objects import MANIFEST, ObjectError, object_dir, verify
from mlops_factory.paths import FactoryPaths

from .image import (
    IMAGE_ENV,
    LABEL,
    LABEL_KEY,
    NAME_PREFIX,
    ROLE_LABEL,
    SANDBOX_USER,
    DockerUnavailable,
    docker,
    docker_bin,
    docker_env,
)

SUPPORTED_CASES: tuple[str, ...] = ("anomaly_demo",)
PACKAGE = "mlops_factory"
# the anomaly Predictor's import closure outside its case package (checked by a test against a
# fresh interpreter's sys.modules); the case package `cases/<case>/**/*.py` is added per candidate
CODE_FILES: tuple[str, ...] = (
    "__init__.py",
    "_psutil_compat.py",
    "canonical.py",
    "caseids.py",
    "skops_io.py",
    "cases/__init__.py",
    "contracts/__init__.py",
    "contracts/base.py",
    "contracts/contracts.py",
    "contracts/manifests.py",
    "contracts/registry.py",
    "contracts/tasks.py",
    "data/__init__.py",
    "data/validate.py",
    "interfaces/__init__.py",
    "interfaces/predictor.py",
)
SNAPSHOT_PREFIX = "src/mlops_factory/"
CANDIDATE_MOUNT = "/candidate"
INPUT_MOUNT = "/input"
RUNNER = "runner.py"
INPUT_NAME = "records.json"
EXIT_REJECTED = 3
# environment variables a candidate container may have: the base image's own and IMAGE_ENV
ALLOWED_ENV = frozenset(
    {"PATH", "LANG", "GPG_KEY", "PYTHON_VERSION", "PYTHON_SHA256", *(k for k, _ in IMAGE_ENV)}
)
FORBIDDEN_MOUNT_CHARS = (",", "=", "\n")


class SandboxRefused(RuntimeError):
    """The candidate could not be run in the sandbox, or its outputs are not usable.

    `reason` is a stable code (`predictor_load`, `candidate_changed`, `candidate_code_changed`,
    `case_not_supported`, `container_config`, `predictor_error`, `coverage`, `output_schema`,
    `output_size`, `timeout`, `resource_limit`, `docker_unavailable`); `detail` names counts, codes
    and digests only, never anything the candidate wrote."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"isolated run refused ({reason}): {detail}")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class Limits:
    cpus: float = 1.0
    memory_mb: int = 768
    pids: int = 64
    tmpfs_mb: int = 16
    nofile: int = 256
    timeout_s: float = 120.0
    max_stderr_bytes: int = 64 * 1024  # counted beyond this, never kept
    bytes_per_row: int = 512

    def max_stdout(self, rows: int) -> int:
        return max(rows, 0) * self.bytes_per_row + 4096

    def as_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Staged:
    root: Path
    candidate: str
    case: str
    bundle_rel: str  # the bundle directory relative to the candidate mount
    rows: int
    digests: Mapping[str, str]  # every staged file (relative to `root`) -> digest

    @property
    def candidate_dir(self) -> Path:
        return self.root / "candidate"

    @property
    def input_dir(self) -> Path:
        return self.root / "input"

    def default_command(self) -> list[str]:
        return ["-I", "-B", f"{CANDIDATE_MOUNT}/{RUNNER}", f"{CANDIDATE_MOUNT}/{self.bundle_rel}"]


@dataclass(frozen=True)
class RawRun:
    """What the host observed of one container run. `stdout` is at most the limit (+1 byte);
    stderr is never kept (byte count and digest of the first `max_stderr_bytes` only)."""

    container: str
    exit_code: int
    stdout: bytes
    stdout_overflow: bool
    stderr_bytes: int
    stderr_digest: str
    timed_out: bool
    seconds: float
    inspect: Mapping[str, Any] = field(default_factory=dict)

    def facts(self) -> dict[str, Any]:
        return {
            "container": self.container,
            "exit_code": self.exit_code,
            "stdout_bytes": len(self.stdout),
            "stdout_overflow": self.stdout_overflow,
            "stderr_bytes": self.stderr_bytes,
            "stderr_digest": self.stderr_digest,
            "timed_out": self.timed_out,
            "seconds": round(self.seconds, 3),
        }


@dataclass(frozen=True)
class CandidateRun:
    candidate: str
    image: str
    outputs: list[dict[str, Any]]
    raw: RawRun
    limits: Limits

    def facts(self) -> dict[str, Any]:
        return {"image": self.image, "limits": self.limits.as_json(), **self.raw.facts()}


# ----------------------------------------------------------------------------- staging


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_regular(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise SandboxRefused("candidate_changed", f"{path.name} is not a regular file")
    return path.read_bytes()


def _write(dest: Path, data: bytes, mode: int = 0o644) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    dest.chmod(mode)


def _case_files(case: str) -> list[str]:
    case_dir = package_root() / "cases" / case
    return sorted(
        f"cases/{case}/{p.relative_to(case_dir).as_posix()}"
        for p in case_dir.rglob("*.py")
        if "__pycache__" not in p.parts
    )


def _snapshot(bundle_dir: Path, man: CandidateManifest) -> dict[str, str]:
    data = _read_regular(bundle_dir / "source" / "snapshot.json")
    if digest_bytes(data) != man.source_snapshot:
        raise SandboxRefused("candidate_changed", "the bundle's source snapshot does not match the candidate")
    try:
        doc = loads_strict(data.decode("utf-8"))
    except (CanonicalError, ValueError) as exc:
        raise SandboxRefused("candidate_changed", "the bundle's source snapshot is unreadable") from exc
    files = doc.get("files") if isinstance(doc, dict) else None
    if not isinstance(files, list):
        raise SandboxRefused("candidate_changed", "the bundle's source snapshot lists no files")
    return {str(f.get("path")): str(f.get("sha256")) for f in files if isinstance(f, Mapping)}


def _code(man: CandidateManifest, snapshot: Mapping[str, str]) -> dict[str, bytes]:
    """The code the candidate runs, read once; checked against the bundle's source snapshot."""
    root = package_root()
    case_files = _case_files(man.case)
    out: dict[str, bytes] = {}
    for rel in (*CODE_FILES, *case_files):
        out[rel] = _read_regular(root / rel)
    problems: list[str] = []
    recorded_case = {
        k.removeprefix(SNAPSHOT_PREFIX)
        for k in snapshot
        if k.startswith(f"{SNAPSHOT_PREFIX}cases/{man.case}/") and k.endswith(".py")
    }
    if not recorded_case:
        problems.append(f"the source snapshot records no code for case {man.case}")
    if recorded_case != set(case_files):
        problems.append("the case package's files differ from the snapshot's")
    for rel, data in out.items():
        want = snapshot.get(SNAPSHOT_PREFIX + rel)
        if want is not None and want != digest_bytes(data):
            problems.append(f"{rel} differs from the frozen snapshot")
    if problems:
        raise SandboxRefused("candidate_code_changed", "; ".join(problems[:6]))
    return out


def _check_staged_bundle(store: Path, obj: str, man: CandidateManifest) -> None:
    try:
        members = verify(store, obj)
    except ObjectError as exc:
        raise SandboxRefused("candidate_changed", f"the staged bundle does not verify: {exc}") from exc
    if members != bundle_members(man):
        raise SandboxRefused("candidate_changed", "the staged bundle's members differ from the candidate")
    base = object_dir(store, obj)
    if digest_bytes((base / "candidate.json").read_bytes()) != man.content_digest():
        raise SandboxRefused("candidate_changed", "the staged candidate.json is not the candidate")
    for a in man.artifacts:
        try:
            check_artifact_file(base / "artifacts" / a.path, a.loader, a.trusted_types)
        except FreezeRefused as exc:
            raise SandboxRefused("predictor_load", f"artifact {a.path}: {exc.detail}") from exc


def _tree_digests(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for d in dirnames:
            if Path(dirpath, d).is_symlink():
                out[Path(dirpath, d).relative_to(root).as_posix()] = "symlink"
        for name in filenames:
            p = Path(dirpath, name)
            rel = p.relative_to(root).as_posix()
            out[rel] = "symlink" if p.is_symlink() else digest_bytes(p.read_bytes())
    return out


def stage(
    paths: FactoryPaths,
    candidate: str,
    records: Sequence[Mapping[str, Any]],
    dest: Path,
    *,
    overlay: Mapping[str, bytes] | None = None,
) -> Staged:
    """Write the verified candidate, its code and the records below `dest` (created, must not exist).

    `overlay` ({path relative to the candidate mount: bytes}) is written over the staged candidate
    after the checks: the probes and malicious-candidate scenarios use it to run other code in the
    same sandbox (in this profile the candidate's code is untrusted anyway)."""
    try:
        man = require_intact(paths, candidate)
    except (LineageError, OSError, ValueError) as exc:
        raise SandboxRefused(
            "predictor_load", f"the candidate does not verify ({type(exc).__name__})"
        ) from exc
    if man.case not in SUPPORTED_CASES:
        raise SandboxRefused("case_not_supported", f"case {man.case} has no isolated runner")
    real = Path(os.path.realpath(dest))
    if any(ch in str(real) for ch in FORBIDDEN_MOUNT_CHARS):
        raise SandboxRefused("container_config", "the stage directory path cannot be mounted safely")
    real.mkdir(parents=True, exist_ok=False)
    real.chmod(0o755)
    obj = bundle_object_digest(man)
    src = object_dir(paths.objects, obj)
    store = real / "candidate" / "objects"
    staged_bundle = object_dir(store, obj)
    for rel in [*sorted(bundle_members(man)), MANIFEST]:
        _write(staged_bundle / rel, _read_regular(src / rel))
    _check_staged_bundle(store, obj, man)
    code = _code(man, _snapshot(staged_bundle, man))
    for rel, data in code.items():
        _write(real / "candidate" / "code" / PACKAGE / rel, data)
    _write(real / "candidate" / RUNNER, Path(__file__).with_name(RUNNER).read_bytes())
    plain = [dict(r) for r in records]
    _write(real / "input" / INPUT_NAME, json.dumps(plain, allow_nan=False, separators=(",", ":")).encode())
    for rel, data in (overlay or {}).items():
        target = (real / "candidate" / rel).resolve()
        if not target.is_relative_to((real / "candidate").resolve()):
            raise SandboxRefused("container_config", "an overlay path leaves the candidate directory")
        _write(target, data)
    for d in (real, *(p for p in real.rglob("*") if p.is_dir())):
        d.chmod(0o755)
    return Staged(
        root=real,
        candidate=candidate,
        case=man.case,
        bundle_rel=staged_bundle.relative_to(real / "candidate").as_posix(),
        rows=len(plain),
        digests=_tree_digests(real),
    )


def staged_problems(staged: Staged) -> list[str]:
    now = _tree_digests(staged.root)
    changed = sorted(k for k in now.keys() | staged.digests.keys() if now.get(k) != staged.digests.get(k))
    return [f"{len(changed)} staged files changed: {changed[:5]}"] if changed else []


# ----------------------------------------------------------------------------- the container


def container_args(
    image_ref: str, name: str, staged: Staged, limits: Limits, command: Sequence[str] | None = None
) -> list[str]:
    nofile = int(limits.nofile)
    return [
        "--name",
        name,
        "--rm",
        "--label",
        LABEL,
        "--label",
        f"{ROLE_LABEL}=candidate-run",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,nodev,size={int(limits.tmpfs_mb)}m,mode=1777",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges=true",
        "--ipc",
        "none",
        "--pids-limit",
        str(int(limits.pids)),
        "--cpus",
        f"{float(limits.cpus):g}",
        "--memory",
        f"{int(limits.memory_mb)}m",
        "--memory-swap",
        f"{int(limits.memory_mb)}m",
        "--user",
        SANDBOX_USER,
        "--log-driver",
        "none",
        "--ulimit",
        f"nofile={nofile}:{nofile}",
        "--ulimit",
        "core=0",
        "--hostname",
        "sandbox",
        "--workdir",
        "/tmp",
        "--stop-timeout",
        "1",
        "--mount",
        f"type=bind,source={staged.candidate_dir},target={CANDIDATE_MOUNT},readonly",
        "--mount",
        f"type=bind,source={staged.input_dir},target={INPUT_MOUNT},readonly",
        "--entrypoint",
        "python3",
        image_ref,
        *(command if command is not None else staged.default_command()),
    ]


def inspect_container(name: str) -> dict[str, Any]:
    proc = docker(["container", "inspect", "--format", "{{json .}}", name], timeout=30.0)
    doc = json.loads(proc.stdout.decode("utf-8"))
    if not isinstance(doc, dict):
        raise DockerUnavailable("docker inspect returned no object")
    return doc


def config_problems(doc: Mapping[str, Any], staged: Staged, limits: Limits) -> list[str]:
    """Everything the daemon must have applied before the candidate may start."""
    host = doc.get("HostConfig") or {}
    cfg = doc.get("Config") or {}
    problems: list[str] = []

    def want(cond: bool, what: str) -> None:
        if not cond:
            problems.append(what)

    want(host.get("NetworkMode") == "none", "network is not none")
    want(host.get("ReadonlyRootfs") is True, "root filesystem is not read-only")
    want(host.get("Privileged") is False, "container is privileged")
    want(list(host.get("CapDrop") or []) in (["ALL"], ["all"]), "capabilities are not all dropped")
    want(not host.get("CapAdd"), "capabilities are added")
    sec = [str(s) for s in host.get("SecurityOpt") or []]
    want(
        any(s in ("no-new-privileges", "no-new-privileges=true", "no-new-privileges:true") for s in sec),
        "no-new-privileges is not set",
    )
    want(not any("unconfined" in s for s in sec), "a security profile is unconfined")
    want(host.get("IpcMode") == "none", "IPC namespace is not none")
    want(host.get("PidMode", "") in ("", "private"), "PID namespace is shared")
    want(host.get("UTSMode", "") in ("", "private"), "UTS namespace is shared")
    want(host.get("UsernsMode", "") in ("", "private"), "user namespace mode is host")
    want(int(host.get("PidsLimit") or 0) == int(limits.pids), "PID limit is not applied")
    want(int(host.get("Memory") or 0) == int(limits.memory_mb) * 2**20, "memory limit is not applied")
    want(int(host.get("MemorySwap") or 0) == int(limits.memory_mb) * 2**20, "swap is not limited")
    want(int(host.get("NanoCpus") or 0) == int(float(limits.cpus) * 1e9), "CPU limit is not applied")
    tmpfs = host.get("Tmpfs") or {}
    want(
        set(tmpfs) == {"/tmp"} and f"size={int(limits.tmpfs_mb)}m" in str(tmpfs.get("/tmp")),
        "tmpfs is not exactly a size-limited /tmp",
    )
    want("noexec" in str(tmpfs.get("/tmp", "")), "tmpfs /tmp is executable")
    want(not host.get("Binds"), "legacy binds are present")
    want(not host.get("VolumesFrom"), "volumes are shared from another container")
    want(not host.get("Devices"), "devices are mapped")
    want(not host.get("ExtraHosts"), "extra hosts are set")
    want(not host.get("PortBindings"), "ports are published")
    want((host.get("LogConfig") or {}).get("Type") == "none", "a logging driver keeps the output")
    want(str(cfg.get("User")) == SANDBOX_USER, "the container user is not the sandbox user")
    want((cfg.get("Labels") or {}).get(LABEL_KEY) == "1", "the container is not labelled")
    env_keys = {str(e).split("=", 1)[0] for e in cfg.get("Env") or []}
    want(env_keys <= ALLOWED_ENV, f"unexpected environment variables {sorted(env_keys - ALLOWED_ENV)}")
    mounts = doc.get("Mounts") or []
    expected = {CANDIDATE_MOUNT: str(staged.candidate_dir), INPUT_MOUNT: str(staged.input_dir)}
    seen = {str(m.get("Destination")): m for m in mounts}
    want(set(seen) == set(expected) and len(mounts) == 2, "mounts are not exactly /candidate and /input")
    for dest, m in seen.items():
        want(m.get("RW") is False, f"{dest} is writable")
        want(
            m.get("Type") == "bind" and str(m.get("Source")) == expected.get(dest),
            f"{dest} has another source",
        )
    return problems


def _kill(name: str) -> None:
    docker(["kill", name], check=False, timeout=30.0)


def _start_attached(
    name: str, limits: Limits, max_stdout: int
) -> tuple[int, bytes, bool, int, str, bool, float]:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [docker_bin(), "start", "-a", name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=docker_env(),
    )
    assert proc.stdout is not None and proc.stderr is not None
    out = bytearray()
    overflow = threading.Event()
    err_count = [0]
    err_hash = hashlib.sha256()

    def read_stdout() -> None:
        assert proc.stdout is not None
        while chunk := proc.stdout.read(65536):
            if overflow.is_set():
                continue  # drained and dropped
            room = max_stdout + 1 - len(out)
            out.extend(chunk[: max(room, 0)])
            if len(out) > max_stdout:
                overflow.set()
                _kill(name)

    def read_stderr() -> None:
        assert proc.stderr is not None
        while chunk := proc.stderr.read(65536):
            kept = max(0, limits.max_stderr_bytes - err_count[0])
            if kept:
                err_hash.update(chunk[:kept])
            err_count[0] += len(chunk)

    readers = [
        threading.Thread(target=read_stdout, daemon=True),
        threading.Thread(target=read_stderr, daemon=True),
    ]
    for r in readers:
        r.start()
    timed_out = False
    try:
        proc.wait(timeout=limits.timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill(name)
        try:
            proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    for r in readers:
        r.join(timeout=30.0)
    return (
        int(proc.returncode),
        bytes(out),
        overflow.is_set(),
        err_count[0],
        "sha256:" + err_hash.hexdigest(),
        timed_out,
        time.monotonic() - t0,
    )


def run_staged(
    image_ref: str,
    staged: Staged,
    limits: Limits,
    *,
    command: Sequence[str] | None = None,
    on_created: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> RawRun:
    """Create, check, start and remove one container over `staged` (see the module docstring)."""
    problems = staged_problems(staged)
    if problems:
        raise SandboxRefused("candidate_changed", "the stage changed before the run: " + problems[0])
    name = f"{NAME_PREFIX}-run-{uuid.uuid4().hex[:16]}"
    try:
        docker(["create", *container_args(image_ref, name, staged, limits, command)], timeout=60.0)
        doc = inspect_container(name)
        bad = config_problems(doc, staged, limits)
        if bad:
            raise SandboxRefused("container_config", "; ".join(bad))
        if on_created is not None:
            on_created(name, doc)
        code, out, overflow, err_n, err_digest, timed_out, seconds = _start_attached(
            name, limits, limits.max_stdout(staged.rows)
        )
    except DockerUnavailable as exc:
        raise SandboxRefused("docker_unavailable", str(exc)) from exc
    finally:
        docker(["rm", "-f", name], check=False, timeout=60.0)
    after = staged_problems(staged)
    if after:
        raise SandboxRefused("candidate_changed", "the stage changed while the container ran: " + after[0])
    return RawRun(
        container=name,
        exit_code=code,
        stdout=out,
        stdout_overflow=overflow,
        stderr_bytes=err_n,
        stderr_digest=err_digest,
        timed_out=timed_out,
        seconds=seconds,
        inspect=doc,
    )


def outputs_of(raw: RawRun, rows: int, schema: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The checked outputs of a run, or SandboxRefused. Nothing the container wrote is echoed."""
    if raw.timed_out:
        raise SandboxRefused("timeout", f"the container ran longer than its limit ({raw.seconds:.0f}s)")
    if raw.stdout_overflow:
        raise SandboxRefused("output_size", f"the container wrote more than {len(raw.stdout) - 1} bytes")
    if raw.exit_code == EXIT_REJECTED:
        raise SandboxRefused("coverage", "the predictor rejected acceptance records")
    if raw.exit_code == 137:
        raise SandboxRefused("resource_limit", "the container was killed (memory or PID limit)")
    if raw.exit_code != 0:
        raise SandboxRefused("predictor_error", f"the container exited with {raw.exit_code}")
    try:
        doc = loads_strict(raw.stdout.decode("utf-8"))
        outputs = plain_outputs(doc)
        fields = output_fields(schema)
        check_outputs(outputs, rows, fields)
    except CoverageError as exc:
        raise SandboxRefused("coverage", str(exc)) from exc
    except OutputSchemaError as exc:
        raise SandboxRefused("output_schema", str(exc)) from exc
    except (CanonicalError, UnicodeDecodeError, ValueError, TypeError) as exc:
        raise SandboxRefused(
            "output_schema", f"the output is not one strict JSON array ({type(exc).__name__})"
        ) from exc
    return [dict(o) for o in outputs]


def frozen_output_schema(paths: FactoryPaths, man: CandidateManifest) -> dict[str, Any]:
    p = object_dir(paths.objects, bundle_object_digest(man)) / "schema" / "output.json"
    data = _read_regular(p)
    if digest_bytes(data) != man.output_schema:
        raise SandboxRefused("candidate_changed", "the bundle's output schema differs from the candidate")
    doc = loads_strict(data.decode("utf-8"))
    if not isinstance(doc, dict):
        raise SandboxRefused("output_schema", "the frozen output schema is not an object")
    return doc


def run_candidate(
    paths: FactoryPaths,
    candidate: str,
    records: Sequence[Mapping[str, Any]],
    *,
    image_ref: str,
    limits: Limits | None = None,
    workdir: Path | None = None,
) -> CandidateRun:
    """Stage, run in the container, check the outputs, remove the stage."""
    lim = limits or Limits()
    base = Path(tempfile.mkdtemp(prefix=f"{NAME_PREFIX}-", dir=workdir))
    try:
        staged = stage(paths, candidate, records, base / "stage")
        man = require_intact(paths, candidate)
        schema = frozen_output_schema(paths, man)
        raw = run_staged(image_ref, staged, lim)
        outputs = outputs_of(raw, staged.rows, schema)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    return CandidateRun(candidate=candidate, image=image_ref, outputs=outputs, raw=raw, limits=lim)
