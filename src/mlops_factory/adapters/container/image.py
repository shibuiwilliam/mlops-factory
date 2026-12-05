"""The Linux image of the container ComputeRunner (V09), built from uv.lock with hash checking.

    python -m mlops_factory.adapters.container.image status | build | remove [--group G ...]

The image is built once per spec, without a Dockerfile and without a build cache, so that everything this
project creates in Docker can be listed and removed by name and label (as `isolation/image.py` does for the
`isolated` profile, whose pinned base image it reuses):

1. `uv export --frozen` writes the locked requirements of the project's main dependencies (and of the named
   dependency groups) with the sha256 of every file uv.lock records. uv.lock must resolve for
   `linux/aarch64` (V09 added that environment; the macOS resolution did not change). A lock without it is
   refused: its export would select nothing on Linux.
2. A build container (`mlops-factory-compute-build-<hex>`) is created from the base image, pinned by digest
   (`BASE_IMAGE`; the tag is recorded only for people), for `linux/arm64`. The requirements and
   `INSTALL_SCRIPT` are copied in; the container installs them with `pip install --require-hashes
   --only-binary=:all: --no-deps` (every file must have a sha256 that uv.lock records: there is no trust on
   first use), runs `pip check`, imports a few of the installed packages, writes a `.pth` file naming the
   mount point of the project's source (`SOURCE_MOUNT`, mounted read-only at run time, so the image does not
   change with the code), records the installed distributions at `IMAGE_RECORD` and deletes the context.
   This is the only network use of V09 (the pull of the base image and pip's downloads).
3. The container is committed as `mlops-factory-compute:<spec>` (non-root `USER`, no bytecode writes, one
   thread per numeric library, the labels below) and removed.

The image is identified by its content digest (`docker image inspect` `.Id`, the digest of its configuration,
which names every layer); the tag is informative. `ExecutionTarget(kind="container", ...)` carries both.

Every object carries `org.mlops-factory.compute=1` and the name prefix `mlops-factory-compute`; `remove`
deletes only objects with both. Nothing else in Docker is listed, stopped, pruned or removed.

Limits: only `linux/arm64` (the lock's only Linux environment; Docker Desktop on Apple silicon). The base
image's own OS packages are not pinned beyond its digest, and no vulnerability database is consulted. The
default image holds the main dependencies only; the `vision`/`nlp` groups resolve on Linux to the CUDA
builds of torch (several GB) and are not installed unless named.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import uuid
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlops_factory.adapters.container.docker import (
    BASE_LABEL,
    LABEL,
    LABEL_KEY,
    NAME_PREFIX,
    ROLE_LABEL,
    SPEC_LABEL,
    Docker,
    DockerUnavailable,
    own_name,
)
from mlops_factory.canonical import digest_bytes, digest_json
from mlops_factory.contracts.manifests import ContainerImage, ExecutionTarget

REPOSITORY = NAME_PREFIX
# The base image of the `isolated` profile (isolation/image.py, Q02): Python 3.12.7 on Debian bookworm.
BASE_IMAGE_TAG = "python:3.12-slim"
BASE_IMAGE_DIGEST = "sha256:af4e85f1cac90dd3771e47292ea7c8a9830abfabbe4faa5c53f158854c2e819d"
BASE_IMAGE = f"{BASE_IMAGE_TAG}@{BASE_IMAGE_DIGEST}"
PLATFORM = "linux/arm64"
LOCK_ENVIRONMENT = "platform_machine == 'aarch64' and sys_platform == 'linux'"  # as uv.lock writes it
SANDBOX_USER = "65534:65534"  # nobody:nogroup in Debian
CONTEXT_ROOT = "/opt/mlops-factory"
CONTEXT_DIR = f"{CONTEXT_ROOT}/build"
IMAGE_RECORD = "/opt/mlops-factory/image.json"
SOURCE_MOUNT = "/opt/mlops-factory/src"  # the project's `src/`, mounted read-only by the runner
PYTHON = "/usr/local/bin/python3"
SMOKE_IMPORTS: tuple[str, ...] = ("numpy", "pandas", "pydantic", "yaml", "psutil", "sklearn")
IMAGE_ENV: tuple[tuple[str, str], ...] = (
    ("PYTHONDONTWRITEBYTECODE", "1"),
    ("PYTHONUNBUFFERED", "1"),
    ("PYTHONHASHSEED", "0"),
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("HF_HUB_OFFLINE", "1"),
    ("HOME", "/tmp"),
)
BUILD_TIMEOUT_S = 1800.0
_GROUP = re.compile(r"^[a-z][a-z0-9-]{0,40}$")

INSTALL_SCRIPT = r'''"""Runs inside the build container (network on, root): install the locked, hash-checked requirements."""
import importlib.metadata as md
import json
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ctx, record, source = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
imports = sys.argv[4].split(",")
pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-cache-dir"]
subprocess.run(
    [*pip, "install", "--no-deps", "--require-hashes", "--only-binary=:all:", "-r", str(ctx / "requirements.txt")],
    check=True,
)
subprocess.run([*pip, "check"], check=True)
subprocess.run([sys.executable, "-I", "-c", "import " + ", ".join(imports)], check=True)
Path(source).mkdir(parents=True, exist_ok=True)
(Path(sysconfig.get_paths()["purelib"]) / "mlops_factory_src.pth").write_text(source + "\n")
dists = sorted({(d.metadata["Name"].lower(), d.version) for d in md.distributions()})
record.write_text(json.dumps({"distributions": [f"{n}=={v}" for n, v in dists]}, indent=1, sort_keys=True))
shutil.rmtree(ctx)
'''  # noqa: E501 (the script's bytes are part of the image spec digest)


@dataclass(frozen=True)
class ImageSpec:
    requirements: str  # `uv export` of the main dependencies and `groups`, with hashes
    groups: tuple[str, ...]
    digest: str  # of the base, the platform, the requirements, the install script and the commit changes

    @property
    def tag(self) -> str:
        return self.digest.removeprefix("sha256:")[:12]

    @property
    def ref(self) -> str:
        return f"{REPOSITORY}:{self.tag}"


@dataclass(frozen=True)
class ImageInfo:
    ref: str
    id: str  # the image's content digest (sha256 of its configuration)
    size_bytes: int
    labels: dict[str, str]
    user: str
    os: str
    arch: str

    def as_json(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def container_image(self) -> ContainerImage:
        return ContainerImage(ref=self.ref, digest=self.id)

    def target(self) -> ExecutionTarget:
        """The execution target of a run in this image."""
        if self.os != "linux" or self.arch != "arm64":
            raise DockerUnavailable(f"{self.ref} is {self.os}/{self.arch}, not {PLATFORM}")
        return ExecutionTarget(kind="container", os="linux", arch="arm64", image=self.container_image())


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _check_groups(groups: Sequence[str]) -> tuple[str, ...]:
    out = tuple(sorted(set(groups)))
    for g in out:
        if not _GROUP.fullmatch(g):
            raise DockerUnavailable("a dependency group name is malformed")
    return out


def lock_covers_linux(lock_path: Path) -> bool:
    """uv.lock resolves for linux/aarch64 (its `supported-markers`, or its `resolution-markers`)."""
    try:
        doc = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    markers = [*doc.get("supported-markers", []), *doc.get("resolution-markers", [])]
    return LOCK_ENVIRONMENT in markers


def uv_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
    return {**env, "UV_OFFLINE": "1", "UV_NO_PROGRESS": "1", "NO_COLOR": "1"}


def locked_requirements(root: Path, groups: Sequence[str] = ()) -> str:
    """The hash-pinned requirements of the main dependencies and `groups`, from `uv export --frozen`."""
    if not lock_covers_linux(root / "uv.lock"):
        raise DockerUnavailable(
            "uv.lock does not resolve for linux/aarch64: the container image cannot be installed from it "
            "(V09 adds that environment to [tool.uv] environments)"
        )
    uv = shutil.which("uv")
    if uv is None:
        raise DockerUnavailable("the uv CLI is not on PATH")
    args = [uv, "export", "--frozen", "--no-default-groups", "--no-emit-project", "--no-header"]
    args += ["--no-annotate", "--format", "requirements-txt", "--project", str(root)]
    for g in _check_groups(groups):
        args += ["--group", g]
    try:
        proc = subprocess.run(args, capture_output=True, timeout=120.0, env=uv_env(), check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DockerUnavailable(f"uv export failed ({type(exc).__name__})") from None
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise DockerUnavailable(f"uv export failed ({proc.returncode}): {' / '.join(tail)}")
    text = proc.stdout.decode("utf-8")
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines or "--hash=sha256:" not in text:
        raise DockerUnavailable("uv export returned no hash-pinned requirements")
    return "\n".join(lines) + "\n"


def commit_changes(spec_digest: str) -> list[str]:
    return [
        f"USER {SANDBOX_USER}",
        "WORKDIR /tmp",
        'ENTRYPOINT ["python3"]',  # the runner names its own (`--entrypoint timeout`)
        'CMD ["-c", "pass"]',
        f"LABEL {LABEL}",
        f"LABEL {ROLE_LABEL}=compute-image",
        f"LABEL {SPEC_LABEL}={spec_digest}",
        f"LABEL {BASE_LABEL}={BASE_IMAGE}",
        *(f"ENV {k}={v}" for k, v in IMAGE_ENV),
    ]


def image_spec(root: Path | None = None, groups: Sequence[str] = ()) -> ImageSpec:
    root = root or repo_root()
    reqs = locked_requirements(root, groups)
    gs = _check_groups(groups)
    digest = digest_json(
        {
            "base": BASE_IMAGE,
            "platform": PLATFORM,
            "requirements": digest_bytes(reqs.encode("utf-8")),
            "groups": list(gs),
            "install_script": digest_bytes(INSTALL_SCRIPT.encode("utf-8")),
            "smoke_imports": list(SMOKE_IMPORTS),
            "source_mount": SOURCE_MOUNT,
            "changes": commit_changes("<spec>"),
        }
    )
    return ImageSpec(requirements=reqs, groups=gs, digest=digest)


# ----------------------------------------------------------------------------- docker


def image_info(ref: str, docker: Docker | None = None) -> ImageInfo | None:
    d = docker or Docker()
    proc = d.run(["image", "inspect", "--format", "{{json .}}", ref], check=False, timeout=30.0)
    if proc.returncode != 0:
        return None
    doc = json.loads(proc.stdout.decode("utf-8"))
    cfg = doc.get("Config") or {}
    return ImageInfo(
        ref=ref,
        id=str(doc.get("Id", "")),
        size_bytes=int(doc.get("Size") or 0),
        labels=dict(cfg.get("Labels") or {}),
        user=str(cfg.get("User") or ""),
        os=str(doc.get("Os", "")),
        arch=str(doc.get("Architecture", "")),
    )


def checked(info: ImageInfo, spec: ImageSpec) -> ImageInfo:
    if info.labels.get(LABEL_KEY) != "1" or info.labels.get(SPEC_LABEL) != spec.digest:
        raise DockerUnavailable(f"{info.ref} exists but is not this project's image of spec {spec.digest}")
    if info.user != SANDBOX_USER:
        raise DockerUnavailable(f"{info.ref} runs as {info.user!r}, not {SANDBOX_USER}")
    if not info.id.startswith("sha256:"):
        raise DockerUnavailable(f"{info.ref} has no content digest")
    info.target()  # linux/arm64
    return info


@contextmanager
def _build_lock(lock_dir: Path | None) -> Generator[None]:
    if lock_dir is None:
        yield
        return
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "compute-image.lock").open("a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def ensure_image(
    root: Path | None = None,
    groups: Sequence[str] = (),
    *,
    docker: Docker | None = None,
    lock_dir: Path | None = None,
) -> ImageInfo:
    """The image of the current spec: reused when present, else built once (network for the pull and pip)."""
    d = docker or Docker()
    daemon = d.daemon()
    if daemon["os"] != "linux" or daemon["arch"] not in ("arm64", "aarch64"):
        raise DockerUnavailable(f"the Docker daemon is {daemon['os']}/{daemon['arch']}, not {PLATFORM}")
    spec = image_spec(root, groups)
    with _build_lock(lock_dir):
        info = image_info(spec.ref, d)
        if info is not None:
            return checked(info, spec)
        return build_image(spec, d)


def build_image(spec: ImageSpec, docker: Docker | None = None) -> ImageInfo:
    d = docker or Docker()
    name = f"{NAME_PREFIX}-build-{uuid.uuid4().hex[:12]}"
    with tempfile.TemporaryDirectory(prefix="mlops-factory-compute-") as tmp:
        ctx = Path(tmp) / "ctx"  # copied to /opt/mlops-factory (CONTEXT_DIR is its build/)
        (ctx / "build").mkdir(parents=True)
        (ctx / "build" / "requirements.txt").write_text(spec.requirements, encoding="utf-8")
        (ctx / "build" / "install.py").write_text(INSTALL_SCRIPT, encoding="utf-8")
        try:
            d.run(
                [
                    "create",
                    "--name",
                    name,
                    "--label",
                    LABEL,
                    "--label",
                    f"{ROLE_LABEL}=build",
                    "--platform",
                    PLATFORM,
                    "--entrypoint",
                    "python3",
                    BASE_IMAGE,
                    "-I",
                    f"{CONTEXT_DIR}/install.py",
                    CONTEXT_DIR,
                    IMAGE_RECORD,
                    SOURCE_MOUNT,
                    ",".join(SMOKE_IMPORTS),
                ],
                timeout=600.0,  # pulls the pinned base image if Docker does not have it yet
            )
            d.run(["cp", str(ctx), f"{name}:{CONTEXT_ROOT}"], timeout=60.0)
            run = d.run(["start", "-a", name], timeout=BUILD_TIMEOUT_S, check=False)
            if run.returncode != 0:
                tail = (run.stdout + run.stderr).decode("utf-8", "replace").strip().splitlines()[-5:]
                raise DockerUnavailable(f"the image build failed ({run.returncode}): {' / '.join(tail)}")
            args = ["commit"]
            for change in commit_changes(spec.digest):
                args += ["--change", change]
            d.run([*args, name, spec.ref], timeout=600.0)
        finally:
            d.run(["rm", "-f", name], check=False, timeout=60.0)
    info = image_info(spec.ref, d)
    if info is None:
        raise DockerUnavailable(f"{spec.ref} was not created")
    return checked(info, spec)


def image_record(ref: str, docker: Docker | None = None) -> dict[str, Any]:
    """The distributions the build recorded inside the image."""
    d = docker or Docker()
    proc = d.run(
        [
            "run",
            "--rm",
            "--network",
            "none",
            "--pull",
            "never",
            "--name",
            f"{NAME_PREFIX}-record-{uuid.uuid4().hex[:12]}",
            "--label",
            LABEL,
            "--label",
            f"{ROLE_LABEL}=record",
            "--entrypoint",
            "cat",
            ref,
            IMAGE_RECORD,
        ],
        timeout=60.0,
    )
    doc = json.loads(proc.stdout.decode("utf-8"))
    if not isinstance(doc, dict):
        raise DockerUnavailable("the image record is not an object")
    return doc


def own_images(docker: Docker | None = None) -> list[str]:
    """`repository:tag` of every image with this project's compute label and name prefix (nothing else)."""
    d = docker or Docker()
    proc = d.run(
        ["image", "ls", "--filter", f"label={LABEL}", "--format", "{{.Repository}}:{{.Tag}}"], timeout=30.0
    )
    refs = [line.strip() for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]
    return sorted(r for r in refs if re.fullmatch(rf"{re.escape(REPOSITORY)}:[A-Za-z0-9_.-]+", r))


def remove_all(docker: Docker | None = None) -> list[str]:
    """Remove this project's compute containers and images (label and name prefix both required)."""
    d = docker or Docker()
    removed: list[str] = []
    for name in d.containers({}):
        if own_name(name):
            d.remove_container(name)
            removed.append(name)
    for ref in own_images(d):
        d.run(["image", "rm", ref], check=False, timeout=120.0)
        removed.append(ref)
    return removed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mlops_factory.adapters.container.image")
    parser.add_argument("command", choices=("status", "build", "remove"))
    parser.add_argument("--group", action="append", default=[], help="a dependency group to install as well")
    ns = parser.parse_args(argv)
    try:
        if ns.command == "remove":
            print(json.dumps({"removed": remove_all()}, indent=1))
            return 0
        spec = image_spec(None, ns.group)
        if ns.command == "build":
            info = ensure_image(None, ns.group)
        else:
            found = image_info(spec.ref)
            if found is None:
                print(json.dumps({"image": spec.ref, "present": False, "spec": spec.digest}, indent=1))
                return 1
            info = checked(found, spec)
        out = {
            "image": info.as_json(),
            "present": True,
            "spec": spec.digest,
            "base": BASE_IMAGE,
            "target": info.target().model_dump(mode="json"),
            "record": image_record(info.id),
            "own_images": own_images(),
        }
    except DockerUnavailable as exc:
        print(f"compute image: {exc}", file=sys.stderr)
        return 69
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
