"""The pinned image of the `isolated` profile (Q02, ADR-0062, docs/user/runbooks/isolated-profile.md).

    python -m mlops_factory.isolation.image status | build | remove

The image runs the anomaly candidate's Predictor on Docker Desktop's Linux VM. It is built once,
without a Dockerfile and without a build cache, so that everything this project creates in Docker
can be listed and removed by name and label:

1. a build container (`mlops-factory-isolated-build-<hex>`) is created from the public base image,
   pinned by digest (`BASE_IMAGE`; the tag is recorded only for people);
2. the build context (the locked requirements and `FETCH_SCRIPT`) is copied in; the container
   downloads one wheel per locked distribution (`pip download --only-binary=:all: --no-deps`,
   the only network use of Q02), checks that every file is the locked name and version, that every
   platform-independent wheel has the sha256 that uv.lock records, writes the sha256 of every file
   to `/opt/mlops-factory/wheels.lock.json`, installs them offline (`--no-index --no-deps`), runs
   `pip check` and deletes the context;
3. the container is committed as `mlops-factory-isolated-anomaly:<spec>` (non-root `USER`, no
   bytecode writes, one thread per numeric library, the labels below) and removed.

Every object carries the label `org.mlops-factory.isolated=1` and the name prefix
`mlops-factory-isolated`. `remove_images` deletes only images with both; nothing else in Docker is
listed, stopped, pruned or removed.

Limits (recorded, not hidden): uv.lock resolves this project for macOS only, so it has no hashes for
the Linux wheels of numpy, pandas, scipy, scikit-learn, pydantic-core and PyYAML; for those the
version is pinned and the sha256 is recorded at the first build (trust on first use). The base image
is a public image with its own OS packages; no vulnerability database is consulted (offline).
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

from mlops_factory.canonical import digest_bytes, digest_json

LABEL_KEY = "org.mlops-factory.isolated"
LABEL = f"{LABEL_KEY}=1"
ROLE_LABEL = "org.mlops-factory.role"
SPEC_LABEL = "org.mlops-factory.spec"
NAME_PREFIX = "mlops-factory-isolated"
REPOSITORY = f"{NAME_PREFIX}-anomaly"
BASE_IMAGE_TAG = "python:3.12-slim"  # the tag it had when it was pulled (Python 3.12.7, Debian bookworm)
BASE_IMAGE_DIGEST = "sha256:af4e85f1cac90dd3771e47292ea7c8a9830abfabbe4faa5c53f158854c2e819d"
BASE_IMAGE = f"{BASE_IMAGE_TAG}@{BASE_IMAGE_DIGEST}"
# the anomaly Predictor's third-party imports; their uv.lock closure is installed, nothing else
ROOT_PACKAGES: tuple[str, ...] = ("numpy", "pandas", "scikit-learn", "skops", "pydantic", "pyyaml")
SANDBOX_USER = "65534:65534"  # nobody:nogroup in Debian
WHEELS_LOCK = "/opt/mlops-factory/wheels.lock.json"
CONTEXT_DIR = "/opt/mlops-factory"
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
BUILD_TIMEOUT_S = 900.0
DOCKER_ENV_KEYS = (
    "PATH",
    "HOME",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_CERT_PATH",
    "DOCKER_TLS_VERIFY",
)

FETCH_SCRIPT = r'''"""Runs inside the build container (network on, root): fetch, check, install the locked wheels."""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

req = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
wheels = Path(sys.argv[3])
wheels.mkdir(parents=True)
pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-cache-dir"]
download = [*pip, "download", "--only-binary=:all:", "--no-deps", "-d", str(wheels)]
# the wheels uv.lock has a sha256 for are platform independent: fetch exactly those files
pure = ["--platform", "any", "--abi", "none", "--implementation", "py", "--python-version", "3.12"]
for wanted, extra in (([r for r in req if not r["any_wheels"]], []), ([r for r in req if r["any_wheels"]], pure)):
    if wanted:
        subprocess.run(download + extra + [f"{r['name']}=={r['version']}" for r in wanted], check=True)


def norm(name):
    return re.sub(r"[-_.]+", "_", name).lower()


files = sorted(wheels.glob("*.whl"))
if len(files) != len(req) or len(list(wheels.iterdir())) != len(req):
    sys.exit(f"expected {len(req)} wheels, got {len(files)}")
lock = []
for r in req:
    match = [f for f in files if norm(f.name.split("-")[0]) == norm(r["name"]) and f.name.split("-")[1] == r["version"]]
    if len(match) != 1:
        sys.exit(f"no single wheel for {r['name']}=={r['version']}")
    f = match[0]
    digest = "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest()
    pinned = r["any_wheels"]
    if pinned and pinned.get(f.name) != digest:
        sys.exit(f"{f.name} does not have the sha256 recorded in uv.lock")
    lock.append({"name": r["name"], "version": r["version"], "file": f.name, "sha256": digest,
                 "uv_lock_hash": bool(pinned)})
subprocess.run([*pip, "install", "--no-index", "--no-deps", *map(str, files)], check=True)
subprocess.run([*pip, "check"], check=True)
out.write_text(json.dumps(lock, indent=1, sort_keys=True))
shutil.rmtree(wheels)
shutil.rmtree(Path(sys.argv[1]).parent)
'''  # noqa: E501 (the script's bytes are part of the image spec digest)


class DockerUnavailable(RuntimeError):
    """The docker CLI or daemon cannot be used, or the image cannot be built or found."""


@dataclass(frozen=True)
class Requirement:
    name: str
    version: str
    any_wheels: dict[str, str]  # platform-independent wheel file -> sha256 recorded in uv.lock

    def as_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "any_wheels": dict(sorted(self.any_wheels.items())),
        }


@dataclass(frozen=True)
class ImageSpec:
    requirements: tuple[Requirement, ...]
    digest: str  # of the base, the requirements, the fetch script and the commit changes

    @property
    def tag(self) -> str:
        return self.digest.removeprefix("sha256:")[:12]

    @property
    def ref(self) -> str:
        return f"{REPOSITORY}:{self.tag}"


@dataclass(frozen=True)
class ImageInfo:
    ref: str
    id: str
    size_bytes: int
    created: str
    labels: dict[str, str]
    user: str

    def as_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def locked_requirements(lock_path: Path, roots: Sequence[str] = ROOT_PACKAGES) -> tuple[Requirement, ...]:
    """The uv.lock closure of `roots`: one exact version per distribution, with the sha256 of its
    platform-independent wheel when uv.lock has one."""
    doc = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    packages = {p["name"]: p for p in doc.get("package", [])}
    seen: dict[str, Requirement] = {}
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        pkg = packages.get(name)
        if pkg is None:
            raise DockerUnavailable(f"{name} is not in uv.lock")
        wheels = {
            str(w["url"]).rsplit("/", 1)[1]: str(w["hash"])
            for w in pkg.get("wheels", [])
            if str(w.get("url", "")).endswith("-none-any.whl") and "hash" in w
        }
        seen[name] = Requirement(name=name, version=str(pkg["version"]), any_wheels=wheels)
        stack.extend(str(d["name"]) for d in pkg.get("dependencies", []))
    return tuple(seen[n] for n in sorted(seen))


def commit_changes(spec_digest: str) -> list[str]:
    return [
        f"USER {SANDBOX_USER}",
        "WORKDIR /tmp",
        'ENTRYPOINT ["python3"]',
        'CMD ["-c", "pass"]',
        f"LABEL {LABEL}",
        f"LABEL {ROLE_LABEL}=candidate-image",
        f"LABEL {SPEC_LABEL}={spec_digest}",
        f"LABEL org.mlops-factory.base={BASE_IMAGE}",
        *(f"ENV {k}={v}" for k, v in IMAGE_ENV),
    ]


def image_spec(lock_path: Path | None = None) -> ImageSpec:
    reqs = locked_requirements(lock_path or repo_root() / "uv.lock")
    digest = digest_json(
        {
            "base": BASE_IMAGE,
            "requirements": [r.as_json() for r in reqs],
            "fetch_script": digest_bytes(FETCH_SCRIPT.encode("utf-8")),
            "changes": commit_changes("<spec>"),
        }
    )
    return ImageSpec(requirements=reqs, digest=digest)


# ----------------------------------------------------------------------------- docker CLI


def docker_bin() -> str:
    found = shutil.which("docker")
    if found is None:
        raise DockerUnavailable("the docker CLI is not on PATH (Docker Desktop is required for this profile)")
    return found


def docker_env() -> dict[str, str]:
    """The docker CLI's environment: its own settings only (never tokens or other secrets)."""
    return {k: os.environ[k] for k in DOCKER_ENV_KEYS if k in os.environ}


def docker(
    args: Sequence[str], *, timeout: float = 60.0, check: bool = True, input_bytes: bytes | None = None
) -> subprocess.CompletedProcess[bytes]:
    try:
        proc = subprocess.run(
            [docker_bin(), *args],
            input=input_bytes,
            capture_output=True,
            timeout=timeout,
            env=docker_env(),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise DockerUnavailable(f"docker {args[0] if args else ''} timed out after {timeout:.0f}s") from exc
    except OSError as exc:
        raise DockerUnavailable(f"the docker CLI cannot run ({type(exc).__name__})") from exc
    if check and proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise DockerUnavailable(
            f"docker {args[0] if args else ''} failed ({proc.returncode}): {' / '.join(tail)}"
        )
    return proc


def daemon_available() -> bool:
    try:
        docker(["version", "--format", "{{.Server.Version}}"], timeout=20.0)
    except DockerUnavailable:
        return False
    return True


def image_info(ref: str) -> ImageInfo | None:
    proc = docker(["image", "inspect", "--format", "{{json .}}", ref], check=False, timeout=30.0)
    if proc.returncode != 0:
        return None
    doc = json.loads(proc.stdout.decode("utf-8"))
    cfg = doc.get("Config") or {}
    return ImageInfo(
        ref=ref,
        id=str(doc.get("Id", "")),
        size_bytes=int(doc.get("Size") or 0),
        created=str(doc.get("Created", "")),
        labels=dict(cfg.get("Labels") or {}),
        user=str(cfg.get("User") or ""),
    )


@contextmanager
def _build_lock(lock_dir: Path | None) -> Generator[None]:
    if lock_dir is None:
        yield
        return
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "isolated-image.lock").open("a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def ensure_image(lock_path: Path | None = None, *, lock_dir: Path | None = None) -> ImageInfo:
    """The image of the current spec: reused when present, else built once (network for pip)."""
    spec = image_spec(lock_path)
    with _build_lock(lock_dir):
        info = image_info(spec.ref)
        if info is not None:
            return _checked(info, spec)
        return build_image(spec)


def _checked(info: ImageInfo, spec: ImageSpec) -> ImageInfo:
    if info.labels.get(LABEL_KEY) != "1" or info.labels.get(SPEC_LABEL) != spec.digest:
        raise DockerUnavailable(f"{info.ref} exists but is not this project's image of spec {spec.digest}")
    if info.user != SANDBOX_USER:
        raise DockerUnavailable(f"{info.ref} runs as {info.user!r}, not {SANDBOX_USER}")
    return info


def build_image(spec: ImageSpec) -> ImageInfo:
    name = f"{NAME_PREFIX}-build-{uuid.uuid4().hex[:12]}"
    with tempfile.TemporaryDirectory(prefix="mlops-factory-isolated-") as tmp:
        ctx = Path(tmp) / "ctx"
        (ctx / "build").mkdir(parents=True)
        (ctx / "build" / "requirements.json").write_text(
            json.dumps([r.as_json() for r in spec.requirements], indent=1, sort_keys=True), encoding="utf-8"
        )
        (ctx / "build" / "fetch.py").write_text(FETCH_SCRIPT, encoding="utf-8")
        try:
            docker(
                [
                    "create",
                    "--name",
                    name,
                    "--label",
                    LABEL,
                    "--label",
                    f"{ROLE_LABEL}=build",
                    "--entrypoint",
                    "python3",
                    BASE_IMAGE,
                    "-I",
                    f"{CONTEXT_DIR}/build/fetch.py",
                    f"{CONTEXT_DIR}/build/requirements.json",
                    WHEELS_LOCK,
                    "/tmp/mlops-factory-wheels",
                ],
                timeout=300.0,  # pulls the pinned base image if Docker does not have it yet
            )
            docker(["cp", str(ctx), f"{name}:{CONTEXT_DIR}"], timeout=60.0)
            run = docker(["start", "-a", name], timeout=BUILD_TIMEOUT_S, check=False)
            if run.returncode != 0:
                tail = (run.stdout + run.stderr).decode("utf-8", "replace").strip().splitlines()[-5:]
                raise DockerUnavailable(f"the image build failed ({run.returncode}): {' / '.join(tail)}")
            args = ["commit"]
            for change in commit_changes(spec.digest):
                args += ["--change", change]
            docker([*args, name, spec.ref], timeout=300.0)
        finally:
            docker(["rm", "-f", name], check=False, timeout=60.0)
    info = image_info(spec.ref)
    if info is None:
        raise DockerUnavailable(f"{spec.ref} was not created")
    return _checked(info, spec)


def wheels_lock(ref: str) -> list[dict[str, Any]]:
    """The sha256 of every installed wheel, as the build recorded it inside the image."""
    proc = docker(
        ["run", "--rm", "--network", "none", "--label", LABEL, "--entrypoint", "cat", ref, WHEELS_LOCK],
        timeout=60.0,
    )
    doc = json.loads(proc.stdout.decode("utf-8"))
    if not isinstance(doc, list):
        raise DockerUnavailable("the image's wheel lock is not a list")
    return doc


def own_images() -> list[str]:
    """`repository:tag` of every image with this project's label and name prefix (nothing else)."""
    proc = docker(
        ["image", "ls", "--filter", f"label={LABEL}", "--format", "{{.Repository}}:{{.Tag}}"], timeout=30.0
    )
    refs = [line.strip() for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]
    return sorted(r for r in refs if re.fullmatch(rf"{re.escape(NAME_PREFIX)}-[a-z0-9-]+:[A-Za-z0-9_.-]+", r))


def own_containers() -> list[str]:
    proc = docker(["ps", "-a", "--filter", f"label={LABEL}", "--format", "{{.Names}}"], timeout=30.0)
    names = [line.strip() for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]
    return sorted(n for n in names if n.startswith(NAME_PREFIX + "-"))


def remove_images() -> list[str]:
    """Remove this project's containers and images (label and name prefix both required)."""
    removed: list[str] = []
    for name in own_containers():
        docker(["rm", "-f", name], check=False, timeout=60.0)
        removed.append(name)
    for ref in own_images():
        docker(["image", "rm", ref], check=False, timeout=120.0)
        removed.append(ref)
    return removed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mlops_factory.isolation.image")
    parser.add_argument("command", choices=("status", "build", "remove"))
    ns = parser.parse_args(argv)
    try:
        spec = image_spec()
        if ns.command == "remove":
            print(json.dumps({"removed": remove_images()}, indent=1))
            return 0
        if ns.command == "build":
            info = ensure_image()
        else:
            found = image_info(spec.ref)
            if found is None:
                print(json.dumps({"image": spec.ref, "present": False, "spec": spec.digest}, indent=1))
                return 1
            info = _checked(found, spec)
        out = {
            "image": info.as_json(),
            "present": True,
            "spec": spec.digest,
            "base": BASE_IMAGE,
            "wheels": wheels_lock(info.ref),
            "own_images": own_images(),
        }
    except DockerUnavailable as exc:
        print(f"isolated image: {exc}", file=sys.stderr)
        return 69
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
