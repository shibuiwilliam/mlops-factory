"""The docker CLI as the container adapters use it (V09): one subprocess per call, a time limit on each, an
environment allowlist, and names and labels on every object this project creates.

Every object carries the label `org.mlops-factory.compute=1` and a name that starts with
`mlops-factory-compute-`. Listing and removal filter on BOTH, so nothing else in Docker (other projects'
images, containers and volumes on the same machine) is listed, stopped, pruned or removed. No `prune` is
ever run.

Messages name the docker subcommand and its exit code and quote at most the last lines of its stderr (the
CLI's own diagnostics); they never quote a container's output.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

LABEL_KEY = "org.mlops-factory.compute"
LABEL = f"{LABEL_KEY}=1"
ROLE_LABEL = "org.mlops-factory.role"
SPEC_LABEL = "org.mlops-factory.spec"
BASE_LABEL = "org.mlops-factory.base"
LEDGER_LABEL = "org.mlops-factory.ledger"
JOB_LABEL = "org.mlops-factory.job"
OWNER_LABEL = "org.mlops-factory.owner"
REQUEST_LABEL = "org.mlops-factory.request"
NAME_PREFIX = "mlops-factory-compute"
DOCKER_ENV_KEYS = ("PATH", "HOME")  # DOCKER_HOST/DOCKER_CONTEXT of the caller are never passed through
_NAME = re.compile(rf"^{re.escape(NAME_PREFIX)}-[a-z0-9][a-z0-9-]{{0,80}}$")


class DockerUnavailable(RuntimeError):
    """The docker CLI or daemon cannot be used, or a docker command failed."""


class DockerEndpointRefused(DockerUnavailable):
    """The docker endpoint is not a local unix socket."""


class DockerTimeout(DockerUnavailable):
    """A docker command did not answer within its time limit (it may still have been applied)."""


@dataclass(frozen=True)
class ContainerState:
    """What `docker container inspect` says about one container (the fields the runner reads)."""

    name: str
    id: str
    image: str
    labels: dict[str, str]
    status: str  # created | running | paused | restarting | removing | exited | dead
    running: bool
    exit_code: int | None
    oom_killed: bool
    started_at: str
    finished_at: str

    @property
    def ended(self) -> bool:
        return self.status in ("exited", "dead")


def own_name(name: str) -> bool:
    """A name this project gives its objects (`mlops-factory-compute-...`)."""
    return bool(_NAME.fullmatch(name))


class Docker:
    """Runs the docker CLI. A subclass is the seam a test uses to count or delay calls."""

    def __init__(
        self, binary: str | None = None, *, host: str | None = None, home: str | None = None
    ) -> None:
        if host is not None and not host.startswith("unix:///"):
            raise DockerEndpointRefused("a docker endpoint is a local unix socket (unix:///...)")
        self._binary = binary
        self.host = host
        self._home = home

    def binary(self) -> str:
        found = self._binary or shutil.which("docker")
        if found is None:
            raise DockerUnavailable("the docker CLI is not on PATH (Docker Desktop is required)")
        return found

    def env(self) -> dict[str, str]:
        """The docker CLI's environment: PATH and HOME (its configuration), and the endpoint only when one
        was named (the settings, or the endpoint the runner resolved); never the caller's DOCKER_HOST or
        DOCKER_CONTEXT, tokens or other secrets."""
        env = {k: os.environ[k] for k in DOCKER_ENV_KEYS if k in os.environ}
        if self._home is not None:
            env["HOME"] = self._home
        if self.host is not None:
            env["DOCKER_HOST"] = self.host
        return env

    def endpoint(self) -> str:
        """The endpoint the CLI uses with this environment (`docker context inspect`). Only a local unix
        socket is accepted: another endpoint (tcp, ssh) raises, it is never replaced by a default."""
        if self.host is not None:
            return self.host
        proc = self.run(["context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], timeout=20.0)
        host = proc.stdout.decode("utf-8", "replace").strip()
        if not host.startswith("unix:///"):
            raise DockerEndpointRefused(
                "the current docker context is not a local unix socket (name one in docker_host)"
            )
        return host

    def run(
        self,
        args: Sequence[str],
        *,
        timeout: float = 60.0,
        check: bool = True,
        input_bytes: bytes | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        what = args[0] if args else ""
        try:
            proc = subprocess.run(
                [self.binary(), *args],
                input=input_bytes,
                capture_output=True,
                timeout=timeout,
                env=self.env(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise DockerTimeout(f"docker {what} did not answer within {timeout:.1f} s") from None
        except OSError as exc:
            raise DockerUnavailable(f"the docker CLI cannot run ({type(exc).__name__})") from None
        if check and proc.returncode != 0:
            raise DockerUnavailable(f"docker {what} failed ({proc.returncode}): {stderr_tail(proc)}")
        return proc

    def popen(self, args: Sequence[str], *, stdout: Any) -> subprocess.Popen[bytes]:
        """Start a long-running docker command (`docker logs --follow`) writing to `stdout`."""
        try:
            return subprocess.Popen(
                [self.binary(), *args],
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                env=self.env(),
            )
        except OSError as exc:
            raise DockerUnavailable(f"the docker CLI cannot run ({type(exc).__name__})") from None

    # ------------------------------------------------------------------ queries

    def daemon(self) -> dict[str, str]:
        """The daemon's version, OS and architecture (raises when it cannot be reached)."""
        proc = self.run(["version", "--format", "{{json .Server}}"], timeout=20.0)
        doc = json.loads(proc.stdout.decode("utf-8") or "null")
        if not isinstance(doc, Mapping):
            raise DockerUnavailable("docker version returned no server")
        return {
            "version": str(doc.get("Version", "")),
            "os": str(doc.get("Os", "")),
            "arch": str(doc.get("Arch", "")),
        }

    def available(self) -> bool:
        try:
            self.daemon()
        except DockerUnavailable:
            return False
        return True

    def inspect_container(self, name: str, *, timeout: float = 30.0) -> ContainerState | None:
        """The container's state, or None when Docker has no container of that name."""
        proc = self.run(
            ["container", "inspect", "--format", "{{json .}}", name], timeout=timeout, check=False
        )
        if proc.returncode != 0:
            if b"No such" in proc.stderr or b"no such" in proc.stderr:
                return None
            raise DockerUnavailable(
                f"docker container inspect failed ({proc.returncode}): {stderr_tail(proc)}"
            )
        return parse_container(json.loads(proc.stdout.decode("utf-8")))

    def containers(self, labels: Mapping[str, str], *, timeout: float = 30.0) -> list[str]:
        """Names of this project's containers (label `LABEL` and the name prefix) with every label given."""
        args = ["ps", "-a", "--no-trunc", "--filter", f"label={LABEL}"]
        for k, v in labels.items():
            args += ["--filter", f"label={k}={v}"]
        proc = self.run([*args, "--format", "{{.Names}}"], timeout=timeout)
        names = [line.strip() for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]
        return sorted(n for n in names if own_name(n))

    def remove_container(self, name: str, *, timeout: float = 60.0) -> None:
        """`docker rm -f` of one of this project's containers (refuses any other name)."""
        if not own_name(name):
            raise DockerUnavailable("refusing to remove a container this project did not name")
        proc = self.run(["rm", "-f", name], timeout=timeout, check=False)
        if proc.returncode != 0 and b"No such" not in proc.stderr:
            raise DockerUnavailable(f"docker rm failed ({proc.returncode}): {stderr_tail(proc)}")

    def kill(self, name: str, signal: str, *, timeout: float = 30.0) -> bool:
        """Send `signal` to the container's init; False when it was not running (or is gone)."""
        if not own_name(name):
            raise DockerUnavailable("refusing to signal a container this project did not name")
        proc = self.run(["kill", "--signal", signal, name], timeout=timeout, check=False)
        return proc.returncode == 0


def stderr_tail(proc: subprocess.CompletedProcess[bytes], lines: int = 3) -> str:
    tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-lines:]
    return " / ".join(t[:300] for t in tail)


def parse_container(doc: Any) -> ContainerState:
    if isinstance(doc, list):
        doc = doc[0] if doc else {}
    if not isinstance(doc, Mapping):
        raise DockerUnavailable("docker container inspect returned no document")
    state = doc.get("State") or {}
    cfg = doc.get("Config") or {}
    status = str(state.get("Status", ""))
    code = state.get("ExitCode")
    return ContainerState(
        name=str(doc.get("Name", "")).lstrip("/"),
        id=str(doc.get("Id", "")),
        image=str(doc.get("Image", "")),
        labels={str(k): str(v) for k, v in (cfg.get("Labels") or {}).items()},
        status=status,
        running=bool(state.get("Running")),
        exit_code=int(code) if isinstance(code, int) and status in ("exited", "dead") else None,
        oom_killed=bool(state.get("OOMKilled")),
        started_at=str(state.get("StartedAt", "")),
        finished_at=str(state.get("FinishedAt", "")),
    )


__all__ = [
    "BASE_LABEL",
    "JOB_LABEL",
    "LABEL",
    "LABEL_KEY",
    "LEDGER_LABEL",
    "NAME_PREFIX",
    "OWNER_LABEL",
    "REQUEST_LABEL",
    "ROLE_LABEL",
    "SPEC_LABEL",
    "ContainerState",
    "Docker",
    "DockerEndpointRefused",
    "DockerTimeout",
    "DockerUnavailable",
    "own_name",
    "parse_container",
    "stderr_tail",
]
