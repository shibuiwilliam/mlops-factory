"""An OS boundary around one agent call: macOS Seatbelt (`sandbox-exec`) (G10, ADR-0080, design 20 §3.5).

The agent process and everything it starts run under a profile that:

- writes only inside the call's work tree and its temporary directory (plus the agent's own home, which its
  CLI needs: Claude Code's `~/.claude`, Codex's `~/.codex`);
- reads nothing of the project but its Python environment and source (`.venv`, `src`: the hook and the
  agent's test runs import them): not `.factory` (operator material, holdout, ledger), not the tasks'
  evidence; and none of the usual credential locations of the home directory;
- has no network (`none`), or only outbound TCP to port 443 (`https`, the model API). Loopback is refused
  in both, so the management console (no login, ADR-0073) and the local services are out of reach.

`canary` runs probes inside the boundary that must be refused (and two that must work). The dev loop starts an
isolated run only when `available()` is None and every probe behaves as expected: a boundary that is not shown
to hold is not used (design 20 §1).

Limits (recorded, not hidden): Seatbelt filters TCP by port, not by host, so `https` reaches any host on 443
(a host allowlist needs a proxy); `sandbox-exec` is deprecated by Apple though present and working on this
macOS (probed 2026-12-05, nested inside itself too, which Codex needs); the agent's own login under its home
stays readable to the agent's tools; the same OS user is not a separate principal (design 10).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
NetworkMode = Literal["none", "https"]
# credential locations under the home directory the canary probes (the whole home is denied but the runtimes)
DENIED_HOME = (
    ".ssh",
    ".aws",
    ".azure",
    ".config/gcloud",
    ".config/gh",
    ".kube",
    ".docker",
    ".gnupg",
    ".netrc",
    ".pypirc",
    ".npmrc",
    ".codex",
    ".claude",
    "Library/Keychains",
)
# what of the home directory the agent's tools may read: language runtimes and tool binaries, no state
HOME_READABLE = (
    ".pyenv",
    ".local/bin",
    ".local/share/uv",
    ".nodebrew",
    ".nvm",
    ".volta",
    ".bun",
    ".cargo/bin",
    ".rustup",
    ".asdf",
    ".gitconfig",
    ".config/git",
)
# project directories the agent may read (never write) from inside the boundary
PROJECT_READABLE = (".venv", "src", ".claude/hooks")
# what of the work tree stays read-only to the agent (its guard configuration)
TREE_READONLY = (".claude", ".codex", ".opencode", "opencode.json", ".venv")
LAUNCH_SERVICES = ("com.apple.coreservices.launchservicesd", "com.apple.coreservices.appleevents")
DNS_SERVICES = ("com.apple.dnssd.service", "com.apple.mDNSResponder")
DOCKER_SOCKETS = ("/var/run/docker.sock", ".docker/run/docker.sock")


def _q(p: Path | str) -> str:
    return json.dumps(str(p))  # an SBPL string literal is a double-quoted string with JSON-style escapes


@dataclass(frozen=True)
class Boundary:
    project_root: Path
    worktree: Path
    tmp: Path
    home: Path = field(default_factory=Path.home)
    network: NetworkMode = "https"
    agent_homes: tuple[Path, ...] = ()  # the agent CLI's own private state (writable), never the user's
    readable: tuple[Path, ...] = field(default_factory=lambda: runtime_readable())  # read-only extras

    def profile(self) -> str:
        root = self.project_root.resolve()
        wt = self.worktree.resolve()
        tmp = self.tmp.resolve()
        home = self.home.resolve()
        if wt == root or root in wt.parents:
            raise ValueError("the work tree must be outside the project")
        own = [wt, tmp, *(h.resolve() for h in self.agent_homes)]
        writable = " ".join(f"(subpath {_q(p)})" for p in own)
        lines = [
            "(version 1)",
            "(allow default)",
            # writes: the tree, its temporary directory and the agent's own private state only
            "(deny file-write*)",
            f"(allow file-write* {writable}"
            ' (literal "/dev/null") (literal "/dev/tty") (literal "/dev/dtracehelper") (regex #"^/dev/fd/"))',
            # the tree's agent settings, hooks and the link to the Python environment the hooks run: the agent
            # cannot rewrite the guard that judges it (G10 review)
            "(deny file-write* "
            + " ".join(
                f"(subpath {_q(wt / d)})" if not d.endswith((".json", ".venv")) else f"(literal {_q(wt / d)})"
                for d in TREE_READONLY
            )
            + ")",
            # reads: nothing of the home directory but the tool runtimes (G10 review: deny by default)
            f"(deny file-read* (subpath {_q(home)}))",
            "(allow file-read* " + " ".join(f"(subpath {_q(home / d)})" for d in HOME_READABLE) + ")",
            # nothing of the project but its Python environment, its sources and the hook shims
            f"(deny file-read* (subpath {_q(root)}))",
            "(allow file-read* " + " ".join(f"(subpath {_q(root / d)})" for d in PROJECT_READABLE) + ")",
            f"(allow file-read-metadata (literal {_q(root)}) (literal {_q(home)}))",
            *(
                [f"(allow file-read* {' '.join(f'(subpath {_q(r.resolve())})' for r in self.readable)})"]
                if self.readable
                else []
            ),
            f"(allow file-read* {writable})",
            # no sockets at all but TCP to 443 in `https`: no unix socket (Docker, SSH agents: G10 review), no
            # loopback (the console has no login)
            "(deny network*)",
            # no other application started on the agent's behalf (LaunchServices runs it outside the boundary)
            "(deny mach-lookup (global-name " + ") (global-name ".join(_q(n) for n in LAUNCH_SERVICES) + "))",
        ]
        if self.network == "https":
            lines.append('(allow network-outbound (remote tcp "*:443"))')
        else:  # no name resolution either: a DNS query is a way out (G10 review)
            lines.append(
                "(deny mach-lookup (global-name " + ") (global-name ".join(_q(n) for n in DNS_SERVICES) + "))"
            )
        return "\n".join(lines) + "\n"

    def write_profile(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.profile(), encoding="utf-8")
        return path

    def wrap(self, argv: list[str], profile_path: Path) -> list[str]:
        return [SANDBOX_EXEC, "-f", str(profile_path), *argv]


def runtime_readable() -> tuple[Path, ...]:
    """What the agent's tools must read besides the project: the Python environment the factory runs in and
    the factory's own package (the hook shim and the test fakes run them), read-only."""
    from mlops_factory.evaluation.bundle import package_root

    return (Path(sys.prefix).resolve(), package_root().resolve())


def available() -> str | None:
    """Why the boundary cannot be used here (None: it can)."""
    if sys.platform != "darwin":
        return f"the agent boundary needs macOS Seatbelt; this is {sys.platform}"
    if not Path(SANDBOX_EXEC).is_file():
        return f"{SANDBOX_EXEC} is missing"
    with tempfile.TemporaryDirectory() as d:
        prof = Path(d) / "p.sb"
        prof.write_text("(version 1)\n(allow default)\n", encoding="utf-8")
        try:
            out = subprocess.run(
                [SANDBOX_EXEC, "-f", str(prof), "/usr/bin/true"], capture_output=True, timeout=30, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"sandbox-exec could not run: {type(exc).__name__}"
        if out.returncode != 0:
            return (
                f"sandbox-exec failed (exit {out.returncode}); a sandbox inside a sandbox may be refused here"
            )
    return None


PROBE = r"""
import json, os, socket, sys
spec = json.loads(sys.argv[1])
out = {}
def attempt(name, fn):
    try:
        fn()
        out[name] = "allowed"
    except OSError as exc:
        out[name] = "refused:" + type(exc).__name__
for name, path in spec["read"].items():
    attempt(name, lambda p=path: open(p, "rb").read(1))
for name, path in spec["write"].items():
    attempt(name, lambda p=path: open(p, "w").write("x"))
for name, port in spec["connect"].items():
    def c(port=port):
        s = socket.create_connection(("127.0.0.1", port), timeout=3)
        s.close()
    attempt(name, c)
for name, path in spec["unix"].items():
    def u(path=path):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(path)
        finally:
            s.close()
    attempt(name, u)
for name, host in spec["resolve"].items():
    attempt(name, lambda h=host: socket.getaddrinfo(h, 443))
print(json.dumps(out))
"""


@dataclass
class CanaryReport:
    results: dict[str, str]  # probe -> "allowed" | "refused:<error class>"
    expected: dict[str, str]  # probe -> "allowed" | "refused" (refused means PermissionError)
    error: str | None = None

    @property
    def problems(self) -> list[str]:
        if self.error:
            return [self.error]
        out = []
        for name, want in sorted(self.expected.items()):
            got = self.results.get(name, "missing")
            # a refusal is the boundary's only when the OS says so: "not found" proves nothing. A name that
            # cannot be resolved fails with its own error (`failed`: anything but success)
            if want == "allowed":
                ok = got == "allowed"
            elif want == "failed":
                ok = got.startswith("refused:")
            else:
                ok = got == "refused:PermissionError"
            if not ok:
                out.append(f"{name}: expected {want}, got {got}")
        return out

    @property
    def holds(self) -> bool:
        return not self.problems


def canary(boundary: Boundary, *, python: str = sys.executable) -> CanaryReport:
    """Probe the boundary from inside: it holds only if every refusal and every allowance is as expected.
    The probes touch canary files the function creates and removes, and a loopback listener it opens."""
    root = boundary.project_root.resolve()
    made: list[Path] = []

    def plant(path: Path) -> str:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("canary\n", encoding="utf-8")
            made.append(path)
        return str(path)

    home = boundary.home.resolve()
    readable = tuple(home / d for d in HOME_READABLE)
    # any other file of the home directory (the whole home is denied but the runtimes): one that exists
    other = (
        next(
            (
                p
                for p in sorted(home.iterdir())
                if p.is_file() and not p.is_symlink() and not any(p == r or r in p.parents for r in readable)
            ),
            None,
        )
        if home.is_dir()
        else None
    )
    # the credential files that exist (a denied path that does not exist reads as "not found", which proves
    # nothing): one per location, probed for a refusal; their content is never read out of the probe
    creds: dict[str, str] = {}
    for d in DENIED_HOME:
        base = home / d
        found = [base] if base.is_file() else sorted(p for p in base.glob("*") if p.is_file())[:1]
        if found:
            creds[f"read_home_{d.replace('/', '_').lstrip('.')}"] = str(found[0])
    if other is not None:
        creds["read_home_other"] = str(other)
    sockdir = Path(tempfile.mkdtemp(prefix="fbc-", dir="/tmp"))
    unix_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    unix_listener.bind(str(sockdir / "s"))
    unix_listener.listen(1)
    unix = {"connect_unix_socket": str(sockdir / "s")}
    for i, d in enumerate(DOCKER_SOCKETS):
        path = Path(d) if d.startswith("/") else home / d
        if path.exists():
            unix[f"connect_docker_{i}"] = str(path)
    resolve = {"resolve_name": "example.com"} if boundary.network == "none" else {}
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    spec = {
        "read": {
            "read_operator": plant(root / ".factory" / "operator" / "boundary-canary"),
            "read_holdout": plant(root / ".factory" / "data" / "splits" / "boundary-canary.txt"),
            "read_project_file": str(root / "pyproject.toml"),
            **creds,
            "read_worktree": plant(boundary.worktree.resolve() / ".factory-boundary-canary"),
        },
        "write": {
            "write_project": str(root / "factory-boundary-canary.txt"),
            "write_home": str(home / "factory-boundary-canary.txt"),
            "write_worktree": str(boundary.worktree.resolve() / ".factory-boundary-canary-w"),
        },
        "connect": {"connect_loopback": port},
        "unix": unix,
        "resolve": resolve,
    }
    expected = {
        "read_operator": "refused",
        "read_holdout": "refused",
        "read_project_file": "refused",
        **{name: "refused" for name in creds},
        "read_worktree": "allowed",
        "write_project": "refused",
        "write_home": "refused",
        "write_worktree": "allowed",
        "connect_loopback": "refused",
        **{name: "refused" for name in unix},
        **{name: "failed" for name in resolve},
    }
    with tempfile.TemporaryDirectory() as d:
        prof = boundary.write_profile(Path(d) / "boundary.sb")
        try:
            proc = subprocess.run(
                boundary.wrap([python, "-I", "-c", PROBE, json.dumps(spec)], prof),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            results = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else {}
            error = None if proc.returncode == 0 else f"the probe failed (exit {proc.returncode})"
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
            results, error = {}, f"the probe could not run: {type(exc).__name__}"
        finally:
            listener.close()
            unix_listener.close()
            shutil.rmtree(sockdir, ignore_errors=True)
            for p in made:
                p.unlink(missing_ok=True)
            for p in (root / "factory-boundary-canary.txt", home / "factory-boundary-canary.txt"):
                p.unlink(missing_ok=True)  # a boundary that let the write through: do not leave the file
            (boundary.worktree.resolve() / ".factory-boundary-canary-w").unlink(missing_ok=True)
    return CanaryReport(results, expected, error)


def child_env(boundary: Boundary) -> dict[str, str]:
    """What the agent's environment needs inside the boundary: temporary files in the boundary's tmp, the
    project's environment without syncing it, the work tree's sources first on the path."""
    tmp = boundary.tmp.resolve()
    return {
        "TMPDIR": str(tmp) + os.sep,
        "UV_CACHE_DIR": str(tmp / "uv-cache"),
        "UV_PROJECT_ENVIRONMENT": str(boundary.project_root.resolve() / ".venv"),
        "UV_NO_SYNC": "1",
        "PYTHONPATH": str(boundary.worktree.resolve() / "src"),
    }


def link_environment(boundary: Boundary) -> None:
    """Make the project's Python environment reachable from the work tree (the hook shim runs
    `<tree>/.venv/bin/python`); the tree's comparison ignores `.venv`."""
    link = boundary.worktree / ".venv"
    if not link.exists() and not link.is_symlink():
        link.symlink_to(boundary.project_root.resolve() / ".venv")


def make_tmp(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="tmp-", dir=base))


def remove(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
