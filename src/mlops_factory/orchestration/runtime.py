"""Local Temporal dev server under supervision (J01, ADR-0068).

Layout under `.factory/temporal/`: `temporal.db` (the persistent SQLite store of the dev server),
`server.json` (pid, process start time, ownership token, ports, binary), `server.log`, `server.lock`
and `home/` (private HOME of the server). `.factory/tools/` may hold a `temporal` binary that the user
put there; nothing in this module downloads anything.

Invariants
- The `temporal` binary comes from PATH, else `.factory/tools/temporal`. Its version is read with
  `temporal --version` and must be at least `MIN_VERSION` (1.6.1, the version measured in
  docs/dev/report/m7-spike.md). A missing, older or unreadable binary is refused with a reason code;
  no other tool is ever substituted. This path uses no network (the binary is only executed).
- The server binds 127.0.0.1 only (`--ip 127.0.0.1`); any other host is refused before anything starts.
- Ports default to 17233 (gRPC) and 17234 (UI), overridable by flags or `FACTORY_TEMPORAL_PORT` /
  `FACTORY_TEMPORAL_UI_PORT`. Temporal's own defaults 7233/8233 are refused (`default_port`) unless
  `allow_default_ports` is given: on the measured Mac Docker holds them. A port that is in use is
  refused *without touching* the process that holds it.
- Stop signals only a process that is provably ours: recorded pid + process start time + the ownership
  token in the process environment + this project's private HOME. Ownership has four answers: owned,
  gone, foreign (a reused pid, another token or HOME) and unknown (psutil cannot read the process). A
  record is removed only when its process is confirmed gone or foreign; with `unknown` ownership, or a
  process that survives SIGKILL, `stop` refuses with a reason code and keeps the record. SIGTERM, a grace
  period, then SIGKILL.
- A start that is interrupted (an exception or Ctrl-C) between spawning the server and recording it
  terminates the child it spawned, so no server runs without a `server.json`.
- A record whose process is gone (kill -9, reboot) is `stale`; `start` removes it and starts again on the
  same persistent DB, so workflows that were running are still there.
- `server.json` is mode 0600 in a 0700 directory; the public views (`describe`, status, CLI output) show
  paths relative to the project root or `~`-abbreviated, never an absolute home path.
- RSS accounting: `start` and `status` measure and count the Temporal server only (`status` lists the
  counted components). The worker's RSS is added by J03 through `profiles.temporal_rss_fits`; until then
  the verdict is for the server alone and says so.
- The dev server is not for production (no HA, no auth, single node); it is a local development store.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
from filelock import FileLock

from mlops_factory.profiles import Profile, temporal_rss_fits

LOOPBACK_HOST = "127.0.0.1"
DEFAULT_GRPC_PORT = 17233
DEFAULT_UI_PORT = 17234
PORT_ENV = "FACTORY_TEMPORAL_PORT"
UI_PORT_ENV = "FACTORY_TEMPORAL_UI_PORT"
TEMPORAL_DEFAULT_PORTS = (7233, 8233)  # Temporal's own defaults; Docker held them on the measured Mac
MIN_VERSION = (1, 6, 1)
TOKEN_ENV = "FACTORY_TEMPORAL_SERVER_TOKEN"  # noqa: S105 - env var name of an ownership marker
ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "TMPDIR", "TZ")
DEFAULT_READY_TIMEOUT_S = 60.0
DEFAULT_GRACE_S = 20.0
VERSION_TIMEOUT_S = 20.0
HEALTH_TIMEOUT_S = 5.0
_CREATE_TIME_TOLERANCE_S = 0.05
# one line at a time, no leading `\s*` over a whole text: linear in the (bounded) input
_VERSION_RE = re.compile(r"[ \t]*temporal version (\d+)\.(\d+)\.(\d+)([-+][0-9A-Za-z.+-]*)?(?:[ \t]|$)")
_VERSION_TEXT_LIMIT = 4096

# Reason codes (stable strings: the CLI prints them and tests assert them)
TEMPORAL_MISSING = "temporal_missing"
VERSION_TOO_OLD = "temporal_version_too_old"
VERSION_UNREADABLE = "temporal_version_unreadable"
NOT_LOOPBACK = "not_loopback"
PORT_INVALID = "port_invalid"
PORT_IN_USE = "port_in_use"
ALREADY_RUNNING = "already_running"
SERVER_EXITED = "server_exited"
START_TIMEOUT = "start_timeout"
RSS_EXCEEDS_PROFILE = "rss_exceeds_profile"
DEFAULT_PORT = "default_port"
OWNERSHIP_UNKNOWN = "ownership_unknown"
STOP_FAILED = "stop_failed"
KILL_WAIT_S = 10.0  # after SIGKILL, how long to wait for a process to disappear
RSS_COUNTED = ("temporal_server",)

# Popen objects of servers started by this process, so a stop can reap them (no zombies).
_SPAWNED: dict[int, subprocess.Popen[bytes]] = {}


class TemporalRuntimeError(RuntimeError):
    """A refusal or failure with a stable reason `code`; nothing it names was touched unless stated."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.detail = message


# ------------------------------------------------------------------ binary and version


@dataclass(frozen=True)
class TemporalBinary:
    path: str
    version: str  # e.g. "1.6.1"
    source: str  # "PATH" | "tools"


def tools_binary(tools_dir: Path) -> Path:
    return tools_dir / "temporal"


def locate_binary(tools_dir: Path, *, path_env: str | None = None) -> tuple[Path, str]:
    """The `temporal` binary: PATH first, then `<tools_dir>/temporal`. Never downloads.

    A binary found on PATH that later fails the version check is refused as it is; the tools copy is
    not tried instead (no silent substitution)."""
    found = shutil.which("temporal", path=os.environ.get("PATH", "") if path_env is None else path_env)
    if found:
        return Path(found), "PATH"
    cand = tools_binary(tools_dir)
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand, "tools"
    raise TemporalRuntimeError(
        TEMPORAL_MISSING,
        "no `temporal` binary on PATH or at .factory/tools/temporal. Install it yourself (for example "
        "`brew install temporal`); the Factory does not download or install tools.",
    )


def parse_version(text: str) -> tuple[tuple[int, int, int], bool] | None:
    """`temporal version 1.6.1 (Server 1.30.1, UI 2.45.3)` -> ((1, 6, 1), prerelease?). None if unreadable."""
    m = None
    for line in text[:_VERSION_TEXT_LIMIT].splitlines():
        m = _VERSION_RE.match(line)
        if m is not None:
            break
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))), bool(m.group(4) and m.group(4)[0] == "-")


def _clean_env() -> dict[str, str]:
    return {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}


def read_version(binary: Path) -> str:
    """Run `<binary> --version` and return `X.Y.Z`, or refuse with `temporal_version_unreadable`."""
    try:
        r = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            env=_clean_env(),
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise TemporalRuntimeError(
            VERSION_UNREADABLE, f"`{binary} --version` could not run: {type(exc).__name__}"
        ) from exc
    parsed = parse_version(r.stdout) if r.returncode == 0 else None
    if parsed is None:
        raise TemporalRuntimeError(
            VERSION_UNREADABLE,
            f"`{binary} --version` exited {r.returncode} and printed no `temporal version X.Y.Z` line",
        )
    (major, minor, patch), pre = parsed
    ver = f"{major}.{minor}.{patch}"
    if (major, minor, patch) < MIN_VERSION or ((major, minor, patch) == MIN_VERSION and pre):
        need = ".".join(map(str, MIN_VERSION))
        raise TemporalRuntimeError(
            VERSION_TOO_OLD, f"{binary} is temporal {ver}{'-pre' if pre else ''}; at least {need} is required"
        )
    return ver


def resolve_binary(tools_dir: Path, *, path_env: str | None = None) -> TemporalBinary:
    path, source = locate_binary(tools_dir, path_env=path_env)
    return TemporalBinary(path=str(path), version=read_version(path), source=source)


# ------------------------------------------------------------------ layout and ports


@dataclass(frozen=True)
class TemporalLayout:
    root: Path  # .factory/temporal
    tools: Path  # .factory/tools

    @property
    def db(self) -> Path:
        return self.root / "temporal.db"

    @property
    def state(self) -> Path:
        return self.root / "server.json"

    @property
    def log(self) -> Path:
        return self.root / "server.log"

    @property
    def lock(self) -> Path:
        return self.root / "server.lock"

    @property
    def home(self) -> Path:
        return self.root / "home"


def layout_for(factory_dir: Path) -> TemporalLayout:
    """`factory_dir` is `FactoryPaths(root).factory` (the `.factory` directory)."""
    return TemporalLayout(root=(factory_dir / "temporal").resolve(), tools=(factory_dir / "tools").resolve())


def ports_from_env(env: Mapping[str, str] | None = None) -> tuple[int, int]:
    e = os.environ if env is None else env
    out = []
    for name, default in ((PORT_ENV, DEFAULT_GRPC_PORT), (UI_PORT_ENV, DEFAULT_UI_PORT)):
        raw = e.get(name)
        if raw in (None, ""):
            out.append(default)
            continue
        try:
            out.append(int(str(raw)))
        except ValueError as exc:
            raise TemporalRuntimeError(PORT_INVALID, f"{name}={raw!r} is not an integer port") from exc
    return out[0], out[1]


def check_ports(grpc_port: int, ui_port: int, *, allow_default_ports: bool = False) -> None:
    for name, p in (("gRPC", grpc_port), ("UI", ui_port)):
        if not 1024 <= p <= 65535:
            raise TemporalRuntimeError(PORT_INVALID, f"{name} port {p} is outside 1024-65535")
    if grpc_port == ui_port:
        raise TemporalRuntimeError(PORT_INVALID, "the gRPC and UI ports must differ")
    if not allow_default_ports:
        for name, p in (("gRPC", grpc_port), ("UI", ui_port)):
            if p in TEMPORAL_DEFAULT_PORTS:
                raise TemporalRuntimeError(
                    DEFAULT_PORT,
                    f"{name} port {p} is one of Temporal's own defaults {TEMPORAL_DEFAULT_PORTS}, "
                    "which Docker commonly holds on this Mac; pick another port or pass allow_default_ports "
                    "(--allow-default-ports)",
                )


def check_loopback(host: str) -> None:
    if host != LOOPBACK_HOST:
        raise TemporalRuntimeError(
            NOT_LOOPBACK, f"the Temporal server must bind {LOOPBACK_HOST}, not {host!r}"
        )


def port_in_use(host: str, port: int) -> bool:
    """True if something accepts connections on host:port or the address cannot be bound. Touches nothing.

    The connect probe is required: on macOS a bind-only probe with SO_REUSEADDR succeeds on 127.0.0.1
    while another process listens on the wildcard 0.0.0.0 of the same port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(2.0)
        if s.connect_ex((host, port)) == 0:
            return True
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return True
    return False


def server_command(binary: str, lay: TemporalLayout, grpc_port: int, ui_port: int) -> list[str]:
    return [
        binary,
        "server",
        "start-dev",
        "--ip",
        LOOPBACK_HOST,
        "--port",
        str(grpc_port),
        "--ui-port",
        str(ui_port),
        "--db-filename",
        str(lay.db),
        "--log-level",
        "warn",
    ]


def server_env(lay: TemporalLayout, token: str) -> dict[str, str]:
    env = _clean_env()
    env.update({"HOME": str(lay.home), TOKEN_ENV: token})
    return env


# ------------------------------------------------------------------ state and ownership


@dataclass(frozen=True)
class ServerHandle:
    pid: int
    create_time: float
    host: str
    grpc_port: int
    ui_port: int
    db: str
    binary: str
    version: str
    token: str
    started_at: str
    log: str
    home: str = ""
    # the pid of a stale record that this start replaced (kill -9 recovery); None for a clean start
    recovered_from_pid: int | None = None

    @property
    def address(self) -> str:
        return f"{self.host}:{self.grpc_port}"

    def describe(self, base: Path | None = None) -> dict[str, Any]:
        """Public view: no ownership token, paths relative to `base` (the project root) or `~`-abbreviated."""
        d = asdict(self)
        d.pop("token")
        for key in ("db", "binary", "log", "home"):
            d[key] = display_path(d[key], base)
        d["address"] = self.address
        return d


def display_path(path: str | Path, base: Path | None = None) -> str:
    """Relative to `base` when inside it, else `~/...` when inside the user's home, else unchanged."""
    p = Path(path)
    for root in {base, base.resolve() if base else None}:
        if root is not None:
            with contextlib.suppress(ValueError):
                return str(p.relative_to(root))
    with contextlib.suppress(ValueError, RuntimeError):
        return "~/" + str(p.relative_to(Path.home()))
    return str(p)


def scrub_text(text: str, base: Path | None) -> str:
    """Replace the project root and the home directory in a message so output shows no absolute home path."""
    for root, repl in (
        (base, "<project>"),
        (base.resolve() if base else None, "<project>"),
        (Path.home(), "~"),
    ):
        if root is not None and str(root) not in ("", "/"):
            text = text.replace(str(root), repl)
    return text


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _write_state(lay: TemporalLayout, handle: ServerHandle) -> None:
    tmp = lay.state.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(asdict(handle), sort_keys=True, indent=2) + "\n")
    os.replace(tmp, lay.state)


def read_state(lay: TemporalLayout) -> ServerHandle | None:
    if not lay.state.exists():
        return None
    try:
        data = json.loads(lay.state.read_text())
        data["home"] = str(lay.home)  # what this project's server must carry, not what the record says
        return ServerHandle(**data)
    except (OSError, ValueError, TypeError):
        return None  # unreadable record: nothing is owned by it; start overwrites it


def _carries(p: psutil.Process, handle: ServerHandle) -> bool:
    if not handle.home:
        return False
    try:
        env = p.environ()
    except psutil.Error:
        return False
    if env.get(TOKEN_ENV) != handle.token or "HOME" not in env:
        return False
    return os.path.realpath(env["HOME"]) == os.path.realpath(handle.home)


OWNED, GONE, FOREIGN, UNKNOWN = "owned", "gone", "foreign", "unknown"


def ownership(handle: ServerHandle) -> str:
    """Who the recorded pid is: `owned` (alive, started at the recorded time, carries our token and this
    project's HOME), `gone` (no such process or a zombie), `foreign` (alive but not ours: another start
    time, token or HOME) or `unknown` (psutil cannot read it, so nothing may be concluded)."""
    if not handle.home:
        return FOREIGN
    try:
        p = psutil.Process(handle.pid)
        created = p.create_time()
        if p.status() == psutil.STATUS_ZOMBIE:
            return GONE
    except psutil.NoSuchProcess:
        return GONE
    except psutil.Error:
        return UNKNOWN
    if abs(created - handle.create_time) > _CREATE_TIME_TOLERANCE_S:
        return FOREIGN
    try:
        env = p.environ()
    except psutil.NoSuchProcess:
        return GONE
    except psutil.Error:
        return UNKNOWN
    if env.get(TOKEN_ENV) != handle.token or "HOME" not in env:
        return FOREIGN
    return OWNED if os.path.realpath(env["HOME"]) == os.path.realpath(handle.home) else FOREIGN


def is_owned(handle: ServerHandle) -> bool:
    return ownership(handle) == OWNED


def _owned_processes(handle: ServerHandle) -> list[psutil.Process]:
    """The leader and its descendants that carry our token; nothing else is ever returned. If the leader
    is gone, members of its former process group that still carry the token."""
    out: list[psutil.Process] = []
    if is_owned(handle):
        leader = psutil.Process(handle.pid)
        out.append(leader)
        with contextlib.suppress(psutil.Error):
            out.extend(c for c in leader.children(recursive=True) if _carries(c, handle))
        return out
    try:
        if psutil.Process(handle.pid).status() != psutil.STATUS_ZOMBIE:
            # the pid is alive but is not the process we started (reused pid, or a start time that does
            # not match): never fall through to the group scan, nothing is ours
            return []
    except psutil.Error:
        pass  # the leader is gone: look for surviving members of its former group below
    for p in psutil.process_iter():
        try:
            if os.getpgid(p.pid) == handle.pid and _carries(p, handle):
                out.append(p)
        except (OSError, psutil.Error):
            continue
    return out


def listening_addresses(handle: ServerHandle) -> list[tuple[str, int]]:
    """TCP listen addresses of the server's processes (evidence for loopback-only)."""
    addrs: list[tuple[str, int]] = []
    for p in _owned_processes(handle):
        try:
            conns = p.net_connections(kind="inet")
        except psutil.Error:
            continue
        addrs.extend(
            (str(c.laddr.ip), int(c.laddr.port))
            for c in conns
            if c.status == psutil.CONN_LISTEN and c.laddr  # ty: ignore[redundant-condition]  # psutil gives an empty tuple for an unbound socket
        )
    return sorted(set(addrs))


def rss_bytes(handle: ServerHandle) -> int | None:
    """Resident set of the server's process tree in bytes; None if no owned process is alive."""
    procs = _owned_processes(handle)
    total = 0
    seen = False
    for p in procs:
        try:
            total += int(p.memory_info().rss)
            seen = True
        except psutil.Error:
            continue
    return total if seen else None


def endpoint_serving(binary: str, address: str, home: str, timeout: float = HEALTH_TIMEOUT_S) -> bool:
    """True when the gRPC endpoint answers `temporal operator cluster health` with SERVING.

    The CLI that started the server is the client, so no SDK import is needed and the check is the same
    one the spike used. Only the loopback address is ever dialled. The CLI needs a HOME to load its
    (empty) client config; it gets the server's private one, never the user's."""
    try:
        r = subprocess.run(
            [binary, "operator", "cluster", "health", "--address", address],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**_clean_env(), "HOME": home},
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "SERVING" in r.stdout and "NOT_SERVING" not in r.stdout


def server_status(
    factory_dir: Path, *, profile: Profile | None = None, check_endpoint: bool = True
) -> dict[str, Any]:
    """`state` is running (owned process alive), stale (a record whose process is gone or is not ours) or
    stopped (no record); `unknown` means a record whose process cannot be read, so it is neither stopped nor
    called stale (the record is kept). A running server reports its pid, ports, listeners, RSS and whether
    gRPC answers. RSS counts only `rss_components_counted` (the server; J03 adds the worker).
    Paths are shown relative to the project root."""
    lay = layout_for(factory_dir)
    base = factory_dir.parent
    handle = read_state(lay)
    if handle is None:
        return {"state": "stopped", "db": display_path(lay.db, base), "db_exists": lay.db.exists()}
    who = ownership(handle)
    if who == UNKNOWN:
        return {
            "state": "unknown",
            "reason_code": OWNERSHIP_UNKNOWN,
            "reason": "the recorded process exists but its ownership cannot be established",
            "db_exists": lay.db.exists(),
            **handle.describe(base),
        }
    if who != OWNED:
        return {
            "state": "stale",
            "reason": "recorded process is gone or is not the process this Factory started",
            "db_exists": lay.db.exists(),
            **handle.describe(base),
        }
    rss = rss_bytes(handle)
    out: dict[str, Any] = {
        "state": "running",
        "serving": endpoint_serving(handle.binary, handle.address, handle.home) if check_endpoint else None,
        "listen": [f"{h}:{p}" for h, p in listening_addresses(handle)],
        "rss_bytes": rss,
        "rss_components_counted": list(RSS_COUNTED),
        "rss_note": "server only; worker RSS is not included here (J03 adds it through temporal_rss_fits)",
        "db_exists": lay.db.exists(),
        **handle.describe(base),
    }
    if profile is not None and rss is not None:
        out["rss_verdict"] = temporal_rss_fits(profile, {"temporal_server": rss}).as_dict()
    return out


# ------------------------------------------------------------------ start / stop


def _log_tail(lay: TemporalLayout, lines: int = 20) -> str:
    try:
        return "\n".join(lay.log.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def _wait_ready(
    lay: TemporalLayout, handle: ServerHandle, proc: subprocess.Popen[bytes], timeout: float
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise TemporalRuntimeError(
                SERVER_EXITED,
                f"temporal server exited with code {rc} before it was ready; log tail:\n{_log_tail(lay)}",
            )
        if endpoint_serving(handle.binary, handle.address, handle.home):
            if (handle.host, handle.grpc_port) not in listening_addresses(handle):
                raise TemporalRuntimeError(
                    PORT_IN_USE, f"another process answered on {handle.address} during startup"
                )
            return
        time.sleep(0.1)
    raise TemporalRuntimeError(
        START_TIMEOUT, f"temporal server not ready after {timeout:.0f}s; log tail:\n{_log_tail(lay)}"
    )


def _kill_child(proc: subprocess.Popen[bytes], grace_s: float) -> bool:
    """Terminate the server this process spawned and still holds (so its pid cannot have been reused):
    SIGTERM to its own process group, a grace period, then SIGKILL. True when it is gone."""
    pgid = proc.pid  # start_new_session made it the leader of its own group
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, KILL_WAIT_S)):
        if proc.poll() is not None:
            break
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=wait_s)
    _SPAWNED.pop(proc.pid, None)
    return proc.poll() is not None


def start_server(
    factory_dir: Path,
    *,
    grpc_port: int | None = None,
    ui_port: int | None = None,
    host: str = LOOPBACK_HOST,
    profile: Profile | None = None,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    path_env: str | None = None,
    grace_s: float = DEFAULT_GRACE_S,
    allow_default_ports: bool = False,
) -> ServerHandle:
    """Start the dev server on loopback and wait until its gRPC endpoint answers.

    Idempotent for the same ports: a server of ours that is running and serving is returned as is.
    Refusals (each with a reason code, and with the process that holds a port untouched): missing,
    old or unreadable binary; not loopback; invalid, Temporal-default (7233/8233) or busy ports;
    another start of ours on different ports; a record whose process cannot be identified
    (`ownership_unknown`, the record is kept). A stale record (kill -9) is removed and the server starts
    on the same persistent DB. Anything that fails or is interrupted after the server was spawned
    (including a failure to write the record) terminates that child before re-raising. With a `profile`,
    a measured RSS (server only) above the profile's target stops the server again and raises
    `rss_exceeds_profile`.
    """
    check_loopback(host)
    env_grpc, env_ui = ports_from_env()
    grpc_port = env_grpc if grpc_port is None else grpc_port
    ui_port = env_ui if ui_port is None else ui_port
    check_ports(grpc_port, ui_port, allow_default_ports=allow_default_ports)
    lay = layout_for(factory_dir)
    binary = resolve_binary(lay.tools, path_env=path_env)  # refuses before anything is created
    for d in (lay.root, lay.home):
        d.mkdir(parents=True, exist_ok=True)
        d.chmod(0o700)
    with FileLock(str(lay.lock), timeout=ready_timeout_s + 60):
        recovered: int | None = None
        current = read_state(lay)
        if current is not None:
            who = ownership(current)
            if who == UNKNOWN:
                raise TemporalRuntimeError(
                    OWNERSHIP_UNKNOWN,
                    f"a server record exists (pid {current.pid}) but its process cannot be read, so it is "
                    "neither reused nor replaced; the record was kept",
                )
            if who == OWNED:
                if (current.grpc_port, current.ui_port) == (grpc_port, ui_port) and endpoint_serving(
                    current.binary, current.address, current.home
                ):
                    return current
                raise TemporalRuntimeError(
                    ALREADY_RUNNING,
                    f"factory Temporal server already running (pid {current.pid}, {current.address}); "
                    "stop it first",
                )
            recovered = current.pid  # gone (kill -9, reboot) or not ours (pid reuse): signal nothing
            lay.state.unlink(missing_ok=True)
        for name, p in (("gRPC", grpc_port), ("UI", ui_port)):
            if port_in_use(host, p):
                raise TemporalRuntimeError(
                    PORT_IN_USE,
                    f"{name} port {host}:{p} is already in use; not starting "
                    "(the other process was not touched)",
                )
        token = uuid.uuid4().hex
        with lay.log.open("ab") as log:
            log.write(f"--- {_now()} start {host}:{grpc_port} ui {ui_port}\n".encode())
            log.flush()
            proc = subprocess.Popen(
                server_command(binary.path, lay, grpc_port, ui_port),
                cwd=lay.root,
                env=server_env(lay, token),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # own process group: stop signals exactly this tree
            )
        _SPAWNED[proc.pid] = proc
        # From here to the end, anything that goes wrong (an exception, Ctrl-C) terminates the child just
        # spawned; no server may run without a record.
        try:
            try:
                create_time = psutil.Process(proc.pid).create_time()
            except psutil.Error as exc:
                raise TemporalRuntimeError(
                    SERVER_EXITED, f"temporal server died immediately; log tail:\n{_log_tail(lay)}"
                ) from exc
            handle = ServerHandle(
                pid=proc.pid,
                create_time=create_time,
                host=host,
                grpc_port=grpc_port,
                ui_port=ui_port,
                db=str(lay.db),
                binary=binary.path,
                version=binary.version,
                token=token,
                started_at=_now(),
                log=str(lay.log),
                home=str(lay.home),
                recovered_from_pid=recovered,
            )
            _write_state(lay, handle)
            _wait_ready(lay, handle, proc, ready_timeout_s)
            if profile is not None:
                rss = rss_bytes(handle)
                if rss is not None:
                    verdict = temporal_rss_fits(profile, {name: rss for name in RSS_COUNTED})
                    if not verdict.fits:
                        raise TemporalRuntimeError(
                            RSS_EXCEEDS_PROFILE, verdict.reason() + "; the server was stopped"
                        )
        except BaseException:
            dead = _kill_child(proc, grace_s)
            if dead:
                lay.state.unlink(missing_ok=True)
                lay.state.with_suffix(".json.tmp").unlink(missing_ok=True)
            raise  # a child that survived SIGKILL keeps its record, so `stop` can still find it
        return handle


def _signal(handle: ServerHandle, procs: list[psutil.Process], sig: int) -> None:
    if is_owned(handle):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if os.getpgid(handle.pid) == handle.pid:
                os.killpg(handle.pid, sig)  # the group we created with start_new_session
                return
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.send_signal(sig)


def _terminate(handle: ServerHandle, grace_s: float) -> tuple[bool, list[int]]:
    """Signal the owned processes: SIGTERM, grace, SIGKILL. Returns (signalled anything, pids that are
    still alive after SIGKILL and the wait)."""
    procs = _owned_processes(handle)
    if not procs:
        _SPAWNED.pop(handle.pid, None)
        return False, []
    _signal(handle, procs, signal.SIGTERM)
    _gone, alive = psutil.wait_procs(procs, timeout=grace_s)
    if alive:
        _signal(handle, alive, signal.SIGKILL)
        _gone, alive = psutil.wait_procs(alive, timeout=KILL_WAIT_S)
    proc = _SPAWNED.pop(handle.pid, None)
    if proc is not None:
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
    return True, [p.pid for p in alive]


def stop_server(factory_dir: Path, *, grace_s: float = DEFAULT_GRACE_S) -> bool:
    """Stop the server recorded in `server.json` if it is ours (SIGTERM, grace, SIGKILL).

    Returns True if a process was stopped, False if there was nothing of ours to stop. A record whose
    process is gone, or is alive but not ours (reused pid, start time, token or HOME mismatch), is removed
    without signalling anything. The record is never removed unless the process is confirmed gone:
    `ownership_unknown` (psutil cannot read a live matching pid) and `stop_failed` (it survived SIGKILL)
    raise a TemporalRuntimeError and keep the record. The persistent DB is never deleted.
    """
    lay = layout_for(factory_dir)
    if not lay.root.exists():
        return False
    with FileLock(str(lay.lock), timeout=grace_s + 120):
        handle = read_state(lay)
        if handle is None:
            return False
        if ownership(handle) == UNKNOWN:
            raise TemporalRuntimeError(
                OWNERSHIP_UNKNOWN,
                f"pid {handle.pid} exists but its ownership cannot be established (the process cannot be "
                "read); nothing was signalled and the record was kept",
            )
        stopped, survivors = _terminate(handle, grace_s)
        if survivors or ownership(handle) not in (GONE, FOREIGN):
            raise TemporalRuntimeError(
                STOP_FAILED,
                f"pid {survivors or [handle.pid]} still alive after SIGTERM, {grace_s:.0f}s grace and "
                "SIGKILL; the record was kept",
            )
        lay.state.unlink(missing_ok=True)
        return stopped
