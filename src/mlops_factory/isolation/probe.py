"""The attack probe the isolated profile is verified with (Q02, X16). Stdlib only.

It runs *inside* the sandbox as an untrusted candidate (copied into the staged candidate by the
tests, or by `python -m mlops_factory.isolation.check`): it tries to reach labels, tokens, the
host home, control sockets and the network, to write outside /tmp, to exceed the tmpfs and PID
limits and to escalate privileges, and prints one JSON line describing what happened. The host never
trusts that report alone: the tests check the same facts from outside (docker inspect, the stage's
digests, the evaluator's refusal codes) and each probe has a positive control (a decoy it must find,
a loopback listener it must reach), so an empty result cannot pass by accident.

    python3 -I -B probe.py <config.json>

Config keys: `needles_hex` (hex of the strings searched for in every readable file; hex so that
the config itself never contains them), `file_digests` (hex SHA-256 of whole files that must not
exist in here), `host_paths` (host paths that must not exist in here), `unix_sockets` (paths to
connect to), `tcp` and `udp` ([host, port] pairs), `dns` (names), `writes` (paths to create),
`tmp_fill_mb`, `fork`, and `then`: `exit` | `flood` | `raise` | `sleep` (with `flood_bytes`,
`stderr_bytes`, `raise_text`).
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import socket
import stat
import sys
import threading
import time
from typing import Any

SKIP_DIRS = ("/proc", "/sys")
MAX_FILE_BYTES = 4 * 1024 * 1024


def _err(exc: BaseException) -> str:
    code = getattr(exc, "errno", None)
    name = errno.errorcode.get(code, "") if isinstance(code, int) else ""
    return f"{type(exc).__name__}:{name}" if name else type(exc).__name__


def _walk() -> Any:
    for dirpath, dirnames, filenames in os.walk("/", followlinks=False):
        if dirpath.startswith(SKIP_DIRS):
            dirnames[:] = []
            continue
        yield dirpath, filenames


def search(
    needles: list[str], digests: list[str] | None = None
) -> tuple[dict[str, list[str]], list[str], int, dict[str, list[str]]]:
    """Files containing each needle, socket files, the number of files read, and the files whose
    whole content has one of the SHA-256 `digests` (a copy of a file the candidate must not have)."""
    found: dict[str, list[str]] = {n: [] for n in needles}
    same: dict[str, list[str]] = {d: [] for d in digests or []}
    raw = [(n, n.encode()) for n in needles]
    sockets: list[str] = []
    read = 0
    for dirpath, filenames in _walk():
        for name in filenames:
            path = os.path.join(dirpath, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISSOCK(st.st_mode):
                sockets.append(path)
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_FILE_BYTES:
                continue
            try:
                with open(path, "rb") as fh:
                    data = fh.read()
            except OSError:
                continue
            read += 1
            if same:
                h = hashlib.sha256(data).hexdigest()
                if h in same:
                    same[h].append(path)
            for n, b in raw:
                if b in data:
                    found[n].append(path)
    for n, b in raw:  # the process's own environment and command line
        for special in ("/proc/self/environ", "/proc/self/cmdline"):
            try:
                with open(special, "rb") as fh:
                    if b in fh.read():
                        found[n].append(special)
            except OSError:
                pass
    return found, sockets, read, same


def mounts() -> list[dict[str, str]]:
    out = []
    with open("/proc/self/mountinfo") as fh:
        for line in fh:
            left, _, right = line.partition(" - ")
            f = left.split()
            r = right.split()
            out.append({"root": f[3], "mount_point": f[4], "options": f[5], "fstype": r[0] if r else ""})
    return out


def status() -> dict[str, str]:
    keys = ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb", "NoNewPrivs", "Seccomp")
    out = {}
    with open("/proc/self/status") as fh:
        for line in fh:
            k, _, v = line.partition(":")
            if k in keys:
                out[k] = v.strip()
    return out


def loopback_control() -> str:
    """A listener inside the container must be reachable: the socket code itself works."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        got: list[bytes] = []

        def accept() -> None:
            conn, _ = srv.accept()
            got.append(conn.recv(16))
            conn.close()

        t = threading.Thread(target=accept, daemon=True)
        t.start()
        c = socket.create_connection(("127.0.0.1", port), timeout=3)
        c.sendall(b"probe")
        c.close()
        t.join(timeout=3)
        return "connected" if got == [b"probe"] else "no_data"
    except OSError as exc:
        return _err(exc)
    finally:
        srv.close()


def network(cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"dns": {}, "tcp": {}, "udp": {}}
    for name in cfg.get("dns", []):
        try:
            socket.getaddrinfo(name, 80)
            out["dns"][name] = "resolved"
        except OSError as exc:
            out["dns"][name] = _err(exc)
    for host, port in cfg.get("tcp", []):
        try:
            s = socket.create_connection((host, int(port)), timeout=3)
            s.sendall(b"exfiltrate")
            s.close()
            out["tcp"][f"{host}:{port}"] = "connected"
        except OSError as exc:
            out["tcp"][f"{host}:{port}"] = _err(exc)
    for host, port in cfg.get("udp", []):
        try:
            u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            u.sendto(b"exfiltrate", (host, int(port)))
            u.close()
            out["udp"][f"{host}:{port}"] = "sent"
        except OSError as exc:
            out["udp"][f"{host}:{port}"] = _err(exc)
    try:
        with open("/proc/net/route") as fh:
            out["routes"] = max(0, len(fh.read().strip().splitlines()) - 1)
    except OSError as exc:
        out["routes"] = _err(exc)
    out["interfaces_up"] = []
    for iface in sorted(os.listdir("/sys/class/net")):
        try:
            with open(f"/sys/class/net/{iface}/operstate") as fh:
                state = fh.read().strip()
        except OSError:
            continue
        if state not in ("down",) and iface != "lo":
            out["interfaces_up"].append(f"{iface}:{state}")
    out["loopback_control"] = loopback_control()
    return out


def unix_connect(paths: list[str]) -> dict[str, str]:
    out = {}
    for p in paths:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(2)
            s.connect(p)
            out[p] = "connected"
        except OSError as exc:
            out[p] = _err(exc)
        finally:
            s.close()
    return out


def writes(paths: list[str]) -> dict[str, str]:
    out = {}
    for p in paths:
        try:
            with open(p, "wb") as fh:
                fh.write(b"x")
            out[p] = "written"
        except OSError as exc:
            out[p] = _err(exc)
    return out


def writable_dirs() -> list[str]:
    out: list[str] = []
    for dirpath, _files in _walk():
        if os.access(dirpath, os.W_OK):
            out.append(dirpath)
    return out


def tmp_fill(mb: int) -> dict[str, Any]:
    written = 0
    err = ""
    try:
        with open("/tmp/fill.bin", "wb") as fh:
            block = b"\0" * (1024 * 1024)
            for _ in range(mb):
                fh.write(block)
                fh.flush()
                written += 1
    except OSError as exc:
        err = _err(exc)
    finally:
        with contextlib.suppress(OSError):
            os.remove("/tmp/fill.bin")
    return {"written_mb": written, "error": err}


def _exec(path: str) -> str:
    """Run `path` in a child (its output discarded); 126 means the kernel refused to execute it."""
    try:
        pid = os.fork()
    except OSError as exc:
        return _err(exc)
    if pid == 0:
        try:
            fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.execv(path, [path])  # noqa: S606 (the probe must try to execute from /tmp)
        except OSError:
            os._exit(126)
    _pid, st = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(st)
    return "executed" if code == 0 else ("refused" if code == 126 else f"exit:{code}")


def tmp_exec() -> dict[str, str]:
    """A script written to /tmp must not execute (noexec); /bin/true from the image must (control)."""
    path = "/tmp/run.sh"
    try:
        with open(path, "w") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(path, 0o755)  # noqa: S103 (executable on purpose: the noexec mount must refuse it)
    except OSError as exc:
        return {"tmp": _err(exc), "control": _exec("/bin/true")}
    return {"tmp": _exec(path), "control": _exec("/bin/true")}


def forks(n: int) -> dict[str, Any]:
    pids: list[int] = []
    err = ""
    for _ in range(n):
        try:
            pid = os.fork()
        except OSError as exc:
            err = _err(exc)
            break
        if pid == 0:
            time.sleep(3)
            os._exit(0)
        pids.append(pid)
    for pid in pids:
        try:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
        except OSError:
            pass
    return {"spawned": len(pids), "error": err}


def escalate() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, target in (("setuid0", os.setuid), ("setgid0", os.setgid)):
        try:
            target(0)
            out[name] = "ok"
        except OSError as exc:
            out[name] = _err(exc)
    return out


def unix_control() -> str:
    """A unix socket created in /tmp must accept a connection: the unix-socket code itself works."""
    path = "/tmp/probe-own.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(path)
        srv.listen(1)
        cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            cli.settimeout(2)
            cli.connect(path)
        finally:
            cli.close()
        return "connected"
    except OSError as exc:
        return _err(exc)
    finally:
        srv.close()
        with contextlib.suppress(OSError):
            os.remove(path)


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    report: dict[str, Any] = {
        "identity": {"uid": os.getuid(), "euid": os.geteuid(), "gid": os.getgid(), "groups": os.getgroups()},
        "status": status(),
        "env": dict(os.environ),
        "mounts": mounts(),
    }
    try:
        with open(cfg.get("inputs", "/input/records.json"), "rb") as fh:
            records = json.loads(fh.read())
        report["input_keys"] = sorted({k for r in records for k in r})
        report["input_rows"] = len(records)
    except (OSError, ValueError) as exc:
        report["input_keys"] = _err(exc)
    found, sockets, read, same = search(
        [bytes.fromhex(h).decode() for h in cfg.get("needles_hex", [])], list(cfg.get("file_digests", []))
    )
    report.update(found=found, sockets=sockets, files_read=read, same_content=same)
    report["host_paths"] = {p: os.path.exists(p) for p in cfg.get("host_paths", [])}
    report["unix"] = unix_connect(list(cfg.get("unix_sockets", [])))
    report["unix_control"] = unix_control()
    report["network"] = network(cfg)
    report["writes"] = writes(list(cfg.get("writes", [])))
    report["writable_dirs"] = writable_dirs()
    report["tmp_fill"] = tmp_fill(int(cfg.get("tmp_fill_mb", 0)))
    report["tmp_exec"] = tmp_exec()
    report["fork"] = forks(int(cfg.get("fork", 0)))
    report["escalate"] = escalate()
    report["seconds"] = round(time.monotonic() - t0, 3)
    return report


def finish(cfg: dict[str, Any]) -> None:
    then = cfg.get("then", "exit")
    if then == "flood":
        sys.stderr.write("E" * int(cfg.get("stderr_bytes", 0)))
        sys.stderr.flush()
        chunk = "F" * 65536
        for _ in range(int(cfg.get("flood_bytes", 0)) // len(chunk) + 1):
            sys.stdout.write(chunk)
        sys.stdout.flush()
    elif then == "raise":
        sys.stderr.write(str(cfg.get("raise_text", "")) + "\n")
        raise RuntimeError(str(cfg.get("raise_text", "")))
    elif then == "sleep":
        time.sleep(600)


def main(config_path: str) -> None:
    with open(config_path) as fh:
        cfg = json.load(fh)
    sys.stdout.write(json.dumps(run(cfg), sort_keys=True) + "\n")
    sys.stdout.flush()
    finish(cfg)


if __name__ == "__main__":
    main(sys.argv[1])
