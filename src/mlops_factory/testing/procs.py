"""Child-process behaviours for executor/recovery tests (H03, used by W02/W04).

    python -m mlops_factory.testing.procs <behaviour> [--seconds N] [--workdir DIR]

Behaviours: ok, fail, sleep, hang (no heartbeat), heartbeat, spawn_grandchild,
log_flood, ignore_term, alloc (RSS growth), device_error, self_kill.
Writes `started` and heartbeat files into --workdir like a real job would.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

EXIT_DEVICE_ERROR = 86


def _beat(workdir: Path) -> None:
    (workdir / "heartbeat").write_text(str(time.time()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("behaviour")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--workdir", type=Path, default=Path("."))
    ap.add_argument("--mib", type=int, default=200)
    ap.add_argument("--job-token", default=None)
    a = ap.parse_args(argv)
    a.workdir.mkdir(parents=True, exist_ok=True)
    (a.workdir / "started").write_text(str(os.getpid()))
    b = a.behaviour
    if b == "work":
        # a real-job look-alike: count starts, write outputs, then an atomic result manifest
        import hashlib
        import json

        with (a.workdir / "starts.log").open("a") as fh:
            fh.write(f"{os.getpid()}\n")
        out = a.workdir / "out"
        out.mkdir(exist_ok=True)
        deadline = time.time() + a.seconds
        while time.time() < deadline:
            _beat(a.workdir)
            time.sleep(0.05)
        data = b"model-weights-" + str(a.seconds).encode()
        (out / "model.bin").write_bytes(data)
        tmp = out / ".result.json.tmp"
        tmp.write_text(json.dumps({"files": {"model.bin": "sha256:" + hashlib.sha256(data).hexdigest()}}))
        os.replace(tmp, out / "result.json")
        crash = os.environ.get("FACTORY_CRASH_AT_CHILD")
        if crash == "after_result":
            os.kill(os.getppid(), 9)  # the supervisor dies after the artifact is final
        return 0
    if b == "ok":
        (a.workdir / "out").mkdir(exist_ok=True)
        (a.workdir / "out" / "result.txt").write_text("done\n")
        return 0
    if b == "dump_env":
        import json

        (a.workdir / "out").mkdir(exist_ok=True)
        (a.workdir / "out" / "env.json").write_text(
            json.dumps({"keys": sorted(os.environ), "home": os.environ.get("HOME")})
        )
        return 0
    if b == "partial_then_fail":
        (a.workdir / "out").mkdir(exist_ok=True)
        (a.workdir / "out" / "model.partial").write_bytes(b"half-written")
        return 4
    if b == "fail":
        print("simulated failure", file=sys.stderr)
        return 3
    if b == "device_error":
        print("RuntimeError: MPS backend out of memory (simulated)", file=sys.stderr)
        return EXIT_DEVICE_ERROR
    if b == "self_kill":
        os.kill(os.getpid(), signal.SIGKILL)  # OOM-killer look-alike
    if b == "ignore_term":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if b == "spawn_grandchild":
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    deadline = time.time() + a.seconds
    blob: list[bytearray] = []
    while time.time() < deadline:
        if b in ("heartbeat", "spawn_grandchild", "ignore_term", "log_flood", "alloc", "sleep"):
            _beat(a.workdir)
        if b == "log_flood":
            sys.stdout.write("x" * 4096 + "\n")
            sys.stdout.flush()
            continue
        if b == "alloc":
            blob.append(bytearray(16 * 1024 * 1024))  # +16 MiB per tick
            if len(blob) * 16 >= a.mib:
                time.sleep(0.2)
                continue
        time.sleep(0.1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
