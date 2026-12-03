"""Training and load tests are mutually exclusive (S04, docs/design/02-mac-runtime.md).

    python -m mlops_factory.runtime.exclusive status
    python -m mlops_factory.runtime.exclusive run --kind training|load_test [--detail TEXT] -- CMD [ARG...]

One lease row, `exclusive:compute`, in the control ledger's `leases` table (W04) admits one heavy
computation at a time: a training run or a load test (also two trainings or two load tests are
refused: the profiles allow one training at a time).

A lease is held by *work*, not by one pid. It records the acquiring process (pid + process start
time), a random per-lease token and, for `run`, the command's process group. It is live while any of
these is true:
- the recorded process is alive with the recorded start time (a reused pid is not it);
- a process of this user carries the token in its environment (`FACTORY_EXCLUSIVE_TOKEN`, with this
  project's root in `FACTORY_EXCLUSIVE_ROOT`): the command and everything it starts inherit both;
- (`run`) a process is still in the command's process group (other than a new process that reused
  the leader's pid). macOS does not show the environment of its own system binaries (`/bin/sh`,
  `/bin/sleep`), so the group is what covers `sh -c` and similar wrappers.
Only when none holds is the lease stale; the next `acquire` takes it over (audited with the stale
holder). Limit: a descendant that leaves the process group *and* hides its environment (a system
binary started in a new session, or a process that clears its environment) is not seen.

- `acquire` admits the caller in one IMMEDIATE transaction, or raises `ExclusiveBusy` naming the
  holder's kind and pid. Nothing waits: the second one is refused.
- `release` (and leaving `hold`) deletes the row if it is still the caller's and no other process
  carries the token; otherwise the row is marked released (the caller no longer counts) and becomes
  stale when that work ends.
- `hold` puts the token into this process's environment while the block runs, so subprocesses it
  starts carry it.
- `run` acquires for its own process, makes the command the leader of its own process group (unless
  it already leads one, or it runs in the foreground of a terminal, where the terminal's job group is
  kept so that Ctrl-C still reaches it: the lease then lasts until that whole job ends), and `exec`s
  the command with the token in its environment (same pid and start time).

Every acquisition, take-over, refusal and release is an audit event (entity `exclusive`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import secrets
import sqlite3
import sys
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, get_args

import psutil

from mlops_factory.control.db import write_tx
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

LEASE = "exclusive:compute"
TOKEN_ENV = "FACTORY_EXCLUSIVE_TOKEN"  # noqa: S105 - name of the env var carrying a lease marker
ROOT_ENV = "FACTORY_EXCLUSIVE_ROOT"
Kind = Literal["training", "load_test"]
KINDS: tuple[str, ...] = get_args(Kind)
EXIT_OK, EXIT_FAIL, EXIT_ROOT, EXIT_USAGE, EXIT_BUSY = 0, 1, 3, 64, 73
_TOLERANCE_S = 0.05
_DETAIL_MAX = 200


class ExclusiveBusy(RuntimeError):
    def __init__(self, holder: Holder, wanted: str, why: str) -> None:
        super().__init__(
            f"{wanted} refused: {holder.kind} holds the compute lease (pid {holder.pid}, since "
            f"{holder.since}; {why}); training and load tests are mutually exclusive"
        )
        self.holder = holder
        self.wanted = wanted


@dataclass(frozen=True)
class Holder:
    kind: str
    detail: str
    pid: int
    create_time: float
    since: str
    token: str | None = None
    pgid: int | None = None  # the command's process group (`run` only)
    released: bool = False  # released while its work still ran: only that work keeps it

    def _leader_alive(self) -> bool:
        try:
            p = psutil.Process(self.pid)
            return (
                abs(p.create_time() - self.create_time) <= _TOLERANCE_S and p.status() != psutil.STATUS_ZOMBIE
            )
        except psutil.Error:
            return False

    def carriers(self, root: Path) -> list[psutil.Process]:
        """Processes of this user that carry the lease token for this project, or (for `run`) are
        still in the command's process group."""
        if self.token is None and self.pgid is None:
            return []
        out: list[psutil.Process] = []
        uid, me, want = os.getuid(), os.getpid(), root.resolve()
        for p in psutil.process_iter():
            try:
                if p.pid == me or p.uids().real != uid or p.status() == psutil.STATUS_ZOMBIE:
                    continue
                if self.pgid is not None and os.getpgid(p.pid) == self.pgid:
                    reused_leader = (
                        p.pid == self.pid and abs(p.create_time() - self.create_time) > _TOLERANCE_S
                    )
                    if not reused_leader:
                        out.append(p)
                        continue
                if self.token is not None:
                    env = p.environ()
                    if env.get(TOKEN_ENV) == self.token and _same_path(env.get(ROOT_ENV), want):
                        out.append(p)
            except (OSError, psutil.Error):
                continue
        return out

    def why_alive(self, root: Path) -> str | None:
        if not self.released and self._leader_alive():
            return "its process runs"
        found = self.carriers(root)
        if found:
            return f"{len(found)} process(es) of its work still run (pid {found[0].pid})"
        return None

    def alive(self, root: Path) -> bool:
        return self.why_alive(root) is not None


def _same_path(value: str | None, want: Path) -> bool:
    try:
        return bool(value) and Path(str(value)).resolve() == want
    except (OSError, RuntimeError):
        return False


def _holder(row: sqlite3.Row) -> Holder:
    owner = str(row["owner"])
    pid, ct, since = int(row["pid"]), float(row["pid_create_time"]), str(row["updated_at"])
    try:
        data = json.loads(owner)
        pgid = data.get("pgid")
        return Holder(
            str(data["kind"]),
            str(data.get("detail", "")),
            pid,
            ct,
            since,
            data.get("token") if isinstance(data.get("token"), str) else None,
            int(pgid) if isinstance(pgid, int) else None,
            data.get("released") is True,
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        kind, _, detail = owner.partition(":")  # a row without a token: liveness by pid only
        return Holder(kind, detail, pid, ct, since)


def _row(led: Ledger) -> sqlite3.Row | None:
    row: sqlite3.Row | None = led.conn.execute("SELECT * FROM leases WHERE name=?", (LEASE,)).fetchone()
    return row


def _public(h: Holder) -> dict[str, object]:
    d: dict[str, object] = asdict(h)
    d.pop("token")
    return d


def current_holder(paths: FactoryPaths) -> Holder | None:
    """The live holder, or None (no row, or nothing of the recorded holder's work runs: stale)."""
    with Ledger(paths.control_db) as led:
        row = _row(led)
    if row is None:
        return None
    h = _holder(row)
    return h if h.alive(paths.root) else None


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown exclusive kind {kind!r}; choose from {list(KINDS)}")


def acquire(
    paths: FactoryPaths, kind: str, *, detail: str = "", pid: int | None = None, pgid: int | None = None
) -> Holder:
    """Admit `kind` for process `pid` (default: this process) or raise `ExclusiveBusy`."""
    _check_kind(kind)
    detail = " ".join(detail.split())[:_DETAIL_MAX]
    me = psutil.Process(pid or os.getpid())
    token = secrets.token_hex(16)
    mine = Holder(kind, detail, me.pid, me.create_time(), "", token, pgid)
    busy: ExclusiveBusy | None = None
    with Ledger(paths.control_db) as led, write_tx(led.conn):
        row = _row(led)
        held = _holder(row) if row is not None else None
        why = held.why_alive(paths.root) if held is not None else None
        if held is not None and why is not None:
            led._append_event(
                "exclusive",
                LEASE,
                "refused",
                kind,
                detail={"wanted": kind, "pid": mine.pid, "holder": _public(held), "why": why},
            )
            busy = ExclusiveBusy(held, kind, why)
        else:
            since = led.now()
            owner = json.dumps({"kind": kind, "detail": detail, "token": token, "pgid": pgid}, sort_keys=True)
            led.conn.execute(
                "INSERT INTO leases(name, owner, pid, pid_create_time, expires_at, updated_at)"
                " VALUES (?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET owner=excluded.owner,"
                " pid=excluded.pid, pid_create_time=excluded.pid_create_time,"
                " expires_at=excluded.expires_at, updated_at=excluded.updated_at",
                # liveness (process, token carriers, process group) decides, not the expiry
                (LEASE, owner, mine.pid, mine.create_time, time.time(), since),
            )
            led._append_event(
                "exclusive",
                LEASE,
                "acquired",
                kind,
                detail={
                    "kind": kind,
                    "pid": mine.pid,
                    "pgid": pgid,
                    "detail": detail,
                    "took_over_stale": _public(held) if held is not None else None,
                },
            )
            mine = Holder(kind, detail, mine.pid, mine.create_time, since, token, pgid)
    if busy is not None:  # the refusal event was committed with the transaction
        raise busy
    return mine


def release(paths: FactoryPaths, holder: Holder) -> bool:
    """Delete the lease if it is still `holder`'s and no other process carries its token.
    Returns False (row kept; stale once that work ends) otherwise."""
    with Ledger(paths.control_db) as led, write_tx(led.conn):
        row = _row(led)
        if row is None:
            return False
        held = _holder(row)
        same = (held.pid, held.token) == (holder.pid, holder.token)
        if not same or abs(held.create_time - holder.create_time) > _TOLERANCE_S:
            return False
        others = [p.pid for p in held.carriers(paths.root) if p.pid != holder.pid]
        if others:
            # the caller is done, its work is not: from now on only that work keeps the lease
            data = {"kind": held.kind, "detail": held.detail, "token": held.token, "pgid": held.pgid}
            owner = json.dumps({**data, "released": True}, sort_keys=True)
            led.conn.execute("UPDATE leases SET owner=? WHERE name=?", (owner, LEASE))
            led._append_event(
                "exclusive",
                LEASE,
                "release_deferred",
                holder.kind,
                detail={"pid": holder.pid, "running": others},
            )
            return False
        led.conn.execute("DELETE FROM leases WHERE name=?", (LEASE,))
        led._append_event("exclusive", LEASE, "released", holder.kind, detail={"pid": holder.pid})
        return True


@contextmanager
def hold(paths: FactoryPaths, kind: str, *, detail: str = "") -> Generator[Holder]:
    """Hold the compute lease while the block runs; subprocesses started in it carry the token."""
    h = acquire(paths, kind, detail=detail)
    saved = {k: os.environ.get(k) for k in (TOKEN_ENV, ROOT_ENV)}
    assert h.token is not None
    os.environ[TOKEN_ENV] = h.token
    os.environ[ROOT_ENV] = str(paths.root.resolve())
    try:
        yield h
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        release(paths, h)


# ----------------------------------------------------------------------------- command line


def _command_group() -> int:
    """The process group the command will run in (see the module docstring)."""
    pid = os.getpid()
    if os.getpgid(0) == pid:
        return pid
    with contextlib.suppress(OSError):
        fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
        try:
            if os.tcgetpgrp(fd) == os.getpgid(0):
                return os.getpgid(0)  # in a terminal's foreground job: keep it (Ctrl-C reaches it)
        finally:
            os.close(fd)
    os.setpgid(0, 0)
    return pid


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.runtime.exclusive", allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="show the live holder of the compute lease")
    run = sub.add_parser("run", help="hold the lease and exec the command (no shell)")
    run.add_argument("--kind", required=True, choices=KINDS)
    run.add_argument("--detail", default="")
    run.add_argument("argv", nargs=argparse.REMAINDER)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        paths = FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        print(f"exclusive: project boundary error: {exc}", file=sys.stderr)
        return EXIT_ROOT
    if args.command == "status":
        h = current_holder(paths)
        print(json.dumps({"lease": LEASE, "holder": _public(h) if h else None}, sort_keys=True))
        return EXIT_OK
    cmd = list(args.argv)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("exclusive: give the command after --", file=sys.stderr)
        return EXIT_USAGE
    try:
        held = acquire(
            paths, args.kind, detail=args.detail or os.path.basename(cmd[0]), pgid=_command_group()
        )
    except ExclusiveBusy as exc:
        print(f"exclusive: {exc}", file=sys.stderr)
        return EXIT_BUSY
    assert held.token is not None
    env = {**os.environ, TOKEN_ENV: held.token, ROOT_ENV: str(paths.root.resolve())}
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.execvpe(cmd[0], cmd, env)  # noqa: S606 - argv without a shell; same pid and start time
    except OSError as exc:
        release(paths, held)
        print(f"exclusive: cannot run {cmd[0]!r}: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_FAIL
    return EXIT_FAIL  # pragma: no cover - execvpe does not return


if __name__ == "__main__":
    raise SystemExit(main())
