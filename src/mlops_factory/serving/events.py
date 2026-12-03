"""Export of recorded predictions as `PredictionEvent` JSONL (S02).

    python -m mlops_factory.serving.events        # or export_events(FactoryPaths(root))

The events are written by `serving.records` in the same transaction as the outcome they
describe (`prediction_events`, ordered by `seq`): one event per record of every answered
attempt (`ok`, `error`, `rejected`); a replayed response adds none. The export copies them,
unchanged, to `.factory/events/predictions/<after>-<last>.jsonl`, which holds exactly the
events with `after < seq <= last`.

Idempotent (no event is exported twice, none is skipped):
- the high-water mark (`prediction_exports.last_seq`) is advanced only after the file is
  complete: written to a temporary name, fsynced, renamed, directory fsynced;
- a crash between the rename and the high-water mark (crash point
  `prediction_export_after_file`) leaves a file named `<hwm>-<last>.jsonl`; the next export
  checks that it holds exactly the expected prediction ids and adopts it instead of writing them
  again (a mismatching file is refused, never guessed);
- one exporter at a time (an exclusive lock file under `.factory/locks/`).

The events carry digests, release identifiers, the outputs and a bounded numeric
`feature_summary`; no raw record, header or secret is ever part of them (`serving.records`).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sqlite3
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from mlops_factory.contracts.manifests import PredictionEvent
from mlops_factory.control.crash import crash_point
from mlops_factory.control.db import connect, write_tx
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.serving.records import migrate_control

EXPORT_NAME = "predictions.jsonl"
SUBDIR = "predictions"
DEFAULT_BATCH = 5000
CRASH_AFTER_FILE = "prediction_export_after_file"
_FILE = re.compile(r"(\d{12})-(\d{12})\.jsonl")


class ExportError(RuntimeError):
    """The exported files and the high-water mark disagree; nothing is guessed."""


@dataclass(frozen=True)
class ExportResult:
    exported: int  # events written by this run
    adopted: int  # events of a file a crashed run had already written
    files: tuple[Path, ...]
    high_water: int


def events_dir(paths: FactoryPaths) -> Path:
    return paths.events / SUBDIR


@contextmanager
def _exclusive(lock_path: Path) -> Generator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _high_water(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT last_seq FROM prediction_exports WHERE name=?", (EXPORT_NAME,)).fetchone()
    return int(row["last_seq"]) if row else 0


def _advance(conn: sqlite3.Connection, old: int, new: int) -> None:
    now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    with write_tx(conn):
        if _high_water(conn) != old:
            raise ExportError(f"the export high-water mark moved from {old} during the export")
        conn.execute(
            "INSERT INTO prediction_exports(name, last_seq, updated_at) VALUES (?,?,?)"
            " ON CONFLICT(name) DO UPDATE SET last_seq=excluded.last_seq, updated_at=excluded.updated_at",
            (EXPORT_NAME, new, now),
        )


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _file_name(after: int, last: int) -> str:
    return f"{after:012d}-{last:012d}.jsonl"


def _adopt(conn: sqlite3.Connection, out_dir: Path, hwm: int) -> tuple[int, int, Path] | None:
    """A complete file left by a crashed export at the current high-water mark, verified."""
    found = sorted(out_dir.glob(f"{hwm:012d}-*.jsonl"))
    if not found:
        return None
    if len(found) > 1:
        raise ExportError(f"{len(found)} export files start at high-water mark {hwm}")
    path = found[0]
    m = _FILE.fullmatch(path.name)
    if m is None or int(m.group(2)) <= hwm:
        raise ExportError(f"unexpected export file name {path.name}")
    last = int(m.group(2))
    expected = [
        r["prediction_id"]
        for r in conn.execute(
            "SELECT prediction_id FROM prediction_events WHERE seq > ? AND seq <= ? ORDER BY seq", (hwm, last)
        )
    ]
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        found_ids = [PredictionEvent.model_validate_json(line).prediction_id for line in lines]
    except ValueError as exc:
        raise ExportError(f"{path.name} does not hold valid prediction events") from exc
    if found_ids != expected:
        raise ExportError(f"{path.name} does not hold exactly the events {hwm} < seq <= {last}")
    return last, len(found_ids), path


def _write(out_dir: Path, after: int, last: int, lines: Sequence[str]) -> Path:
    final = out_dir / _file_name(after, last)
    tmp = out_dir / f".{final.name}.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line)
            fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, final)
    _fsync_dir(out_dir)
    return final


def export_events(paths: FactoryPaths, *, batch_size: int = DEFAULT_BATCH) -> ExportResult:
    """Export every recorded prediction event not exported yet (idempotent; see module docstring)."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    out_dir = events_dir(paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = adopted = 0
    files: list[Path] = []
    with _exclusive(paths.locks / "prediction-events-export.lock"):
        for stale in out_dir.glob(".*.jsonl.tmp"):  # an interrupted write (we hold the lock)
            stale.unlink()
        conn = connect(paths.control_db)
        try:
            migrate_control(conn)
            hwm = _high_water(conn)
            while True:
                left = _adopt(conn, out_dir, hwm)
                if left is not None:
                    last, n, path = left
                    _advance(conn, hwm, last)
                    hwm, adopted = last, adopted + n
                    files.append(path)
                    continue
                rows = conn.execute(
                    "SELECT seq, event_json FROM prediction_events WHERE seq > ? ORDER BY seq LIMIT ?",
                    (hwm, batch_size),
                ).fetchall()
                if not rows:
                    break
                last = int(rows[-1]["seq"])
                path = _write(out_dir, hwm, last, [r["event_json"] for r in rows])
                crash_point(CRASH_AFTER_FILE)
                _advance(conn, hwm, last)
                hwm, exported = last, exported + len(rows)
                files.append(path)
        finally:
            conn.close()
    return ExportResult(exported=exported, adopted=adopted, files=tuple(files), high_water=hwm)


def read_events(paths: FactoryPaths) -> list[PredictionEvent]:
    """All exported events, in export order."""
    out: list[PredictionEvent] = []
    directory = events_dir(paths)
    if not directory.exists():
        return out
    for path in sorted(p for p in directory.iterdir() if _FILE.fullmatch(p.name)):
        for line in path.read_text(encoding="utf-8").splitlines():
            out.append(PredictionEvent.model_validate_json(line))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m mlops_factory.serving.events",
        description="Export recorded predictions as PredictionEvent JSONL under .factory/events/ (S02).",
        allow_abbrev=False,
    )
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    args = ap.parse_args(argv)
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        print(f"events: project boundary error: {exc}", file=sys.stderr)
        return 3
    try:
        res = export_events(FactoryPaths(root), batch_size=args.batch_size)
    except (ExportError, ValueError, OSError, sqlite3.Error) as exc:
        print(f"events: export failed: {type(exc).__name__}: {exc}"[:600], file=sys.stderr)
        return 1
    summary = {
        "exported": res.exported,
        "adopted": res.adopted,
        "high_water": res.high_water,
        "files": [str(p.relative_to(root)) for p in res.files],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
