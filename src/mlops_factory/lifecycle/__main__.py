"""`python -m mlops_factory.lifecycle ttl | restore <backup> | audit` (counts and identifiers only).

ttl      delete what expired (`--event-days`, `--payload-days`) with its derived copies
restore  put a control-ledger backup in place and replay the tombstone log over it (stop the
         services first)
audit    list what of a tombstoned subject is still reachable (exit 1 if anything)
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from mlops_factory.paths import ProjectRootError, project_paths

from . import purge
from .policy import RetentionPolicy
from .tombstones import TombstoneLogBroken


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mlops_factory.lifecycle")
    sub = parser.add_subparsers(dest="command", required=True)
    ttl = sub.add_parser("ttl")
    ttl.add_argument("--event-days", type=int, default=RetentionPolicy().event_days)
    ttl.add_argument("--payload-days", type=int, default=RetentionPolicy().payload_days)
    restore = sub.add_parser("restore")
    restore.add_argument("backup", type=Path)
    sub.add_parser("audit")
    ns = parser.parse_args(argv)
    try:
        paths = project_paths()
        if ns.command == "ttl":
            result = purge.run_ttl(paths, policy=RetentionPolicy(ns.event_days, ns.payload_days))
            print(json.dumps(result.facts(), indent=1, sort_keys=True))
            return 0
        if ns.command == "restore":
            restored = purge.restore_control_db(paths, ns.backup)
            print(json.dumps({"replayed": restored.replayed, "residual": list(restored.residual)}, indent=1))
            return 0 if restored.clean else 1
        problems = purge.audit_residual(paths)
        print(json.dumps({"residual": problems}, indent=1))
        return 1 if problems else 0
    except (ProjectRootError, TombstoneLogBroken, ValueError, OSError, sqlite3.Error) as exc:
        print(f"lifecycle: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
