"""A minimal supervisor process for executor/recovery tests (W02/W04).

    python -m mlops_factory.testing.run_supervisor <db> <root> <behaviour> [--seconds N]

Creates one reserved job running `testing.proc <behaviour>`, prints `JOB <id>`
and supervises it with SIGINT/SIGTERM handlers installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mlops_factory.control.budget import Budget
from mlops_factory.control.executor import Executor, Limits, proc_operations
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("db", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("behaviour")
    ap.add_argument("--seconds", type=float, default=60)
    a = ap.parse_args(argv)
    paths = FactoryPaths(a.root).ensure()
    led = Ledger(a.db)
    job, _ = led.submit_job(
        "testing.proc",
        f"sup-{a.behaviour}",
        {"positional": [a.behaviour], "args": {"seconds": a.seconds}},
        actor="test",
    )
    led.transition(job.job_id, "reserved", expected_version=job.version, actor="test")
    ex = Executor(led, paths, proc_operations(), stop_flag=Budget(led).stopped)
    ex.install_signal_handlers()
    started, proc = ex.start(job.job_id)
    print(f"JOB {job.job_id} {started.pid}", flush=True)
    out = ex.supervise(job.job_id, proc, Limits(wall_seconds=120, grace_seconds=2))
    print("OUTCOME " + json.dumps({"state": out.state, "failure": out.failure_class}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
