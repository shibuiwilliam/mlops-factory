"""Dispatcher process for crash/recovery tests (W04).

    python -m mlops_factory.testing.run_dispatcher <root> submit [--seconds N]
    python -m mlops_factory.testing.run_dispatcher <root> recover

`FACTORY_CRASH_AT=<point>` makes the process die abruptly at that point.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mlops_factory.control.budget import Budget
from mlops_factory.control.dispatch import Controller
from mlops_factory.control.executor import Executor, Limits, proc_operations
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths

LIMITS = Limits(wall_seconds=120, grace_seconds=1, poll_seconds=0.05)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("mode", choices=["submit", "recover"])
    ap.add_argument("--seconds", type=float, default=1.0)
    a = ap.parse_args(argv)
    paths = FactoryPaths(a.root).ensure()
    led = Ledger(paths.control_db)
    budget = Budget(led)
    ex = Executor(led, paths, proc_operations(), stop_flag=budget.stopped)
    ctl = Controller(led, budget, ex, owner=f"dispatcher-{a.mode}")
    ctl.acquire_lease()
    if a.mode == "submit":
        budget.set_limits("request:r1", {"trials": 5, "wall_seconds": 1000}, source="test")
        job = ctl.submit(
            "testing.work",
            "trial-1",
            {"positional": ["work"], "args": {"seconds": a.seconds}},
            scopes=["request:r1"],
            amounts={"trials": 1, "wall_seconds": 300},
            actor="agent",
        )
        print(f"JOB {job.job_id}", flush=True)
        rep = ctl.dispatch_pending(LIMITS)
    else:
        rep = ctl.reconcile(LIMITS)
        rep.actions += ctl.dispatch_pending(LIMITS).actions
    ctl.release_lease()
    print("REPORT " + json.dumps(rep.actions), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
