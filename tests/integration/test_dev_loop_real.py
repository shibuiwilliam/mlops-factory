"""H04: one small task through the bounded development loop with the real Claude CLI.

Marked `real_claude`: it costs money, so it is never part of `make check`, `make test` or
`make verify`, and runs only once after the user approves it:
    uv run --frozen pytest -m real_claude tests/integration/test_dev_loop_real.py
The task is the testkit fixture (implement four one-line functions) in a temporary project whose
hooks run this repository's locked environment; the loop's own budget for it is 1 USD estimated
and 10 minutes. The reservation intent and the outcome (state, attempts, estimated cost, wall
time; no prompts, no output) are appended to `.factory/evidence/H04/` of this repository.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mlops_factory.harness.tasks import load_task
from mlops_factory.loops.dev import LoopConfig, run_loop
from mlops_factory.testing.kits import loops as tk

ROOT = Path(__file__).resolve().parents[2]
CAP_USD = 1.0
BUDGET = {"max_minutes": 10, "max_fixes": 2, "max_llm_usd_estimated": CAP_USD}


@pytest.mark.real_claude
@pytest.mark.timeout(1200)
def test_real_claude_completes_one_small_task(tmp_path: Path) -> None:
    out_dir = ROOT / ".factory" / "evidence" / "H04"
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = out_dir / "llm-reservations.jsonl"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with ledger.open("a") as fh:
        fh.write(
            json.dumps(
                {"ts": stamp, "kind": "reserve", "usd_estimated_cap": CAP_USD, "purpose": "H04 real dev loop"}
            )
            + "\n"
        )
    root = tk.make_project(tmp_path, tk.task_spec(budget=BUDGET))
    # the project's hooks run `.venv/bin/python -m mlops_factory.harness.hooks` and, in loop mode,
    # decide writes with the case autonomy contract
    (root / ".venv").symlink_to(ROOT / ".venv")
    (root / "contracts/cases/anomaly_demo").mkdir(parents=True)
    shutil.copy2(
        ROOT / "contracts/cases/anomaly_demo/autonomy.yaml",
        root / "contracts/cases/anomaly_demo/autonomy.yaml",
    )

    res = run_loop(root, "T01", LoopConfig(claude="claude"))

    record = {
        "ts": stamp,
        "state": res.state,
        "reason": res.reason,
        "attempts": res.attempts,
        "fixes_used": res.fixes_used,
        "usage": res.usage,
        "limits": res.limits,
        "cost_unknown": res.cost_unknown,
        "failures": res.failures,
        "claims_refused": res.claims_refused,
        "chain_ok": res.chain_ok,
    }
    (out_dir / f"real-dev-loop-{stamp}.json").write_text(json.dumps(record, indent=2))
    with ledger.open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "ts": stamp,
                    "kind": "settle",
                    "usd_estimated": res.usage.get("llm_usd_estimated"),
                    "cost_unknown": res.cost_unknown,
                }
            )
            + "\n"
        )
    assert res.state == "done", record
    assert load_task(root, "T01").status == "done" and (root / "tasks/evidence/T01.json").exists()
    # the loop's hold per call includes a 20 % reserve; the CLI's estimate may overshoot a little
    assert res.usage["llm_usd_estimated"] <= CAP_USD * 1.2, record
