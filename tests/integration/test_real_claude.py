"""H02: one small, budgeted connection check against the real Claude CLI.

Marked `real_claude`: never part of `make check`/`make verify`. Run explicitly:
    uv run --frozen pytest -m real_claude tests/integration/test_real_claude.py
The reservation and the CLI's estimated cost are recorded under .factory/evidence/H02/.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mlops_factory.harness import claude_adapter as ca

ROOT = Path(__file__).resolve().parents[2]
CAP_USD = 0.30


@pytest.mark.real_claude
def test_real_cli_connection_once() -> None:
    out_dir = ROOT / ".factory/evidence/H02"
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = out_dir / "llm-reservations.jsonl"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with ledger.open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "ts": stamp,
                    "kind": "reserve",
                    "usd_estimated_cap": CAP_USD,
                    "purpose": "H02 real CLI connection check",
                }
            )
            + "\n"
        )
    cap = ca.probe("claude")
    schema = {
        "type": "object",
        "required": ["ok", "summary"],
        "additionalProperties": False,
        "properties": {"ok": {"type": "boolean"}, "summary": {"type": "string", "maxLength": 80}},
    }
    res = ca.run(
        cap,
        ca.ClaudeRequest(
            prompt="Connection check. Do not use any tools. Return ok=true and summary='connected'.",
            output_schema=schema,
            permission_mode="dontAsk",
            max_budget_usd=CAP_USD,
            timeout_seconds=240,
            max_turns=2,
            settings_path=ROOT / ".claude/loop-settings.json",
            cwd=ROOT,
        ),
    )
    record = {
        "ts": stamp,
        "cli_version": cap.version,
        "ok": res.ok,
        "error_class": res.error_class,
        "error": res.error,
        "cost_usd_estimated": res.cost_usd,
        "cost_unknown": res.cost_unknown,
        "num_turns": res.num_turns,
        "duration_seconds": round(res.duration_seconds, 2),
        "unsupported_optional": res.unsupported_optional,
        "structured": res.structured,
    }
    (out_dir / f"real-claude-{stamp}.json").write_text(json.dumps(record, indent=2))
    with ledger.open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "ts": stamp,
                    "kind": "settle",
                    "usd_estimated": res.cost_usd,
                    "cost_unknown": res.cost_unknown,
                }
            )
            + "\n"
        )
    assert res.ok, record
    assert res.structured == {"ok": True, "summary": "connected"}
    assert res.cost_usd is not None and res.cost_usd <= CAP_USD * 1.5
