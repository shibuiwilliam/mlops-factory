"""G15-S1: the broker accepts typed operations only and offers no person's operation (ADR-0080,
design 20 §3.5).

Checked on the broker itself and on its MCP surface, in-process and through a real `factory agents broker`
process on stdio (an MCP client lists and calls its tools).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.agents import broker as br
from mlops_factory.agents.mcp_broker import build_server
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits import loops as tk

PERSON_WORDS = (
    "done",
    "verify",
    "permit",
    "resume",
    "acceptance",
    "release",
    "abandon",
    "actor",
    "stop",
    "rebaseline",
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tk.make_project(tmp_path, tk.task_spec())


def _events(root: Path) -> list[dict[str, Any]]:
    with Ledger(FactoryPaths(root).control_db) as led:
        return list(led.events())


# ------------------------------------------------------------------ the operations


def test_the_broker_offers_only_typed_operations_and_no_persons_operation() -> None:
    # `claim` is not offered: a claim made through the broker would be bound to no agent (G15 review)
    assert set(br.OPERATIONS) == {"task_status", "task_show", "scope_check", "note"}
    assert not set(br.OPERATIONS) & br.HUMAN_OPERATIONS
    for name in br.OPERATIONS:
        assert not any(w in name for w in PERSON_WORDS), name
    for model, _method in br.OPERATIONS.values():
        assert model.model_config.get("extra") == "forbid" and model.model_config.get("strict") is True


@pytest.mark.parametrize("op", sorted(br.HUMAN_OPERATIONS))
def test_every_persons_operation_is_refused_by_name(root: Path, op: str) -> None:
    before = len(_events(root)) if FactoryPaths(root).control_db.exists() else 0
    with pytest.raises(br.BrokerError) as exc:
        br.Broker(root).handle(op, {"task_id": "T01"})
    assert exc.value.code == "human_operation"
    after = len(_events(root)) if FactoryPaths(root).control_db.exists() else 0
    assert after == before  # nothing was written


@pytest.mark.parametrize(
    ("op", "args", "code"),
    [
        ("delete_ledger", {}, "unknown_operation"),
        (None, {}, "unknown_operation"),
        (["task_show"], {}, "unknown_operation"),
        ("task_show", {"task_id": "T01", "path": "/etc"}, "invalid_arguments"),  # an extra field
        ("task_show", {"task_id": 1}, "invalid_arguments"),  # strict types
        ("task_show", {"task_id": "../T01"}, "invalid_arguments"),
        ("task_show", "T01", "invalid_arguments"),
        ("claim", {"task_id": "T01", "owner": "impl"}, "unknown_operation"),
        ("note", {"task_id": "T01", "text": "x" * 501}, "invalid_arguments"),
        ("note", {"task_id": "T01", "text": ""}, "invalid_arguments"),
        ("task_show", {"task_id": "Z99"}, "task_error"),
    ],
)
def test_a_request_outside_the_types_is_refused(root: Path, op: Any, args: Any, code: str) -> None:
    with pytest.raises(br.BrokerError) as exc:
        br.Broker(root).handle(op, args)
    assert exc.value.code == code


def test_the_operations_answer(root: Path) -> None:
    b = br.Broker(root, agent="codex")
    status = b.handle("task_status", {})
    assert (
        status["schema_version"] == "factory.broker/v1" and {"id": "T01", "status": "todo"} in status["tasks"]
    )
    show = b.handle("task_show", {"task_id": "T01"})
    assert show["allowed_paths"] == ["src/impl/**", "tests/test_t.py"]
    from mlops_factory.harness import parallel
    from mlops_factory.harness.tasks import load_task

    parallel.claim(root, load_task(root, "T01"), "impl-1")
    assert b.handle("scope_check", {"task_id": "T01"})["outside_claim"] == []
    b.handle("note", {"task_id": "T01", "text": "blocked on a\nquestion RAW-SMS-7f3a"})
    notes = [e for e in _events(root) if e["entity"] == "agent_note"]
    assert notes and notes[0]["actor"] == "agent:codex"
    assert "\n" not in notes[0]["detail"]["text"]


# ------------------------------------------------------------------ the MCP surface


def test_the_mcp_tools_are_the_operations(root: Path) -> None:
    server = build_server(root, agent="t")
    tools = asyncio.run(server.list_tools())
    assert {t.name for t in tools} == set(br.OPERATIONS)
    # one typed argument object per tool, its constraints published (G15 review)
    text = {t.name: json.dumps(t.input_schema) for t in tools}
    assert all(set((t.input_schema or {}).get("properties", {})) == {"arguments"} for t in tools)
    assert "^[A-Z][0-9]{2}$" in text["task_show"] and "500" in text["note"]
    assert '"additionalProperties": false' in text["task_show"]
    assert not any(w in t.name for t in tools for w in PERSON_WORDS)


def test_an_mcp_call_outside_the_types_is_an_error(root: Path) -> None:
    from mcp.server.mcpserver.exceptions import ToolError

    server = build_server(root, agent="t")
    for args in (
        {"arguments": {"task_id": "nope"}},
        {"arguments": {"task_id": "T01", "path": "/etc/passwd"}},
    ):
        with pytest.raises(ToolError):  # a bad value and an unknown field are refused, never dropped
            asyncio.run(server.call_tool("task_show", args))


def test_a_real_broker_process_serves_the_operations_on_stdio(root: Path) -> None:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR",)}
    env["FACTORY_PROJECT_ROOT"] = str(root)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mlops_factory.cli.main", "agents", "broker", "--agent", "t"],
        env=env,
    )

    async def session() -> tuple[set[str], dict[str, Any], bool]:
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            await s.initialize()
            tools = {t.name for t in (await s.list_tools()).tools}
            ok = await s.call_tool("task_show", {"arguments": {"task_id": "T01"}})
            bad = await s.call_tool("task_done", {"arguments": {"task_id": "T01"}})  # not offered at all
            return tools, json.loads(ok.content[0].text), bool(bad.is_error)

    tools, shown, refused = asyncio.run(asyncio.wait_for(session(), timeout=60))
    assert tools == set(br.OPERATIONS) and shown["id"] == "T01" and refused
