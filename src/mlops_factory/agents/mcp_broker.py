"""The broker over MCP (G15): `factory agents broker` serves its operations as MCP tools on stdio.

One tool per broker operation, with the operation's input model as the tool's arguments, and nothing else: no
tool runs a command, reads a file or makes a person's decision. A refused request is an MCP tool error
carrying the broker's code (`unknown_operation`, `invalid_arguments`, `human_operation`, `claim_refused`,
...).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mlops_factory.agents.broker import OPERATIONS, Broker, BrokerError


def build_server(root: Path, *, agent: str = "unknown") -> Any:
    from mcp.server.mcpserver import MCPServer

    broker = Broker(root, agent=agent)
    server = MCPServer(
        name="mlops-factory-broker",
        instructions=(
            "Typed operations of the MLOps Factory controller. A person's operations (permits, resume, "
            "acceptance, task done, verify, releasing a claim) are not offered."
        ),
    )
    for name, (model, _method) in OPERATIONS.items():
        server.add_tool(_tool(broker, name), name=name, description=_describe(name, model))
    return server


def _tool(broker: Broker, name: str) -> Any:
    """One argument, `arguments`, typed by the operation's input model: its constraints are in the published
    schema, and an unknown field is refused, not dropped (G15 review)."""
    from mcp.server.mcpserver.exceptions import ToolError

    model = OPERATIONS[name][0]

    def call(arguments: Any) -> dict[str, Any]:
        try:
            return broker.handle(name, arguments.model_dump())
        except BrokerError as exc:
            raise ToolError(str(exc)) from exc

    call.__name__ = name
    call.__annotations__ = {"arguments": model, "return": dict[str, Any]}
    return call


def _describe(name: str, model: Any) -> str:
    fields = ", ".join(model.model_fields) or "no arguments"
    return f"{name} ({fields}). Part of factory.broker/v1."


def serve(root: Path, *, agent: str = "unknown") -> None:
    build_server(root, agent=agent).run("stdio")
