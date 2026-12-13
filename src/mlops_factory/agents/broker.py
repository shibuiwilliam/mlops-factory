"""The broker: typed operations an agent may ask the controller for, instead of writing the ledger (G15).

An agent of any kind (Claude Code, Codex, OpenCode) reaches the factory's state through these operations, over
MCP (`agents/mcp_broker.py`, `factory agents broker`), not by opening `.factory/control.sqlite` or editing
`tasks/`. Each operation has an input model that refuses unknown fields and wrong types; anything else is an
`unknown_operation`.

A person's operations are never offered and are refused by name (`HUMAN_OPERATIONS`): issuing or revoking a
permit, registering an actor, releasing the kill switch, resuming or abandoning a loop, acceptance, verifying
and completing a task, releasing a claim. They need a person's operator token at the CLI (G05) or the
orchestrator's own session.

THE BROKER IS NOT A BOUNDARY: a process of the same OS user can still open the ledger file. Inside the OS
boundary (G10) it cannot, and the broker is the only way left.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

TaskIdStr = Annotated[str, StringConstraints(pattern=r"^[A-Z][0-9]{2}$")]
OwnerStr = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]{1,64}$")]
SCHEMA = "factory.broker/v1"
HUMAN_OPERATIONS = frozenset(
    {
        "permit_issue",
        "permit_revoke",
        "actor_add",
        "resume",
        "stop_release",
        "human_resume",
        "abandon",
        "acceptance",
        "task_done",
        "verify",
        "release_claim",
        "rebaseline",
        "discover_decide",
    }
)


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Empty(_Input):
    pass


class TaskRef(_Input):
    task_id: TaskIdStr


class Claim(_Input):
    task_id: TaskIdStr
    owner: OwnerStr


class Note(_Input):
    task_id: TaskIdStr
    text: Annotated[str, Field(min_length=1, max_length=500)]


class BrokerError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class Broker:
    """The operations, bound to one project root."""

    def __init__(self, root: Path, *, agent: str = "unknown") -> None:
        self.root = root
        self.agent = agent

    # ------------------------------------------------------------------ operations

    def task_status(self, _args: Empty) -> dict[str, Any]:
        from mlops_factory.harness.tasks import all_tasks

        return {
            "tasks": [
                {"id": t.id, "status": t.status}
                for t in sorted(all_tasks(self.root).values(), key=lambda t: t.id)
            ]
        }

    def task_show(self, args: TaskRef) -> dict[str, Any]:
        from mlops_factory.harness.tasks import load_task

        t = load_task(self.root, args.task_id)
        return {
            "id": t.id,
            "title": t.title,
            "status": t.status,
            "depends_on": list(t.depends_on),
            "allowed_paths": list(t.allowed_paths),
            "scenarios": [s.id for s in t.acceptance_scenarios],
        }

    def claim(self, args: Claim) -> dict[str, Any]:  # not offered: a claim made here is bound to no agent
        from mlops_factory.harness.parallel import ClaimError, claim
        from mlops_factory.harness.tasks import load_task

        try:
            record = claim(self.root, load_task(self.root, args.task_id), args.owner)
        except ClaimError as exc:
            raise BrokerError("claim_refused", str(exc)) from exc
        return {"task_id": args.task_id, "paths": list(record["paths"])}

    def scope_check(self, args: TaskRef) -> dict[str, Any]:
        from mlops_factory.harness.parallel import scope_violations

        return {"task_id": args.task_id, "outside_claim": scope_violations(self.root, args.task_id)}

    def note(self, args: Note) -> dict[str, Any]:
        from mlops_factory.control.ledger import Ledger
        from mlops_factory.loops.prompt import plain
        from mlops_factory.paths import FactoryPaths

        text = plain(args.text, 500)
        with Ledger(FactoryPaths(self.root).control_db) as led:
            led.record("agent_note", args.task_id, "noted", f"agent:{self.agent}", text=text)
        return {"task_id": args.task_id, "recorded": True}

    # ------------------------------------------------------------------ dispatch

    def handle(self, operation: Any, arguments: Any) -> dict[str, Any]:
        """One request: a typed answer, or a `BrokerError` with a code (never a partial write)."""
        if not isinstance(operation, str):
            raise BrokerError("unknown_operation", "the operation must be a name")
        if operation in HUMAN_OPERATIONS:
            raise BrokerError(
                "human_operation", f"{operation} is a person's operation: it is not offered to agents"
            )
        entry = OPERATIONS.get(operation)
        if entry is None:
            raise BrokerError("unknown_operation", f"{operation[:40]!r} is not an operation of the broker")
        model, method = entry
        try:
            args = model.model_validate(arguments if arguments is not None else {})
        except ValidationError as exc:
            raise BrokerError(
                "invalid_arguments", f"{operation}: {exc.error_count()} invalid field(s)"
            ) from exc
        from mlops_factory.harness.tasks import TaskError

        try:
            out: dict[str, Any] = getattr(self, method)(args)
        except TaskError as exc:
            raise BrokerError("task_error", str(exc)[:300]) from exc
        return {"schema_version": SCHEMA, "operation": operation, **out}


OPERATIONS: dict[str, tuple[type[_Input], str]] = {
    "task_status": (Empty, "task_status"),
    "task_show": (TaskRef, "task_show"),
    "scope_check": (TaskRef, "scope_check"),
    "note": (Note, "note"),
}
