"""AgentProvider: one bounded call of a coding agent with a structured answer (design 19 §3 and design 20;
today `harness/claude_adapter.py`).

The prompt is the caller's; data the agent reads stays data (design 10). A failed call is a normal result
with an error class, not an exception (as today's `ClaudeResult`). `AgentRequest` carries the fields of
today's `ClaudeRequest` except `timeout_seconds`, which is the call's `timeout_s`.

Capabilities: a provider lists what it offers in `AgentCapabilities.features`. `structured_output` is
required. `cancel` (stop a running call by its id) and `replay` (return the recorded result of a call id
that ran before) are optional: today's adapter has neither - it makes its own call id, keeps no record of
calls, and offers no cancel by id (it stops a call only on its own timeout or when `on_start` raises). A
provider without them raises `Unsupported` from `cancel`, and its caller must keep the call's record in the
StateStore before calling and never re-send a call id.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import JsonValue

from mlops_factory.contracts.base import FactoryModel, NonNegFloat, PosInt
from mlops_factory.ports.common import IdempotencyKey

AgentErrorClass = Literal[
    "cli_missing",
    "cli_incompatible",
    "timeout",
    "cli_error",
    "invalid_json",
    "schema_violation",
    "refused_request",
]
AgentFeature = Literal["structured_output", "cancel", "replay"]


class AgentCapabilities(FactoryModel):
    name: str
    version: str
    features: frozenset[AgentFeature]


class AgentRequest(FactoryModel):
    prompt: str
    output_schema: dict[str, JsonValue]
    allowed_tools: tuple[str, ...] = ()
    permission_mode: str = "dontAsk"
    max_budget_usd: NonNegFloat = 0.25
    max_turns: PosInt | None = None
    model: str | None = None
    settings_path: Path | None = None
    cwd: Path | None = None
    append_system_prompt: str | None = None


class AgentResult(FactoryModel):
    """`structured` is set only when `ok` (it was valid JSON matching the request's schema)."""

    call_id: IdempotencyKey
    ok: bool
    structured: dict[str, JsonValue] | None = None
    cost_usd: NonNegFloat | None = None
    cost_unknown: bool = False
    error_class: AgentErrorClass | None = None


@runtime_checkable
class AgentProvider(Protocol):
    """Promises:

    - `timeout`: `run` returns within `timeout_s` plus a margin: a call that has not answered by then is
      stopped (with everything it started) and returned as `ok=False`, `error_class="timeout"`,
      `cost_unknown=True` (as today). `probe` raises `PortTimeout`.
    - `duplicate`: with `replay`, `run` with a `call_id` that ran before returns its recorded result and
      makes no second call (a call costs money), also after a restart; the same `call_id` with another
      request raises `IdempotencyConflict`. Without `replay` (today) the promise is the caller's (see the
      module docstring).
    - `lost_response`: with `replay`, run again with the same `call_id`. Without it, read the caller's
      record.
    - `cancel`: with `cancel`, `cancel(call_id)` stops a running call (True if one was running) and is
      idempotent; the cancelled `run` raises `Cancelled`, and so does every later `run` with that
      `call_id`. Without it, `cancel` raises `Unsupported`.
    - `corrupt`: an answer that is not JSON or does not match `output_schema` is returned as `ok=False`
      with `invalid_json` or `schema_violation` and without `structured`; it is never passed on.

    `probe` raises `NotFound` when the agent's command is missing (`cli_missing`) and `Unsupported` when it
    is incompatible (`cli_incompatible`: its version or help fails). A request the provider refuses to
    build (`refused_request`) is a result, not an exception.
    """

    def probe(self, *, timeout_s: float) -> AgentCapabilities: ...

    def run(self, request: AgentRequest, *, call_id: IdempotencyKey, timeout_s: float) -> AgentResult: ...

    def cancel(self, call_id: IdempotencyKey, *, timeout_s: float) -> bool: ...
