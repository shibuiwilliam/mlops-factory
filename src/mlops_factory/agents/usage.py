"""Usage and cost of agent calls, and their budget (G09, ADR-0080, design 20 §3.4).

`UsageRecord` is what one call used: tokens as the agent reported them, a cost in USD, and where the cost came
from (`source`):

- `cli_estimate`: the agent's CLI reported a cost (Claude Code's `total_cost_usd`: a client-side estimate);
- `price_table`: computed from the reported tokens and a price table a person keeps (versioned; the record
  names the table's version and digest). Nothing here knows a price: without a table there is no such cost;
- `unknown`: neither. The budget then settles the call as unknown, and the ledger refuses every later paid
  reservation in that scope until an operator records the real amount (W03, unchanged).

Budgets: each agent has its scope (`agent:<name>`; Claude Code keeps its existing `session:claude`), plus the
total over all agents (`agents:total`) when a person has defined it. A scope without a limit refuses a paid
reservation (information missing), so a new agent costs nothing until a person sets its limit
(`control/budget.py: install_agent_budgets`). Limits are a person's decision (CLAUDE.md §2).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field

from mlops_factory.agents.adapter import AgentRunResult, CostSource
from mlops_factory.canonical import digest_bytes
from mlops_factory.contracts.base import FactoryModel, NonNegFloat

USAGE_SCHEMA = "factory.agent_usage/v1"
PRICES_SCHEMA = "factory.agent_prices/v1"
# Where a person keeps the price table (absent: no price-table cost exists). Not part of this change.
PRICE_TABLE = "contracts/policy/agent_prices.yaml"
USD = "llm_usd_estimated"
TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "output_tokens",
    "reasoning_tokens",
)


class ModelPrice(FactoryModel):
    """USD per million tokens. A kind the table leaves out (None) makes a call that used it unpriced."""

    input_per_mtok: NonNegFloat
    output_per_mtok: NonNegFloat
    cached_input_per_mtok: NonNegFloat | None = None
    cache_write_per_mtok: NonNegFloat | None = None
    reasoning_per_mtok: NonNegFloat | None = None


class PriceTable(FactoryModel):
    schema_version: Literal["factory.agent_prices/v1"]
    version: int = Field(ge=1)
    currency: Literal["USD"] = "USD"
    source: str = Field(min_length=1)  # who set it, when, from which provider page
    models: dict[str, ModelPrice]  # key: "<agent>/<model>"


class UsageRecord(FactoryModel):
    schema_version: Literal["factory.agent_usage/v1"] = USAGE_SCHEMA
    agent: str
    agent_version: str
    model: str | None = None
    call_id: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_write_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    usd: NonNegFloat | None = None
    source: CostSource = "unknown"
    price_table: str | None = None  # "<path> v<version> <digest>" when source == price_table

    @property
    def cost_known(self) -> bool:
        return self.usd is not None and self.source != "unknown"


class PriceTableError(ValueError):
    pass


def load_price_table(root: Path, rel: str = PRICE_TABLE) -> tuple[PriceTable, str] | None:
    """(table, reference) or None when the person has not written one. A malformed table is an error, never
    silently ignored."""
    path = root / rel
    if not path.is_file():
        return None
    raw = path.read_bytes()
    try:
        table = PriceTable.model_validate(yaml.safe_load(raw))
    except Exception as exc:
        raise PriceTableError(f"{rel}: not a valid price table ({type(exc).__name__})") from exc
    return table, f"{rel} v{table.version} {digest_bytes(raw)}"


def _priced(tokens: dict[str, int], price: ModelPrice) -> float | None:
    rates: dict[str, float | None] = {
        "input_tokens": price.input_per_mtok,
        "cached_input_tokens": price.cached_input_per_mtok,
        "cache_write_tokens": price.cache_write_per_mtok,
        "output_tokens": price.output_per_mtok,
        "reasoning_tokens": price.reasoning_per_mtok,
    }
    total = 0.0
    for name, count in tokens.items():
        if not count:
            continue
        rate = rates.get(name)
        if rate is None:
            return None  # a kind of token the table does not price: the cost is unknown, not lower
        total += count * rate / 1_000_000
    return total


def usage_of(
    result: AgentRunResult,
    *,
    model: str | None = None,
    prices: tuple[PriceTable, str] | None = None,
) -> UsageRecord:
    """The usage record of one call. A CLI estimate wins; else the price table, if it prices the model and
    every kind of token used; else unknown."""
    raw = dict(result.usage or {})
    tokens = {k: int(v) for k, v in raw.items() if k in TOKEN_FIELDS}
    # anything the record has no field for (web searches, a kind the agent added later) has a price nobody
    # knows: the cost is unknown, never the cost without it (G09 review)
    unpriced = sorted(k for k, v in raw.items() if k not in TOKEN_FIELDS and v)
    base: dict[str, Any] = {
        "agent": result.agent,
        "agent_version": result.version,
        "model": model,
        "call_id": result.call_id,
        **tokens,
    }
    if not result.cost_unknown and result.cost_usd is not None and result.cost_source == "cli_estimate":
        return UsageRecord(**base, usd=result.cost_usd, source="cli_estimate")
    complete = "input_tokens" in tokens and "output_tokens" in tokens and not unpriced
    if prices is not None and model is not None and complete:
        table, ref = prices
        price = table.models.get(f"{result.agent}/{model}")
        usd = None if price is None else _priced(tokens, price)
        if usd is not None:
            # rounded up to a millionth of a dollar: a small cost is never recorded as free
            return UsageRecord(**base, usd=math.ceil(usd * 1e6) / 1e6, source="price_table", price_table=ref)
    return UsageRecord(**base, usd=None, source="unknown")


def budget_scopes(budget: Any, agent: str) -> tuple[str, ...]:
    """The scopes a paid call of `agent` reserves in: its own, and the all-agents total when it is defined."""
    from mlops_factory.control.budget import AGENTS_TOTAL_SCOPE, CLAUDE_SCOPE, agent_scope

    scope = agent_scope(agent)
    # every other agent always counts against the all-agents total: a total nobody set refuses the call
    # (information missing). Claude Code's dev loop keeps its session scope, plus the total once it is set.
    if scope != CLAUDE_SCOPE or budget.limits(AGENTS_TOTAL_SCOPE) is not None:
        return (scope, AGENTS_TOTAL_SCOPE)
    return (scope,)


def settle_call(
    ledger: Any, budget: Any, reservation_id: str, record: UsageRecord, *, hold_usd: float, actor: str
) -> bool:
    """Settle one call's reservation from its usage record and keep the record in the ledger. An unknown cost
    is charged at the full hold and marked unknown (W03: later paid work in the scope is refused)."""
    known = record.cost_known
    held = _reserved_usd(budget, reservation_id)
    # an unknown cost is charged at least the whole hold that was reserved for it
    amount = record.usd if known and record.usd is not None else max(hold_usd, held)
    first: bool = budget.settle(reservation_id, {USD: amount}, actor=actor, unknown=() if known else (USD,))
    if first:
        ledger.record("agent_usage", reservation_id, "settled", actor, **record.model_dump(mode="json"))
    return first


def _reserved_usd(budget: Any, reservation_id: str) -> float:
    import json

    row = budget.conn.execute(
        "SELECT amounts_json FROM reservations WHERE reservation_id=?", (reservation_id,)
    ).fetchone()
    return float(json.loads(row["amounts_json"]).get(USD, 0.0)) if row is not None else 0.0
