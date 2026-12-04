"""Real-Claude spend cap for the final acceptance (Q04, ADR-0059 user decision: 2 USD estimated in total).

The cap is held by the control ledger (W03), not by this module's arithmetic: a reservation in the scope
`report:claude` is admitted atomically only if used + reserved + estimate stays within the 2 USD limit, an
estimate above the cap is refused, and a settled charge is part of the same ledger. The CLI's
`--max-budget-usd` is a client-side estimate, not a billing limit, so the numbers here are estimates and
are labelled so. A run that reports no cost is settled as unknown, which blocks further paid reservations
until an operator records the real amount (W03).

Other agents (G09, ADR-0080): the same tool holds one cap per agent, in its own scope (`report:<agent>`), with
the person's decision as its source. A settled run may carry the call's usage record (tokens and where its
cost came from: the CLI's estimate, a versioned price table, or unknown); records written before G09 have none
and read as Claude runs.

Only the tool lives here: nothing in this module calls the Claude CLI; the main session does, between
`reserve` and `settle`. What is recorded is the label, the model/version string, the estimate and the run
reference, never a prompt or a transcript.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mlops_factory.agents.usage import UsageRecord
from mlops_factory.control.budget import Budget, BudgetDenied, Reservation
from mlops_factory.control.ledger import Ledger

SPEND_SCOPE = "report:claude"
DIMENSION = "llm_usd_estimated"
MAX_TOTAL_USD = 2.0
ENTITY = "claude_spend"
SOURCE = "docs/dev/adr/0059-m5-plan.md (user decision 2026-11-19)"
# the most a person allowed per agent for real runs, and where that decision is written
AGENT_CAPS: dict[str, tuple[float, str]] = {
    "claude": (MAX_TOTAL_USD, SOURCE),
    "codex": (1.0, "tasks/G09.yaml notes (the user's decision of 2026-12-05: real Codex runs, about 1 USD)"),
}


def spend_scope(agent: str = "claude") -> str:
    return SPEND_SCOPE if agent == "claude" else f"report:{agent}"


def _cap(agent: str) -> tuple[float, str]:
    if agent not in AGENT_CAPS:
        raise SpendRefused(f"no person's decision allows real {agent} runs (no cap recorded)")
    return AGENT_CAPS[agent]


class SpendRefused(BudgetDenied):
    """The reservation would exceed the cap (or names an invalid amount)."""


def install_cap(budget: Budget, cap_usd: float | None = None, *, agent: str = "claude") -> None:
    """Register the cap. A larger cap than the user's decision is refused, not clamped silently."""
    most, source = _cap(agent)
    cap_usd = most if cap_usd is None else cap_usd
    if not 0 < cap_usd <= most:
        raise SpendRefused(f"the real-{agent} cap is at most {most} USD estimated (asked {cap_usd})")
    budget.set_limits(spend_scope(agent), {DIMENSION: cap_usd}, source=source)


@dataclass(frozen=True)
class Hold:
    reservation: Reservation
    label: str
    estimate_usd: float
    agent: str = "claude"


def reserve(
    ledger: Ledger,
    budget: Budget,
    *,
    label: str,
    estimate_usd: float,
    key: str,
    actor: str,
    extra_scopes: tuple[str, ...] = (),
    agent: str = "claude",
) -> Hold:
    """Hold `estimate_usd` before a real agent run; raises `SpendRefused` if the cap would be exceeded."""
    most, _source = _cap(agent)
    if not estimate_usd > 0 or estimate_usd > most:
        raise SpendRefused(f"estimate {estimate_usd} USD is outside (0, {most}]")
    who = {} if agent == "claude" else {"agent": agent}
    try:
        res = budget.reserve(
            (spend_scope(agent), *extra_scopes), {DIMENSION: estimate_usd}, key=key, actor=actor
        )
    except BudgetDenied as exc:
        ledger.record(
            ENTITY,
            key,
            "refused",
            actor,
            label=label,
            estimate_usd=estimate_usd,
            reason=str(exc)[:200],
            **who,
        )
        raise SpendRefused(str(exc)) from exc
    ledger.record(
        ENTITY, res.reservation_id, "reserved", actor, label=label, estimate_usd=estimate_usd, key=key, **who
    )
    return Hold(res, label, estimate_usd, agent)


def settle(
    ledger: Ledger,
    budget: Budget,
    hold: Hold,
    *,
    used_usd: float | None,
    model: str,
    run_ref: str,
    actor: str,
    usage: UsageRecord | None = None,
) -> bool:
    """Record the estimate the run used and what ran. `used_usd=None` records an unknown cost. `usage` (G09):
    the call's tokens and the source of its cost, kept with the record."""
    if used_usd is not None and used_usd < 0:
        raise ValueError("used estimate must be non-negative")
    if usage is not None:
        # the usage record decides whether the cost is known (G09 review: a 0 with an unknown source was
        # charged as a known 0); a different figure next to it is a caller's mistake
        derived = usage.usd if usage.cost_known else None
        if used_usd is not None and used_usd != derived:
            raise ValueError(
                f"used_usd {used_usd} disagrees with the usage record ({usage.source} {usage.usd})"
            )
        used_usd = derived
    amount = hold.estimate_usd if used_usd is None else used_usd
    first = budget.settle(
        hold.reservation.reservation_id,
        {DIMENSION: amount},
        actor=actor,
        unknown=(DIMENSION,) if used_usd is None else (),
    )
    if first:
        ledger.record(
            ENTITY,
            hold.reservation.reservation_id,
            "settled",
            actor,
            label=hold.label,
            model=model,
            run_ref=run_ref,
            used_usd_estimated=used_usd,
            cost_known=used_usd is not None,
            **({} if hold.agent == "claude" else {"agent": hold.agent}),
            **({} if usage is None else {"usage": usage.model_dump(mode="json")}),
        )
    return first


def release(ledger: Ledger, budget: Budget, hold: Hold, *, reason: str, actor: str) -> str:
    """Give the hold back when the run never started."""
    state = budget.release(hold.reservation.reservation_id, actor=actor, reason=reason)
    ledger.record(ENTITY, hold.reservation.reservation_id, "released", actor, label=hold.label, reason=reason)
    return state


def summary(ledger: Ledger, budget: Budget, *, agent: str = "claude") -> dict[str, Any]:
    """Facts for the report: the cap, estimates held or used, the runs recorded, unknown costs. A record
    without an agent (written before G09) is a Claude run."""
    limits = budget.limits(spend_scope(agent))
    used, unknown = budget.usage(spend_scope(agent))
    runs = []
    for ev in ledger.events():
        if ev["entity"] == ENTITY and ev["kind"] == "settled":
            d = ev["detail"]
            if d.get("agent", "claude") != agent:
                continue
            row = {k: d.get(k) for k in ("label", "model", "run_ref", "used_usd_estimated", "cost_known")}
            if isinstance(d.get("usage"), dict):
                row["cost_source"] = d["usage"].get("source")
                row["price_table"] = d["usage"].get("price_table")
            runs.append(row)
    total = used.get(DIMENSION, 0.0)
    cap = None if limits is None else limits.get(DIMENSION)
    return {
        "cap_usd_estimated": cap,
        "held_or_used_usd_estimated": total,
        "within_cap": cap is not None and total <= cap + 1e-12,
        "unknown_cost": sorted(unknown),
        "runs": runs,
        "note": "estimates reported by the Claude CLI client, not billed amounts"
        if agent == "claude"
        else f"estimates reported by the {agent} CLI client or a price table, not billed amounts",
    }
