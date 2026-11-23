"""Real-Claude spend cap for the final acceptance (Q04, ADR-0059 user decision: 2 USD estimated in total).

The cap is held by the control ledger (W03), not by this module's arithmetic: a reservation in the scope
`report:claude` is admitted atomically only if used + reserved + estimate stays within the 2 USD limit, an
estimate above the cap is refused, and a settled charge is part of the same ledger. The CLI's
`--max-budget-usd` is a client-side estimate, not a billing limit, so the numbers here are estimates and
are labelled so. A run that reports no cost is settled as unknown, which blocks further paid reservations
until an operator records the real amount (W03).

Only the tool lives here: nothing in this module calls the Claude CLI; the main session does, between
`reserve` and `settle`. What is recorded is the label, the model/version string, the estimate and the run
reference, never a prompt or a transcript.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mlops_factory.control.budget import Budget, BudgetDenied, Reservation
from mlops_factory.control.ledger import Ledger

SPEND_SCOPE = "report:claude"
DIMENSION = "llm_usd_estimated"
MAX_TOTAL_USD = 2.0
ENTITY = "claude_spend"
SOURCE = "docs/dev/adr/0059-m5-plan.md (user decision 2026-11-19)"


class SpendRefused(BudgetDenied):
    """The reservation would exceed the cap (or names an invalid amount)."""


def install_cap(budget: Budget, cap_usd: float = MAX_TOTAL_USD) -> None:
    """Register the cap. A larger cap than the user's decision is refused, not clamped silently."""
    if not 0 < cap_usd <= MAX_TOTAL_USD:
        raise SpendRefused(f"the real-Claude cap is at most {MAX_TOTAL_USD} USD estimated (asked {cap_usd})")
    budget.set_limits(SPEND_SCOPE, {DIMENSION: cap_usd}, source=SOURCE)


@dataclass(frozen=True)
class Hold:
    reservation: Reservation
    label: str
    estimate_usd: float


def reserve(
    ledger: Ledger,
    budget: Budget,
    *,
    label: str,
    estimate_usd: float,
    key: str,
    actor: str,
    extra_scopes: tuple[str, ...] = (),
) -> Hold:
    """Hold `estimate_usd` before a real Claude run; raises `SpendRefused` if the cap would be exceeded."""
    if not estimate_usd > 0 or estimate_usd > MAX_TOTAL_USD:
        raise SpendRefused(f"estimate {estimate_usd} USD is outside (0, {MAX_TOTAL_USD}]")
    try:
        res = budget.reserve((SPEND_SCOPE, *extra_scopes), {DIMENSION: estimate_usd}, key=key, actor=actor)
    except BudgetDenied as exc:
        ledger.record(
            ENTITY, key, "refused", actor, label=label, estimate_usd=estimate_usd, reason=str(exc)[:200]
        )
        raise SpendRefused(str(exc)) from exc
    ledger.record(
        ENTITY, res.reservation_id, "reserved", actor, label=label, estimate_usd=estimate_usd, key=key
    )
    return Hold(res, label, estimate_usd)


def settle(
    ledger: Ledger,
    budget: Budget,
    hold: Hold,
    *,
    used_usd: float | None,
    model: str,
    run_ref: str,
    actor: str,
) -> bool:
    """Record the estimate the run used and what ran. `used_usd=None` records an unknown cost."""
    if used_usd is not None and used_usd < 0:
        raise ValueError("used estimate must be non-negative")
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
        )
    return first


def release(ledger: Ledger, budget: Budget, hold: Hold, *, reason: str, actor: str) -> str:
    """Give the hold back when the run never started."""
    state = budget.release(hold.reservation.reservation_id, actor=actor, reason=reason)
    ledger.record(ENTITY, hold.reservation.reservation_id, "released", actor, label=hold.label, reason=reason)
    return state


def summary(ledger: Ledger, budget: Budget) -> dict[str, Any]:
    """Facts for the report: the cap, estimates held or used, the runs recorded, unknown costs."""
    limits = budget.limits(SPEND_SCOPE)
    used, unknown = budget.usage(SPEND_SCOPE)
    runs = []
    for ev in ledger.events():
        if ev["entity"] == ENTITY and ev["kind"] == "settled":
            d = ev["detail"]
            runs.append(
                {k: d.get(k) for k in ("label", "model", "run_ref", "used_usd_estimated", "cost_known")}
            )
    total = used.get(DIMENSION, 0.0)
    cap = None if limits is None else limits.get(DIMENSION)
    return {
        "cap_usd_estimated": cap,
        "held_or_used_usd_estimated": total,
        "within_cap": cap is not None and total <= cap + 1e-12,
        "unknown_cost": sorted(unknown),
        "runs": runs,
        "note": "estimates reported by the Claude CLI client, not billed amounts",
    }
