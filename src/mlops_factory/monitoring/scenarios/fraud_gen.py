"""`fraud-gen/1.1.0`: a scenario version of the fraud generator with a changed terminal-compromise
pattern (O03). It is a new version for drift scenarios only: `data/fraud_generator.py`
(`fraud-gen/1.0.0`), its data and its pins are not changed, and no asset is materialized from it.

Built on the 1.0.0 world (customers, terminals, legitimate spending and the 1.0.0 scenarios, generated
by `fraud_generator.generate`; account takeovers scaled by `takeover_factor`), version 1.1.0 changes
the share of terminal compromise among the frauds from `pattern_start_day` on:

- terminals are compromised on a fixed schedule (`compromises_per_day` new ones each day), each for
  `compromise_days`; an existing transaction there is fraudulent with probability `fraud_probability`;
- fraudsters use the compromised terminal themselves ("skimming" cash-outs): `skims_per_day` extra
  fraudulent transactions per compromised terminal and day, with the cards of customers who used that
  terminal before, for small amounts (`skim_amount`; an amount rule ranks them last);
- the label process of 1.0.0 is applied again to every transaction: the true label disclosed
  `label_delay_days` later, a share never arrives, a share is first wrong and corrected 14 days after
  the transaction (`label_events`, versioned).

Deterministic for the same parameters. Synthetic rules, not real financial fraud (`simulated`).
"""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.data import fraud_generator as base

GENERATOR_VERSION = "fraud-gen/1.1.0"
BASE_VERSION = base.GENERATOR_VERSION


@dataclass(frozen=True)
class PatternParams:
    pattern_start_day: int
    compromises_per_day: int = 1
    """Terminals newly compromised each day from `pattern_start_day` (a fixed schedule, so the
    pattern's intensity does not depend on random draws; distinct terminals while any are left)."""
    compromise_days: int = 7
    fraud_probability: float = 0.0
    """Share of the existing transactions at a compromised terminal that become fraudulent."""
    skims_per_day: int = 4
    skim_amount: tuple[float, float] | None = (0.5, 3.0)
    """Amounts of the skimming cash-outs (small test withdrawals); None = the customer's usual amounts."""
    takeover_factor: float = 0.0
    """Account takeovers of the 1.0.0 world are scaled by this factor (the fraud mix moves to terminals)."""
    seed: int = 20261116

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def base_source_digest() -> str:
    """Digest of the 1.0.0 generator source the 1.1.0 world is built on (a changed base is visible)."""
    return "sha256:" + hashlib.sha256(inspect.getsource(base).encode()).hexdigest()


def _label_events(
    tx: pd.DataFrame, p: base.FraudParams, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 1.0.0 label process on the (changed) transactions."""
    out = tx.copy()
    delay = pd.to_timedelta(p.label_delay_days, unit="D")
    never = rng.random(len(out)) < p.never_arrives_rate
    out["label_never_arrives"] = never
    out["label_available_at"] = out["tx_time"] + delay
    out.loc[never, "label_available_at"] = pd.NaT
    corrected = (~never) & (rng.random(len(out)) < p.correction_rate)
    events: list[tuple[str, int, Any, int, str | None]] = []
    for i in np.flatnonzero(~never):
        tid, truth = str(out.at[i, "transaction_id"]), int(out.at[i, "is_fraud"])
        avail = out.at[i, "label_available_at"]
        if corrected[i]:
            events.append((tid, 1 - truth, avail, 1, None))
            events.append((tid, truth, out.at[i, "tx_time"] + pd.to_timedelta(14, unit="D"), 2, f"{tid}/v1"))
        else:
            events.append((tid, truth, avail, 1, None))
    labels = pd.DataFrame(events, columns=["transaction_id", "label", "observed_at", "version", "corrects"])
    return out, labels


def generate(world: base.FraudParams, pattern: PatternParams) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(transactions, label_events) of fraud-gen/1.1.0 (same columns as 1.0.0)."""
    tx, _ = base.generate(replace(world, takeovers_per_day=world.takeovers_per_day * pattern.takeover_factor))
    rng = np.random.default_rng(pattern.seed)
    start = datetime.fromisoformat(world.start.replace("Z", "+00:00")).astimezone(UTC)
    day = ((tx["tx_time"] - pd.Timestamp(start)) / pd.Timedelta(days=1)).astype(int).to_numpy()
    tx = tx.copy()
    extra: list[dict[str, Any]] = []
    terminals = sorted(tx["terminal_id"].unique())
    per_customer = tx.groupby("customer_id")["amount"].median()
    order = [terminals[int(i)] for i in rng.permutation(len(terminals))]
    k = 0
    for d in range(pattern.pattern_start_day, world.n_days):
        for _ in range(pattern.compromises_per_day):
            term = order[k % len(order)]
            k += 1
            span = (tx["terminal_id"] == term).to_numpy() & (day >= d) & (day < d + pattern.compromise_days)
            flip = span & (tx["is_fraud"].to_numpy() == 0) & (rng.random(len(tx)) < pattern.fraud_probability)
            tx.loc[flip, ["is_fraud", "fraud_scenario"]] = [1, "terminal_compromise"]
            users = sorted(tx.loc[(tx["terminal_id"] == term).to_numpy() & (day < d), "customer_id"].unique())
            if not users:
                continue
            for dd in range(d, min(d + pattern.compromise_days, world.n_days)):
                for _ in range(pattern.skims_per_day):
                    cust = users[int(rng.integers(0, len(users)))]
                    when = start + timedelta(days=dd, seconds=float(rng.uniform(0, 86399)))
                    if pattern.skim_amount is None:
                        amount = max(0.01, float(per_customer[cust]) * float(rng.uniform(0.5, 1.5)))
                    else:
                        amount = float(rng.uniform(*pattern.skim_amount))
                    extra.append(
                        {
                            "tx_time": pd.Timestamp(when).round("ms"),
                            "customer_id": cust,
                            "terminal_id": term,
                            "amount": round(amount, 2),
                            "is_fraud": 1,
                            "fraud_scenario": "terminal_skimming",
                        }
                    )
    cols = ["tx_time", "customer_id", "terminal_id", "amount", "is_fraud", "fraud_scenario"]
    merged = pd.concat([tx[cols], pd.DataFrame(extra, columns=cols)], ignore_index=True)
    merged["tx_time"] = pd.to_datetime(merged["tx_time"], utc=True)
    merged = merged.sort_values(["tx_time", "customer_id", "terminal_id"], kind="mergesort").reset_index(
        drop=True
    )
    merged.insert(0, "transaction_id", [f"tx11{i:07d}" for i in range(len(merged))])
    return _label_events(merged, world, rng)


def world_params(fixture: base.FraudParams, **changes: Any) -> base.FraudParams:
    return replace(fixture, **changes)
