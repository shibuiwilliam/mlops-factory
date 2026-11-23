"""`fraud-transactions-v1`: this project's own synthetic card-transaction generator (D01).

Frozen as `fraud-gen/1.0.0` before any fraud model work (U02). Changing the
behaviour requires a new version and new data; results must never be tuned by
editing the generator (docs/dev/adr/0010-data-assets-and-fraud-generator.md).

Design (own implementation with numpy only; the idea of customers, terminals and
injected scenarios follows the Fraud Detection Handbook simulation chapter, whose
code (GPL v3) and text (CC BY-SA 4.0) are *not* copied):
- customers and terminals on a 100x100 grid; a customer uses terminals within a radius;
- legitimate spending: per-customer mean/std amounts, Poisson transactions per day,
  daytime-weighted timestamps, and occasional *legitimate* large purchases (so a
  pure amount rule has false positives);
- three fraud scenarios, recorded in `fraud_scenario` (generator state, forbidden
  as a model input):
  * terminal_compromise: a terminal is compromised for 14 days; each transaction
    there is fraudulent with probability 0.5; amounts are unchanged;
  * account_takeover: a customer is compromised for 14 days; a third of their
    transactions are fraudulent with amounts multiplied by 2-5;
  * card_testing: bursts of 3-6 tiny transactions within an hour at distant terminals;
- labels: the true label is disclosed 7 days after the transaction
  (`label_available_at`); a fraction never arrives (`label_never_arrives`, never
  to be read as negative); a fraction is first disclosed wrongly and corrected
  14 days after the transaction (`label_events`, versioned).
Synthetic rules are not real financial fraud; results must not be reported as such.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

GENERATOR_VERSION = "fraud-gen/1.0.0"


@dataclass(frozen=True)
class FraudParams:
    n_customers: int
    n_terminals: int
    n_days: int
    max_transactions: int
    seed: int = 20261114
    start: str = "2026-01-01T00:00:00Z"
    radius: float = 35.0
    tx_per_day_low: float = 1.0
    tx_per_day_high: float = 7.0
    legit_large_rate: float = 0.004
    terminal_compromises_per_day: float = 0.05
    terminal_fraud_probability: float = 0.3
    takeovers_per_day: float = 0.15
    card_tests_per_day: float = 0.15
    label_delay_days: int = 7
    never_arrives_rate: float = 0.02
    correction_rate: float = 0.01

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


PROFILES: dict[str, FraudParams] = {
    "lite": FraudParams(n_customers=100, n_terminals=20, n_days=60, max_transactions=30_000),
    # 5x the population: fewer transactions per customer to stay under the cap, and
    # fraud events scaled with the population so the fraud rate stays comparable
    "standard": FraudParams(
        n_customers=500,
        n_terminals=100,
        n_days=180,
        max_transactions=200_000,
        tx_per_day_low=0.5,
        tx_per_day_high=3.0,
        terminal_compromises_per_day=0.25,
        takeovers_per_day=0.75,
        card_tests_per_day=0.75,
    ),
    "extended": FraudParams(
        n_customers=500,
        n_terminals=100,
        n_days=180,
        max_transactions=200_000,
        tx_per_day_low=0.5,
        tx_per_day_high=3.0,
        terminal_compromises_per_day=0.25,
        takeovers_per_day=0.75,
        card_tests_per_day=0.75,
    ),
}


class GeneratorError(ValueError):
    pass


def generate(p: FraudParams) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (transactions, label_events). Deterministic for the same parameters."""
    rng = np.random.default_rng(p.seed)
    start = datetime.fromisoformat(p.start.replace("Z", "+00:00")).astimezone(UTC)
    cust_xy = rng.uniform(0, 100, size=(p.n_customers, 2))
    term_xy = rng.uniform(0, 100, size=(p.n_terminals, 2))
    mean_amt = rng.uniform(5, 100, p.n_customers)
    std_amt = mean_amt / 2
    rate = rng.uniform(p.tx_per_day_low, p.tx_per_day_high, p.n_customers)
    dist = np.linalg.norm(cust_xy[:, None, :] - term_xy[None, :, :], axis=2)
    usable = [np.flatnonzero(dist[c] <= p.radius) for c in range(p.n_customers)]
    usable = [u if len(u) else np.argsort(dist[c])[:3] for c, u in enumerate(usable)]

    rows: list[tuple[int, float, int, int, float]] = []  # day, second, customer, terminal, amount
    for day in range(p.n_days):
        counts = rng.poisson(rate)
        for c in np.flatnonzero(counts):
            secs = np.clip(rng.normal(43200, 18000, counts[c]), 0, 86399)
            terms = rng.choice(usable[c], size=counts[c])
            amts = np.maximum(0.01, rng.normal(mean_amt[c], std_amt[c], counts[c]))
            large = rng.random(counts[c]) < p.legit_large_rate
            amts = np.where(large, amts * rng.uniform(4, 8, counts[c]), amts)
            rows.extend(
                (day, float(s), int(c), int(t), float(a)) for s, t, a in zip(secs, terms, amts, strict=True)
            )
    if len(rows) > p.max_transactions:
        raise GeneratorError(f"{len(rows)} transactions exceed the profile cap {p.max_transactions}")
    tx = pd.DataFrame(rows, columns=["day", "second", "customer", "terminal", "amount"])
    tx["is_fraud"] = 0
    tx["fraud_scenario"] = "none"

    # scenario 1: compromised terminals
    for day in range(p.n_days):
        for _ in range(rng.poisson(p.terminal_compromises_per_day)):
            t = int(rng.integers(0, p.n_terminals))
            window = (
                (tx["terminal"] == t) & (tx["day"] >= day) & (tx["day"] < day + 14) & (tx["is_fraud"] == 0)
            )
            hit = window & (rng.random(len(tx)) < p.terminal_fraud_probability)
            tx.loc[hit, ["is_fraud", "fraud_scenario"]] = [1, "terminal_compromise"]
    # scenario 2: account takeover with inflated amounts
    for day in range(p.n_days):
        for _ in range(rng.poisson(p.takeovers_per_day)):
            cid = int(rng.integers(0, p.n_customers))
            window = (
                (tx["customer"] == cid) & (tx["day"] >= day) & (tx["day"] < day + 14) & (tx["is_fraud"] == 0)
            )
            hit = window & (rng.random(len(tx)) < 1 / 3)
            tx.loc[hit, "amount"] = tx.loc[hit, "amount"] * rng.uniform(2, 5, int(hit.sum()))
            tx.loc[hit, ["is_fraud", "fraud_scenario"]] = [1, "account_takeover"]
    # scenario 3: card testing bursts (new rows)
    bursts = []
    for day in range(p.n_days):
        for _ in range(rng.poisson(p.card_tests_per_day)):
            cid = int(rng.integers(0, p.n_customers))
            far = np.argsort(-dist[cid])[: max(3, p.n_terminals // 4)]
            t0 = float(rng.uniform(0, 86400 - 3600))
            for _ in range(int(rng.integers(3, 7))):
                bursts.append(
                    (
                        day,
                        t0 + float(rng.uniform(0, 3600)),
                        cid,
                        int(rng.choice(far)),
                        float(rng.uniform(0.5, 2.0)),
                        1,
                        "card_testing",
                    )
                )
    if bursts:
        tx = pd.concat([tx, pd.DataFrame(bursts, columns=list(tx.columns))], ignore_index=True)
    if len(tx) > p.max_transactions:
        raise GeneratorError(f"{len(tx)} transactions exceed the profile cap {p.max_transactions}")

    tx = tx.sort_values(["day", "second", "customer", "terminal"], kind="mergesort").reset_index(drop=True)
    times = [
        start + timedelta(days=int(d), seconds=float(s)) for d, s in zip(tx["day"], tx["second"], strict=True)
    ]
    out = pd.DataFrame(
        {
            "transaction_id": [f"tx{i:07d}" for i in range(len(tx))],
            "tx_time": pd.to_datetime(times, utc=True).round("ms"),
            "customer_id": [f"c{c:04d}" for c in tx["customer"]],
            "terminal_id": [f"t{t:04d}" for t in tx["terminal"]],
            "amount": tx["amount"].round(2).to_numpy(),
            "is_fraud": tx["is_fraud"].astype(int).to_numpy(),
            "fraud_scenario": tx["fraud_scenario"].to_numpy(),
        }
    )
    delay = pd.to_timedelta(p.label_delay_days, unit="D")
    never = rng.random(len(out)) < p.never_arrives_rate
    out["label_never_arrives"] = never
    out["label_available_at"] = out["tx_time"] + delay
    out.loc[never, "label_available_at"] = pd.NaT

    events: list[tuple[str, int, Any, int, str | None]] = []
    corrected = (~never) & (rng.random(len(out)) < p.correction_rate)
    for i in np.flatnonzero(~never):
        tid, truth, avail = (
            out.at[i, "transaction_id"],
            int(out.at[i, "is_fraud"]),
            out.at[i, "label_available_at"],
        )
        if corrected[i]:
            events.append((tid, 1 - truth, avail, 1, None))
            events.append((tid, truth, out.at[i, "tx_time"] + pd.to_timedelta(14, unit="D"), 2, f"{tid}/v1"))
        else:
            events.append((tid, truth, avail, 1, None))
    labels = pd.DataFrame(events, columns=["transaction_id", "label", "observed_at", "version", "corrects"])
    return out, labels


def summary(tx: pd.DataFrame, labels: pd.DataFrame) -> dict[str, Any]:
    return {
        "generator": GENERATOR_VERSION,
        "transactions": len(tx),
        "customers": int(tx["customer_id"].nunique()),
        "terminals": int(tx["terminal_id"].nunique()),
        "days": int((tx["tx_time"].max() - tx["tx_time"].min()).days) + 1,
        "fraud_rate": round(float(tx["is_fraud"].mean()), 5),
        "scenarios": {k: int(v) for k, v in tx["fraud_scenario"].value_counts().items()},
        "labels_never_arrive": int(tx["label_never_arrives"].sum()),
        "label_corrections": int((labels["version"] > 1).sum()),
    }
