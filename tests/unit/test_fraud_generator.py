"""D01: the frozen fraud generator is deterministic and keeps its documented properties."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from mlops_factory.canonical import digest_bytes
from mlops_factory.data import fraud_generator as fg
from mlops_factory.data.materialize import _csv_bytes

SMALL = fg.FraudParams(
    n_customers=30,
    n_terminals=8,
    n_days=20,
    max_transactions=10_000,
    terminal_compromises_per_day=0.2,
    takeovers_per_day=0.3,
    card_tests_per_day=0.3,
)


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return fg.generate(SMALL)


def test_same_seed_same_bytes_and_seed_matters() -> None:
    a, la = fg.generate(SMALL)
    b, lb = fg.generate(SMALL)
    assert digest_bytes(_csv_bytes(a)) == digest_bytes(_csv_bytes(b))
    assert digest_bytes(_csv_bytes(la)) == digest_bytes(_csv_bytes(lb))
    c, _ = fg.generate(replace(SMALL, seed=1))
    assert digest_bytes(_csv_bytes(c)) != digest_bytes(_csv_bytes(a))


def test_version_is_frozen() -> None:
    assert fg.GENERATOR_VERSION == "fraud-gen/1.0.0"


def test_scenarios_and_truth_are_consistent(data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tx, _ = data
    assert set(tx["fraud_scenario"]) <= {"none", "terminal_compromise", "account_takeover", "card_testing"}
    assert ((tx["fraud_scenario"] == "none") == (tx["is_fraud"] == 0)).all()
    assert tx["tx_time"].is_monotonic_increasing and tx["transaction_id"].is_unique


def test_amount_rule_alone_cannot_separate_classes(data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tx, _ = data
    q = tx["amount"].quantile(0.99)
    big = tx["amount"] > q
    assert (big & (tx["is_fraud"] == 0)).any()  # legitimate large purchases exist
    assert ((tx["fraud_scenario"] == "card_testing") & (tx["amount"] < 2.01)).any()  # tiny frauds exist


def test_label_arrival_never_negative_and_corrections(data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tx, labels = data
    arrived = ~tx["label_never_arrives"]
    assert (
        (tx.loc[arrived, "label_available_at"] - tx.loc[arrived, "tx_time"]) == pd.Timedelta(days=7)
    ).all()
    assert tx.loc[~arrived, "label_available_at"].isna().all()
    assert not set(tx.loc[~arrived, "transaction_id"]) & set(labels["transaction_id"])  # nothing disclosed
    v2 = labels[labels["version"] == 2]
    v1 = labels[labels["version"] == 1].set_index("transaction_id")
    for _, row in v2.iterrows():
        first = v1.loc[row["transaction_id"]]
        assert row["corrects"] == f"{row['transaction_id']}/v1"
        assert row["observed_at"] > first["observed_at"] and row["label"] != first["label"]


@pytest.mark.parametrize("profile", ["lite", "standard"])
def test_profile_caps_and_rates(profile: str) -> None:
    p = fg.PROFILES[profile]
    tx, labels = fg.generate(p)
    s = fg.summary(tx, labels)
    assert s["transactions"] <= p.max_transactions and s["customers"] == p.n_customers
    assert s["terminals"] <= p.n_terminals and s["days"] == p.n_days
    assert 0.005 < s["fraud_rate"] < 0.04
    last = tx["tx_time"] >= tx["tx_time"].min() + (tx["tx_time"].max() - tx["tx_time"].min()) * 0.8
    assert int(tx.loc[last, "is_fraud"].sum()) >= 50  # the acceptance window can meet the 50-positive floor


def test_cap_is_enforced() -> None:
    with pytest.raises(fg.GeneratorError):
        fg.generate(replace(SMALL, max_transactions=100))
