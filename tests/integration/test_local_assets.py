"""D01: the real assets fetched on this Mac still verify offline against the pinned lock."""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import pandas as pd
import pytest

from mlops_factory.data import fraud_generator as fg
from mlops_factory.data.fetch import FetchError
from mlops_factory.data.materialize import (
    CASE_ASSETS,
    FORBIDDEN_WEIGHT_SUFFIXES,
    fetch_case,
    materialize_fraud,
)
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
RAW = FactoryPaths(ROOT).raw


@pytest.fixture(scope="module", autouse=True)
def _require_fetched() -> None:
    if not (FactoryPaths(ROOT).data / "manifests").exists():
        pytest.fail("no fetched assets: run `make fetch CASE=all` (network) first")


@pytest.mark.parametrize("case", sorted(CASE_ASSETS))
def test_case_assets_verify_offline(case: str) -> None:
    results = fetch_case(ROOT, case, offline=True)
    assert all(how == "cached" for _item, how in results), results


def test_model_directories_hold_no_pickle_or_code() -> None:
    files = [
        p
        for p in FactoryPaths(ROOT).models.rglob("*")
        if p.is_file()
        and ".cache" not in p.parts
        and "hf" not in p.relative_to(FactoryPaths(ROOT).models).parts[:1]
    ]
    assert files and not [p for p in files if p.name.endswith(FORBIDDEN_WEIGHT_SUFFIXES)]


def test_recorded_dataset_facts() -> None:
    """Facts written into ADR-0010 and the data cards come from the files, not the web pages."""
    hour = pd.read_csv(RAW / "bike-sharing/extracted/hour.csv")
    assert len(hour) == 17379  # docs said 17,389 (UCI page); 165 of 17,544 hours are missing
    ai4i = pd.read_csv(RAW / "ai4i2020/extracted/ai4i2020.csv")
    assert len(ai4i) == 10000 and int(ai4i["Machine failure"].sum()) == 339
    sms = [
        ln.split("\t", 1)[0]
        for ln in (RAW / "sms-spam/extracted/SMSSpamCollection")
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
        if ln
    ]
    assert len(sms) == 5574 and sms.count("spam") == 747
    for name, n in (("train-images-idx3-ubyte.gz", 60000), ("t10k-images-idx3-ubyte.gz", 10000)):
        with gzip.open(RAW / "fashion-mnist" / name) as fh:
            assert int.from_bytes(fh.read(16)[4:8], "big") == n


def test_regenerated_fraud_data_must_match_the_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "p"
    (root / "assets").mkdir(parents=True)
    shutil.copy(ROOT / "pyproject.toml", root / "pyproject.toml")
    shutil.copy(ROOT / "assets/assets.lock.json", root / "assets/assets.lock.json")
    real = fg.generate

    def drifted(p: fg.FraudParams) -> tuple[pd.DataFrame, pd.DataFrame]:
        tx, labels = real(p)
        tx.loc[0, "amount"] += 1.0  # someone "tuned" the generator
        return tx, labels

    monkeypatch.setattr(fg, "generate", drifted)
    with pytest.raises(FetchError, match="generator"):
        materialize_fraud(root, "lite")


def test_generator_reproduces_the_pinned_bytes() -> None:
    """Regression: a refactor of fraud_generator.py once left a stale loop variable that
    would have silently changed the card-testing customers. The pin catches any drift."""
    import json

    from mlops_factory.canonical import digest_bytes
    from mlops_factory.data.materialize import _csv_bytes

    lock = json.loads((ROOT / "assets/assets.lock.json").read_text())["files"]
    tx, labels = fg.generate(fg.PROFILES["lite"])
    assert digest_bytes(_csv_bytes(tx)) == lock["fraud-transactions-v1-lite/transactions.csv"]
    assert digest_bytes(_csv_bytes(labels)) == lock["fraud-transactions-v1-lite/label_events.csv"]
