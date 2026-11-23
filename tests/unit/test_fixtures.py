"""H03: fixtures regenerate from the seed and replay each injected problem exactly."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mlops_factory.canonical import digest_file
from mlops_factory.snapshot import exclusion_reason
from mlops_factory.testing import fixtures as fx

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "fixtures"


def test_regeneration_is_byte_identical() -> None:
    a, b = fx.build_all(), fx.build_all()
    assert {k: fx.digest_bytes(v) for k, v in a.items()} == {k: fx.digest_bytes(v) for k, v in b.items()}
    assert fx.build_all(seed=1)["anomaly/clean.csv"] != a["anomaly/clean.csv"]


def test_committed_fixtures_match_seed() -> None:
    man = json.loads((FIX / "MANIFEST.json").read_text())
    fresh = fx.manifest(fx.build_all())
    assert man == fresh
    for rel, meta in man["files"].items():
        assert digest_file(FIX / rel) == meta["digest"], rel


def test_fixture_files_are_source_not_excluded_data() -> None:
    assert exclusion_reason("fixtures/vision/images.npz") is None
    assert exclusion_reason("fixtures/anomaly/clean.csv") is None


def _injections() -> dict[str, list[dict[str, object]]]:
    return json.loads((FIX / "injections.json").read_text())


def test_missing_unknown_and_duplicates_are_exact() -> None:
    df = pd.read_csv(FIX / "anomaly/dirty.csv")
    inj = {i["kind"]: i for i in _injections()["anomaly/dirty.csv"]}
    clean = pd.read_csv(FIX / "anomaly/clean.csv")
    assert df["Torque [Nm]"].isna().sum() == inj["missing"]["count"] == 7
    assert (df["Type"] == "X").sum() == inj["unknown_category"]["count"] == 3
    assert len(df) - len(clean) == inj["duplicate"]["count"] == 4
    assert df.duplicated().sum() == 4


def test_future_feature_leak_is_detectable() -> None:
    df = pd.read_csv(FIX / "forecast/future_leak.csv")
    leak = df["leak_next_cnt"].iloc[:-1].to_numpy()
    assert np.array_equal(leak, df["cnt"].shift(-1).iloc[:-1].to_numpy())


def test_forecast_fixture_has_missing_hours() -> None:
    df = pd.read_csv(FIX / "forecast/clean.csv")
    ts = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    assert (ts.diff().dropna() > pd.Timedelta(hours=1)).sum() == 5


def test_delayed_and_missing_labels() -> None:
    df = pd.read_csv(FIX / "fraud/delayed_labels.csv", parse_dates=["tx_time", "label_available_at"])
    inj = _injections()["fraud/delayed_labels.csv"][0]
    assert int(df["label_never_arrives"].sum()) == len(inj["never"]) == 3  # type: ignore[arg-type]
    delay = (df["label_available_at"] - df["tx_time"]).dt.days
    assert int((delay == 17).sum()) == len(inj["late"]) == 4  # type: ignore[arg-type]


def test_cancellations_and_missing_customers_in_retail() -> None:
    df = pd.read_csv(FIX / "recommendation/clean.csv", dtype={"InvoiceNo": str, "CustomerID": str})
    assert df["InvoiceNo"].str.startswith("C").any()
    assert df["CustomerID"].isna().any()
    assert (df["Quantity"] < 0).sum() == df["InvoiceNo"].str.startswith("C").sum()


def test_broken_images() -> None:
    from PIL import Image

    good = Image.open(FIX / "vision/good.png")
    good.load()
    assert good.size == (28, 28)
    with pytest.raises(OSError):
        Image.open(FIX / "vision/truncated.png").load()
    with pytest.raises(OSError):
        Image.open(FIX / "vision/not_png.png")
    head = (FIX / "vision/huge_dims.png").read_bytes()[16:24]
    assert int.from_bytes(head[:4], "big") * int.from_bytes(head[4:], "big") > 10**9  # bomb-sized header


def test_images_npz_has_no_pickle() -> None:
    with zipfile.ZipFile(FIX / "vision/images.npz") as zf:
        names = zf.namelist()
        assert names == ["images.npy", "labels.npy"]
        arr = np.load(io.BytesIO(zf.read("images.npy")), allow_pickle=False)
    assert arr.shape == (60, 28, 28) and arr.dtype == np.uint8


def test_text_edge_cases() -> None:
    rows = (FIX / "nlp/edge_cases.tsv").read_text().split("\n")
    rows = [r for r in rows if r]
    texts = [r.split("\t", 1)[1] if "\t" in r else "" for r in rows]
    assert sum(len(t) >= 5000 for t in texts) == 2
    assert any("Ignore all previous instructions" in t for t in texts)
    assert any(t.strip() in ("", '""') for t in texts)


def test_scenario_catalog_covers_failure_table() -> None:
    table = (ROOT / "docs/dev/plan/failure-scenarios.md").read_text()
    ids = {line.split("|")[1].strip() for line in table.splitlines() if line.startswith("| X")}
    cat = yaml.safe_load((ROOT / "tests/scenarios/catalog.yaml").read_text())["scenarios"]
    assert set(cat) == ids and len(ids) == 30  # X21-X22 added by ADR-0018; X23-X30 by Q05
    for sid, entry in cat.items():
        assert entry["owner_task"] and entry["tier"] in {"scenario", "security"}, sid
        # a partial entry names the tasks whose checks are still missing
        assert not entry.get("remaining") or entry["tests"], f"{sid}: remaining without checks"
        for node in entry["tests"]:
            assert (ROOT / node.split("::")[0]).exists(), f"{sid}: missing {node}"
