"""D02: build the six real splits inside a throwaway project (raw data linked read-only)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlops_factory.contracts.manifests import DataManifest
from mlops_factory.data.build import build_case
from mlops_factory.data.cases import BUILDERS
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
REAL = FactoryPaths(ROOT)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not (REAL.data / "manifests").exists():
        pytest.fail("no fetched assets: run `make fetch CASE=all` first")
    root = tmp_path_factory.mktemp("proj")
    shutil.copy(ROOT / "pyproject.toml", root / "pyproject.toml")
    shutil.copytree(ROOT / "contracts", root / "contracts")
    paths = FactoryPaths(root).ensure()
    paths.raw.rmdir()
    os.symlink(REAL.raw, paths.raw)  # read the real raw snapshot, write everything else here
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    for m in (REAL.data / "manifests").glob("*.manifest.json"):
        if not m.name.endswith("-split.manifest.json") and "labels-review" not in m.name:
            shutil.copy(m, paths.data / "manifests" / m.name)
    derived = REAL.data / "derived"
    if derived.exists():
        shutil.copytree(derived, paths.data / "derived")  # reuse the parsed Online Retail cache
    return root


@pytest.fixture(scope="module")
def built(project: Path) -> dict[str, dict[str, object]]:
    return {case: build_case(project, case) for case in BUILDERS}


def test_every_row_is_assigned_once_and_acceptance_is_kept_apart(
    project: Path, built: dict[str, dict[str, object]]
) -> None:
    paths = FactoryPaths(project)
    for case in BUILDERS:
        a = pd.read_parquet(paths.data / "splits" / case / "assignment.parquet")
        assert a["row_id"].is_unique, case
        ext = "npz" if case == "vision_demo" else "parquet"
        assert (paths.operator / "acceptance" / case / f"acceptance.{ext}").exists(), case
        assert not (paths.data / "splits" / case / f"acceptance.{ext}").exists(), case


def test_manifests_link_to_the_raw_snapshot(project: Path, built: dict[str, dict[str, object]]) -> None:
    paths = FactoryPaths(project)
    for case in BUILDERS:
        man = DataManifest.model_validate_json(
            (paths.data / "manifests" / f"{case}-split.manifest.json").read_text()
        )
        assert man.kind == "split" and len(man.parents) == 1 and man.transforms[0].version == "split/1.0.0"
        for f in man.files:
            from mlops_factory.canonical import digest_file

            assert digest_file(paths.factory / f.path) == f.digest, (case, f.path)


def test_split_rules_hold_on_real_data(project: Path, built: dict[str, dict[str, object]]) -> None:
    paths = FactoryPaths(project)
    s = paths.data / "splits"
    an = pd.read_parquet(s / "anomaly_demo/train.parquet")
    dev = pd.read_parquet(s / "anomaly_demo/dev.parquet")
    assert len(an) == 6000 and abs(dev["Machine failure"].mean() - 339 / 10000) < 0.002  # stratified
    fr_train = pd.read_parquet(s / "fraud_demo/train.parquet")
    fr_dev = pd.read_parquet(s / "fraud_demo/dev.parquet")
    assert fr_train["tx_time"].max() < fr_dev["tx_time"].min()  # time ordered
    fc = pd.concat(
        [pd.read_parquet(s / "forecast_demo/train.parquet"), pd.read_parquet(s / "forecast_demo/dev.parquet")]
    )
    assert fc["ts"].diff().dropna().max() == pd.Timedelta(hours=1)  # regular grid, gaps are flagged rows
    assert int(built["forecast_demo"]["exclusions"]["missing_target_hours"]) == 165  # type: ignore[index]
    rt = pd.read_parquet(s / "recommendation_demo/train.parquet")
    rd = pd.read_parquet(s / "recommendation_demo/dev.parquet")
    assert not set(rt["InvoiceNo"]) & set(rd["InvoiceNo"])  # invoices never split
    assert rt["CustomerID"].notna().all()
    tr = np.load(s / "vision_demo/train.npz", allow_pickle=False)
    assert tr["images"].shape == (54000, 28, 28) and np.bincount(tr["labels"]).min() == 5400
    nt = pd.read_parquet(s / "nlp_demo/train.parquet")
    nd = pd.read_parquet(s / "nlp_demo/dev.parquet")
    assert not set(nt["dup_group"]) & set(nd["dup_group"])  # near duplicates stay together


def test_gates_recorded(built: dict[str, dict[str, object]]) -> None:
    assert built["forecast_demo"]["gates"]["target_reproducing_columns"] == ["casual+registered"]  # type: ignore[index]
    assert built["fraud_demo"]["gates"]["label_events_respect_availability"] is True  # type: ignore[index]
    assert all(b["gates"]["unassigned_rows"] == 0 or c == "forecast_demo" for c, b in built.items())  # type: ignore[index]


def test_review_labels_are_a_separate_empty_dataset(
    project: Path, built: dict[str, dict[str, object]]
) -> None:
    paths = FactoryPaths(project)
    for case in BUILDERS:
        man = json.loads((paths.data / "manifests" / f"{case}-labels-review.manifest.json").read_text())
        assert man["kind"] == "labels_review" and man["row_count"] == 0


def test_data_cards_state_the_limits(project: Path, built: dict[str, dict[str, object]]) -> None:
    for case in BUILDERS:
        card = (project / "docs/user/cards/data" / f"{case}.md").read_text()
        assert "logical separation only" in card
        assert ("already public" in card) or (case == "fraud_demo" and "fraud-gen/1.0.0" in card)


def test_build_is_deterministic(project: Path, built: dict[str, dict[str, object]]) -> None:
    again = build_case(project, "nlp_demo")
    assert again["counts"] == built["nlp_demo"]["counts"]
    a = pd.read_parquet(FactoryPaths(project).data / "splits/nlp_demo/assignment.parquet")
    b = (
        pd.read_parquet(REAL.data / "splits/nlp_demo/assignment.parquet")
        if (REAL.data / "splits/nlp_demo").exists()
        else a
    )
    assert a.equals(b)
