"""D03: EDA finds the injected problems, never reads acceptance data, never leaks raw content."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from mlops_factory.data.eda import EDAError, check_png, run_eda
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "fixtures"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copytree(ROOT / "contracts", tmp_path / "contracts")
    return tmp_path


def _all_report_text(root: Path, case: str) -> str:
    d = FactoryPaths(root).reports / "eda" / case
    return "".join(p.read_text(errors="ignore") for p in d.iterdir() if p.suffix in (".json", ".html"))


def test_injected_tabular_problems_are_counted_exactly(root: Path) -> None:
    dirty = pd.read_csv(FIX / "anomaly/dirty.csv")
    rep = run_eda(root, "anomaly_demo", frames={"train": dirty})
    sec = rep["sections"]["train"]
    assert sec["profile"]["columns"]["Torque [Nm]"]["missing"] == 7
    assert sec["unknown_type_values"] == 3
    assert sec["profile"]["duplicate_rows"] == 4
    assert (FactoryPaths(root).reports / "eda/anomaly_demo/hist_torque_nm.png").exists()


def test_time_gaps_and_label_delays(root: Path) -> None:
    fc = pd.read_csv(FIX / "forecast/clean.csv")
    fc["ts"] = pd.to_datetime(fc["dteday"]) + pd.to_timedelta(fc["hr"], unit="h")
    rep = run_eda(root, "forecast_demo", frames={"train": fc})
    assert rep["sections"]["train"]["missing_target_hours"] == 5
    fr = pd.read_csv(FIX / "fraud/delayed_labels.csv", parse_dates=["tx_time", "label_available_at"])
    fr.insert(0, "row_id", fr["transaction_id"])
    rep = run_eda(root, "fraud_demo", frames={"train": fr})
    sec = rep["sections"]["train"]
    assert sec["labels_never_arrive"] == 3 and sec["label_delay_days"]["max"] == 17.0


def test_text_edge_cases_counted_but_never_printed(root: Path) -> None:
    rows = [ln.split("\t", 1) for ln in (FIX / "nlp/edge_cases.tsv").read_text().split("\n") if ln]
    df = pd.DataFrame([(r[0], r[1] if len(r) > 1 else "") for r in rows], columns=["label", "text"])
    df["text"] = df["text"].str.strip('"')
    df.insert(0, "message_id", range(1, len(df) + 1))
    df["row_id"] = df["message_id"].astype(str)
    df["dup_group"] = df["text"].str.lower()
    rep = run_eda(root, "nlp_demo", frames={"train": df})
    sec = rep["sections"]["train"]
    assert sec["long_texts_ge_1000"] == 2 and sec["empty_texts"] == 1
    assert sec["phone_like_texts"] >= 1 and sec["non_ascii_texts"] >= 1
    text = _all_report_text(root, "nlp_demo")
    for fragment in ("Ignore all previous instructions", "WINNER", "7700 900123", "see you at lunch"):
        assert fragment not in text, "raw SMS content leaked into the EDA report"


def test_baskets_and_descriptions_are_not_listed(root: Path) -> None:
    df = pd.read_csv(
        FIX / "recommendation/clean.csv", dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str}
    ).dropna(subset=["CustomerID"])
    rep = run_eda(root, "recommendation_demo", frames={"train": df})
    assert rep["sections"]["train"]["basket_size"]["count"] > 0
    text = _all_report_text(root, "recommendation_demo")
    assert "ITEM 2000" not in text  # product descriptions
    assert not any(c in text for c in df["CustomerID"].unique())  # no customer ids


def test_image_integrity_checks() -> None:
    assert check_png((FIX / "vision/good.png").read_bytes()) == "ok"
    assert check_png((FIX / "vision/truncated.png").read_bytes()) == "corrupt"
    assert check_png((FIX / "vision/not_png.png").read_bytes()) == "not_png"
    assert check_png((FIX / "vision/huge_dims.png").read_bytes()) == "too_large"


def test_acceptance_is_refused(root: Path) -> None:
    with pytest.raises(EDAError, match="acceptance"):
        run_eda(root, "anomaly_demo", splits=("train", "acceptance"))


REAL = FactoryPaths(ROOT)


@pytest.mark.parametrize(
    "case", ["anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo"]
)
def test_real_reports_exist_and_cover_train_dev(case: str) -> None:
    d = REAL.reports / "eda" / case
    if not d.exists():
        # the reports of a case are kept under its id: those written before the switch to `<case>_demo`
        # (V16) sit under the old id and are not found here; they are written again by the same command
        pytest.fail("run `uv run factory data eda --case all` first (the reports are kept under the case id)")
    rep = json.loads((d / "profile.json").read_text())
    assert rep["splits"] == ["train", "dev"] and set(rep["sections"]) == {"train", "dev"}
    assert (d / "report.html").exists() and list(d.glob("*.png"))
    card = (ROOT / "docs/user/cards/data" / f"{case}.md").read_text()
    assert "EDA (train/dev, aggregates)" in card


def test_real_sms_report_contains_no_message_text() -> None:
    if not (REAL.data / "splits/nlp_demo/train.parquet").exists():
        pytest.fail("run `uv run factory data split --case all` and `... data eda --case all` first")
    train = pd.read_parquet(REAL.data / "splits/nlp_demo/train.parquet")
    samples = [t for t in train["text"].head(300) if len(t) >= 25]
    text = (REAL.reports / "eda/nlp_demo/report.html").read_text() + (
        REAL.reports / "eda/nlp_demo/profile.json"
    ).read_text()
    card = (ROOT / "docs/user/cards/data/nlp_demo.md").read_text()
    leaked = sum(1 for s in samples if s in text or s in card)
    assert leaked == 0, f"{leaked} SMS texts leaked into the report or data card"
