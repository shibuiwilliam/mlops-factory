"""D02: split assignment and leakage gates on small synthetic frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from mlops_factory.data import split as sp
from mlops_factory.data import validate as va
from mlops_factory.data.cases import normalize_text
from mlops_factory.policy.decide import load_case_contracts

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "fixtures"


def test_stratified_split_is_deterministic_order_independent_and_proportional() -> None:
    keys = pd.Series([f"r{i}" for i in range(1000)])
    y = pd.Series([1 if i % 10 == 0 else 0 for i in range(1000)])
    a = sp.stratified(keys, y, {"train": 0.6, "dev": 0.2, "acceptance": 0.2}, 7)
    shuffled = keys.sample(frac=1, random_state=3)
    b = sp.stratified(shuffled, y.loc[shuffled.index], {"train": 0.6, "dev": 0.2, "acceptance": 0.2}, 7)
    assert (a == b.loc[a.index]).all()
    assert sp.counts(a) == {"train": 600, "dev": 200, "acceptance": 200}
    assert int(y[a == "acceptance"].sum()) == 20  # class ratio preserved
    assert not (a == sp.stratified(keys, y, {"train": 0.6, "dev": 0.2, "acceptance": 0.2}, 8)).all()


def test_time_ordered_split_is_contiguous() -> None:
    times = pd.Series(pd.date_range("2026-01-01", periods=100 * 24, freq="h", tz="UTC"))
    s = sp.time_ordered_by_unit(times, {"train": 0.6, "dev": 0.2, "acceptance": 0.2})
    assert times[s == "train"].max() < times[s == "dev"].min() < times[s == "acceptance"].min()
    assert times[s == "dev"].dt.floor("D").nunique() == 20


def test_cutoffs_and_horizon_purge() -> None:
    times = pd.Series(pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC"))
    cut = [
        ("train", pd.Timestamp("2026-01-02", tz="UTC")),
        ("dev", pd.Timestamp("2026-01-03", tz="UTC")),
        ("acceptance", pd.Timestamp("2026-01-04", tz="UTC")),
    ]
    s = sp.by_cutoffs(times, cut)
    assert (s[:24] == "train").all() and (s[24:] == "dev").all()
    assert not sp.purge_mask(times, s, cut, pd.Timedelta(hours=1)).any()  # [t, t+1h) never crosses
    purged = sp.purge_mask(times, s, cut, pd.Timedelta(hours=3))
    # 22:00/23:00 of each day cross into the next split (train->dev and dev->acceptance)
    assert purged.sum() == 4 and list(times[purged].dt.hour) == [22, 23, 22, 23]


def test_group_crossing_is_detected() -> None:
    groups = pd.Series(["a", "a", "b", "c"])
    with pytest.raises(va.LeakageError, match="span more than one split"):
        va.check_group_crossing(groups, pd.Series(["train", "dev", "dev", "train"]), "text")
    va.check_group_crossing(groups, pd.Series(["train", "train", "dev", "acceptance"]), "text")


def test_grouped_split_keeps_near_duplicates_together() -> None:
    texts = pd.Series(["WIN 1000 now!!", "win 2000 now", "see you", "See you.", "hello"] * 40)
    groups = texts.map(normalize_text)
    keys = pd.Series([str(i) for i in range(len(texts))])
    s = sp.grouped(
        keys,
        groups,
        pd.Series(["spam", "spam", "ham", "ham", "ham"] * 40),
        {"train": 0.6, "dev": 0.2, "acceptance": 0.2},
        1,
    )
    va.check_group_crossing(groups, s, "near-duplicate text")
    assert normalize_text("WIN 1000 now!!") == normalize_text("win 2000 now")


def test_target_derived_columns_are_detected() -> None:
    df = pd.read_csv(FIX / "forecast/clean.csv")
    hits = va.detect_target_reproduction(df, ["casual", "registered", "temp", "hum"], "cnt")
    assert hits == ["casual+registered"]
    contract = load_case_contracts(ROOT, "forecast_demo")["data"]
    with pytest.raises(va.LeakageError, match="forbidden"):
        va.check_feature_columns(["temp", "registered"], contract)  # type: ignore[arg-type]


def _lags(data: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    hist = data[data["ts"] < at].tail(3)  # only strictly past hours
    return pd.DataFrame({"lag_mean": [hist["cnt"].mean()]})


def _leaky(data: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    around = data[(data["ts"] >= at - pd.Timedelta(hours=1)) & (data["ts"] <= at + pd.Timedelta(hours=1))]
    return pd.DataFrame({"centered_mean": [around["cnt"].mean()]})  # a centred window sees the future


def test_future_rolling_is_caught_by_truncation_invariance() -> None:
    df = pd.read_csv(FIX / "forecast/clean.csv")
    df["ts"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    probes = list(df["ts"].iloc[[50, 200, 400]])
    va.check_point_in_time(_lags, df, "ts", probes)
    with pytest.raises(va.LeakageError, match="future"):
        va.check_point_in_time(_leaky, df, "ts", probes)


def test_future_labels_and_late_corrections_are_invisible() -> None:
    t0 = pd.Timestamp("2026-01-10", tz="UTC")
    events = pd.DataFrame(
        {
            "transaction_id": ["a", "a", "b"],
            "label": [0, 1, 1],
            "observed_at": [t0, t0 + pd.Timedelta(days=7), t0 + pd.Timedelta(days=2)],
            "version": [1, 2, 1],
        }
    )
    seen = va.labels_as_of(events, t0 + pd.Timedelta(days=1))
    assert (
        list(seen["transaction_id"]) == ["a"] and int(seen["label"].iloc[0]) == 0
    )  # correction not yet visible
    later = va.labels_as_of(events, t0 + pd.Timedelta(days=8))
    assert dict(zip(later["transaction_id"], later["label"], strict=True)) == {"a": 1, "b": 1}
    with pytest.raises(va.LeakageError, match="before they were available"):
        va.check_label_availability(pd.Series([t0]), pd.Series([t0 + pd.Timedelta(days=7)]))
    with pytest.raises(va.LeakageError):
        va.check_label_availability(pd.Series([t0]), pd.Series([pd.NaT]))  # never-arrived is not negative


def test_mixed_schemas_are_not_combined() -> None:
    a = pd.DataFrame({"x": [1], "y": ["a"]})
    va.check_same_schema([a, a.copy()])
    with pytest.raises(va.SchemaError):
        va.check_same_schema([a, pd.DataFrame({"x": [1.5], "y": ["a"]})])


def test_transformer_must_be_fitted_on_train_rows_only() -> None:
    frame = pd.DataFrame({"x": np.arange(10.0)})
    ids = pd.Series([f"r{i}" for i in range(10)])
    rec = va.FitRecord(StandardScaler()).fit(frame.iloc[:6], ids.iloc[:6])
    rec.assert_fitted_on(ids.iloc[:6])
    with pytest.raises(va.LeakageError):
        rec.assert_fitted_on(ids)  # fitted on train+dev would be a leak


def test_schema_validation_reports_missing_and_nulls() -> None:
    contract = load_case_contracts(ROOT, "anomaly_demo")["data"]
    df = pd.read_csv(FIX / "anomaly/dirty.csv")
    with pytest.raises(va.SchemaError, match="nulls"):
        va.validate_schema(df, contract)  # type: ignore[arg-type]
    with pytest.raises(va.SchemaError, match="missing column"):
        va.validate_schema(df.drop(columns=["Torque [Nm]"]).fillna(0), contract)  # type: ignore[arg-type]


def test_retail_exclusions_on_fixture() -> None:
    from mlops_factory.data.cases import recommendation
    from mlops_factory.paths import FactoryPaths

    contract = load_case_contracts(ROOT, "recommendation_demo")["data"]
    frame = pd.read_csv(
        FIX / "recommendation/clean.csv", dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str}
    )
    frame.insert(0, "row_id", (np.arange(len(frame)) + 2).astype(str))
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out = recommendation(FactoryPaths(ROOT), contract, frame=frame)  # type: ignore[arg-type]
    assert out.exclusions["cancelled_invoice_lines"] == int(frame["InvoiceNo"].str.startswith("C").sum())
    assert out.exclusions["missing_customer_id"] == int(frame["CustomerID"].isna().sum())
    assert out.exclusions["non_product_codes"] == int(frame["StockCode"].isin(["POST", "M"]).sum())
    assert out.table["CustomerID"].notna().all()
