"""U07: the M3 vertical path of fraud, forecast, recommendation, vision and nlp (ADR-0041).

Each case gets its own temporary project from its testing builder (`mlops_factory.testing.<case>`:
synthetic fixture data split by the real D02 `build_case`, which writes the operator's acceptance
area; `testing.m3` adds crafted rows for the rules' boundaries), trained in-process; the baseline and
the comparison model are frozen with the case's own `freeze_candidate`, admitted through the real
G02 intake (`acceptance.submit`) and evaluated by `run_acceptance` with the default predictor loader
(the frozen case Predictors, no test scorer) and the G04 adapters. Structure checks only: fixture
numbers are never performance evidence.

What the evaluator reports is checked against what the test derives on its own: the population from
the operator's acceptance file, every metric, delta and slice value recomputed (sklearn / numpy)
from the stored predictions, the labels and the frozen parameters of the candidate manifests, and
the stored predictions against the frozen models re-scored through the serving loader.

Labels, texts, images and items are read only inside the test and reduced to scalars, counts or
booleans before an assertion, so no failure message prints them.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, f1_score

from mlops_factory.canonical import canonical_bytes, digest_file
from mlops_factory.cases import case_module
from mlops_factory.contracts.base import Unknown
from mlops_factory.contracts.manifests import DataManifest, EvaluationReport
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation.acceptance import evidence_problems, read_predictions, run_acceptance, submit
from mlops_factory.evaluation.case_adapters import adapter_for
from mlops_factory.evaluation.intake import Intake
from mlops_factory.interfaces.cases import (
    FRAUD_HISTORY_DAYS,
    RECO_MAX_HISTORY_LINES,
    VISION_CLASSES,
    VISION_SIZE,
    parse_time,
)
from mlops_factory.interfaces.evaluation import load_report, report_path
from mlops_factory.lineage.docs import DocStore, ManifestIndex
from mlops_factory.lineage.freeze import load_candidate
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import m3

REPO = Path(__file__).resolve().parents[2]
DECIDED = {"improved", "regressed", "floor_met", "below_floor", "no_clear_difference", "floor_uncertain"}
BASELINE_NOTE = re.compile(
    r"^note: baseline predictions (sha256:[0-9a-f]{64}) \(same rows, same evaluator run\)$"
)
HOLDOUT_USE = re.compile(
    r"^holdout_reuse: evaluation (\d+) of at most (\d+) on holdout (sha256:[0-9a-f]{64});"
)
SLICE_METRIC = {"vision_demo": "accuracy"}  # the gate's slice metric where it is not the primary one


# ----------------------------------------------------------------------------- helpers


def codes(reasons: list[str]) -> set[str]:
    return {r.split(":", 1)[0] for r in reasons}


def notes(report: EvaluationReport, kind: str) -> list[str]:
    return [r for r in report.reasons if r.startswith(f"note: {kind}:")]


def pending_items(report: EvaluationReport) -> set[str]:
    return {
        r.split(":", 1)[1].split(" is Unknown", 1)[0].strip()
        for r in report.reasons
        if r.startswith("threshold_pending:")
    }


def unknown_items(evaluation: Any, *, update: bool) -> set[str]:
    """The contract's undecided items a verdict needs (derived from the contract, not the report)."""
    if not update:
        return {"absolute_floor"} if isinstance(evaluation.absolute_floor, Unknown) else set()
    out = {
        n
        for n in ("min_improvement", "non_inferiority_margin")
        if isinstance(getattr(evaluation, n), Unknown)
    }
    out |= {
        f"slices[{s.name}].non_inferiority_margin"
        for s in evaluation.slices
        if s.required and isinstance(s.non_inferiority_margin, Unknown)
    }
    return out


def split_manifest(paths: FactoryPaths, digest: str) -> DataManifest:
    found = DocStore.for_paths(paths).find(digest)
    man = found if isinstance(found, DataManifest) else ManifestIndex.load(paths).get(digest)
    assert man is not None, digest
    return man


def baseline_predictions(report: EvaluationReport) -> str:
    found = [m.group(1) for r in report.reasons if (m := BASELINE_NOTE.match(r))]
    assert len(found) == 1
    return found[0]


def acceptance_frame(paths: FactoryPaths, case: str, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_parquet(m3.acceptance_file(paths, case), columns=columns)
    if "row_id" in frame.columns:
        frame["row_id"] = frame["row_id"].astype(str)
    return frame


def split_frame(paths: FactoryPaths, case: str, split: str, columns: list[str]) -> pd.DataFrame:
    return pd.read_parquet(m3.split_file(paths, case, f"{split}.parquet"), columns=columns)


def basket_items(paths: FactoryPaths, label: str) -> pd.Series:
    """{invoice: set of stock codes} of the recommendation acceptance lines."""
    lines = acceptance_frame(paths, "recommendation_demo", ["InvoiceNo", label])
    return lines.groupby(lines["InvoiceNo"].astype(str))[label].agg(lambda s: {str(v) for v in s})


# ----------------------------------------------------------------------------- independent derivations


def expected_population(paths: FactoryPaths, case: str) -> list[str]:
    """The rows (subjects) to evaluate, from the operator's acceptance file alone (sorted)."""
    if case in ("fraud_demo", "nlp_demo"):
        return sorted(acceptance_frame(paths, case, ["row_id"])["row_id"])  # every acceptance row
    if case == "forecast_demo":
        frame = acceptance_frame(paths, case, ["row_id", "target_missing"])
        return sorted(frame.loc[~frame["target_missing"].astype(bool), "row_id"])  # observed targets
    if case == "vision_demo":
        ids, _ = m3.acceptance_images(paths)
        return sorted(ids)
    assert case == "recommendation_demo"  # each customer's first basket: smallest (earliest line, invoice)
    lines = acceptance_frame(paths, case, ["InvoiceNo", "InvoiceDate", "CustomerID"])
    lines["InvoiceNo"] = lines["InvoiceNo"].astype(str)
    per = lines.groupby("InvoiceNo").agg(customer=("CustomerID", "first"), at=("InvoiceDate", "min"))
    first = per.reset_index().sort_values(["customer", "at", "InvoiceNo"]).groupby("customer").head(1)
    return sorted(first["InvoiceNo"])


@dataclass(frozen=True)
class Truth:
    """The acceptance labels aligned to the evaluated rows (and fraud's UTC day per row)."""

    values: Any  # np.ndarray, or a list of item sets (recommendation)
    days: np.ndarray | None = None


def truth(paths: FactoryPaths, case: str, row_ids: list[str]) -> Truth:
    data, _ = m3.contracts(paths, case)
    label = data.label.column
    if case in ("fraud_demo", "nlp_demo"):
        cols = ["row_id", label, *(["tx_time"] if case == "fraud_demo" else [])]
        frame = acceptance_frame(paths, case, cols).set_index("row_id").loc[row_ids]
        y = (frame[label].astype(str) == str(data.label.positive_value)).to_numpy(dtype=int)
        days = (
            frame["tx_time"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d").to_numpy()
            if case == "fraud_demo"
            else None
        )
        return Truth(y, days)
    if case == "forecast_demo":
        frame = acceptance_frame(paths, case, ["row_id", label]).set_index("row_id").loc[row_ids]
        return Truth(frame[label].to_numpy(dtype=float))
    if case == "vision_demo":
        with np.load(m3.acceptance_file(paths, case), allow_pickle=False) as z:
            by_id = dict(zip((str(r) for r in z["row_ids"]), z["labels"].astype(int).tolist(), strict=True))
        return Truth(np.asarray([by_id[r] for r in row_ids]))
    items = basket_items(paths, label)
    return Truth([items[r] for r in row_ids])


def _top10(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(i) for i in items))[:10]


def metric_value(
    name: str, y: Any, pred: Any, params: dict[str, float], days: np.ndarray | None
) -> float | None:
    """The contract's metrics computed here (sklearn / numpy / plain Python), None where undefined."""
    if len(pred) == 0:
        return None
    if name == "average_precision":
        return None if y.min() == y.max() else float(average_precision_score(y, pred))
    if name == "recall_at_daily_review_cap":  # top `cap` scores of each UTC day; ties share the cut
        if y.sum() == 0 or days is None:
            return None
        cap, hits = int(params["review_cap"]), 0.0
        for day in np.unique(days):
            yy, ss = y[days == day], pred[days == day]
            if cap >= len(ss):
                hits += yy.sum()
                continue
            cut = np.sort(ss)[::-1][cap - 1]
            above, tied = ss > cut, ss == cut
            hits += yy[above].sum() + yy[tied].sum() * (cap - above.sum()) / tied.sum()
        return float(hits / y.sum())
    if name == "ham_false_positive_rate":
        ham = y == 0
        return float(np.mean(pred[ham] >= params["threshold"])) if ham.any() else None
    if name == "mae":
        return float(np.mean(np.abs(y - pred)))
    if name == "rmse":
        return float(np.sqrt(np.mean((y - pred) ** 2)))
    if name == "macro_f1":
        if any(not (y == k).any() for k in range(VISION_CLASSES)):
            return None
        f1 = f1_score(y, pred, labels=list(range(VISION_CLASSES)), average="macro", zero_division=0)
        return float(f1)
    if name == "accuracy":
        return float(np.mean(y == pred))
    tops = [_top10(p) for p in pred]
    if name == "catalog_coverage":
        return len({i for t in tops for i in t}) / params["catalog_size"]
    per = []
    for rel, top in zip(y, tops, strict=True):
        found = [i for i, item in enumerate(top) if item in rel]
        if name == "recall_at_10":
            per.append(len(found) / len(rel))
        else:
            assert name == "ndcg_at_10", name
            ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(rel))))
            per.append(sum(1 / math.log2(i + 2) for i in found) / ideal)
    return float(np.mean(per)) if per else None


def frozen_params(paths: FactoryPaths, digest: str) -> dict[str, float]:
    """The metric parameters the candidate froze (read from its manifest, not from the evaluator)."""
    config = load_candidate(paths, digest).inference_config
    out = {}
    for key, name in (
        ("daily_review_cap", "review_cap"),
        ("threshold", "threshold"),
        ("catalog_size", "catalog_size"),
    ):
        value = config.get(key)
        if value is not None:
            assert isinstance(value, int | float) and not isinstance(value, bool), key
            out[name] = float(value)
    return out


def prediction_values(case: str, frame: pd.DataFrame) -> Any:
    column = adapter_for(case).prediction_column
    if case == "recommendation_demo":
        return [[str(i) for i in items] for items in frame[column]]
    return frame[column].to_numpy()


def subset(values: Any, mask: np.ndarray) -> Any:
    return [v for v, m in zip(values, mask, strict=True) if m] if isinstance(values, list) else values[mask]


def slice_masks(paths: FactoryPaths, case: str, row_ids: list[str]) -> dict[str, np.ndarray]:
    """Each contract slice's membership on the evaluated rows, from its definition."""
    if case == "forecast_demo":
        cal = acceptance_frame(paths, case, ["row_id", "hr", "workingday"]).set_index("row_id").loc[row_ids]
        hr = cal["hr"].to_numpy()
        ranges = {
            "night": (0, 5),
            "morning_peak": (6, 9),
            "daytime": (10, 15),
            "evening_peak": (16, 19),
            "late": (20, 23),
        }
        out = {k: (hr >= lo) & (hr <= hi) for k, (lo, hi) in ranges.items()}
        return out | {"weekend": cal["workingday"].to_numpy() == 0}
    if case == "nlp_demo":
        texts = acceptance_frame(paths, case, ["row_id", "text"]).set_index("row_id").loc[row_ids, "text"]
        n = np.asarray([len(t) for t in texts])
        return {"short": n < 50, "medium": (n >= 50) & (n < 150), "long": n >= 150}
    if case == "vision_demo":
        y = truth(paths, case, row_ids).values
        return {f"class_{k}": y == k for k in range(VISION_CLASSES)}
    if case == "recommendation_demo":
        train = set(split_frame(paths, case, "train", ["CustomerID"])["CustomerID"].astype(str))
        lines = acceptance_frame(paths, case, ["InvoiceNo", "CustomerID"])
        customer = lines.groupby(lines["InvoiceNo"].astype(str))["CustomerID"].first().astype(str)
        known = np.asarray([customer[r] in train for r in row_ids])
        return {"known_customers": known, "cold_start": ~known}
    assert case == "fraud_demo"
    cols = ["row_id", "tx_time", "customer_id", "amount"]
    visible = pd.concat(
        [split_frame(paths, case, s, cols) for s in ("train", "dev")] + [acceptance_frame(paths, case, cols)],
        ignore_index=True,
    )
    times = {c: np.sort(g["tx_time"].to_numpy()) for c, g in visible.groupby("customer_id")}
    acc = visible.assign(row_id=visible["row_id"].astype(str)).set_index("row_id").loc[row_ids]
    prior = np.asarray(
        [
            np.searchsorted(times[c], t, side="left")
            for c, t in zip(acc["customer_id"], acc["tx_time"].to_numpy(), strict=True)
        ]
    )
    cut = float(
        np.quantile(split_frame(paths, case, "train", ["amount"])["amount"].to_numpy(dtype=float), 0.9)
    )
    return {"new_customers": prior < 5, "high_amount": acc["amount"].to_numpy(dtype=float) >= cut}


def check_value(got: float | None, want: float | None, what: str) -> None:
    if want is None:
        assert got is None, what
    else:
        assert got is not None and got == pytest.approx(want, abs=1e-9), what


def case_notes(paths: FactoryPaths, t: m3.Trained, report: EvaluationReport, row_ids: list[str]) -> None:
    """The case-specific notes of the G04 adapter, with the counts recomputed from the files."""
    case = t.case
    if case == "fraud_demo":
        (requests,) = notes(report, "requests")
        assert requests.startswith(
            f"note: requests: {len(row_ids)} acceptance transactions with the 30-day history"
        )
        cap = load_candidate(paths, report.candidate).inference_config["daily_review_cap"]
        assert isinstance(cap, int)
        days = truth(paths, case, row_ids).days
        assert days is not None
        n_days = len(set(days))
        (proposal,) = notes(report, "frozen_proposal")
        # the cap the note names is the frozen one, which the recomputed metric used (checked by the test)
        assert f"daily_review_cap {cap}, a value no human decided" in proposal
        assert (
            f"{cap * n_days} review slots over {n_days} days for {len(row_ids)} acceptance transactions"
            in proposal
        )
    elif case == "forecast_demo":
        flags = acceptance_frame(paths, case, ["target_missing"])["target_missing"]
        (coverage,) = notes(report, "coverage")
        missing, total = int(flags.sum()), len(flags)
        assert missing == len(m3.FORECAST_ACCEPTANCE_GAPS)  # the fixture's missing acceptance hours
        assert coverage.startswith(
            f"note: coverage: {missing} of {total} acceptance hours have no observed target"
        )
        assert coverage.endswith(f"{len(row_ids)} hours are evaluated") and total - missing == len(row_ids)
        assert any("F1–F3 (336 hourly history entries" in r for r in notes(report, "requests"))
    elif case == "recommendation_demo":
        masks = slice_masks(paths, case, row_ids)
        known, cold = int(masks["known_customers"].sum()), int(masks["cold_start"].sum())
        (population,) = notes(report, "population")
        assert population.startswith(
            f"note: population: {len(row_ids)} subjects, each customer's first acceptance basket "
            f"({known} with train-period history, {cold} cold-start)"
        )
        history = pd.concat(
            [split_frame(paths, case, s, ["CustomerID", "InvoiceDate"]) for s in ("train", "dev")]
        )
        lines = acceptance_frame(paths, case, ["InvoiceNo", "InvoiceDate", "CustomerID"])
        per = lines.groupby(lines["InvoiceNo"].astype(str)).agg(
            c=("CustomerID", "first"), at=("InvoiceDate", "min")
        )
        long = sum(
            int(
                (
                    (history["CustomerID"] == per.loc[r, "c"]) & (history["InvoiceDate"] < per.loc[r, "at"])
                ).sum()
            )
            >= RECO_MAX_HISTORY_LINES
            for r in row_ids
        )
        assert long >= 1  # the fixture's customer with more lines than the bound (R1)
        (requests,) = notes(report, "requests")
        assert f"{long} histories hold the most recent {RECO_MAX_HISTORY_LINES} lines" in requests
        train = split_frame(paths, case, "train", ["StockCode"])
        n_items = train["StockCode"].astype(str).nunique()
        assert load_candidate(paths, report.candidate).inference_config["catalog_size"] == n_items
        (catalog,) = notes(report, "catalog")
        assert catalog.startswith(f"note: catalog: catalog_coverage divides by {n_items}, the distinct items")
        data, _ = m3.contracts(paths, case)
        items = basket_items(paths, data.label.column)
        known_items = set(train["StockCode"].astype(str))
        total = sum(len(items[r]) for r in row_ids)
        outside = sum(len(items[r] - known_items) for r in row_ids)
        (coverage,) = notes(report, "coverage")
        assert coverage.startswith(f"note: coverage: {outside} of {total} relevant items")
    # vision and nlp have no adapter notes: their case-specific part is the slices (checked by the test)


# ----------------------------------------------------------------------------- U07-S1


@pytest.mark.parametrize("case", m3.CASES)
def test_each_case_is_evaluated_end_to_end(
    case: str, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    t = m3.copy_project(m3.shared_trained(tmp_path_factory, case), tmp_path)
    paths = t.paths
    _data, evaluation = m3.contracts(paths, case)
    adapter = adapter_for(case)

    # D02 wrote the operator's acceptance area; both candidates were trained with the split listing it
    acc = m3.acceptance_file(paths, case)
    assert acc.is_file() and acc.is_relative_to(paths.operator / "acceptance" / case)
    listed = [acc, *adapter.history_files(paths)]
    for digest in (t.baseline, t.comparison):
        man = load_candidate(paths, digest)
        assert man.case == case
        files = {f.path: f.digest for f in split_manifest(paths, man.split_manifest).files}
        for p in listed:
            assert files.get(p.relative_to(paths.factory).as_posix()) == digest_file(p), p.name

    # the real G02 intake admits the baseline (initial evaluation) and the comparison (against it)
    rid = f"req-u07-{case}"
    adm_base = submit(paths, t.baseline, request_id=rid)
    assert adm_base.created and adm_base.record.state == "admitted" and adm_base.record.baseline is None
    first = run_acceptance(paths, t.baseline, request_id=rid)
    assert (first.intake_id, first.resent, first.holdout_seq) == (adm_base.record.intake_id, False, 1)
    adm_cmp = submit(paths, t.comparison, request_id=rid, baseline=t.baseline)
    assert adm_cmp.created and adm_cmp.record.baseline == t.baseline
    assert adm_cmp.record.holdout == adm_base.record.holdout and adm_cmp.record.holdout_seq == 2
    second = run_acceptance(paths, t.comparison, request_id=rid, baseline=t.baseline)
    assert (second.intake_id, second.resent) == (adm_cmp.record.intake_id, False)
    again = run_acceptance(paths, t.baseline, request_id=rid)  # a resend: no second query
    assert again.resent and again.report_digest == first.report_digest

    # reports are stored, loadable and current evidence (default loader and evaluator source)
    with Ledger(paths.control_db) as led:
        records = {r.intake_id: r for r in Intake(led).records()}
    for res in (first, second):
        assert report_path(paths, res.report_digest).is_file()
        assert load_report(paths, res.report_digest) == res.report
        assert evidence_problems(paths, res.report_digest) == []
        rec = records[res.intake_id]
        assert rec.state == "completed" and rec.report == res.report_digest
        assert rec.outcome is not None and rec.outcome["loader_default"] is True
        assert not any(r.startswith("test_hook:") for r in res.report.reasons)
        assert res.report.data_manifest == load_candidate(paths, res.report.candidate).split_manifest
        # the holdout use the report states is the intake's record of it
        (use,) = [hit.groups() for r in res.report.reasons if (hit := HOLDOUT_USE.match(r))]
        assert (int(use[0]), int(use[1]), use[2]) == (
            rec.holdout_seq,
            int(rec.inputs["max_per_holdout"]),
            rec.holdout,
        )
        assert int(use[1]) == evaluation.max_candidates_per_holdout
    assert (first.report.candidate, first.report.baseline_candidate) == (t.baseline, None)
    assert (second.report.candidate, second.report.baseline_candidate) == (t.comparison, t.baseline)

    # the evaluated population is the one the acceptance file defines (counted here, not by the adapter)
    inputs = m3.trusted_inputs(paths, case)
    row_ids = [str(r) for r in inputs.row_ids]
    population_ok = sorted(row_ids) == expected_population(paths, case) and len(set(row_ids)) == len(row_ids)
    assert population_ok and row_ids

    # candidate and baseline were scored on those rows, each by its own frozen model
    cand = read_predictions(paths, case, second.report.predictions)
    base_digest = baseline_predictions(second.report)
    base = read_predictions(paths, case, base_digest)
    same_rows = cand["row_id"].astype(str).tolist() == base["row_id"].astype(str).tolist() == row_ids
    assert same_rows
    assert base_digest == first.report.predictions  # the same frozen baseline, scored again, identically
    assert set(cand.columns) == set(base.columns) == {"row_id", adapter.prediction_column}
    p_cand, p_base = prediction_values(case, cand), prediction_values(case, base)
    assert base_digest != second.report.predictions
    assert (
        sum(
            a != b if case == "recommendation_demo" else bool(a != b)
            for a, b in zip(p_cand, p_base, strict=True)
        )
        > 0
    )
    positions = m3.rescore_positions(len(row_ids), 256)
    sample = [dict(inputs.records[i]) for i in positions]
    for digest, stored in ((t.comparison, p_cand), (t.baseline, p_base)):
        again_scored = m3.rescore(paths, case, digest, sample)
        stored_sample = [stored[i] for i in positions]
        if case == "recommendation_demo":
            agree = [list(a) for a in again_scored] == stored_sample
        else:
            agree = bool(np.array_equal(np.asarray(again_scored), np.asarray(stored_sample)))
        assert agree, (case, digest == t.comparison, len(positions))

    # every metric, `.baseline` and `.delta`: recomputed from the stored predictions, the labels and the
    # parameters each candidate froze (not those the evaluator says it used)
    y = truth(paths, case, row_ids)
    specs = [evaluation.primary_metric, *evaluation.secondary_metrics]
    names = [s.name for s in specs]
    params = {t.comparison: frozen_params(paths, t.comparison), t.baseline: frozen_params(paths, t.baseline)}
    want_cand = {n: metric_value(n, y.values, p_cand, params[t.comparison], y.days) for n in names}
    want_base = {n: metric_value(n, y.values, p_base, params[t.baseline], y.days) for n in names}
    m_first = {m.name: m for m in first.report.metrics}
    m_second = {m.name: m for m in second.report.metrics}
    assert set(m_first) == set(names)
    assert set(m_second) == {f"{n}{s}" for n in names for s in ("", ".baseline", ".delta")}
    for m in (*first.report.metrics, *second.report.metrics):
        assert m.value is not None and math.isfinite(m.value) and m.n == len(row_ids), m.name
    for spec in specs:
        n = spec.name
        check_value(m_first[n].value, want_base[n], f"{n} (baseline report)")
        check_value(m_second[n].value, want_cand[n], n)
        check_value(m_second[f"{n}.baseline"].value, want_base[n], f"{n}.baseline")
        sign = 1.0 if spec.direction == "maximize" else -1.0
        cand_v, base_v = want_cand[n], want_base[n]
        assert cand_v is not None and base_v is not None, n
        check_value(m_second[f"{n}.delta"].value, sign * (cand_v - base_v), f"{n}.delta")

    # thresholds are undecided: inconclusive, naming exactly the unknown contract items
    for report, update in ((first.report, False), (second.report, True)):
        want = unknown_items(evaluation, update=update)
        assert want and report.verdict == "inconclusive"
        assert pending_items(report) == want
        assert all(
            "owner evaluation_owner" in r for r in report.reasons if r.startswith("threshold_pending:")
        )
        assert not codes(report.reasons) & DECIDED
        assert "recomputed" in codes(report.reasons) and report.isolation == "native_logical"

    # slices of both reports: membership from the definitions, values recomputed on the slice rows
    masks = slice_masks(paths, case, row_ids)
    metric = SLICE_METRIC.get(case, evaluation.primary_metric.name)
    assert set(masks) == {s.name for s in evaluation.slices}
    defined = 0
    for report, models in ((first.report, (t.baseline,)), (second.report, (t.comparison, t.baseline))):
        got = {s.name: s for s in report.slices}
        assert set(got) == set(masks)
        for name, mask in masks.items():
            assert mask.any(), (case, name)  # no slice is empty on this fixture
            sl = got[name]
            assert sl.verdict == "inconclusive"
            assert [m.name for m in sl.metrics] == [metric, f"{metric}.baseline"][: len(models)]
            for m, digest in zip(sl.metrics, models, strict=True):
                values = p_cand if digest == t.comparison else p_base
                days = None if y.days is None else y.days[mask]
                want_v = metric_value(
                    metric, subset(y.values, mask), subset(values, mask), params[digest], days
                )
                assert m.n == int(mask.sum()), (name, m.name)
                check_value(m.value, want_v, f"slice {name} {m.name}")
                defined += want_v is not None
    assert defined > 0

    # the case-specific notes (catalog, frozen proposal, coverage, population, requests)
    for report in (first.report, second.report):
        case_notes(paths, t, report, row_ids)


# ----------------------------------------------------------------------------- U07-S2


def fraud_boundaries(paths: FactoryPaths) -> dict[str, int]:
    """Pairs in the fixture's transactions that sit on the H1/H2 boundaries (counted from the files)."""
    cols = ["transaction_id", "tx_time", "customer_id"]
    tx = pd.concat(
        [split_frame(paths, "fraud_demo", s, cols) for s in ("train", "dev")]
        + [acceptance_frame(paths, "fraud_demo", cols)],
        ignore_index=True,
    )
    window, us = pd.Timedelta(days=FRAUD_HISTORY_DAYS), pd.Timedelta(microseconds=1)
    times = {c: set(g["tx_time"]) for c, g in tx.groupby("customer_id")}
    events = pd.concat(
        [
            split_frame(paths, "fraud_demo", f"{s}_label_events", ["transaction_id", "observed_at"])
            for s in ("train", "dev")
        ]
        + [
            pd.read_parquet(
                m3.acceptance_file(paths, "fraud_demo").parent / "acceptance_label_events.parquet"
            )
        ],
        ignore_index=True,
    )
    owner = tx.set_index("transaction_id")["customer_id"]
    obs = [(owner[i], o) for i, o in zip(events["transaction_id"], events["observed_at"], strict=True)]
    return {
        "entries exactly 30 days before a request (H1, included)": sum(
            (t + window) in times[c] for c, t in zip(tx["customer_id"], tx["tx_time"], strict=True)
        ),
        "transactions 30 days + 1µs before a request (H1, excluded)": sum(
            (t + window + us) in times[c] for c, t in zip(tx["customer_id"], tx["tx_time"], strict=True)
        ),
        "labels observed exactly at a request time (H2, used)": sum(o in times[c] for c, o in obs),
        "labels observed 1µs after a request time (H2, not used)": sum((o - us) in times[c] for c, o in obs),
        "transactions sharing an instant with another of their customer (H3 ties)": int(
            tx.duplicated(["customer_id", "tx_time"], keep=False).sum()
        ),
    }


def exercised(
    case: str, paths: FactoryPaths, views: dict[str, tuple[m3.Requests, m3.Requests]]
) -> dict[str, int]:
    """Counts showing that the compared requests reach the rules' branches (not only the easy path)."""
    acc, dev = views["acceptance"][1], views["dev"][1]
    if case == "fraud_demo":
        out = fraud_boundaries(paths)
        for view, reqs in (("acceptance", acc), ("dev", dev)):
            entries = [
                (parse_time(r["tx_time"]), e)
                for r in reqs.values()
                for f in ("customer_history", "terminal_history")
                for e in r[f]
            ]
            window = pd.Timedelta(days=FRAUD_HISTORY_DAYS)
            out[f"{view}: entries with an observed label (H2)"] = sum(
                e["label"] is not None for _, e in entries
            )
            out[f"{view}: entries whose label is not observed yet (H2)"] = sum(
                e["label"] is None for _, e in entries
            )
            out[f"{view}: entries on the window's lower bound (H1)"] = sum(
                t - parse_time(e["tx_time"]) == window for t, e in entries
            )
        out["acceptance: labels observed at the request time (H2)"] = sum(
            e["label_observed_at"] is not None
            and parse_time(e["label_observed_at"]) == parse_time(r["tx_time"])
            for r in acc.values()
            for f in ("customer_history", "terminal_history")
            for e in r[f]
        )
        return out
    if case == "forecast_demo":
        return {
            f"null history hours of the {view} requests (F2)": sum(
                e["cnt"] is None for r in reqs.values() for e in r["history"]
            )
            for view, reqs in (("acceptance", acc), ("dev", dev))
        }
    if case == "recommendation_demo":
        out = {}
        for view, reqs in (("acceptance", acc), ("dev", dev)):
            values = list(reqs.values())
            out[f"{view}: requests without history (R3)"] = sum(not r["history"] for r in values)
            out[f"{view}: requests with history (R1)"] = sum(bool(r["history"]) for r in values)
            out[f"{view}: histories cut to the most recent {RECO_MAX_HISTORY_LINES} lines (R1)"] = sum(
                len(r["history"]) == RECO_MAX_HISTORY_LINES for r in values
            )
            out[f"{view}: histories with two invoices at one invoice_date (R1 order)"] = sum(
                any(
                    n > 1
                    for n in Counter(
                        d for d, _ in {(e["invoice_date"], e["invoice_no"]) for e in r["history"]}
                    ).values()
                )
                for r in values
            )
        dev_lines = split_frame(paths, case, "dev", ["InvoiceNo", "InvoiceDate", "CustomerID"])
        at_as_of = 0
        for r in dev.values():  # another dev invoice of the subject's customer at exactly as_of (R1: `<`)
            same = dev_lines[
                (dev_lines["CustomerID"].astype(str) == r["customer_id"])
                & (dev_lines["InvoiceDate"] == parse_time(r["as_of"]))
            ]
            at_as_of += same["InvoiceNo"].nunique() > 1
        out["dev: subjects with a second invoice at their as_of (R1 strict, subject tie-break)"] = at_as_of
        return out
    if case == "nlp_demo":
        out = {}
        for view, reqs in (("acceptance", acc), ("dev", dev)):
            texts = [r["text"] for r in reqs.values()]
            out[f"{view}: texts with leading/trailing whitespace"] = sum(x != x.strip() for x in texts)
            out[f"{view}: texts with repeated whitespace"] = sum(
                " ".join(x.split()) != x.strip() for x in texts
            )
            out[f"{view}: texts NFKC changes"] = sum(unicodedata.normalize("NFKC", x) != x for x in texts)
        return out
    return {"acceptance requests": len(acc), "dev requests": len(dev)}


@pytest.mark.parametrize("case", m3.CASES)
def test_agent_and_trusted_builders_agree(case: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    t = m3.shared_trained(tmp_path_factory, case)
    paths = t.paths
    views = m3.request_views(paths, case)
    problems: list[str] = []
    for view, (agent, trusted) in views.items():
        assert trusted and agent, (case, view)
        only_agent, only_trusted = len(set(agent) - set(trusted)), len(set(trusted) - set(agent))
        if only_agent or only_trusted:
            problems.append(
                f"{view}: {only_agent} rows only on the agent side, {only_trusted} only on the trusted side"
            )
        common = sorted(set(agent) & set(trusted))
        same = sum(canonical_bytes(agent[k]) == canonical_bytes(trusted[k]) for k in common)
        if same != len(common):
            fields = Counter(f for k in common for f in m3.differing_fields(agent[k], trusted[k]))
            nulls = {
                f: (
                    m3.null_counts({k: agent[k] for k in common}, f),
                    m3.null_counts({k: trusted[k] for k in common}, f),
                )
                for f in fields
            }
            problems.append(
                f"{view}: {len(common) - same} of {len(common)} requests differ; "
                f"differing fields {dict(fields)}; null values (agent, trusted) {nulls}"
            )
    # the acceptance view's population is the acceptance file's (fraud: every acceptance transaction)
    assert sorted(views["acceptance"][1]) == expected_population(paths, case)

    # the compared requests exercise the history rules (counts on the files and the trusted requests)
    for name, count in exercised(case, paths, views).items():
        assert count > 0, (case, name)

    if case == "vision_demo":  # the PNG bytes agree; the decoded pixels are also the stored images
        for view, (ids, images) in (
            ("acceptance", m3.acceptance_images(paths)),
            ("dev", m3.split_images(paths, "dev")),
        ):
            agent, trusted = views[view]
            for side in (agent, trusted):
                decoded = [m3.decode_png(side[r]["image_png"]) for r in ids]
                assert all(head == (VISION_SIZE, VISION_SIZE, 8, 0) for head, _ in decoded), view
                same_pixels = all(
                    np.array_equal(px, img) for (_, px), img in zip(decoded, images, strict=True)
                )
                assert same_pixels, view

    if problems:
        pytest.fail(
            f"{case}: the agent-side and trusted request builders disagree "
            "(docs/dev/adr/0041-m3-end-to-end.md): " + " | ".join(problems),
            pytrace=False,
        )


# ----------------------------------------------------------------------------- U07-S3


@pytest.mark.parametrize("case", m3.ALL_CASES)
def test_smoke_runs_for_all_six_cases(case: str, tmp_path: Path) -> None:
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(REPO), "TMPDIR": str(tmp_path)}
    out = subprocess.run(
        m3.smoke_command(case), cwd=REPO, env=env, capture_output=True, text=True, timeout=600
    )
    assert out.returncode == 0, out.stderr[-3000:]
    report = json.loads(out.stdout[out.stdout.index("{") :])
    assert report["case"] == case and "not performance evidence" in report["data"]
    assert set(report["models"]) == set(case_module(case).MODELS)
    for model in report["models"].values():
        assert model["candidate"].startswith("sha256:") and isinstance(model["model_version"], int)
        assert model["predicted"] > 0
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("mlops-factory-smoke-")]  # removed


def test_an_empty_holdout_is_refused_before_a_slot_is_used(tmp_path: Path) -> None:
    """Review of U07: the default forecast fixture ends inside dev, so its acceptance split has no
    rows. Admission refuses it (`acceptance_data`) before any intake record — and so before a
    holdout slot — is created (it used to be admitted as seq 1 with 0 rows and refused later)."""
    from mlops_factory.evaluation.intake import EvaluationRefused

    mod = m3.project_module("forecast_demo")
    root = mod.make_project(tmp_path)  # default hours: no acceptance hours
    mod.stage_inputs(root)
    store = mod.local_store(root)
    mod.train(root, store)
    digest = (
        case_module("forecast_demo", "candidate")
        .freeze_candidate(
            root, "baseline", store, request_id="req-u07-empty", budget_reservation_id="res-u07-empty"
        )
        .digest
    )
    paths = FactoryPaths(root)
    with pytest.raises(EvaluationRefused) as refused:
        submit(paths, digest, request_id="req-u07-empty")
    assert refused.value.reason == "acceptance_data" and "no evaluable rows" in str(refused.value)
    with Ledger(paths.control_db) as led:
        assert Intake(led).records(request_id="req-u07-empty") == []
