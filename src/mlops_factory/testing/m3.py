"""Helpers of the M3 end-to-end test (U07, `tests/integration/test_m3_cases.py`, ADR-0041).

Projects. For each of the five M3 cases, `trained(case, base)` builds the case's own temporary
project with its testing builder (`mlops_factory.testing.<case>`: synthetic fixture data split by the
real D02 `build_case`, which also writes the operator's acceptance area), runs validate/split/features
and training in-process, and freezes two models with the case's `freeze_candidate`: the baseline
model and the comparison model (`MODELS`). Fixture choices that differ from the case builders'
defaults (`make_project`, ADR-0041): forecast covers the acceptance period (with a few acceptance
hours missing); every recommendation invoice names one Country; and crafted rows put the rules'
boundaries into the data (fraud H1–H3 instants, recommendation R1/R3/R4 and subject ties, nlp texts
with spaces and NFKC-changing characters). Structure checks only: the fixture numbers are never
performance evidence. `shared_trained` builds each case once per test
session (pytest-xdist workers share it under a file lock); `copy_project` gives a test its own copy
before it writes to the intake ledger or the report store.

Requests of both sides (`request_views`), keyed by row id (recommendation: by subject):
- `acceptance`: the trusted side is the case's acceptance adapter on the operator's acceptance file
  and the split files (`evaluation/case_adapters.py` + `evaluation/builders.py`, G04), i.e. exactly
  the requests the acceptance evaluation sends; the agent side is the case package's builder
  (`cases/<case>/{requests,builder}.py`, U02–U06) given the same files (recommendation: the agent's
  own subject selection, `data.dev_subjects`, on the acceptance lines);
- `dev`: the agent side is the case's testing helper (`dev_requests`, the requests whose predictions
  the smoke compares with the dev prediction files) or its builder on the dev split; the trusted side
  is `evaluation/builders.py` called with the dev rows as targets and train+dev as the visible data.

`rescore` loads a frozen candidate again through the serving loader (independently of the evaluator)
so that the test can compare its outputs with the stored acceptance predictions.

Nothing here prints rows, texts, images, items or labels; comparisons report field names and counts.
"""

from __future__ import annotations

import base64
import functools
import importlib
import json
import os
import shutil
import tempfile
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
from filelock import FileLock

from mlops_factory import caseids
from mlops_factory.caseids import CaseTable
from mlops_factory.paths import FactoryPaths

ALL_CASES: tuple[str, ...] = caseids.active_case_ids()
CASES: tuple[str, ...] = tuple(c for c in ALL_CASES if c != caseids.active("anomaly_demo"))  # all but anomaly
# (baseline model, comparison model) per case: keys of the case's `MODELS`
MODELS: dict[str, tuple[str, str]] = {
    "fraud_demo": ("baseline", "hgb"),
    "forecast_demo": ("baseline", "hgb"),
    "recommendation_demo": ("baseline", "item-cosine"),
    "vision_demo": ("baseline", "cnn"),
    "nlp_demo": ("tfidf", "minilm"),
}
TEMPLATE_FILE = "u07-trained.json"
FORECAST_ACCEPTANCE_DAYS = 35  # >= the contract's 30 day blocks: inconclusive only for the thresholds
# acceptance hours without a row: targets the evaluator must count as missing (never impute), and
# null history entries of the later acceptance requests (F2)
FORECAST_ACCEPTANCE_GAPS = tuple(
    pd.Timestamp(t) for t in ("2012-09-03 08:00", "2012-09-10 17:00", "2012-09-10 18:00", "2012-09-20 03:00")
)
Requests = dict[str, dict[str, Any]]


def project_module(case: str) -> ModuleType:
    """`mlops_factory.testing.<case>` (the case's temporary-project builder)."""
    return importlib.import_module(f"mlops_factory.testing.{case}")


# ----------------------------------------------------------------------------- projects


@dataclass(frozen=True)
class Trained:
    """A temporary project with a frozen baseline and comparison candidate of one case."""

    case: str
    root: Path
    baseline: str  # candidate digest
    comparison: str  # candidate digest
    models: tuple[str, str]  # the model keys frozen as (baseline, comparison)

    @property
    def paths(self) -> FactoryPaths:
        return FactoryPaths(self.root)


def forecast_hours() -> int:
    """Fixture hours from `testing.forecast.START` to `FORECAST_ACCEPTANCE_DAYS` days after the data
    contract's `dev_end`. The case builder's default (91 days) ends inside the dev period, which
    leaves the acceptance split empty (the trusted adapter refuses it: no observed target hour)."""
    from mlops_factory.contracts.contracts import DataContract, SplitSpec
    from mlops_factory.contracts.registry import load_document

    mod = project_module("forecast_demo")
    doc = load_document(mod.ROOT / "contracts" / "cases" / "forecast_demo" / "data.yaml", expect=DataContract)
    assert isinstance(doc, DataContract)
    split = doc.split
    assert isinstance(split, SplitSpec) and split.cutoffs is not None
    dev_end = pd.Timestamp(split.cutoffs["dev_end"]).tz_localize(None)
    return int((dev_end - mod.START) / pd.Timedelta(hours=1)) + FORECAST_ACCEPTANCE_DAYS * 24


def single_country_invoices(lines: pd.DataFrame) -> pd.DataFrame:
    """The lines with every invoice's Country set to the Country of its first line. The generic
    fixture (`testing.fixtures.recommendation`) draws a Country per line, so an invoice can name two
    countries. Since R4 neither builder reads the predicted basket's Country, so this only keeps the
    fixture realistic (one Country per invoice, as in the real Online Retail data's design)."""
    out = lines.copy()
    out["Country"] = out.groupby("InvoiceNo", sort=False)["Country"].transform("first")
    return out


def _forecast_project(base: Path) -> Path:
    """`testing.forecast.make_project` over `forecast_hours()`, with `FORECAST_ACCEPTANCE_GAPS` removed
    as well (its `make_project` has no `drop` parameter; its own `fixture_hours` takes one)."""
    mod = project_module("forecast_demo")
    drop = (*mod.TRAIN_GAPS, *mod.WEEK_BOUNDARY_GAP, *FORECAST_ACCEPTANCE_GAPS)
    with mock.patch.object(mod, "fixture_hours", functools.partial(mod.fixture_hours, drop=drop)):
        root: Path = mod.make_project(base, hours=forecast_hours())
    return root


# ----------------------------------------------------------------------------- crafted rows (review of U07)
#
# Rows added to the case fixtures so that both builders and the evaluator reach the rules' boundary
# branches (not only the easy path). Synthetic: new pseudonymous ids, no real data.

_US = pd.Timedelta(microseconds=1)
FRAUD_WINDOW = pd.Timedelta(days=30)  # interfaces.cases.FRAUD_HISTORY_DAYS (checked by the test)
FRAUD_A1 = pd.Timestamp("2026-02-20 10:00:00", tz="UTC")  # an acceptance request of customer c9001
FRAUD_D1 = pd.Timestamp("2026-02-07 12:00:00", tz="UTC")  # a dev request of customer c9002


def _fraud_crafted() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(transactions, label events). The fixture's 60 days are split 36/12/12 by day (train to
    2026-02-05, dev 2026-02-06..17, acceptance 2026-02-18..03-01); every crafted time is on one of
    those days, so the day boundaries do not move.

    - H1 window: an entry exactly 30 days before a request (included) and one 30 days + 1µs before
      (excluded), for an acceptance request (c9001, `FRAUD_A1`) and a dev request (c9002, `FRAUD_D1`);
    - H2/H3 labels as of `FRAUD_A1`: observed exactly at the request time (used), 1µs later (null), a
      correction observed 1µs later (the earlier version is used) and one observed exactly then (used);
    - H3 ties: two transactions of one customer at the same instant (neither is the other's history;
      ordered by transaction id in a later request), in the acceptance (c9003) and dev (c9004) period;
    - new customers (c9001–c9004, terminal t9001) with fewer than 5 prior transactions, some of them
      fraud, so the `new_customers` slice has rows with both classes."""
    t = pd.Timestamp
    a1, d1 = FRAUD_A1, FRAUD_D1
    rows = [
        # id, time, customer, amount, is_fraud
        ("tx9000001", a1 - FRAUD_WINDOW - _US, "c9001", 12.5, 0),
        ("tx9000002", a1 - FRAUD_WINDOW, "c9001", 13.0, 0),
        ("tx9000003", t("2026-02-18 08:00", tz="UTC"), "c9001", 410.0, 1),
        ("tx9000004", t("2026-02-18 09:00", tz="UTC"), "c9001", 15.0, 0),
        ("tx9000005", t("2026-02-18 11:00", tz="UTC"), "c9001", 390.0, 1),
        ("tx9000006", t("2026-02-18 12:00", tz="UTC"), "c9001", 16.0, 0),
        ("tx9000007", a1, "c9001", 17.5, 0),
        ("tx9000008", t("2026-02-22 10:00", tz="UTC"), "c9001", 18.0, 0),
        ("tx9000011", d1 - FRAUD_WINDOW - _US, "c9002", 21.0, 0),
        ("tx9000012", d1 - FRAUD_WINDOW, "c9002", 22.0, 0),
        ("tx9000013", d1, "c9002", 23.0, 0),
        ("tx9000014", t("2026-02-25 15:00", tz="UTC"), "c9002", 520.0, 1),
        ("tx9000031", t("2026-02-21 14:00", tz="UTC"), "c9003", 610.0, 1),
        ("tx9000030", t("2026-02-21 14:00", tz="UTC"), "c9003", 31.0, 0),
        ("tx9000032", t("2026-02-21 15:00", tz="UTC"), "c9003", 32.0, 0),
        ("tx9000041", t("2026-02-10 09:00", tz="UTC"), "c9004", 41.0, 0),
        ("tx9000040", t("2026-02-10 09:00", tz="UTC"), "c9004", 40.0, 0),
        ("tx9000042", t("2026-02-10 10:00", tz="UTC"), "c9004", 42.0, 0),
    ]
    tx = [
        {
            "transaction_id": i,
            "tx_time": when,
            "customer_id": c,
            "terminal_id": "t9001",
            "amount": amount,
            "is_fraud": fraud,
            "fraud_scenario": "account_takeover" if fraud else "none",
        }
        for i, when, c, amount, fraud in rows
    ]
    week = pd.Timedelta(days=7)
    events = [
        # id, label, observed_at, version
        ("tx9000001", 0, a1 - FRAUD_WINDOW - _US + week, 1),
        ("tx9000002", 0, a1 - FRAUD_WINDOW + week, 1),
        ("tx9000003", 1, a1, 1),  # observed exactly at the request time: used
        ("tx9000004", 0, a1 + _US, 1),  # observed 1µs after the request: null
        ("tx9000005", 0, t("2026-02-19 00:00", tz="UTC"), 1),
        ("tx9000005", 1, a1 + _US, 2),  # a correction 1µs after the request: version 1 is used
        ("tx9000006", 1, t("2026-02-19 00:00", tz="UTC"), 1),
        ("tx9000006", 0, a1, 2),  # a correction exactly at the request time: version 2 is used
        ("tx9000011", 0, d1 - FRAUD_WINDOW - _US + week, 1),
        ("tx9000012", 0, d1 - FRAUD_WINDOW + week, 1),
        ("tx9000030", 0, t("2026-02-21 14:30", tz="UTC"), 1),
        ("tx9000040", 0, t("2026-02-10 09:30", tz="UTC"), 1),
    ]
    ev = [
        {
            "transaction_id": i,
            "label": label,
            "observed_at": when,
            "version": v,
            "corrects": None if v == 1 else f"{i}/v{v - 1}",
        }
        for i, label, when, v in events
    ]
    return tx, ev


def with_fraud_boundaries(tx: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A `testing.fraud` replay transform appending `_fraud_crafted` (label metadata kept consistent:
    `label_available_at` = first observation, `label_never_arrives` when there is none)."""
    rows, events = _fraud_crafted()
    ev = pd.concat([labels, pd.DataFrame(events)], ignore_index=True)
    add = pd.DataFrame(rows)
    first = ev.sort_values(["transaction_id", "version"]).groupby("transaction_id")["observed_at"].first()
    add["label_available_at"] = add["transaction_id"].map(first)
    add["label_never_arrives"] = add["label_available_at"].isna()
    out = pd.concat([tx, add.loc[:, list(tx.columns)]], ignore_index=True)
    out = out.sort_values(["tx_time", "transaction_id"], kind="mergesort").reset_index(drop=True)
    return out, ev.loc[:, list(labels.columns)]


with_fraud_boundaries.__name__ = "u07_boundaries"


def _reco_line(inv: str, code: str, when: str, cust: str, country: str, qty: int = 1) -> dict[str, Any]:
    return {
        "InvoiceNo": inv,
        "StockCode": code,
        "Description": f"ITEM {code}",
        "Quantity": qty,
        "InvoiceDate": pd.Timestamp(when),
        "UnitPrice": 1.25,
        "CustomerID": cust,
        "Country": country,
    }


RECO_HEAVY = "14990"  # more train lines than RECO_MAX_HISTORY_LINES (R1: the most recent ones are kept)
RECO_TIE = "14991"  # two train invoices at one InvoiceDate, the larger number first in the file (R1 order)
RECO_AT_AS_OF = "14992"  # a second invoice at the subject's own as_of (R1: `< as_of`; subject tie-break)
RECO_NEW = "14993"  # only an acceptance basket: no history at all (R3, country null by R4)


def recommendation_crafted() -> pd.DataFrame:
    """Lines appended to the recommendation fixture (train < 2011-09-01 <= dev < 2011-11-01 <=
    acceptance). Each invoice names one Country; codes are train-catalog items."""
    from mlops_factory.interfaces.cases import RECO_MAX_HISTORY_LINES

    lines: list[dict[str, Any]] = []
    start = pd.Timestamp("2010-12-02 09:00")
    per_invoice = 5
    for i in range(RECO_MAX_HISTORY_LINES // per_invoice + 1):  # 5,005 lines: 5 more than the bound
        when = str(start + pd.Timedelta(hours=4 * i))
        lines += [
            _reco_line(
                f"{700000 + i}", f"{20000 + (per_invoice * i + j) % 40}", when, RECO_HEAVY, "United Kingdom"
            )
            for j in range(per_invoice)
        ]
    lines += [
        _reco_line("702000", c, "2011-09-05 10:00", RECO_HEAVY, "United Kingdom") for c in ("20001", "20002")
    ]
    lines += [
        _reco_line("702001", c, "2011-11-05 10:00", RECO_HEAVY, "United Kingdom") for c in ("20003", "20004")
    ]
    # R1 order: invoice 710002 is written before 710001; both at 2011-03-10 10:00
    lines += [_reco_line("710002", c, "2011-03-10 10:00", RECO_TIE, "Germany") for c in ("20010", "20011")]
    lines += [_reco_line("710001", c, "2011-03-10 10:00", RECO_TIE, "Germany") for c in ("20012", "20013")]
    lines += [_reco_line("710003", c, "2011-09-12 10:00", RECO_TIE, "France") for c in ("20014", "20015")]
    lines += [_reco_line("710004", c, "2011-11-06 10:00", RECO_TIE, "France") for c in ("20016", "20017")]
    # subject tie-break and `< as_of`: 720003 (written first) and 720002 share the dev as_of
    lines += [_reco_line("720001", "20020", "2011-04-01 10:00", RECO_AT_AS_OF, "Spain")]
    lines += [_reco_line("720003", c, "2011-09-15 10:00", RECO_AT_AS_OF, "Spain") for c in ("20021", "20022")]
    lines += [_reco_line("720002", c, "2011-09-15 10:00", RECO_AT_AS_OF, "Spain") for c in ("20023", "20024")]
    lines += [_reco_line("720005", c, "2011-11-08 10:00", RECO_AT_AS_OF, "Spain") for c in ("20025", "20026")]
    lines += [_reco_line("720004", c, "2011-11-08 10:00", RECO_AT_AS_OF, "Spain") for c in ("20027", "20028")]
    lines += [_reco_line("730001", c, "2011-11-20 10:00", RECO_NEW, "Portugal") for c in ("20030", "20031")]
    return pd.DataFrame(lines)


NATO = (
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliett", "kilo",
    "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform",
    "victor", "whiskey", "xray", "yankee", "zulu",
)  # fmt: skip


def nlp_edge_texts() -> list[tuple[str, str]]:
    """(label, text) rows appended to the nlp fixture: every text has leading and trailing spaces,
    repeated inner whitespace (spaces, a no-break space) and characters that NFKC changes (fullwidth
    letters, the "fi" ligature, a circled digit, a superscript). N1 accepts them as they are; a builder
    that strips, collapses or normalises would change the request. No tab or line break (the raw
    format is one `label<TAB>text` line). A distinct word per text keeps the near-duplicate groups
    distinct, so the texts spread over the splits."""
    out: list[tuple[str, str]] = []
    for i, word in enumerate(NATO * 2):
        tag = word + ("" if i < len(NATO) else "y")
        if i % 2:
            out.append(("spam", f"  ＦＲＥＥ ﬁnal prize for {tag}!  call  now ①  "))
        else:
            out.append(("ham", f" see you at the {tag} station  in  ﬁve mins x² "))
    return out


def make_project(case: str, base: Path) -> Path:
    """The case's temporary project (its testing builder) with the fixture choices above."""
    mod = project_module(case)
    root: Path
    if case == "forecast_demo":
        root = _forecast_project(base)
    elif case == "recommendation_demo":
        lines = pd.concat([mod.fixture_lines(), recommendation_crafted()], ignore_index=True)
        root = mod.make_project(base, lines=single_country_invoices(lines))
    elif case == "fraud_demo":
        root = mod.make_project(base, transform=with_fraud_boundaries)
    elif case == "nlp_demo":
        root = mod.make_project(base, extra=nlp_edge_texts())
    else:
        root = mod.make_project(base)
    return Path(root)  # the case modules' `make_project` is reached through an untyped module


def _train(case: str, root: Path, store: Any) -> None:
    mod = project_module(case)
    if case == "vision_demo":  # the transfer model is not compared here; the two compared models suffice
        mod.train(root, store, only=MODELS[case])
    else:
        mod.train(root, store)


def trained(case: str, base: Path) -> Trained:
    """Build, stage, train and freeze the baseline and comparison models of `case` below `base`.

    `tempfile.tempdir` points below `base` meanwhile: `testing.nlp._stand_in_template` (U06) creates
    a `nlp-stand-in-encoder-*` directory with `tempfile.mkdtemp` and never removes it; with the
    ambient TMPDIR it would outlive the test session."""
    from mlops_factory.cases import case_module

    mod = project_module(case)
    scratch = base / "tmp"  # temporary files of the build (e.g. nlp's stand-in encoder template)
    scratch.mkdir(parents=True, exist_ok=True)
    with mock.patch.object(tempfile, "tempdir", str(scratch)):
        root = make_project(case, base)
        mod.stage_inputs(root)
        store = mod.local_store(root)
        _train(case, root, store)
        freeze = case_module(case, "candidate").freeze_candidate
        digests = [
            freeze(
                root, model, store, request_id=f"req-u07-{case}", budget_reservation_id=f"res-u07-{case}"
            ).digest
            for model in MODELS[case]
        ]
    return Trained(case, root, digests[0], digests[1], MODELS[case])


def shared_trained(tmp_path_factory: Any, case: str) -> Trained:
    """`trained(case)` once per test session; pytest-xdist workers share the session's base dir."""
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    dest = shared / f"u07-{case}"
    with FileLock(str(dest) + ".lock"):
        marker = dest / TEMPLATE_FILE
        if not marker.is_file():
            if dest.exists():
                shutil.rmtree(dest)  # an interrupted build
            dest.mkdir(parents=True)
            t = trained(case, dest)
            body = {"root": str(t.root), "baseline": t.baseline, "comparison": t.comparison}
            tmp = dest / f".{TEMPLATE_FILE}.tmp"
            tmp.write_text(json.dumps(body), encoding="utf-8")
            os.replace(tmp, marker)
            return t
    d = json.loads(marker.read_text(encoding="utf-8"))
    return Trained(case, Path(d["root"]), d["baseline"], d["comparison"], MODELS[case])


def copy_project(t: Trained, dest: Path) -> Trained:
    """A private copy of a trained project (the intake ledger, reports and holdout count are its own)."""
    from mlops_factory.control.ledger import Ledger

    root = dest / "proj"
    shutil.copytree(t.root, root, symlinks=True)
    with Ledger(FactoryPaths(root).control_db):
        pass  # migrate once before any writer
    return Trained(t.case, root, t.baseline, t.comparison, t.models)


# ----------------------------------------------------------------------------- files of a project


def split_file(paths: FactoryPaths, case: str, name: str) -> Path:
    return paths.data / "splits" / case / name


def acceptance_file(paths: FactoryPaths, case: str) -> Path:
    from mlops_factory.evaluation.case_adapters import adapter_for

    return adapter_for(case).acceptance_file(paths)


def contracts(paths: FactoryPaths, case: str) -> tuple[Any, Any]:
    """(data contract, evaluation contract) of the project."""
    from mlops_factory.contracts.contracts import DataContract, EvaluationContract
    from mlops_factory.contracts.registry import load_document

    base = paths.root / "contracts" / "cases" / case
    data = load_document(base / "data.yaml", expect=DataContract)
    evaluation = load_document(base / "evaluation.yaml", expect=EvaluationContract)
    assert isinstance(data, DataContract) and isinstance(evaluation, EvaluationContract)
    return data, evaluation


def trusted_inputs(paths: FactoryPaths, case: str) -> Any:
    """The trusted adapter's `AcceptanceInputs` of the project's acceptance rows: built like
    `acceptance._run` does (the acceptance bytes, the declared history files, the contracts)."""
    from mlops_factory.evaluation.case_adapters import adapter_for

    adapter = adapter_for(case)
    data, evaluation = contracts(paths, case)
    history = {p.relative_to(paths.factory).as_posix(): p.read_bytes() for p in adapter.history_files(paths)}
    return adapter.inputs(adapter.read_rows(paths), data, evaluation, history)


def _lines(path: Path, what: str) -> pd.DataFrame:
    """Recommendation lines through the agent's reader (the free-text Description is not read)."""
    from mlops_factory.cases.recommendation_demo import data as dt

    return dt.check_lines(pd.read_parquet(path, columns=list(dt.LINE_COLUMNS)), what)


def acceptance_images(paths: FactoryPaths) -> tuple[list[str], np.ndarray]:
    """(row ids, uint8 images) of the vision acceptance file (the labels are not read)."""
    with np.load(acceptance_file(paths, "vision_demo"), allow_pickle=False) as z:
        return [str(r) for r in z["row_ids"]], np.asarray(z["images"])


def split_images(paths: FactoryPaths, split: str) -> tuple[list[str], np.ndarray]:
    with np.load(split_file(paths, "vision_demo", f"{split}.npz"), allow_pickle=False) as z:
        return [str(r) for r in z["row_ids"]], np.asarray(z["images"])


# ----------------------------------------------------------------------------- acceptance rows


def _fraud_acceptance(paths: FactoryPaths) -> tuple[Requests, Requests]:
    from mlops_factory.cases.fraud_demo import features as ft
    from mlops_factory.cases.fraud_demo.requests import Builder

    trusted = _trusted_acceptance(paths, "fraud_demo")
    acc_dir = acceptance_file(paths, "fraud_demo").parent
    frames = [pd.read_parquet(split_file(paths, "fraud_demo", f"{s}.parquet")) for s in ("train", "dev")]
    frames.append(pd.read_parquet(acc_dir / "acceptance.parquet"))
    cols = list(ft.EVENT_COLUMNS)
    events = [
        pd.read_parquet(split_file(paths, "fraud_demo", f"{s}_label_events.parquet"), columns=cols)
        for s in ("train", "dev")
    ]
    events.append(pd.read_parquet(acc_dir / "acceptance_label_events.parquet", columns=cols))
    history = ft.prepare(ft.concat(frames), pd.concat(events, ignore_index=True))
    builder = Builder(history)
    index = {str(r): i for i, r in enumerate(history.row_id)}
    own = frames[-1]["row_id"].astype(str)  # every acceptance transaction (the agent's own population)
    return {r: builder.request(index[r]) for r in own}, trusted


def _forecast_acceptance(paths: FactoryPaths) -> tuple[Requests, Requests]:
    from mlops_factory.cases.forecast_demo import builder
    from mlops_factory.cases.forecast_demo import features as ft

    trusted = _trusted_acceptance(paths, "forecast_demo")
    frames = [pd.read_parquet(split_file(paths, "forecast_demo", f"{s}.parquet")) for s in ("train", "dev")]
    acc = pd.read_parquet(acceptance_file(paths, "forecast_demo"))
    grid = builder.series([*frames, acc])
    hours = ft.origins(acc)  # the hours whose target was observed (the agent's own selection)
    built = builder.build_requests(grid, hours[ft.TS])
    return dict(zip(hours[ft.ROW_ID].astype(str), built, strict=True)), trusted


def _recommendation_acceptance(paths: FactoryPaths) -> tuple[Requests, Requests]:
    from mlops_factory.cases.recommendation_demo import data as dt
    from mlops_factory.cases.recommendation_demo.requests import RequestBuilder

    trusted = _trusted_acceptance(paths, "recommendation_demo")
    train, dev = (
        _lines(split_file(paths, "recommendation_demo", f"{s}.parquet"), s) for s in ("train", "dev")
    )
    acc = _lines(acceptance_file(paths, "recommendation_demo"), "acceptance")
    subjects = dt.dev_subjects(acc, set(train["CustomerID"].dropna().astype(str))).frame
    b = RequestBuilder(pd.concat([train, dev], ignore_index=True))
    agent = {
        str(inv): b.request(str(c), t)
        for c, inv, t in zip(subjects["customer"], subjects["invoice_no"], subjects["as_of"], strict=True)
    }
    return agent, trusted


def _vision_acceptance(paths: FactoryPaths) -> tuple[Requests, Requests]:
    from mlops_factory.cases.vision_demo.builder import request_records

    ids, images = acceptance_images(paths)
    return dict(zip(ids, request_records(images), strict=True)), _trusted_acceptance(paths, "vision_demo")


def _nlp_acceptance(paths: FactoryPaths) -> tuple[Requests, Requests]:
    from mlops_factory.cases.nlp_demo.builder import build_requests

    frame = pd.read_parquet(acceptance_file(paths, "nlp_demo"), columns=["row_id", "text"])
    agent = dict(zip(frame["row_id"].astype(str), build_requests(frame), strict=True))
    return agent, _trusted_acceptance(paths, "nlp_demo")


def _trusted_acceptance(paths: FactoryPaths, case: str) -> Requests:
    inputs = trusted_inputs(paths, case)
    return {str(r): dict(rec) for r, rec in zip(inputs.row_ids, inputs.records, strict=True)}


# ----------------------------------------------------------------------------- dev rows


def _fraud_dev(paths: FactoryPaths) -> tuple[Requests, Requests]:
    from mlops_factory.evaluation import builders as bd
    from mlops_factory.evaluation.case_adapters import FRAUD_EVENTS, FRAUD_TX
    from mlops_factory.testing import fraud_demo as fraud

    ids, built = fraud.dev_requests(paths.root)
    tx = [
        pd.read_parquet(split_file(paths, "fraud_demo", f"{s}.parquet"), columns=["row_id", *FRAUD_TX])
        for s in ("train", "dev")
    ]
    events = [
        pd.read_parquet(
            split_file(paths, "fraud_demo", f"{s}_label_events.parquet"), columns=list(FRAUD_EVENTS)
        )
        for s in ("train", "dev")
    ]
    req = bd.fraud_requests(
        pd.concat(tx, ignore_index=True),
        pd.concat(events, ignore_index=True),
        tx[1].loc[:, ["row_id", "transaction_id"]],
    )
    return dict(zip(ids, built, strict=True)), dict(zip(req.row_ids, req.records, strict=True))


def _forecast_dev(paths: FactoryPaths) -> tuple[Requests, Requests]:
    from mlops_factory.evaluation import builders as bd
    from mlops_factory.evaluation.case_adapters import FORECAST_OBS
    from mlops_factory.interfaces.cases import FORECAST_CALENDAR
    from mlops_factory.testing import forecast_demo as forecast

    ids, built = forecast.dev_requests(paths.root)
    train, dev = (
        pd.read_parquet(split_file(paths, "forecast_demo", f"{s}.parquet")) for s in ("train", "dev")
    )
    observed = pd.concat([train, dev], ignore_index=True).loc[:, list(FORECAST_OBS)]
    targets = dev.loc[~dev["target_missing"].astype(bool), ["row_id", "ts", *FORECAST_CALENDAR]]
    req = bd.forecast_requests(observed, targets)
    return dict(zip(ids, built, strict=True)), dict(zip(req.row_ids, req.records, strict=True))


def _recommendation_dev(paths: FactoryPaths) -> tuple[Requests, Requests]:
    """Keyed by customer id (one subject per customer on both sides)."""
    from mlops_factory.evaluation import builders as bd
    from mlops_factory.interfaces.cases import RECO_DEFAULT_K
    from mlops_factory.testing import recommendation_demo as recommendation

    _ids, built = recommendation.dev_requests(paths.root)
    frames = {
        s: pd.read_parquet(
            split_file(paths, "recommendation_demo", f"{s}.parquet"), columns=list(bd.LINE_COLUMNS)
        )
        for s in ("train", "dev")
    }
    req = bd.recommendation_requests(
        frames["train"], frames["dev"], frames["dev"].loc[:, list(bd.BASKET_COLUMNS)], k=RECO_DEFAULT_K
    )
    agent = {str(r["customer_id"]): r for r in built}
    return agent, {str(c): rec for c, rec in zip(req.customers, req.records, strict=True)}


def _vision_dev(paths: FactoryPaths) -> tuple[Requests, Requests]:
    from mlops_factory.cases.vision_demo.builder import request_records
    from mlops_factory.evaluation import builders as bd

    ids, images = split_images(paths, "dev")
    agent = dict(zip(ids, request_records(images), strict=True))
    return agent, {r: bd.vision_request(img) for r, img in zip(ids, images, strict=True)}


def _nlp_dev(paths: FactoryPaths) -> tuple[Requests, Requests]:
    from mlops_factory.cases.nlp_demo.builder import build_requests
    from mlops_factory.evaluation import builders as bd

    frame = pd.read_parquet(split_file(paths, "nlp_demo", "dev.parquet"), columns=["row_id", "text"])
    ids = frame["row_id"].astype(str).tolist()
    agent = dict(zip(ids, build_requests(frame), strict=True))
    return agent, {r: bd.nlp_request(t) for r, t in zip(ids, frame["text"], strict=True)}


VIEWS: dict[str, dict[str, Callable[[FactoryPaths], tuple[Requests, Requests]]]] = {
    "acceptance": {
        "fraud_demo": _fraud_acceptance,
        "forecast_demo": _forecast_acceptance,
        "recommendation_demo": _recommendation_acceptance,
        "vision_demo": _vision_acceptance,
        "nlp_demo": _nlp_acceptance,
    },
    "dev": {
        "fraud_demo": _fraud_dev,
        "forecast_demo": _forecast_dev,
        "recommendation_demo": _recommendation_dev,
        "vision_demo": _vision_dev,
        "nlp_demo": _nlp_dev,
    },
}


def request_views(paths: FactoryPaths, case: str) -> dict[str, tuple[Requests, Requests]]:
    """{view: (agent requests, trusted requests)} for the views `acceptance` and `dev`."""
    return {view: builders[case](paths) for view, builders in VIEWS.items()}


# ----------------------------------------------------------------------------- comparison helpers


def differing_fields(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Names of the top-level fields whose canonical JSON differs (never their values)."""
    from mlops_factory.canonical import canonical_bytes

    names = sorted(set(a) | set(b))
    return [n for n in names if n not in a or n not in b or canonical_bytes(a[n]) != canonical_bytes(b[n])]


def null_counts(requests: Mapping[str, Mapping[str, Any]], field: str) -> int:
    return sum(1 for r in requests.values() if r.get(field) is None)


def decode_png(value: str) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """An independent minimal reader of a V1 PNG: ((width, height, bit depth, colour type), pixels).
    Chunk CRCs are checked; only filter type 0 scanlines are supported (what both builders write)."""
    data = base64.b64decode(value, validate=True)
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, ihdr, idat = 8, b"", b""
    while pos < len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        tag, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        if zlib.crc32(tag + body) != int.from_bytes(data[pos + 8 + length : pos + 12 + length], "big"):
            raise ValueError("bad chunk CRC")
        if tag == b"IHDR":
            ihdr = body
        elif tag == b"IDAT":
            idat += body
        pos += 12 + length
    width, height = int.from_bytes(ihdr[:4], "big"), int.from_bytes(ihdr[4:8], "big")
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, width + 1)
    if (rows[:, 0] != 0).any():
        raise ValueError("a scanline filter other than 0")
    return (width, height, ihdr[8], ihdr[9]), rows[:, 1:].copy()


# ----------------------------------------------------------------------------- re-scoring


# the output field the evaluator stores per case (`<adapter>.prediction_column` holds it)
_OUTPUT_FIELD_ROWS: dict[str, str] = {
    "fraud_demo": "fraud_score",
    "forecast_demo": "prediction",
    "recommendation_demo": "items",
    "vision_demo": "label",
    "nlp_demo": "spam_score",
}
# the other name of a built-in case answers too (V16, `caseids.CaseTable`)
OUTPUT_FIELD: dict[str, str] = CaseTable(_OUTPUT_FIELD_ROWS)
RESCORE_SAMPLE = 64


def rescore_positions(n: int, max_batch: int) -> list[int]:
    """Every row when they fit one call, else `RESCORE_SAMPLE` evenly spaced rows."""
    if n <= max_batch:
        return list(range(n))
    return sorted({int(i) for i in np.linspace(0, n - 1, RESCORE_SAMPLE)})


def rescore(paths: FactoryPaths, case: str, digest: str, records: list[dict[str, Any]]) -> list[Any]:
    """The candidate `digest`'s own outputs on `records`, loaded independently of the evaluator through
    the serving loader (S01) and called in batches of its `max_batch`."""
    from mlops_factory.serving.loader import load_predictor

    predictor = load_predictor(paths, digest).predictor
    batch = int(predictor.info.max_batch)
    out: list[Any] = []
    for start in range(0, len(records), batch):
        out.extend(o[OUTPUT_FIELD[case]] for o in predictor.predict(records[start : start + batch]))
    return out


# ----------------------------------------------------------------------------- smoke


def smoke_command(case: str) -> list[str]:
    """`factory smoke --case <case>` through the real CLI module (the console script's entry point)."""
    import sys

    return [sys.executable, "-m", "mlops_factory.cli.main", "smoke", "--case", case, "--profile", "lite"]
