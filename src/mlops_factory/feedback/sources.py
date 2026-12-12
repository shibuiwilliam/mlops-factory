"""Replay sources: train/dev rows of each case with their prediction time and label disclosures (F01).

Requests are built by the cases' own agent-side builders from the D02 split files (and, for fraud,
the staged history of the work directory), exactly as a client would; labels and their times come
from the same files and the case's label rule (`rules.LabelRule.delay`). `dev` rows are used by
default; the cases without a time axis (anomaly, vision, nlp) can also replay `train` rows (a snapshot
of dev rows is no training input for a trial on the same split, `snapshot.next_trial_inputs`). The
acceptance holdout under `.factory/operator/` is never opened. Cases without a time axis get replay
times: one prediction per `SPACING` from `REPLAY_START` in file order (a replay assumption, not an
observed arrival process).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from mlops_factory.contracts.manifests import DataManifest
from mlops_factory.paths import FactoryPaths

from .replay import Disclosure, ReplayError, ReplayRow, ReplaySource
from .rules import LabelRule, rule_for

REPLAY_START = datetime(2026, 1, 5, tzinfo=UTC)
SPACING = timedelta(hours=1)
SPLIT: Literal["train", "dev"] = "dev"
Split = Literal["train", "dev"]


def split_file(paths: FactoryPaths, case: str, name: str) -> Any:
    return paths.data / "splits" / case / name


def split_manifest_digest(paths: FactoryPaths, case: str) -> str:
    """The content digest of the case's split manifest (the source rows' data asset)."""
    p = paths.data / "manifests" / f"{case}-split.manifest.json"
    man = DataManifest.model_validate_json(p.read_text(encoding="utf-8"))
    if man.kind != "split" or man.case != case:
        raise ReplayError(f"{p.name} is not the {case} split manifest")
    return man.content_digest()


def _utc(value: Any) -> datetime:
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    out: datetime = ts.to_pydatetime()
    return out


def _after_delay(rule: LabelRule, at: datetime, label: Any) -> tuple[Disclosure, ...]:
    return (Disclosure(at + rule.delay, label),)


def _timeless(
    rule: LabelRule,
    split: Split,
    ids: Sequence[str],
    records: Sequence[dict[str, Any]],
    labels: Sequence[Any],
) -> list[ReplayRow]:
    out = []
    for i, (rid, rec, lab) in enumerate(zip(ids, records, labels, strict=True)):
        at = REPLAY_START + i * SPACING
        out.append(ReplayRow(str(rid), split, at, rec, _after_delay(rule, at, lab)))
    return out


def _anomaly(paths: FactoryPaths, rule: LabelRule, split: Split = SPLIT) -> list[ReplayRow]:
    from mlops_factory.cases.anomaly_demo import features as ft

    rows = pd.read_parquet(
        split_file(paths, "anomaly_demo", f"{split}.parquet"),
        columns=["row_id", *ft.INPUT_COLUMNS, ft.TARGET],
    )
    records = [
        {c: (str(v) if c == ft.TYPE_COLUMN else float(v)) for c, v in row.items()}
        for row in rows.loc[:, list(ft.INPUT_COLUMNS)].to_dict(orient="records")
    ]
    labels = [int(v) for v in rows[ft.TARGET]]
    return _timeless(rule, split, rows["row_id"].astype(str).tolist(), records, labels)


def _vision(paths: FactoryPaths, rule: LabelRule, split: Split = SPLIT) -> list[ReplayRow]:
    from mlops_factory.cases.vision_demo.builder import request_records

    with np.load(split_file(paths, "vision_demo", f"{split}.npz"), allow_pickle=False) as z:
        ids, images, labels = (
            [str(r) for r in z["row_ids"]],
            np.asarray(z["images"]),
            [int(v) for v in z["labels"]],
        )
    return _timeless(rule, split, ids, request_records(images), labels)


def _nlp(paths: FactoryPaths, rule: LabelRule, split: Split = SPLIT) -> list[ReplayRow]:
    from mlops_factory.cases.nlp_demo.builder import build_requests

    frame = pd.read_parquet(
        split_file(paths, "nlp_demo", f"{split}.parquet"), columns=["row_id", "text", "label"]
    )
    labels = [str(v) for v in frame["label"]]
    return _timeless(rule, split, frame["row_id"].astype(str).tolist(), build_requests(frame), labels)


def _forecast(paths: FactoryPaths, rule: LabelRule) -> list[ReplayRow]:
    from mlops_factory.cases.forecast_demo import builder
    from mlops_factory.cases.forecast_demo import features as ft

    train_df, dev_df = (
        pd.read_parquet(split_file(paths, "forecast_demo", f"{s}.parquet")) for s in ("train", SPLIT)
    )
    grid = builder.series([train_df, dev_df])
    rows = ft.origins(dev_df)
    records = builder.build_requests(grid, rows[ft.TS])
    out = []
    for rid, ts, cnt, rec in zip(
        rows["row_id"].astype(str), rows[ft.TS], rows[ft.TARGET], records, strict=True
    ):
        at = _utc(ts)  # the origin t: the request predicts the demand of [t, t+1h)
        out.append(ReplayRow(rid, SPLIT, at, rec, _after_delay(rule, at, round(float(cnt)))))
    return out


def _recommendation(paths: FactoryPaths, rule: LabelRule) -> list[ReplayRow]:
    from mlops_factory.cases.recommendation_demo import data as dt
    from mlops_factory.cases.recommendation_demo.requests import RequestBuilder
    from mlops_factory.interfaces.cases import RECO_DEFAULT_K

    lines = {
        s: dt.check_lines(
            pd.read_parquet(
                split_file(paths, "recommendation_demo", f"{s}.parquet"), columns=list(dt.LINE_COLUMNS)
            ),
            s,
        )
        for s in ("train", SPLIT)
    }
    kept, _ = dt.clean(lines["train"])
    subjects = dt.dev_subjects(lines[SPLIT], set(kept["CustomerID"].astype(str)))
    build = RequestBuilder(pd.concat([lines["train"], lines[SPLIT]], ignore_index=True))
    out = []
    frame = subjects.frame
    for i, (sid, customer, as_of) in enumerate(
        zip(frame["subject_id"], frame["customer"], frame["as_of"], strict=True)
    ):
        at = _utc(as_of)  # the purchase: its basket is the label (known at the purchase)
        rec = build.request(str(customer), pd.Timestamp(as_of), RECO_DEFAULT_K)
        out.append(ReplayRow(str(sid), SPLIT, at, rec, _after_delay(rule, at, list(subjects.relevant[i]))))
    return out


def _fraud(paths: FactoryPaths, rule: LabelRule) -> list[ReplayRow]:
    from mlops_factory.cases.fraud_demo import pipeline as fp
    from mlops_factory.cases.fraud_demo.requests import Builder

    inputs = fp.load_inputs(paths.work / "fraud_demo")
    idx = inputs.dev_idx
    ids = [str(inputs.history.row_id[i]) for i in idx]
    records = Builder(inputs.history).requests(idx)
    tx = pd.read_parquet(
        split_file(paths, "fraud_demo", f"{SPLIT}.parquet"), columns=["row_id", "transaction_id", "tx_time"]
    )
    events = pd.read_parquet(split_file(paths, "fraud_demo", f"{SPLIT}_label_events.parquet"))
    by_tx: dict[str, list[tuple[datetime, int, int]]] = {}
    for t, lab, obs, ver in zip(
        events["transaction_id"], events["label"], events["observed_at"], events["version"], strict=True
    ):
        by_tx.setdefault(str(t), []).append((_utc(obs), int(lab), int(ver)))
    meta = {
        str(r): (str(t), _utc(at))
        for r, t, at in zip(tx["row_id"], tx["transaction_id"], tx["tx_time"], strict=True)
    }
    out = []
    for rid, rec in zip(ids, records, strict=True):
        tid, at = meta[rid]
        disclosures = tuple(
            Disclosure(obs, lab, ver) for obs, lab, ver in sorted(by_tx.get(tid, []), key=lambda e: e[2])
        )
        out.append(ReplayRow(rid, SPLIT, at, rec, disclosures))
    return out


BUILDERS: dict[str, Callable[[FactoryPaths, LabelRule], list[ReplayRow]]] = {
    "anomaly_demo": _anomaly,
    "fraud_demo": _fraud,
    "forecast_demo": _forecast,
    "recommendation_demo": _recommendation,
    "vision_demo": _vision,
    "nlp_demo": _nlp,
}


def special(row: ReplayRow) -> bool:
    """A row whose label never arrives or is corrected (kept by `sample`)."""
    return not row.disclosures or any(d.version > 1 for d in row.disclosures)


def sample(rows: Sequence[ReplayRow], n: int | None) -> list[ReplayRow]:
    """`n` rows spread evenly over the time-ordered rows, plus every `special` row (all if n is None)."""
    ordered = sorted(rows, key=lambda r: (r.at, r.row_id))
    if n is None or n >= len(ordered):
        return ordered
    keep = {int(i) for i in np.linspace(0, len(ordered) - 1, n)}
    return [r for i, r in enumerate(ordered) if i in keep or special(r)]


TIMELESS: dict[str, Callable[[FactoryPaths, LabelRule, Split], list[ReplayRow]]] = {
    "anomaly_demo": _anomaly,
    "vision_demo": _vision,
    "nlp_demo": _nlp,
}


def replay_source(
    paths: FactoryPaths, case: str, *, n: int | None = None, split: Split = SPLIT
) -> ReplaySource:
    """The case's rows of `split` (`n` evenly spread ones, plus the corrected / never-arriving ones).
    `train` is available for the cases without a time axis only."""
    if split not in ("train", "dev"):
        raise ReplayError("a replay uses train or dev rows only")
    rule = rule_for(paths.root, case)
    if split == SPLIT:
        built = BUILDERS[case](paths, rule)
    elif case in TIMELESS:
        built = TIMELESS[case](paths, rule, split)
    else:
        raise ReplayError(f"{case}: only dev rows can be replayed (its requests depend on the dev period)")
    rows = sample(built, n)
    return ReplaySource(case, split_manifest_digest(paths, case), rule.source, tuple(rows))
