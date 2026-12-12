"""The inputs a reviewer may see (F02): only what can be read again and proven to be the input the
model answered.

An input is *referenceable* only when all of these hold:

1. F01 bound the prediction to a source row (`feedback_inputs`: a train/dev row of the case, the
   split manifest it came from, checked against the prediction's keyed input digest when bound);
2. the binding's split manifest is the case's current split manifest (the row is the same data);
3. the row can be read again from the D02 split file (`.factory/data/splits/<case>/`; never the
   acceptance holdout under `.factory/operator/`) and its request record is rebuilt the way the
   replay built it (`feedback.sources`, one row at a time here);
4. the keyed digest of the rebuilt record equals the prediction's recorded input digest (the
   operator-side key holder, ADR-0047): what is shown is what the model saw;
5. the prediction is within the case's input retention (data contract `retention_days`, F01's rule).

Anything else is `not referenceable`: online predictions keep only a keyed digest (S02/S07; the input
payload store is not implemented), batch jobs keep their input digest but not the file, and a changed
or missing row cannot be proven. The page then says that the input is not retained (or cannot be
verified) and that the item cannot be labelled from it; nothing is reconstructed or guessed.

The rebuilt record is held in memory for one response only; it is never written to the ledger, the
audit, an export or a log (records keep the position and the digest).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from mlops_factory.feedback.predictions import PredictionRef, key_id_of
from mlops_factory.paths import FactoryPaths

InputStatus = Literal["shown", "not_retained", "unverifiable", "retention_expired"]
# cases whose replay builds requests of the dev period only (their history depends on it)
DEV_ONLY = ("fraud_demo", "forecast_demo", "recommendation_demo")


@dataclass(frozen=True)
class Binding:
    split: str
    row_id: str
    split_manifest: str


@dataclass(frozen=True)
class ResolvedInput:
    """The outcome of resolving one prediction's input. `record` is set only when `status` is
    `shown`; it is the request the model answered and must only be rendered for an authenticated
    reviewer (never stored)."""

    status: InputStatus
    detail: str  # a code: shown | not_bound | split_changed | no_builder | row_missing | ...
    binding: Binding | None
    record: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def shown(self) -> bool:
        return self.status == "shown"


Signature = tuple[tuple[str, int, int, int], ...]


def _signature(files: list[Path]) -> Signature | None:
    """The identity of source files (path, inode, size, mtime); None when one is missing."""
    out = []
    for f in sorted(files):
        try:
            st = f.stat()
        except OSError:
            return None
        out.append((str(f), st.st_ino, st.st_size, st.st_mtime_ns))
    return tuple(out)


class InputResolver:
    """Rebuilds bound rows and checks them. The rebuilt tables are cached per case and split *and the
    identity of their source files*: every resolve re-checks the files (a missing, replaced or changed
    file is never served from the cache), and the split manifest is re-read when its file changes."""

    def __init__(self, paths: FactoryPaths) -> None:
        self.paths = paths
        self._lock = threading.RLock()
        self._tables: dict[tuple[str, str], tuple[Signature, Any]] = {}
        self._manifests: dict[str, tuple[Signature, str | None]] = {}
        self._digesters: dict[str, Any] = {}

    # ------------------------------------------------------------------ public

    def split_manifest(self, case: str) -> str | None:
        from mlops_factory.feedback.sources import split_manifest_digest

        sig = _signature([self.paths.data / "manifests" / f"{case}-split.manifest.json"])
        if sig is None:
            return None
        with self._lock:
            cached = self._manifests.get(case)
            if cached is None or cached[0] != sig:
                try:
                    value: str | None = split_manifest_digest(self.paths, case)
                except Exception:  # noqa: BLE001 - no readable split manifest: nothing is referenceable
                    value = None
                self._manifests[case] = (sig, value)
            return self._manifests[case][1]

    def resolve(
        self,
        pred: PredictionRef,
        binding: Binding | None,
        *,
        now: datetime,
        retention: Any,
    ) -> ResolvedInput:
        """Check conditions 1-5 of the module docstring for one recorded `ok` prediction."""
        if binding is None:
            return ResolvedInput("not_retained", "not_bound", None)
        if binding.split not in ("train", "dev"):
            return ResolvedInput("not_retained", "split_not_allowed", binding)
        if retention is not None and now - pred.event_at > retention:
            return ResolvedInput("retention_expired", "retention_expired", binding)
        manifest = self.split_manifest(pred.case)
        if manifest is None:
            return ResolvedInput("not_retained", "source_missing", binding)
        if binding.split_manifest != manifest:
            return ResolvedInput("unverifiable", "split_changed", binding)
        if pred.case in DEV_ONLY and binding.split != "dev":
            return ResolvedInput("not_retained", "no_builder", binding)
        try:
            record = self._record(pred.case, binding.split, binding.row_id)
        except FileNotFoundError:
            return ResolvedInput("not_retained", "source_missing", binding)
        except Exception:  # noqa: BLE001 - an unreadable split file or a builder error: not provable
            return ResolvedInput("unverifiable", "row_unreadable", binding)
        if record is None:
            return ResolvedInput("unverifiable", "row_missing", binding)
        key_id = key_id_of(pred.input_uri)
        if key_id is None or pred.input_digest is None:
            return ResolvedInput("not_retained", "no_keyed_digest", binding)
        try:
            digest = self._digester(key_id).record_digest(record)
        except Exception:  # noqa: BLE001 - the key is not available: the input cannot be proven
            return ResolvedInput("unverifiable", "digest_key_unavailable", binding)
        if digest != pred.input_digest:
            return ResolvedInput("unverifiable", "digest_mismatch", binding)
        return ResolvedInput("shown", "shown", binding, record)

    # ------------------------------------------------------------------ rows

    def _digester(self, key_id: str) -> Any:
        from mlops_factory.serving.records import RecordDigester

        with self._lock:
            if key_id not in self._digesters:
                self._digesters[key_id] = RecordDigester.for_key_id(self.paths, key_id)
            return self._digesters[key_id]

    def _sources(self, case: str, split: str) -> list[Path]:
        if case == "fraud_demo":
            work = self.paths.work / "fraud_demo"
            return [
                work / "features.json",
                work / "split.json",
                *(work / "features").glob("*.parquet"),
                *(work / "split").glob("*.parquet"),
            ]
        if case in ("forecast_demo", "recommendation_demo"):
            return [_split_file(self.paths, case, f"{s}.parquet") for s in ("train", "dev")]
        suffix = "npz" if case == "vision_demo" else "parquet"
        return [_split_file(self.paths, case, f"{split}.{suffix}")]

    def _table(self, case: str, split: str) -> Any:
        sig = _signature(self._sources(case, split))
        if sig is None:
            raise FileNotFoundError(f"a source file of the {case} {split} rows is missing")
        with self._lock:
            key = (case, split)
            cached = self._tables.get(key)
            if cached is None or cached[0] != sig:
                self._tables[key] = (sig, _LOADERS[case](self.paths, split))
            return self._tables[key][1]

    def _record(self, case: str, split: str, row_id: str) -> dict[str, Any] | None:
        table = self._table(case, split)
        found: dict[str, Any] | None = table.record(row_id)
        return found


def _split_file(paths: FactoryPaths, case: str, name: str) -> Any:
    return paths.data / "splits" / case / name


class _Anomaly:
    def __init__(self, paths: FactoryPaths, split: str) -> None:
        from mlops_factory.cases.anomaly_demo import features as ft

        self.ft = ft
        frame = pd.read_parquet(
            _split_file(paths, "anomaly_demo", f"{split}.parquet"), columns=["row_id", *ft.INPUT_COLUMNS]
        )
        self.rows = {str(r): i for i, r in enumerate(frame["row_id"])}
        self.frame = frame.loc[:, list(ft.INPUT_COLUMNS)]

    def record(self, row_id: str) -> dict[str, Any] | None:
        i = self.rows.get(row_id)
        if i is None:
            return None
        row = self.frame.iloc[i].to_dict()
        return {c: (str(v) if c == self.ft.TYPE_COLUMN else float(v)) for c, v in row.items()}


class _Vision:
    def __init__(self, paths: FactoryPaths, split: str) -> None:
        with np.load(_split_file(paths, "vision_demo", f"{split}.npz"), allow_pickle=False) as z:
            self.rows = {str(r): i for i, r in enumerate(z["row_ids"])}
            self.images = np.asarray(z["images"])

    def record(self, row_id: str) -> dict[str, Any] | None:
        from mlops_factory.cases.vision_demo.builder import request_record

        i = self.rows.get(row_id)
        return None if i is None else request_record(self.images[i])


class _Nlp:
    def __init__(self, paths: FactoryPaths, split: str) -> None:
        frame = pd.read_parquet(
            _split_file(paths, "nlp_demo", f"{split}.parquet"), columns=["row_id", "text"]
        )
        self.texts = {str(r): t for r, t in zip(frame["row_id"], frame["text"], strict=True)}

    def record(self, row_id: str) -> dict[str, Any] | None:
        from mlops_factory.cases.nlp_demo.builder import build_request

        text = self.texts.get(row_id)
        return None if text is None else build_request(text)


class _Fraud:
    def __init__(self, paths: FactoryPaths, split: str) -> None:
        from mlops_factory.cases.fraud_demo import pipeline as fp
        from mlops_factory.cases.fraud_demo.requests import Builder

        inputs = fp.load_inputs(paths.work / "fraud_demo")
        idx = inputs.dev_idx if split == "dev" else inputs.train_idx
        self.rows = {str(inputs.history.row_id[i]): int(i) for i in idx}
        self.builder = Builder(inputs.history)

    def record(self, row_id: str) -> dict[str, Any] | None:
        i = self.rows.get(row_id)
        return None if i is None else self.builder.request(i)


class _Forecast:
    def __init__(self, paths: FactoryPaths, split: str) -> None:
        from mlops_factory.cases.forecast_demo import builder
        from mlops_factory.cases.forecast_demo import features as ft

        train_df, dev_df = (
            pd.read_parquet(_split_file(paths, "forecast_demo", f"{s}.parquet")) for s in ("train", "dev")
        )
        self.builder = builder
        self.grid = builder.series([train_df, dev_df])
        rows = ft.origins(dev_df)
        self.rows = {str(r): ts for r, ts in zip(rows["row_id"].astype(str), rows[ft.TS], strict=True)}

    def record(self, row_id: str) -> dict[str, Any] | None:
        ts = self.rows.get(row_id)
        if ts is None:
            return None
        out: dict[str, Any] = self.builder.build_requests(self.grid, pd.Series([ts]))[0]
        return out


class _Recommendation:
    def __init__(self, paths: FactoryPaths, split: str) -> None:
        from mlops_factory.cases.recommendation_demo import data as dt
        from mlops_factory.cases.recommendation_demo.requests import RequestBuilder

        lines = {
            s: dt.check_lines(
                pd.read_parquet(
                    _split_file(paths, "recommendation_demo", f"{s}.parquet"), columns=list(dt.LINE_COLUMNS)
                ),
                s,
            )
            for s in ("train", "dev")
        }
        kept, _ = dt.clean(lines["train"])
        subjects = dt.dev_subjects(lines["dev"], set(kept["CustomerID"].astype(str)))
        self.build = RequestBuilder(pd.concat([lines["train"], lines["dev"]], ignore_index=True))
        frame = subjects.frame
        self.rows = {
            str(s): (str(c), a)
            for s, c, a in zip(frame["subject_id"], frame["customer"], frame["as_of"], strict=True)
        }

    def record(self, row_id: str) -> dict[str, Any] | None:
        from mlops_factory.interfaces.cases import RECO_DEFAULT_K

        found = self.rows.get(row_id)
        if found is None:
            return None
        customer, as_of = found
        out: dict[str, Any] = self.build.request(customer, pd.Timestamp(as_of), RECO_DEFAULT_K)
        return out


_LOADERS: dict[str, Any] = {
    "anomaly_demo": _Anomaly,
    "vision_demo": _Vision,
    "nlp_demo": _Nlp,
    "fraud_demo": _Fraud,
    "forecast_demo": _Forecast,
    "recommendation_demo": _Recommendation,
}
