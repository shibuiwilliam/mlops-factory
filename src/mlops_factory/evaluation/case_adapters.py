"""Acceptance adapters of fraud, forecast, recommendation, vision and nlp, and the registry (G04).

Protected evaluator code (ADR-0024, ADR-0035). Each adapter reads the operator's acceptance rows and
the split files the candidate was trained with (`history_files`: read once by the evaluator and
verified against the candidate's split manifest), builds the requests with the trusted builders of
`builders.py` (the rules of `interfaces/cases.py`, never the agent-side code of
`mlops_factory.cases`), and declares for the gate what the protected contracts and the candidate
manifest fix:

- fraud: requests H1–H3; truth = the synthetic `is_fraud` of every acceptance row; CI clusters =
  `customer_id`, days = the UTC date; slices "prior transactions < N" and "amount in the train
  top p%"; frozen `threshold`, `daily_review_cap`, `score_direction`. The review cap is the
  candidate's frozen proposal (no contract decides one): it must be below the number of acceptance
  transactions of every acceptance day, candidate and baseline must share it, and the report says
  that it was not decided by a human.
- forecast: requests F1–F3; truth = `cnt` of the hours with an observed target (missing targets are
  counted in a coverage note, never evaluated or imputed); CI blocks = UTC days (`day`); slices
  `hr in a-b` and `<calendar field> == v`; nothing frozen beyond the schemas.
- recommendation: requests R1–R3; one subject per customer, its first acceptance basket, relevant =
  all its items (also items outside the train catalog); CI clusters = `CustomerID`; slices "train
  history" / "no train history"; frozen `catalog_size` (must equal the number of distinct
  train-period items, which the evaluator counts and uses itself) and `catalog_digest` (presence
  only: its computation is not part of the interface).
- vision: request V1; truth = the official labels, `n_classes` = 10 from the interface; paired rows;
  slices `label == k` (built from the labels after scoring); a frozen `n_classes` must be 10.
- nlp: request N1; truth = `label == spam`; CI clusters = `dup_group`; slices on the character
  count; frozen `threshold`, `score_direction`.

Slice definitions are matched against explicit patterns (prose included), never evaluated; an
unknown definition, CI method or key refuses the evaluation instead of guessing. A candidate must
have been frozen with exactly `interfaces.cases.input_schema(case)` / `output_schema(case)`;
outputs are checked against the declared fields, dtypes, `values`, `min`/`max` and the case rules
(recommendation: exactly `min(k, catalog_size)` distinct items of the train period with as many
non-increasing finite scores; vision: scores sum to 1 within 1e-6; forecast: `target_time` is the
request's origin). Values a candidate reports about itself (`threshold`, `review_recommended`,
`label` of nlp, `fallback`) are type-checked and otherwise ignored: their declared `rule`
(e.g. `review_recommended = fraud_score >= threshold`) is not checked and no metric uses them.
Error messages carry counts and field names only, never rows, texts, items or labels.
"""

from __future__ import annotations

import io
import itertools
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.contracts import DataContract, EvaluationContract
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation import builders as bd
from mlops_factory.evaluation.cases import (
    ROW_ID,
    AcceptanceDataError,
    AcceptanceInputs,
    AnomalyAdapter,
    CaseAdapter,
    CaseNotSupported,
    OutputSchemaError,
    _frozen_number,
    check_outputs,
    output_fields,
)
from mlops_factory.evaluation.metrics import as_ranking_array
from mlops_factory.interfaces import cases as ic
from mlops_factory.interfaces.evaluation import TaskKind
from mlops_factory.paths import FactoryPaths

SUM_TOLERANCE = 1e-6


# ----------------------------------------------------------------------------- shared helpers


def _parquet(data: bytes, columns: Sequence[str], what: str) -> pd.DataFrame:
    try:
        frame = pd.read_parquet(io.BytesIO(data), columns=list(columns))
    except (OSError, ValueError, KeyError) as exc:
        raise AcceptanceDataError(f"{what} is unreadable ({type(exc).__name__})") from exc
    if ROW_ID in frame.columns:
        frame[ROW_ID] = frame[ROW_ID].astype(str)
    return frame


def _unique_ids(frame: pd.DataFrame, what: str) -> None:
    if frame[ROW_ID].duplicated().any():
        raise AcceptanceDataError(f"{what} row ids are not unique")


def require_interface(manifest: CandidateManifest, case: str) -> None:
    """The candidate serves exactly the fixed request/response contract of its case (ADR-0034)."""
    if manifest.case != case:
        raise AcceptanceDataError(f"candidate {manifest.model_id} is for case {manifest.case}, not {case}")
    if manifest.input_schema != digest_json(ic.input_schema(case)):
        raise AcceptanceDataError(
            f"candidate {manifest.model_id} was frozen with another input schema than "
            f"interfaces.cases.input_schema({case!r})"
        )
    if manifest.output_schema != digest_json(ic.output_schema(case)):
        raise AcceptanceDataError(
            f"candidate {manifest.model_id} was frozen with another output schema than "
            f"interfaces.cases.output_schema({case!r})"
        )


def _frozen_int(manifest: CandidateManifest, key: str, *, minimum: int) -> int:
    value = manifest.inference_config.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise AcceptanceDataError(f"candidate {manifest.model_id} has no frozen integer {key!r} >= {minimum}")
    return value


def _frozen_str(manifest: CandidateManifest, key: str) -> str:
    value = manifest.inference_config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AcceptanceDataError(f"candidate {manifest.model_id} has no frozen {key!r}")
    return value


def _smallest_day(inputs: AcceptanceInputs | None) -> int:
    if inputs is None or inputs.days is None or not len(inputs.days):
        raise AcceptanceDataError("the per-day review cap needs the acceptance rows' days")
    counts: dict[str, int] = {}
    for day in inputs.days:
        counts[str(day)] = counts.get(str(day), 0) + 1
    return min(counts.values())


def _direction(manifest: CandidateManifest, expected: str) -> None:
    if manifest.inference_config.get("score_direction") != expected:
        raise AcceptanceDataError(f"candidate {manifest.model_id} has no frozen score_direction {expected!r}")


def ci_keys(
    evaluation: EvaluationContract,
    *,
    clusters: Mapping[str, np.ndarray] | None = None,
    blocks: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(clusters, blocks) for the contract's CI method and key; an unsupported key is refused."""
    ci = evaluation.ci
    case = evaluation.case
    if ci.method == "paired_bootstrap":
        return None, None
    if ci.method == "cluster_bootstrap":
        known = dict(clusters or {})
        if ci.cluster_key not in known:
            raise AcceptanceDataError(
                f"{case}: ci.cluster_key {ci.cluster_key!r} is not one of the adapter's keys {sorted(known)}"
            )
        return known[ci.cluster_key], None
    known = dict(blocks or {})
    if ci.block not in known:
        raise AcceptanceDataError(
            f"{case}: ci.block {ci.block!r} is not one of the adapter's keys {sorted(known)}"
        )
    return None, known[ci.block]


def binary_labels(frame: pd.DataFrame, column: str, positive: object, row_ids: Sequence[str]) -> np.ndarray:
    """`column == positive` aligned to `row_ids`; a missing label stays NaN (the gate: undefined)."""
    if len(frame) != len(row_ids) or set(frame[ROW_ID]) != set(row_ids):
        raise AcceptanceDataError("acceptance labels do not cover the scored rows exactly once")
    if positive is None:
        raise AcceptanceDataError("the data contract declares no positive label value")
    aligned = frame.set_index(ROW_ID).loc[list(row_ids), column]
    missing = aligned.isna().to_numpy()
    values = (aligned.astype(str) == str(positive)).to_numpy(dtype=np.float64)
    if missing.any():
        values[missing] = np.nan
        return np.asarray(values)
    return np.asarray(values.astype(np.int64))


def check_declared(outputs: Sequence[Mapping[str, Any]], schema: Mapping[str, Any]) -> None:
    """The schema's `values` and `min`/`max` of every field (types were checked before)."""
    for f in output_fields(schema):
        spec = next(s for s in schema["fields"] if s.get("name") == f.name)
        values, lo, hi = spec.get("values"), spec.get("min"), spec.get("max")
        if values is None and lo is None and hi is None:
            continue
        bad = 0
        for rec in outputs:
            v = rec[f.name]
            if (
                (values is not None and v not in values)
                or (lo is not None and v < lo)
                or (hi is not None and v > hi)
            ):
                bad += 1
        if bad:
            raise OutputSchemaError(f"{bad} outputs have {f.name!r} outside its declared values or range")


def _checked(outputs: Sequence[Any], schema: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    check_outputs(outputs, len(outputs), output_fields(schema))
    check_declared(outputs, schema)
    return list(outputs)


def _score_values(outputs: Sequence[Mapping[str, Any]], name: str) -> np.ndarray:
    return np.asarray([float(rec[name]) for rec in outputs], dtype=np.float64)


class _Adapter:
    """Shared reading of the operator's acceptance file and of the declared history files."""

    case: str
    kind: TaskKind
    prediction_column: str
    acceptance_name = "acceptance.parquet"
    history: tuple[str, ...] = ()  # paths relative to `.factory`
    shared_params: tuple[tuple[str, str], ...] = ()

    def acceptance_file(self, paths: FactoryPaths) -> Path:
        return paths.operator / "acceptance" / self.case / self.acceptance_name

    def history_files(self, paths: FactoryPaths) -> tuple[Path, ...]:
        return tuple(paths.factory / rel for rel in self.history)

    def read_rows(self, paths: FactoryPaths) -> bytes:
        path = self.acceptance_file(paths)
        if path.is_symlink() or not path.is_file():
            raise AcceptanceDataError(f"acceptance rows of {self.case} are missing")
        try:
            return path.read_bytes()
        except OSError as exc:
            raise AcceptanceDataError(
                f"acceptance rows of {self.case} are unreadable ({type(exc).__name__})"
            ) from exc

    def _history(self, history: Mapping[str, bytes] | None, rel: str) -> bytes:
        if history is None or rel not in history:
            raise AcceptanceDataError(f"history file {rel} of {self.case} was not provided")
        return history[rel]

    def label_slices(
        self, evaluation: EvaluationContract, y_true: np.ndarray, inputs: AcceptanceInputs
    ) -> dict[str, np.ndarray]:
        return {}

    def label_notes(self, y_true: np.ndarray, inputs: AcceptanceInputs) -> list[str]:
        return []

    def frozen_notes(self, manifest: CandidateManifest, inputs: AcceptanceInputs) -> list[str]:
        return []


def _unsupported(case: str, name: str, definition: str) -> AcceptanceDataError:
    return AcceptanceDataError(f"{case} slice {name}: unsupported definition {definition!r}")


# ----------------------------------------------------------------------------- fraud

FRAUD_TX = ("transaction_id", "tx_time", "customer_id", "terminal_id", "amount")
FRAUD_EVENTS = ("transaction_id", "label", "observed_at", "version")
FRAUD_NEW = re.compile(r"^予測時点までの取引数が(\d{1,6})未満の顧客$")
FRAUD_HIGH = re.compile(r"^amountがtrain分布の上位(\d{1,2}(?:\.\d{1,3})?)%$")


class FraudAdapter(_Adapter):
    case = "fraud_demo"
    kind: TaskKind = "binary"
    prediction_column = "score"
    score_field = "fraud_score"
    shared_params: tuple[tuple[str, str], ...] = (("recall_at_daily_review_cap", "review_cap"),)
    history = (
        "data/splits/fraud_demo/train.parquet",
        "data/splits/fraud_demo/dev.parquet",
        "data/splits/fraud_demo/train_label_events.parquet",
        "data/splits/fraud_demo/dev_label_events.parquet",
        "operator/acceptance/fraud_demo/acceptance_label_events.parquet",
    )

    def row_ids(self, rows: bytes) -> tuple[str, ...]:
        frame = _parquet(rows, [ROW_ID], "fraud acceptance rows")
        _unique_ids(frame, "fraud acceptance")
        return tuple(frame[ROW_ID])

    def inputs(
        self,
        rows: bytes,
        data: DataContract,
        evaluation: EvaluationContract,
        history: Mapping[str, bytes] | None = None,
    ) -> AcceptanceInputs:
        acc = _parquet(rows, [ROW_ID, *FRAUD_TX], "fraud acceptance rows")  # no truth, no label meta
        _unique_ids(acc, "fraud acceptance")
        if acc.empty:
            raise AcceptanceDataError("the acceptance split has no rows")
        train = _parquet(self._history(history, self.history[0]), FRAUD_TX, "fraud train rows")
        dev = _parquet(self._history(history, self.history[1]), FRAUD_TX, "fraud dev rows")
        events = pd.concat(
            [_parquet(self._history(history, rel), FRAUD_EVENTS, rel) for rel in self.history[2:]],
            ignore_index=True,
        )
        visible = pd.concat([train, dev, acc.loc[:, list(FRAUD_TX)]], ignore_index=True)
        req = bd.fraud_requests(visible, events, acc.loc[:, [ROW_ID, "transaction_id"]])
        slices: dict[str, np.ndarray] = {}
        for spec in evaluation.slices:
            if m := FRAUD_NEW.match(spec.definition):
                slices[spec.name] = req.prior_customer_transactions < int(m.group(1))
            elif m := FRAUD_HIGH.match(spec.definition):
                share = float(m.group(1))
                amounts = train["amount"].to_numpy(dtype=np.float64)
                if not 0 < share < 100 or amounts.size == 0 or not np.isfinite(amounts).all():
                    raise AcceptanceDataError(f"fraud slice {spec.name}: no usable train amounts")
                cut = float(np.quantile(amounts, 1.0 - share / 100.0))
                slices[spec.name] = req.amounts >= cut
            else:
                raise _unsupported(self.case, spec.name, spec.definition)
        clusters, blocks = ci_keys(evaluation, clusters={"customer_id": req.customers})
        carried = int((req.latest_revealed >= 0).sum())
        return AcceptanceInputs(
            row_ids=req.row_ids,
            records=req.records,
            slices=slices,
            clusters=clusters,
            blocks=blocks,
            days=req.days,
            latest_revealed=req.latest_revealed,
            notes=(
                f"note: requests: {len(req.row_ids)} acceptance transactions with the 30-day history of "
                "their customer and terminal (H1–H3: labels as observed at the transaction time); "
                f"{carried} requests carry the observed label of another acceptance row, which is never "
                "in the same predict call",
            ),
        )

    def labels(self, rows: bytes, data: DataContract, row_ids: Sequence[str]) -> np.ndarray:
        column = data.label.column  # the synthetic truth of every acceptance row
        frame = _parquet(rows, [ROW_ID, column], "fraud acceptance labels")
        return binary_labels(frame, column, data.label.positive_value, row_ids)

    def predictions(
        self,
        outputs: Sequence[Any],
        schema: Mapping[str, Any],
        manifest: CandidateManifest,
        inputs: AcceptanceInputs | None = None,
    ) -> np.ndarray:
        return _score_values(_checked(outputs, schema), self.score_field)

    def metric_params(
        self, manifest: CandidateManifest, inputs: AcceptanceInputs | None = None
    ) -> dict[str, dict[str, float]]:
        require_interface(manifest, self.case)
        _direction(manifest, ic.FRAUD_SCORE_DIRECTION)
        _frozen_number(manifest, "threshold")  # the frozen decision cut (reported by the candidate too)
        cap = _frozen_int(manifest, "daily_review_cap", minimum=1)
        smallest = _smallest_day(inputs)
        if cap >= smallest:
            raise AcceptanceDataError(
                f"candidate {manifest.model_id} froze daily_review_cap {cap}, not below the {smallest} "
                "transactions of the smallest acceptance day: every row of such a day would count as reviewed"
            )
        return {"recall_at_daily_review_cap": {"review_cap": float(cap)}}

    def frozen_notes(self, manifest: CandidateManifest, inputs: AcceptanceInputs) -> list[str]:
        cap = _frozen_int(manifest, "daily_review_cap", minimum=1)
        days = len(set(inputs.days)) if inputs.days is not None else 0
        return [
            f"note: frozen_proposal: recall_at_daily_review_cap uses the candidate's frozen daily_review_cap "
            f"{cap}, a value no human decided (the contracts fix no review capacity): {cap * days} review "
            f"slots over {days} days for {len(inputs.row_ids)} acceptance transactions"
        ]


# ----------------------------------------------------------------------------- forecast

FORECAST_OBS = ("ts", "cnt", *ic.FORECAST_WEATHER)
HOUR_RANGE = re.compile(r"^([a-z]+) in (\d{1,4})-(\d{1,4})$")
CALENDAR_EQ = re.compile(r"^([a-z]+) == (\d{1,4})$")


class ForecastAdapter(_Adapter):
    case = "forecast_demo"
    kind: TaskKind = "regression"
    prediction_column = "prediction"
    history = ("data/splits/forecast_demo/train.parquet", "data/splits/forecast_demo/dev.parquet")

    def _acceptance(self, rows: bytes, columns: Sequence[str]) -> pd.DataFrame:
        frame = _parquet(rows, [ROW_ID, "target_missing", *columns], "forecast acceptance rows")
        _unique_ids(frame, "forecast acceptance")
        flags = frame["target_missing"]
        if flags.isna().any() or not pd.api.types.is_bool_dtype(flags):
            raise AcceptanceDataError("forecast target_missing flags are not booleans")
        return frame

    def row_ids(self, rows: bytes) -> tuple[str, ...]:
        frame = self._acceptance(rows, [])
        return tuple(frame.loc[~frame["target_missing"], ROW_ID])

    def inputs(
        self,
        rows: bytes,
        data: DataContract,
        evaluation: EvaluationContract,
        history: Mapping[str, bytes] | None = None,
    ) -> AcceptanceInputs:
        # the acceptance rows' own demand is read here only as the history of *later* origins (F1)
        acc = self._acceptance(rows, [*FORECAST_OBS, *ic.FORECAST_CALENDAR])
        train = _parquet(self._history(history, self.history[0]), FORECAST_OBS, "forecast train rows")
        dev = _parquet(self._history(history, self.history[1]), FORECAST_OBS, "forecast dev rows")
        observed = pd.concat([train, dev, acc.loc[:, list(FORECAST_OBS)]], ignore_index=True)
        targets = acc.loc[~acc["target_missing"], [ROW_ID, "ts", *ic.FORECAST_CALENDAR]]
        if targets.empty:
            raise AcceptanceDataError("the acceptance split has no hour with an observed target")
        req = bd.forecast_requests(observed, targets)
        slices: dict[str, np.ndarray] = {}
        for spec in evaluation.slices:
            values = None
            if m := HOUR_RANGE.match(spec.definition):
                name, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
                if name in ic.FORECAST_CALENDAR and lo <= hi:
                    values = np.asarray([lo <= c[name] <= hi for c in req.calendars], dtype=bool)
            elif m := CALENDAR_EQ.match(spec.definition):
                name, v = m.group(1), int(m.group(2))
                if name in ic.FORECAST_CALENDAR:
                    values = np.asarray([c[name] == v for c in req.calendars], dtype=bool)
            if values is None:
                raise _unsupported(self.case, spec.name, spec.definition)
            slices[spec.name] = values
        clusters, blocks = ci_keys(evaluation, blocks={"day": req.days})
        missing = int(acc["target_missing"].sum())
        return AcceptanceInputs(
            row_ids=req.row_ids,
            records=req.records,
            slices=slices,
            clusters=clusters,
            blocks=blocks,
            days=req.days,
            latest_revealed=req.latest_revealed,
            notes=(
                f"note: coverage: {missing} of {len(acc)} acceptance hours have no observed target and are "
                f"not evaluated (counted, never imputed); {len(req.row_ids)} hours are evaluated",
                "note: requests: F1–F3 (336 hourly history entries known at the origin, unobserved hours "
                "null); every request carries the observed demand of earlier acceptance hours, so the hours "
                "are predicted in time order and never share a predict call with such an hour",
            ),
            context={"origins": req.origins},
        )

    def labels(self, rows: bytes, data: DataContract, row_ids: Sequence[str]) -> np.ndarray:
        column = data.label.column
        frame = self._acceptance(rows, [column])
        frame = frame.loc[~frame["target_missing"]]
        if len(frame) != len(row_ids) or set(frame[ROW_ID]) != set(row_ids):
            raise AcceptanceDataError("acceptance targets do not cover the scored hours exactly once")
        values: np.ndarray = np.asarray(
            frame.set_index(ROW_ID).loc[list(row_ids), column].to_numpy(dtype=np.float64), dtype=np.float64
        )
        if not np.isfinite(values).all():
            raise AcceptanceDataError("an hour flagged as observed has no target")
        return values

    def predictions(
        self,
        outputs: Sequence[Any],
        schema: Mapping[str, Any],
        manifest: CandidateManifest,
        inputs: AcceptanceInputs | None = None,
    ) -> np.ndarray:
        checked = _checked(outputs, schema)
        origins = (inputs.context.get("origins") if inputs is not None else None) or ()
        if len(origins) != len(checked):
            raise OutputSchemaError("the outputs cannot be matched to their requests' origins")
        wrong = 0
        for rec, origin in zip(checked, origins, strict=True):
            try:
                same = ic.parse_time(rec["target_time"]) == ic.parse_time(origin)
            except ic.TimeFormatError:
                same = False
            wrong += not same
        if wrong:
            raise OutputSchemaError(f"{wrong} outputs have a target_time that is not their request's origin")
        return _score_values(checked, "prediction")

    def metric_params(
        self, manifest: CandidateManifest, inputs: AcceptanceInputs | None = None
    ) -> dict[str, dict[str, float]]:
        require_interface(manifest, self.case)
        return {}


# ----------------------------------------------------------------------------- recommendation

RECO_K = ic.RECO_DEFAULT_K  # the contract's metrics are @10
RECO_SLICES = {
    "train期間に購入履歴がある顧客": True,
    "train期間に履歴がない顧客": False,
}


class RecommendationAdapter(_Adapter):
    case = "recommendation_demo"
    kind: TaskKind = "ranking"
    prediction_column = "items"
    history = ("data/splits/recommendation_demo/train.parquet", "data/splits/recommendation_demo/dev.parquet")

    def row_ids(self, rows: bytes) -> tuple[str, ...]:
        baskets = _parquet(rows, list(bd.BASKET_COLUMNS), "recommendation acceptance rows")
        return tuple(str(v) for v in bd.first_baskets(baskets)["invoice"])

    def inputs(
        self,
        rows: bytes,
        data: DataContract,
        evaluation: EvaluationContract,
        history: Mapping[str, bytes] | None = None,
    ) -> AcceptanceInputs:
        baskets = _parquet(rows, list(bd.BASKET_COLUMNS), "recommendation acceptance rows")  # no items
        if baskets.empty:
            raise AcceptanceDataError("the acceptance split has no rows")
        train = _parquet(self._history(history, self.history[0]), bd.LINE_COLUMNS, "recommendation train")
        dev = _parquet(self._history(history, self.history[1]), bd.LINE_COLUMNS, "recommendation dev")
        req = bd.recommendation_requests(train, dev, baskets, k=RECO_K)
        slices: dict[str, np.ndarray] = {}
        for spec in evaluation.slices:
            if spec.definition not in RECO_SLICES:
                raise _unsupported(self.case, spec.name, spec.definition)
            slices[spec.name] = req.known.copy() if RECO_SLICES[spec.definition] else ~req.known
        clusters, blocks = ci_keys(evaluation, clusters={"CustomerID": req.customers})
        known = int(req.known.sum())
        truncated = int((req.history_lines >= ic.RECO_MAX_HISTORY_LINES).sum())
        return AcceptanceInputs(
            row_ids=req.row_ids,
            records=req.records,
            slices=slices,
            clusters=clusters,
            blocks=blocks,
            notes=(
                f"note: population: {len(req.row_ids)} subjects, each customer's first acceptance basket "
                f"({known} with train-period history, {len(req.row_ids) - known} cold-start)",
                "note: requests: R1–R3 with the customer's own lines of the split files before as_of, as "
                f"they are (no further cleaning by the evaluator); {truncated} histories hold the most "
                f"recent {ic.RECO_MAX_HISTORY_LINES} lines",
            ),
            context={"k": RECO_K, "train_items": req.train_items, "catalog_size": len(req.train_items)},
        )

    def labels(self, rows: bytes, data: DataContract, row_ids: Sequence[str]) -> np.ndarray:
        column = data.label.column
        frame = _parquet(rows, ["InvoiceNo", column], "recommendation acceptance items")
        frame["InvoiceNo"] = frame["InvoiceNo"].astype(str)
        wanted = set(row_ids)
        basket = frame.loc[frame["InvoiceNo"].isin(wanted)]
        if basket[column].isna().any():
            raise AcceptanceDataError("a first basket has a line without an item")
        items = basket.groupby("InvoiceNo")[column].agg(lambda s: sorted({str(v) for v in s}))
        if set(items.index) != wanted:
            raise AcceptanceDataError("acceptance items do not cover the scored baskets exactly once")
        # every item of the basket stays relevant, also items outside the train catalog
        return as_ranking_array(items.loc[list(row_ids)].tolist())

    def label_notes(self, y_true: np.ndarray, inputs: AcceptanceInputs) -> list[str]:
        known = inputs.context.get("train_items", frozenset())
        total = outside = baskets = 0
        for rel in y_true:
            out = [i for i in rel if i not in known]
            total += len(rel)
            outside += len(out)
            baskets += bool(out)
        return [
            f"note: coverage: {outside} of {total} relevant items ({baskets} of {len(y_true)} baskets) are "
            "not among the train-period items; they stay relevant and count as misses"
        ]

    def predictions(
        self,
        outputs: Sequence[Any],
        schema: Mapping[str, Any],
        manifest: CandidateManifest,
        inputs: AcceptanceInputs | None = None,
    ) -> np.ndarray:
        checked = _checked(outputs, schema)
        context = inputs.context if inputs is not None else {}
        k = int(context.get("k", RECO_K))
        train_items: frozenset[str] = context.get("train_items", frozenset())
        size = len(train_items)  # the catalog size the evaluator counted, never the candidate's value
        want = min(k, size)
        problems = {"length": 0, "duplicates": 0, "outside_train_items": 0, "scores": 0}
        for rec in checked:
            items, scores = rec["items"], rec["scores"]
            problems["length"] += len(items) != want or len(scores) != len(items)
            problems["duplicates"] += len(set(items)) != len(items)
            problems["outside_train_items"] += any(i not in train_items for i in items)
            problems["scores"] += any(float(a) < float(b) for a, b in itertools.pairwise(scores))
        bad = {name: count for name, count in problems.items() if count}
        if bad:
            raise OutputSchemaError(
                f"ranking outputs break the interface (exactly {want} distinct train-period items with as "
                f"many non-increasing scores): {bad}"
            )
        return as_ranking_array(list(rec["items"]) for rec in checked)

    def metric_params(
        self, manifest: CandidateManifest, inputs: AcceptanceInputs | None = None
    ) -> dict[str, dict[str, float]]:
        require_interface(manifest, self.case)
        frozen = _frozen_int(manifest, "catalog_size", minimum=1)
        _frozen_str(manifest, "catalog_digest")
        trusted = (inputs.context.get("catalog_size") if inputs is not None else None) or 0
        if frozen != trusted:
            raise AcceptanceDataError(
                f"candidate {manifest.model_id} froze catalog_size {frozen}, not the {trusted} distinct "
                "items of the train period"
            )
        return {"catalog_coverage": {"catalog_size": float(trusted)}}

    def frozen_notes(self, manifest: CandidateManifest, inputs: AcceptanceInputs) -> list[str]:
        size = inputs.context.get("catalog_size")
        return [
            f"note: catalog: catalog_coverage divides by {size}, the distinct items of the train period "
            "counted by the evaluator (the candidate's frozen catalog_size equals it)"
        ]


# ----------------------------------------------------------------------------- vision

VISION_SLICE = re.compile(r"^label == (\d{1,2})$")
SCORE_FIELDS = tuple(f"score_{k}" for k in range(ic.VISION_CLASSES))


class VisionAdapter(_Adapter):
    case = "vision_demo"
    kind: TaskKind = "multiclass"
    prediction_column = "label"
    acceptance_name = "acceptance.npz"

    def _arrays(self, rows: bytes, keys: Sequence[str]) -> dict[str, np.ndarray]:
        try:
            with np.load(io.BytesIO(rows), allow_pickle=False) as z:
                out = {k: np.asarray(z[k]) for k in keys}
        except (OSError, ValueError, KeyError) as exc:
            raise AcceptanceDataError(
                f"vision acceptance rows are unreadable ({type(exc).__name__})"
            ) from exc
        return out

    def row_ids(self, rows: bytes) -> tuple[str, ...]:
        ids = tuple(str(v) for v in self._arrays(rows, ["row_ids"])["row_ids"])
        if len(set(ids)) != len(ids):
            raise AcceptanceDataError("vision acceptance row ids are not unique")
        return ids

    def inputs(
        self,
        rows: bytes,
        data: DataContract,
        evaluation: EvaluationContract,
        history: Mapping[str, bytes] | None = None,
    ) -> AcceptanceInputs:
        arrays = self._arrays(rows, ["images", "row_ids"])  # never the labels here
        images, ids = arrays["images"], tuple(str(v) for v in arrays["row_ids"])
        if images.ndim != 3 or len(images) != len(ids) or not ids:
            raise AcceptanceDataError("vision acceptance images do not match their row ids")
        if len(set(ids)) != len(ids):
            raise AcceptanceDataError("vision acceptance row ids are not unique")
        clusters, blocks = ci_keys(evaluation)
        return AcceptanceInputs(
            row_ids=ids,
            records=[bd.vision_request(img) for img in images],
            slices={},  # the class slices are defined on the labels: built after scoring
            clusters=clusters,
            blocks=blocks,
        )

    def labels(self, rows: bytes, data: DataContract, row_ids: Sequence[str]) -> np.ndarray:
        arrays = self._arrays(rows, ["labels", "row_ids"])
        ids = [str(v) for v in arrays["row_ids"]]
        labels = np.asarray(arrays["labels"])
        if len(ids) != len(labels) or set(ids) != set(row_ids) or len(ids) != len(row_ids):
            raise AcceptanceDataError("acceptance labels do not cover the scored rows exactly once")
        if labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= ic.VISION_CLASSES:
            raise AcceptanceDataError(f"vision labels must be integers 0..{ic.VISION_CLASSES - 1}")
        by_id = dict(zip(ids, labels.astype(np.int64).tolist(), strict=True))
        return np.asarray([by_id[r] for r in row_ids], dtype=np.int64)

    def label_slices(
        self, evaluation: EvaluationContract, y_true: np.ndarray, inputs: AcceptanceInputs
    ) -> dict[str, np.ndarray]:
        out = {}
        for spec in evaluation.slices:
            m = VISION_SLICE.match(spec.definition)
            if m is None or int(m.group(1)) >= ic.VISION_CLASSES:
                raise _unsupported(self.case, spec.name, spec.definition)
            out[spec.name] = np.asarray(y_true) == int(m.group(1))
        return out

    def predictions(
        self,
        outputs: Sequence[Any],
        schema: Mapping[str, Any],
        manifest: CandidateManifest,
        inputs: AcceptanceInputs | None = None,
    ) -> np.ndarray:
        checked = _checked(outputs, schema)
        sums = [sum(float(rec[f]) for f in SCORE_FIELDS) for rec in checked]
        off = sum(1 for total in sums if not math.isclose(total, 1.0, abs_tol=SUM_TOLERANCE))
        if off:
            raise OutputSchemaError(
                f"{off} outputs have class scores that do not sum to 1 within {SUM_TOLERANCE}"
            )
        return np.asarray([int(rec["label"]) for rec in checked], dtype=np.int64)

    def metric_params(
        self, manifest: CandidateManifest, inputs: AcceptanceInputs | None = None
    ) -> dict[str, dict[str, float]]:
        require_interface(manifest, self.case)
        frozen = manifest.inference_config.get("n_classes")
        if frozen is not None and (isinstance(frozen, bool) or frozen != ic.VISION_CLASSES):
            raise AcceptanceDataError(
                f"candidate {manifest.model_id} froze n_classes {frozen!r}, not {ic.VISION_CLASSES}"
            )
        n = float(ic.VISION_CLASSES)  # the class set comes from the interface, never the observed labels
        return {"macro_f1": {"n_classes": n}, "accuracy": {"n_classes": n}}


# ----------------------------------------------------------------------------- nlp

NLP_LENGTH = re.compile(r"^(?:(\d{1,5}) <= )?文字数 (<|<=|>|>=) (\d{1,5})$")


def length_mask(definition: str, lengths: np.ndarray) -> np.ndarray | None:
    """`<length> <op> N` or `A <= <length> < B`, where `<length>` is the contract's word for the number of
    characters (the literal in `NLP_LENGTH`; characters = code points); None if not of these forms."""
    m = NLP_LENGTH.match(definition)
    if m is None:
        return None
    lower, op, bound = m.group(1), m.group(2), int(m.group(3))
    if lower is not None and op not in ("<", "<="):
        return None
    ops = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal}
    mask = np.asarray(ops[op](lengths, bound), dtype=bool)
    if lower is not None:
        mask &= lengths >= int(lower)
    return mask


class NlpAdapter(_Adapter):
    case = "nlp_demo"
    kind: TaskKind = "binary"
    prediction_column = "score"
    score_field = "spam_score"

    def row_ids(self, rows: bytes) -> tuple[str, ...]:
        frame = _parquet(rows, [ROW_ID], "nlp acceptance rows")
        _unique_ids(frame, "nlp acceptance")
        return tuple(frame[ROW_ID])

    def inputs(
        self,
        rows: bytes,
        data: DataContract,
        evaluation: EvaluationContract,
        history: Mapping[str, bytes] | None = None,
    ) -> AcceptanceInputs:
        frame = _parquet(rows, [ROW_ID, "text", "dup_group"], "nlp acceptance rows")  # no label
        _unique_ids(frame, "nlp acceptance")
        if frame.empty:
            raise AcceptanceDataError("the acceptance split has no rows")
        texts = frame["text"].tolist()
        bad = sum(1 for t in texts if bd.n1_problem(t) is not None)
        if bad:
            raise AcceptanceDataError(
                f"{bad} acceptance texts violate N1 (they are never repaired or dropped)"
            )
        lengths = np.asarray([len(t) for t in texts], dtype=np.int64)
        slices: dict[str, np.ndarray] = {}
        for spec in evaluation.slices:
            mask = length_mask(spec.definition, lengths)
            if mask is None:
                raise _unsupported(self.case, spec.name, spec.definition)
            slices[spec.name] = mask
        if frame["dup_group"].isna().any():
            raise AcceptanceDataError("nlp duplicate groups are missing")
        groups = frame["dup_group"].astype(str).to_numpy(dtype=object)
        clusters, blocks = ci_keys(evaluation, clusters={"dup_group": groups})
        return AcceptanceInputs(
            row_ids=tuple(frame[ROW_ID]),
            records=[bd.nlp_request(t) for t in texts],
            slices=slices,
            clusters=clusters,
            blocks=blocks,
        )

    def labels(self, rows: bytes, data: DataContract, row_ids: Sequence[str]) -> np.ndarray:
        column = data.label.column
        frame = _parquet(rows, [ROW_ID, column], "nlp acceptance labels")
        return binary_labels(frame, column, data.label.positive_value, row_ids)

    def predictions(
        self,
        outputs: Sequence[Any],
        schema: Mapping[str, Any],
        manifest: CandidateManifest,
        inputs: AcceptanceInputs | None = None,
    ) -> np.ndarray:
        return _score_values(_checked(outputs, schema), self.score_field)

    def metric_params(
        self, manifest: CandidateManifest, inputs: AcceptanceInputs | None = None
    ) -> dict[str, dict[str, float]]:
        require_interface(manifest, self.case)
        _direction(manifest, ic.NLP_SCORE_DIRECTION)
        return {"ham_false_positive_rate": {"threshold": _frozen_number(manifest, "threshold")}}


# ----------------------------------------------------------------------------- registry

ADAPTERS: dict[str, CaseAdapter] = {
    "anomaly_demo": AnomalyAdapter(),
    "fraud_demo": FraudAdapter(),
    "forecast_demo": ForecastAdapter(),
    "recommendation_demo": RecommendationAdapter(),
    "vision_demo": VisionAdapter(),
    "nlp_demo": NlpAdapter(),
}


def adapter_for(case: str) -> CaseAdapter:
    try:
        return ADAPTERS[case]
    except KeyError:
        raise CaseNotSupported(f"no acceptance adapter for case {case!r} (only {sorted(ADAPTERS)})") from None
