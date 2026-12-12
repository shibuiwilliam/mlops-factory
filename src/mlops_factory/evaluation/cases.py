"""Trusted-side case adapters for acceptance evaluation (G02, ADR-0024).

An adapter knows, for one case, where the operator's acceptance rows are, which columns are the
inputs a candidate may see, how labels and slice masks are built, which output field is the
prediction, and which values frozen into a candidate parameterize the metrics. Everything it uses
comes from the protected data/evaluation contracts and the candidate manifest, never from the
case's own (agent-editable) pipeline code:

- inputs: the data contract's `role: feature` columns, converted per declared dtype; the row id,
  the label and every forbidden/id column are dropped before records are built;
- the acceptance file is read once (`read_rows`); its digest is checked on those bytes and the
  inputs and labels are parsed from the same bytes, so rewriting the file later changes nothing;
- labels: the data contract's label column (`== positive_value`), decoded only after all predictions
  have been collected, and aligned to the prediction rows by row id on the trusted side;
- slices: the evaluation contract's `<feature> == '<value>'` definitions, parsed strictly (the same
  rule as `cases/anomaly_demo/evaldata.py`; never evaluated as code), computed from the input columns;
- outputs: every batch is copied into plain builtin values as soon as `predict` returns
  (`plain_outputs`: exactly `dict` records, base-class copies of numbers, strings and lists), so a
  candidate cannot change an output after returning it; every record must then match the
  candidate's frozen output schema exactly (field set and dtypes, finite numbers); the prediction
  is the declared score field. Values a candidate reports about itself (its alert decision, its
  threshold) are type-checked, never checked against their declared rule, and never used.

This module holds the adapter protocol, the generic helpers and the anomaly adapter (G02). The
adapters of fraud, forecast, recommendation, vision and nlp (G04, ADR-0035) are in
`case_adapters.py`, which also holds the registry (`ADAPTERS`, `adapter_for`); they build requests
with the trusted builders of `builders.py` and may additionally declare history files (split files
read once and verified against the candidate's split manifest), CI clusters/blocks, day ids, batching
constraints (`latest_revealed`), label-defined slices and report notes. The anomaly adapter declares
none of these, so its evaluation is unchanged.
"""

from __future__ import annotations

import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from mlops_factory.contracts.contracts import DataContract, EvaluationContract
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.interfaces.evaluation import TaskKind
from mlops_factory.paths import FactoryPaths

SLICE_RULE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _\[\]]*?)\s*==\s*'([^'\\]{1,64})'\s*$")
ROW_ID = "row_id"


class AcceptanceDataError(ValueError):
    """The acceptance rows, labels or slice definitions cannot be used."""


class OutputSchemaError(ValueError):
    """A candidate's outputs do not match its frozen output schema."""


class CoverageError(ValueError):
    """A candidate did not return exactly one output per acceptance row."""


class CaseNotSupported(LookupError):
    pass


@dataclass(frozen=True)
class AcceptanceInputs:
    row_ids: tuple[str, ...]
    records: Sequence[dict[str, Any]]  # requests only (a list, or `builders.LazyRequests`)
    slices: dict[str, np.ndarray]  # slice name -> boolean mask (from the inputs, never the labels)
    clusters: np.ndarray | None = None  # CI cluster id per row (`ci.method: cluster_bootstrap`)
    blocks: np.ndarray | None = None  # orderable time-unit id per row (`ci.method: block_bootstrap`)
    days: np.ndarray | None = None  # UTC day per row (metrics with a per-day cap)
    latest_revealed: np.ndarray | None = None
    """Per row: the latest earlier row whose label/target its request carries (-1: none). Such rows
    never share a `predict` call; None = no constraint (plain `max_batch` batches)."""
    notes: tuple[str, ...] = ()  # report notes about the population (counts only)
    context: Mapping[str, Any] = field(default_factory=dict)  # adapter data for the output checks


@dataclass(frozen=True)
class OutputField:
    name: str
    dtype: str
    direction: str | None = None


class CaseAdapter(Protocol):
    case: str
    kind: TaskKind
    prediction_column: str
    shared_params: tuple[tuple[str, str], ...]
    """(metric, parameter) pairs that candidate and baseline must have frozen with the same value
    (a paired comparison under two different review caps compares nothing)."""

    def acceptance_file(self, paths: FactoryPaths) -> Path: ...

    def history_files(self, paths: FactoryPaths) -> tuple[Path, ...]:
        """Further files (below `.factory`) the requests are built from; each must be listed in the
        candidate's split manifest and is read once (empty: the acceptance rows alone)."""
        ...

    def read_rows(self, paths: FactoryPaths) -> bytes: ...

    def row_ids(self, rows: bytes) -> tuple[str, ...]: ...

    def inputs(
        self,
        rows: bytes,
        data: DataContract,
        evaluation: EvaluationContract,
        history: Mapping[str, bytes] | None = None,
    ) -> AcceptanceInputs:
        """`history`: {path relative to `.factory`: verified bytes} of `history_files`."""
        ...

    def labels(self, rows: bytes, data: DataContract, row_ids: Sequence[str]) -> np.ndarray: ...

    def label_slices(
        self, evaluation: EvaluationContract, y_true: np.ndarray, inputs: AcceptanceInputs
    ) -> dict[str, np.ndarray]:
        """Slices defined on the labels (vision `label == k`), built after all predictions."""
        ...

    def label_notes(self, y_true: np.ndarray, inputs: AcceptanceInputs) -> list[str]:
        """Aggregate report notes that need the labels (counts only)."""
        ...

    def predictions(
        self,
        outputs: Sequence[Any],
        schema: Mapping[str, Any],
        manifest: CandidateManifest,
        inputs: AcceptanceInputs | None = None,
    ) -> np.ndarray: ...

    def metric_params(
        self, manifest: CandidateManifest, inputs: AcceptanceInputs | None = None
    ) -> dict[str, dict[str, float]]: ...

    def frozen_notes(self, manifest: CandidateManifest, inputs: AcceptanceInputs) -> list[str]:
        """Report notes on the frozen values a metric uses (counts only)."""
        ...


# ----------------------------------------------------------------------------- generic helpers


def feature_columns(data: DataContract) -> list[tuple[str, str]]:
    cols: list[tuple[str, str]] = [(c.name, str(c.dtype)) for c in data.columns if c.role == "feature"]
    forbidden = set(data.forbidden_features) | {data.label.column, data.row_id, ROW_ID}
    leaked = sorted(n for n, _ in cols if n in forbidden)
    if leaked or not cols:
        raise AcceptanceDataError(f"data contract feature list is unusable (forbidden: {leaked})")
    return cols


def _convert(value: Any, dtype: str) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None  # the predictor rejects a missing value; it is never imputed here
    if dtype in ("category", "str", "text"):
        return str(value)
    if dtype == "float":
        return float(value)
    if dtype == "int":
        return int(value)
    if dtype == "bool":
        return bool(value)
    raise AcceptanceDataError(f"dtype {dtype!r} has no acceptance record conversion")


def slice_masks(
    evaluation: EvaluationContract, frame: pd.DataFrame, allowed: Sequence[str]
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for spec in evaluation.slices:
        m = SLICE_RULE.match(spec.definition)
        if m is None or m.group(1) not in allowed:
            raise AcceptanceDataError(f"slice {spec.name}: unsupported definition {spec.definition!r}")
        out[spec.name] = (frame[m.group(1)].astype(str) == m.group(2)).to_numpy(dtype=bool)
    return out


def output_fields(schema: Mapping[str, Any]) -> list[OutputField]:
    fields = schema.get("fields")
    if not isinstance(fields, list) or not fields:
        raise OutputSchemaError("the candidate's output schema declares no fields")
    out = []
    for f in fields:
        if (
            not isinstance(f, Mapping)
            or not isinstance(f.get("name"), str)
            or not isinstance(f.get("dtype"), str)
        ):
            raise OutputSchemaError("the candidate's output schema has a malformed field")
        direction = f.get("direction")
        out.append(OutputField(f["name"], f["dtype"], direction if isinstance(direction, str) else None))
    if len({f.name for f in out}) != len(out):
        raise OutputSchemaError("the candidate's output schema repeats a field")
    return out


def _value_ok(value: Any, dtype: str) -> bool:
    if dtype == "float":
        if isinstance(value, bool) or not isinstance(value, int | float):
            return False
        try:
            return math.isfinite(float(value))
        except OverflowError:  # an int beyond the float range is not a finite float
            return False
    if dtype == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if dtype == "bool":
        return isinstance(value, bool)
    if dtype in ("str", "category"):
        return isinstance(value, str)
    if dtype == "list[str]":  # a JSON list (never a tuple or a string), no missing elements
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    if dtype == "list[float]":
        return isinstance(value, list) and all(_value_ok(v, "float") for v in value)
    return False


def _plain_value(value: Any, *, nested: bool = False) -> Any:
    """A copy made of builtin values only. Base-class methods read the stored value, so a subclass
    cannot compute another one later; anything else is returned as is and fails the type check."""
    if value is None or value is True or value is False:
        return value
    if isinstance(value, float):
        return float.__float__(value)
    if isinstance(value, int):
        return int.__int__(value)
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, list) and not nested:
        return [_plain_value(v, nested=True) for v in list.copy(value)]
    return value


def plain_outputs(outputs: object) -> list[Any]:
    """The outputs of one `predict` call, copied into plain builtin values when it returns.

    The evaluator keeps only these copies: a candidate that keeps the objects it returned (or
    returns a mapping that computes values on read) cannot change an output once later requests
    reveal that row's label or target. A record must be exactly a `dict`; another mapping is
    refused. Raises `CoverageError` for a result that is not a list (or tuple) of outputs."""
    if isinstance(outputs, list):
        items = list.copy(outputs)
    elif isinstance(outputs, tuple):
        items = list(tuple.__iter__(outputs))
    else:
        raise CoverageError("the candidate did not return a list of outputs")
    out: list[Any] = []
    for rec in items:
        if type(rec) is dict:
            out.append(
                {(str.__str__(k) if isinstance(k, str) else k): _plain_value(v) for k, v in dict.items(rec)}
            )
        elif isinstance(rec, Mapping):
            raise OutputSchemaError(f"an output is a {type(rec).__name__}, not a plain object")
        else:
            out.append(rec)  # not an object: `check_outputs` reports it
    return out


def check_outputs(outputs: Sequence[Any], expected: int, fields: Sequence[OutputField]) -> None:
    """Exactly `expected` records, each with exactly the schema's fields and valid values."""
    if not isinstance(outputs, Sequence) or isinstance(outputs, str | bytes | Mapping):
        raise CoverageError("the candidate did not return a list of outputs")
    if len(outputs) != expected:
        raise CoverageError(f"the candidate returned {len(outputs)} outputs for {expected} acceptance rows")
    names = {f.name for f in fields}
    bad_shape = bad_value = 0
    first: str | None = None
    for rec in outputs:
        if not isinstance(rec, Mapping) or set(rec) != names:
            bad_shape += 1
            if first is None:
                # schema names and counts only: keys chosen by the candidate are never echoed
                if isinstance(rec, Mapping):
                    missing = sorted(names - set(rec))
                    extra = len(set(rec) - names)
                    first = f"missing schema fields {missing}, {extra} fields outside the schema"
                else:
                    first = f"an output is a {type(rec).__name__}, not an object"
            continue
        for f in fields:
            if not _value_ok(rec[f.name], f.dtype):
                bad_value += 1
                if first is None:
                    first = f"field {f.name!r} is not a valid {f.dtype}"
                break
    if bad_shape or bad_value:
        raise OutputSchemaError(
            f"{bad_shape} outputs with the wrong fields and {bad_value} with invalid values "
            f"(first problem: {first})"
        )


def _frozen_number(manifest: CandidateManifest, key: str) -> float:
    value = manifest.inference_config.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise AcceptanceDataError(f"candidate {manifest.model_id} has no finite frozen {key!r}")
    return float(value)


# ----------------------------------------------------------------------------- anomaly


class AnomalyAdapter:
    case = "anomaly_demo"
    kind: TaskKind = "binary"
    prediction_column = "score"
    shared_params: tuple[tuple[str, str], ...] = ()  # each model's own frozen cut (ADR-0022)
    score_field = "anomaly_score"
    score_direction = "higher_is_more_anomalous"

    def acceptance_file(self, paths: FactoryPaths) -> Path:
        return paths.operator / "acceptance" / self.case / "acceptance.parquet"

    def history_files(self, paths: FactoryPaths) -> tuple[Path, ...]:
        return ()  # one row is one independent request

    def read_rows(self, paths: FactoryPaths) -> bytes:
        """The acceptance file's bytes, read once: the digest is checked on these bytes and every
        later parse (inputs, labels) uses them, so a file rewritten afterwards changes nothing."""
        path = self.acceptance_file(paths)
        if path.is_symlink() or not path.is_file():
            raise AcceptanceDataError(f"acceptance rows of {self.case} are missing")
        try:
            return path.read_bytes()
        except OSError as exc:
            raise AcceptanceDataError(
                f"acceptance rows of {self.case} are unreadable ({type(exc).__name__})"
            ) from exc

    def _frame(self, rows: bytes, columns: list[str]) -> pd.DataFrame:
        try:
            frame = pd.read_parquet(io.BytesIO(rows), columns=columns)
        except (OSError, ValueError, KeyError) as exc:
            raise AcceptanceDataError(
                f"acceptance rows of {self.case} are unreadable ({type(exc).__name__})"
            ) from exc
        frame[ROW_ID] = frame[ROW_ID].astype(str)
        if frame[ROW_ID].duplicated().any():
            raise AcceptanceDataError("acceptance row ids are not unique")
        return frame

    def row_ids(self, rows: bytes) -> tuple[str, ...]:
        return tuple(self._frame(rows, [ROW_ID])[ROW_ID])

    def inputs(
        self,
        rows: bytes,
        data: DataContract,
        evaluation: EvaluationContract,
        history: Mapping[str, bytes] | None = None,
    ) -> AcceptanceInputs:
        cols = feature_columns(data)
        names = [n for n, _ in cols]
        frame = self._frame(rows, [ROW_ID, *names])  # the label column is not decoded here
        if frame.empty:
            raise AcceptanceDataError("the acceptance split has no rows")
        raw = frame.loc[:, names].to_dict(orient="records")
        records = [{n: _convert(r[n], dtype) for n, dtype in cols} for r in raw]
        return AcceptanceInputs(
            row_ids=tuple(frame[ROW_ID]),
            records=records,
            slices=slice_masks(evaluation, frame, names),
        )

    def labels(self, rows: bytes, data: DataContract, row_ids: Sequence[str]) -> np.ndarray:
        column = data.label.column
        frame = self._frame(rows, [ROW_ID, column])
        if len(frame) != len(row_ids) or set(frame[ROW_ID]) != set(row_ids):
            raise AcceptanceDataError("acceptance labels do not cover the scored rows exactly once")
        aligned = frame.set_index(ROW_ID).loc[list(row_ids), column]
        positive = data.label.positive_value
        if positive is None:
            raise AcceptanceDataError("the data contract declares no positive label value")
        missing = aligned.isna().to_numpy()
        values = (aligned.astype(str) == str(positive)).to_numpy(dtype=np.float64)
        if missing.any():  # an unknown label stays unknown (the gate reports it as undefined)
            values[missing] = np.nan
            return np.asarray(values)
        return np.asarray(values.astype(np.int64))

    def label_slices(
        self, evaluation: EvaluationContract, y_true: np.ndarray, inputs: AcceptanceInputs
    ) -> dict[str, np.ndarray]:
        return {}  # anomaly slices come from the input columns

    def label_notes(self, y_true: np.ndarray, inputs: AcceptanceInputs) -> list[str]:
        return []

    def predictions(
        self,
        outputs: Sequence[Any],
        schema: Mapping[str, Any],
        manifest: CandidateManifest,
        inputs: AcceptanceInputs | None = None,
    ) -> np.ndarray:
        fields = output_fields(schema)
        score = next((f for f in fields if f.name == self.score_field), None)
        if score is None or score.dtype != "float" or score.direction != self.score_direction:
            raise OutputSchemaError(
                f"the output schema does not declare {self.score_field!r} as a float with direction "
                f"{self.score_direction!r}"
            )
        check_outputs(outputs, len(outputs), fields)
        return np.asarray([float(rec[self.score_field]) for rec in outputs], dtype=np.float64)

    def frozen_notes(self, manifest: CandidateManifest, inputs: AcceptanceInputs) -> list[str]:
        return []  # the alert-rate notes come from the gate

    def metric_params(
        self, manifest: CandidateManifest, inputs: AcceptanceInputs | None = None
    ) -> dict[str, dict[str, float]]:
        """Each model's own frozen cut (ADR-0022): never re-derived on the acceptance rows."""
        if manifest.inference_config.get("score_direction") != self.score_direction:
            raise AcceptanceDataError(f"candidate {manifest.model_id} has another score direction")
        return {
            "recall_at_alert_rate": {
                "alert_rate": _frozen_number(manifest, "alert_rate_cap"),
                "threshold": _frozen_number(manifest, "threshold"),
            }
        }
