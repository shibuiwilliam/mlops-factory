"""Explanation units of the anomaly case (E01): the six request inputs of AI4I 2020.

- Units: one per input of the data contract (`role: feature`): `Type` and the five numeric readings
  (unit set `anomaly-inputs/1`; exactly one category and five float inputs are required, otherwise
  the unit definition no longer fits and a new version is needed).
- Reference: the dev split's median for a numeric input and its most frequent value for `Type`
  (a tie goes to the smallest value). Both are aggregates of the candidate's own dev rows.
- Explained output: `anomaly_score` (larger = more anomalous); the frozen `threshold` of the output
  gives the counterfactual cue of local explanations (`review_recommended == score >= threshold`).
- Metric: the evaluation contract's primary metric (`average_precision`) with the dev labels
  (`Machine failure == 1`); the CI method must be `paired_bootstrap` (rows are independent).

The request is built here from the contract's feature columns, like the acceptance evaluator does,
not with the agent-side `mlops_factory.cases.anomaly_demo` code.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory import caseids
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation.bootstrap import RowSampler, Sampler
from mlops_factory.evaluation.metrics import get_metric
from mlops_factory.explain import data as dd
from mlops_factory.explain.scoring import ExplanationError, field_score
from mlops_factory.explain.specs import CaseContext
from mlops_factory.explain.units import FieldUnit, FieldUnits
from mlops_factory.paths import FactoryPaths

CASE = caseids.active("anomaly_demo")
UNIT_SET = "anomaly-inputs/1"
SCORE_FIELD = "anomaly_score"
THRESHOLD_FIELD = "threshold"
N_NUMERIC = 5


def median_of(values: pd.Series, name: str) -> float:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ExplanationError(f"dev values of {name!r} are missing or not finite; no median reference")
    return float(np.median(arr))


def mode_of(values: pd.Series, name: str) -> str:
    if values.isna().any() or values.empty:
        raise ExplanationError(f"dev values of {name!r} are missing; no mode reference")
    counts = values.astype(str).value_counts()
    top = int(counts.max())
    return min(str(v) for v, c in counts.items() if int(c) == top)


def units_from(frame: pd.DataFrame, columns: list[tuple[str, str]]) -> FieldUnits:
    members = []
    for name, dtype in columns:
        if dtype == "category":
            members.append(FieldUnit(name, (name,), {name: mode_of(frame[name], name)}, "dev mode"))
        else:
            members.append(FieldUnit(name, (name,), {name: median_of(frame[name], name)}, "dev median"))
    return FieldUnits(UNIT_SET, tuple(members))


class AnomalySpec:
    _score = staticmethod(field_score(SCORE_FIELD))

    @property
    def case(self) -> str:
        return CASE

    @property
    def score_field(self) -> str:
        return SCORE_FIELD

    def score(self, output: Mapping[str, Any]) -> float:
        return self._score(output)

    def threshold(self, output: Mapping[str, Any]) -> float | None:
        value = output.get(THRESHOLD_FIELD)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        return float(value)

    def context(self, paths: FactoryPaths, manifest: CandidateManifest) -> CaseContext:
        if manifest.case != CASE:
            raise ExplanationError(f"candidate is for case {manifest.case}, not {CASE}")
        contracts = dd.case_contracts(paths, manifest)
        cols = dd.feature_columns(contracts.data)
        kinds = sorted(dtype for _, dtype in cols)
        if kinds != ["category", *(["float"] * N_NUMERIC)]:
            raise ExplanationError(
                f"{UNIT_SET} expects one category and {N_NUMERIC} float inputs; the data contract has "
                f"{kinds} (a new unit set version is needed)"
            )
        label = contracts.data.label.column
        names = [n for n, _ in cols]
        raw, file_digest = dd.split_file(paths, manifest, dd.dev_file(CASE))
        frame = dd.read_parquet(raw, [dd.ROW_ID, label, *names], "dev split of anomaly")
        records = frame.loc[:, names].to_dict(orient="records")
        requests = [{n: dd.convert(r[n], dtype) for n, dtype in cols} for r in records]
        y = dd.binary_labels(frame[label], contracts.data.label.positive_value, "dev labels of anomaly")
        evaluation = contracts.evaluation
        metric = evaluation.primary_metric.name
        if get_metric(metric).direction != evaluation.primary_metric.direction:
            raise ExplanationError(f"metric {metric}: contract and registry disagree on the direction")
        return CaseContext(
            contracts=contracts,
            dev_file=file_digest,
            row_ids=tuple(frame[dd.ROW_ID]),
            requests=requests,
            y_true=y,
            units=units_from(frame, cols),
            metric=metric,
            metric_params={},
        )

    def request(self, context: CaseContext, record: Mapping[str, Any]) -> dict[str, Any]:
        return dd.trusted_request(record, dd.feature_columns(context.contracts.data))

    def label_counts(self, y_true: np.ndarray) -> tuple[int | None, int | None]:
        positives = int(np.sum(y_true == 1))
        return positives, int(len(y_true) - positives)

    def sampler(self, context: CaseContext, rows: np.ndarray) -> Sampler:
        method = context.contracts.evaluation.ci.method
        if method != "paired_bootstrap":
            raise ExplanationError(f"anomaly rows are independent; CI method {method} is not supported here")
        return RowSampler(len(rows))


SPEC = AnomalySpec()
