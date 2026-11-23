"""Reference profiles for drift checks, built from train/dev only (O02).

A `Baseline` holds aggregates of a reference population: per numeric field the fixed PSI bin edges, the
counts per bin and a quantile sketch (for KS); per categorical field the counts per known category; the
label distribution; and, for the concept signal, the primary metric on the reference cohort with its
bootstrap replicates. It never holds a row, an identifier or a text. The bin edges are cut once on the
whole reference and reused for every window and every season (D03's rule: bins are fixed by the
reference, never re-cut on the data being checked).

Optional seasonal references (`season_column`, e.g. hour of day): the same fields profiled per season
value on the same edges. A window is then compared with the mixture of the seasons it contains, so an
ordinary seasonal change is not reported as drift (X21).

Acceptance data is refused: a baseline is built from `train`, `dev` or a replay of them, and every
reference row must be assigned to that split by the case's split assignment (row-level check, counts
only in errors). File-level checks for references read from disk are in `guard.check_reference_file`.

The concept reference records the rows it was computed from (`ConceptSource`: their split, count and
the digest of their row ids, checked against the split assignment; L02, the O02 follow-up of ADR-0020).
A model scored on its own training rows makes every later window look degraded, so `build_baseline`
also takes an out-of-sample concept cohort (`ConceptCohort`, e.g. held-out dev rows) apart from the rows
of the profiles; the stored `Baseline.split` names the profiles' rows, `concept.source.split` the concept
rows. A reference without a recorded source (`source` None, omitted from the document) says so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from mlops_factory.canonical import digest_bytes, digest_json, loads_strict
from mlops_factory.contracts.base import (
    CaseId,
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    NonNegInt,
    UtcDateTime,
)
from mlops_factory.evaluation.bootstrap import RowSampler, replicate, rng_for
from mlops_factory.evaluation.metrics import get_metric
from mlops_factory.lineage.docs import doc_bytes, write_once
from mlops_factory.monitoring.drift.config import FeatureSpec, MonitoringConfig, feature_key
from mlops_factory.monitoring.drift.guard import AcceptanceRefused, check_split_rows
from mlops_factory.monitoring.drift.stats import QuantileSketch, bin_counts, fixed_bin_edges
from mlops_factory.paths import FactoryPaths

BASELINE_SCHEMA = "factory.monitoring.drift_baseline/v1"
ALLOWED_SPLITS = ("train", "dev", "train+dev", "replay")
# the split assignment each declared reference split must match, row by row (D02)
SPLIT_ROWS: dict[str, frozenset[str]] = {
    "train": frozenset({"train"}),
    "dev": frozenset({"dev"}),
    "train+dev": frozenset({"train", "dev"}),
    "replay": frozenset({"train", "dev"}),
}
ROW_ID = "row_id"


class BaselineError(ValueError):
    """The reference cannot support a baseline (acceptance split, missing field, no values)."""


class NumericProfile(FactoryModel):
    kind: Literal["numeric"] = "numeric"
    n: NonNegInt
    missing: NonNegInt
    edges: list[float]
    counts: list[NonNegInt]
    quantiles: list[float]
    mean: float | None
    std: float | None


class CategoricalProfile(FactoryModel):
    kind: Literal["categorical"] = "categorical"
    n: NonNegInt
    missing: NonNegInt
    counts: dict[str, NonNegInt]


Profile = Annotated[NumericProfile | CategoricalProfile, Field(discriminator="kind")]


class Population(FactoryModel):
    rows: NonNegInt
    fields: dict[Identifier, Profile]


class ConceptSource(FactoryModel):
    """Where the concept reference's rows come from (never the rows themselves)."""

    split: Literal["train", "dev", "train+dev", "replay"]
    rows: NonNegInt
    rows_digest: Digest
    """Digest of the row ids, in order (the rows are not kept)."""
    verified: bool
    """Every row id was checked against the case's split assignment for `split`."""
    labels: NonEmptyStr | None = None
    """How the labels were observed (e.g. after the corrections are due), when it matters."""


class ConceptReference(FactoryModel):
    metric: Identifier
    params: dict[Identifier, float]
    value: float
    replicates: list[float]
    n: NonNegInt
    resamples: NonNegInt
    seed: NonNegInt
    source: ConceptSource | None = Field(default=None, exclude_if=lambda v: v is None)
    """The rows the reference was computed from; None (omitted) = not recorded."""


@dataclass(frozen=True)
class ConceptCohort:
    """Out-of-sample rows for the concept reference, apart from the profile rows of a baseline."""

    labels: np.ndarray | Sequence[object]
    predictions: np.ndarray | Sequence[float]
    row_ids: Sequence[object]
    split: str
    labels_note: str | None = None


class Baseline(FactoryModel):
    schema_version: Literal["factory.monitoring.drift_baseline/v1"]
    case: CaseId
    split: Literal["train", "dev", "train+dev", "replay"]
    data: Digest
    """Digest of the reference rows the profiles were computed from (the rows are not kept)."""
    inputs: Population
    outputs: Population | None = None
    labels: Population | None = None
    concept: ConceptReference | None = None
    season_column: Identifier | None = None
    seasonal_inputs: dict[str, Population] = {}
    seasonal_outputs: dict[str, Population] = {}
    created_at: UtcDateTime


# ---------------------------------------------------------------- column conversion


def numeric_column(s: pd.Series) -> tuple[np.ndarray, int]:
    """(float values with NaN for missing/invalid, count of present values that are not numbers)."""
    present = s.notna().to_numpy()
    if pd.api.types.is_bool_dtype(s):
        values = np.full(len(s), np.nan)
        return values, int(present.sum())
    coerced = pd.to_numeric(s, errors="coerce")
    values = coerced.to_numpy(dtype=float, na_value=np.nan)
    values[~np.isfinite(values)] = np.nan
    invalid = int((present & ~coerced.notna().to_numpy()).sum())
    return values, invalid


def categorical_column(s: pd.Series | np.ndarray | Sequence[object]) -> np.ndarray:
    """Object array of category strings, None for missing. Booleans become 'true'/'false' and integral
    numbers lose a decimal part, so 1, 1.0 and "1" are the same category (labels, codes, seasons)."""
    values = s.tolist() if isinstance(s, pd.Series | np.ndarray) else list(s)
    out = np.empty(len(values), dtype=object)
    for i, v in enumerate(values):
        if v is None or v is pd.NA or (isinstance(v, float | np.floating) and not np.isfinite(v)):
            out[i] = None
        elif isinstance(v, bool | np.bool_):
            out[i] = "true" if v else "false"
        elif isinstance(v, int | float | np.integer | np.floating) and float(v).is_integer():
            out[i] = str(int(v))
        else:
            out[i] = str(v)
    return out


def frame_digest(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    """Digest of the given columns' values (row order matters); used to name windows and references."""
    cols = [c for c in columns if c in frame.columns]
    hashed = pd.util.hash_pandas_object(frame[cols].astype("object"), index=False).to_numpy()
    return digest_json(
        {"columns": cols, "rows": len(frame), "values": digest_bytes(np.ascontiguousarray(hashed).tobytes())}
    )


# ---------------------------------------------------------------- profiles


def _numeric_profile(values: np.ndarray, edges: Sequence[float]) -> NumericProfile:
    x = values[np.isfinite(values)]
    if x.size == 0:
        return NumericProfile(
            n=0,
            missing=len(values),
            edges=list(edges),
            counts=[0] * (len(edges) + 1),
            quantiles=[],
            mean=None,
            std=None,
        )
    return NumericProfile(
        n=int(x.size),
        missing=int(len(values) - x.size),
        edges=list(edges),
        counts=[int(c) for c in bin_counts(x, edges)],
        quantiles=list(QuantileSketch.of(x).quantiles),
        mean=round(float(x.mean()), 9),
        std=round(float(x.std(ddof=0)), 9),
    )


def _categorical_profile(values: np.ndarray, spec: FeatureSpec) -> CategoricalProfile:
    present = [v for v in values if v is not None]
    counts: dict[str, int] = {c: 0 for c in spec.categories or ()}
    for v in present:
        if spec.categories is not None and v not in counts:
            continue  # outside the declared closed set: never part of the reference
        counts[v] = counts.get(v, 0) + 1
    return CategoricalProfile(n=sum(counts.values()), missing=len(values) - len(present), counts=counts)


def _edges_for(frame: pd.DataFrame, specs: Sequence[FeatureSpec], bins: int) -> dict[str, tuple[float, ...]]:
    edges: dict[str, tuple[float, ...]] = {}
    for spec in specs:
        if spec.kind == "numeric":
            values, _ = numeric_column(frame[spec.name])
            if not np.isfinite(values).any():
                raise BaselineError(f"{spec.name}: no finite reference values")
            edges[spec.key] = fixed_bin_edges(values, bins)
    return edges


def population(
    frame: pd.DataFrame, specs: Sequence[FeatureSpec], edges: Mapping[str, Sequence[float]]
) -> Population:
    fields: dict[str, NumericProfile | CategoricalProfile] = {}
    for spec in specs:
        if spec.kind not in ("numeric", "categorical"):
            continue  # text/image/items statistics are not implemented here (O03)
        if spec.name not in frame.columns:
            raise BaselineError(f"reference lacks the monitored field {spec.name!r}")
        if spec.kind == "numeric":
            values, _ = numeric_column(frame[spec.name])
            fields[spec.key] = _numeric_profile(values, edges[spec.key])
        else:
            fields[spec.key] = _categorical_profile(categorical_column(frame[spec.name]), spec)
    return Population(rows=len(frame), fields=fields)


def _seasonal(
    frame: pd.DataFrame,
    specs: Sequence[FeatureSpec],
    edges: Mapping[str, Sequence[float]],
    season: pd.Series,
) -> dict[str, Population]:
    keys = season_labels(season)
    out: dict[str, Population] = {}
    for value in sorted({k for k in keys if k is not None}):
        out[value] = population(frame.loc[keys == value], specs, edges)
    return out


def build_baseline(
    config: MonitoringConfig,
    inputs: pd.DataFrame,
    *,
    split: str,
    created_at: datetime,
    paths: FactoryPaths,
    row_ids: Sequence[object] | None = None,
    outputs: pd.DataFrame | None = None,
    labels: pd.Series | np.ndarray | None = None,
    predictions_for_concept: np.ndarray | None = None,
    concept_cohort: ConceptCohort | None = None,
) -> Baseline:
    """Profiles of a train/dev reference. `outputs` (the predictor's output fields on the same rows) and
    `labels` are optional; `predictions_for_concept` (aligned with `labels`) adds the concept reference
    computed on the same rows, `concept_cohort` one computed on other (out-of-sample) rows; not both.

    Every reference row must be assigned to the declared split(s) by the case's split assignment
    (`guard.check_split_rows`); the row ids come from `row_ids` or the frame's `row_id` column. The
    concept reference records its rows (`ConceptSource`)."""
    if split not in ALLOWED_SPLITS:
        raise BaselineError(f"a drift baseline may use only {ALLOWED_SPLITS}; refused {split!r}")
    if predictions_for_concept is not None and concept_cohort is not None:
        raise BaselineError("give the concept reference's rows once: the profile rows or a concept cohort")
    ids = _row_ids(inputs, row_ids)
    try:
        check_split_rows(paths, config.case, ids, SPLIT_ROWS[split])
    except AcceptanceRefused as exc:
        raise BaselineError(f"reference rows refused: {exc}") from exc
    in_edges = _edges_for(inputs, config.inputs, config.psi_bins)
    out_edges = _edges_for(outputs, config.outputs, config.psi_bins) if outputs is not None else {}
    season_col = config.season_column
    seasonal_in: dict[str, Population] = {}
    seasonal_out: dict[str, Population] = {}
    if season_col is not None:
        if season_col not in inputs.columns:
            raise BaselineError(f"reference lacks the season column {season_col!r}")
        seasonal_in = _seasonal(inputs, config.inputs, in_edges, inputs[season_col])
        if outputs is not None:
            if len(outputs) != len(inputs):
                raise BaselineError("outputs must be aligned with the inputs for a seasonal reference")
            seasonal_out = _seasonal(
                outputs.reset_index(drop=True),
                config.outputs,
                out_edges,
                inputs[season_col].reset_index(drop=True),
            )
    label_pop: Population | None = None
    concept: ConceptReference | None = None
    if labels is not None:
        if config.label is None:
            raise BaselineError("labels given but the config declares no label field")
        lab = pd.Series(np.asarray(labels), name=config.label.name)
        label_frame = lab.to_frame()
        label_edges = _edges_for(label_frame, [config.label], config.psi_bins)
        label_pop = population(label_frame, [config.label], label_edges)
        if predictions_for_concept is not None:
            source = ConceptSource(
                split=split,  # type: ignore[arg-type]  # checked against ALLOWED_SPLITS above
                rows=len(ids),
                rows_digest=_ids_digest(ids),
                verified=True,  # the profile rows were checked above
            )
            concept = concept_reference(
                config, np.asarray(labels), np.asarray(predictions_for_concept), source=source
            )
    if concept_cohort is not None:
        c = concept_cohort
        source = concept_source(paths, config.case, c.row_ids, c.split, labels=c.labels_note)
        concept = concept_reference(
            config, np.asarray(c.labels), np.asarray(c.predictions, dtype=float), source=source
        )
    digest_cols = [s.name for s in config.inputs if s.name in inputs.columns]
    parts = {"inputs": frame_digest(inputs, digest_cols), "row_ids": _ids_digest(ids)}
    if outputs is not None:
        parts["outputs"] = frame_digest(
            outputs, [s.name for s in config.outputs if s.name in outputs.columns]
        )
    if labels is not None:
        parts["labels"] = frame_digest(pd.DataFrame({"label": np.asarray(labels)}), ["label"])
    return Baseline(
        schema_version="factory.monitoring.drift_baseline/v1",
        case=config.case,
        split=split,  # type: ignore[arg-type]  # checked against ALLOWED_SPLITS above
        data=digest_json(parts),
        inputs=population(inputs, config.inputs, in_edges),
        outputs=population(outputs, config.outputs, out_edges) if outputs is not None else None,
        labels=label_pop,
        concept=concept,
        season_column=None if season_col is None else feature_key(season_col),
        seasonal_inputs=seasonal_in,
        seasonal_outputs=seasonal_out,
        created_at=created_at,
    )


def _row_ids(frame: pd.DataFrame, row_ids: Sequence[object] | None) -> list[object]:
    if row_ids is None:
        if ROW_ID not in frame.columns:
            raise BaselineError(f"reference rows need ids (a {ROW_ID!r} column) to check their split")
        row_ids = frame[ROW_ID].tolist()
    ids = list(row_ids)
    if len(ids) != len(frame):
        raise BaselineError("row ids must be aligned with the reference rows")
    return ids


def _ids_digest(ids: Sequence[object]) -> str:
    return digest_json([str(i) for i in ids])


def concept_source(
    paths: FactoryPaths, case: str, row_ids: Sequence[object], split: str, *, labels: str | None = None
) -> ConceptSource:
    """The recorded source of a concept reference: every row id checked against the split assignment
    of `split` (train/dev/replay only; acceptance is refused like for the profiles)."""
    if split not in ALLOWED_SPLITS:
        raise BaselineError(f"a concept reference may use only {ALLOWED_SPLITS}; refused {split!r}")
    ids = list(row_ids)
    if not ids:
        raise BaselineError("a concept reference needs its rows' ids")
    try:
        check_split_rows(paths, case, ids, SPLIT_ROWS[split])
    except AcceptanceRefused as exc:
        raise BaselineError(f"concept reference rows refused: {exc}") from exc
    return ConceptSource(
        split=split,  # type: ignore[arg-type]  # checked against ALLOWED_SPLITS above
        rows=len(ids),
        rows_digest=_ids_digest(ids),
        verified=True,
        labels=labels,
    )


def season_labels(values: pd.Series | np.ndarray | Sequence[object]) -> np.ndarray:
    """Season values as category strings (the `categorical_column` rule)."""
    return categorical_column(values)


def concept_reference(
    config: MonitoringConfig,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    source: ConceptSource | None = None,
) -> ConceptReference:
    """The primary metric on the reference cohort and its bootstrap replicates (aggregates only).
    `source` records the rows (`concept_source`); without it the reference says it is unrecorded."""
    if source is not None and source.rows != len(y_true):
        raise BaselineError("the concept source names another number of rows than the cohort has")
    if config.concept is None:
        raise BaselineError("the config declares no concept metric")
    spec = config.concept
    metric = get_metric(spec.metric)
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise BaselineError("concept reference needs aligned, non-empty labels and predictions")
    value = metric.fn(y_true, y_pred, **spec.params)
    if value is None:
        raise BaselineError(f"{spec.metric} is undefined on the reference cohort")

    def stat(idx: np.ndarray) -> float | None:
        return metric.fn(y_true[idx], y_pred[idx], **spec.params)

    reps = replicate(
        [stat], RowSampler(len(y_true)), resamples=spec.resamples, rng=rng_for(spec.seed, "concept-reference")
    )[:, 0]
    return ConceptReference(
        metric=spec.metric,
        params=dict(spec.params),
        value=float(value),
        replicates=[float(v) for v in reps if np.isfinite(v)],
        n=len(y_true),
        resamples=spec.resamples,
        seed=spec.seed,
        source=source,
    )


# ---------------------------------------------------------------- storage


def baseline_dir(paths: FactoryPaths, case: str) -> Path:
    return paths.factory / "monitoring" / "drift" / case / "baselines"


def store_baseline(paths: FactoryPaths, baseline: Baseline) -> tuple[str, Path]:
    """Write a baseline once, content-addressed (read-only)."""
    digest = baseline.content_digest()
    path = baseline_dir(paths, baseline.case) / f"{digest.removeprefix('sha256:')}.json"
    write_once(path, doc_bytes(baseline))
    return digest, path


def load_baseline(paths: FactoryPaths, case: str, digest: str | None = None) -> Baseline:
    """A stored baseline by digest; without a digest, the only one stored (more than one is ambiguous)."""
    directory = baseline_dir(paths, case)
    found = sorted(directory.glob("*.json")) if directory.is_dir() else []
    if digest is None:
        if len(found) != 1:
            raise BaselineError(f"{len(found)} baselines stored for {case}; name one by digest")
        path = found[0]
        digest = "sha256:" + path.stem
    else:
        path = directory / f"{digest.removeprefix('sha256:')}.json"
        if not path.is_file():
            raise BaselineError(f"baseline {digest} is not stored for {case}")
    data = path.read_bytes()
    if digest_bytes(data) != digest:
        raise BaselineError(f"{path.name}: content does not match its digest")
    baseline = Baseline.model_validate(loads_strict(data.decode("utf-8")))
    if baseline.content_digest() != digest:
        raise BaselineError(f"{path.name}: parsed baseline has another digest")
    return baseline
