"""Windows of monitored records and cohorts of mature labels (O02).

A `Window` is what one drift check looks at, reduced to arrays per monitored field. It is built the
same way from each source, with the same keys (the `feature_summary` key rule of serving.records):

- **online**: exported `PredictionEvent`s (S02, `serving.events.read_events`). Inputs are the numeric
  `feature_summary` of `ok` events; categorical, text and image inputs are never recorded there, so they
  are `unrecorded` (reported, not guessed). Outputs are the event outputs. Status counts and latencies
  feed the quality and operational signals.
- **batch**: a completed batch job, loaded from S03's ledger and verified with S03's own functions
  (`describe_job`, `verify_published`, `read_manifest`): its input Parquet, the published output Parquet
  (`row_id` + the same output fields as online) and the final manifest. Counts come from the verified
  manifest, never from the caller. Numeric inputs go through the same `feature_summary` rule as online.
- **frame**: a DataFrame with an explicit `split`. `train`/`dev`/`replay` frames (references and
  calibration windows) must carry row ids that the case's split assignment puts in that split;
  `serving` frames are monitored records. `acceptance` is refused.

Online and batch windows are `serving` windows. A window's digest identifies its records (event ids and
input digests, or file digests); the window itself is never written anywhere. `refs` name the files it
was read from with their project-relative paths and digests, so a report can be traced back to them.

A `LabelCohort` belongs to one window (its digest): for online windows it is built from the feedback of
exactly the window's events (same case, release and time span). It holds the labels of matured feedback
only; immature labels are counted and excluded, never used for the label-prior or concept signal (X22).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.contracts.manifests import FeedbackEvent, PredictionEvent
from mlops_factory.interfaces.batch import BatchRequest, BatchResult
from mlops_factory.monitoring.drift.baseline import (
    ROW_ID,
    categorical_column,
    frame_digest,
    numeric_column,
    season_labels,
)
from mlops_factory.monitoring.drift.config import FeatureSpec, MonitoringConfig, feature_key
from mlops_factory.monitoring.drift.guard import AcceptanceRefused, check_split_rows
from mlops_factory.paths import FactoryPaths

WindowSource = Literal["online", "batch", "frame"]
WindowSplit = Literal["train", "dev", "replay", "serving"]
WINDOW_SPLITS: tuple[str, ...] = ("train", "dev", "replay", "serving")
# the split assignment the rows of a reference-like frame window must have
VERIFIED_SPLITS: dict[str, frozenset[str]] = {
    "train": frozenset({"train"}),
    "dev": frozenset({"dev"}),
    "replay": frozenset({"dev"}),
}
SourceKind = Literal[
    "prediction_events", "batch_input", "batch_output", "batch_manifest", "batch_failed_rows", "frame"
]


class WindowError(ValueError):
    """Records cannot form one window (mixed releases, unverified batch job, acceptance rows...)."""


@dataclass(frozen=True)
class SourceRef:
    kind: SourceKind
    digest: str
    path: str | None = None  # project-relative; None = not a file (a frame) or outside the project


@dataclass(frozen=True)
class Window:
    source: WindowSource
    case: str
    split: WindowSplit
    digest: str
    rows: int
    """Records in the window (online: every answered attempt; batch: every input row of the job)."""
    input_rows: int
    """Records whose inputs are summarized (online: `ok` events; batch: scored rows)."""
    columns: frozenset[str]
    """Input keys the source holds (a declared, recordable field missing here is a schema break)."""
    numeric: Mapping[str, np.ndarray] = field(default_factory=dict)
    categorical: Mapping[str, np.ndarray] = field(default_factory=dict)
    invalid: Mapping[str, int] = field(default_factory=dict)
    output_columns: frozenset[str] = frozenset()
    outputs_numeric: Mapping[str, np.ndarray] = field(default_factory=dict)
    outputs_categorical: Mapping[str, np.ndarray] = field(default_factory=dict)
    output_invalid: Mapping[str, int] = field(default_factory=dict)
    scored_rows: int = 0
    status: Mapping[str, int] = field(default_factory=dict)
    latency_ms: np.ndarray | None = None
    failed_rows: int | None = None
    """Batch: input rows the predictor rejected (a quality signal, like online `rejected`)."""
    seasons: np.ndarray | None = None
    output_seasons: np.ndarray | None = None
    unrecorded: frozenset[str] = frozenset()
    refs: tuple[SourceRef, ...] = ()
    candidate: str | None = None
    release_id: str | None = None
    start: datetime | None = None
    end: datetime | None = None
    """Half-open time span [start, end) of the records, when they have times."""
    rows_verified: bool = False
    """train/dev/replay rows were checked against the case's split assignment."""
    simulated: bool = False


def _rel(paths: FactoryPaths | None, path: Path) -> str | None:
    if paths is None:
        return None
    try:
        return path.resolve().relative_to(paths.root.resolve()).as_posix()
    except ValueError:
        return None


def _split_specs(specs: Sequence[FeatureSpec]) -> tuple[list[FeatureSpec], list[FeatureSpec]]:
    return [s for s in specs if s.kind == "numeric"], [s for s in specs if s.kind == "categorical"]


def _frame_parts(
    frame: pd.DataFrame, specs: Sequence[FeatureSpec]
) -> tuple[frozenset[str], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    numeric: dict[str, np.ndarray] = {}
    categorical: dict[str, np.ndarray] = {}
    invalid: dict[str, int] = {}
    columns = frozenset(s.key for s in specs if s.name in frame.columns)
    for spec in specs:
        if spec.name not in frame.columns:
            continue
        if spec.kind == "numeric":
            numeric[spec.key], invalid[spec.key] = numeric_column(frame[spec.name])
        elif spec.kind == "categorical":
            categorical[spec.key] = categorical_column(frame[spec.name])
    return columns, numeric, categorical, invalid


# ---------------------------------------------------------------- frame


def window_from_frame(
    config: MonitoringConfig,
    inputs: pd.DataFrame,
    *,
    split: str,
    paths: FactoryPaths | None = None,
    row_ids: Sequence[object] | None = None,
    outputs: pd.DataFrame | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    simulated: bool = False,
) -> Window:
    """A window from DataFrames whose columns use the contract/output field names.

    `split` is required: `serving` for monitored records, or `train`/`dev`/`replay` for reference-like
    data, whose rows (`row_ids` or the `row_id` column) must be assigned to that split in
    `.factory/data/splits/<case>/assignment.parquet` (`paths` is then required). Frame windows carry no
    operational records (their operational signal is inconclusive)."""
    if split not in WINDOW_SPLITS:
        raise WindowError(f"a window's split must be one of {WINDOW_SPLITS}; refused {split!r}")
    if outputs is not None and len(outputs) != len(inputs):
        raise WindowError("outputs must be aligned with the inputs, row by row")
    ids: list[object] | None = None
    if row_ids is not None:
        ids = list(row_ids)
    elif ROW_ID in inputs.columns:
        ids = inputs[ROW_ID].tolist()
    if ids is not None and len(ids) != len(inputs):
        raise WindowError("row ids must be aligned with the rows")
    verified = False
    if split in VERIFIED_SPLITS:
        if paths is None or ids is None:
            raise WindowError(f"a {split} window needs `paths` and row ids to check the rows' split")
        try:
            check_split_rows(paths, config.case, ids, VERIFIED_SPLITS[split])
        except AcceptanceRefused as exc:
            raise WindowError(f"{split} window refused: {exc}") from exc
        verified = True
    columns, numeric, categorical, invalid = _frame_parts(inputs, config.inputs)
    out_cols: frozenset[str] = frozenset()
    out_num: dict[str, np.ndarray] = {}
    out_cat: dict[str, np.ndarray] = {}
    out_inv: dict[str, int] = {}
    if outputs is not None:
        out_cols, out_num, out_cat, out_inv = _frame_parts(outputs, config.outputs)
    seasons = None
    if config.season_column is not None and config.season_column in inputs.columns:
        seasons = season_labels(inputs[config.season_column])
    names = [s.name for s in config.inputs]
    if config.season_column is not None:
        names.append(config.season_column)
    parts: dict[str, Any] = {"inputs": frame_digest(inputs, names)}
    if ids is not None:
        parts["row_ids"] = digest_json([str(i) for i in ids])
    if outputs is not None:
        parts["outputs"] = frame_digest(outputs, [s.name for s in config.outputs])
    digest = digest_json({"source": "frame", "case": config.case, **parts})
    return Window(
        source="frame",
        case=config.case,
        split=split,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]  # checked against WINDOW_SPLITS above
        digest=digest,
        rows=len(inputs),
        input_rows=len(inputs),
        columns=columns,
        numeric=numeric,
        categorical=categorical,
        invalid=invalid,
        output_columns=out_cols,
        outputs_numeric=out_num,
        outputs_categorical=out_cat,
        output_invalid=out_inv,
        scored_rows=len(outputs) if outputs is not None else 0,
        seasons=seasons,
        output_seasons=seasons if outputs is not None else None,
        refs=(SourceRef(kind="frame", digest=digest),),
        start=start,
        end=end,
        rows_verified=verified,
        simulated=simulated,
    )


# ---------------------------------------------------------------- online


def _output_parts(
    config: MonitoringConfig, outputs: Sequence[Mapping[str, Any]]
) -> tuple[frozenset[str], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    num_specs, cat_specs = _split_specs(config.outputs)
    cols = frozenset(s.key for s in config.outputs if any(s.name in o for o in outputs))
    num: dict[str, np.ndarray] = {}
    inv: dict[str, int] = {}
    for spec in num_specs:
        vals = np.full(len(outputs), np.nan)
        bad = 0
        for i, o in enumerate(outputs):
            v = o.get(spec.name)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
                bad += 1
                continue
            vals[i] = float(v)
        num[spec.key], inv[spec.key] = vals, bad
    cat: dict[str, np.ndarray] = {}
    for spec in cat_specs:
        cat[spec.key] = categorical_column(pd.Series([o.get(spec.name) for o in outputs], dtype=object))
    return cols, num, cat, inv


def _select(
    case: str,
    events: Sequence[PredictionEvent],
    release_id: str | None,
    start: datetime | None,
    end: datetime | None,
) -> list[PredictionEvent]:
    return [
        e
        for e in events
        if e.case == case
        and (release_id is None or e.release_id == release_id)
        and (start is None or e.event_at >= start)
        and (end is None or e.event_at < end)
    ]


def _events_digest(case: str, selected: Sequence[PredictionEvent]) -> str:
    return digest_json(
        {
            "source": "online",
            "case": case,
            "events": sorted([e.prediction_id, e.input_ref.digest, e.status] for e in selected),
        }
    )


def window_from_events(
    config: MonitoringConfig,
    events: Sequence[PredictionEvent],
    *,
    release_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    refs: Sequence[SourceRef] = (),
) -> Window:
    """A window of one release's online records with `start <= event_at < end`. Without `start`/`end`
    the span is that of the selected events (end just after the last one)."""
    selected = _select(config.case, events, release_id, start, end)
    releases = sorted({e.release_id for e in selected})
    if len(releases) > 1:
        raise WindowError(f"the events belong to {len(releases)} releases; check one release per window")
    candidates = sorted({e.candidate for e in selected})
    ok = [e for e in selected if e.status == "ok"]
    num_specs, _ = _split_specs(config.inputs)
    numeric: dict[str, np.ndarray] = {}
    for spec in num_specs:
        key = spec.key
        numeric[key] = np.array(
            [float(v) if isinstance(v := e.feature_summary.get(key), int | float) else np.nan for e in ok],
            dtype=float,
        )
    recordable = {s.key for s in num_specs}
    seen_keys = {k for e in ok for k in e.feature_summary}
    columns = frozenset(k for k in recordable if k in seen_keys) if ok else frozenset(recordable)
    unrecorded = frozenset(s.key for s in config.inputs if s.kind != "numeric")
    seasons = None
    if config.season_column is not None:
        skey = feature_key(config.season_column)
        seasons = season_labels([e.feature_summary.get(skey) for e in ok])
    out_cols, out_num, out_cat, out_inv = _output_parts(config, [e.output for e in ok])
    status = {s: sum(1 for e in selected if e.status == s) for s in ("ok", "error", "rejected")}
    times = [e.event_at for e in selected]
    if start is None and times:
        start = min(times)
    if end is None and times:
        end = max(times) + timedelta(microseconds=1)
    return Window(
        source="online",
        case=config.case,
        split="serving",
        digest=_events_digest(config.case, selected),
        rows=len(selected),
        input_rows=len(ok),
        columns=columns,
        numeric=numeric,
        invalid=dict.fromkeys(numeric, 0),
        output_columns=out_cols,
        outputs_numeric=out_num,
        outputs_categorical=out_cat,
        output_invalid=out_inv,
        scored_rows=len(ok),
        status=status,
        latency_ms=np.array([e.latency_ms for e in selected if e.status == "ok"], dtype=float),
        seasons=seasons,
        output_seasons=seasons,
        unrecorded=unrecorded,
        refs=tuple(refs),
        candidate=candidates[0] if len(candidates) == 1 else None,
        release_id=releases[0] if releases else release_id,
        start=start,
        end=end,
    )


def window_from_exported_events(
    paths: FactoryPaths,
    config: MonitoringConfig,
    *,
    release_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> Window:
    """A window over the exported PredictionEvent files (`serving.events`), with their digests as refs."""
    from mlops_factory.serving.events import events_dir, read_events

    files = sorted(p for p in events_dir(paths).glob("*.jsonl") if not p.name.startswith("."))
    refs = [SourceRef(kind="prediction_events", digest=digest_file(p), path=_rel(paths, p)) for p in files]
    return window_from_events(
        config, read_events(paths), release_id=release_id, start=start, end=end, refs=refs
    )


# ---------------------------------------------------------------- batch


def window_from_batch(
    paths: FactoryPaths,
    config: MonitoringConfig,
    request: BatchRequest,
    result: BatchResult,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> Window:
    """A window of a completed batch job, verified against S03's ledger and published files.

    Only `result.job_key` is taken from the caller (and `result.output_manifest`, which must be the
    ledger's manifest if given). The job must be `completed` in the ledger, for this config's case and
    the request's case, candidate and release (a manifest never overrides the request); its published
    files must match the ledger and the manifest (`verify_published`); the request's input must be the
    job's input. Rows and failed rows come from the verified manifest; the output is
    `manifest.parent / manifest.output_file`. All files must lie inside the project (traceable)."""
    from mlops_factory.batch.job import BatchError, load_job
    from mlops_factory.batch.run import describe_job, read_manifest, verify_published
    from mlops_factory.serving.records import feature_summary

    key = result.job_key
    try:
        job_doc = describe_job(paths, key)
    except BatchError as exc:
        raise WindowError(f"batch job key refused: {exc}") from exc
    if job_doc is None:
        raise WindowError("the batch job is not in the batch ledger")
    if job_doc["state"] != "completed":
        raise WindowError(f"batch job is {job_doc['state']}: only a completed, published output is read")
    if not (job_doc["case"] == request.case == config.case):
        raise WindowError("the batch job, the request and the monitoring config name different cases")
    if job_doc["candidate"] != request.candidate:
        raise WindowError("the batch job was run for another candidate than the request")
    if job_doc["release_id"] != request.release_id:
        raise WindowError("the batch job was run for another release than the request")
    try:
        job = load_job(paths.control_db, key)
        if job is None:
            raise WindowError("the batch job is not in the batch ledger")
        man = verify_published(paths, job)
    except BatchError as exc:
        raise WindowError(f"the published batch output does not verify: {exc}") from exc
    if (man.job_key, man.state, man.case, man.candidate, man.release_id) != (
        key,
        "completed",
        request.case,
        request.candidate,
        request.release_id,
    ):
        raise WindowError("the verified batch manifest disagrees with the ledger or the request")
    assert job.manifest_path is not None  # verify_published checked it
    manifest_path = paths.root / job.manifest_path
    if result.output_manifest is not None:
        given = Path(result.output_manifest)
        if given.resolve() != manifest_path.resolve():
            raise WindowError("the result names another manifest than the batch ledger")
        try:
            if read_manifest(given) != man:
                raise WindowError("the result's manifest differs from the verified one")
        except BatchError as exc:
            raise WindowError(f"the result's manifest is not readable: {exc}") from exc
    input_path = Path(request.input_path)
    in_digest = digest_file(input_path)
    if in_digest != man.input_digest or in_digest != job.input_digest:
        raise WindowError("the request's input is not the input of this batch job")
    output_path = manifest_path.parent / man.output_file
    failed_path = manifest_path.parent / man.failed_rows_file
    refs_files: list[tuple[SourceKind, Path, str]] = [
        ("batch_input", input_path, in_digest),
        ("batch_output", output_path, man.output_digest),
        ("batch_manifest", manifest_path, str(job.manifest_digest)),
        ("batch_failed_rows", failed_path, man.failed_rows_digest),
    ]
    refs: list[SourceRef] = []
    for kind, path, digest in refs_files:
        rel = _rel(paths, path)
        if rel is None:
            raise WindowError(f"the {kind} file lies outside the project: a report could not be traced to it")
        refs.append(SourceRef(kind=kind, digest=digest, path=rel))
    out = pd.read_parquet(output_path)
    inputs = pd.read_parquet(input_path)
    if ROW_ID not in out.columns or ROW_ID not in inputs.columns:
        raise WindowError("batch input and output must carry `row_id`")
    if len(out) != man.scored_rows or len(inputs) != man.rows:
        raise WindowError("the batch files do not hold the row counts of their manifest")
    inputs = inputs.set_index(inputs[ROW_ID].astype(str))
    scored = out[ROW_ID].astype(str)
    missing = int((~scored.isin(inputs.index)).sum())
    if missing:
        raise WindowError(f"{missing} output rows have no input row")
    rows_in = inputs.loc[scored.to_numpy()].reset_index(drop=True)
    num_specs, cat_specs = _split_specs(config.inputs)
    names = [s.name for s in num_specs if s.name in rows_in.columns]
    summaries = [feature_summary(r, names) for r in rows_in[names].to_dict("records")]
    numeric: dict[str, np.ndarray] = {}
    invalid: dict[str, int] = {}
    for spec in num_specs:
        if spec.name not in rows_in.columns:
            continue
        numeric[spec.key] = np.array(
            [float(v) if isinstance(v := s.get(spec.key), int | float) else np.nan for s in summaries],
            dtype=float,
        )
        _, invalid[spec.key] = numeric_column(rows_in[spec.name])
    categorical = {s.key: categorical_column(rows_in[s.name]) for s in cat_specs if s.name in rows_in.columns}
    columns = frozenset(s.key for s in config.inputs if s.name in inputs.columns)
    out_cols, out_num, out_cat, out_inv = _output_parts(config, out.drop(columns=[ROW_ID]).to_dict("records"))
    seasons = None
    if config.season_column is not None and config.season_column in rows_in.columns:
        seasons = season_labels(rows_in[config.season_column])
    return Window(
        source="batch",
        case=config.case,
        split="serving",
        digest=digest_json({"source": "batch", "job": key, "files": [[k, d] for k, _, d in refs_files]}),
        rows=man.rows,
        input_rows=len(rows_in),
        columns=columns,
        numeric=numeric,
        categorical=categorical,
        invalid=invalid,
        output_columns=out_cols,
        outputs_numeric=out_num,
        outputs_categorical=out_cat,
        output_invalid=out_inv,
        scored_rows=man.scored_rows,
        status={"scored": man.scored_rows, "failed": man.failed_rows},
        failed_rows=man.failed_rows,
        seasons=seasons,
        output_seasons=seasons,
        refs=tuple(refs),
        candidate=man.candidate,
        release_id=man.release_id,
        start=start,
        end=end,
    )


# ---------------------------------------------------------------- labels


@dataclass(frozen=True)
class LabelCohort:
    window: str
    """Digest of the window whose records the labels belong to."""
    labels: np.ndarray
    """Mature labels only."""
    predictions: np.ndarray | None
    """The model output aligned with `labels` (for the concept signal), if known."""
    mature: int
    immature: int
    digest: str
    as_of: datetime | None = None
    unmatched: int = 0
    """Feedback for window records that have no output to compare (not `ok`)."""


def _label_array(values: Sequence[Any]) -> np.ndarray:
    if values and all(isinstance(v, int | np.integer) and not isinstance(v, bool) for v in values):
        return np.asarray(values, dtype=np.int64)
    if values and all(isinstance(v, bool | np.bool_) for v in values):
        return np.asarray(values, dtype=np.int64)
    if values and all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
        return np.asarray(values, dtype=float)
    return np.asarray(values, dtype=object)


def cohort_from_arrays(
    window: Window,
    labels: Sequence[Any] | np.ndarray,
    predictions: Sequence[float] | np.ndarray | None = None,
    *,
    mature: Sequence[bool] | np.ndarray | None = None,
    as_of: datetime | None = None,
) -> LabelCohort:
    """Labels aligned with a frame window's rows; rows with `mature=False` are counted and dropped."""
    lab = list(np.asarray(labels, dtype=object))
    if len(lab) != window.input_rows:
        raise WindowError("labels must be aligned with the window's rows")
    mask = np.ones(len(lab), dtype=bool) if mature is None else np.asarray(mature, dtype=bool)
    if len(mask) != len(lab) or (predictions is not None and len(predictions) != len(lab)):
        raise WindowError("labels, predictions and maturity flags must be aligned")
    kept = [v.item() if isinstance(v, np.generic) else v for v, m in zip(lab, mask, strict=True) if m]
    preds = None if predictions is None else np.asarray(predictions, dtype=float)[mask]
    pred_list = None if predictions is None else [float(v) for v in np.asarray(predictions, dtype=float)]
    digest = digest_json(
        {
            "window": window.digest,
            "labels": [str(v) for v in lab],
            "mature": [bool(m) for m in mask],
            "predictions": pred_list,
        }
    )
    return LabelCohort(
        window=window.digest,
        labels=_label_array(kept),
        predictions=preds,
        mature=int(mask.sum()),
        immature=int((~mask).sum()),
        digest=digest,
        as_of=as_of,
    )


def cohort_from_feedback(
    window: Window,
    events: Sequence[PredictionEvent],
    feedback: Sequence[FeedbackEvent],
    *,
    as_of: datetime,
    prediction_field: str | None = None,
) -> LabelCohort:
    """The labels of exactly an online window's events (its case, release and [start, end)): the latest
    version per prediction known at `as_of`; only `mature` labels are kept. The selected events must
    reproduce the window's digest, so a cohort cannot be paired with another window's records."""
    if window.source != "online":
        raise WindowError("feedback cohorts are built for online windows (use cohort_from_arrays for frames)")
    selected = _select(window.case, events, window.release_id, window.start, window.end)
    if _events_digest(window.case, selected) != window.digest:
        raise WindowError("the events do not form this window (case, release or time span differ)")
    in_window = {e.prediction_id: e for e in selected}
    latest: dict[str, FeedbackEvent] = {}
    for fb in feedback:
        if fb.recorded_at > as_of or fb.prediction_id not in in_window:
            continue
        cur = latest.get(fb.prediction_id)
        if cur is None or fb.version > cur.version:
            latest[fb.prediction_id] = fb
    labels: list[Any] = []
    preds: list[float] = []
    immature = unmatched = 0
    ids: list[list[Any]] = []
    for pid in sorted(latest):
        fb = latest[pid]
        ev = in_window[pid]
        if ev.status != "ok":
            unmatched += 1
            continue
        ids.append([fb.feedback_id, fb.version, fb.maturity])
        if fb.maturity != "mature" or fb.observed_at > as_of:
            immature += 1
            continue
        labels.append(fb.label)
        if prediction_field is not None:
            v = ev.output.get(prediction_field)
            preds.append(float(v) if isinstance(v, int | float) and not isinstance(v, bool) else math.nan)
    return LabelCohort(
        window=window.digest,
        labels=_label_array(labels),
        predictions=np.asarray(preds, dtype=float) if prediction_field is not None else None,
        mature=len(labels),
        immature=immature,
        digest=digest_json({"window": window.digest, "feedback": ids, "as_of": as_of}),
        as_of=as_of,
        unmatched=unmatched,
    )
