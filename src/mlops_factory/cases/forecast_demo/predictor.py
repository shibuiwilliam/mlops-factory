"""Predictor for frozen forecast candidates (U03; protocol in `interfaces/predictor.py`).

Input and output are exactly `interfaces/cases.py` `input_schema` / `output_schema` of `forecast_demo`.
One record = one origin: `origin` (on the hour), `horizon_hours` (= 1), `calendar` (the seven calendar
fields of the target hour) and `history` (at most 336 hourly entries before the origin, rules F1–F3).

Rejected with `InvalidInput` (record index, top-level field, a message without the value) before any
inference: a non-list or more than `MAX_BATCH` records, a non-object record, unknown or missing fields,
an origin that is not a UTC time on the hour or whose year is outside `ORIGIN_YEARS` (2011..2110, the
years the calendar's `yr` = year - 2011 in 0..99 can describe), a horizon other than 1, a calendar with
unknown, missing, non-integer or out-of-range fields, one that disagrees with the origin (hour, month,
weekday with Sunday = 0, `yr`) or one that contradicts itself (`workingday` must be 1 exactly on a
weekday 1..5 that is not a holiday: the dataset's definition, the same rule `features.check_time_axis`
applies to the training data; `season` is only range-checked), a history that is not a list, longer than
336 entries, with an entry at or after the origin or before `origin - 336h`, with
times not on the hour or not strictly increasing (duplicates, reversed order), with unknown or missing
entry fields, or with a value that is not null or a finite number (`cnt` also >= 0, `weathersit` an
integer). Hours absent from the history are treated exactly like hours with null values.

Output per record: `{"target_time": <origin, canonical UTC>, "prediction": float >= 0, "fallback": bool}`.
The model and the fallback rule are the ones frozen in the bundle; nothing is re-fitted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.backends.matrix_backend import (
    REGRESSION,
    ModelExpectation,
    check_legacy_record,
    open_backend,
)
from mlops_factory.backends.registry import InferenceBackend, RecordedBackend
from mlops_factory.canonical import CanonicalError, digest_bytes, digest_file, digest_json
from mlops_factory.cases.forecast_demo import CASE, boosters, hgb, naive
from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo.artifacts import ArtifactError, read_json
from mlops_factory.cases.forecast_demo.models import (
    FALLBACK_FILE,
    MODEL_FILES,
    Forecaster,
    load_forecaster,
    model_artifacts,
)
from mlops_factory.cases.forecast_demo.naive import SeasonalNaive
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.interfaces.cases import (
    MAX_BATCH,
    TimeFormatError,
    canonical_time,
    input_schema,
    output_schema,
    parse_time,
)
from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo, PredictorLoadError

INPUT_SCHEMA: dict[str, Any] = input_schema(CASE)
OUTPUT_SCHEMA: dict[str, Any] = output_schema(CASE)
FIELDS: tuple[str, ...] = tuple(f["name"] for f in INPUT_SCHEMA["fields"])
ENTRY_FIELDS: tuple[str, ...] = ("ts", "cnt", *ft.WEATHER)
PREPROCESS_ARTIFACT = "transform/preprocess.json"
MAX_ENTRY_ERRORS = 5
# origins the calendar convention can describe (`yr` = year - 2011 in 0..99); also keeps `origin - 336h`
# inside the datetime range (an origin in year 1 would overflow)
ORIGIN_YEARS = (ft.YEAR_ORIGIN, ft.YEAR_ORIGIN + ft.CALENDAR_RANGES["yr"][1])
HOUR = timedelta(hours=1)


def _artifact_name(file: str) -> str:
    return f"model/{file}"


def inference_config_for(model_id: str) -> dict[str, Any]:
    """The frozen `inference_config` entries this Predictor requires (scalars only)."""
    return {
        "horizon_hours": ft.HORIZON_HOURS,
        "history_hours": ft.HISTORY_HOURS,
        "min_lag_hours": ft.MIN_LAG_HOURS,
        "fallback_rule": naive.FALLBACK_RULE,
        # every lag model (hgb-lag and the M03 boosters) needs the same lags; the naive rule needs one week
        "required_lags_hours": "168"
        if model_id == "seasonal-naive"
        else ",".join(str(h) for h in ft.REQUIRED_LAGS),
        "prediction_floor": 0.0,
        "preprocess_version": ft.PREPROCESS_VERSION,
    }


def _example_record() -> dict[str, Any]:
    """A made-up, consistent request (not a data row): the warm-up input."""
    origin = parse_time("2012-06-04T08:00:00Z")  # a Monday
    history = []
    for k in range(ft.HISTORY_HOURS, 0, -1):
        ts = origin - k * HOUR
        history.append(
            {
                "ts": canonical_time(ts),
                "cnt": 100.0,
                "weathersit": 1,
                "temp": 0.5,
                "atemp": 0.5,
                "hum": 0.5,
                "windspeed": 0.1,
            }
        )
    cal = {"season": 2, "yr": 1, "mnth": 6, "hr": 8, "holiday": 0, "weekday": 1, "workingday": 1}
    return {"origin": canonical_time(origin), "horizon_hours": 1, "calendar": cal, "history": history}


WARMUP_RECORD = _example_record()


def _is_int(value: object) -> bool:
    return isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_)


def _is_number(value: object) -> bool:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):  # a huge int without a float value
        return False


def _is_list(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray | Mapping)


class _Parsed:
    """Validated record: canonical JSON form and the arrays the model reads."""

    __slots__ = ("calendar", "cnt_win", "normalized", "origin", "wx_last")

    def __init__(
        self,
        normalized: dict[str, Any],
        origin: datetime,
        calendar: np.ndarray,
        cnt_win: np.ndarray,
        wx_last: np.ndarray,
    ) -> None:
        self.normalized = normalized
        self.origin = origin
        self.calendar = calendar
        self.cnt_win = cnt_win
        self.wx_last = wx_last


def _calendar(
    i: int, value: object, origin: datetime | None, errors: list[dict[str, Any]]
) -> dict[str, int] | None:
    def err(msg: str) -> None:
        errors.append({"index": i, "field": "calendar", "error": msg})

    if not isinstance(value, Mapping):
        err("must be an object")
        return None
    names = [k if isinstance(k, str) else repr(k) for k in value]
    extra = sorted(set(names) - set(ft.CALENDAR))
    if extra:
        err(f"unexpected field {', '.join(extra)}")
    out: dict[str, int] = {}
    for c in ft.CALENDAR:
        if c not in value:
            err(f"missing field {c}")
        elif value[c] is None:
            err(f"missing value {c}")
        elif not _is_int(value[c]):
            err(f"{c} must be an integer")
        else:
            lo, hi = ft.CALENDAR_RANGES[c]
            v = int(value[c])
            if not lo <= v <= hi:
                err(f"{c} outside {lo}..{hi}")
            else:
                out[c] = v
    if len(out) != len(ft.CALENDAR) or extra:
        return None
    if origin is not None:
        want = {
            "hr": origin.hour,
            "mnth": origin.month,
            "weekday": (origin.weekday() + 1) % 7,
            "yr": origin.year - ft.YEAR_ORIGIN,
        }
        bad = [c for c, v in want.items() if out[c] != v]
        if bad:
            err(f"{', '.join(bad)} does not match the origin (the calendar is the target hour's)")
            return None
    working = int(1 <= out["weekday"] <= 5 and out["holiday"] == 0)
    if out["workingday"] != working:
        err("workingday disagrees with weekday/holiday (1 exactly on a weekday 1..5 that is not a holiday)")
        return None
    return out


def _history(
    i: int, value: object, origin: datetime | None, errors: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray] | None:
    found: list[str] = []

    def err(msg: str) -> None:
        found.append(msg)

    if not _is_list(value):
        errors.append({"index": i, "field": "history", "error": "must be a list of objects"})
        return None
    assert isinstance(value, Sequence)
    if len(value) > ft.HISTORY_HOURS:
        errors.append({"index": i, "field": "history", "error": f"more than {ft.HISTORY_HOURS} entries"})
        return None
    entries: list[dict[str, Any]] = []
    cnt_win = np.full(ft.HISTORY_HOURS, np.nan)
    wx_last = np.full(len(ft.WEATHER), np.nan)
    start = None if origin is None else origin - ft.HISTORY_HOURS * HOUR
    prev: datetime | None = None
    for k, e in enumerate(value):
        if not isinstance(e, Mapping):
            err(f"entry {k} must be an object")
            continue
        names = [n if isinstance(n, str) else repr(n) for n in e]
        extra = sorted(set(names) - set(ENTRY_FIELDS))
        if extra:
            err(f"entry {k}: unexpected field {', '.join(extra)}")
        absent = [n for n in ENTRY_FIELDS if n not in e]
        if absent:
            err(f"entry {k}: missing field {', '.join(absent)}")
            continue
        try:
            ts = parse_time(e["ts"])
        except TimeFormatError:
            err(f"entry {k}: ts must be a UTC time string YYYY-MM-DDTHH:MM:SS[.ffffff]Z")
            continue
        if (ts.minute, ts.second, ts.microsecond) != (0, 0, 0):
            err(f"entry {k}: ts must be on the hour")
            continue
        if prev is not None and ts <= prev:
            err(f"entry {k}: times are not strictly increasing (duplicate or out of order)")
        prev = ts
        if origin is not None and start is not None:
            if ts >= origin:
                err(f"entry {k} is at or after the origin (only hours before it are known)")
            elif ts < start:
                err(f"entry {k} is outside the {ft.HISTORY_HOURS}-hour window before the origin")
        norm: dict[str, Any] = {"ts": canonical_time(ts)}
        cnt = e["cnt"]
        if cnt is not None and (not _is_number(cnt) or float(cnt) < 0):
            err(f"entry {k}: cnt must be null or a finite number >= 0")
        norm["cnt"] = None if cnt is None or not _is_number(cnt) else float(cnt)
        for w in ft.WEATHER:
            v = e[w]
            if v is None:
                norm[w] = None
            elif w == "weathersit":
                if not _is_int(v):
                    err(f"entry {k}: weathersit must be null or an integer")
                norm[w] = int(v) if _is_int(v) else None
            else:
                if not _is_number(v):
                    err(f"entry {k}: {w} must be null or a finite number")
                norm[w] = float(v) if _is_number(v) else None
        entries.append(norm)
        if origin is not None and start is not None and start <= ts < origin and not found:
            slot = int((ts - start) // HOUR)
            if norm["cnt"] is not None:
                cnt_win[slot] = norm["cnt"]
            if slot == ft.HISTORY_HOURS - ft.MIN_LAG_HOURS:
                wx_last[:] = [np.nan if norm[w] is None else float(norm[w]) for w in ft.WEATHER]
    if found:
        more = len(found) - MAX_ENTRY_ERRORS
        for msg in found[:MAX_ENTRY_ERRORS]:
            errors.append({"index": i, "field": "history", "error": msg})
        if more > 0:
            errors.append({"index": i, "field": "history", "error": f"and {more} more entry errors"})
        return None
    return entries, cnt_win, wx_last


def parse_records(records: Sequence[Mapping[str, Any]], max_batch: int = MAX_BATCH) -> list[_Parsed]:
    if isinstance(records, Mapping | str | bytes) or not isinstance(records, Sequence):
        raise InvalidInput([{"index": -1, "field": "*", "error": "records must be a list of objects"}])
    if len(records) > max_batch:
        raise InvalidInput([{"index": -1, "field": "*", "error": f"more than {max_batch} records"}])
    errors: list[dict[str, Any]] = []
    out: list[_Parsed] = []
    for i, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            errors.append({"index": i, "field": "*", "error": "record must be an object"})
            continue
        names = [k if isinstance(k, str) else repr(k) for k in rec]
        extra = sorted(set(names) - set(FIELDS))
        if extra:
            errors.append({"index": i, "field": ",".join(extra), "error": "unexpected field"})
        n_before = len(errors)
        for f in FIELDS:
            if f not in rec:
                errors.append({"index": i, "field": f, "error": "missing field"})
        origin: datetime | None = None
        if "origin" in rec:
            try:
                origin = parse_time(rec["origin"])
            except TimeFormatError:
                errors.append(
                    {
                        "index": i,
                        "field": "origin",
                        "error": "must be a UTC time string YYYY-MM-DDTHH:MM:SS[.ffffff]Z",
                    }
                )
            else:
                if (origin.minute, origin.second, origin.microsecond) != (0, 0, 0):
                    errors.append({"index": i, "field": "origin", "error": "must be on the hour"})
                    origin = None
                elif not ORIGIN_YEARS[0] <= origin.year <= ORIGIN_YEARS[1]:
                    errors.append(
                        {
                            "index": i,
                            "field": "origin",
                            "error": f"year outside {ORIGIN_YEARS[0]}..{ORIGIN_YEARS[1]} (calendar yr 0..99)",
                        }
                    )
                    origin = None
        if "horizon_hours" in rec:
            h = rec["horizon_hours"]
            if not _is_int(h):
                errors.append({"index": i, "field": "horizon_hours", "error": "must be an integer"})
            elif int(h) != ft.HORIZON_HOURS:
                errors.append(
                    {
                        "index": i,
                        "field": "horizon_hours",
                        "error": f"must be {ft.HORIZON_HOURS} (the only horizon)",
                    }
                )
        try:
            cal = _calendar(i, rec["calendar"], origin, errors) if "calendar" in rec else None
            hist = _history(i, rec["history"], origin, errors) if "history" in rec else None
        except (OverflowError, ValueError):  # defence in depth: one record never fails the batch
            errors.append({"index": i, "field": "*", "error": "values out of the supported range"})
            continue
        if len(errors) > n_before or extra or origin is None or cal is None or hist is None:
            continue
        entries, cnt_win, wx_last = hist
        normalized = {
            "origin": canonical_time(origin),
            "horizon_hours": ft.HORIZON_HOURS,
            "calendar": cal,
            "history": entries,
        }
        cal_arr = np.array([float(cal[c]) for c in ft.CALENDAR], dtype=np.float64)
        out.append(_Parsed(normalized, origin, cal_arr, cnt_win, wx_last))
    if errors:
        raise InvalidInput(errors)
    return out


class ForecastPredictor:
    def __init__(self, info: PredictorInfo, forecaster: Forecaster) -> None:
        self._info = info
        self._forecaster = forecaster

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [p.normalized for p in parse_records(records, self._info.max_batch)]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        parsed = parse_records(records, self._info.max_batch)
        if not parsed:
            return []
        cnt_win = np.stack([p.cnt_win for p in parsed])
        wx_last = np.stack([p.wx_last for p in parsed])
        calendar = np.stack([p.calendar for p in parsed])
        pred, fallback, _source = self._forecaster.predict(cnt_win, wx_last, calendar)
        if not (np.isfinite(pred).all() and (pred >= 0).all()):  # pragma: no cover - clipped by construction
            raise RuntimeError("model produced a non-finite or negative prediction")
        return [
            {"target_time": canonical_time(p.origin), "prediction": float(v), "fallback": bool(f)}
            for p, v, f in zip(parsed, pred, fallback, strict=True)
        ]

    def warmup(self) -> None:
        self.predict([WARMUP_RECORD])


BACKEND_KINDS = frozenset({"sklearn", "xgboost", "lightgbm"})  # the kinds a candidate.v2 may record


class BackendForecaster:
    """The forecast `Forecaster` over an `InferenceBackend` (candidate.v2): the same composition as
    `models.HgbForecaster` (the model answers where the required lags were observed, the frozen
    seasonal-naive fallback elsewhere); only the model call goes through the backend, and the
    prediction floor (>= 0) stays here."""

    def __init__(self, backend: InferenceBackend, fallback: SeasonalNaive) -> None:
        self._backend = backend
        self._fallback = fallback

    def predict(
        self, cnt_win: np.ndarray, wx_last: np.ndarray, calendar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = ft.window_features(cnt_win, wx_last, calendar)
        use = ft.required_lags_observed(cnt_win)
        pred, _, source = self._fallback.predict(cnt_win, calendar)
        pred = pred.copy()
        source = source + 1
        if use.any():
            raw = np.asarray(self._backend.predict(x[use]), dtype=np.float64)
            pred[use] = np.maximum(raw, 0.0) + 0.0
            source[use] = 0
        return pred, ~use, source


def _backend_forecaster(
    recorded: RecordedBackend, bundle_dir: Path, manifest: CandidateManifest
) -> BackendForecaster:
    if recorded.kind == "sklearn":
        if manifest.model_id != "hgb-lag":
            raise PredictorLoadError(
                f"the sklearn backend does not serve forecast model {manifest.model_id!r}"
            )
        family = "sklearn_tree"
    else:
        # a known model id must be the booster of that library (hgb-lag cannot be served by xgboost); the
        # backend itself verifies that the file is a model of its library, with the recorded digest
        # NOTE: the ids the freeze path produces ("xgboost", "lightgbm") equal the library's name, but an id
        # that is no known forecast model is not refused here: V02's tests
        # (tests/integration/test_v02_tabular_backends.py: `xgboost-lag`, `lightgbm-lag` and `m`) build
        # forecast booster candidates under such ids, and a strict `model_id == recorded.kind` breaks them.
        if manifest.model_id in MODEL_FILES and manifest.model_id != recorded.kind:
            raise PredictorLoadError(
                f"candidate model {manifest.model_id!r} cannot be served by the {recorded.kind!r} backend"
            )
        family = recorded.kind  # xgboost / lightgbm (M03): the model id is the library's name
    fallback = SeasonalNaive.load(_artifact(bundle_dir, manifest, _artifact_name(FALLBACK_FILE)))
    # a count regressor over the window features
    expect = ModelExpectation(REGRESSION, len(ft.FEATURE_NAMES), tuple(ft.FEATURE_NAMES))
    backend = open_backend(family, recorded, bundle_dir, allowed_kinds=BACKEND_KINDS, expect=expect)
    return BackendForecaster(backend, fallback)


def _artifact(bundle_dir: Path, manifest: CandidateManifest, name: str) -> Path:
    entry = next((a for a in manifest.artifacts if a.path == name), None)
    if entry is None:
        raise PredictorLoadError(f"candidate has no artifact {name}")
    p = bundle_dir / "artifacts" / name
    if not p.is_file():
        raise PredictorLoadError(f"bundle is missing {name}")
    if digest_file(p) != entry.digest:
        raise PredictorLoadError(f"{name} does not match its digest in the candidate")
    return p


def load(bundle_dir: Path, manifest: CandidateManifest) -> ForecastPredictor:
    """Load a verified bundle directory (R02 layout). Raises `PredictorLoadError`."""
    if manifest.case != CASE:
        raise PredictorLoadError(f"candidate is for case {manifest.case}, not {CASE}")
    recorded = getattr(manifest, "inference_backend", None)  # candidate.v2 only
    legacy = check_legacy_record(recorded)  # M5 candidates (no record): the legacy path, unchanged
    booster = not legacy and recorded is not None and recorded.kind in ("xgboost", "lightgbm")
    if legacy and manifest.model_id in boosters.BOOSTERS:
        raise PredictorLoadError(
            f"{manifest.model_id} is a native booster: it needs a candidate.v2 backend record"
        )
    if not booster and manifest.model_id not in MODEL_FILES:
        raise PredictorLoadError(f"unknown forecast model {manifest.model_id!r}")
    cand = bundle_dir / "candidate.json"
    if not cand.is_file() or digest_bytes(cand.read_bytes()) != manifest.content_digest():
        raise PredictorLoadError("bundle candidate.json does not match the candidate digest")
    for rel, want, ours in (
        ("schema/input.json", manifest.input_schema, INPUT_SCHEMA),
        ("schema/output.json", manifest.output_schema, OUTPUT_SCHEMA),
    ):
        p = bundle_dir / rel
        if not p.is_file() or digest_file(p) != want:
            raise PredictorLoadError(f"bundle {rel} does not match the candidate")
        if digest_json(ours) != want:
            raise PredictorLoadError(f"{rel} is not the schema this adapter serves (interfaces/cases.py)")
    model_id = manifest.model_id
    loader = MODEL_FILES[model_id][1] if not booster else ""
    try:
        spec = read_json(_artifact(bundle_dir, manifest, PREPROCESS_ARTIFACT))
        if spec != ft.spec():
            raise PredictorLoadError(
                f"bundle preprocessing {spec.get('version') if isinstance(spec, dict) else spec!r} "
                f"is not {ft.PREPROCESS_VERSION}"
            )
        cfg = manifest.inference_config
        # a v2 model other than the naive rule is a lag model: it needs the same lags as hgb-lag
        want_cfg = inference_config_for(model_id if legacy else "hgb-lag")
        wrong = sorted(k for k, v in want_cfg.items() if cfg.get(k) != v)
        if wrong:
            raise PredictorLoadError(f"inference_config {wrong} is not supported by this adapter")
        if legacy:
            main = _artifact_name(MODEL_FILES[model_id][0])
            entry = next((a for a in manifest.artifacts if a.path == main), None)
            if entry is None or entry.loader != loader:
                raise PredictorLoadError(f"candidate has no {loader} artifact {main}")
            trusted = tuple(t for t in entry.trusted_types if t in hgb.TRUSTED_TYPES)
            files = {
                name: _artifact(bundle_dir, manifest, _artifact_name(name))
                for name in model_artifacts(model_id)
            }
            forecaster = load_forecaster(model_id, files, trusted)
        else:
            assert recorded is not None
            forecaster = _backend_forecaster(recorded, bundle_dir, manifest)
    except (ArtifactError, CanonicalError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise PredictorLoadError(f"cannot load {model_id}: {exc}") from exc
    info = PredictorInfo(
        case=CASE,
        candidate=manifest.content_digest(),
        model_id=model_id,
        model_version=manifest.run.mlflow_model_version,
        input_schema=manifest.input_schema,
        output_schema=manifest.output_schema,
        preprocess_version=ft.PREPROCESS_VERSION,
        max_batch=MAX_BATCH,
    )
    return ForecastPredictor(info, forecaster)
