"""The fraud `train` and `predict_dev` DVC stages (U02), called from `pipelines/stage.py`.

train (reads `.factory/work/fraud_demo/features/{train,dev}.parquet`, the label events the split stage
copied to `.factory/work/fraud_demo/split/{train,dev}_label_events.parquet`, params `train`):
1. checks the configured inputs against the data contract (forbidden columns never reach a model)
   and the proposed loss assumption against the business contract;
2. computes the as-of history features of every train and dev row (vectorized,
   `features.history_aggregates`) and checks probe rows against requests built from the data
   truncated at their time (`features.check_point_in_time`): one future label or transaction fails
   the stage before anything is fitted;
3. selects the training targets: the train rows whose label was *observed by the training cutoff*
   (the last train transaction), with the latest version observed by then. A label that arrives
   later, or never, is excluded and counted, never a negative;
4. fits the amount rule (baseline) and the class-weighted LogisticRegression / HistGradientBoosting
   (comparisons) on those rows, and (M02) the XGBoost / LightGBM native boosters on the SAME rows and
   features (M01's guarded API; the stage process never imports torch), writes byte-deterministic files to
   `.factory/work/fraud_demo/model/<baseline|logreg|hgb|xgboost|lightgbm>/` (`model.json` / `model.skops` /
   `model.ubj` / `model.txt`, `preprocess.json`, `threshold.json`) plus `train.json`, and
   `model/comparison.json` (dev metrics side by side; the boosters under its `boosters` key). The boosters
   are trained only when `params["train"]` has their sections (`stage_models`);
5. chooses the daily review cap and the threshold on the dev scores (no labels) and computes the dev
   metrics on the matured dev labels (unknown labels excluded and counted);
6. records one MLflow run per model (params, dev metrics, dataset digests, signature, artifacts).
   The trial key is derived from the inputs, code and params, so a re-run of identical inputs finds
   the existing run instead of creating a second one; a cache hit runs nothing at all.

predict_dev writes `.factory/work/fraud_demo/predictions/<model>/dev.parquet` (`row_id`, `score`; no label
column) from the saved model files.

Labels are used for the training targets and aggregate dev metrics only; nothing row-level about
labels is printed or logged.
"""

from __future__ import annotations

import json
import re
import resource
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.cases.fraud_demo import (
    BOOSTER_MODELS,
    CASE,
    EXPERIMENT,
    LOSS_DECIDED,
    LOSS_STATUS,
    MODELS,
    POLICY,
    REVIEW_CAP_DECIDED,
    REVIEW_CAP_ITEM,
    REVIEW_CAP_STATUS,
    REVIEW_RULE,
    STAGE_DEPS,
    STAGE_MODELS,
    THRESHOLD_DECIDED,
    THRESHOLD_STATUS,
    devmetrics,
    models,
)
from mlops_factory.cases.fraud_demo import features as ft
from mlops_factory.cases.fraud_demo import threshold as th
from mlops_factory.cases.fraud_demo.artifacts import json_bytes, write_atomic
from mlops_factory.contracts.base import Role, Unknown
from mlops_factory.contracts.contracts import AutonomyContract, BusinessContract, EvaluationContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.evaluation import metrics as lib
from mlops_factory.interfaces.cases import FRAUD_SCORE_DIRECTION
from mlops_factory.paths import FactoryPaths

TRAIN_SCHEMA = "factory.fraud.train/v1"
COMPARISON_SCHEMA = "factory.fraud.comparison/v1"
GENERIC_CODE = ("src/mlops_factory/pipelines/stage.py", "src/mlops_factory/data/validate.py", "uv.lock")
ARTIFACTS = ("preprocess.json", "threshold.json")
EVENT_FILES: dict[str, str] = {"train": "train_label_events.parquet", "dev": "dev_label_events.parquet"}
FINAL = ft.NO_OBS - 1  # "every label version recorded so far" (the matured view of dev labels)
SELECTIVE_GAP = 0.1  # eventual label coverage differing by more than this between slice parts


class TrainError(RuntimeError):
    pass


def stage_models(params: Mapping[str, Any]) -> dict[str, str]:
    """The models the stages produce for `params`: the M5 models always, a booster only when
    `params["train"]` has its section (the committed params have both). A section that is no model's name
    is refused (`TrainError`). A run without the booster sections never imports a booster: xgboost and
    lightgbm cannot share a process with torch, and in-process callers (tests) may have it."""
    train = params.get("train", {})
    known = {d for d in STAGE_MODELS if d != "baseline"}
    unknown = sorted(str(k) for k, v in train.items() if isinstance(v, Mapping) and k not in known)
    if unknown:  # a typo such as `xgboots` must not silently drop a booster from the run
        raise TrainError(
            f"params train.{unknown} are neither a scalar setting nor a model section {sorted(known)}"
        )
    return {**MODELS, **{d: i for d, i in BOOSTER_MODELS.items() if d in train}}


def code_digest(root: Path) -> str:
    """Digest of the code (and contracts) the train stage runs; absent files are recorded as absent."""
    rels = sorted({*GENERIC_CODE, *(d for d in STAGE_DEPS["train"] if not d.startswith(".factory/"))})
    return digest_json({rel: digest_file(root / rel) if (root / rel).is_file() else None for rel in rels})


def open_tracking(root: Path) -> Any:
    """The factory MLflow server when it is running (ADR-0015), else its SQLite file directly."""
    from mlops_factory.tracking.mlflow_adapter import MlflowTracking
    from mlops_factory.tracking.server import health, is_owned, read_state

    paths = FactoryPaths(root)
    handle = read_state(paths.mlflow)
    if handle is not None and is_owned(handle) and health(handle.host, handle.port):
        return MlflowTracking.for_server(handle.url, lock_dir=paths.locks / "tracking")
    return MlflowTracking.local(paths.mlflow)


def _peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 3)


def _rel(paths: FactoryPaths, p: Path) -> str:
    return p.resolve().relative_to(paths.factory.resolve()).as_posix()


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class Inputs:
    meta: dict[str, Any]
    split_manifest: str | None
    event_digests: dict[str, str]
    history: ft.History  # train rows, then dev rows (input order)
    n_train: int
    n_dev: int

    @property
    def train_idx(self) -> np.ndarray:
        return np.arange(self.n_train, dtype=np.int64)

    @property
    def dev_idx(self) -> np.ndarray:
        return np.arange(self.n_train, self.n_train + self.n_dev, dtype=np.int64)

    def file_digests(self) -> dict[str, str]:
        return {
            **dict(self.meta.get("files", {})),
            **{f"events.{k}": v for k, v in self.event_digests.items()},
        }


def load_inputs(work: Path) -> Inputs:
    meta: dict[str, Any] = json.loads((work / "features.json").read_text())
    if meta.get("target") != ft.TARGET:
        raise TrainError(f"features.json target {meta.get('target')!r} is not {ft.TARGET!r}")
    split_meta = json.loads((work / "split.json").read_text()) if (work / "split.json").exists() else {}
    recorded = dict(split_meta.get("files", {}))
    frames, events, digests = [], [], {}
    for split, name in EVENT_FILES.items():
        f = work / "features" / f"{split}.parquet"
        if digest_file(f) != meta.get("files", {}).get(split):
            raise TrainError(f"features/{split}.parquet does not match features.json")
        frames.append(pd.read_parquet(f))
        ev = work / "split" / name
        if not ev.is_file():
            raise TrainError(f"split/{name} is missing (the split stage copies the label events)")
        digests[split] = digest_file(ev)
        if digests[split] != recorded.get(name):
            raise TrainError(f"split/{name} does not match split.json")
        events.append(pd.read_parquet(ev, columns=list(ft.EVENT_COLUMNS)))
    history = ft.prepare(ft.concat(frames), pd.concat(events, ignore_index=True))
    return Inputs(meta, split_meta.get("split_manifest"), digests, history, len(frames[0]), len(frames[1]))


def load_evaluation_contract(root: Path) -> EvaluationContract:
    doc = load_document(root / "contracts" / "cases" / CASE / "evaluation.yaml", expect=EvaluationContract)
    assert isinstance(doc, EvaluationContract)
    return doc


_REVIEW_SHARE_REF = re.compile(
    r"(?:^|\s)train\.review_share=([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)(?:\s|$)"
)


@dataclass(frozen=True)
class Decisions:
    """Statuses of the values that belong to people, derived from the protected contracts only."""

    review_cap_status: str
    threshold_status: str
    missed_fraud_cost_status: str
    loss_contract: str  # "unknown" | "decided" (business.yaml missed_fraud_cost)
    review_cap_contract: str  # "pending" | "decided" (autonomy.yaml human_decisions daily-review-cap)


def human_decisions(root: Path, tp: Mapping[str, Any]) -> Decisions:
    """Read the decisions from contracts/cases/fraud_demo/{business,autonomy}.yaml (protected paths).

    - loss: `business.yaml` `loss_assumptions[missed_fraud_cost]` unknown -> the params value is a
      proposal; a decided value must equal `train.missed_fraud_cost`;
    - review cap: an `autonomy.yaml` `human_decisions` item `daily-review-cap` (owner business_owner),
      decided with `value_ref` naming `train.review_share=<value>` equal to the params value; absent or
      pending -> the params value is a proposal.
    A status given in params must equal the derived one (params, which the agent may edit, cannot record
    a decision, and a stale "pending" after a decision is refused as well). Raises TrainError."""
    base = root / "contracts" / "cases" / CASE
    business = load_document(base / "business.yaml", expect=BusinessContract)
    assert isinstance(business, BusinessContract)
    entry = next((a for a in business.loss_assumptions if a.name == "missed_fraud_cost"), None)
    if entry is None or isinstance(entry.value, Unknown):
        loss_status, loss_contract = LOSS_STATUS, "unknown"
    elif float(entry.value) != float(tp["missed_fraud_cost"]):
        raise TrainError("train.missed_fraud_cost differs from the value decided in business.yaml")
    else:
        loss_status, loss_contract = LOSS_DECIDED, "decided"
    autonomy = load_document(base / "autonomy.yaml", expect=AutonomyContract)
    assert isinstance(autonomy, AutonomyContract)
    item = next((d for d in autonomy.human_decisions if d.item == REVIEW_CAP_ITEM), None)
    if item is None or item.status != "decided":
        cap_status, thr_status, cap_contract = REVIEW_CAP_STATUS, THRESHOLD_STATUS, "pending"
    else:
        if item.owner_role != Role.business_owner or item.decided_at is None:
            raise TrainError(f"autonomy.yaml {REVIEW_CAP_ITEM} must be decided by the business_owner")
        m = _REVIEW_SHARE_REF.search(item.value_ref or "")
        if m is None or float(m.group(1)) != float(tp["review_share"]):
            raise TrainError(
                f"train.review_share differs from the value decided in autonomy.yaml {REVIEW_CAP_ITEM}"
            )
        cap_status = REVIEW_CAP_DECIDED.format(date=item.decided_at.date().isoformat())
        thr_status, cap_contract = THRESHOLD_DECIDED, "decided"
    for key, derived in (("review_cap_status", cap_status), ("missed_fraud_cost_status", loss_status)):
        given = tp.get(key)
        if given is not None and given != derived:
            raise TrainError(
                f"params train.{key} is {given!r}, but contracts/cases/fraud_demo/ say "
                f"{derived!r}: a decision is recorded by its owner in the protected contracts, "
                "never in params"
            )
    return Decisions(cap_status, thr_status, loss_status, loss_contract, cap_contract)


# --------------------------------------------------------------------------- targets and labels


@dataclass(frozen=True)
class Prepared:
    inputs: Inputs
    x: np.ndarray  # features of every row (train, then dev)
    cutoff_us: int
    asof_probes: int
    parity_rows: int
    fit_idx: np.ndarray
    y_fit: np.ndarray
    fit: dict[str, Any]
    dev_labels: np.ndarray  # matured dev labels, -1 unknown
    dev_days: np.ndarray
    dev_slices: dict[str, np.ndarray]
    high_amount_cut: float
    label_report: dict[str, Any]


def _coverage(known: np.ndarray, parts: Mapping[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, mask in parts.items():
        rows = int(mask.sum())
        labelled = int((known & mask).sum())
        out[name] = {"rows": rows, "labelled": labelled, "coverage": labelled / rows if rows else None}
    return out


def _gap(cov: Mapping[str, Any], a: str, b: str) -> float | None:
    x, y = cov[a]["coverage"], cov[b]["coverage"]
    return None if x is None or y is None else abs(float(x) - float(y))


def label_report(
    known_train_final: np.ndarray,
    known_train_cutoff: np.ndarray,
    known_dev: np.ndarray,
    train_slices: Mapping[str, np.ndarray],
    dev_slices: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Label coverage overall and per slice part. Eventual coverage (every recorded label) differing
    between the parts of a slice points at selective review (labels only for transactions that were
    reviewed): metrics then describe the reviewed population, and unreviewed rows stay unknown."""

    def parts(sl: Mapping[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
        hi, new = sl["high_amount"], sl["new_customers"]
        return {
            "all": np.ones(n, dtype=bool),
            "high_amount": hi,
            "other_amount": ~hi,
            "new_customers": new,
            "known_customers": ~new,
        }

    train_cov = _coverage(known_train_final, parts(train_slices, known_train_final.size))
    dev_cov = _coverage(known_dev, parts(dev_slices, known_dev.size))
    gaps = {
        f"{split}.{a}_vs_{b}": _gap(cov, a, b)
        for split, cov in (("train", train_cov), ("dev", dev_cov))
        for a, b in (("high_amount", "other_amount"), ("new_customers", "known_customers"))
    }
    worst = max((g for g in gaps.values() if g is not None), default=0.0)
    return {
        "train_eventual": train_cov,
        "train_at_cutoff": _coverage(known_train_cutoff, {"all": np.ones(known_train_cutoff.size, bool)})[
            "all"
        ],
        "dev_eventual": dev_cov,
        "coverage_gaps": gaps,
        "max_coverage_gap": worst,
        "selective_review_suspected": bool(worst > SELECTIVE_GAP),
        "unlabelled_rows": "excluded from targets and label-based metrics (unknown, never negative)",
    }


def prepare(root: Path, work: Path, burn_in_days: int = 0) -> Prepared:
    inputs = load_inputs(work)
    h = inputs.history
    x, agg = ft.features_of(h)
    probes = ft.probe_rows(inputs.n_train, inputs.n_dev)
    checked = ft.check_point_in_time(h, agg, probes.tolist())
    tr, dv = inputs.train_idx, inputs.dev_idx
    if tr.size == 0 or dv.size == 0:
        raise TrainError("need train and dev rows")
    cutoff = int(h.t_us[tr].max())
    lab_cut, _ = ft.labels_at(h, cutoff)
    lab_final, _ = ft.labels_at(h, FINAL)
    first_obs = h.obs_us[:, 0]
    if isinstance(burn_in_days, bool) or not isinstance(burn_in_days, int) or not 0 <= burn_in_days < 30:
        raise TrainError(f"burn_in_days must be a whole number in [0, 30), got {burn_in_days!r}")
    burn_end = int(h.t_us.min()) + burn_in_days * ft.US_PER_DAY
    burned = h.t_us[tr] < burn_end
    fit_mask = (lab_cut[tr] >= 0) & ~burned
    fit_idx = tr[fit_mask]
    y_fit = lab_cut[fit_idx]
    fit = {
        "rows": int(fit_idx.size),
        "rows_digest": ft.rows_digest(h.row_id[fit_idx]),
        "positives": int((y_fit == 1).sum()),
        "negatives": int((y_fit == 0).sum()),
        "train_rows": int(tr.size),
        "cutoff": pd.Timestamp(cutoff, unit="us", tz="UTC").isoformat(),
        "burn_in_days": burn_in_days,
        "excluded_burn_in": int((burned & (lab_cut[tr] >= 0)).sum()),
        "excluded_label_after_cutoff": int(((first_obs[tr] != ft.NO_OBS) & (first_obs[tr] > cutoff)).sum()),
        "excluded_no_label_event": int((first_obs[tr] == ft.NO_OBS).sum()),
        "labels_corrected_after_cutoff": int((lab_final[fit_idx] != y_fit).sum()),
        "target_view": "latest label version observed at or before the cutoff (unknown labels excluded)",
    }
    if fit["positives"] == 0 or fit["negatives"] == 0:
        raise TrainError(f"labelled train rows need both classes (positives {fit['positives']})")
    # every row whose features are fitted or scored on dev equals its as-of request (not only probes)
    parity = ft.check_request_parity(h, agg, np.concatenate([fit_idx, dv]))
    cut = ft.high_amount_cut(h.amount[tr])
    prior = ft.prior_counts(h)
    slices_all = {"high_amount": h.amount >= cut, "new_customers": prior <= ft.NEW_CUSTOMER_MAX_PRIOR}
    report = label_report(
        lab_final[tr] >= 0,
        lab_cut[tr] >= 0,
        lab_final[dv] >= 0,
        {k: v[tr] for k, v in slices_all.items()},
        {k: v[dv] for k, v in slices_all.items()},
    )
    return Prepared(
        inputs=inputs,
        x=x,
        cutoff_us=cutoff,
        asof_probes=checked,
        parity_rows=parity,
        fit_idx=fit_idx,
        y_fit=y_fit,
        fit=fit,
        dev_labels=lab_final[dv],
        dev_days=ft.day_codes(h.t_us[dv]),
        dev_slices={k: v[dv] for k, v in slices_all.items()},
        high_amount_cut=cut,
        label_report=report,
    )


# --------------------------------------------------------------------------- train


def _tp(params: Mapping[str, Any], decisions: Decisions) -> dict[str, Any]:
    """Train params with every status replaced by the one derived from the contracts."""
    tp = dict(params["train"])
    tp.setdefault("burn_in_days", 0)
    tp["review_cap_status"] = decisions.review_cap_status
    tp["threshold_status"] = decisions.threshold_status
    tp["missed_fraud_cost_status"] = decisions.missed_fraud_cost_status
    tp["review_cap_contract"] = decisions.review_cap_contract
    return tp


def trial_key(
    model_dir: str, files: Mapping[str, str], features: list[str], tp: Mapping[str, Any], code: str
) -> str:
    """Deterministic identity of one logical trial: same inputs + code + params -> same key. Every
    non-derived value logged as a run param is part of it (statuses included)."""
    model_id = STAGE_MODELS[model_dir]
    ident = {
        "case": CASE,
        "model": model_id,
        "inputs": dict(files),
        "features": list(features),
        "params": {
            "seed": int(tp["seed"]),
            "burn_in_days": int(tp["burn_in_days"]),
            "review_share": float(tp["review_share"]),
            "review_cap_status": str(tp["review_cap_status"]),
            "missed_fraud_cost": float(tp["missed_fraud_cost"]),
            "missed_fraud_cost_status": str(tp["missed_fraud_cost_status"]),
            **models.model_params(model_id, tp.get(model_dir)),
        },
        "preprocess": ft.spec_digest(),
        "code": code,
    }
    return f"{CASE}-{model_dir}-{digest_json(ident).removeprefix('sha256:')[:20]}"


def train(
    root: Path, work: Path, params: Mapping[str, Any], *, tracking: Any | None = None
) -> dict[str, dict[str, Any]]:
    paths = FactoryPaths(root)
    contract = ft.load_contract(root)
    ft.check_contract(contract, list(params["features"]))
    evaluation = load_evaluation_contract(root)
    decisions = human_decisions(root, params["train"])
    tp = _tp(params, decisions)
    loss_state = decisions.loss_contract
    prep = prepare(root, work, int(tp["burn_in_days"]))
    code = code_digest(root)
    store = tracking if tracking is not None else open_tracking(root)
    out: dict[str, dict[str, Any]] = {}
    for model_dir, model_id in stage_models(params).items():
        out[model_dir] = _train_one(
            paths,
            work,
            model_dir,
            model_id,
            tp,
            prep,
            evaluation,
            list(params["features"]),
            code,
            store,
            loss_state,
        )
        m = out[model_dir]["dev_metrics"]
        print(
            f"train: {model_dir} fitted on {prep.fit['rows']} labelled train rows; dev "
            + ", ".join(f"{k}={v['status']}" for k, v in sorted(m.items())),
            file=sys.stderr,
        )
    write_atomic(work / "model" / "comparison.json", json_bytes(comparison(out)))
    return out


def comparison(docs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Dev metrics of the baseline and the comparisons side by side (dev exploration, not acceptance).

    `models` is the M5 set (amount rule, LogisticRegression, HistGradientBoosting); the M02 boosters, if
    trained, are under `boosters` with the same row layout, so the M5 table keeps its exact shape."""
    base = docs["baseline"]["dev_metrics"]

    def row(doc: Mapping[str, Any]) -> dict[str, Any]:
        metrics = doc["dev_metrics"]
        delta = {}
        for name in ("average_precision", "recall_at_daily_review_cap"):
            a, b = metrics[name], base[name]
            ok = a["status"] == b["status"] == "ok"
            delta[name] = (a["value"] - b["value"]) if ok else None
        return {
            "model_id": doc["model_id"],
            "trial_key": doc["trial_key"],
            "threshold": doc["threshold"]["threshold"],
            "metrics": {k: {"value": v["value"], "status": v["status"]} for k, v in metrics.items()},
            "minus_baseline": delta,
        }

    rows = {d: row(doc) for d, doc in docs.items() if d in MODELS}
    boosters = {d: row(doc) for d, doc in docs.items() if d in BOOSTER_MODELS}
    out: dict[str, Any] = {
        "schema_version": COMPARISON_SCHEMA,
        "case": CASE,
        "baseline": "baseline",
        "split": "dev",
        "note": "dev exploration values; acceptance evaluation (G02/G04) decides, not this table",
        "models": rows,
    }
    if boosters:
        out["boosters"] = boosters
    return out


def _threshold_doc(choice: th.ReviewChoice, tp: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **choice.as_dict(),
        "rule": REVIEW_RULE,
        "policy": POLICY,
        "score_direction": FRAUD_SCORE_DIRECTION,
        "review_cap_status": str(tp["review_cap_status"]),
        "threshold_status": str(tp["threshold_status"]),
        "missed_fraud_cost": float(tp["missed_fraud_cost"]),
        "missed_fraud_cost_status": str(tp["missed_fraud_cost_status"]),
    }


def _slice_metrics(prep: Prepared, dev_scores: np.ndarray, evaluation: EvaluationContract) -> dict[str, Any]:
    """Dev AP per evaluation-contract slice, with the same inconclusive rules (slice min_samples)."""
    known = prep.dev_labels >= 0
    out: dict[str, Any] = {}
    for spec in evaluation.slices:
        mask = prep.dev_slices.get(spec.name)
        if mask is None:
            out[spec.name] = {"status": "inconclusive", "reason": "slice not computed by this adapter"}
            continue
        ms = spec.min_samples or evaluation.min_samples
        sel = known & mask
        y = prep.dev_labels[sel]
        why = devmetrics.undefined(y, ms.positives, ms.negatives)
        value = None if why else lib.average_precision(y, dev_scores[sel])
        out[spec.name] = {
            "metric": "average_precision",
            "rows": int(mask.sum()),
            "labelled_rows": int(sel.sum()),
            "positives": int((y == 1).sum()),
            "value": value,
            "status": "ok" if value is not None else "inconclusive",
            "reason": why if why else (None if value is not None else "undefined for these scores"),
        }
    return out


def _train_one(
    paths: FactoryPaths,
    work: Path,
    model_dir: str,
    model_id: str,
    tp: Mapping[str, Any],
    prep: Prepared,
    evaluation: EvaluationContract,
    features: list[str],
    code: str,
    store: Any,
    loss_state: str,
) -> dict[str, Any]:
    started_at = datetime.now(UTC)
    t0, c0 = time.monotonic(), time.process_time()
    seed = int(tp["seed"])
    hyper = models.model_params(model_id, tp.get(model_dir))
    model_file, loader = models.MODEL_FILES[model_id]
    fitted = models.fit(model_id, prep.x[prep.fit_idx], prep.y_fit, seed=seed, params=hyper)
    out = work / "model" / model_dir
    model_bytes = models.to_bytes(model_id, fitted)
    write_atomic(out / model_file, model_bytes)
    write_atomic(out / "preprocess.json", json_bytes(ft.spec()))
    # dev scores come from the saved file (a booster file is pinned to the digest of the bytes just written)
    scorer = models.load_scorer(model_id, out / model_file, digest=digest_bytes(model_bytes))
    dev_scores = scorer.score(prep.x[prep.inputs.dev_idx])
    choice = th.choose(dev_scores, prep.dev_days, float(tp["review_share"]))
    thr = _threshold_doc(choice, tp)
    write_atomic(out / "threshold.json", json_bytes(thr))
    known = prep.dev_labels >= 0
    min_s = evaluation.min_samples
    metrics = devmetrics.dev_metrics(
        prep.dev_labels[known],
        dev_scores[known],
        prep.dev_days[known],
        threshold=choice.threshold,
        review_cap=choice.daily_review_cap,
        missed_fraud_cost=float(tp["missed_fraud_cost"]),
        reviews=choice.dev_reviews,
        n_days=choice.dev_days,
        min_positives=min_s.positives,
        min_negatives=min_s.negatives,
    )
    slices = _slice_metrics(prep, dev_scores, evaluation)
    dev_labels = {
        "rows": int(known.size),
        "labelled": int(known.sum()),
        "unlabelled": int((~known).sum()),
        "positives": int((prep.dev_labels == 1).sum()),
        "view": "latest label version recorded (matured); unlabelled rows excluded, never negative",
    }
    artifacts = {name: digest_file(out / name) for name in (model_file, *ARTIFACTS)}
    files = prep.inputs.file_digests()
    key = trial_key(model_dir, files, features, tp, code)
    resources = {
        "wall_seconds": round(time.monotonic() - t0, 3),
        "cpu_seconds": round(time.process_time() - c0, 3),
        "peak_rss_mib": _peak_rss_mib(),
    }
    info = models.fit_info(model_id, fitted, prep.y_fit)
    run_id, reused = _record(
        store, paths, out, key, model_dir, model_id, tp=tp, hyper=hyper, prep=prep, choice=choice,
        metrics=metrics, dev_labels=dev_labels, artifacts=artifacts, files=files, code=code,
        resources=resources, loss_state=loss_state,
    )  # fmt: skip
    doc = {
        "schema_version": TRAIN_SCHEMA,
        "case": CASE,
        "model_dir": model_dir,
        "model_id": model_id,
        "family": models.FAMILIES[model_id],
        "loader": loader,
        "trusted_types": list(models.TRUSTED_TYPES[model_id]),
        "trial_key": key,
        "experiment": EXPERIMENT,
        "mlflow_run_id": run_id,
        "mlflow_run_reused": reused,
        "seed": seed,
        "params": hyper,
        "fit": {**prep.fit, **info, "feature_names": list(ft.FEATURE_NAMES)},
        "asof_check": {
            "probes": prep.asof_probes,
            "request_parity_rows": prep.parity_rows,
            "status": "passed",
        },
        "threshold": thr,
        "loss_assumption": {
            "missed_fraud_cost": float(tp["missed_fraud_cost"]),
            "status": str(tp["missed_fraud_cost_status"]),
            "business_contract": loss_state,
            "unit": "relative to one review",
        },
        "review_cap": {
            "review_share": float(tp["review_share"]),
            "daily_review_cap": int(choice.daily_review_cap),
            "status": str(tp["review_cap_status"]),
            "autonomy_contract": str(tp["review_cap_contract"]),
        },
        "dev_labels": dev_labels,
        "dev_metrics": {k: v.as_dict() for k, v in metrics.items()},
        "dev_slices": slices,
        "high_amount_cut": prep.high_amount_cut,
        "label_report": prep.label_report,
        "artifacts": artifacts,
        "inputs": {**files, "split_manifest": prep.inputs.split_manifest},
        "code_digest": code,
        "preprocess_digest": ft.spec_digest(),
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(UTC).isoformat(),
        "resources": resources,
    }
    write_atomic(out / "train.json", json.dumps(doc, indent=1, sort_keys=True).encode())
    return doc


def _record(
    store: Any,
    paths: FactoryPaths,
    out: Path,
    key: str,
    model_dir: str,
    model_id: str,
    *,
    tp: Mapping[str, Any],
    hyper: Mapping[str, Any],
    prep: Prepared,
    choice: th.ReviewChoice,
    metrics: Mapping[str, devmetrics.DevMetric],
    dev_labels: Mapping[str, Any],
    artifacts: Mapping[str, str],
    files: Mapping[str, str],
    code: str,
    resources: Mapping[str, float],
    loss_state: str,
) -> tuple[str, bool]:
    """One MLflow run per (model, trial key). Returns (run id, whether an existing run was reused)."""
    from mlops_factory.contracts.manifests import Resources
    from mlops_factory.tracking.mlflow_adapter import (
        TAG_TRIAL,
        DatasetRef,
        TrialRecord,
        signature_from_examples,
    )

    fit = prep.fit
    params: dict[str, str | int | float | bool] = {
        "model_id": model_id,
        "model_dir": model_dir,
        "family": models.FAMILIES[model_id],
        "seed": int(tp["seed"]),
        "burn_in_days": int(tp["burn_in_days"]),
        "review_share": float(tp["review_share"]),
        "review_cap_status": str(tp["review_cap_status"]),
        "daily_review_cap": int(choice.daily_review_cap),
        "threshold_status": str(tp["threshold_status"]),
        "missed_fraud_cost": float(tp["missed_fraud_cost"]),
        "missed_fraud_cost_status": str(tp["missed_fraud_cost_status"]),
        "loss_assumption_contract": loss_state,
        "review_cap_contract": str(tp["review_cap_contract"]),
        "preprocess_version": ft.PREPROCESS_VERSION,
        "score_direction": FRAUD_SCORE_DIRECTION,
        "policy": POLICY,
        "fit_rows": int(fit["rows"]),
        "fit_rows_digest": str(fit["rows_digest"]),
        "fit_positives": int(fit["positives"]),
        "train_rows": int(fit["train_rows"]),
        "training_cutoff": str(fit["cutoff"]),
        "excluded_burn_in": int(fit["excluded_burn_in"]),
        "excluded_label_after_cutoff": int(fit["excluded_label_after_cutoff"]),
        "excluded_no_label_event": int(fit["excluded_no_label_event"]),
        "labels_corrected_after_cutoff": int(fit["labels_corrected_after_cutoff"]),
        "asof_probes": int(prep.asof_probes),
        "asof_request_parity_rows": int(prep.parity_rows),
        "code_digest": code,
        **{f"hp.{k}": v for k, v in sorted(hyper.items())},
        **{f"artifact.{name}": d for name, d in sorted(artifacts.items())},
    }
    values: dict[str, float] = {
        "dev.threshold": choice.threshold,
        "dev.daily_review_cap": float(choice.daily_review_cap),
        "dev.max_daily_reviews": float(choice.dev_max_daily_reviews),
        "dev.review_rate": choice.dev_reviews / choice.dev_rows,
        "dev.rows": float(choice.dev_rows),
        "dev.labelled_rows": float(dev_labels["labelled"]),
        "dev.unlabelled_rows": float(dev_labels["unlabelled"]),
        "label.max_coverage_gap": float(prep.label_report["max_coverage_gap"]),
    }
    tags: dict[str, str] = {
        "label.selective_review_suspected": str(prep.label_report["selective_review_suspected"]).lower(),
        "loss_assumption.status": str(tp["missed_fraud_cost_status"]),
    }
    for name, m in metrics.items():
        tags[f"dev.{name}.status"] = m.status
        if m.value is not None:
            values[f"dev.{name}"] = m.value
    datasets = [
        DatasetRef(
            name=f"fraud-features.{split}",
            digest=str(files[split]),
            context=split,
            source=f"work/{CASE}/features/{split}.parquet",
        )
        for split in ("train", "dev")
        if split in files
    ] + [
        DatasetRef(
            name=f"fraud-label-events.{split}",
            digest=str(files[f"events.{split}"]),
            context=split,
            source=f"work/{CASE}/split/{EVENT_FILES[split]}",
        )
        for split in ("train", "dev")
        if f"events.{split}" in files
    ]
    example_out = {"fraud_score": 0.5, "threshold": 0.5, "review_recommended": True, "policy": POLICY}
    signature = signature_from_examples(pd.DataFrame([ft.EXAMPLE_RECORD]), pd.DataFrame([example_out]))
    base: dict[str, Any] = {
        "trial_key": key,
        "experiment": EXPERIMENT,
        "case_id": CASE,
        "baseline": model_dir == "baseline",
        "params": params,
        "datasets": datasets,
        "signature": signature,
        "tags": tags,
    }
    existing = [r for r in store.find_runs(TAG_TRIAL, key) if r.status == "FINISHED"]
    if existing:  # identical inputs were trained and recorded before: the same record is a no-op
        run = store.record(TrialRecord(**base, status="FINISHED", metrics=values))
        return str(run.run_id), True
    run = store.record(TrialRecord(**base, status="RUNNING"))
    for name in artifacts:
        store.client.log_artifact(run.run_id, str(out / name), artifact_path="model")
    run = store.record(
        TrialRecord(**base, status="FINISHED", metrics=values, resources=Resources(**resources))
    )
    return str(run.run_id), False


# --------------------------------------------------------------------------- predict_dev


def predict_dev(root: Path, work: Path, params: Mapping[str, Any]) -> dict[str, str]:
    paths = FactoryPaths(root)
    inputs = load_inputs(work)
    h = inputs.history
    x_dev, _ = ft.features_of(h, inputs.dev_idx)
    row_ids = h.row_id[inputs.dev_idx].astype(str)
    written: dict[str, str] = {}
    for model_dir, model_id in stage_models(params).items():
        mdir = work / "model" / model_dir
        doc = json.loads((mdir / "train.json").read_text())
        for name, d in doc["artifacts"].items():
            if digest_file(mdir / name) != d:
                raise TrainError(f"{model_dir}/{name} changed after training")
        if doc["inputs"].get("events.dev") != inputs.event_digests["dev"]:
            raise TrainError(f"{model_dir}: the dev label events changed after training")
        model_file = models.MODEL_FILES[model_id][0]
        scores = models.load_scorer(model_id, mdir / model_file, digest=doc["artifacts"][model_file]).score(
            x_dev
        )
        reviews = int((scores >= float(doc["threshold"]["threshold"])).sum())
        if reviews != int(doc["threshold"]["dev_reviews"]):
            raise TrainError(f"{model_dir}: dev scores differ from the ones the threshold was chosen on")
        frame = pd.DataFrame({"row_id": row_ids, "score": scores.astype(np.float64)})
        dst = work / "predictions" / model_dir / "dev.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        frame.to_parquet(tmp, index=False)
        tmp.replace(dst)
        written[model_dir] = _rel(paths, dst)
        print(f"predict_dev: {model_dir} scored {len(frame)} dev rows", file=sys.stderr)
    return written
