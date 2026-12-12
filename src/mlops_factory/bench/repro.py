"""Reproduction of a training run in project copies, compared in separate parts (Q03).

    cal = calibrate(root, "anomaly_demo", work_dir=..., repeats=2, seeds=[1, 2])   # beforehand
    rep = reproduce(root, "anomaly_demo", "iforest", calibration=(cal_digest, cal_doc), work_dir=...)

**Reference.** The training records the case's train stage wrote in the original project
(`.factory/work/<case>/model/<model>/train.json`, one per model of the case), read by digest. With a
frozen candidate (`candidate=`), its manifest's lock, contract digests and trial key are compared too.

**Copies.** Every run happens in a fresh copy (`project_copy`): `pyproject.toml`, `uv.lock`, `src/`,
`contracts/`, `assets/`, `pipelines/<case>/{pipeline.yaml,params.yaml}`, `.factory/data/` and
`.factory/models/` - never `.factory/work` (so nothing is reused), the MLflow store, the ledger, the
object store or `.factory/operator` (the acceptance holdout and tokens). A copy inside the project is
allowed only under `.factory/bench/`. The original project is only read.

**Runs.** `run_pipeline` runs the five stages in the copy, either as the pipeline workflow exactly as
`factory pipeline run` does (`executor="temporal"`, J04: the copy gets its own dev server and worker,
which `runner.run` starts and stops; the stages resolve the copy through `FACTORY_PROJECT_ROOT`) or by
calling the same stage functions in this process (`executor="inprocess"`, faster; used by the tests and
the calibration). A stage that the workflow reports as a cache hit did not run. The executor that DVC
provided is retired (J04) and refused like any other unknown name.

**Calibration (beforehand).** `calibrate` retrains `repeats` times with the reference seed and once
per extra seed (default: the experiment contract's other seeds). Per model and metric:
`spread` = max - min of the reference and the same-seed runs; `tolerance` = max(`TOL_FLOOR`,
`TOL_FACTOR` x spread) (CPU numerics: 0 spread means an exact match up to float noise); across seeds
(the reference and the extra seeds) the mean, the sample sd, a 95% t-interval of the mean and a 95%
t *prediction* interval for one new run. The calibration is a content-addressed report of its own,
made before the reproduction and passed to it by digest.

**Comparison (`compare`), four parts, each with its own verdict:**

- provenance (`same` | `differs`): the recorded code digest, input digests (feature files and split
  manifest), seed, params and preprocess digest of the reference and the reproduction; the copy's
  `uv.lock`, `params.yaml` and contract digests against the original's (and the candidate's); the
  `mlops_factory` files the process actually imports against the copied `src/`.
- execution (`same` | `differs` | `not_executed`): every stage ran in the reproduction (none failed,
  cached or skipped), the run is fresh (no work directory before it, every training record written
  after it started, no MLflow run reused) and every model's trial key equals the reference's.
- metrics (`reproduced` | `within_seed_variation` | `not_reproduced` | `inconclusive`): per model and
  metric, |reproduction - reference| <= the calibrated tolerance is reproduced; otherwise a value inside
  the seeds' prediction interval is within seed variation (PyTorch nondeterminism); otherwise not
  reproduced. A calibration from another machine or device, or a metric without a tolerance, is
  inconclusive. Byte-identical model artifacts are reported (not required).
- conclusions (`same` | `changed` | `inconclusive`): each metric's status, the ranking of the models by
  the evaluation contract's primary metric (its direction), and whether the chosen model beats the
  baseline model.

The summary is `reproduced` only if all four parts say so; a provenance or execution difference makes
it `not_a_reproduction` (the metrics of another run are not a reproduction's). Refused outright
(`ReproductionRefused`): a reproduction record equal to the reference record or to a calibration run
(comparing a run with itself), a copy at or above the original, a calibration for another reference
run or case, or a calibration that is not older than the reproduction.
"""

from __future__ import annotations

import contextlib
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from mlops_factory.bench.load import BenchRefused
from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.paths import FactoryPaths

STAGES = ("validate", "split", "features", "train", "predict_dev")
EXECUTORS = ("temporal", "inprocess")
TOL_FLOOR = 1e-9
TOL_FACTOR = 2.0
COPY_FILES = ("pyproject.toml", "uv.lock")
COPY_DIRS = ("src", "contracts", "assets")
COPY_FACTORY = ("data", "models")
MACHINE_KEYS = ("model", "cpu", "arch", "cores_logical", "os", "python")


class ReproductionRefused(BenchRefused):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


# ----------------------------------------------------------------------------- copies


def _ignore(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n in ("__pycache__", ".DS_Store") or n.endswith((".pyc", ".pyo"))}


def project_copy(src_root: Path, dest: Path, case: str) -> Path:
    """A fresh copy of what `case`'s pipeline reads (see the module docstring)."""
    src = src_root.resolve()
    dst = dest.resolve()
    if dst == src or dst in src.parents:
        raise ReproductionRefused(f"the copy {dst} would be the project or contain it")
    if src in dst.parents and (src / ".factory" / "bench") not in (dst, *dst.parents):
        raise ReproductionRefused("a copy inside the project must be under .factory/bench/")
    if dst.exists():
        raise ReproductionRefused(f"{dst} exists: every run needs a fresh copy")
    params = src / "pipelines" / case / "params.yaml"
    if not params.is_file():
        raise ReproductionRefused(f"pipelines/{case}/params.yaml is missing in the original project")
    dst.mkdir(parents=True)
    for rel in COPY_FILES:
        if not (src / rel).is_file():
            raise ReproductionRefused(f"{rel} is missing in the original project")
        shutil.copy2(src / rel, dst / rel)
    for rel in COPY_DIRS:
        if (src / rel).is_dir():
            shutil.copytree(src / rel, dst / rel, symlinks=True, ignore=_ignore)
    (dst / "pipelines" / case).mkdir(parents=True)
    for name in ("pipeline.yaml", "params.yaml"):
        if (src / "pipelines" / case / name).is_file():
            shutil.copy2(src / "pipelines" / case / name, dst / "pipelines" / case / name)
    for rel in COPY_FACTORY:
        if (src / ".factory" / rel).is_dir():
            shutil.copytree(src / ".factory" / rel, dst / ".factory" / rel, symlinks=True)
    link_holdout(src, dst, case)
    return dst


def _holdout_files(src: Path, case: str) -> list[str]:
    """`.factory`-relative paths of the split manifest's files that are never copied (the holdout)."""
    import json

    man = src / ".factory" / "data" / "manifests" / f"{case}-split.manifest.json"
    if not man.is_file():
        return []
    out = []
    for f in json.loads(man.read_text(encoding="utf-8")).get("files", []):
        rel = str(f.get("path", ""))
        name = Path(rel).name
        if rel.startswith("operator/") or "acceptance" in name or name.startswith("assignment"):
            out.append(rel)
    return out


def link_holdout(src: Path, dst: Path, case: str) -> list[str]:
    """Symlink (never copy) the holdout files the `validate` stage digests into the copy (a copy of such a
    file that `COPY_FACTORY` brought along is replaced by the link).

    `stage_validate` checks every file of the split manifest against its digest, the acceptance file
    included; it never reads its content into the DAG (`stage_split` skips it). A symlink lets that
    check pass without a second copy of the holdout bytes, and `run_pipeline` removes the links as
    soon as the stages ended (also with `keep`). Nothing reads through them but the digest check."""
    linked = []
    for rel in _holdout_files(src, case):
        target = src / ".factory" / rel
        if target.is_file():
            link = dst / ".factory" / rel
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink() or link.exists():  # a holdout file `.factory/data` brought along
                link.unlink()
            link.symlink_to(target)
            linked.append(rel)
    return linked


def unlink_holdout(copy_root: Path, case: str) -> int:
    """Remove the symlinks `link_holdout` made (only symlinks are ever removed)."""
    n = 0
    for rel in _holdout_files(copy_root, case):
        link = copy_root / ".factory" / rel
        if link.is_symlink():
            link.unlink()
            n += 1
    return n


def _set_seed(copy_root: Path, case: str, seed: int) -> None:
    p = copy_root / "pipelines" / case / "params.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data.setdefault("train", {})["seed"] = int(seed)
    p.write_text(
        f"# seed set to {seed} by the Q03 calibration (a copy; the original is unchanged)\n"
        + yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


# ----------------------------------------------------------------------------- training records


def metric_values(doc: Mapping[str, Any]) -> tuple[dict[str, float | None], dict[str, str | None]]:
    """Numeric dev metrics (and the decision threshold) of a training record, and their statuses."""
    values: dict[str, float | None] = {}
    statuses: dict[str, str | None] = {}
    for name, v in sorted(dict(doc.get("dev_metrics") or {}).items()):
        if isinstance(v, Mapping) and "value" in v:
            raw, status = v.get("value"), v.get("status")
        elif isinstance(v, int | float) and not isinstance(v, bool):
            raw, status = v, None
        else:
            continue
        num = raw if isinstance(raw, int | float) and not isinstance(raw, bool) else None
        values[name] = float(num) if num is not None and math.isfinite(float(num)) else None
        statuses[name] = None if status is None else str(status)
    thr = doc.get("threshold")
    if isinstance(thr, Mapping) and isinstance(thr.get("threshold"), int | float):
        values["decision_threshold"] = float(thr["threshold"])
    return values, statuses


def record_summary(doc: Mapping[str, Any]) -> dict[str, Any]:
    values, statuses = metric_values(doc)
    return {
        "model_id": doc.get("model_id"),
        "trial_key": doc.get("trial_key"),
        "seed": doc.get("seed"),
        "params": doc.get("params"),
        "code_digest": doc.get("code_digest"),
        "preprocess_digest": doc.get("preprocess_digest"),
        "inputs": doc.get("inputs"),
        "artifacts": doc.get("artifacts"),
        "mlflow_run_reused": doc.get("mlflow_run_reused"),
        "started_at": doc.get("started_at"),
        "metrics": values,
        "statuses": statuses,
    }


def training_records(root: Path, case: str) -> dict[str, dict[str, Any]]:
    """`{model_dir: {"digest": ..., "summary": ...}}` of the train stage's records in `root`."""
    import json

    base = FactoryPaths(root).work / case / "model"
    out: dict[str, dict[str, Any]] = {}
    if not base.is_dir():
        return out
    for p in sorted(base.glob("*/train.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        out[p.parent.name] = {"digest": digest_file(p), "summary": record_summary(doc)}
    return out


def project_files(root: Path, case: str) -> dict[str, Any]:
    from mlops_factory.contracts.registry import load_document

    def maybe(p: Path) -> str | None:
        return digest_file(p) if p.is_file() else None

    contracts = {}
    for kind in ("business", "data", "experiment", "evaluation"):
        p = root / "contracts" / "cases" / case / f"{kind}.yaml"
        contracts[kind] = load_document(p).content_digest() if p.is_file() else None
    params = root / "pipelines" / case / "params.yaml"
    pdata = yaml.safe_load(params.read_text(encoding="utf-8")) if params.is_file() else {}
    return {
        "uv_lock": maybe(root / "uv.lock"),
        "params": digest_json(pdata) if pdata else None,
        "device": (pdata or {}).get("device", "cpu"),
        "contracts": contracts,
    }


def executed_code(copy_root: Path) -> dict[str, Any]:
    """Do the `mlops_factory` files this process imports equal the copied `src/` files?"""
    import mlops_factory

    installed = Path(mlops_factory.__file__).resolve().parent
    copied = copy_root / "src" / "mlops_factory"
    files = sorted(p for p in copied.rglob("*.py") if "__pycache__" not in p.parts) if copied.is_dir() else []
    differing = []
    for p in files:
        rel = p.relative_to(copied)
        twin = installed / rel
        if not twin.is_file() or digest_file(twin) != digest_file(p):
            differing.append(f"src/mlops_factory/{rel.as_posix()}")
    return {"files": len(files), "differing": differing[:20], "equal": bool(files) and not differing}


# ----------------------------------------------------------------------------- runs


def run_pipeline(copy_root: Path, case: str, *, executor: str, seed: int | None = None) -> dict[str, Any]:
    """Run the case's stages in a fresh copy; the stage outcomes and the training records."""
    if executor not in EXECUTORS:
        raise BenchRefused(f"executor must be one of {EXECUTORS}, not {executor!r}")
    work = FactoryPaths(copy_root).work / case
    if work.exists():
        raise ReproductionRefused(f"{work} exists before the run: a reproduction runs on a fresh copy")
    if seed is not None:
        _set_seed(copy_root, case, seed)
    started = _now()
    t0 = time.perf_counter()
    stages: list[dict[str, Any]] = []
    try:
        return _run_stages(copy_root, case, executor, seed, started, t0, stages)
    finally:
        unlink_holdout(copy_root, case)


def _run_stages(
    copy_root: Path,
    case: str,
    executor: str,
    seed: int | None,
    started: datetime,
    t0: float,
    stages: list[dict[str, Any]],
) -> dict[str, Any]:
    work = FactoryPaths(copy_root).work / case
    workflow: dict[str, Any] | None = None  # the Temporal run behind the stages (None for in-process)
    if executor == "inprocess":
        from mlops_factory.pipelines import stage as st

        params = st._params(copy_root, case)
        work.mkdir(parents=True, exist_ok=True)
        for name in STAGES:
            s0 = time.perf_counter()
            try:
                getattr(st, f"stage_{name}")(copy_root, case, work, params)
                stages.append({"stage": name, "ran": True, "cached": False, "exit_code": 0})
            except BaseException as exc:  # SystemExit from a stage is a failed stage
                if isinstance(exc, KeyboardInterrupt):
                    raise
                stages.append({"stage": name, "ran": False, "cached": False, "error": type(exc).__name__})
                break
            finally:
                stages[-1]["wall_s"] = round(time.perf_counter() - s0, 3) if stages else None
    else:
        from mlops_factory.pipelines.runner import run

        rec = run(copy_root, case)
        for name in STAGES:
            ran = name in rec["ran"]
            cached = name in rec["cache_hits"]
            stages.append({"stage": name, "ran": ran, "cached": cached, "exit_code": rec["exit_code"]})
        workflow = {k: rec.get(k) for k in ("workflow_id", "run_id", "disposition", "state", "reason")}
    ended = _now()
    records = training_records(copy_root, case)
    return {
        "executor": executor,
        "workflow": workflow,
        "seed_override": seed,
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "stages": stages,
        "all_ran": len(stages) == len(STAGES) and all(s["ran"] and not s["cached"] for s in stages),
        "records": records,
        "files": project_files(copy_root, case),
        "executed_code": executed_code(copy_root),
    }


def _remove(path: Path) -> None:
    with contextlib.suppress(OSError):
        shutil.rmtree(path)


# ----------------------------------------------------------------------------- calibration


def _seed_stats(values: Sequence[float]) -> dict[str, Any]:
    n = len(values)
    out: dict[str, Any] = {"n": n, "values": [round(v, 12) for v in values]}
    if n < 2:
        return out
    from scipy import stats

    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    t = float(stats.t.ppf(0.975, n - 1))
    half_ci = t * sd / math.sqrt(n)
    half_pi = t * sd * math.sqrt(1.0 + 1.0 / n)
    out.update(
        mean=mean,
        sd=sd,
        ci95=[mean - half_ci, mean + half_ci],
        prediction95=[mean - half_pi, mean + half_pi],
        method="t-interval over seeds (ci95: the mean; prediction95: one new run)",
    )
    return out


def experiment_seeds(root: Path, case: str) -> list[int]:
    from mlops_factory.contracts.contracts import ExperimentContract
    from mlops_factory.contracts.registry import load_document

    doc = load_document(root / "contracts" / "cases" / case / "experiment.yaml", expect=ExperimentContract)
    assert isinstance(doc, ExperimentContract)
    return [int(s) for s in doc.seeds]


def calibrate(
    root: Path,
    case: str,
    *,
    work_dir: Path,
    repeats: int = 2,
    seeds: Sequence[int] | None = None,
    executor: str = "temporal",
    keep: bool = False,
) -> dict[str, Any]:
    """Results of a calibration (stored by the caller as a `calibration` report)."""
    from mlops_factory.bench.machine import machine_info

    if repeats < 1:
        raise BenchRefused("a calibration needs at least one same-seed repeat")
    reference = training_records(root, case)
    if not reference:
        raise ReproductionRefused(f"{case} has no training record in the original project to calibrate for")
    ref_seed = {s["summary"]["seed"] for s in reference.values()}
    if len(ref_seed) != 1:
        raise ReproductionRefused(
            f"the reference models were trained with different seeds {sorted(map(str, ref_seed))}"
        )
    base_seed = int(next(iter(ref_seed)))
    extra = [
        int(s) for s in (seeds if seeds is not None else experiment_seeds(root, case)) if int(s) != base_seed
    ]
    runs: list[dict[str, Any]] = []
    plan = [("same_seed", None)] * repeats + [("seed", s) for s in extra]
    for k, (kind, seed) in enumerate(plan):
        copy = project_copy(root, work_dir / f"calibration-{k}", case)
        try:
            run = run_pipeline(copy, case, executor=executor, seed=seed)
        finally:
            if not keep:
                _remove(copy)
        if not run["all_ran"]:
            raise ReproductionRefused(
                f"calibration run {k} ({kind}) did not run every stage: {run['stages']}"
            )
        run.pop("executed_code", None)
        runs.append({"kind": kind, "seed": base_seed if seed is None else seed, **run})
    tolerance: dict[str, dict[str, float | None]] = {}
    spread: dict[str, dict[str, float | None]] = {}
    seed_variation: dict[str, dict[str, Any]] = {}
    identical: dict[str, bool] = {}
    for model, ref in reference.items():
        ref_m = ref["summary"]["metrics"]
        tolerance[model], spread[model], seed_variation[model] = {}, {}, {}
        same = [r["records"].get(model) for r in runs if r["kind"] == "same_seed"]
        identical[model] = all(
            s is not None and s["summary"]["artifacts"] == ref["summary"]["artifacts"] for s in same
        )
        for metric, ref_value in ref_m.items():
            vals = [ref_value, *[None if s is None else s["summary"]["metrics"].get(metric) for s in same]]
            if any(v is None for v in vals):
                tolerance[model][metric] = spread[model][metric] = None
            else:
                nums = [float(v) for v in vals if v is not None]
                sp = max(nums) - min(nums)
                spread[model][metric] = sp
                tolerance[model][metric] = max(TOL_FLOOR, TOL_FACTOR * sp)
            seeded = [ref_value] + [
                r["records"].get(model, {}).get("summary", {}).get("metrics", {}).get(metric)
                for r in runs
                if r["kind"] == "seed"
            ]
            if all(v is not None for v in seeded):
                seed_variation[model][metric] = _seed_stats([float(v) for v in seeded if v is not None])
    return {
        "reference": {
            m: {"digest": r["digest"], "trial_key": r["summary"]["trial_key"]} for m, r in reference.items()
        },
        "reference_seed": base_seed,
        "extra_seeds": extra,
        "repeats": repeats,
        "executor": executor,
        "device": project_files(root, case)["device"],
        "calibrated_on": {k: machine_info().get(k) for k in MACHINE_KEYS},
        "runs": [
            {
                "kind": r["kind"],
                "seed": r["seed"],
                "all_ran": r["all_ran"],
                "wall_s": r["wall_s"],
                "records": {m: x["digest"] for m, x in r["records"].items()},
                "metrics": {m: x["summary"]["metrics"] for m, x in r["records"].items()},
            }
            for r in runs
        ],
        "spread": spread,
        "tolerance": tolerance,
        "seed_variation": seed_variation,
        "artifacts_identical_same_seed": identical,
        "deterministic": all(identical.values())
        and all(v == 0.0 for m in spread.values() for v in m.values() if v is not None),
        "rule": f"tolerance = max({TOL_FLOOR:g}, {TOL_FACTOR:g} x (max - min) of the reference and "
        "the same-seed runs)",
    }


# ----------------------------------------------------------------------------- comparison


def _item(name: str, original: Any, reproduction: Any) -> dict[str, Any]:
    return {
        "name": name,
        "original": original,
        "reproduction": reproduction,
        "equal": original == reproduction,
    }


def _primary(root: Path, case: str) -> tuple[str | None, str | None, str | None]:
    """(primary metric, direction, baseline model id) from the evaluation and experiment contracts."""
    from mlops_factory.contracts.contracts import EvaluationContract, ExperimentContract
    from mlops_factory.contracts.registry import load_document

    try:
        ev = load_document(root / "contracts" / "cases" / case / "evaluation.yaml", expect=EvaluationContract)
        ex = load_document(root / "contracts" / "cases" / case / "experiment.yaml", expect=ExperimentContract)
    except Exception:  # noqa: BLE001 - recorded as unavailable
        return None, None, None
    assert isinstance(ev, EvaluationContract) and isinstance(ex, ExperimentContract)
    baseline = next((m.id for m in ex.models if m.role == "baseline"), None)
    return ev.primary_metric.name, ev.primary_metric.direction, baseline


def _ranking(records: Mapping[str, Mapping[str, Any]], metric: str, direction: str) -> list[str]:
    scored = [
        (m, r["summary"]["metrics"].get(metric))
        for m, r in records.items()
        if r["summary"]["metrics"].get(metric) is not None
    ]
    sign = -1.0 if direction == "maximize" else 1.0
    return [m for m, _ in sorted(scored, key=lambda x: (sign * float(x[1]), x[0]))]


def compare(
    *,
    case: str,
    model: str,
    reference: Mapping[str, Mapping[str, Any]],
    original_files: Mapping[str, Any],
    run: Mapping[str, Any],
    calibration: Mapping[str, Any],
    machine: Mapping[str, Any],
    contracts_root: Path,
    candidate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The four parts (see the module docstring); a pure function of recorded documents."""
    repro = run["records"]
    ref = reference[model]["summary"]
    rep = repro.get(model, {}).get("summary", {})
    files = run["files"]

    # provenance
    prov = [
        _item("code_digest", ref.get("code_digest"), rep.get("code_digest")),
        _item("inputs", ref.get("inputs"), rep.get("inputs")),
        _item("seed", ref.get("seed"), rep.get("seed")),
        _item("params", ref.get("params"), rep.get("params")),
        _item("preprocess_digest", ref.get("preprocess_digest"), rep.get("preprocess_digest")),
        _item("uv_lock", original_files.get("uv_lock"), files.get("uv_lock")),
        _item("params_yaml", original_files.get("params"), files.get("params")),
        _item("device", original_files.get("device"), files.get("device")),
        _item("contracts", original_files.get("contracts"), files.get("contracts")),
    ]
    if candidate is not None:
        prov.append(_item("candidate_uv_lock", candidate.get("uv_lock"), files.get("uv_lock")))
        cc = candidate.get("contracts") or {}
        prov.append(
            _item("candidate_contracts", dict(cc), {k: (files.get("contracts") or {}).get(k) for k in cc})
        )
    ec = run.get("executed_code") or {}
    prov.append(
        {
            "name": "executed_code",
            "equal": bool(ec.get("equal")),
            "files": ec.get("files"),
            "differing": ec.get("differing", []),
        }
    )
    prov_diff = [i["name"] for i in prov if not i["equal"]]

    # execution
    started = datetime.fromisoformat(str(run["started_at"]))
    fresh_problems = []
    for m, r in repro.items():
        s = r["summary"]
        if s.get("mlflow_run_reused"):
            fresh_problems.append(f"{m}: the MLflow run was reused")
        try:
            if datetime.fromisoformat(str(s.get("started_at"))) < started:
                fresh_problems.append(f"{m}: its training record predates the reproduction")
        except ValueError:
            fresh_problems.append(f"{m}: its training record has no start time")
    missing = sorted(set(reference) - set(repro))
    keys = [
        _item(
            f"trial_key:{m}",
            reference[m]["summary"].get("trial_key"),
            repro.get(m, {}).get("summary", {}).get("trial_key"),
        )
        for m in sorted(reference)
    ]
    candidate_key = None
    if candidate is not None:
        candidate_key = _item("candidate_trial_key", candidate.get("trial_key"), rep.get("trial_key"))
        keys.append(candidate_key)
    exec_items = {
        "stages": list(run["stages"]),
        "all_ran": bool(run["all_ran"]),
        "fresh": not fresh_problems,
        "fresh_problems": fresh_problems,
        "missing_models": missing,
        "trial_keys": keys,
    }
    if not run["all_ran"] or fresh_problems or missing:
        exec_verdict = "not_executed"
    elif all(k["equal"] for k in keys):
        exec_verdict = "same"
    else:
        exec_verdict = "differs"
    exec_diff = (
        [f"stage {s['stage']} did not run" for s in run["stages"] if not s["ran"] or s.get("cached")]
        + fresh_problems
        + [f"no record of {m}" for m in missing]
        + [k["name"] for k in keys if not k["equal"]]
    )

    # metrics
    same_machine = {k: machine.get(k) for k in MACHINE_KEYS} == dict(calibration.get("calibrated_on", {}))
    same_device = calibration.get("device") == files.get("device")
    tolerance = calibration.get("tolerance", {})
    seeds = calibration.get("seed_variation", {})
    items = []
    for m in sorted(reference):
        ref_m = reference[m]["summary"]["metrics"]
        rep_m = repro.get(m, {}).get("summary", {}).get("metrics", {})
        for metric in sorted(ref_m):
            a, b = ref_m.get(metric), rep_m.get(metric)
            tol = tolerance.get(m, {}).get(metric)
            it: dict[str, Any] = {
                "model": m,
                "metric": metric,
                "original": a,
                "reproduction": b,
                "tolerance": tol,
            }
            if a is None or b is None or tol is None:
                it.update(verdict="inconclusive", why="no value or no calibrated tolerance")
            else:
                diff = abs(float(a) - float(b))
                it["abs_diff"] = diff
                pi = seeds.get(m, {}).get(metric, {}).get("prediction95")
                if diff <= float(tol):
                    it["verdict"] = "reproduced"
                elif pi is not None and pi[0] <= float(b) <= pi[1]:
                    it.update(verdict="within_seed_variation", prediction95=pi)
                else:
                    it["verdict"] = "not_reproduced"
            items.append(it)
    artifacts = {
        m: repro.get(m, {}).get("summary", {}).get("artifacts") == reference[m]["summary"].get("artifacts")
        for m in sorted(reference)
    }
    order = ["reproduced", "within_seed_variation", "inconclusive", "not_reproduced"]
    met_verdict = max((i["verdict"] for i in items), key=order.index) if items else "inconclusive"
    met_diff = [f"{i['model']}.{i['metric']}: {i['verdict']}" for i in items if i["verdict"] != "reproduced"]
    if not (same_machine and same_device) and met_verdict != "not_reproduced":
        met_verdict = "inconclusive"
        met_diff.append("the tolerance was calibrated on another machine or device")

    # conclusions
    metric, direction, baseline_id = _primary(contracts_root, case)
    concl = []
    for m in sorted(reference):
        concl.append(
            _item(
                f"statuses:{m}",
                reference[m]["summary"].get("statuses"),
                repro.get(m, {}).get("summary", {}).get("statuses"),
            )
        )
    concl_verdict = "same"
    if metric is None or direction is None:
        concl_verdict = "inconclusive"
    else:
        concl.append(
            _item(
                f"ranking_by_{metric}",
                _ranking(reference, metric, direction),
                _ranking(repro, metric, direction),
            )
        )
        base_dir = next(
            (m for m, r in reference.items() if r["summary"].get("model_id") == baseline_id), None
        )
        if base_dir is not None and base_dir != model:

            def beats(recs: Mapping[str, Mapping[str, Any]]) -> bool | None:
                a = recs.get(model, {}).get("summary", {}).get("metrics", {}).get(metric)
                b = recs.get(base_dir, {}).get("summary", {}).get("metrics", {}).get(metric)
                if a is None or b is None:
                    return None
                return bool(float(a) > float(b)) if direction == "maximize" else bool(float(a) < float(b))

            concl.append(_item(f"{model}_beats_{base_dir}", beats(reference), beats(repro)))
    if concl_verdict == "same" and not all(i["equal"] for i in concl):
        concl_verdict = "changed"
    concl_diff = [i["name"] for i in concl if not i["equal"]]

    parts = {
        "provenance": {
            "verdict": "same" if not prov_diff else "differs",
            "items": prov,
            "differences": prov_diff,
        },
        "execution": {"verdict": exec_verdict, **exec_items, "differences": exec_diff},
        "metrics": {
            "verdict": met_verdict,
            "items": items,
            "artifacts_identical": artifacts,
            "calibrated_on_same_machine": same_machine,
            "calibrated_on_same_device": same_device,
            "differences": met_diff,
        },
        "conclusions": {
            "verdict": concl_verdict,
            "primary_metric": metric,
            "direction": direction,
            "items": concl,
            "differences": concl_diff,
        },
    }
    if prov_diff or exec_verdict != "same":
        summary = "not_a_reproduction"
    elif met_verdict in ("reproduced", "within_seed_variation") and concl_verdict == "same":
        summary = "reproduced"
    elif met_verdict == "not_reproduced" or concl_verdict == "changed":
        summary = "not_reproduced"
    else:
        summary = "inconclusive"
    return {"parts": parts, "summary": summary}


def reproduce(
    root: Path,
    case: str,
    model: str,
    *,
    calibration: tuple[str, Mapping[str, Any]],
    work_dir: Path,
    executor: str = "temporal",
    candidate: str | None = None,
    keep: bool = False,
) -> dict[str, Any]:
    """Retrain in a fresh copy and compare (results of a `reproduction` report)."""
    from mlops_factory.bench.machine import machine_info

    cal_digest, cal_report = calibration
    if cal_report.get("kind") != "calibration" or cal_report.get("case") != case:
        raise ReproductionRefused(f"{cal_digest} is not a calibration of {case}")
    cal = cal_report["results"]
    reference = training_records(root, case)
    if model not in reference:
        raise ReproductionRefused(f"{case} has no training record of model {model!r} to reproduce")
    for m, r in reference.items():
        if cal["reference"].get(m, {}).get("digest") != r["digest"]:
            raise ReproductionRefused(
                f"the calibration {cal_digest} was made for another training record of {m}; calibrate again"
            )
    started = _now()
    if datetime.fromisoformat(str(cal_report["created_at"])) >= started:
        raise ReproductionRefused("the calibration must be made before the reproduction")
    cand_doc: dict[str, Any] | None = None
    if candidate is not None:
        from mlops_factory.lineage.freeze import load_candidate

        man = load_candidate(FactoryPaths(root), candidate)
        if man.case != case:
            raise ReproductionRefused(f"{candidate} is a {man.case} candidate")
        cand_doc = {
            "digest": candidate,
            "uv_lock": man.uv_lock,
            "contracts": dict(man.contracts),
            "trial_key": man.run.trial_key,
        }
    original_files = project_files(root, case)
    copy = project_copy(root, work_dir / "reproduction", case)
    try:
        run = run_pipeline(copy, case, executor=executor)
    finally:
        if not keep:
            _remove(copy)
    cal_records = {d for r in cal.get("runs", []) for d in r.get("records", {}).values()}
    for m, r in run["records"].items():
        if r["digest"] == reference.get(m, {}).get("digest"):
            raise ReproductionRefused(f"the reproduction's record of {m} is the reference record itself")
        if r["digest"] in cal_records:
            raise ReproductionRefused(f"the reproduction's record of {m} is a calibration run's record")
    machine = machine_info()
    out = compare(
        case=case,
        model=model,
        reference=reference,
        original_files=original_files,
        run=run,
        calibration=cal,
        machine=machine,
        contracts_root=root,
        candidate=cand_doc,
    )
    return {
        "model": model,
        "candidate": cand_doc,
        "calibration": {"digest": cal_digest, "tolerance": cal["tolerance"], "rule": cal["rule"]},
        "reference": {m: {"digest": r["digest"], "summary": r["summary"]} for m, r in reference.items()},
        "run": {
            "executor": run["executor"],
            "started_at": run["started_at"],
            "ended_at": run["ended_at"],
            "wall_s": run["wall_s"],
            "stages": run["stages"],
            "records": {
                m: {"digest": r["digest"], "summary": r["summary"]} for m, r in run["records"].items()
            },
            "copy_kept": str(copy) if keep else None,
        },
        **out,
    }
