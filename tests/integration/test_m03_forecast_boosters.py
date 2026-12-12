"""M03-S2 and M03-S3: forecast XGBoost / LightGBM, dev evaluation, candidate.v2, online == batch, dev only.

One fixture project (synthetic Bike Sharing look-alike: structure checks, never performance evidence) goes
through the whole dev flow in a FRESH interpreter, `FLOW` below: the real `train` and `predict_dev` stage entry
points (`pipelines.stage.main`), the dev report, freezing the two boosters as candidate.v2 (with a provenance
object recomputed from the pipeline spec: the Temporal run below produces the real one),
`verify_candidate_any`, `load_predictor`, the online `Predictor`, the batch runner, and a real serving worker
over HTTP. A booster used in a process that imported torch crashes it (M01), and a pytest-xdist worker may have
imported torch, so the pytest process itself never fits, loads or serves a booster; it reads what the child
reports and re-checks it against independent sources (importlib.metadata, scikit-learn, the split files and the
saved model files).

S3 (dev only): `FLOW` makes the fixture acceptance rows (`.factory/operator/acceptance`) unreadable (mode 000)
right after the stages that precede training (`validate`, `split`, `features`) and before `train`; the M03
steps then run to the end. A second run removes the directory instead. An audit hook records every Python-level
open/listdir of an acceptance path and the phase it happened in; the unreadable directory catches the native
reads (pyarrow) the hook cannot see. Frozen candidates are unevaluated: nothing in the lineage store or graph
evaluates, permits, releases or predicts with them.

`TEMPORAL_FLOW` runs the real pipeline workflow (Temporal) on the same kind of project and freezes the boosters
with `lineage.freeze.pipeline_provenance(root, "forecast_demo")`: the workflow id and stage cache keys of the run.
"""

# ruff: noqa: E501  (the child-process scripts below are code in strings)
from __future__ import annotations

import fcntl
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error

from mlops_factory.canonical import digest_file
from mlops_factory.cases.forecast_demo import STAGE_MODELS
from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.contracts.manifests import CandidateManifestV2
from mlops_factory.contracts.registry import parse_candidate
from mlops_factory.paths import FactoryPaths
from mlops_factory.tabular.io import read_verified

ROOT = Path(__file__).resolve().parents[2]
BOOSTERS = ("xgboost", "lightgbm")
ALL = ("baseline", "hgb", *BOOSTERS)
SYNTHETIC_WORKFLOW = (
    "synthetic-m03-test"  # the Temporal run below records real ids; this one is clearly a test value
)
FORMAT = {"xgboost": "ubjson", "lightgbm": "lightgbm_text"}
LOADER = {"xgboost": "xgboost_ubj", "lightgbm": "lightgbm_text"}
SUFFIX = {"xgboost": ".ubj", "lightgbm": ".txt"}
HOUR = pd.Timedelta(hours=1)
FALLBACK_ORIGINS = ("2012-05-01T00", "2012-05-14T02", "2012-05-07T05")  # row ids whose lags are missing

PROV = r"""
def real_provenance(root, workflow_id="synthetic-m03-test"):
    # the provenance the workflow would record: the pipeline's own code digest and stage cache keys, computed
    # with the pipeline spec functions over the project (the workflow id is a clearly synthetic test value)
    from mlops_factory.contracts.manifests import PipelineProvenance
    from mlops_factory.contracts.pipeline_spec import digest_path, pipeline_code_digest, stage_cache_key_from_files
    from mlops_factory.orchestration.spec import load_params_doc, load_spec, normalise_params

    spec = load_spec(root, "forecast_demo")
    doc = load_params_doc(root, "forecast_demo")
    paths = sorted({p for st in spec.stages for p in spec.code_paths(st.name)})
    return PipelineProvenance(
        engine="temporal",
        workflow_id=workflow_id,
        stage_cache_keys={s: stage_cache_key_from_files(spec, s, root, normalise_params(spec, s, doc)) for s in ("train", "predict_dev")},
        code_digest=pipeline_code_digest(spec, {p: digest_path(root, p) for p in paths}),
    )
"""

FLOW = (
    PROV
    + r"""
import json, os, shutil, socket, subprocess, sys, time
from pathlib import Path

base, variant, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from mlops_factory.testing import forecast_demo as tf
from mlops_factory.pipelines import stage
from mlops_factory.pipelines.runner import case_params, render
from mlops_factory.paths import FactoryPaths

out = {"variant": variant, "mode": mode, "models": {}}
root = tf.make_project(base)  # data and the D02 split, acceptance rows included
render(root, "forecast_demo", case_params("forecast_demo"))  # the shipped params: both booster sections
paths = FactoryPaths(root)
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
work, params = tf.work(root), tf.params(root)
work.mkdir(parents=True, exist_ok=True)

phase = ["prepare"]
reads = []


def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args:
        try:
            text = os.fsdecode(args[0]) if isinstance(args[0], (str, bytes, os.PathLike)) else ""
        except Exception:
            text = ""
        if "acceptance" in text.lower():
            reads.append([phase[0], event, text.replace(str(root), "<root>")])


sys.addaudithook(hook)
for name in ("validate", "split", "features"):  # the stages before training (pre-existing, generic)
    phase[0] = name
    getattr(stage, f"stage_{name}")(root, "forecast_demo", work, params)

# only the acceptance rows: the serving record store keeps its digest key elsewhere under `.factory/operator`
operator = paths.operator / "acceptance"
out["operator_existed"] = operator.is_dir()
out["operator_files"] = sorted(str(p.relative_to(operator)) for p in operator.rglob("*") if p.is_file())
if variant == "unreadable":
    operator.chmod(0)
else:
    shutil.rmtree(operator)
out["operator_readable"] = os.access(operator, os.R_OK) if operator.exists() else False

try:
    phase[0] = "train"
    out["train_rc"] = stage.main(["train", "--case", "forecast_demo"])
    phase[0] = "predict_dev"
    out["predict_rc"] = stage.main(["predict_dev", "--case", "forecast_demo"])
    from mlops_factory.tabular.process import TORCH_LOADED_BEFORE_BOOSTERS

    out["stage_process"] = {
        "torch_imported": "torch" in sys.modules,
        "boosters_imported": all(m in sys.modules for m in ("xgboost", "lightgbm")),
        "torch_before_boosters": TORCH_LOADED_BEFORE_BOOSTERS,
    }
    for d in ("baseline", "hgb", "xgboost", "lightgbm"):
        mdir = work / "model" / d
        out["models"][d] = {
            "train": json.loads((mdir / "train.json").read_text()),
            "report": json.loads((mdir / "dev_report.json").read_text()),
        }

    # the native booster files read back by the libraries themselves: the configuration that was applied
    import xgboost, lightgbm

    def depth(node):
        return 1 + max((depth(c) for c in node.get("children", [])), default=0)

    xb = xgboost.Booster()
    xb.load_model(str(work / "model" / "xgboost" / "model.ubj"))
    lb = lightgbm.Booster(model_file=str(work / "model" / "lightgbm" / "model.txt"))
    out["native"] = {
        "xgboost": {
            "objective": json.loads(xb.save_config())["learner"]["objective"]["name"],
            "rounds": xb.num_boosted_rounds(),
            "n_features": xb.num_features(),
            "max_depth_seen": max(depth(json.loads(t)) - 1 for t in xb.get_dump(dump_format="json")),
        },
        "lightgbm": {
            "objective": lb.dump_model()["objective"],
            "n_features": lb.num_feature(),
            "rounds": lb.num_trees(),
            "max_leaves_seen": max(t["num_leaves"] for t in lb.dump_model()["tree_info"]),
        },
    }

    from mlops_factory.cases.forecast_demo.candidate import freeze_candidate
    from mlops_factory.interfaces.predictor import InvalidInput
    from mlops_factory.lineage.freeze import verify_candidate, verify_candidate_any
    from mlops_factory.serving.loader import load_predictor
    from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL

    store = tf.local_store(root)
    out["mlflow"] = {}
    for d in out["models"]:
        found = store.find_runs(TAG_TRIAL, out["models"][d]["train"]["trial_key"])
        out["mlflow"][d] = [
            {"run_id": r.run_id, "status": r.status, "params": dict(r.params), "metrics": dict(r.metrics), "tags": dict(r.tags)}
            for r in found
        ]
    prov = real_provenance(root)
    out["provenance"] = prov.model_dump(mode="json")
    ids, records = tf.dev_requests(root)
    out["request_count"] = len(ids)
    pick = [i for i, r in enumerate(ids) if r in ("2012-05-01T00", "2012-05-14T02", "2012-05-07T05")] + list(range(100, 112))
    sub_ids, sub_records = [ids[i] for i in pick], [records[i] for i in pick]
    for m in ("xgboost", "lightgbm"):
        phase[0] = "freeze"
        fc = freeze_candidate(root, m, store, request_id="req-m03", budget_reservation_id="res-m03", pipeline=prov)
        check = verify_candidate_any(paths, fc.digest, data=True)
        info = out["models"][m]
        info["frozen"] = {
            "digest": fc.digest,
            "created": fc.created,
            "verify_ok": check.ok,
            "problems": list(check.problems),
            "lineage_events": fc.lineage_events,
        }
        phase[0] = "load"
        loaded = load_predictor(paths, fc.digest)
        predictor = loaded.predictor
        online = []
        for i in range(0, len(records), 200):
            online += predictor.predict(records[i : i + 200])
        dev = pd.read_parquet(work / "predictions" / m / "dev.parquet").set_index("row_id")
        sub_online = predictor.predict(sub_records)
        single = [predictor.predict([r])[0] for r in sub_records]
        info["online"] = {
            "n": len(online),
            "equals_dev_prediction": [o["prediction"] for o in online] == dev.loc[ids, "prediction"].tolist(),
            "equals_dev_fallback": [o["fallback"] for o in online] == dev.loc[ids, "fallback"].tolist(),
            "target_time_is_origin": [o["target_time"] for o in online] == [r["origin"] for r in records],
            "all_requests_horizon_1": all(r["horizon_hours"] == 1 for r in records),
            "keys": sorted(online[0]),
            "distinct": len({o["prediction"] for o in online}),
            "fallback_rows": sum(o["fallback"] for o in online),
            "min_prediction": min(o["prediction"] for o in online),
            "types": sorted({type(o["prediction"]).__name__ for o in online} | {type(o["fallback"]).__name__ for o in online}),
            "sub_equals_full": sub_online == [online[i] for i in pick],
            "single_equals_batch": single == sub_online,
            "warmed": loaded.warmed,
            "model_version": predictor.info.model_version,
        }
        # the request contract is the shared one: the horizon and the history window are validated before inference
        errs = {}
        for label, rec in {
            "horizon_2": {**records[0], "horizon_hours": 2},
            "history_at_origin": {**records[5], "history": [*records[5]["history"][1:], {**records[5]["history"][-1], "ts": records[5]["origin"]}]},
            "extra_field": {**records[0], "cnt": 100.0},
        }.items():
            try:
                predictor.predict([rec])
                errs[label] = "accepted"
            except InvalidInput as exc:
                errs[label] = sorted({e["field"] for e in exc.errors})
        info["rejected"] = errs
        if mode != "full":
            continue
        phase[0] = "batch"
        from mlops_factory.batch.run import run_batch
        from mlops_factory.cases.forecast_demo import builder
        from mlops_factory.interfaces.batch import BatchRequest

        inp = base / f"input-{m}.parquet"
        pq.write_table(builder.batch_table(sub_records, sub_ids), inp)
        res = run_batch(paths, BatchRequest(case="forecast_demo", candidate=fc.digest, input_path=inp, chunk_rows=4))
        man_json = json.loads(res.output_manifest.read_text())
        rows = pq.read_table(res.output_manifest.parent / man_json["output_file"]).to_pylist()
        info["batch"] = {
            "state": res.state,
            "rows": res.rows,
            "failed_rows": res.failed_rows,
            "ids_in_order": [r.pop("row_id") for r in rows] == sub_ids,
            "equals_online": rows == sub_online,
            "manifest_candidate": man_json["candidate"],
            "manifest_model_id": man_json["model_id"],
            "chunks": -(-len(sub_ids) // 4),
        }
        phase[0] = "serve"
        import httpx

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        log = open(base / f"worker-{m}.log", "wb")
        proc = subprocess.Popen(
            [sys.executable, "-m", "mlops_factory.serving.worker", "--candidate", fc.digest, "--port", str(port)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ),
        )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=60) as c:
                ready = None
                for _ in range(600):
                    if proc.poll() is not None:
                        raise SystemExit("worker exited: " + (base / f"worker-{m}.log").read_text()[-1500:])
                    try:
                        r = c.get("/readyz")
                        if r.status_code == 200:
                            ready = r.json()
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.2)
                assert ready is not None, "worker never became ready"
                r = c.post("/v1/predict", json={"records": sub_records}, headers={"Idempotency-Key": f"m03-{m}"})
                info["http"] = {
                    "status": r.status_code,
                    "equals_online": r.status_code == 200 and r.json()["predictions"] == sub_online,
                    "ready_candidate": ready["candidate"],
                    "ready_model_id": ready["model_id"],
                    "horizon_2_status": c.post("/v1/predict", json={"records": [{**sub_records[0], "horizon_hours": 2}]}).status_code,
                }
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()

    if mode == "full":  # the M5 model is still frozen as candidate.v1, in the same project
        phase[0] = "freeze"
        fc1 = freeze_candidate(root, "hgb", store, request_id="req-m03", budget_reservation_id="res-m03")
        out["v1"] = {
            "digest": fc1.digest,
            "schema_version": fc1.manifest.schema_version,
            "has_backend": hasattr(fc1.manifest, "inference_backend"),
            "has_pipeline": hasattr(fc1.manifest, "pipeline"),
            "packages": sorted(fc1.manifest.environment.packages),
            "verify_ok": verify_candidate(paths, fc1.digest, data=True).ok,
        }

    from mlops_factory.lineage.docs import DocStore
    from mlops_factory.lineage.graph import build_graph

    g = build_graph(paths)
    out["graph"] = {
        m: {
            "kind": g.nodes[out["models"][m]["frozen"]["digest"]].kind,
            "label": g.nodes[out["models"][m]["frozen"]["digest"]].label,
            "children": sorted(c.kind for c in g.children(out["models"][m]["frozen"]["digest"])),
            "parents": sorted(p.kind for p in g.parents(out["models"][m]["frozen"]["digest"])),
        }
        for m in ("xgboost", "lightgbm")
    }
    out["doc_types"] = sorted({type(d).__name__ for _, d in DocStore.for_paths(paths).iter()})
    out["factory_entries"] = sorted(os.listdir(paths.factory))
    out["registered_models"] = sorted({mv.name for mv in store.client.search_model_versions("")})
finally:
    if variant == "unreadable":
        operator.chmod(0o700)
    out["acceptance_reads"] = reads
    print("RESULT " + json.dumps(out, sort_keys=True, default=str))
"""
)

# The same project trained WITHOUT the booster sections (the M5 params): the M5 models must be unaffected.
CORE_FLOW = r"""
import json, os, sys
from pathlib import Path

base = Path(sys.argv[1])
from mlops_factory.testing import forecast_demo as tf
from mlops_factory.pipelines import stage
from mlops_factory.pipelines.runner import case_params, render

root = tf.make_project(base)
p = case_params("forecast_demo")
for name in ("xgboost", "lightgbm"):
    p["train"].pop(name)
render(root, "forecast_demo", p)
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
work, params = tf.work(root), tf.params(root)
work.mkdir(parents=True, exist_ok=True)
for name in ("validate", "split", "features"):
    getattr(stage, f"stage_{name}")(root, "forecast_demo", work, params)
out = {"train_rc": stage.main(["train", "--case", "forecast_demo"]), "predict_rc": stage.main(["predict_dev", "--case", "forecast_demo"])}
out["boosters_imported"] = [m for m in ("xgboost", "lightgbm", "mlops_factory.tabular") if m in sys.modules]
out["model_dirs"] = sorted(x.name for x in (work / "model").iterdir() if x.is_dir())
out["prediction_dirs"] = sorted(x.name for x in (work / "predictions").iterdir() if x.is_dir())
out["models"] = {d: json.loads((work / "model" / d / "train.json").read_text()) for d in ("baseline", "hgb")}
out["files"] = {d: sorted(x.name for x in (work / "model" / d).iterdir()) for d in ("baseline", "hgb")}
print("RESULT " + json.dumps(out, sort_keys=True, default=str))
"""

TEMPORAL_FLOW = r"""
import json, os, sys
from pathlib import Path

base = Path(sys.argv[1])
os.environ.update({"FACTORY_NO_NETWORK": "1"})
os.environ.pop("FACTORY_PROFILE", None)
from mlops_factory.testing import forecast_demo as tf
from mlops_factory.pipelines import runner
from mlops_factory.pipelines.runner import case_params, render
from mlops_factory.paths import FactoryPaths
from mlops_factory.cases.forecast_demo.candidate import freeze_candidate
from mlops_factory.lineage import freeze as fr
from mlops_factory.lineage.freeze import FreezeRefused, verify_candidate, verify_candidate_any
from mlops_factory.orchestration.ledger import open_readonly, workflow_events

out = {}
root = tf.make_project(base)
render(root, "forecast_demo", case_params("forecast_demo"))
paths = FactoryPaths(root)
rec = runner.run(root, "forecast_demo")
out["run"] = {k: rec[k] for k in ("exit_code", "state", "ran", "workflow_id", "stage_cache_keys")}
out["run"]["stderr_tail"] = rec["stderr_tail"]
assert rec["exit_code"] == 0, rec["stderr_tail"]
out["train_dirs"] = sorted(x.name for x in (paths.work / "forecast_demo" / "model").iterdir() if x.is_dir())

prov = fr.pipeline_provenance(root, "forecast_demo")
out["prov"] = prov.model_dump(mode="json")
store = tf.local_store(root)
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
from mlops_factory.serving.loader import load_predictor
import pandas as pd

ids, records = tf.dev_requests(root, 40)
out["v2"] = {}
for m in ("xgboost", "lightgbm"):
    fc = freeze_candidate(root, m, store, request_id="req-m03t", budget_reservation_id="res-m03t", pipeline=prov)
    check = verify_candidate_any(paths, fc.digest, data=True)
    pred = load_predictor(paths, fc.digest).predictor.predict(records)
    dev = pd.read_parquet(paths.work / "forecast_demo" / "predictions" / m / "dev.parquet").set_index("row_id")
    out["v2"][m] = {
        "digest": fc.digest,
        "schema_version": fc.manifest.schema_version,
        "pipeline": fc.manifest.pipeline.model_dump(mode="json"),
        "verify_ok": check.ok,
        "problems": list(check.problems),
        "v1_reader_refuses": bool(verify_candidate(paths, fc.digest).problems),
        "predictions_equal_dev": [p["prediction"] for p in pred] == dev.loc[ids, "prediction"].tolist(),
        "n": len(pred),
    }
with open_readonly(paths.control_db) as led:
    evs = [e for e in workflow_events(led) if e["entity_id"] == rec["workflow_id"]]
out["events"] = [
    {"kind": e["kind"], "stage": e["detail"].get("stage"), "cache_key": e["detail"].get("cache_key")} for e in evs
]

# a project that moved on since the run cannot be frozen with a provenance (the record no longer matches)
lock = root / "uv.lock"
lock.write_text(lock.read_text() + "\n# moved on\n")
try:
    fr.pipeline_provenance(root, "forecast_demo")
    out["moved_on"] = "no refusal"
except FreezeRefused as exc:
    out["moved_on"] = exc.reason
try:
    freeze_candidate(root, "xgboost", store, request_id="req-m03t", budget_reservation_id="res-m03t", pipeline=prov)
    out["moved_on_freeze"] = "no refusal"
except FreezeRefused as exc:
    out["moved_on_freeze"] = exc.reason
print("RESULT " + json.dumps(out, sort_keys=True, default=str))
"""


def _env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {**os.environ, "FACTORY_NO_NETWORK": "1", "OMP_NUM_THREADS": "1"}
    env.pop("FACTORY_PROFILE", None)
    env.pop("FACTORY_PROJECT_ROOT", None)
    return {**env, **(extra or {})}


def _run(code: str, *args: str, timeout: int = 900, env: dict[str, str] | None = None) -> Any:
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_env(env),
        check=False,
    )


def _result(proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    assert proc.returncode == 0, f"rc={proc.returncode}\n{proc.stderr[-3000:]}\n{proc.stdout[-1000:]}"
    line = next(x for x in reversed(proc.stdout.splitlines()) if x.startswith("RESULT "))
    return json.loads(line.removeprefix("RESULT "))  # type: ignore[no-any-return]


def _rmtree(path: Path) -> None:
    for p, dirs, _files in os.walk(path):  # frozen bundles are read-only; the acceptance dir may be mode 000
        for d in dirs:
            os.chmod(Path(p) / d, 0o700)
    shutil.rmtree(path)


def _flow(base: Path, variant: str, mode: str) -> dict[str, Any]:
    base.mkdir(parents=True, exist_ok=True)
    if (base / "proj").exists():  # a partial earlier attempt
        _rmtree(base / "proj")
    proc = subprocess.run(
        [sys.executable, "-I", "-c", FLOW, str(base), variant, mode],
        capture_output=True,
        text=True,
        timeout=1500,
        env=_env(),
        check=False,
    )
    try:
        result = _result(proc)
    finally:  # an interrupted flow must not leave an unreadable directory behind
        op = base / "proj" / ".factory" / "operator" / "acceptance"
        if op.exists():
            op.chmod(0o700)
    result["root"] = str(base / "proj")
    return result


@dataclass
class Flow:
    doc: dict[str, Any]

    @property
    def root(self) -> Path:
        return Path(self.doc["root"])

    @property
    def paths(self) -> FactoryPaths:
        return FactoryPaths(self.root)

    @property
    def work(self) -> Path:
        return self.paths.work / "forecast_demo"

    def digest(self, model: str) -> str:
        return str(self.doc["models"][model]["frozen"]["digest"])

    def train(self, model: str) -> dict[str, Any]:
        return dict(self.doc["models"][model]["train"])

    def report(self, model: str) -> dict[str, Any]:
        return dict(self.doc["models"][model]["report"])

    def dev_predictions(self, model: str) -> pd.DataFrame:
        return pd.read_parquet(self.work / "predictions" / model / "dev.parquet")

    def split(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.paths.data / "splits" / "forecast_demo" / f"{name}.parquet")


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> Flow:
    """The full flow once per session (unreadable acceptance rows); xdist workers share it, read-only."""
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if not run_id:
        return Flow(_flow(tmp_path_factory.mktemp("m03"), "unreadable", "full"))
    shared = tmp_path_factory.getbasetemp().parent / f"m03-flow-{run_id}"
    shared.mkdir(exist_ok=True)
    with (shared / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = shared / "flow.json"
        if not marker.is_file():
            marker.write_text(json.dumps(_flow(shared / "build", "unreadable", "full")))
        return Flow(json.loads(marker.read_text()))


@pytest.fixture
def project_copy(flow: Flow, tmp_path: Path) -> Iterator[Path]:
    dest = tmp_path / "proj"
    shutil.copytree(flow.root, dest, symlinks=True)
    yield dest
    for p, dirs, _files in os.walk(dest):  # frozen bundles are read-only
        for d in dirs:
            os.chmod(Path(p) / d, 0o700)


# ----------------------------------------------------------------------------- S2: train and dev evaluation


def _observed(series: pd.DataFrame) -> dict[pd.Timestamp, float]:
    obs = series[~series["target_missing"]]
    return {pd.Timestamp(t): float(c) for t, c in zip(obs["ts"], obs["cnt"], strict=True)}


def test_the_train_stage_trains_the_boosters_torch_free_on_the_same_rows_as_the_comparison(
    flow: Flow,
) -> None:
    d = flow.doc
    assert d["train_rc"] == 0 and d["predict_rc"] == 0  # the real stage entry points
    sp = d["stage_process"]
    assert sp["torch_imported"] is False  # the stage process never imported torch
    assert sp["boosters_imported"] is True and sp["torch_before_boosters"] is False
    assert set(d["models"]) == set(STAGE_MODELS) == set(ALL)
    base, hgb = flow.train("baseline"), flow.train("hgb")
    train, dev = flow.split("train"), flow.split("dev")
    cnt = _observed(pd.concat([train, dev]))
    observed = train[~train["target_missing"]]
    with_lags = sum(all(t - lag * HOUR in cnt for lag in ft.REQUIRED_LAGS) for t in observed["ts"])
    assert 0 < with_lags < len(observed)  # the fixture has train hours with missing lags
    for m in BOOSTERS:
        doc = flow.train(m)
        assert doc["model_id"] == STAGE_MODELS[m] == m
        assert doc["loader"] == LOADER[m] and doc["experiment"] == "forecast_demo"
        # the booster is fitted on exactly the hours the comparison model is: observed target, required lags observed
        assert doc["fit"]["rows"] == hgb["fit"]["rows"] == with_lags
        for key in (
            "rows_digest",
            "excluded_missing_required_lags",
            "profile_rows",
            "feature_names",
            "train_grid_hours",
        ):
            assert doc["fit"][key] == hgb["fit"][key], (m, key)
        assert doc["fit"]["feature_names"] == list(ft.FEATURE_NAMES)
        assert doc["fit"]["n_features"] == len(ft.FEATURE_NAMES)
        # the same time-axis check, preprocessing, fallback rule, inputs, contracts and seed
        assert doc["time_axis"] == hgb["time_axis"] == base["time_axis"]
        assert doc["preprocess_digest"] == hgb["preprocess_digest"] == ft.spec_digest()
        assert doc["inputs"] == hgb["inputs"] and doc["contracts"] == hgb["contracts"]
        assert (
            doc["fallback_rule"] == hgb["fallback_rule"]
            and doc["required_lags_hours"] == hgb["required_lags_hours"]
        )
        assert doc["coverage"] == hgb["coverage"] and doc["seed"] == 0
        # booster facts: the library version is the installed one (independent source)
        assert doc["fit"]["library"] == m and doc["fit"]["library_version"] == importlib.metadata.version(m)
        assert doc["fit"]["n_iter"] == doc["params"]["n_estimators"] == 300
        # the model file is the native format, written by the stage (not pickle); the fallback is the shared rule
        name = f"model{SUFFIX[m]}"
        raw = (flow.work / "model" / m / name).read_bytes()
        assert not raw.startswith(b"\x80") and read_verified(flow.work / "model" / m / name).library == m
        assert doc["artifacts"][name].startswith("sha256:")
        assert set(doc["artifacts"]) == {name, "fallback.json", "preprocess.json"}
        assert doc["artifacts"]["fallback.json"] == hgb["artifacts"]["fallback.json"]  # one fallback profile
        assert not list((flow.work / "model" / m).glob("*.skops")) and not list(
            (flow.work / "model" / m).glob("*.pkl")
        )


def test_the_native_files_hold_the_applied_regression_configuration(flow: Flow) -> None:
    nat = flow.doc["native"]
    p = flow.train("xgboost")["params"]
    assert nat["xgboost"]["objective"] == "reg:squarederror" and nat["lightgbm"]["objective"] == "regression"
    assert nat["xgboost"]["rounds"] == p["n_estimators"] == nat["lightgbm"]["rounds"] == 300
    assert nat["xgboost"]["n_features"] == nat["lightgbm"]["n_features"] == len(ft.FEATURE_NAMES)
    # the trees respect the configured size (the file holds the trees; XGBoost does not store `max_depth`)
    assert 1 < nat["xgboost"]["max_depth_seen"] <= p["max_depth"] == 6
    assert 2 < nat["lightgbm"]["max_leaves_seen"] <= flow.train("lightgbm")["params"]["num_leaves"] == 31
    # LightGBM's text file lists the parameters it was trained with
    text = (flow.work / "model" / "lightgbm" / "model.txt").read_text()
    lp = flow.train("lightgbm")["params"]
    applied = dict(re.findall(r"^\[([a-z_0-9]+): ([^\]]*)\]$", text, flags=re.M))
    assert applied["objective"] == "regression" and applied["num_threads"] == "1"
    assert int(applied["num_leaves"]) == lp["num_leaves"] == 31
    assert int(applied["min_data_in_leaf"]) == lp["min_data_in_leaf"] == 20
    assert float(applied["learning_rate"]) == pytest.approx(lp["learning_rate"])
    assert applied["deterministic"] == "1" and applied["seed"] == "0"
    # MLflow got the same configuration as `hp.*` (one FINISHED run per trial key)
    for m in BOOSTERS:
        runs = flow.doc["mlflow"][m]
        assert len(runs) == 1 and runs[0]["status"] == "FINISHED"
        hp = {k.removeprefix("hp."): v for k, v in runs[0]["params"].items() if k.startswith("hp.")}
        assert hp == {k: str(v) for k, v in flow.train(m)["params"].items()}
        assert runs[0]["params"]["family"] == flow.train(m)["family"] and runs[0]["params"]["model_id"] == m


def test_dev_metrics_come_from_the_existing_evaluator_and_the_baseline_and_comparison_are_unchanged(
    flow: Flow,
) -> None:
    train, dev = flow.split("train"), flow.split("dev")
    series = pd.concat([train, dev], ignore_index=True)
    cnt = _observed(series)
    evaluable = dev[~dev["target_missing"]]
    y = evaluable["cnt"].to_numpy(dtype=float)
    base_pred = flow.dev_predictions("baseline")
    # the baseline is "previous week, same hour": where that hour was observed, exactly its count
    lag168 = np.array([cnt.get(t - 168 * HOUR, np.nan) for t in evaluable["ts"]])
    seen = ~np.isnan(lag168)
    assert seen.sum() > 100
    np.testing.assert_array_equal(base_pred["prediction"].to_numpy()[seen], lag168[seen])
    base_mae = flow.train("baseline")["dev_metrics"]["mae"]["value"]
    assert base_mae == pytest.approx(mean_absolute_error(y, base_pred["prediction"].to_numpy()))
    for m in ("hgb", *BOOSTERS):
        pred = flow.dev_predictions(m)
        assert pred["row_id"].tolist() == evaluable["row_id"].tolist() == base_pred["row_id"].tolist()
        assert list(pred.columns) == ["row_id", "prediction", "fallback"]
        s = pred["prediction"].to_numpy(dtype=float)
        assert (s >= 0).all() and np.unique(s).size > 50  # counts, not a constant
        doc, rep = flow.train(m), flow.report(m)
        mae = doc["dev_metrics"]["mae"]
        # MAE of the saved dev predictions against the dev targets, from scikit-learn (an independent source)
        assert mae["status"] == "ok" and mae["value"] == pytest.approx(mean_absolute_error(y, s), abs=1e-9)
        assert doc["dev_metrics"]["rmse"]["value"] == pytest.approx(
            float(np.sqrt(np.mean((y - s) ** 2))), abs=1e-9
        )
        assert rep["metrics"]["mae"]["ci_low"] <= mae["value"] <= rep["metrics"]["mae"]["ci_high"]
        # the rolling-origin report: dev hours with an observed target only, day blocks, fallback rule recorded
        assert rep["coverage"]["evaluable_hours"] == len(evaluable) == len(s)
        assert rep["coverage"]["missing_target_hours"] == int(dev["target_missing"].sum()) > 0
        assert rep["metrics"]["mae"]["block"] == "day"
        # fallback rows (missing required lags) carry the baseline's own prediction: the same fixed rule
        fb = pred["fallback"].to_numpy(dtype=bool)
        assert fb.any() and not fb.all()
        assert rep["fallback"]["rows"] == int(fb.sum())
        np.testing.assert_array_equal(s[fb], base_pred["prediction"].to_numpy()[fb])
        # comparison against the unchanged baseline, paired on the same rows
        comp = rep["comparison"]
        assert comp["baseline"] == "seasonal-naive"
        assert comp["baseline_value"]["value"] == pytest.approx(base_mae)
        assert comp["delta"]["value"] == pytest.approx(base_mae - mae["value"])  # positive = candidate better
        assert doc["dev_report"]["digest"] == digest_file(flow.work / "model" / m / "dev_report.json")
        assert (
            doc["contracts"] == flow.train("baseline")["contracts"]
        )  # one evaluation contract for every model
    assert "comparison" not in flow.report("baseline")
    # the boosters are different models from the comparison and from each other
    values = {m: flow.dev_predictions(m)["prediction"].to_numpy() for m in ("hgb", *BOOSTERS)}
    assert not np.array_equal(values["xgboost"], values["lightgbm"])
    assert not np.array_equal(values["xgboost"], values["hgb"])
    # MLflow carries the same dev metrics and the baseline tag
    for m in ("baseline", "hgb", *BOOSTERS):
        r = flow.doc["mlflow"][m][0]
        assert r["metrics"]["dev.mae"] == pytest.approx(flow.train(m)["dev_metrics"]["mae"]["value"])
        assert r["tags"]["dev.mae.status"] == "ok"
        assert ("dev.delta_mae" in r["metrics"]) == (m != "baseline")


def test_adding_the_boosters_changes_nothing_in_the_m5_models(tmp_path: Path, flow: Flow) -> None:
    """The same project trained without the booster sections gives the same baseline and HistGradientBoosting
    (same trial keys, files and dev predictions) and imports no booster library at all."""
    out = _result(_run(CORE_FLOW, str(tmp_path / "core")))
    assert out["train_rc"] == 0 and out["predict_rc"] == 0
    assert out["boosters_imported"] == []  # no xgboost, lightgbm or tabular module in a booster-free run
    assert out["model_dirs"] == out["prediction_dirs"] == ["baseline", "hgb"]
    assert out["files"]["hgb"] == [
        "dev_report.json",
        "fallback.json",
        "model.skops",
        "preprocess.json",
        "train.json",
    ]
    for m in ("baseline", "hgb"):
        core, full = out["models"][m], flow.train(m)
        for key in (
            "trial_key",
            "artifacts",
            "dev_predictions_digest",
            "dev_metrics",
            "dev_report",
            "fit",
            "params",
            "code_digest",
            "contracts",
        ):
            assert core[key] == full[key], (m, key)


# ----------------------------------------------------------------------------- S2: candidate.v2


def test_the_frozen_booster_candidates_record_the_backend_and_its_version(flow: Flow) -> None:
    for m in BOOSTERS:
        frozen = flow.doc["models"][m]["frozen"]
        assert frozen["verify_ok"] is True and frozen["problems"] == []  # incl. data lineage re-hash
        assert frozen["created"] is True
        digest = frozen["digest"]
        man = parse_candidate(
            json.loads(
                (
                    flow.paths.lineage / "docs" / "candidate-v2" / f"{digest.removeprefix('sha256:')}.json"
                ).read_text()
            )
        )
        assert isinstance(man, CandidateManifestV2) and man.content_digest() == digest
        assert (
            man.schema_version == "factory.candidate/v2" and man.case == "forecast_demo" and man.model_id == m
        )
        rec = man.inference_backend
        assert (rec.kind, rec.library, rec.format) == (m, m, FORMAT[m])
        assert rec.version == importlib.metadata.version(m)  # the installed version, from metadata
        assert man.environment.packages[m] == importlib.metadata.version(m)
        assert man.pipeline.engine == "temporal" and man.pipeline.workflow_id == SYNTHETIC_WORKFLOW
        assert man.pipeline.model_dump(mode="json") == flow.doc["provenance"]  # what the flow computed
        assert set(man.pipeline.stage_cache_keys) == {"train", "predict_dev"}
        assert man.tuning is None and "dvc_lock" not in man.model_dump()
        model = next(a for a in man.artifacts if a.path.startswith("model/model"))
        assert (model.path, model.loader, model.trusted_types) == (f"model/model{SUFFIX[m]}", LOADER[m], [])
        train = flow.train(m)
        assert model.digest == train["artifacts"][f"model{SUFFIX[m]}"]
        assert {a.path for a in man.artifacts} == {
            f"model/model{SUFFIX[m]}",
            "model/fallback.json",
            "transform/preprocess.json",
        }
        # the bundle holds the native file itself (format-checked without a native parser), not pickle
        found = list(flow.paths.objects.rglob(f"model{SUFFIX[m]}"))
        assert found and all(read_verified(p).library == m for p in found)
        # inference config: the horizon, the history window, the fallback rule and the booster's own dev MAE
        cfg = man.inference_config
        assert cfg["horizon_hours"] == 1 and cfg["history_hours"] == 336 and cfg["prediction_floor"] == 0.0
        assert cfg["required_lags_hours"] == ",".join(str(h) for h in ft.REQUIRED_LAGS)
        assert cfg["dev_mae"] == train["dev_metrics"]["mae"]["value"] and cfg["dev_mae_status"] == "ok"
        assert man.run.mlflow_model_name == f"forecast_demo-{m}" and man.run.mlflow_model_version == 1
        assert man.seed == 0 and set(man.contracts) == {"business", "data", "experiment"}
    # the M5 model is still candidate.v1, with no backend record and no pipeline provenance
    v1 = flow.doc["v1"]
    assert v1["schema_version"] == "factory.candidate/v1" and v1["verify_ok"] is True
    assert v1["has_backend"] is False and v1["has_pipeline"] is False
    assert "xgboost" not in v1["packages"] and "lightgbm" not in v1["packages"]
    assert flow.doc["registered_models"] == sorted(
        {"forecast_demo-xgboost", "forecast_demo-lightgbm", "forecast_demo-hgb-lag"}
    )


def test_online_and_batch_predictions_are_identical_and_carry_the_horizon(flow: Flow) -> None:
    ids_expected = len(flow.dev_predictions("xgboost"))
    for m in BOOSTERS:
        info = flow.doc["models"][m]
        on, ba, ht = info["online"], info["batch"], info["http"]
        assert (
            on["n"] == flow.doc["request_count"] == ids_expected
            and on["warmed"] is True
            and on["model_version"] == 1
        )
        # one numeric prediction per request: its target time (the origin, canonical UTC), a count >= 0, the flag
        assert on["keys"] == ["fallback", "prediction", "target_time"]
        assert on["types"] == ["bool", "float"] and on["min_prediction"] >= 0.0
        assert on["all_requests_horizon_1"] is True and on["target_time_is_origin"] is True
        assert on["distinct"] > 50  # not a constant model
        assert (
            0 < on["fallback_rows"] < on["n"]
        )  # the missing-lag hours use the frozen rule, the others the model
        assert (
            on["equals_dev_prediction"] is True
        )  # the Predictor predicts exactly what the dev stage predicted
        assert on["equals_dev_fallback"] is True
        assert (
            on["sub_equals_full"] is True and on["single_equals_batch"] is True
        )  # any batching, same values
        assert (ba["state"], ba["rows"], ba["failed_rows"]) == ("completed", 15, 0)
        assert ba["chunks"] == 4 and ba["ids_in_order"] is True
        assert ba["equals_online"] is True  # chunked batch job == the online Predictor, value for value
        assert ba["manifest_candidate"] == flow.digest(m) and ba["manifest_model_id"] == m
        assert ht["status"] == 200 and ht["equals_online"] is True  # the real serving worker over HTTP
        assert ht["ready_candidate"] == flow.digest(m) and ht["ready_model_id"] == m
        assert ht["horizon_2_status"] == 422
        # the request contract is shared: the horizon, the history window and the field set are validated first
        assert info["rejected"] == {
            "horizon_2": ["horizon_hours"],
            "history_at_origin": ["history"],
            "extra_field": ["cnt"],
        }
    assert flow.digest("xgboost") != flow.digest("lightgbm")


# ----------------------------------------------------------------------------- S3: dev only


def test_no_acceptance_data_is_read_and_the_candidates_are_unevaluated(flow: Flow) -> None:
    d = flow.doc
    assert d["operator_existed"] is True and d["operator_files"]  # the fixture really had acceptance rows
    assert d["operator_readable"] is False  # ... and they were made unreadable before training
    # every Python-level access of an acceptance path happened before training, in the generic stages
    # that precede it (the pre-existing `validate` integrity hash of the split manifest's files)
    phases = {r[0] for r in d["acceptance_reads"]}
    assert phases <= {"validate", "split", "features"}, d["acceptance_reads"]
    for phase in ("train", "predict_dev", "freeze", "load", "batch", "serve"):
        assert phase not in phases
    # the whole flow ran on without them (native reads would have raised on the unreadable directory)
    assert d["train_rc"] == 0 and d["predict_rc"] == 0
    for m in BOOSTERS:
        assert d["models"][m]["frozen"]["verify_ok"] is True
        assert d["models"][m]["batch"]["equals_online"] is True
    # frozen and unevaluated: nothing refers to the candidates (no report, permit, release, prediction)
    for m in BOOSTERS:
        g = d["graph"][m]
        assert g["kind"] == "candidate" and g["label"].startswith("candidate.v2 forecast_demo/")
        assert g["children"] == []  # no evaluation, permit, release or prediction names this candidate
    stored = set(d["doc_types"])
    assert not stored & {
        "EvaluationReport",
        "ReleasePermit",
        "ReleaseManifest",
        "PredictionEvent",
        "FeedbackEvent",
    }
    assert {"CandidateManifestV2", "CandidateManifest"} <= stored
    assert not [e for e in d["factory_entries"] if "evaluation" in e or "acceptance" in e or "permit" in e]
    # the booster dev reports are computed on the dev split's own rows (coverage counts dev hours only)
    dev = flow.split("dev")
    for m in BOOSTERS:
        assert flow.report(m)["coverage"]["dev_grid_hours"] == len(dev)
        assert flow.train(m)["coverage"] == flow.train("hgb")["coverage"]


def test_the_dev_flow_also_runs_when_the_acceptance_directory_does_not_exist(tmp_path: Path) -> None:
    doc = _flow(tmp_path / "absent", "absent", "light")
    assert doc["operator_existed"] is True and doc["operator_readable"] is False
    assert doc["train_rc"] == 0 and doc["predict_rc"] == 0
    assert doc["operator_files"] and not (Path(doc["root"]) / ".factory" / "operator" / "acceptance").exists()
    assert (Path(doc["root"]) / ".factory" / "operator").is_dir()  # only the acceptance rows are gone
    assert {r[0] for r in doc["acceptance_reads"]} <= {"validate", "split", "features"}
    for m in BOOSTERS:
        info = doc["models"][m]
        assert info["frozen"]["verify_ok"] is True
        assert (
            info["online"]["equals_dev_prediction"] is True and info["online"]["single_equals_batch"] is True
        )
        assert doc["graph"][m]["children"] == []


def test_the_booster_code_never_touches_the_acceptance_split_or_an_evaluator() -> None:
    """Static facts about the M03 sources: they do not name the acceptance split, the operator area, a
    protected evaluator or a pickle API (the dynamic evidence is the unreadable directory above)."""
    pkg = ROOT / "src" / "mlops_factory" / "cases" / "forecast_demo"
    for name in ("boosters.py", "models.py", "pipeline.py", "candidate.py", "predictor.py", "evaldata.py"):
        text = (pkg / name).read_text()
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        assert ".operator" not in code and "operator/" not in code, name
        assert "acceptance.parquet" not in code and "acceptance_file" not in code, name
        assert not re.search(r"\b(import|from)\s+(pickle|joblib|cloudpickle|dill)\b", code), name
        assert "mlops_factory.evaluation.run" not in code and "mlops_factory.approval" not in code, name
        assert "trust_remote_code" not in code and "allow_pickle=True" not in code, name


# ----------------------------------------------------------------------------- refusals on the real bundles

TAMPER = r"""
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1]); digest = sys.argv[2]; model = sys.argv[3]
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
from mlops_factory.paths import FactoryPaths
from mlops_factory.lineage.freeze import verify_candidate_any, bundle_object_digest, load_candidate_any
from mlops_factory.serving.loader import load_predictor
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.objects import object_dir

paths = FactoryPaths(root)
man = load_candidate_any(paths, digest)
bundle = object_dir(paths.objects, bundle_object_digest(man))
suffix = {"xgboost": ".ubj", "lightgbm": ".txt"}[model]
target = bundle / "artifacts" / "model" / f"model{suffix}"
original = target.read_bytes()
os.chmod(target.parent, 0o700); os.chmod(target, 0o600)


def attempt():
    check = verify_candidate_any(paths, digest)
    try:
        load_predictor(paths, digest)
        loaded = "loaded"
    except PredictorLoadError as exc:
        loaded = "refused: " + str(exc)[:300]
    return {"verify_ok": check.ok, "problems": [p[:200] for p in check.problems], "load": loaded}


out = {"intact": attempt()}
variants = {
    "pickle": b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00\x8c\x01x\x94.",
    "flipped": original[:200] + bytes([original[200] ^ 0xFF]) + original[201:],
    "truncated": original[: len(original) // 2],
    "empty": b"",
    "other_library": Path(sys.argv[4]).read_bytes(),
}
for name, data in variants.items():
    target.write_bytes(data)
    out[name] = attempt()
target.write_bytes(original)
out["restored"] = attempt()
print("RESULT " + json.dumps(out))
"""


@pytest.mark.parametrize("model", BOOSTERS)
def test_a_damaged_swapped_or_pickled_model_file_is_refused_by_verify_and_by_the_loader(
    flow: Flow, project_copy: Path, model: str
) -> None:
    other = "lightgbm" if model == "xgboost" else "xgboost"
    donor = project_copy / ".factory" / "work" / "forecast_demo" / "model" / other / f"model{SUFFIX[other]}"
    out = _result(_run(TAMPER, str(project_copy), flow.digest(model), model, str(donor)))
    assert out["intact"]["verify_ok"] is True and out["intact"]["load"] == "loaded"
    assert out["restored"]["verify_ok"] is True and out["restored"]["load"] == "loaded"
    for name in ("pickle", "flipped", "truncated", "empty", "other_library"):
        res = out[name]
        assert res["verify_ok"] is False and res["problems"], name  # the digest or the format check fails
        assert res["load"].startswith("refused"), (name, res["load"])
    assert any("digest" in p or "bundle" in p for p in out["pickle"]["problems"])


TORCH_FIRST = r"""
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1]); digest = sys.argv[2]
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
import torch  # a process that imported torch before any booster: using one would crash it (M01)
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.loader import load_predictor
from mlops_factory.interfaces.predictor import PredictorLoadError
try:
    load_predictor(FactoryPaths(root), digest)
    print("RESULT " + json.dumps({"load": "loaded"}))
except PredictorLoadError as exc:
    print("RESULT " + json.dumps({"load": "refused", "why": str(exc)[:400]}))
"""


def test_a_process_that_imported_torch_first_refuses_a_booster_candidate_explicitly(
    flow: Flow, project_copy: Path
) -> None:
    out = _result(_run(TORCH_FIRST, str(project_copy), flow.digest("xgboost")))  # returncode 0: no segfault
    assert out["load"] == "refused" and "torch" in out["why"]


IMPORTS = r"""
import json, sys
import mlops_factory.cases.forecast_demo as pkg
import mlops_factory.cases.forecast_demo.models, mlops_factory.cases.forecast_demo.boosters
import mlops_factory.cases.forecast_demo.pipeline, mlops_factory.cases.forecast_demo.candidate
import mlops_factory.cases.forecast_demo.predictor, mlops_factory.cases.forecast_demo.evaldata
before = [m for m in ("xgboost", "lightgbm", "torch", "mlops_factory.tabular") if m in sys.modules]
import torch  # still usable: nothing in the forecast package imported a booster
x = torch.nn.Conv2d(1, 2, 3)(torch.zeros(1, 1, 8, 8))
print("RESULT " + json.dumps({"before": before, "torch_ok": list(x.shape)}))
"""


def test_importing_the_forecast_package_never_imports_a_booster_and_torch_stays_usable() -> None:
    out = _result(_run(IMPORTS))
    assert out["before"] == []  # neither a booster nor the tabular package nor torch was imported
    assert out["torch_ok"] == [1, 2, 6, 6]


# ----------------------------------------------------------------------------- params drift after training

DRIFT = (
    PROV
    + r"""
import json, os, sys
from pathlib import Path
import yaml
root = Path(sys.argv[1])
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
from mlops_factory.testing import forecast_demo as tf
from mlops_factory.lineage.freeze import FreezeRefused
from mlops_factory.cases.forecast_demo.candidate import freeze_candidate

store = tf.local_store(root)
params_file = root / "pipelines" / "forecast_demo" / "params.yaml"
original = params_file.read_text()


def versions(name):
    return len(store.client.search_model_versions(f"name='forecast-{name}'"))


def attempt(model):
    # the provenance is recomputed from the CURRENT spec and params: it is internally consistent, so only the
    # comparison with what the model was trained with can notice the change
    before = versions(model)
    try:
        fc = freeze_candidate(root, model, store, request_id="req-drift", budget_reservation_id="res-drift", pipeline=real_provenance(root))
        return {"frozen": fc.digest, "created": fc.created}
    except FreezeRefused as exc:
        return {"reason": exc.reason, "detail": exc.detail[:300], "versions_unchanged": versions(model) == before}


def edit(change):
    doc = yaml.safe_load(original)
    change(doc["train"])
    params_file.write_text(yaml.safe_dump(doc, sort_keys=False))


out = {"control": {m: attempt(m) for m in ("xgboost", "lightgbm")}}
edit(lambda t: t["xgboost"].update(max_depth=5))
out["xgboost_depth"] = {m: attempt(m) for m in ("xgboost", "lightgbm")}
edit(lambda t: t["lightgbm"].update(num_leaves=15))
out["lightgbm_leaves"] = {m: attempt(m) for m in ("xgboost", "lightgbm")}
edit(lambda t: t.update(seed=1))
out["seed"] = {m: attempt(m) for m in ("xgboost", "lightgbm")}
edit(lambda t: t["hgb"].update(max_iter=120))  # another model's section: the boosters were not affected
out["hgb_section"] = {m: attempt(m) for m in ("xgboost", "lightgbm")}
params_file.write_text(original)
out["restored"] = {m: attempt(m) for m in ("xgboost", "lightgbm")}
print("RESULT " + json.dumps(out))
"""
)


def test_a_params_change_after_training_is_refused_even_with_a_provenance_of_the_current_spec(
    flow: Flow, project_copy: Path
) -> None:
    out = _result(_run(DRIFT, str(project_copy)))
    for m in BOOSTERS:  # control: unchanged params freeze (the same candidate as the flow's, found again)
        assert out["control"][m] == {"frozen": flow.digest(m), "created": False}
        assert out["restored"][m] == out["control"][m]

    def refused(case: str, model: str) -> None:
        res = out[case][model]
        assert res["reason"] == "provenance_mismatch" and "trial key" in res["detail"], (case, model, res)
        assert res["versions_unchanged"] is True  # refused before the model registry was touched

    refused("xgboost_depth", "xgboost")
    refused("lightgbm_leaves", "lightgbm")
    refused("seed", "xgboost")
    refused("seed", "lightgbm")
    # a section of another model does not move a booster's own trial: it still freezes (as a candidate whose
    # provenance records the changed `train` params key, so it is another candidate, not the flow's)
    assert out["xgboost_depth"]["lightgbm"]["created"] is True
    assert out["xgboost_depth"]["lightgbm"]["frozen"] != flow.digest("lightgbm")
    assert out["lightgbm_leaves"]["xgboost"]["created"] is True
    for m in BOOSTERS:
        assert out["hgb_section"][m]["created"] is True and "reason" not in out["hgb_section"][m]
    assert out["restored"]["xgboost"]["frozen"] == flow.digest("xgboost")


# ----------------------------------------------------------------------------- stage code audit with boosters

AUDIT = r"""
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
os.chdir(root)
from mlops_factory.pipelines import stage
rc = stage.main([sys.argv[2], "--case", "forecast_demo"])
mods = [getattr(m, "__file__", None) for n, m in list(sys.modules.items()) if n.startswith("mlops_factory")]
print("RESULT " + json.dumps({"rc": rc, "files": sorted(f for f in mods if f), "torch": "torch" in sys.modules,
                              "boosters": all(m in sys.modules for m in ("xgboost", "lightgbm"))}))
"""

PREPARE = r"""
import os, sys
from pathlib import Path
from mlops_factory.testing import forecast_demo as tf
root = tf.make_project(Path(sys.argv[1]), boosters=True)
tf.stage_inputs(root)
print("RESULT {}")
"""


def test_every_module_a_booster_stage_process_loads_is_a_declared_dependency(tmp_path: Path) -> None:
    """The audit of tests/integration/test_forecast.py (every project module a stage process loads is a stage
    dependency, generic stage code, or declared as computing no stored value) run WITH the boosters enabled:
    the train and predict_dev stage processes train, save, load and predict with xgboost and lightgbm, so the
    `tabular` package and what it imports are loaded too. Fresh `python -I` processes, one after the other."""
    from mlops_factory.cases.forecast_demo import NOT_VALUE_CODE, STAGE_DEPS
    from mlops_factory.cases.forecast_demo import pipeline as fp

    _result(_run(PREPARE, str(tmp_path)))
    root = tmp_path / "proj"
    params = (root / "pipelines" / "forecast_demo" / "params.yaml").read_text()
    assert "xgboost:" in params and "lightgbm:" in params  # boosters=True: both sections are in the project
    for name in ("train", "predict_dev"):
        out = _result(_run(AUDIT, str(root), name))
        assert out["rc"] == 0 and out["boosters"] is True and out["torch"] is False
        loaded = {str(Path(f).resolve().relative_to(ROOT)) for f in out["files"]}
        allowed = {*fp.GENERIC_CODE, *STAGE_DEPS[name], *NOT_VALUE_CODE}
        assert loaded - allowed == set(), (name, sorted(loaded - allowed))
        # the booster code really ran in this process: its modules are among the loaded ones
        assert {
            "src/mlops_factory/cases/forecast_demo/boosters.py",
            "src/mlops_factory/tabular/train.py",
            "src/mlops_factory/tabular/io.py",
        } <= loaded
    # nothing listed as "computes no value" is a booster or tabular module
    assert not [f for f in NOT_VALUE_CODE if "tabular" in f or "boosters" in f]


# ----------------------------------------------------------------------------- candidate.v2 from a Temporal run


def _need_temporal() -> None:
    if shutil.which("temporal") is None:
        pytest.fail("the `temporal` CLI is not on PATH (brew install temporal): J01's runbook")


@pytest.fixture(scope="module")
def temporal_flow(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    _need_temporal()
    return _result(_run(TEMPORAL_FLOW, str(tmp_path_factory.mktemp("m03-temporal")), timeout=1500))


@pytest.mark.slow
@pytest.mark.timeout(1600)
def test_a_booster_candidate_from_a_temporal_run_carries_the_workflow_provenance(
    temporal_flow: dict[str, Any],
) -> None:
    run, prov = temporal_flow["run"], temporal_flow["prov"]
    assert run["exit_code"] == 0 and run["state"] == "succeeded"
    assert run["ran"] == ["validate", "split", "features", "train", "predict_dev"]
    assert temporal_flow["train_dirs"] == sorted(STAGE_MODELS)  # the stage trained all four models
    assert prov["engine"] == "temporal" and prov["workflow_id"] == run["workflow_id"]
    assert run["workflow_id"].startswith("pipeline-forecast_demo-")
    assert sorted(prov["stage_cache_keys"]) == ["features", "predict_dev", "split", "train", "validate"]
    assert all(k.startswith("sha256:") for k in prov["stage_cache_keys"].values())
    assert prov["code_digest"].startswith("sha256:")
    for m in BOOSTERS:
        c = temporal_flow["v2"][m]
        assert (
            c["schema_version"] == "factory.candidate/v2" and c["pipeline"] == prov
        )  # the run's own provenance
        assert c["verify_ok"] is True and c["problems"] == [] and c["v1_reader_refuses"] is True
        assert (
            c["n"] == 40 and c["predictions_equal_dev"] is True
        )  # the loaded candidate predicts the dev file
    assert temporal_flow["v2"]["xgboost"]["digest"] != temporal_flow["v2"]["lightgbm"]["digest"]
    # the ledger mirrors the workflow: the same id and the keys the stage cache recorded
    recorded = {e["stage"]: e["cache_key"] for e in temporal_flow["events"] if e["kind"] == "stage_recorded"}
    assert recorded == run["stage_cache_keys"]  # what the workflow reported is what the ledger holds
    assert set(prov["stage_cache_keys"]) == set(
        recorded
    )  # (the candidate records the keys without thread caps)
    assert any(e["kind"] == "workflow_finished" for e in temporal_flow["events"])
    # a project that moved on since the run has no provenance any more, and cannot be frozen with the old one
    assert temporal_flow["moved_on"] == "provenance_mismatch"
    assert temporal_flow["moved_on_freeze"] == "provenance_mismatch"


LATE_OPENMP_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import sklearn.ensemble
from threadpoolctl import threadpool_info
from mlops_factory.cases.forecast_demo import hgb

def openmp():
    return sorted(i["num_threads"] for i in threadpool_info() if i["user_api"] == "openmp")

with hgb._limited():  # the first use, before the boosters' OpenMP runtimes are loaded
    pass
try:
    import lightgbm, xgboost  # noqa: F401  (loads their libomp after the first limiter was created)
except ModuleNotFoundError as exc:
    print("RESULT " + json.dumps({"missing": exc.name}))
    sys.exit(0)
before = openmp()
with hgb._limited():
    inside = openmp()
after = openmp()
print("RESULT " + json.dumps({"before": before, "inside": inside, "after": after}))
"""


def test_the_hgb_limit_covers_an_openmp_runtime_loaded_after_its_first_use() -> None:
    """A runtime loaded after the first use (LightGBM / XGBoost libomp) is limited too: the limiter is built
    from a fresh scan on every entry, not from one cached at the first use (T07 regression)."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OMP_NUM_THREADS", "FACTORY_PROFILE", "FACTORY_PROJECT_ROOT")
    }
    env["FACTORY_NO_NETWORK"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", "-c", LATE_OPENMP_CHILD, str(ROOT / "src")],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        check=False,
    )
    from mlops_factory.cases.forecast_demo.hgb import N_THREADS

    out = _result(proc)
    if "missing" in out:  # the pytest process may not even look for them (tests/conftest.py tripwire)
        pytest.skip(f"the tabular dependency group is not synced here ({out['missing']} is missing)")
    if (
        len(out["before"]) < 2
    ):  # one runtime cannot show a late-loaded one: the old cached controller passes too
        pytest.skip(
            f"fewer than two OpenMP runtimes after importing lightgbm and xgboost here: {out['before']}"
        )
    assert out["inside"] == [N_THREADS] * len(out["inside"]), out
    assert out["after"] == out["before"], out
