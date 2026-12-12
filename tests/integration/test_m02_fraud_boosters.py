"""M02-S2 and M02-S3: fraud XGBoost / LightGBM, dev evaluation, candidate.v2, online == batch, dev only.

One fixture project (synthetic fixture data: structure checks, never performance evidence) goes through
the whole dev flow in a FRESH interpreter, `FLOW` below: the real `train` and `predict_dev` stage entry
points (`pipelines.stage.main`), dev metrics, freezing the two boosters as candidate.v2 (with a synthetic
provenance object: J04 produces the real one), `verify_candidate_any`, `load_predictor`, the online
`Predictor`, the batch runner, and a real serving worker over HTTP. A booster used in a process that
imported torch crashes it (M01), and a pytest-xdist worker may have imported torch, so the pytest process
itself never fits, loads or serves a booster; it reads what the child reports and re-checks it against
independent sources (importlib.metadata, scikit-learn, the files).

S3 (dev only): `FLOW` makes the fixture acceptance rows (`.factory/operator/acceptance`) unreadable (mode 000)
right after the stages that precede training (`validate`, `split`, `features`) and before `train`; the
M02 steps then run to the end. A second run removes the directory instead. An audit hook records every
Python-level open/listdir of an acceptance path and the phase it happened in; the unreadable directory
catches the native reads (pyarrow) the hook cannot see. Frozen candidates are unevaluated: nothing in the
lineage store or graph evaluates, permits, releases or predicts with them.
"""

# ruff: noqa: E501  (the child-process scripts below are code in strings)
from __future__ import annotations

import fcntl
import importlib.metadata
import importlib.util
import json
import os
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
from sklearn.metrics import average_precision_score

from mlops_factory.cases.fraud_demo import MODELS, STAGE_MODELS
from mlops_factory.cases.fraud_demo import features as ft
from mlops_factory.contracts.manifests import CandidateManifestV2
from mlops_factory.contracts.registry import parse_candidate
from mlops_factory.evaluation import metrics as lib
from mlops_factory.paths import FactoryPaths
from mlops_factory.tabular.io import read_verified

ROOT = Path(__file__).resolve().parents[2]
needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed here"
)
BOOSTERS = ("xgboost", "lightgbm")
SYNTHETIC_WORKFLOW = "synthetic-m02-test"  # J04 writes real workflow ids; this one is clearly a test value
FORMAT = {"xgboost": "ubjson", "lightgbm": "lightgbm_text"}
LOADER = {"xgboost": "xgboost_ubj", "lightgbm": "lightgbm_text"}
SUFFIX = {"xgboost": ".ubj", "lightgbm": ".txt"}

PROV = r"""
def real_provenance(root, workflow_id="synthetic-m02-test"):
    # the provenance the workflow would record: the pipeline's own code digest and stage cache keys, computed
    # with the pipeline spec functions over the project (the workflow id is a clearly synthetic test value)
    from mlops_factory.contracts.manifests import PipelineProvenance
    from mlops_factory.contracts.pipeline_spec import digest_path, pipeline_code_digest, stage_cache_key_from_files
    from mlops_factory.orchestration.spec import load_params_doc, load_spec, normalise_params

    spec = load_spec(root, "fraud_demo")
    doc = load_params_doc(root, "fraud_demo")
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
import pyarrow as pa
import pyarrow.parquet as pq

from mlops_factory.testing import fraud_demo as fx
from mlops_factory.pipelines import stage
from mlops_factory.paths import FactoryPaths

out = {"variant": variant, "mode": mode, "models": {}}
root = fx.make_project(base, boosters=True)  # data and the D02 split, acceptance rows included
paths = FactoryPaths(root)
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
work, params = fx.work(root), fx.params(root)

phase = ["prepare"]
reads = []


def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args:
        try:
            text = os.fsdecode(args[0]) if isinstance(args[0], (str, bytes, os.PathLike)) else ""
        except Exception:
            text = ""
        if "/.factory/operator/acceptance" in text or "acceptance" in text.lower():
            reads.append([phase[0], event, text.replace(str(root), "<root>")])


sys.addaudithook(hook)
for name in ("validate", "split", "features"):  # the stages before training (pre-existing, generic)
    phase[0] = name
    getattr(stage, f"stage_{name}")(root, "fraud_demo", work, params)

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
    out["train_rc"] = stage.main(["train", "--case", "fraud_demo"])
    phase[0] = "predict_dev"
    out["predict_rc"] = stage.main(["predict_dev", "--case", "fraud_demo"])
    from mlops_factory.tabular.process import TORCH_LOADED_BEFORE_BOOSTERS

    out["stage_process"] = {
        "torch_imported": "torch" in sys.modules,
        "boosters_imported": all(m in sys.modules for m in ("xgboost", "lightgbm")),
        "torch_before_boosters": TORCH_LOADED_BEFORE_BOOSTERS,
    }
    for d in ("baseline", "logreg", "hgb", "xgboost", "lightgbm"):
        doc = json.loads((work / "model" / d / "train.json").read_text())
        out["models"][d] = {"train": doc}
    out["comparison"] = json.loads((work / "model" / "comparison.json").read_text())

    from mlops_factory.cases.fraud_demo.candidate import freeze_candidate
    from mlops_factory.contracts.manifests import PipelineProvenance
    from mlops_factory.lineage.freeze import verify_candidate, verify_candidate_any
    from mlops_factory.serving.loader import load_predictor

    store = fx.local_store(root)
    prov = real_provenance(root)
    out["provenance"] = prov.model_dump(mode="json")
    ids, records = fx.dev_requests(root, np.arange(24))
    hist = pa.list_(
        pa.struct(
            [("tx_time", pa.string()), ("amount", pa.float64()), ("label", pa.int64()), ("label_observed_at", pa.string())]
        )
    )
    schema = pa.schema(
        [
            ("row_id", pa.string()),
            ("tx_time", pa.string()),
            ("customer_id", pa.string()),
            ("terminal_id", pa.string()),
            ("amount", pa.float64()),
            ("customer_history", hist),
            ("terminal_history", hist),
        ]
    )
    for m in ("xgboost", "lightgbm"):
        phase[0] = "freeze"
        fc = freeze_candidate(root, m, store, request_id="req-m02", budget_reservation_id="res-m02", pipeline=prov)
        check = verify_candidate_any(paths, fc.digest, data=True)
        man = fc.manifest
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
        online = loaded.predictor.predict(records)
        single = [loaded.predictor.predict([r])[0] for r in records]
        dev = pd.read_parquet(work / "predictions" / m / "dev.parquet").set_index("row_id")["score"]
        info["online"] = {
            "n": len(online),
            "equals_dev_file": [p["fraud_score"] for p in online] == [float(dev[i]) for i in ids],
            "single_equals_batch": single == online,
            "warmed": loaded.warmed,
            "keys": sorted(online[0]),
            "scores_distinct": len({p["fraud_score"] for p in online}),
            "model_version": loaded.predictor.info.model_version,
        }
        if mode != "full":
            continue
        phase[0] = "batch"
        from mlops_factory.batch.run import run_batch
        from mlops_factory.interfaces.batch import BatchRequest

        table = pa.Table.from_pylist([{"row_id": i, **r} for i, r in zip(ids, records)], schema=schema)
        inp = base / f"input-{m}.parquet"
        pq.write_table(table, inp)
        res = run_batch(paths, BatchRequest("fraud_demo", fc.digest, inp, chunk_rows=7))
        man_json = json.loads(res.output_manifest.read_text())
        rows = pq.read_table(res.output_manifest.parent / man_json["output_file"]).to_pylist()
        info["batch"] = {
            "state": res.state,
            "rows": res.rows,
            "failed_rows": res.failed_rows,
            "ids_in_order": [r.pop("row_id") for r in rows] == ids,
            "equals_online": rows == online,
            "manifest_candidate": man_json["candidate"],
            "manifest_model_id": man_json["model_id"],
            "chunks": -(-len(ids) // 7),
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
                r = c.post("/v1/predict", json={"records": records[:6]}, headers={"Idempotency-Key": f"m02-{m}"})
                info["http"] = {
                    "status": r.status_code,
                    "equals_online": r.status_code == 200 and r.json()["predictions"] == online[:6],
                    "ready_candidate": ready["candidate"],
                    "ready_model_id": ready["model_id"],
                }
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()

    if mode == "full":  # the M5 model is still frozen as candidate.v1, in the same project
        phase[0] = "freeze"
        fc1 = freeze_candidate(root, "hgb", store, request_id="req-m02", budget_reservation_id="res-m02")
        out["v1"] = {
            "digest": fc1.digest,
            "schema_version": fc1.manifest.schema_version,
            "has_dvc_lock": hasattr(fc1.manifest, "dvc_lock"),
            "has_backend": hasattr(fc1.manifest, "inference_backend"),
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


def _flow(base: Path, variant: str, mode: str) -> dict[str, Any]:
    base.mkdir(parents=True, exist_ok=True)
    if (base / "proj").exists():  # a partial earlier attempt
        for p, dirs, _files in os.walk(base / "proj"):
            for d in dirs:
                os.chmod(Path(p) / d, 0o700)
        shutil.rmtree(base / "proj")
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

    def digest(self, model: str) -> str:
        return str(self.doc["models"][model]["frozen"]["digest"])

    def train(self, model: str) -> dict[str, Any]:
        return dict(self.doc["models"][model]["train"])


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> Flow:
    """The full flow once per session (unreadable acceptance rows); xdist workers share it, read-only."""
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if not run_id:
        return Flow(_flow(tmp_path_factory.mktemp("m02"), "unreadable", "full"))
    shared = tmp_path_factory.getbasetemp().parent / f"m02-flow-{run_id}"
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


def test_the_train_stage_trains_the_boosters_torch_free_with_the_same_prepared_rows(flow: Flow) -> None:
    d = flow.doc
    assert d["train_rc"] == 0 and d["predict_rc"] == 0  # the real stage entry points
    sp = d["stage_process"]
    assert sp["torch_imported"] is False  # the stage process never imported torch
    assert sp["boosters_imported"] is True and sp["torch_before_boosters"] is False
    assert set(d["models"]) == set(MODELS) | set(BOOSTERS)
    base = flow.train("hgb")
    for m in BOOSTERS:
        doc = flow.train(m)
        assert doc["model_id"] == STAGE_MODELS[m] == m
        assert doc["loader"] == LOADER[m] and doc["trusted_types"] == []
        # the same fitted rows, cutoff, label view and feature names as the sklearn models: one Prepared
        for key in ("rows", "rows_digest", "positives", "negatives", "cutoff", "train_rows", "burn_in_days"):
            assert doc["fit"][key] == base["fit"][key], (m, key)
        assert doc["fit"]["feature_names"] == list(ft.FEATURE_NAMES)
        assert doc["asof_check"] == base["asof_check"] and doc["asof_check"]["status"] == "passed"
        assert doc["preprocess_digest"] == base["preprocess_digest"] == ft.spec_digest()
        assert doc["inputs"] == base["inputs"]  # same train/dev/label-event file digests
        assert doc["label_report"] == base["label_report"]
        # booster facts: the library version is the installed one (independent source)
        assert doc["fit"]["library"] == m
        assert doc["fit"]["library_version"] == importlib.metadata.version(m)
        pos, neg = doc["fit"]["positives"], doc["fit"]["negatives"]
        assert doc["fit"]["balanced_scale_pos_weight"] == pytest.approx(neg / pos)
        assert doc["fit"]["n_iter"] == doc["params"]["n_estimators"] == 100
        assert doc["seed"] == 0
        # the model file is the native format, written by the stage (not pickle)
        name = f"model{SUFFIX[m]}"
        raw = (flow.paths.work / "fraud_demo" / "model" / m / name).read_bytes()
        assert not raw.startswith(b"\x80") and read_verified(
            Path(flow.paths.work / "fraud_demo" / "model" / m / name)
        )
        assert doc["artifacts"][name].startswith("sha256:")


def test_dev_metrics_come_from_the_existing_evaluator_path_and_the_human_values_are_untouched(
    flow: Flow,
) -> None:
    root = flow.root
    split = FactoryPaths(root).data / "splits" / "fraud_demo"
    dev = pd.read_parquet(split / "dev.parquet")
    events = pd.read_parquet(split / "dev_label_events.parquet")
    latest = (
        events.sort_values(["transaction_id", "version"], kind="mergesort").groupby("transaction_id").last()
    )
    label = dev["transaction_id"].map(latest["label"])
    known = label.notna().to_numpy()
    y = label[known].astype(int).to_numpy()
    days = ft.day_codes(ft.to_us(dev[ft.TIME]))
    base = flow.train("baseline")
    assert 0 < int((y == 1).sum()) < len(y)
    for m in (*BOOSTERS, "hgb"):
        doc = flow.train(m)
        pred = pd.read_parquet(flow.paths.work / "fraud_demo" / "predictions" / m / "dev.parquet")
        assert pred["row_id"].tolist() == dev["row_id"].tolist()
        s = pred["score"].to_numpy(dtype=float)
        assert ((s >= 0.0) & (s <= 1.0)).all() and np.unique(s).size > 5  # probabilities, not a constant
        ap = doc["dev_metrics"]["average_precision"]
        # AP of the saved dev scores against the matured labels, from scikit-learn (an independent source)
        assert ap["status"] == "ok"
        assert ap["value"] == pytest.approx(float(average_precision_score(y, s[known])), abs=1e-9)
        assert (ap["n"], ap["n_positive"]) == (int(known.sum()), int((y == 1).sum()))
        cap = doc["threshold"]["daily_review_cap"]
        codes = np.unique(days[known], return_inverse=True)[1]
        want = lib.recall_at_daily_review_cap(np.column_stack([y, codes]), s[known], review_cap=cap)
        assert doc["dev_metrics"]["recall_at_daily_review_cap"]["value"] == pytest.approx(want)
        # the review capacity and the loss are the proposals of the M5 adapter, not decided by this task
        assert doc["review_cap"]["status"] == "proposal_pending_business_owner"
        assert doc["review_cap"]["review_share"] == 0.02
        assert doc["loss_assumption"]["missed_fraud_cost"] == 20.0
        assert doc["loss_assumption"]["status"] == "synthetic_assumption_pending_business_owner"
        assert doc["loss_assumption"]["business_contract"] == "unknown"
        # the threshold is derived on dev from the cap (no labels): the same rule for every model
        assert doc["threshold"]["daily_review_cap"] == base["threshold"]["daily_review_cap"]
        assert doc["threshold"]["rule"] == base["threshold"]["rule"]
        assert doc["threshold"]["review_cap_status"] == base["threshold"]["review_cap_status"]
        assert doc["dev_labels"] == base["dev_labels"]
    # comparison.json: the M5 table is unchanged in shape, the boosters are listed apart
    cmp = flow.doc["comparison"]
    assert set(cmp["models"]) == set(MODELS) and set(cmp["boosters"]) == set(BOOSTERS)
    for m in BOOSTERS:
        row = cmp["boosters"][m]
        ap_value = flow.train(m)["dev_metrics"]["average_precision"]["value"]
        assert row["metrics"]["average_precision"]["value"] == ap_value
        assert row["minus_baseline"]["average_precision"] == pytest.approx(
            ap_value - base["dev_metrics"]["average_precision"]["value"]
        )
    assert "dev exploration" in cmp["note"] and cmp["split"] == "dev"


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
        assert man.schema_version == "factory.candidate/v2" and man.case == "fraud_demo" and man.model_id == m
        rec = man.inference_backend
        assert (rec.kind, rec.library, rec.format) == (m, m, FORMAT[m])
        assert rec.version == importlib.metadata.version(m)  # the installed version, from metadata
        assert man.environment.packages[m] == importlib.metadata.version(m)
        assert man.pipeline.engine == "temporal" and man.pipeline.workflow_id == SYNTHETIC_WORKFLOW
        assert man.pipeline.model_dump(mode="json") == flow.doc["provenance"]  # what the flow computed
        assert set(man.pipeline.stage_cache_keys) == {"train", "predict_dev"}
        assert all(
            v.startswith("sha256:") and set(v[7:]) != {"1"} for v in man.pipeline.stage_cache_keys.values()
        )
        assert man.tuning is None and "dvc_lock" not in man.model_dump()
        model = next(a for a in man.artifacts if a.path.startswith("model/"))
        assert (model.path, model.loader, model.trusted_types) == (f"model/model{SUFFIX[m]}", LOADER[m], [])
        train = flow.train(m)
        assert model.digest == train["artifacts"][f"model{SUFFIX[m]}"]
        assert {a.path for a in man.artifacts} == {
            f"model/model{SUFFIX[m]}",
            "transform/preprocess.json",
            "config/threshold.json",
        }
        # the bundle holds the native file itself (format-checked without a native parser), not pickle
        bundle = flow.paths.objects
        found = list(bundle.rglob(f"model{SUFFIX[m]}"))
        assert found and all(read_verified(p).library == m for p in found)
        # inference config: the frozen threshold and cap of the booster's own dev run
        assert man.inference_config["threshold"] == train["threshold"]["threshold"]
        assert man.inference_config["daily_review_cap"] == train["threshold"]["daily_review_cap"]
        assert man.inference_config["review_cap_status"] == "proposal_pending_business_owner"
        assert man.run.mlflow_model_name == f"fraud_demo-{m}" and man.run.mlflow_model_version == 1
    # the M5 model is still candidate.v1 with its dvc_lock and no backend record, v1 packages only
    v1 = flow.doc["v1"]
    assert v1["schema_version"] == "factory.candidate/v1" and v1["verify_ok"] is True
    assert v1["has_dvc_lock"] is True and v1["has_backend"] is False
    assert "xgboost" not in v1["packages"] and "lightgbm" not in v1["packages"]
    assert flow.doc["registered_models"] == sorted(
        {"fraud_demo-xgboost", "fraud_demo-lightgbm", "fraud_demo-hgb-weighted"}
    )


def test_online_and_batch_predictions_are_identical_and_validation_is_shared(flow: Flow) -> None:
    for m in BOOSTERS:
        info = flow.doc["models"][m]
        on, ba, ht = info["online"], info["batch"], info["http"]
        assert on["n"] == 24 and on["warmed"] is True and on["model_version"] == 1
        assert on["keys"] == ["fraud_score", "policy", "review_recommended", "threshold"]
        assert on["scores_distinct"] > 5  # not a constant model
        assert on["equals_dev_file"] is True  # the Predictor scores exactly what the dev stage scored
        assert on["single_equals_batch"] is True  # one record at a time equals one batch
        assert (ba["state"], ba["rows"], ba["failed_rows"]) == ("completed", 24, 0)
        assert ba["chunks"] == 4 and ba["ids_in_order"] is True
        assert ba["equals_online"] is True  # chunked batch job == the online Predictor, value for value
        assert ba["manifest_candidate"] == flow.digest(m) and ba["manifest_model_id"] == m
        assert ht["status"] == 200 and ht["equals_online"] is True  # the real serving worker over HTTP
        assert ht["ready_candidate"] == flow.digest(m) and ht["ready_model_id"] == m
    # the two models are different models: their scores differ on the same requests
    assert (
        flow.doc["models"]["xgboost"]["frozen"]["digest"]
        != flow.doc["models"]["lightgbm"]["frozen"]["digest"]
    )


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
        assert g["kind"] == "candidate" and g["label"].startswith("candidate.v2 fraud_demo/")
        assert g["children"] == []  # no evaluation, permit, release or prediction names this candidate
        assert "run" in g["parents"] or "missing" in g["parents"]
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
        assert info["online"]["equals_dev_file"] is True and info["online"]["single_equals_batch"] is True
        assert doc["graph"][m]["children"] == []


# ----------------------------------------------------------------------------- refusals on the real bundles

TAMPER = r"""
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1]); case = sys.argv[2]; digest = sys.argv[3]; model = sys.argv[4]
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
other = {"xgboost": "lightgbm", "lightgbm": "xgboost"}[model]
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
    "other_library": (Path(sys.argv[5]).read_bytes()),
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
    donor = project_copy / ".factory" / "work" / "fraud_demo" / "model" / other / f"model{SUFFIX[other]}"
    digest = flow.digest(model)
    out = _result(_run(TAMPER, str(project_copy), "fraud_demo", digest, model, str(donor)))
    assert out["intact"]["verify_ok"] is True and out["intact"]["load"] == "loaded"
    assert out["restored"]["verify_ok"] is True and out["restored"]["load"] == "loaded"
    for name in ("pickle", "flipped", "truncated", "empty", "other_library"):
        res = out[name]
        assert res["verify_ok"] is False and res["problems"], name  # the digest or the format check fails
        assert res["load"].startswith("refused"), (name, res["load"])
    assert any("digest" in p or "bundle" in p for p in out["pickle"]["problems"])


LYING = (
    PROV
    + r"""
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
from mlops_factory.testing import fraud_demo as fx
from mlops_factory.paths import FactoryPaths
from mlops_factory.cases.fraud_demo import candidate as cand
from mlops_factory.backends.registry import BackendInfo
from mlops_factory.contracts.manifests import PipelineProvenance
from mlops_factory.lineage.freeze import FreezeRefused, verify_candidate_any
from mlops_factory.serving.loader import load_predictor
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.objects import object_dir

paths = FactoryPaths(root)
store = fx.local_store(root)
prov = real_provenance(root, "synthetic-m02-lie")
real = cand.booster_backend_info
out = {}


def versions(name):
    return len(store.client.search_model_versions(f"name='fraud-{name}'"))


def freeze(model, lie):
    cand.booster_backend_info = lambda *a, **k: lie if lie is not None else real(*a, **k)
    try:
        return cand.freeze_candidate(root, model, store, request_id="req-lie", budget_reservation_id="res-lie", pipeline=prov)
    finally:
        cand.booster_backend_info = real


truth = real("xgboost", root / ".factory" / "work" / "fraud_demo" / "model" / "xgboost" / "model.ubj",
             json.loads((root / ".factory" / "work" / "fraud_demo" / "model" / "xgboost" / "train.json").read_text())["artifacts"]["model.ubj"])
out["truth"] = [truth.kind, truth.library, truth.version, truth.format]
before = versions("xgboost")

# 1. a record whose version is not the installed one: it freezes (the record is well formed) but never loads
fc = freeze("xgboost", BackendInfo("xgboost", "xgboost", "0.0.1", "ubjson"))
check = verify_candidate_any(paths, fc.digest)
try:
    load_predictor(paths, fc.digest)
    loaded = "loaded"
except PredictorLoadError as exc:
    loaded = "refused: " + str(exc)
out["wrong_version"] = {"verify_ok": check.ok, "load": loaded, "recorded": fc.manifest.inference_backend.version}
# 2. a wrong library name and a wrong format, same
for label, lie in (("wrong_library", BackendInfo("xgboost", "xgboost-cpu", truth.version, "ubjson")),):
    fc2 = freeze("xgboost", lie)
    try:
        load_predictor(paths, fc2.digest)
        loaded = "loaded"
    except PredictorLoadError as exc:
        loaded = "refused: " + str(exc)
    out[label] = {"load": loaded}

# 3. a backend of the other kind, or a format the loader does not match, is refused at freeze, before anything is registered
n_before = versions("xgboost")
refused = {}
for label, lie in (
    ("other_kind", BackendInfo("lightgbm", "lightgbm", "4.7.0", "lightgbm_text")),
    ("sklearn_kind", BackendInfo("sklearn", "scikit-learn", "1.7.0", "skops")),
    ("json_format", BackendInfo("xgboost", "xgboost", truth.version, "json")),
    ("not_info", {"kind": "xgboost"}),
):
    try:
        freeze("xgboost", lie)
        refused[label] = "FROZEN"
    except FreezeRefused as exc:
        refused[label] = exc.reason
    except Exception as exc:  # noqa: BLE001
        refused[label] = type(exc).__name__
out["refused"] = refused
out["versions_unchanged_by_refusals"] = versions("xgboost") == n_before
print("RESULT " + json.dumps(out))
"""
)


def test_a_backend_record_that_differs_from_the_loaded_backend_is_refused_at_load(
    flow: Flow, project_copy: Path
) -> None:
    out = _result(_run(LYING, str(project_copy)))
    kind, library, version, fmt = out["truth"]
    assert (kind, library, fmt) == ("xgboost", "xgboost", "ubjson")
    assert version == importlib.metadata.version("xgboost")
    wrong = out["wrong_version"]
    assert wrong["recorded"] == "0.0.1" and wrong["verify_ok"] is True  # an intact bundle ...
    assert wrong["load"].startswith("refused") and "version" in wrong["load"]  # ... that is not served
    assert "differs from the candidate's record" in wrong["load"]
    assert out["wrong_library"]["load"].startswith("refused") and "library" in out["wrong_library"]["load"]
    # what disagrees with the artifact itself is refused when freezing, never reaching the registry
    assert out["refused"] == {
        "other_kind": "backend_mismatch",
        "sklearn_kind": "backend_mismatch",
        "json_format": "backend_mismatch",
        "not_info": "inconsistent_inputs",
    }
    assert out["versions_unchanged_by_refusals"] is True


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
    proc = _run(TORCH_FIRST, str(project_copy), flow.digest("xgboost"))
    out = _result(proc)  # returncode 0: no segfault (-11 / 139)
    assert out["load"] == "refused"
    assert "torch" in out["why"]


V1_REFUSES_V2 = r"""
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1]); digest = sys.argv[2]
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite"})
from mlops_factory.paths import FactoryPaths
from mlops_factory.lineage.freeze import load_candidate, require_intact, require_intact_any, load_candidate_any
from mlops_factory.lineage.freeze import verify_candidate, verify_candidate_any
from mlops_factory.lineage.docs import LineageError
paths = FactoryPaths(root)
out = {}
v1 = verify_candidate(paths, digest)
out["verify_v1"] = {"ok": v1.ok, "problems": [p[:160] for p in v1.problems]}
out["verify_any"] = {"ok": verify_candidate_any(paths, digest).ok}
for name, fn in (("load_candidate", load_candidate), ("require_intact", require_intact)):
    try:
        fn(paths, digest)
        out[name] = "read"
    except LineageError as exc:
        out[name] = "refused: " + str(exc)[:200]
out["any"] = type(require_intact_any(paths, digest)).__name__
out["load_any"] = type(load_candidate_any(paths, digest)).__name__
print("RESULT " + json.dumps(out))
"""


def test_v1_readers_refuse_a_v2_candidate_and_the_either_version_readers_read_it(
    flow: Flow, project_copy: Path
) -> None:
    out = _result(_run(V1_REFUSES_V2, str(project_copy), flow.digest("lightgbm")))
    assert out["load_candidate"].startswith("refused") and out["require_intact"].startswith("refused")
    assert out["any"] == out["load_any"] == "CandidateManifestV2"
    assert out["verify_v1"]["ok"] is False and any(
        "CandidateManifestV2" in p for p in out["verify_v1"]["problems"]
    )
    assert out["verify_any"]["ok"] is True


FIT_PARITY = r"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
import mlops_factory.tabular as t
from mlops_factory.cases.fraud_demo import features as ft, models as fm

k = len(ft.FEATURE_NAMES)
rng = np.random.default_rng(11)
X = rng.normal(size=(1200, k))
y = (X[:, 0] + 0.7 * X[:, 3] ** 2 + 0.5 * rng.normal(size=1200) > 1.6).astype(np.int64)
pos, neg = int((y == 1).sum()), int((y == 0).sum())
shared = dict(objective="binary", seed=3, n_jobs=1, n_estimators=100, learning_rate=0.05, scale_pos_weight=neg / pos)
refs = {
    "xgboost": t.XGBoostParams(**shared, max_depth=3, subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0, min_child_weight=1.0),
    "lightgbm": t.LightGBMParams(**shared, num_leaves=8, min_data_in_leaf=40, feature_fraction=1.0, bagging_fraction=1.0, lambda_l2=1.0),
}
out = {}
for m, ref in refs.items():
    ours = fm.fit(m, X, y, seed=3, params=fm.DEFAULTS[m])
    direct = t.fit(ref, X, y, profile="lite")
    half = t.fit(ref, X[::2], y[::2], profile="lite")
    fewer = t.fit(type(ref).model_validate({**ref.model_dump(), "scale_pos_weight": None}), X, y, profile="lite")
    digest = lambda model: t.prediction_digest(t.predict(model, X, profile="lite"))
    data = fm.to_bytes(m, ours)
    again = fm.to_bytes(m, fm.fit(m, X, y, seed=3, params=fm.DEFAULTS[m]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / fm.MODEL_FILES[m][0]
        path.write_bytes(data)
        scorer = fm.load_scorer(m, path, digest=t.model_digest(path))
        unpinned = fm.load_scorer(m, path)  # untrusted: probed in a sacrificial child first
        reloaded = scorer.score(X)
        reloaded_unpinned = unpinned.score(X)
    out[m] = {
        "same_as_direct": digest(ours) == digest(direct),
        "differs_from_half_rows": digest(ours) != digest(half),
        "differs_without_class_weight": digest(ours) != digest(fewer),
        "bytes_deterministic": data == again,
        "file_scores_equal_model": bool(np.array_equal(reloaded, t.predict(ours, X, profile="lite"))),
        "unpinned_equal": bool(np.array_equal(reloaded, reloaded_unpinned)),
        "n_bytes": len(data),
        "info": fm.fit_info(m, ours, y),
        "spw": neg / pos,
    }
    try:
        fm.load_scorer(m, path.with_name("missing" + path.suffix), digest="sha256:" + "0" * 64)
        out[m]["missing_file"] = "loaded"
    except Exception as exc:
        out[m]["missing_file"] = type(exc).__name__
print("RESULT " + json.dumps(out))
"""


@pytest.mark.parametrize("model", BOOSTERS)
def test_the_fraud_booster_is_fitted_on_every_row_and_feature_with_the_class_weight_and_saved_exactly(
    model: str,
) -> None:
    out = _result(_run(FIT_PARITY, timeout=600))[model]
    assert out["same_as_direct"] is True  # models.fit == M01's tabular.fit with the documented parameters
    assert out["differs_from_half_rows"] is True  # ... so a fit on fewer rows would have been noticed
    assert out["differs_without_class_weight"] is True  # ... and so would a missing class weight
    assert out["bytes_deterministic"] is True  # the same fit gives the same file bytes (stable digests)
    assert out["file_scores_equal_model"] is True and out["unpinned_equal"] is True
    assert out["info"]["library"] == model and out["info"]["library_version"] == importlib.metadata.version(
        model
    )
    assert out["info"]["balanced_scale_pos_weight"] == pytest.approx(out["spw"])
    assert (
        out["missing_file"] == "ModelFormatError"
    )  # a missing or unpinned-wrong file is refused, not loaded


# ----------------------------------------------------------------------------- boosters and torch never share a process

NO_BOOSTER_IMPORT = r"""
import json, sys
import mlops_factory.cases.fraud_demo
import mlops_factory.cases.fraud_demo.models, mlops_factory.cases.fraud_demo.pipeline, mlops_factory.cases.fraud_demo.predictor
import mlops_factory.cases.fraud_demo.candidate, mlops_factory.cases.fraud_demo.evaldata, mlops_factory.cases.fraud_demo.devmetrics
import mlops_factory.serving.loader, mlops_factory.lineage.freeze, mlops_factory.lineage.graph
import mlops_factory.pipelines.stage
before = sorted(m for m in ("xgboost", "lightgbm", "torch", "mlops_factory.tabular") if m in sys.modules)
from mlops_factory.cli.main import app
try:
    app(["--help"], standalone_mode=False)
except SystemExit:
    pass
after = sorted(m for m in ("xgboost", "lightgbm", "torch", "mlops_factory.tabular") if m in sys.modules)
print("RESULT " + json.dumps({"after_imports": before, "after_cli_help": after}))
"""


def test_importing_the_fraud_package_and_the_cli_help_never_imports_a_booster_or_torch() -> None:
    out = _result(_run(NO_BOOSTER_IMPORT, timeout=300))
    assert out["after_imports"] == [] and out["after_cli_help"] == []


V1_FLOW = r"""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np
from mlops_factory.testing import fraud_demo as fx
from mlops_factory.cases.fraud_demo import pipeline as fp, MODELS
from mlops_factory.cases.fraud_demo.candidate import freeze_candidate
from mlops_factory.serving.loader import load_predictor
from mlops_factory.paths import FactoryPaths

root = fx.make_project(Path(tempfile.mkdtemp(prefix="m02-v1-")), boosters=True)
fx.stage_inputs(root)
params = fx.params(root)
for name in ("xgboost", "lightgbm"):
    params["train"].pop(name)  # what an in-process caller passes: no booster section
store = fx.local_store(root)
docs = fp.train(root, fx.work(root), params, tracking=store)
written = fp.predict_dev(root, fx.work(root), params)
fc = freeze_candidate(root, "hgb", store, request_id="r", budget_reservation_id="b")
ids, records = fx.dev_requests(root, np.arange(8))
preds = load_predictor(FactoryPaths(root), fc.digest).predictor.predict(records)
mods = sorted(m for m in ("xgboost", "lightgbm", "torch", "mlops_factory.tabular") if m in sys.modules)
print("RESULT " + json.dumps({"trained": sorted(docs), "predicted": sorted(written), "n": len(preds), "modules": mods,
    "work": sorted(p.name for p in (fx.work(root) / "model").iterdir() if p.is_dir())}))
"""


def test_the_v1_flow_without_booster_sections_trains_only_the_m5_models_and_imports_no_booster() -> None:
    out = _result(_run(V1_FLOW, timeout=900))
    assert out["trained"] == sorted(MODELS) and out["predicted"] == sorted(MODELS)
    assert out["work"] == sorted(MODELS)  # no booster directory was written
    assert out["n"] == 8
    assert out["modules"] == []  # xgboost, lightgbm, torch and the tabular package stayed out


GUARD_AFTER = r"""
import importlib.util, json, sys
import mlops_factory.tabular as t
out = {"torch_in_modules_before": "torch" in sys.modules}
try:
    import torch
    out["import"] = "imported"
except ImportError as exc:  # the explicit refusal is an ImportError: optional-torch code degrades
    out["import"] = "ImportError"
    out["is_tabular_error"] = isinstance(exc, t.TabularProcessError)
    out["reason"] = exc.reason
    out["remedy"] = exc.remedy
    out["name"] = exc.name
    out["message"] = str(exc)
out["torch_in_modules_after"] = "torch" in sys.modules
try:
    import torch.nn
    out["submodule"] = "imported"
except ImportError as exc:
    out["submodule"] = exc.reason
out["find_spec_ok"] = importlib.util.find_spec("torch") is not None  # availability probes do not raise
try:
    import torch as maybe
    HAS = True
except ImportError:
    HAS = False  # the usual optional-dependency idiom degrades
out["optional_idiom_has_torch"] = HAS
out["boosters_loaded"] = all(m in sys.modules for m in ("xgboost", "lightgbm"))
print("RESULT " + json.dumps(out))
"""


def test_torch_imported_after_a_booster_is_refused_explicitly_not_a_later_crash() -> None:
    out = _result(_run(GUARD_AFTER, timeout=300))
    assert out["boosters_loaded"] is True and out["torch_in_modules_before"] is False
    assert out["import"] == "ImportError" and out["is_tabular_error"] is True
    assert out["reason"] == "torch_after_booster" and out["name"] == "torch"
    assert "OpenMP" in out["remedy"] and "separate processes" in out["remedy"]
    assert "xgboost/lightgbm are imported" in out["message"] and "SIGSEGV" in out["message"]
    assert out["torch_in_modules_after"] is False  # nothing half-imported is left behind
    assert out["submodule"] == "torch_after_booster"
    assert out["find_spec_ok"] is True and out["optional_idiom_has_torch"] is False


GUARD_FIRST = r"""
import json, sys
import torch  # torch first: using a booster afterwards crashes the process (M01)
import mlops_factory.tabular as t
import numpy as np
out = {"blocker_installed": any(type(f).__name__ == "_TorchBlocker" for f in sys.meta_path)}
for label, call in {
    "fit": lambda: t.fit(t.XGBoostParams(), np.zeros((4, 2)), np.array([0, 1, 0, 1]), profile="lite"),
    "ensure": t.ensure_safe_process,
}.items():
    try:
        call()
        out[label] = "no refusal"
    except t.TabularProcessError as exc:
        out[label] = {"reason": exc.reason, "remedy": exc.remedy}
print("RESULT " + json.dumps(out))
"""


@needs_torch
def test_torch_first_keeps_the_booster_refusal_and_installs_no_blocker() -> None:
    out = _result(_run(GUARD_FIRST, timeout=300))
    assert out["blocker_installed"] is False  # torch is already in: nothing to block, the use is refused
    for label in ("fit", "ensure"):
        assert out[label]["reason"] == "torch_before_booster"
        assert "never imported torch" in out[label]["remedy"] or "before torch" in out[label]["remedy"]


NO_BOOSTER_TORCH_OK = r"""
import json, sys
import mlops_factory.cases.fraud_demo, mlops_factory.serving.loader  # the fraud package and the loader, no booster
import torch  # works: no booster library was imported
x = torch.ones(8, 8, requires_grad=True)
torch.set_num_threads(2)
float((x @ x).sum())
print("RESULT " + json.dumps({"torch": True, "boosters": sorted(m for m in ("xgboost", "lightgbm") if m in sys.modules)}))
"""


@needs_torch
def test_a_process_that_imported_the_fraud_package_can_still_use_torch() -> None:
    out = _result(_run(NO_BOOSTER_TORCH_OK, timeout=300))
    assert out == {"torch": True, "boosters": []}


# ----------------------------------------------------------------------------- verifying a v2 never imports a booster

VERIFY_PURE = r"""
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1]); digest = sys.argv[2]
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
from mlops_factory.paths import FactoryPaths
from mlops_factory.lineage.freeze import (
    FreezeRefused, check_artifact_file, load_candidate_any, require_intact_any, verify_candidate_any,
)
from mlops_factory.serving.loader import verified_bundle
paths = FactoryPaths(root)
seen = lambda: sorted(m for m in ("xgboost", "lightgbm", "torch", "mlops_factory.tabular") if m in sys.modules)
out = {}
out["verify_ok"] = verify_candidate_any(paths, digest, data=True).ok
out["require_type"] = type(require_intact_any(paths, digest)).__name__
out["loader_integrity_step"] = type(verified_bundle(paths, digest)[0]).__name__  # what load_predictor runs first
out["after_verify"] = seen()
# the file checks still refuse, with the stand-alone format module
bad = Path(sys.argv[3]); bad.write_bytes(b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00\x8c\x01x\x94.")
for loader, name in (("xgboost_ubj", "model.ubj"), ("lightgbm_text", "model.txt")):
    target = bad.with_name(name); target.write_bytes(bad.read_bytes())
    try:
        check_artifact_file(target, loader)
        out[loader] = "accepted"
    except FreezeRefused as exc:
        out[loader] = exc.reason
good = next((root / ".factory" / "objects").rglob("model.ubj"))
out["good_file"] = check_artifact_file(good, "xgboost_ubj")
out["after_checks"] = seen()
try:
    import torch
    out["torch"] = "imported"
except ModuleNotFoundError:
    out["torch"] = "refused"
print("RESULT " + json.dumps(out))
"""


@needs_torch
def test_verifying_a_v2_candidate_imports_no_booster_and_leaves_torch_usable(
    flow: Flow, project_copy: Path, tmp_path: Path
) -> None:
    out = _result(_run(VERIFY_PURE, str(project_copy), flow.digest("xgboost"), str(tmp_path / "bad.bin")))
    assert out["verify_ok"] is True and out["require_type"] == "CandidateManifestV2"
    assert out["loader_integrity_step"] == "CandidateManifestV2"
    assert out["after_verify"] == [] and out["after_checks"] == []  # no xgboost, lightgbm, torch or tabular
    assert out["xgboost_ubj"] == out["lightgbm_text"] == "disallowed_file"  # the checks still refuse pickle
    assert out["good_file"] == []
    assert out["torch"] == "imported"  # nothing installed a guard: torch still imports after a verification


# ----------------------------------------------------------------------------- pipeline provenance is checked

PROVENANCE = (
    PROV
    + r"""
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
from mlops_factory.testing import fraud_demo as fx
from mlops_factory.cases.fraud_demo import candidate as cand
from mlops_factory.contracts.manifests import CandidateTuningRef, PipelineProvenance
from mlops_factory.lineage.freeze import FreezeRefused

store = fx.local_store(root)
real = real_provenance(root)
D = lambda c: "sha256:" + c * 64


def forged(**kw):
    doc = real.model_dump()
    doc.update(kw)
    return PipelineProvenance.model_validate(doc)


def attempt(label, prov, **extra):
    n = len(store.client.search_model_versions("name='fraud_demo-xgboost'"))
    try:
        fc = cand.freeze_candidate(root, "xgboost", store, request_id="r", budget_reservation_id="b", pipeline=prov, **extra)
        out[label] = {"frozen": fc.digest}
    except FreezeRefused as exc:
        out[label] = {"reason": exc.reason, "detail": exc.detail[:300]}
    out[label]["registered_after"] = len(store.client.search_model_versions("name='fraud_demo-xgboost'")) - n


out = {}
keys = dict(real.stage_cache_keys)
attempt("forged_code_digest", forged(code_digest=D("3")))
attempt("forged_train_key", forged(stage_cache_keys={**keys, "train": D("1")}))
attempt("forged_predict_dev_key", forged(stage_cache_keys={**keys, "predict_dev": D("2")}))
attempt("unknown_stage", forged(stage_cache_keys={**keys, "bogus": D("4")}))
attempt("no_train_key", forged(stage_cache_keys={"predict_dev": keys["predict_dev"]}))
attempt("tuning_reference", real, tuning=CandidateTuningRef(study_digest=D("5"), trial_number=0))
attempt("genuine_other_workflow", forged(workflow_id="synthetic-other-workflow"))
# the project's code moves on after the provenance was recorded: the same object is now stale
models_py = root / "src" / "mlops_factory" / "cases" / "fraud_demo" / "models.py"
models_py.write_text(models_py.read_text() + "\n# the code changed\n")
attempt("stale_after_code_change", real)
print("RESULT " + json.dumps(out))
"""
)


def test_a_forged_or_stale_pipeline_provenance_is_refused_before_anything_is_registered(
    flow: Flow, project_copy: Path
) -> None:
    out = _result(_run(PROVENANCE, str(project_copy)))
    for label in (
        "forged_code_digest",
        "forged_train_key",
        "forged_predict_dev_key",
        "unknown_stage",
        "no_train_key",
        "stale_after_code_change",
    ):
        assert out[label]["reason"] == "provenance_mismatch", (label, out[label])
        assert out[label]["registered_after"] == 0  # refused before the model registry was touched
    assert "code_digest" in out["forged_code_digest"]["detail"]
    assert "stage_cache_keys[train]" in out["forged_train_key"]["detail"]
    assert "stage_cache_keys[predict_dev]" in out["forged_predict_dev_key"]["detail"]
    assert "bogus" in out["unknown_stage"]["detail"] and "`train`" in out["no_train_key"]["detail"]
    assert "code_digest" in out["stale_after_code_change"]["detail"]
    assert out["tuning_reference"]["reason"] == "tuning_not_available_until_n02"
    assert out["tuning_reference"]["registered_after"] == 0
    # what the workflow would really record is accepted (its own id is not checkable here)
    assert out["genuine_other_workflow"].get("frozen", "").startswith("sha256:")


# ----------------------------------------------------------------------------- explanations of a v2 are refused first

EXPLAIN_V2 = r"""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
if sys.argv[3] == "torch_first":
    import torch
root = Path(sys.argv[1]); digest = sys.argv[2]
os.environ.update({"FACTORY_PROJECT_ROOT": str(root), "FACTORY_PROFILE": "lite", "OMP_NUM_THREADS": "1"})
from mlops_factory.paths import FactoryPaths
from mlops_factory.approval.review import ExplainCommandError, explain_local_command, explain_report_command
from mlops_factory.explain.report import V2_UNSUPPORTED, build_report, explain_local
from mlops_factory.explain.scoring import ExplanationError
from mlops_factory.lineage.freeze import load_candidate_any
from mlops_factory.serving.explain import UnavailableExplainer, explainer_for
paths = FactoryPaths(root)
out = {"V2": V2_UNSUPPORTED}
for label, call in {
    "build_report": lambda: build_report(paths, digest),
    "explain_local": lambda: explain_local(paths, digest, []),
}.items():
    try:
        call()
        out[label] = "explained"
    except ExplanationError as exc:
        out[label] = str(exc)
try:
    explain_report_command(paths, digest)
    out["command"] = "explained"
except ExplainCommandError as exc:
    out["command"] = [exc.code, exc.message]
loaded = SimpleNamespace(predictor=SimpleNamespace(info=SimpleNamespace(case="fraud_demo")), manifest=load_candidate_any(paths, digest))
ex = explainer_for(paths, loaded)
out["online"] = [type(ex).__name__, getattr(ex, "reason", "")]
out["modules"] = sorted(m for m in ("xgboost", "lightgbm", "mlops_factory.tabular") if m in sys.modules)
print("RESULT " + json.dumps(out))
"""


@pytest.mark.parametrize("order", ["plain", "torch_first"])
def test_a_v2_candidate_is_refused_by_every_explanation_path_before_anything_is_loaded(
    flow: Flow, project_copy: Path, order: str
) -> None:
    if order == "torch_first" and importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed here")
    out = _result(_run(EXPLAIN_V2, str(project_copy), flow.digest("lightgbm"), order))
    assert out["build_report"] == out["explain_local"] == out["V2"]  # the explicit error, nothing loaded
    assert out["command"][0] == "explanation_refused" and out["V2"][:40] in out["command"][1]
    assert out["online"][0] == "UnavailableExplainer" and "candidate.v2" in out["online"][1]
    assert out["modules"] == []  # no predictor, no booster was loaded to find out


# ----------------------------------------------------------------------------- the guard's errors

GUARD_ERRORS = r"""
import copy, json, pickle, sys
import mlops_factory.tabular as t
from mlops_factory.tabular.formats import ModelFormatError
errors = [t.TabularUnavailable("group_missing", "uv sync --group tabular", "d"), t.TabularProcessError("x", "r", "d"),
          t.TorchAfterBooster(), ModelFormatError("corrupt", "bad")]
out = {}
for e in errors:
    for how, f in (("copy", copy.copy), ("deepcopy", copy.deepcopy), ("pickle", lambda x: pickle.loads(pickle.dumps(x)))):
        c = f(e)
        out[f"{type(e).__name__}.{how}"] = [type(c) is type(e), str(c) == str(e), getattr(c, "reason", None) == getattr(e, "reason", None)]
try:
    import torch
except ModuleNotFoundError as exc:  # the usual optional-dependency idiom that names the narrower class
    out["module_not_found"] = [exc.name, type(exc).__name__, isinstance(exc, ImportError), exc.reason]
try:
    import torch as other
    out["idiom"] = "imported"
except ModuleNotFoundError:
    out["idiom"] = "degraded"
print("RESULT " + json.dumps(out))
"""


def test_the_guard_errors_are_copy_and_pickle_safe_and_satisfy_the_module_not_found_idiom() -> None:
    out = _result(_run(GUARD_ERRORS, timeout=300))
    for key, value in out.items():
        if "." in key:
            assert value == [True, True, True], key
    assert out["module_not_found"] == ["torch", "TorchAfterBooster", True, "torch_after_booster"]
    assert out["idiom"] == "degraded"


LATE_OPENMP_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import sklearn.ensemble
from threadpoolctl import threadpool_info
from mlops_factory.cases.fraud_demo import models

def openmp():
    return sorted(i["num_threads"] for i in threadpool_info() if i["user_api"] == "openmp")

with models.one_thread():  # the first use, before the boosters' OpenMP runtimes are loaded
    pass
try:
    import lightgbm, xgboost  # noqa: F401  (loads their libomp after the first limiter was created)
except ModuleNotFoundError as exc:
    print("RESULT " + json.dumps({"missing": exc.name}))
    sys.exit(0)
before = openmp()
with models.one_thread():
    inside = openmp()
after = openmp()
print("RESULT " + json.dumps({"before": before, "inside": inside, "after": after}))
"""


def test_one_thread_limits_an_openmp_runtime_loaded_after_its_first_use() -> None:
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
    out = _result(proc)
    if "missing" in out:  # the pytest process may not even look for them (tests/conftest.py tripwire)
        pytest.skip(f"the tabular dependency group is not synced here ({out['missing']} is missing)")
    if (
        len(out["before"]) < 2
    ):  # one runtime cannot show a late-loaded one: the old cached controller passes too
        pytest.skip(
            f"fewer than two OpenMP runtimes after importing lightgbm and xgboost here: {out['before']}"
        )
    assert out["inside"] == [1] * len(out["inside"]), out
    assert out["after"] == out["before"], out
