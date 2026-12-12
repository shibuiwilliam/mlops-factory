"""S03: batch inference — job key and chunk states, atomic publishing, failed rows and the
tolerance of the deployment contract, and equality with online serving; plus the regression
tests of the S03 review (publishing invariant, strict output types, cancel, code digest, output
schema, checkpoint cleanup, error codes).

Model-dependent tests use a temporary copy of one trained anomaly project (synthetic fixture
readings: structure checks only, never performance evidence). One template is trained per test
session and shared by the xdist workers; every test copies it. Tests of the job protocol itself
use `BatchToy` (a ToyPredictor test double, no model) through a patched `run.load_predictor`, in
process or in a small launcher subprocess. Crashes are injected in real subprocesses
(`FACTORY_CRASH_AT`, `os._exit(137)`).
"""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from mlops_factory.batch import run as run_mod
from mlops_factory.batch.job import (
    BatchInProgress,
    BatchIntegrityError,
    BatchRequestError,
    BatchStore,
    load_job,
    plan_job,
    read_input,
)
from mlops_factory.batch.run import (
    cancel_batch,
    checkpoint_dir,
    describe_job,
    published_dir,
    rejected_dir,
    run_batch,
    verify_published,
)
from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.contracts.registry import load_document
from mlops_factory.interfaces.batch import BatchRequest, BatchResult, resolve_runner
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.loader import LoadedCandidate
from mlops_factory.testing import anomaly_demo as anomaly_project

REPO = Path(__file__).resolve().parents[2]

CASE = "anomaly_demo"
ROW_ID = "row_id"
MARKER = "ZZMARKER9"  # a raw input value that must never appear in any batch output
CRASHED = 137


# ----------------------------------------------------------------------------- project


@dataclass(frozen=True)
class Template:
    root: Path
    iforest: str
    baseline: str


@dataclass(frozen=True)
class Project:
    root: Path
    paths: FactoryPaths
    iforest: str
    baseline: str


def _build_template(base: Path) -> Template:
    root = anomaly_project.make_project(base)
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    kw = {"request_id": "req-s03", "budget_reservation_id": "res-s03"}
    iforest = freeze_candidate(root, "iforest", store, **kw).digest
    baseline = freeze_candidate(root, "baseline", store, **kw).digest
    return Template(root, iforest, baseline)


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    """One trained project per session: under xdist the workers share it (built once, under a lock)."""
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if not run_id:
        return _build_template(tmp_path_factory.mktemp("s03"))
    shared = tmp_path_factory.getbasetemp().parent / f"s03-template-{run_id}"
    shared.mkdir(exist_ok=True)
    with (shared / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = shared / "template.json"
        if marker.is_file():
            doc = json.loads(marker.read_text())
            return Template(Path(doc["root"]), doc["iforest"], doc["baseline"])
        t = _build_template(shared / "build")
        marker.write_text(json.dumps({"root": str(t.root), "iforest": t.iforest, "baseline": t.baseline}))
        return t


@pytest.fixture()
def project(template: Template, tmp_path: Path) -> Project:
    root = tmp_path / "proj"
    shutil.copytree(template.root, root, symlinks=True)
    return Project(root, FactoryPaths(root), template.iforest, template.baseline)


# ----------------------------------------------------------------------------- helpers


def dev_table(root: Path) -> pa.Table:
    """The dev readings as a batch input: `row_id` + the six contract inputs (120 rows)."""
    t = pq.read_table(FactoryPaths(root).work / CASE / "features" / "dev.parquet")
    return t.select([ROW_ID, *ft.INPUT_COLUMNS])


def with_bad_rows(table: pa.Table) -> tuple[pa.Table, dict[str, list[dict[str, str]]]]:
    """Three rows the anomaly Predictor rejects, and the failed-row entries expected for them."""
    rows = table.to_pylist()
    rows[3][ft.TYPE_COLUMN] = MARKER  # unknown category
    rows[40]["Torque [Nm]"] = float("nan")  # not finite
    rows[77]["Tool wear [min]"] = None  # missing value
    expected = {
        rows[3][ROW_ID]: [{"field": "Type", "code": "unknown_category"}],
        rows[40][ROW_ID]: [{"field": "Torque [Nm]", "code": "not_finite_number"}],
        rows[77][ROW_ID]: [{"field": "Tool wear [min]", "code": "missing_value"}],
    }
    return pa.Table.from_pylist(rows, schema=table.schema), expected


def write(path: Path, table: pa.Table) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def run(p: Project, inp: Path, candidate: str | None = None, **kw: Any) -> BatchResult:
    return run_batch(p.paths, BatchRequest(case=CASE, candidate=candidate or p.iforest, input_path=inp, **kw))


def set_tolerance(root: Path, rate: float) -> str:
    """A new deployment contract version in the temporary project (as its owner would write it)."""
    p = root / "contracts" / "cases" / CASE / "deployment.yaml"
    data = yaml.safe_load(p.read_text())
    data["batch_max_failed_row_rate"] = rate
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return load_document(p).content_digest()


@contextmanager
def db(paths: FactoryPaths) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def jobs(paths: FactoryPaths) -> list[dict[str, Any]]:
    with db(paths) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM batch_jobs ORDER BY created_at")]


def chunks(paths: FactoryPaths, key: str) -> list[dict[str, Any]]:
    with db(paths) as conn:
        q = "SELECT * FROM batch_chunks WHERE job_key=? ORDER BY chunk_index"
        return [dict(r) for r in conn.execute(q, (key,))]


def event_kinds(paths: FactoryPaths, key: str) -> list[tuple[str, int | None]]:
    with db(paths) as conn:
        q = "SELECT kind, chunk_index FROM batch_events WHERE job_key=? ORDER BY seq"
        return [(r["kind"], r["chunk_index"]) for r in conn.execute(q, (key,))]


def ledger_text(paths: FactoryPaths) -> str:
    """Every value of the batch tables, as text (to look for raw input values)."""
    with db(paths) as conn:
        out = []
        for table in ("batch_jobs", "batch_chunks", "batch_events"):
            out += [json.dumps(dict(r), default=str) for r in conn.execute(f"SELECT * FROM {table}")]
    return "\n".join(out)


def published_files(paths: FactoryPaths) -> set[str]:
    base = paths.reports / "batch"
    return {p.relative_to(base).as_posix() for p in base.rglob("*")} if base.exists() else set()


def complete_looking(paths: FactoryPaths) -> list[Path]:
    """Every manifest.json under reports/ outside a staging directory."""
    return [f for f in paths.reports.rglob("manifest.json") if not f.parent.name.startswith(".")]


# ----------------------------------------------------------------------------- toy jobs (no model)

TOY_CAND = "sha256:" + "a1" * 32
TOY_BUNDLE = "sha256:" + "b2" * 32
TOY_OUTPUT = {"fields": [{"name": "score", "dtype": "float"}, {"name": "positive", "dtype": "bool"}]}
TOY_MODULE = """
\"\"\"S03 test double: ToyPredictor whose predict a test can wrap (HOOKS["predict"]); no model.\"\"\"
from mlops_factory.interfaces.predictor import ToyPredictor

HOOKS = {}


class BatchToy(ToyPredictor):
    def predict(self, records):
        hook = HOOKS.get("predict")
        if hook is None:
            return super().predict(records)
        return hook(records, lambda recs: ToyPredictor.predict(self, recs))
"""
TOY_LAUNCHER = """
\"\"\"Test-only: run_batch with BatchToy (S03 crash runs). argv: moddir root input rows cancel_x\"\"\"
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import batch_toy
import mlops_factory.batch.run as R
from mlops_factory.interfaces.batch import BatchRequest
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.loader import LoadedCandidate

root, inp, rows, cancel_x = Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
paths = FactoryPaths(root)
pred = batch_toy.BatchToy(candidate="@CAND@")
R.load_predictor = lambda p, c, **kw: LoadedCandidate(
    candidate=c, object_digest="@BUNDLE@", bundle_dir=root / "bundle", manifest=None, predictor=pred,
    warmed=True,
)
if cancel_x != "-":
    def hook(records, base):  # a live owner accepts a cancel while it scores this record
        if any(r["x"] == float(cancel_x) for r in records):
            with sqlite3.connect(paths.control_db) as conn:
                (key,) = conn.execute("SELECT job_key FROM batch_jobs WHERE state='running'").fetchone()
            print("cancel:", R.cancel_batch(paths, key), flush=True)
        return base(records)
    batch_toy.HOOKS["predict"] = hook
request = BatchRequest(case="anomaly_demo", candidate="@CAND@", input_path=inp, chunk_rows=rows)
print(R.run_batch(paths, request))
""".replace("@CAND@", TOY_CAND).replace("@BUNDLE@", TOY_BUNDLE)


def _import_file(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def toy_modules(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any, Any]:
    """The BatchToy module (also imported by the launcher, same file content -> same code digest)
    and a v2 that differs only by a comment (other code -> another code digest)."""
    d = tmp_path_factory.mktemp("batch-toy")
    (d / "batch_toy.py").write_text(TOY_MODULE)
    (d / "batch_toy_v2.py").write_text(TOY_MODULE + "\n# v2: the same behaviour, other code\n")
    (d / "toy_launcher.py").write_text(TOY_LAUNCHER)
    return (
        d,
        _import_file("batch_toy", d / "batch_toy.py"),
        _import_file("batch_toy_v2", d / "batch_toy_v2.py"),
    )


@dataclass
class Toy:
    root: Path
    paths: FactoryPaths
    bundle: Path
    moddir: Path
    module: Any
    holder: dict[str, Any]

    def input(self, n: int = 12, name: str = "in.parquet", y: float = 1.0, **columns: list[Any]) -> Path:
        data: dict[str, Any] = {ROW_ID: [f"r{i:03d}" for i in range(n)], "x": [float(i) for i in range(n)]}
        data["y"] = [y] * n
        data.update(columns)
        return write(self.root / "inputs" / name, pa.table(data))

    def run(self, inp: Path, chunk_rows: int = 4) -> BatchResult:
        return run_batch(
            self.paths, BatchRequest(case=CASE, candidate=TOY_CAND, input_path=inp, chunk_rows=chunk_rows)
        )

    def crash(
        self, inp: Path, crash_at: str, chunk_rows: int = 4, cancel_x: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        cmd = [
            sys.executable,
            str(self.moddir / "toy_launcher.py"),
            str(self.moddir),
            str(self.root),
            str(inp),
        ]
        cmd += [str(chunk_rows), "-" if cancel_x is None else str(cancel_x)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")}
        env["FACTORY_CRASH_AT"] = crash_at
        r = subprocess.run(cmd, env=env, cwd=self.root, capture_output=True, text=True, timeout=300)
        assert r.returncode == CRASHED, r.stdout[-1000:] + r.stderr[-2000:]
        return r

    def set_output_schema(self, doc: Any) -> None:
        p = self.bundle / "schema" / "output.json"
        p.write_text(doc if isinstance(doc, str) else json.dumps(doc))

    def job(self, key: str) -> dict[str, Any]:
        return next(j for j in jobs(self.paths) if j["job_key"] == key)


@pytest.fixture()
def toy(tmp_path: Path, toy_modules: tuple[Path, Any, Any], monkeypatch: pytest.MonkeyPatch) -> Iterator[Toy]:
    moddir, module, _v2 = toy_modules
    root = tmp_path / "toy"
    shutil.copytree(REPO / "contracts" / "cases" / CASE, root / "contracts" / "cases" / CASE)
    bundle = root / "bundle"
    (bundle / "schema").mkdir(parents=True)
    (bundle / "schema" / "input.json").write_text(json.dumps({"fields": [{"name": "x"}, {"name": "y"}]}))
    (bundle / "schema" / "output.json").write_text(json.dumps(TOY_OUTPUT))
    holder: dict[str, Any] = {"predictor": module.BatchToy(candidate=TOY_CAND)}

    def fake_load(paths: FactoryPaths, candidate: str, **kw: Any) -> LoadedCandidate:
        return LoadedCandidate(
            candidate=candidate,
            object_digest=TOY_BUNDLE,
            bundle_dir=bundle,
            manifest=None,  # type: ignore[arg-type]
            predictor=holder["predictor"],
            warmed=True,
        )

    monkeypatch.setattr(run_mod, "load_predictor", fake_load)
    module.HOOKS.clear()
    yield Toy(root, FactoryPaths(root), bundle, moddir, module, holder)
    module.HOOKS.clear()


# ----------------------------------------------------------------------------- S03-S1


def test_job_key_and_chunk_state(project: Project, tmp_path: Path) -> None:
    p = project
    table = dev_table(p.root)
    ids = table.column(ROW_ID).to_pylist()
    assert len(ids) == 120
    inp = write(tmp_path / "in" / "a.parquet", table)

    first = run(p, inp, chunk_rows=25)
    assert first.state == "completed" and not first.resumed
    assert first.job_key.startswith("bj-") and len(first.job_key) == 3 + 64
    assert (first.rows, first.failed_rows) == (120, 0)

    # one job row, one chunk row per 25 input rows in file order, each committed once
    (job,) = jobs(p.paths)
    assert (job["job_key"], job["state"]) == (first.job_key, "completed")
    assert (job["n_rows"], job["n_chunks"]) == (120, 5)
    assert job["input_digest"] == digest_file(inp) and job["candidate"] == p.iforest
    rows = chunks(p.paths, first.job_key)
    assert [(c["chunk_index"], c["first_row"], c["n_rows"]) for c in rows] == [
        (0, 0, 25),
        (1, 25, 25),
        (2, 50, 25),
        (3, 75, 25),
        (4, 100, 20),
    ]
    for c in rows:
        assert c["state"] == "committed" and c["attempts"] == 1
        assert c["row_ids_digest"] == digest_json(ids[c["first_row"] : c["first_row"] + c["n_rows"]])
        assert c["scored_rows"] == c["n_rows"] and c["failed_rows"] == 0
    # the published output keeps the input's row ids, once each, in input order
    assert first.output_manifest is not None
    manifest = json.loads(first.output_manifest.read_text())
    out = pq.read_table(first.output_manifest.parent / manifest["output_file"])
    assert out.column(ROW_ID).to_pylist() == ids
    assert manifest["chunk_digests"] == [c["output_digest"] for c in rows]

    # the same request (same bytes at another path, via the shared interface) is the same job:
    # nothing is recomputed and no second job appears
    copy = write(tmp_path / "elsewhere" / "copy.parquet", table)
    assert digest_file(copy) == digest_file(inp)
    request = BatchRequest(case=CASE, candidate=p.iforest, input_path=copy, chunk_rows=25)
    again = resolve_runner()(p.paths, request)
    assert again.job_key == first.job_key and again.state == "completed" and not again.resumed
    assert again.output_manifest == first.output_manifest
    assert len(jobs(p.paths)) == 1
    assert [c["attempts"] for c in chunks(p.paths, first.job_key)] == [1] * 5
    assert [k for k, _ in event_kinds(p.paths, first.job_key)].count("chunk_started") == 5

    # any change of input content, candidate, release or chunking names another job
    other_input = write(tmp_path / "in" / "b.parquet", table.slice(0, 119))
    keys = {
        first.job_key,
        run(p, inp, chunk_rows=40).job_key,
        run(p, inp, candidate=p.baseline, chunk_rows=25).job_key,
        run(p, other_input, chunk_rows=25).job_key,
    }
    assert len(keys) == 4 and len(jobs(p.paths)) == 4
    assert {j["state"] for j in jobs(p.paths)} == {"completed"}
    # a release id must name a recorded release of the candidate (S05-S9; tests/integration/test_release.py)
    with pytest.raises(BatchRequestError, match="not a recorded release"):
        run(p, inp, chunk_rows=25, release_id="rel-batch-test")

    # row ids are checked before anything starts: no job is created for a bad input
    dup = table.set_column(0, ROW_ID, pa.array(["r1"] * 60 + [f"r{i}" for i in range(60)]))
    nulls = table.set_column(0, ROW_ID, pa.array([None, *ids[1:]], pa.string()))
    ints = table.set_column(0, ROW_ID, pa.array(list(range(120)), pa.int64()))
    empty = table.set_column(0, ROW_ID, pa.array(["", *ids[1:]]))
    bad_inputs = {
        "duplicate": dup,
        "null": nulls,
        "not a string": ints,
        "empty": empty,
        "missing": table.drop_columns([ROW_ID]),
        "no rows": table.slice(0, 0),
    }
    for name, bad in bad_inputs.items():
        with pytest.raises(BatchRequestError):
            run(p, write(tmp_path / "bad" / f"{name}.parquet", bad), chunk_rows=25)
    with pytest.raises(BatchRequestError):
        run(p, inp, chunk_rows=0)
    with pytest.raises(BatchRequestError):
        run(p, inp, candidate="iforest@champion")
    with pytest.raises(BatchRequestError):
        run(p, inp, release_id="Not An Identifier")
    assert len(jobs(p.paths)) == 4


# ----------------------------------------------------------------------------- S03-S2


@pytest.mark.timeout(900)
def test_only_complete_outputs_are_published(toy: Toy) -> None:
    inp = toy.input(12)

    # killed with everything staged, before the ledger decided: nothing looks complete
    toy.crash(inp, "batch_before_publish")
    (job,) = jobs(toy.paths)
    key = job["job_key"]
    pub = published_dir(toy.paths, key)
    assert job["state"] == "running" and job["manifest_digest"] is None
    assert not pub.exists() and complete_looking(toy.paths) == []
    staged = published_files(toy.paths)
    assert staged and all(name.startswith(".staging-") for name in staged)
    assert any(name.endswith("/manifest.json") for name in staged)  # it was all staged, not published
    with pytest.raises(BatchIntegrityError):
        verify_published(toy.paths, load_job(toy.paths.control_db, key))  # type: ignore[arg-type]

    done = toy.run(inp)
    assert done.state == "completed" and done.resumed and done.job_key == key
    names = ("manifest.json", "output.parquet", "failed_rows.json")
    assert published_files(toy.paths) == {key} | {f"{key}/{n}" for n in names}
    assert done.output_manifest == pub / "manifest.json" and done.failed_manifest == pub / "failed_rows.json"
    man = verify_published(toy.paths, load_job(toy.paths.control_db, key))  # type: ignore[arg-type]
    assert man.state == "completed" and man.attempts == 2 and (man.rows, man.failed_rows) == (12, 0)
    assert digest_file(pub / "output.parquet") == man.output_digest == toy.job(key)["output_digest"]
    assert toy.job(key)["manifest_digest"] == digest_file(pub / "manifest.json")
    assert [c["attempts"] for c in chunks(toy.paths, key)] == [1, 1, 1]  # committed chunks were reused
    assert not checkpoint_dir(toy.paths, key).exists()

    # killed after the ledger recorded `completed`, before the staged directory was moved into
    # place: the directory appears only for the completed job, at the next settle (here: a cancel,
    # which is too late)
    toy.crash(inp, "batch_after_publish", chunk_rows=6)
    key2 = next(j["job_key"] for j in jobs(toy.paths) if j["job_key"] != key)
    pub2 = published_dir(toy.paths, key2)
    assert toy.job(key2)["state"] == "completed" and not pub2.exists()
    (staging,) = [d for d in pub2.parent.iterdir() if d.name.startswith(f".staging-{key2}-")]
    staged_manifest = (staging / "manifest.json").read_bytes()
    assert digest_file(staging / "manifest.json") == toy.job(key2)["manifest_digest"]
    assert cancel_batch(toy.paths, key2) == "completed"
    assert (pub2 / "manifest.json").read_bytes() == staged_manifest and not staging.exists()
    verify_published(toy.paths, load_job(toy.paths.control_db, key2))  # type: ignore[arg-type]
    again = toy.run(inp, chunk_rows=6)
    assert (
        again.state == "completed" and not again.resumed and again.output_manifest == pub2 / "manifest.json"
    )

    # a job over the tolerance (the anomaly contract allows 0.0) publishes no output, no manifest
    rejected = toy.run(toy.input(12, name="bad.parquet", x=[float("nan")] + [1.0] * 11))
    assert rejected.state == "tolerance_exceeded" and rejected.output_manifest is None
    assert not published_dir(toy.paths, rejected.job_key).exists()
    assert rejected.failed_manifest == rejected_dir(toy.paths, rejected.job_key) / "failed_rows.json"
    assert sorted(p.name for p in rejected_dir(toy.paths, rejected.job_key).iterdir()) == ["failed_rows.json"]
    assert {n.split("/")[0] for n in published_files(toy.paths)} == {key, key2}

    # a published output changed afterwards is reported, never silently republished
    out = pub / "output.parquet"
    data = bytearray(out.read_bytes())
    data[len(data) // 2] ^= 0x01
    out.write_bytes(bytes(data))
    with pytest.raises(BatchIntegrityError):
        toy.run(inp)
    with pytest.raises(BatchIntegrityError):
        verify_published(toy.paths, load_job(toy.paths.control_db, key))  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- S03-S3


def test_failed_rows_manifest_and_tolerance(project: Project, tmp_path: Path) -> None:
    p = project
    bad, expected = with_bad_rows(dev_table(p.root))
    ids = bad.column(ROW_ID).to_pylist()
    inp = write(tmp_path / "bad.parquet", bad)

    # the anomaly contract allows no failed rows (batch_max_failed_row_rate: 0.0)
    strict = run(p, inp, chunk_rows=50)
    assert strict.state == "tolerance_exceeded" and (strict.rows, strict.failed_rows) == (120, 3)
    assert strict.output_manifest is None and strict.failed_manifest is not None
    doc = json.loads(strict.failed_manifest.read_text())
    assert doc["state"] == "tolerance_exceeded" and doc["batch_max_failed_row_rate"] == 0.0
    assert (doc["rows"], doc["failed_rows"]) == (120, 3) and doc["failed_row_rate"] == 3 / 120
    assert {e["row_id"]: e["errors"] for e in doc["entries"]} == expected
    assert [e["row_id"] for e in doc["entries"]] == [i for i in ids if i in expected]  # input order
    assert set(doc["entries"][0]) == {"row_id", "errors"}  # row id and error codes only

    # tolerance boundary, decided by new contract versions: 3/120 = 0.025
    over = set_tolerance(p.root, 0.02)
    exceeded = run(p, inp, chunk_rows=50)
    assert exceeded.state == "tolerance_exceeded" and exceeded.job_key != strict.job_key
    at = set_tolerance(p.root, 0.025)
    ok = run(p, inp, chunk_rows=50)
    assert ok.state == "completed" and (ok.rows, ok.failed_rows) == (120, 3)
    assert len({over, at}) == 2 and len({strict.job_key, exceeded.job_key, ok.job_key}) == 3

    assert ok.output_manifest is not None and ok.failed_manifest is not None
    man = json.loads(ok.output_manifest.read_text())
    assert (man["rows"], man["scored_rows"], man["failed_rows"]) == (120, 117, 3)
    assert man["batch_max_failed_row_rate"] == 0.025 and man["deployment_contract"] == at
    assert digest_file(ok.failed_manifest) == man["failed_rows_digest"]
    failed = json.loads(ok.failed_manifest.read_text())
    assert (
        failed["state"] == "completed" and {e["row_id"]: e["errors"] for e in failed["entries"]} == expected
    )
    out = pq.read_table(ok.output_manifest.parent / "output.parquet")
    assert out.column(ROW_ID).to_pylist() == [i for i in ids if i not in expected]  # no failed row scored
    assert out.column_names == [ROW_ID, "anomaly_score", "threshold", "review_recommended"]

    # raw values never reach the manifests or the ledger
    for f in (strict.failed_manifest, ok.failed_manifest, ok.output_manifest):
        assert MARKER not in f.read_text()
    assert MARKER not in ledger_text(p.paths)


# ----------------------------------------------------------------------------- S03-S5


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(
    client: httpx.Client, proc: subprocess.Popen[bytes], timeout: float = 600.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, f"worker exited early with {proc.returncode}"
        try:
            r = client.get("/readyz")
            if r.status_code == 200:
                body: dict[str, Any] = r.json()
                return body
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise AssertionError("worker did not become ready")


@pytest.mark.timeout(900)
def test_online_and_batch_outputs_match(project: Project, tmp_path: Path) -> None:
    p = project
    table = dev_table(p.root)
    records = table.drop_columns([ROW_ID]).to_pylist()
    ids = table.column(ROW_ID).to_pylist()
    bad_record = dict(records[5], Type=MARKER)

    port = _free_port()
    log = tmp_path / "worker.log"
    cmd = [
        sys.executable,
        "-m",
        "mlops_factory.serving.worker",
        "--candidate",
        p.iforest,
        "--port",
        str(port),
    ]
    with log.open("wb") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "FACTORY_PROJECT_ROOT": str(p.root)}
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120.0) as client:
            ready = _wait_ready(client, proc)
            r = client.post("/v1/predict", json={"records": records}, headers={"Idempotency-Key": "s03-s5"})
            assert r.status_code == 200, r.text
            online = r.json()
            rejected = client.post("/v1/predict", json={"records": [bad_record]})
            assert rejected.status_code == 422
            online_error_fields = {e["field"] for e in rejected.json()["errors"]}
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)

    with db(p.paths) as conn:
        req = dict(
            conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key='s03-s5'").fetchone()
        )
        events = [
            json.loads(r["event_json"]) for r in conn.execute("SELECT event_json FROM prediction_events")
        ]
    ok_events = [e for e in events if e["idempotency_key"] == "s03-s5"]
    assert len(ok_events) == len(records) and req["state"] == "ok"

    # the batch job scores the same candidate as the online worker, chunked differently
    inp = write(tmp_path / "same.parquet", table)
    result = run(p, inp, chunk_rows=32, release_id=None)
    assert result.state == "completed" and result.output_manifest is not None
    man = json.loads(result.output_manifest.read_text())
    out = pq.read_table(result.output_manifest.parent / man["output_file"]).to_pylist()
    assert [o.pop(ROW_ID) for o in out] == ids
    assert out == online["predictions"]  # same Predictor and preprocessing: identical values per record

    # same candidate, model, numeric version, preprocessing, schemas and release
    assert man["candidate"] == online["candidate"] == ready["candidate"] == req["candidate"] == p.iforest
    assert man["model_version"] == online["model_version"] == ready["model_version"] == req["model_version"]
    assert isinstance(man["model_version"], int)
    assert man["model_id"] == ready["model_id"] == req["model_name"]
    assert man["preprocess_version"] == ready["preprocess_version"] == ft.PREPROCESS_VERSION
    assert (man["input_schema"], man["output_schema"]) == (ready["input_schema"], ready["output_schema"])
    assert man["release_id"] is None  # attribution to a release needs a recorded release (S05-S9)
    assert man["model"] == ok_events[0]["model"]  # name, version and artifact (bundle) digest
    assert man["bundle"] == req["bundle"] == req["artifact_digest"]
    assert man["input_digest"] == digest_file(inp)

    # the same validation decides: the record the server rejects is a failed row in batch
    one = pa.Table.from_pylist([{ROW_ID: "x1", **bad_record}], schema=table.schema)
    bad_inp = write(tmp_path / "bad.parquet", one)
    set_tolerance(p.root, 1.0)
    failed = run(p, bad_inp, release_id=None)
    assert failed.state == "completed" and failed.failed_rows == 1 and failed.failed_manifest is not None
    entries = json.loads(failed.failed_manifest.read_text())["entries"]
    assert entries == [{"row_id": "x1", "errors": [{"field": "Type", "code": "unknown_category"}]}]
    assert online_error_fields == {"Type"}
    assert MARKER not in log.read_text() and MARKER not in failed.failed_manifest.read_text()


# ----------------------------------------------------------------------------- extra checks


def test_running_job_is_not_run_twice_and_cancel_publishes_nothing(toy: Toy) -> None:
    """A job owned by a live process within its lease is refused; a cancelled job publishes nothing."""
    inp = toy.input(12)
    contract, rate = run_mod.deployment_policy(toy.paths, CASE)
    pred = toy.holder["predictor"]
    plan = plan_job(
        inp=read_input(inp),
        info=pred.info,
        bundle=TOY_BUNDLE,
        release_id=None,
        chunk_rows=4,
        deployment_contract=contract,
        max_failed_row_rate=rate,
        code_digest=run_mod.code_digest(pred, CASE),
    )
    with BatchStore.open(toy.paths.control_db) as holder:  # this live process holds the job
        claim = holder.claim(plan)
        assert claim.owned and not claim.resumed
        with pytest.raises(BatchInProgress):
            toy.run(inp)
        assert cancel_batch(toy.paths, plan.job_key) == "cancel_requested"
        assert cancel_batch(toy.paths, plan.job_key) == "cancel_requested"  # still pending, same answer
        assert not holder.begin_chunk(plan.job_key, 0)  # the owner stops before its next chunk
        assert holder.finish(plan.job_key, "failed", error="stopping").state == "cancelled"  # cancel wins
    again = toy.run(inp)
    assert again.job_key == plan.job_key and again.state == "cancelled"
    assert again.output_manifest is None and again.failed_manifest is None
    assert not published_dir(toy.paths, plan.job_key).exists()


# ----------------------------------------------------------------------------- S03 review regressions


def test_published_dir_exists_only_for_completed_jobs(toy: Toy, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review 1: reports/batch/<key>/ exists only for a job whose ledger state is completed."""
    inp = toy.input(12)
    original = BatchStore.finish

    def flaky(self: BatchStore, job_key: str, state: Any, **kw: Any) -> Any:
        if state == "completed":  # the ledger update that would complete the job fails (SQLITE_BUSY)
            raise sqlite3.OperationalError("database is locked")
        return original(self, job_key, state, **kw)

    monkeypatch.setattr(BatchStore, "finish", flaky)
    failed = toy.run(inp)
    key = failed.job_key
    assert failed.state == "failed" and failed.output_manifest is None
    assert toy.job(key)["state"] == "failed" and not published_dir(toy.paths, key).exists()
    assert complete_looking(toy.paths) == []
    monkeypatch.setattr(BatchStore, "finish", original)

    # a complete-looking directory (a real published one, copied) for a job that is not completed
    # is moved to the quarantine by a cancel, never adopted or left published
    good = toy.run(toy.input(12, name="good.parquet", y=2.0))
    assert good.state == "completed" and good.output_manifest is not None
    shutil.copytree(good.output_manifest.parent, published_dir(toy.paths, key))
    with pytest.raises(BatchIntegrityError):
        verify_published(toy.paths, load_job(toy.paths.control_db, key))  # type: ignore[arg-type]
    assert cancel_batch(toy.paths, key) == "cancelled"
    assert not published_dir(toy.paths, key).exists()
    quarantined = list((toy.paths.quarantine / "batch").glob(f"batch-{key}-*"))
    assert len(quarantined) == 1 and (quarantined[0] / "manifest.json").is_file()  # kept as evidence
    assert ("published_quarantined", None) in event_kinds(toy.paths, key)
    assert not list(published_dir(toy.paths, key).parent.glob(f".staging-{key}-*"))  # staging of the attempt
    assert toy.run(inp).state == "cancelled"  # an accepted cancel is final

    # the same through `describe_job` (status) for a cancelled job, and a stale record is refused
    shutil.copytree(good.output_manifest.parent, published_dir(toy.paths, key))
    doc = describe_job(toy.paths, key)
    assert doc is not None and doc["state"] == "cancelled" and doc["published"] is False
    assert len(list((toy.paths.quarantine / "batch").glob(f"batch-{key}-*"))) == 2
    stale = load_job(toy.paths.control_db, good.job_key)
    assert stale is not None
    shutil.move(str(good.output_manifest.parent), str(toy.paths.quarantine / "moved-away"))
    with pytest.raises(BatchIntegrityError):
        verify_published(toy.paths, stale)  # the directory is gone: no longer intact


def test_output_values_are_never_coerced(toy: Toy) -> None:
    """Review 2: an output value whose type is not the declared one fails the job (never converted)."""
    toy.set_output_schema(
        {"fields": [{"name": "score", "dtype": "int"}, {"name": "positive", "dtype": "float"}]}
    )
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("fraction-in-int", {"score": 1.5, "positive": 0.5}, "invalid_prediction:score"),
        ("bool-in-float", {"score": 1, "positive": True}, "invalid_prediction:positive"),
        ("bool-in-int", {"score": True, "positive": 0.5}, "invalid_prediction:score"),
        ("integral-float-in-int", {"score": 2.0, "positive": 0.5}, "invalid_prediction:score"),
        ("int-in-float", {"score": 1, "positive": 2}, "invalid_prediction:positive"),
        ("int-too-large", {"score": 2**63, "positive": 0.5}, "invalid_prediction:score"),
    ]
    for i, (name, output, code) in enumerate(cases):
        toy.module.HOOKS["predict"] = lambda records, base, o=output: [dict(o) for _ in records]
        res = toy.run(toy.input(8, name=f"{name}.parquet", y=float(i)))
        assert res.state == "failed" and res.output_manifest is None, name
        assert toy.job(res.job_key)["last_error"] == code, name
        assert not published_dir(toy.paths, res.job_key).exists()
    assert complete_looking(toy.paths) == [] and not list(toy.paths.reports.rglob("*.parquet"))

    # control: exactly the declared types are stored as they are (and null stays null)
    outputs = [{"score": 7, "positive": 0.25}, {"score": -3, "positive": None}]
    toy.module.HOOKS["predict"] = lambda records, base: [dict(outputs[j % 2]) for j in range(len(records))]
    ok = toy.run(toy.input(4, name="ok.parquet", y=99.0))
    assert ok.state == "completed" and ok.output_manifest is not None
    table = pq.read_table(ok.output_manifest.parent / "output.parquet")
    assert (
        table.schema.field("score").type == pa.int64() and table.schema.field("positive").type == pa.float64()
    )
    assert table.drop_columns([ROW_ID]).to_pylist() == [outputs[0], outputs[1]] * 2


@pytest.mark.timeout(900)
def test_accepted_cancel_always_ends_cancelled(toy: Toy) -> None:
    """Review 3: a cancel the owner accepted never ends in a completed (or rejected) job."""
    # requested while the owner scores the last chunk (nothing left to start)
    answers: list[str | None] = []

    def cancel_on_last(records: list[dict[str, Any]], base: Any) -> Any:
        if any(r["x"] == 9.0 for r in records):
            (key,) = [j["job_key"] for j in jobs(toy.paths) if j["state"] == "running"]
            answers.append(cancel_batch(toy.paths, key))
        return base(records)

    toy.module.HOOKS["predict"] = cancel_on_last
    res = toy.run(toy.input(10))
    assert answers == ["cancel_requested"]
    assert res.state == "cancelled" and res.output_manifest is None and res.failed_manifest is None
    job = toy.job(res.job_key)
    assert job["state"] == "cancelled" and job["cancel_requested"] == 1 and job["manifest_digest"] is None
    assert published_files(toy.paths) == set() and not checkpoint_dir(toy.paths, res.job_key).exists()

    # the same for a job that would be rejected (tolerance): cancelled, no rejected manifest
    rejected_input = toy.input(10, name="bad.parquet", x=[float("nan")] + [float(i) for i in range(1, 10)])
    res = toy.run(rejected_input)
    assert res.state == "cancelled" and len(answers) == 2 and answers[-1] == "cancel_requested"
    assert not rejected_dir(toy.paths, res.job_key).exists()
    toy.module.HOOKS.clear()

    # accepted by a live owner that then dies with everything staged: the resumed run is cancelled
    inp = toy.input(10, name="crash.parquet", y=3.0)
    r = toy.crash(inp, "batch_before_publish", cancel_x=9.0)
    assert "cancel: cancel_requested" in r.stdout
    (crashed,) = [j for j in jobs(toy.paths) if j["state"] == "running"]
    assert crashed["cancel_requested"] == 1
    assert list(published_dir(toy.paths, crashed["job_key"]).parent.glob(f".staging-{crashed['job_key']}-*"))
    res = toy.run(inp)
    assert res.job_key == crashed["job_key"] and res.state == "cancelled" and not res.resumed
    assert not published_dir(toy.paths, res.job_key).exists() and complete_looking(toy.paths) == []
    assert not list(published_dir(toy.paths, res.job_key).parent.glob(f".staging-{res.job_key}-*"))

    # too late: a completed job is unchanged, and the answer says so
    done = toy.run(toy.input(10, name="done.parquet", y=4.0))
    assert done.state == "completed"
    assert cancel_batch(toy.paths, done.job_key) == "completed"
    verify_published(toy.paths, load_job(toy.paths.control_db, done.job_key))  # type: ignore[arg-type]


@pytest.mark.timeout(900)
def test_code_digest_names_the_scoring_code(toy: Toy, toy_modules: tuple[Path, Any, Any]) -> None:
    """Review 4: chunks scored by other code are never reused; the manifest names the code."""
    _moddir, _v1, v2 = toy_modules
    inp = toy.input(12)
    toy.crash(inp, "batch_after_commit")  # code v1: chunk 0 committed, then killed
    (old,) = jobs(toy.paths)
    assert [c["state"] for c in chunks(toy.paths, old["job_key"])] == ["committed", "pending", "pending"]

    toy.holder["predictor"] = v2.BatchToy(candidate=TOY_CAND)  # same behaviour, other code
    new = toy.run(inp)
    assert new.state == "completed" and new.job_key != old["job_key"] and not new.resumed
    assert [c["attempts"] for c in chunks(toy.paths, new.job_key)] == [1, 1, 1]  # nothing reused
    assert toy.job(old["job_key"])["state"] == "running"  # the v1 job is left as it was
    assert new.output_manifest is not None
    man = json.loads(new.output_manifest.read_text())
    assert man["code_digest"] == run_mod.code_digest(toy.holder["predictor"], CASE)
    assert man["code_digest"] != json.loads(toy.job(old["job_key"])["key_json"])["code_digest"]
    assert describe_job(toy.paths, new.job_key)["code_digest"] == man["code_digest"]  # type: ignore[index]


def test_output_schema_is_required_and_fields_are_consistent(toy: Toy) -> None:
    """Review 5: no inference of output types; every output (every sub-batch) has the declared fields."""
    inp = toy.input(12)
    for doc in ("{not json", {"fields": []}, {"fields": [{"name": "score", "dtype": "list<float>"}]}):
        toy.set_output_schema(doc)
        with pytest.raises(PredictorLoadError):
            toy.run(inp)
    (toy.bundle / "schema" / "output.json").unlink()
    with pytest.raises(PredictorLoadError):
        toy.run(inp)
    assert not toy.paths.control_db.exists()  # refused before any job (or ledger) existed
    toy.set_output_schema(TOY_OUTPUT)

    # ToyPredictor.max_batch is 64: one 100-row chunk is two sub-batches; the second adds a field
    def extra_in_second(records: list[dict[str, Any]], base: Any) -> Any:
        out = base(records)
        return [dict(o, extra=1.0) if r["x"] >= 64 else o for r, o in zip(records, out, strict=True)]

    toy.module.HOOKS["predict"] = extra_in_second
    res = toy.run(toy.input(100, name="wide.parquet"), chunk_rows=100)
    assert res.state == "failed" and toy.job(res.job_key)["last_error"] == "invalid_prediction:fields"
    toy.module.HOOKS["predict"] = lambda records, base: [{"score": 1.0} for _ in records]  # a missing field
    res = toy.run(toy.input(100, name="narrow.parquet", y=2.0), chunk_rows=100)
    assert res.state == "failed" and toy.job(res.job_key)["last_error"] == "invalid_prediction:fields"
    assert complete_looking(toy.paths) == []


@pytest.mark.timeout(900)
def test_leftover_checkpoints_of_final_jobs_are_removed(toy: Toy) -> None:
    """Review 6: a crash after the final ledger state leaves checkpoints; status or a rerun removes them."""
    inp = toy.input(12)
    toy.crash(inp, "batch_after_publish")
    (job,) = jobs(toy.paths)
    key = job["job_key"]
    assert job["state"] == "completed" and checkpoint_dir(toy.paths, key).exists()
    doc = describe_job(toy.paths, key)
    assert doc is not None and doc["published"] is True
    assert not checkpoint_dir(toy.paths, key).exists()
    kinds = [k for k, _ in event_kinds(toy.paths, key)]
    assert kinds.count("published") == 1 and kinds.count("checkpoints_removed") == 1
    describe_job(toy.paths, key)
    assert [k for k, _ in event_kinds(toy.paths, key)] == kinds  # idempotent: nothing to do, nothing recorded

    # tolerance exceeded, killed after the ledger decided: the rerun puts the failed rows in place
    bad = toy.input(12, name="bad.parquet", x=[float("nan")] + [1.0] * 11)
    toy.crash(bad, "batch_after_publish")
    key2 = next(j["job_key"] for j in jobs(toy.paths) if j["job_key"] != key)
    assert toy.job(key2)["state"] == "tolerance_exceeded" and checkpoint_dir(toy.paths, key2).exists()
    assert not rejected_dir(toy.paths, key2).exists()
    res = toy.run(bad)
    assert res.state == "tolerance_exceeded" and res.failed_manifest is not None
    assert digest_file(res.failed_manifest) == toy.job(key2)["failed_manifest_digest"]
    assert not checkpoint_dir(toy.paths, key2).exists()

    # a leftover for a completed job (e.g. a directory a stale owner wrote late): removed by a rerun
    (checkpoint_dir(toy.paths, key) / "chunk-000009.late.parquet").parent.mkdir(parents=True)
    (checkpoint_dir(toy.paths, key) / "chunk-000009.late.parquet").write_bytes(b"late")
    assert toy.run(inp).state == "completed" and not checkpoint_dir(toy.paths, key).exists()


def test_wrong_type_errors_are_reported_as_wrong_type(toy: Toy) -> None:
    """Review 7: a value that is not a number is `wrong_type`, not `not_finite_number`."""
    set_tolerance(toy.root, 1.0)
    cases = {
        "text": (["7"] * 4, "wrong_type"),
        "flag": ([True] * 4, "wrong_type"),
        "nan": ([float("nan")] * 4, "not_finite_number"),
        "null": ([None] * 4, "missing_value"),
    }
    for name, (values, code) in cases.items():
        res = toy.run(toy.input(4, name=f"{name}.parquet", x=values))
        assert res.state == "completed" and res.failed_rows == 4 and res.failed_manifest is not None, name
        entries = json.loads(res.failed_manifest.read_text())["entries"]
        assert {e["errors"][0]["code"] for e in entries} == {code}, name
        assert {e["errors"][0]["field"] for e in entries} == {"x"}, name
