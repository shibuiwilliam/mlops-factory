"""X09 (S03-S4): a batch job killed right after committing a chunk, while writing one, and between
writing and committing one resumes without duplicated or missing rows.

Real subprocesses run `python -m mlops_factory.batch.cli run ...` on a temporary copy of a trained
anomaly project (synthetic fixture readings: structure checks only, never performance evidence)
and are killed with the existing mechanism (`FACTORY_CRASH_AT`, `control.crash`: `os._exit(137)`,
like a power loss) at the named points of `batch.run`. The resumed result is compared with an
uninterrupted run of the same request on another copy of the same project.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from mlops_factory.batch.run import published_dir, run_batch
from mlops_factory.canonical import digest_file
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.interfaces.batch import BatchRequest, BatchResult
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import anomaly_demo as anomaly_project

CASE = "anomaly_demo"
ROW_ID = "row_id"
CRASHED = 137
CHUNK_ROWS = 25  # 120 rows -> 5 chunks


@dataclass(frozen=True)
class Template:
    root: Path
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
    """One trained project per session: under xdist the workers share it (built once, under a lock;
    the same directory as tests/integration/test_batch.py)."""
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


def copy_project(template: Template, dest: Path) -> FactoryPaths:
    shutil.copytree(template.root, dest, symlinks=True)
    # failed rows are part of the scenario: allow them (a new deployment contract version)
    p = dest / "contracts" / "cases" / CASE / "deployment.yaml"
    data = yaml.safe_load(p.read_text())
    data["batch_max_failed_row_rate"] = 0.05
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return FactoryPaths(dest)


def batch_input(paths: FactoryPaths, dest: Path) -> tuple[Path, list[str], set[str]]:
    """The dev readings with two rows the Predictor rejects (in different chunks)."""
    t = pq.read_table(paths.work / CASE / "features" / "dev.parquet").select([ROW_ID, *ft.INPUT_COLUMNS])
    rows = t.to_pylist()
    rows[30][ft.TYPE_COLUMN] = "ZZ"  # chunk 1 (the chunk torn by the crash)
    rows[101]["Torque [Nm]"] = float("inf")  # chunk 4
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=t.schema), dest)
    return dest, [r[ROW_ID] for r in rows], {rows[30][ROW_ID], rows[101][ROW_ID]}


def cli(root: Path, inp: Path, candidate: str, crash_at: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "mlops_factory.batch.cli", "run", "--case", CASE, "--candidate", candidate]
    cmd += ["--input", str(inp), "--chunk-rows", str(CHUNK_ROWS)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")}
    env |= {"FACTORY_PROJECT_ROOT": str(root), "FACTORY_CRASH_AT": crash_at}
    return subprocess.run(cmd, env=env, cwd=root, capture_output=True, text=True, timeout=500)


def ledger(paths: FactoryPaths) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[str, int | None]]]:
    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        (job,) = [dict(r) for r in conn.execute("SELECT * FROM batch_jobs")]
        key = job["job_key"]
        chunks = [
            dict(r)
            for r in conn.execute("SELECT * FROM batch_chunks WHERE job_key=? ORDER BY chunk_index", (key,))
        ]
        events = [
            (r["kind"], r["chunk_index"])
            for r in conn.execute(
                "SELECT kind, chunk_index FROM batch_events WHERE job_key=? ORDER BY seq", (key,)
            )
        ]
    finally:
        conn.close()
    return job, chunks, events


def nothing_published(paths: FactoryPaths, key: str) -> bool:
    complete = [f for f in paths.reports.rglob("manifest.json") if not f.parent.name.startswith(".")]
    return (
        not published_dir(paths, key).exists() and not complete and not list(paths.reports.rglob("*.parquet"))
    )


def outputs(result: BatchResult) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    assert result.output_manifest is not None and result.failed_manifest is not None
    man = json.loads(result.output_manifest.read_text())
    out = (result.output_manifest.parent / man["output_file"]).read_bytes()
    return out, man, json.loads(result.failed_manifest.read_text())


@pytest.mark.timeout(1200)
def test_resume_after_crash_mid_chunk_and_after_commit(template: Template, tmp_path: Path) -> None:
    # reference: the same request, uninterrupted, on another copy of the same project
    ref_paths = copy_project(template, tmp_path / "reference")
    ref_inp, ids, bad = batch_input(ref_paths, tmp_path / "reference-in" / "in.parquet")
    reference = run_batch(
        ref_paths,
        BatchRequest(case=CASE, candidate=template.iforest, input_path=ref_inp, chunk_rows=CHUNK_ROWS),
    )
    assert reference.state == "completed" and not reference.resumed and reference.failed_rows == 2
    ref_out, ref_man, ref_failed = outputs(reference)

    paths = copy_project(template, tmp_path / "proj")
    inp, _ids, _bad = batch_input(paths, tmp_path / "in" / "in.parquet")
    assert digest_file(inp) == digest_file(ref_inp)

    # 1. killed right after chunk 0 was committed
    r = cli(paths.root, inp, template.iforest, "batch_after_commit")
    assert r.returncode == CRASHED, r.stderr[-2000:]
    job, chunks, _ = ledger(paths)
    key = job["job_key"]
    assert key == reference.job_key  # the job key is a function of the request, not of the run
    assert job["state"] == "running" and job["attempt"] == 1
    assert [(c["state"], c["attempts"]) for c in chunks] == [("committed", 1)] + [("pending", 0)] * 4
    ckpt = paths.checkpoints / "batch" / key
    chunk0, digest0 = ckpt / chunks[0]["output_file"], chunks[0]["output_digest"]
    assert digest_file(chunk0) == digest0
    stat0 = chunk0.stat()
    assert nothing_published(paths, key)

    # 2. resumed and killed in the middle of writing chunk 1 (half of its bytes on disk)
    r = cli(paths.root, inp, template.iforest, "batch_mid_chunk")
    assert r.returncode == CRASHED, r.stderr[-2000:]
    job, chunks, events = ledger(paths)
    assert job["state"] == "running" and job["attempt"] == 2
    assert [(c["state"], c["attempts"]) for c in chunks] == [("committed", 1), ("pending", 1)] + [
        ("pending", 0)
    ] * 3
    assert ("resumed", None) in events and ("chunk_started", 0) not in events[
        events.index(("resumed", None)) :
    ]
    assert chunk0.stat().st_ino == stat0.st_ino and chunk0.stat().st_mtime_ns == stat0.st_mtime_ns  # reused
    (torn,) = [f for f in ckpt.iterdir() if f.name.startswith("chunk-000001.")]
    assert torn.name.endswith(".tmp")
    with pytest.raises(pa.ArrowException):
        pq.read_table(torn)  # a half-written Parquet file, never adopted
    assert nothing_published(paths, key)

    # 3. resumed and killed after chunk 1 was written (renamed, digest recorded) but not committed
    r = cli(paths.root, inp, template.iforest, "batch_before_commit")
    assert r.returncode == CRASHED, r.stderr[-2000:]
    job, chunks, events = ledger(paths)
    assert job["attempt"] == 3 and ("chunk_discarded", 1) not in events  # a torn temp file is no chunk
    assert [(c["state"], c["attempts"]) for c in chunks] == [("committed", 1), ("written", 2)] + [
        ("pending", 0)
    ] * 3
    written = ckpt / chunks[1]["output_file"]
    assert written.is_file() and not [f for f in ckpt.iterdir() if f.name.endswith(".tmp")]
    assert nothing_published(paths, key)

    # 4. resumed to the end: the uncommitted chunk is redone, the committed one reused, nothing
    #    doubled or lost
    result = run_batch(
        paths, BatchRequest(case=CASE, candidate=template.iforest, input_path=inp, chunk_rows=CHUNK_ROWS)
    )
    assert result.job_key == key and result.state == "completed" and result.resumed
    assert (result.rows, result.failed_rows) == (120, 2)
    job, chunks, events = ledger(paths)
    assert job["state"] == "completed" and job["attempt"] == 4
    assert [c["attempts"] for c in chunks] == [1, 3, 1, 1, 1]
    assert ("chunk_discarded", 1) in events  # the written-but-uncommitted chunk 1
    committed = [i for k, i in events if k == "chunk_committed"]
    assert committed == [0, 1, 2, 3, 4]  # each chunk committed exactly once, in order
    assert chunks[0]["output_digest"] == digest0

    out, man, failed = outputs(result)
    assert out == ref_out  # byte-identical to the uninterrupted run
    assert (
        man["output_digest"] == ref_man["output_digest"] and man["chunk_digests"] == ref_man["chunk_digests"]
    )
    assert failed["entries"] == ref_failed["entries"] and {e["row_id"] for e in failed["entries"]} == bad
    assert result.output_manifest is not None
    scored = pq.read_table(result.output_manifest.parent / man["output_file"]).column(ROW_ID).to_pylist()
    assert len(scored) == len(set(scored)) == 118  # no duplicate
    assert scored == [i for i in ids if i not in bad]  # no missing row, input order kept
    assert set(scored) | bad == set(ids) and not set(scored) & bad
    assert man["chunk_digests"][0] == digest0
    assert man["attempts"] == 4 and (man["scored_rows"], man["failed_rows"]) == (118, 2)
    assert not ckpt.exists()  # checkpoints and the torn file are gone once the job is final
    assert not [f for f in paths.reports.rglob("*") if f.name.startswith(".staging-")]
