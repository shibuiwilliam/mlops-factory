"""J05 (unit): the batch workflow's identity, payloads, limits, resource rule and the steps behind it.

No Temporal server and no trained model: the steps run on `ToyPredictor` (a test double, structure checks
only) through the real runner, ledger and files of `batch.run`; the activities run in `ActivityEnvironment`.

J05-S1 (steps level): resume reuses committed chunks, a cancel wins, an interrupted chunk writes nothing, the
        manifest is final only after the files were checked against the ledger.
J05-S3: the chunk size is within the profile's limit (client and server side), one chunk at a time on the one
        activity slot, and a live training or load test defers the chunk (the existing compute lease).
Also: the workflow id is the job key's, payload models carry refs and digests only, the workflow source is
deterministic and no activity is retried.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import shutil
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from temporalio.testing import ActivityEnvironment

from mlops_factory.batch import limits as limits_mod
from mlops_factory.batch import run as run_mod
from mlops_factory.batch import steps, workflow
from mlops_factory.batch.job import (
    BatchInProgress,
    BatchRequestError,
    BatchStore,
    LostOwnership,
    load_job,
)
from mlops_factory.batch.limits import BatchLimitError, limits_for
from mlops_factory.batch.run import published_dir, verify_published
from mlops_factory.canonical import digest_file
from mlops_factory.interfaces.batch import BatchRequest
from mlops_factory.interfaces.predictor import ToyPredictor
from mlops_factory.orchestration import batch as ob
from mlops_factory.orchestration import payloads as pl
from mlops_factory.orchestration import worker as wk
from mlops_factory.orchestration import workflows as pipeline_workflows
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import PROFILES
from mlops_factory.runtime import exclusive
from mlops_factory.serving.loader import LoadedCandidate

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PY = ROOT / "src/mlops_factory/batch/workflow.py"
CASE = "anomaly_demo"
CAND = "sha256:" + "a1" * 32
BUNDLE = "sha256:" + "b2" * 32
OUTPUT_SCHEMA = {"fields": [{"name": "score", "dtype": "float"}, {"name": "positive", "dtype": "bool"}]}
MARKER = "ZZMARKER9"
OWNER_A = "a" * 32
OWNER_B = "b" * 32


# ----------------------------------------------------------------------------- a toy project


class _Predictor(ToyPredictor):
    """ToyPredictor that can slow down, count its calls or fail (never a real model)."""

    def __init__(self, candidate: str = CAND, *, delay_s: float = 0.0) -> None:
        super().__init__(candidate, delay_s=delay_s)
        self.calls = 0
        self.fail_with: BaseException | None = None
        self.max_batch_override: int | None = None

    def predict(self, records: Any) -> Any:
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return super().predict(records)


@dataclasses.dataclass
class Toy:
    root: Path
    paths: FactoryPaths
    predictor: _Predictor

    def table(self, n: int = 12) -> pa.Table:
        return pa.table(
            {
                "row_id": [f"r{i:03d}" for i in range(n)],
                "x": [float(i) for i in range(n)],
                "y": [1.0] * n,
            }
        )

    def input(self, n: int = 12, name: str = "in.parquet") -> Path:
        path = self.root / "inputs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(self.table(n), path)
        return path

    def request(self, n: int = 12, chunk_rows: int = 4, name: str = "in.parquet") -> BatchRequest:
        snapshot = steps.stage_input(self.paths, self.input(n, name))
        return BatchRequest(
            case=CASE,
            candidate=CAND,
            input_path=steps.staged_input_path(self.paths, snapshot),
            chunk_rows=chunk_rows,
        )

    def session(self, req: BatchRequest, owner: str = OWNER_A, **kw: Any) -> steps.BatchSession:
        return steps.BatchSession(self.paths, req, owner=owner, **kw)


@pytest.fixture()
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Toy:
    root = tmp_path / "toy"
    shutil.copytree(ROOT / "contracts" / "cases" / CASE, root / "contracts" / "cases" / CASE)
    bundle = root / "bundle"
    (bundle / "schema").mkdir(parents=True)
    (bundle / "schema" / "input.json").write_text(json.dumps({"fields": [{"name": "x"}, {"name": "y"}]}))
    (bundle / "schema" / "output.json").write_text(json.dumps(OUTPUT_SCHEMA))
    predictor = _Predictor()

    def fake_load(paths: FactoryPaths, candidate: str, **kw: Any) -> LoadedCandidate:
        return LoadedCandidate(
            candidate=candidate,
            object_digest=BUNDLE,
            bundle_dir=bundle,
            manifest=None,  # type: ignore[arg-type]
            predictor=predictor,
            warmed=True,
        )

    monkeypatch.setattr(run_mod, "load_predictor", fake_load)
    monkeypatch.setattr(
        steps,
        "verified_bundle",
        lambda paths, candidate: (SimpleNamespace(case=CASE, inference_backend=None), BUNDLE, bundle),
    )
    return Toy(root, FactoryPaths(root), predictor)


def run_all(session: steps.BatchSession) -> list[steps.ChunkReport]:
    out = []
    while True:
        report = session.next_chunk()
        out.append(report)
        if report.status != "committed":
            return out


def output_ids(paths: FactoryPaths, key: str) -> list[str]:
    return [
        str(v)
        for v in pq.read_table(published_dir(paths, key) / "output.parquet").column("row_id").to_pylist()
    ]


def ids(n: int) -> list[str]:
    return [f"r{i:03d}" for i in range(n)]


def manifests_outside_staging(paths: FactoryPaths) -> list[Path]:
    return [f for f in paths.reports.rglob("manifest.json") if not f.parent.name.startswith(".")]


# ============================================================================= J05-S3: limits


def test_the_chunk_size_limits_of_each_profile_are_fixed_and_ordered() -> None:
    table = {name: limits_for(name) for name in PROFILES}
    assert {n: lim.max_chunk_rows for n, lim in table.items()} == {
        "lite": 5_000,
        "standard": 20_000,
        "extended": 50_000,
    }
    assert table["lite"].max_chunk_rows < table["standard"].max_chunk_rows < table["extended"].max_chunk_rows
    for name, lim in table.items():
        assert lim.profile == name
        assert (
            lim.max_chunk_minutes == PROFILES[name].max_trial_minutes
        )  # a chunk has the profile's time limit


def test_the_parallelism_is_one_and_within_the_profiles_training_limit() -> None:
    for name, profile in PROFILES.items():
        lim = limits_for(name)
        assert (
            lim.parallel_chunks == 1 <= profile.max_concurrent_training
        )  # never above what training may use
    # one activity slot, the pipeline worker's: a stage and a chunk share it, they never run together
    assert ob.MAX_CONCURRENT_ACTIVITIES == wk.MAX_CONCURRENT_ACTIVITIES == 1
    assert workflow.TASK_QUEUE == pipeline_workflows.TASK_QUEUE


def test_a_chunk_above_the_limit_is_refused_and_invalid_sizes_too() -> None:
    lim = limits_for("lite")
    lim.check_chunk_rows(lim.max_chunk_rows)  # exactly the limit is fine
    with pytest.raises(BatchLimitError):
        lim.check_chunk_rows(lim.max_chunk_rows + 1)
    for bad in (0, -1, True, 1.5, "10"):
        with pytest.raises(BatchLimitError):
            lim.check_chunk_rows(bad)  # type: ignore[arg-type]
    with pytest.raises(BatchLimitError):
        limits_for("huge")  # an unknown profile is never a default
    limits_for("standard").check_chunk_rows(lim.max_chunk_rows + 1)  # a larger profile allows it


def test_the_worker_has_one_activity_slot_and_the_batch_workflow_is_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    class FakeWorker:
        def __init__(self, client: Any, **kw: Any) -> None:
            seen.update(kw)

    monkeypatch.setattr(ob, "Worker", FakeWorker)
    ob.build_batch_worker(object(), ROOT)  # type: ignore[arg-type]
    assert seen["max_concurrent_activities"] == 1 and seen["task_queue"] == workflow.TASK_QUEUE
    assert seen["workflows"] == [workflow.BatchInferenceWorkflow]
    names = {getattr(a, "__temporal_activity_definition").name for a in seen["activities"]}
    assert names == {
        workflow.PREPARE,
        workflow.RUN_NEXT_CHUNK,
        workflow.FINISH,
        workflow.RELEASE,
        workflow.CHECK_STOP,
        workflow.JOB_STATE,
    }
    wfs, acts = ob.batch_registrations(ROOT)  # what the pipeline worker adds to its own registration
    assert wfs == [workflow.BatchInferenceWorkflow] and len(acts) == 6


def test_prepare_refuses_a_chunk_above_the_profile_before_touching_anything(tmp_path: Path) -> None:
    lite_max = limits_for("lite").max_chunk_rows
    req = workflow.BatchJobRequest(
        case=CASE,  # type: ignore[arg-type]
        candidate=CAND,  # type: ignore[arg-type]
        snapshot="sha256:" + "c3" * 32,  # type: ignore[arg-type]
        job=workflow.job_digest("bj-" + "d4" * 32),  # type: ignore[arg-type]
        chunk_size=lite_max + 1,
        profile="lite",
    )
    res = ob.prepare_sync(tmp_path / "nothing", req, OWNER_A)  # the root does not even exist
    assert res.status == "refused" and res.reason == "over_limit"
    assert not (tmp_path / "nothing").exists()  # nothing was created: no ledger, no directory


def test_a_live_training_defers_the_chunk_and_nothing_is_counted(toy: Toy) -> None:
    req = toy.request()
    with toy.session(req) as s:
        s.open()
        training = exclusive.acquire(toy.paths, "training", detail="a training")
        try:
            report = s.next_chunk()
            assert report.status == "deferred" and report.holder == "training"
            chunks = s.store.chunks(s.key)
            assert [c.attempts for c in chunks] == [0, 0, 0] and all(c.state == "pending" for c in chunks)
            assert toy.predictor.calls == 0  # nothing was scored
        finally:
            exclusive.release(toy.paths, training)
        assert s.next_chunk().status == "committed"  # the lease is free: the chunk runs
        assert exclusive.current_holder(toy.paths) is None  # and the lease was given back


def test_a_load_test_defers_the_chunk_too_and_a_batch_chunk_defers_a_training(toy: Toy) -> None:
    assert exclusive.KINDS == ("training", "load_test") and steps.LEASE_KIND in exclusive.KINDS
    req = toy.request()
    with toy.session(req) as s:
        s.open()
        load = exclusive.acquire(toy.paths, "load_test", detail="a measurement")
        try:
            assert s.next_chunk().holder == "load_test"
        finally:
            exclusive.release(toy.paths, load)
        # while a chunk is scored, the same rule keeps a training out: the lease is held around the scoring
        seen: dict[str, Any] = {}
        original = toy.predictor.predict

        def spy(records: Any) -> Any:
            try:
                exclusive.acquire(toy.paths, "training", detail="too early")
            except exclusive.ExclusiveBusy as busy:
                seen["refused_by"] = busy.holder.kind
            return original(records)

        toy.predictor.predict = spy  # type: ignore[method-assign]
        assert s.next_chunk().status == "committed"
        assert seen["refused_by"] == steps.LEASE_KIND


def test_the_lease_is_given_back_when_a_chunk_fails(toy: Toy) -> None:
    req = toy.request()
    with toy.session(req) as s:
        s.open()
        toy.predictor.fail_with = RuntimeError(f"cannot score {MARKER}")
        report = s.next_chunk()
        assert report.status == "failed" and MARKER not in json.dumps(dataclasses.asdict(report))
        assert exclusive.current_holder(toy.paths) is None


# ============================================================================= J05-S1: the steps


def test_a_job_run_in_steps_publishes_every_row_once_and_its_manifest_last(toy: Toy) -> None:
    req = toy.request(n=12, chunk_rows=4)
    with toy.session(req) as s:
        opened = s.open()
        assert opened.owned and opened.committed_at_open == 0 and opened.summary.chunks_total == 3
        reports = run_all(s)
        assert [r.status for r in reports] == ["committed", "committed", "committed", "done"]
        assert [r.index for r in reports[:3]] == [0, 1, 2] and [r.remaining for r in reports[:3]] == [2, 1, 0]
        assert not published_dir(toy.paths, s.key).exists()  # all chunks committed: still nothing published
        assert manifests_outside_staging(toy.paths) == []
        summary = s.finish()
    assert summary.state == "completed" and summary.n_failed == 0 and summary.n_scored == 12
    assert summary.coverage == 1.0 and summary.chunks_committed == 3
    assert output_ids(toy.paths, summary.job_key) == ids(12)
    job = load_job(toy.paths.control_db, summary.job_key)
    assert job is not None
    man = verify_published(toy.paths, job)  # the published files are the ledger's files
    assert man.rows == 12 and man.output_digest == summary.output_digest
    assert digest_file(published_dir(toy.paths, summary.job_key) / "manifest.json") == summary.manifest_digest
    assert [p.name for p in (toy.paths.reports / "batch").iterdir()] == [summary.job_key]  # no staging left


def test_a_resume_reuses_committed_chunks_and_the_output_has_no_duplicate_and_no_gap(toy: Toy) -> None:
    req = toy.request(n=12, chunk_rows=4)
    s1 = toy.session(req, owner=OWNER_A, lease_s=0.05)
    s1.open()
    assert s1.next_chunk().status == "committed" and s1.next_chunk().status == "committed"
    first_files = sorted(p.name for p in run_mod.checkpoint_dir(toy.paths, s1.key).iterdir())
    calls_before = toy.predictor.calls
    time.sleep(0.15)  # the first owner's lease ran out (a stand-in for its process being gone)
    s2 = toy.session(req, owner=OWNER_B)
    opened = s2.open()
    assert opened.owned and opened.summary.resumed and opened.summary.attempt == 2
    assert opened.committed_at_open == 2  # the two committed chunks are reused as they are
    assert sorted(p.name for p in run_mod.checkpoint_dir(toy.paths, s2.key).iterdir()) == first_files
    # the first owner no longer owns the job: whatever it still does is refused and writes nothing
    with pytest.raises(LostOwnership, match="no longer owned"):
        s1.next_chunk()
    assert [c.state for c in s2.store.chunks(s2.key)] == ["committed", "committed", "pending"]
    report = s2.next_chunk()
    assert report.status == "committed" and report.index == 2
    assert toy.predictor.calls == calls_before + 1  # one chunk scored, not three
    summary = s2.finish()
    assert summary.state == "completed" and summary.attempt == 2
    assert output_ids(toy.paths, summary.job_key) == ids(12)
    with BatchStore.open(toy.paths.control_db) as store:
        assert [c.attempts for c in store.chunks(summary.job_key)] == [1, 1, 1]  # none of them was redone
    s1.close()
    s2.close()


def test_a_chunk_discarded_on_resume_is_scored_again_never_duplicated(toy: Toy) -> None:
    req = toy.request(n=12, chunk_rows=4)
    s1 = toy.session(req, owner=OWNER_A, lease_s=0.05)
    s1.open()
    assert s1.next_chunk().status == "committed"
    ckpt = run_mod.checkpoint_dir(toy.paths, s1.key)
    (next(ckpt.iterdir())).write_bytes(b"torn")  # the committed chunk's file no longer matches its digest
    time.sleep(0.15)
    with toy.session(req, owner=OWNER_B) as s2:
        opened = s2.open()
        assert opened.committed_at_open == 0  # a chunk is reused only if its file has the recorded digest
        run_all(s2)
        summary = s2.finish()
    assert summary.state == "completed" and output_ids(toy.paths, summary.job_key) == ids(12)
    s1.close()


def test_the_same_owner_asking_again_continues_without_a_new_attempt(toy: Toy) -> None:
    req = toy.request()
    with toy.session(req, owner=OWNER_A) as first:
        assert first.open().summary.attempt == 1
        first.next_chunk()
    with toy.session(req, owner=OWNER_A) as again:  # a repeated delivery of the first activity
        opened = again.open()
        assert opened.owned and opened.summary.attempt == 1 and opened.committed_at_open == 1
    with toy.session(req, owner=OWNER_B) as other, pytest.raises(BatchInProgress):
        other.open()  # another owner in a live process, inside its lease: refused, nothing taken over


def test_an_accepted_cancel_wins_nothing_more_is_scored_and_nothing_is_published(toy: Toy) -> None:
    req = toy.request(n=12, chunk_rows=4)
    with toy.session(req) as s:
        s.open()
        assert s.next_chunk().status == "committed"
        assert run_mod.cancel_batch(toy.paths, s.key) == "cancel_requested"
        calls = toy.predictor.calls
        report = s.next_chunk()
        assert report.status == "cancel_requested" and toy.predictor.calls == calls  # nothing was scored
        assert [c.attempts for c in s.store.chunks(s.key)] == [1, 0, 0]  # and no attempt was counted
        summary = s.finish()
    assert summary.state == "cancelled" and summary.output_digest is None and summary.manifest_digest is None
    assert (
        not published_dir(toy.paths, summary.job_key).exists() and manifests_outside_staging(toy.paths) == []
    )
    with toy.session(req, owner=OWNER_B) as later:  # a cancelled job is final: a new owner gets it as it is
        opened = later.open()
        assert not opened.owned and opened.summary.state == "cancelled"


def test_a_stop_between_sub_batches_writes_nothing_and_the_chunk_stays_pending(toy: Toy) -> None:
    req = toy.request(n=12, chunk_rows=4)
    with toy.session(req) as s:
        s.open()
        calls = toy.predictor.calls
        stop = {"now": True}
        report = s.next_chunk(lambda: stop["now"])
        assert report.status == "interrupted" and report.index == 0
        assert toy.predictor.calls == calls  # asked before the first sub-batch: not scored at all
        assert (
            list(run_mod.checkpoint_dir(toy.paths, s.key).iterdir()) == []
        )  # nothing written, not even torn
        chunk = s.store.chunks(s.key)[0]
        assert chunk.state == "pending" and chunk.attempts == 1 and chunk.output_file is None
        assert s.summary().state == "running"  # still owned: the caller releases it or asks again
        stop["now"] = False
        assert s.next_chunk(lambda: stop["now"]).status == "committed"  # asked again: it runs


def test_a_failing_predictor_ends_the_job_failed_resumable_with_a_code_only(toy: Toy) -> None:
    req = toy.request(n=12, chunk_rows=4)
    with toy.session(req) as s:
        s.open()
        s.next_chunk()
        toy.predictor.fail_with = RuntimeError(f"boom {MARKER}")
        report = s.next_chunk()
        assert report.status == "failed" and report.index == 1
        assert report.reason == "predictor_error:RuntimeError" and MARKER not in report.reason
        job = load_job(toy.paths.control_db, s.key)
        assert job is not None and job.state == "failed" and job.last_error == "predictor_error:RuntimeError"
        assert not published_dir(toy.paths, s.key).exists()
    toy.predictor.fail_with = None
    with toy.session(req, owner=OWNER_B) as retry:  # a new start resumes: the failed job is taken over
        opened = retry.open()
        assert opened.owned and opened.committed_at_open == 1 and opened.summary.attempt == 2
        run_all(retry)
        assert retry.finish().state == "completed"


def test_finishing_before_every_chunk_is_committed_publishes_nothing(toy: Toy) -> None:
    req = toy.request(n=12, chunk_rows=4)
    with toy.session(req) as s:
        s.open()
        s.next_chunk()
        summary = s.finish()  # a workflow bug would look like this: finish without all chunks
    assert summary.state == "failed"
    assert (
        not published_dir(toy.paths, summary.job_key).exists() and manifests_outside_staging(toy.paths) == []
    )


def test_a_chunk_changed_after_commit_is_caught_before_anything_is_published(toy: Toy) -> None:
    req = toy.request(n=8, chunk_rows=4)
    with toy.session(req) as s:
        s.open()
        run_all(s)
        victim = sorted(run_mod.checkpoint_dir(toy.paths, s.key).iterdir())[0]
        victim.write_bytes(victim.read_bytes()[:-9] + b"tampered!")  # the file no longer matches its digest
        summary = s.finish()
        assert summary.state == "failed"  # the check happens before the ledger decides
        assert not published_dir(toy.paths, s.key).exists() and manifests_outside_staging(toy.paths) == []
    with toy.session(req, owner=OWNER_B) as retry:  # the next start re-scores the damaged chunk
        assert retry.open().committed_at_open == 1
        run_all(retry)
        done = retry.finish()
    assert done.state == "completed" and output_ids(toy.paths, done.job_key) == ids(8)


def test_release_gives_the_job_up_only_for_its_owner(toy: Toy) -> None:
    req = toy.request()
    with toy.session(req) as s:
        s.open()
        assert steps.release_job(toy.paths, s.key, OWNER_B, "workflow_cancelled") is False  # not its owner
        assert s.summary().state == "running"
        assert steps.release_job(toy.paths, s.key, OWNER_A, "workflow_cancelled") is True
        job = load_job(toy.paths.control_db, s.key)
        assert job is not None and job.state == "failed" and job.last_error == "workflow_cancelled"
        assert steps.release_job(toy.paths, s.key, OWNER_A, "again") is False  # nothing left to release
    with pytest.raises(BatchRequestError):
        steps.release_job(toy.paths, "not-a-key", OWNER_A, "x")
    with toy.session(req, owner=OWNER_B) as nxt:  # released, so the next start continues at once
        assert nxt.open().owned


def test_the_job_key_is_the_clis_for_the_same_input(toy: Toy) -> None:
    req = toy.request()
    cli_plan = run_mod.prepare_request(toy.paths, req).plan
    with toy.session(req) as s:
        assert s.key == cli_plan.job_key
        assert workflow.job_key_of(workflow.job_digest(s.key)) == s.key


# ============================================================================= staging the input


def test_staging_is_content_addressed_private_and_idempotent(toy: Toy) -> None:
    src = toy.input()
    digest = steps.stage_input(toy.paths, src)
    staged = steps.staged_input_path(toy.paths, digest)
    assert digest == digest_file(src) and staged.name == digest.removeprefix("sha256:") + ".parquet"
    assert stat.S_IMODE(staged.stat().st_mode) == 0o600  # the owner only: it may hold customer data
    mtime = staged.stat().st_mtime_ns
    assert steps.stage_input(toy.paths, src) == digest and staged.stat().st_mtime_ns == mtime  # reused
    assert not list(staged.parent.glob("*.tmp"))


def test_a_bad_input_is_removed_from_the_snapshots_and_starts_nothing(toy: Toy, tmp_path: Path) -> None:
    for name, table in (
        ("dup.parquet", pa.table({"row_id": ["a", "a"], "x": [1.0, 2.0]})),
        ("noid.parquet", pa.table({"x": [1.0]})),
        ("empty.parquet", pa.table({"row_id": pa.array([], pa.string())})),
    ):
        src = tmp_path / name
        pq.write_table(table, src)
        with pytest.raises(BatchRequestError):
            steps.stage_input(toy.paths, src)
    junk = tmp_path / "junk.parquet"
    junk.write_bytes(b"not parquet")
    with pytest.raises(BatchRequestError):
        steps.stage_input(toy.paths, junk)
    with pytest.raises(BatchRequestError):
        steps.stage_input(toy.paths, tmp_path / "missing.parquet")
    inputs = toy.paths.factory / steps.INPUTS_DIR
    assert not inputs.exists() or list(inputs.iterdir()) == []
    with pytest.raises(BatchRequestError):
        steps.staged_input_path(toy.paths, "sha256:xyz")


# ============================================================================= the process mix rule


@pytest.mark.parametrize(
    ("case", "kind", "loaded", "why"),
    [
        ("fraud_demo", "xgboost", {"torch": 1}, "torch_in_process"),
        ("fraud_demo", "lightgbm", {"torch": 1}, "torch_in_process"),
        ("vision_demo", None, {"lightgbm": 1}, "booster_in_process"),
        ("nlp_demo", "legacy", {"xgboost": 1}, "booster_in_process"),
        ("fraud_demo", "torch", {"xgboost": 1}, "booster_in_process"),
        ("fraud_demo", "xgboost", {"lightgbm": 1}, None),  # two boosters may share a process
        ("vision_demo", None, {"torch": 1}, None),
        (
            "anomaly_demo",
            None,
            {"torch": 1, "xgboost": 1},
            None,
        ),  # an sklearn candidate loads nothing of either
        ("fraud_demo", "sklearn", {"torch": 1, "xgboost": 1}, None),
    ],
)
def test_a_booster_and_torch_never_share_the_batch_worker(
    case: str, kind: str | None, loaded: dict[str, int], why: str | None
) -> None:
    manifest = SimpleNamespace(
        case=case, inference_backend=None if kind is None else SimpleNamespace(kind=kind)
    )
    assert steps.process_conflict(manifest, loaded) == why


def test_a_conflicting_candidate_is_refused_before_anything_is_loaded(
    toy: Toy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        steps,
        "verified_bundle",
        lambda paths, candidate: (
            SimpleNamespace(case="vision_demo", inference_backend=None),
            BUNDLE,
            toy.root,
        ),
    )
    monkeypatch.setattr(steps.sys, "modules", {**steps.sys.modules, "xgboost": object()})
    loads = toy.predictor.calls
    with pytest.raises(steps.ProcessConflict, match="booster_in_process"):
        toy.session(toy.request())
    assert toy.predictor.calls == loads


# ============================================================================= the activities' sync cores


def job_request(toy: Toy, req: BatchRequest, **kw: Any) -> workflow.BatchJobRequest:
    return ob.build_request(
        toy.paths,
        case=req.case,
        candidate=req.candidate,
        source=Path(req.input_path),
        chunk_rows=req.chunk_rows,
        **kw,
    )


def test_prepare_claims_the_job_and_reports_counts_only(toy: Toy) -> None:
    jr = job_request(toy, toy.request(n=12, chunk_rows=4))
    cache = ob.PreparedCache()
    res = ob.prepare_sync(toy.root, jr, OWNER_A, cache)
    assert res.status == "ready" and res.facts is not None and not res.resumed
    assert (res.facts.chunks_total, res.facts.chunks_committed, res.facts.n_input) == (3, 0, 12)
    pl.ensure_payload_safe(res)  # the guard accepts what the activity returns
    assert cache.get(jr.job) is not None  # the prepared job is kept for the chunks (no re-read per chunk)


def test_prepare_refuses_a_request_whose_job_is_not_the_plan_and_claims_nothing(toy: Toy) -> None:
    jr = job_request(toy, toy.request())
    forged = jr.model_copy(update={"job": "sha256:" + "ab" * 32})
    res = ob.prepare_sync(toy.root, forged, OWNER_A)
    assert (res.status, res.reason) == ("refused", "job_mismatch")
    other_input = jr.model_copy(update={"snapshot": "sha256:" + "cd" * 32})
    res = ob.prepare_sync(toy.root, other_input, OWNER_A)
    assert (res.status, res.reason) == ("refused", "no_snapshot")  # no such snapshot
    assert (
        not toy.paths.control_db.exists()
        or load_job(toy.paths.control_db, workflow.job_key_of(jr.job)) is None
    )


def test_prepare_of_a_job_in_another_live_process_is_refused_not_taken_over(toy: Toy) -> None:
    jr = job_request(toy, toy.request())
    assert ob.prepare_sync(toy.root, jr, OWNER_A).status == "ready"
    res = ob.prepare_sync(toy.root, jr, OWNER_B)
    assert (res.status, res.reason) == ("refused", "in_progress")


def test_prepare_of_a_finished_job_runs_nothing_and_returns_its_digests(toy: Toy) -> None:
    jr = job_request(toy, toy.request(n=8, chunk_rows=4))
    assert ob.prepare_sync(toy.root, jr, OWNER_A).status == "ready"
    while ob.run_next_chunk_sync(toy.root, jr, OWNER_A).status == "committed":
        pass
    fin = ob.finish_sync(toy.root, jr, OWNER_A)
    assert fin.reason == "completed" and fin.facts is not None and fin.facts.state == "completed"
    calls = toy.predictor.calls
    again = ob.prepare_sync(toy.root, jr, OWNER_B)  # a later start of the same request, another owner
    assert (again.status, again.reason) == ("final", "completed")
    assert again.facts is not None and again.facts.manifest_digest == fin.facts.manifest_digest
    assert toy.predictor.calls == calls  # nothing was scored again
    assert ob.run_next_chunk_sync(toy.root, jr, OWNER_B).status == "done"  # and there is nothing left to run


def test_chunk_results_are_typed_codes_and_never_carry_a_value(toy: Toy) -> None:
    jr = job_request(toy, toy.request(n=12, chunk_rows=4))
    ob.prepare_sync(toy.root, jr, OWNER_A)
    ok = ob.run_next_chunk_sync(toy.root, jr, OWNER_A)
    assert ok.status == "committed" and (ok.index, ok.remaining, ok.scored, ok.failed) == (0, 2, 4, 0)
    toy.predictor.fail_with = RuntimeError(f"failure with {MARKER} inside")
    bad = ob.run_next_chunk_sync(toy.root, jr, OWNER_A)
    assert (
        bad.status == "failed" and bad.reason == "chunk_failed" and bad.note == "predictor_error:runtimeerror"
    )
    assert MARKER not in bad.model_dump_json()
    pl.ensure_payload_safe(bad)
    toy.predictor.fail_with = None
    # the failure gave the job up as failed; an owner that never prepared it is refused, nothing is scored
    calls = toy.predictor.calls
    stranger = ob.run_next_chunk_sync(toy.root, jr, OWNER_B)
    assert stranger.status == "failed" and stranger.reason == "lost_owner" and toy.predictor.calls == calls


def test_the_shell_stops_a_chunk_between_sub_batches_on_cancel_and_writes_nothing(
    toy: Toy, monkeypatch: pytest.MonkeyPatch
) -> None:
    toy.predictor = _Predictor(delay_s=0.4)
    toy.predictor._info = dataclasses.replace(toy.predictor._info, max_batch=8)
    monkeypatch.setattr(
        run_mod,
        "load_predictor",
        lambda paths, candidate, **kw: LoadedCandidate(
            candidate=candidate,
            object_digest=BUNDLE,
            bundle_dir=toy.root / "bundle",
            manifest=None,  # type: ignore[arg-type]
            predictor=toy.predictor,
            warmed=True,
        ),
    )
    jr = job_request(toy, toy.request(n=64, chunk_rows=64))  # one chunk of eight sub-batches
    acts = ob.BatchActivities(toy.root, heartbeat_seconds=0.05)
    beats: list[Any] = []

    async def scenario() -> tuple[float, int]:
        env = ActivityEnvironment()
        env.info = dataclasses.replace(env.info, workflow_id="batch-anomaly_demo-1-2-3")
        env.on_heartbeat = lambda *a: beats.append(a)
        prepared = await env.run(acts.prepare, jr)
        assert prepared.status == "ready"
        owner_calls = toy.predictor.calls
        task = asyncio.ensure_future(env.run(acts.run_next_chunk, jr))
        await asyncio.sleep(0.9)  # a couple of sub-batches are scored
        t0 = time.monotonic()
        env.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return time.monotonic() - t0, toy.predictor.calls - owner_calls

    waited, scored_calls = asyncio.run(scenario())
    assert 1 <= scored_calls < 8  # it stopped early, not after the whole chunk
    assert waited < 3.0  # the cancel waited for the running sub-batch only
    assert beats  # the shell heartbeated while the chunk ran
    key = workflow.job_key_of(jr.job)
    assert list(run_mod.checkpoint_dir(toy.paths, key).iterdir()) == []  # nothing of the chunk was written
    with BatchStore.open(toy.paths.control_db) as store:
        assert store.chunks(key)[0].state == "pending"
    assert not [t for t in threading.enumerate() if t.name.startswith("asyncio_")]  # the thread was awaited


def test_every_activity_heartbeats_with_a_payload_the_guard_accepts() -> None:
    for step in get_args(ob.BatchHeartbeat.model_fields["step"].annotation):
        pl.ensure_payload_safe(ob.BatchHeartbeat(step=step, elapsed_s=12))


# ============================================================================= identity (pure)


def _key(tag: str) -> str:
    return "bj-" + (tag * 64)[:64]


def test_the_workflow_id_is_a_function_of_the_job_key_alone() -> None:
    job = workflow.job_digest(_key("a"))
    wid = workflow.workflow_id_for("anomaly_demo", job)
    assert wid == workflow.workflow_id_for("anomaly_demo", job)  # stable
    assert pl.safe_validate(
        pl.StageRequest, {"case": "anomaly_demo", "stage": "train", "workflow_id": wid}
    )  # a SafeId
    assert len(wid) <= 64 and wid.startswith("batch-anomaly_demo-")
    assert wid != workflow.workflow_id_for("anomaly_demo", workflow.job_digest(_key("b")))  # another job
    assert wid != workflow.workflow_id_for("fraud_demo", job)  # another case
    base = _request(job)
    for field, value in (
        ("attempt", 7),
        ("profile", "standard"),
        ("heartbeat_s", 5),
        ("defer_s", 9),
        ("max_deferrals", 3),
        ("request_id", "req-other"),
    ):  # none of these is identity
        other = base.model_copy(update={field: value})
        assert workflow.workflow_id_of(other) == workflow.workflow_id_of(base)
        assert workflow.request_digest(other) == workflow.request_digest(base)
    for field, value in (("job", workflow.job_digest(_key("c"))), ("case", "fraud_demo")):  # these are
        assert workflow.request_digest(base.model_copy(update={field: value})) != workflow.request_digest(
            base
        )


def test_the_job_key_round_trips_through_its_digest_and_nothing_else_does() -> None:
    key = _key("0123456789abcdef")
    assert workflow.job_key_of(workflow.job_digest(key)) == key
    assert workflow.job_digest(key) == "sha256:" + key.removeprefix("bj-")
    for bad in ("bj-short", "xx-" + "a" * 64, "bj-" + "G" * 64, "", "sha256:" + "a" * 64):
        with pytest.raises(ValueError):
            workflow.job_digest(bad)
    with pytest.raises(ValueError):
        workflow.job_key_of("bj-" + "a" * 64)
    with pytest.raises(ValueError):
        workflow.identity_doc("Bad Case", workflow.job_digest(key))


def test_the_owner_token_is_per_workflow_stable_and_a_valid_ledger_token() -> None:
    a = workflow.owner_token_for("batch-anomaly_demo-1-2-3")
    assert a == workflow.owner_token_for("batch-anomaly_demo-1-2-3") and a != workflow.owner_token_for(
        "batch-anomaly_demo-1-2-4"
    )
    assert len(a) == 32 and set(a) <= set("0123456789abcdef")


def test_a_ledger_token_must_be_hex_of_a_sane_length(tmp_path: Path) -> None:
    for bad in ("", "short", "G" * 32, "a" * 200, "A" * 32):
        with pytest.raises(ValueError):
            BatchStore.open(tmp_path / "c.sqlite", token=bad)


def _request(job: str, **kw: Any) -> workflow.BatchJobRequest:
    base: dict[str, Any] = {
        "case": "anomaly_demo",
        "candidate": "sha256:" + "a1" * 32,
        "snapshot": "sha256:" + "c3" * 32,
        "job": job,
        "chunk_size": 25,
    }
    return workflow.BatchJobRequest.model_validate({**base, **kw})


# ============================================================================= payloads


def test_every_reason_and_every_payload_field_name_passes_the_guard() -> None:
    for reason in get_args(workflow.BatchReason):
        pl.ensure_value_safe(reason)  # no reason may be refused as free text when it is sent
    facts = workflow.JobFacts(
        state="completed",
        n_input=100,
        n_failed=3,
        chunks_total=4,
        chunks_committed=4,
        attempt=2,
        output_digest="sha256:" + "1" * 64,  # type: ignore[arg-type]
        manifest_digest="sha256:" + "2" * 64,  # type: ignore[arg-type]
        failed_digest="sha256:" + "3" * 64,  # type: ignore[arg-type]
    )
    req = _request(workflow.job_digest(_key("a")), release_id="release-1", request_id="req-1")
    samples: list[pl.PayloadModel] = [
        req,
        workflow.ReleaseRequest(job=req, reason="workflow_cancelled"),
        facts,
        workflow.PrepareResult(status="ready", facts=facts, resumed=True),
        workflow.PrepareResult(status="refused", reason="over_limit"),
        workflow.ChunkResult(status="committed", index=2, remaining=1, scored=25, failed=0, facts=facts),
        workflow.ChunkResult(status="deferred", holder="training"),
        workflow.ChunkResult(status="failed", reason="chunk_failed", note="predictor_error:valueerror"),
        workflow.FinishResult(reason="completed", facts=facts),
        workflow.BatchRunResult(
            workflow_id="batch-anomaly_demo-1-2-3",  # type: ignore[arg-type]
            case="anomaly_demo",  # type: ignore[arg-type]
            request_digest="sha256:" + "4" * 64,  # type: ignore[arg-type]
            attempt=2,
            state="completed",
            reason="completed",
            facts=facts,
            coverage=0.97,
            chunks_run=2,
            chunks_reused=2,
            deferrals=1,
            resumed=True,
        ),
    ]
    for model in samples:
        pl.ensure_payload_safe(model)  # field names, values, size: the guard of the converter accepts it
        assert type(model).model_config["extra"] == "forbid"
    # the data converter itself round-trips them (encode and decode both apply the guard)
    conv = pl.GuardedPayloadConverter()
    for model in samples:
        back = conv.from_payloads(conv.to_payloads([model]), [type(model)])[0]
        assert back == model


def test_raw_data_cannot_enter_a_payload() -> None:
    job = workflow.job_digest(_key("a"))
    for field, value in (
        ("release_id", "my customer said hello to the world"),  # prose
        ("release_id", "/Users/someone/data/rows.parquet"),  # a path
        ("release_id", "x" * 65),
        ("case", "SMS text body"),
        ("request_id", "free text with many words in it"),
    ):
        with pytest.raises(ValidationError):
            _request(job, **{field: value})
    for extra in ("rows", "row_ids", "records", "labels", "path", "text", "score", "error"):
        with pytest.raises(ValidationError):
            _request(job, **{extra: "x"})  # extra fields are forbidden
        with pytest.raises(ValidationError):
            workflow.ChunkResult.model_validate({"status": "committed", extra: [1, 2, 3]})
    with pytest.raises(ValidationError):
        workflow.ChunkResult.model_validate({"status": "committed", "note": "has spaces and a/path"})
    # even a model somebody built around the validation is stopped by the guard
    forged = workflow.ChunkResult.model_construct(status="committed", note="free text here ok ok", index=1)
    with pytest.raises(pl.PayloadRefused):
        pl.ensure_payload_safe(forged)
    with pytest.raises(pl.PayloadRefused):
        pl.ensure_value_safe({"rows": [{"x": 1.0}]})
    assert (
        "release_id" in workflow.BatchJobRequest.model_fields
        and "path" not in workflow.BatchJobRequest.model_fields
    )


def test_a_chunk_size_above_the_hard_cap_cannot_even_be_a_request() -> None:
    with pytest.raises(ValidationError):
        _request(workflow.job_digest(_key("a")), chunk_size=workflow.MAX_CHUNK_ROWS + 1)
    with pytest.raises(ValidationError):
        _request(workflow.job_digest(_key("a")), chunk_size=0)
    with pytest.raises(ValidationError):
        _request(workflow.job_digest(_key("a")), heartbeat_s=1)


# ============================================================================= the workflow source


FORBIDDEN_MODULES = {
    "time",
    "random",
    "os",
    "uuid",
    "subprocess",
    "socket",
    "ssl",
    "http",
    "urllib",
    "requests",
    "httpx",
    "aiohttp",
    "shutil",
    "tempfile",
    "threading",
    "secrets",
    "sqlite3",
    "psutil",
    "pathlib",
    "pyarrow",
    "numpy",
    "pandas",
}
FORBIDDEN_CALLS = {"open", "uuid4", "uuid1", "input", "print", "exec", "eval", "__import__", "hash"}
FORBIDDEN_ATTRS = {"now", "utcnow", "today", "time"}
PASSTHROUGH_ALLOWED = {
    "temporalio.client",
    "mlops_factory.batch.limits",
    "mlops_factory.canonical",
    "mlops_factory.contracts.base",
    "mlops_factory.contracts.payload_base",
}


def nondeterminism_findings(source: str) -> list[str]:
    out: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out += [f"import {a.name}" for a in node.names if a.name.split(".")[0] in FORBIDDEN_MODULES]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in FORBIDDEN_MODULES:
                out.append(f"from {node.module} import ...")
            out += [f"from {node.module} import {a.name}" for a in node.names if a.name in FORBIDDEN_CALLS]
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name in FORBIDDEN_CALLS:
                out.append(f"call {name}()")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            out.append(f"attribute .{node.attr}")
        elif isinstance(node, ast.For | ast.comprehension):
            it = node.iter
            if isinstance(it, ast.Set | ast.SetComp) or (
                isinstance(it, ast.Call)
                and isinstance(it.func, ast.Name)
                and it.func.id in ("set", "frozenset")
            ):
                out.append("iteration over a set")
    return out


def passthrough_findings(source: str) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.With) and any(
            "imports_passed_through" in ast.unparse(i.context_expr) for i in node.items
        ):
            for stmt in ast.walk(node):
                if (
                    isinstance(stmt, ast.ImportFrom)
                    and stmt.module
                    and stmt.module not in PASSTHROUGH_ALLOWED
                ):
                    out.append(f"passthrough import of {stmt.module} is not allowed")
    return out


def test_the_workflow_source_has_no_clock_randomness_io_subprocess_or_network() -> None:
    src = WORKFLOW_PY.read_text()
    assert nondeterminism_findings(src) == []
    assert passthrough_findings(src) == []
    # the pure helper the workflow calls under passthrough is as clean
    assert nondeterminism_findings(Path(limits_mod.__file__).read_text()) == []


@pytest.mark.parametrize(
    "bad",
    [
        "import time\n",
        "import os\n",
        "import random\n",
        "import sqlite3\n",
        "from pathlib import Path\n",
        "x = open('f')\n",
        "x = datetime.now()\n",
        "x = time.time()\n",
        "x = hash('a')\n",
        "for k in set(items):\n    pass\n",
        "print('x')\n",
    ],
)
def test_the_lint_flags_each_forbidden_construct(bad: str) -> None:
    assert nondeterminism_findings("import hashlib\n" + bad), bad
    assert nondeterminism_findings(WORKFLOW_PY.read_text() + "\n" + bad), bad  # and it would catch it here
    assert passthrough_findings(
        WORKFLOW_PY.read_text().replace(
            "    from temporalio.client import Client",
            "    from mlops_factory.control.ledger import Ledger\n    from temporalio.client import Client",
            1,
        )
    )


def _activity_calls(source: str) -> list[ast.Call]:
    calls = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in {
                "execute_activity",
                "start_activity",
                "execute_local_activity",
                "start_local_activity",
            }:
                calls.append(node)
    return calls


def _calls_without_a_policy(source: str) -> list[int]:
    bad = []
    for call in _activity_calls(source):
        explicit = [kw for kw in call.keywords if kw.arg == "retry_policy"]
        spread = [
            kw for kw in call.keywords if kw.arg is None and "activity_options" in ast.unparse(kw.value)
        ]
        ok = bool(spread) or (
            len(explicit) == 1
            and not (isinstance(explicit[0].value, ast.Constant) and explicit[0].value.value is None)
        )
        if not ok:
            bad.append(call.lineno)
    return bad


def test_no_activity_that_changes_the_ledger_or_the_files_is_ever_retried() -> None:
    src = WORKFLOW_PY.read_text()
    calls = _activity_calls(src)
    assert len(calls) == 6 and _calls_without_a_policy(src) == []
    opts = workflow.activity_options(
        workflow.BatchJobRequest.model_validate(_request(workflow.job_digest(_key("a"))).model_dump())
    )
    assert opts["retry_policy"].maximum_attempts == 1  # prepare, chunk and finish: never retried
    assert workflow.NO_RETRY.maximum_attempts == 1
    assert opts["cancellation_type"] == workflow.workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED
    assert opts["heartbeat_timeout"].total_seconds() == 60  # a lost worker is noticed
    assert opts["start_to_close_timeout"].total_seconds() == limits_for("lite").max_chunk_minutes * 60
    # only the idempotent read of the kill switch may be retried; release and the others use NO_RETRY
    by_name: dict[str, str] = {}
    for call in calls:
        first = ast.unparse(call.args[0]) if call.args else ""
        policy = next((ast.unparse(kw.value) for kw in call.keywords if kw.arg == "retry_policy"), "options")
        by_name[first] = policy
    assert by_name["CHECK_STOP"] == by_name["JOB_STATE"] == "READ_RETRY"  # the two read-only activities
    assert all(
        v in ("NO_RETRY", "options") for k, v in by_name.items() if k not in ("CHECK_STOP", "JOB_STATE")
    )
    # the same rule as J02 holds for the helper that is also in `orchestration/`
    assert _calls_without_a_policy("workflow.execute_activity(A, req)") == [1]
    assert _calls_without_a_policy("workflow.execute_activity(A, req, retry_policy=None)") == [1]
    assert _calls_without_a_policy("workflow.execute_activity(A, req, **activity_options(req))") == []


def test_the_activity_names_are_the_workflows_and_nothing_else_is_registered() -> None:
    acts = ob.BatchActivities(ROOT)
    names = {getattr(fn, "__temporal_activity_definition").name for fn in ob.activity_list(acts)}
    assert names == {
        workflow.PREPARE,
        workflow.RUN_NEXT_CHUNK,
        workflow.FINISH,
        workflow.RELEASE,
        workflow.CHECK_STOP,
        workflow.JOB_STATE,
    }
    assert (
        workflow.WORKFLOW_NAME == "factory.batch.run"
        and workflow.WORKFLOW_NAME != pipeline_workflows.WORKFLOW_NAME
    )
    wf_src = WORKFLOW_PY.read_text()
    for const in ("PREPARE", "RUN_NEXT_CHUNK", "FINISH", "RELEASE", "CHECK_STOP"):
        assert f"{const}," in wf_src or f"{const}\n" in wf_src  # the workflow schedules each of them
    assert "RELEASE_WAIT" in wf_src


def test_a_start_that_needs_a_decision_is_not_resumed_blindly() -> None:
    assert {"worker_lost", "workflow_cancelled", "kill_switch"} == workflow.RESUMABLE_REASONS
    assert {"completed", "tolerance", "job_cancelled"} == workflow.FINAL_REASONS
    assert not workflow.RESUMABLE_REASONS & workflow.FINAL_REASONS
    for needs_decision in (
        "chunk_failed",
        "blocked",
        "activity_failed",
        "integrity",
        "job_mismatch",
        "over_limit",
    ):
        assert needs_decision not in workflow.RESUMABLE_REASONS | workflow.FINAL_REASONS


# ============================================================================= the command


def _marked_root(base: Path) -> Path:
    root = base / "cli-proj"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "x"\n[tool.mlops-factory]\nroot = true\n')
    return root


def test_submit_is_a_documented_command_that_needs_the_temporal_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from mlops_factory.batch.cli import EXIT_NO_SERVER, EXIT_USAGE, batch_app

    runner = CliRunner()
    helped = runner.invoke(batch_app, ["submit", "--help"])
    assert helped.exit_code == 0 and "--wait" in helped.output and "--profile" in helped.output
    root = _marked_root(tmp_path)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    args = ["submit", "--case", CASE, "--candidate", CAND, "--input", str(tmp_path / "in.parquet")]
    # no supervised server: a clear refusal with its own exit code, and nothing was created
    res = runner.invoke(batch_app, args)
    assert res.exit_code == EXIT_NO_SERVER and "temporal" in res.output.lower()
    assert not (root / ".factory").exists()
    # a chunk above the profile's limit is refused before any server is looked for
    lim = limits_for("lite").max_chunk_rows
    res = runner.invoke(batch_app, [*args, "--chunk-rows", str(lim + 1)])
    assert res.exit_code == EXIT_USAGE and "limit" in res.output
    # a profile above the machine's active one is refused, before a server is looked for
    monkeypatch.setenv("FACTORY_PROFILE", "lite")
    res = runner.invoke(batch_app, [*args, "--profile", "extended"])
    assert res.exit_code == EXIT_USAGE and "above the active profile" in res.output
    monkeypatch.setenv("FACTORY_PROFILE", "standard")
    ok = runner.invoke(batch_app, [*args, "--chunk-rows", str(lim), "--profile", "standard"])
    assert ok.exit_code == EXIT_NO_SERVER  # within the active profile: on to the server


# ===================================================================== review round: profile authority


def _forged(toy: Toy, **kw: Any) -> workflow.BatchJobRequest:
    """A request as a forger could write it (no `build_request`: that refuses what must be refused)."""
    base = job_request(toy, toy.request())
    return base.model_copy(update=kw)


@pytest.fixture()
def loads(toy: Toy, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every candidate load and bundle verification, in order (to prove something happened BEFORE them)."""
    seen: list[str] = []
    real_load, real_verify = run_mod.load_predictor, steps.verified_bundle
    monkeypatch.setattr(
        run_mod, "load_predictor", lambda *a, **k: (seen.append("load"), real_load(*a, **k))[1]
    )
    monkeypatch.setattr(
        steps, "verified_bundle", lambda *a, **k: (seen.append("verify"), real_verify(*a, **k))[1]
    )
    return seen


@pytest.mark.parametrize(
    ("active", "asked", "result"),
    [
        ("lite", None, "lite"),
        ("lite", "lite", "lite"),
        ("standard", None, "standard"),
        ("standard", "lite", "lite"),  # a smaller cap than the machine's is fine
        ("extended", "standard", "standard"),
        ("extended", "extended", "extended"),
    ],
)
def test_the_active_profile_is_the_authority_and_a_request_may_ask_for_less(
    monkeypatch: pytest.MonkeyPatch, active: str, asked: str | None, result: str
) -> None:
    monkeypatch.setenv("FACTORY_PROFILE", active)
    assert steps.effective_profile(asked) == result


@pytest.mark.parametrize(
    ("active", "asked"), [("lite", "standard"), ("lite", "extended"), ("standard", "extended")]
)
def test_a_larger_profile_than_the_machines_is_refused(
    monkeypatch: pytest.MonkeyPatch, active: str, asked: str
) -> None:
    monkeypatch.setenv("FACTORY_PROFILE", active)
    with pytest.raises(BatchLimitError, match="above the active profile"):
        steps.effective_profile(asked)
    with pytest.raises(BatchLimitError):
        steps.effective_profile("huge")


def test_an_undetermined_machine_profile_is_the_most_restrictive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FACTORY_PROFILE", raising=False)
    monkeypatch.setattr(steps, "active_profile", lambda: None)
    assert steps.effective_profile(None) == "lite"
    with pytest.raises(BatchLimitError):
        steps.effective_profile("standard")


def test_extended_asked_on_a_lite_machine_is_refused_before_the_candidate_is_loaded(
    toy: Toy, loads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FACTORY_PROFILE", "lite")
    big = limits_for("extended").max_chunk_rows
    forged = _forged(toy, profile="extended", chunk_size=big)  # the payload itself is valid
    small = _forged(toy, profile="extended")
    loads.clear()
    assert ob.prepare_sync(toy.root, forged, OWNER_A).reason == "over_limit"
    assert ob.run_next_chunk_sync(toy.root, forged, OWNER_A).reason == "over_limit"
    assert ob.finish_sync(toy.root, forged, OWNER_A).reason == "over_limit"
    assert loads == []  # no bundle verification, no load
    # the client side refuses it too, and stages nothing
    with pytest.raises(BatchLimitError):
        ob.build_request(
            toy.paths, case=CASE, candidate=CAND, source=toy.input(), chunk_rows=big, profile="extended"
        )
    assert loads == []
    # and a request that names its own profile 'extended' with a small chunk is refused all the same
    assert ob.prepare_sync(toy.root, small, OWNER_A).reason == "over_limit" and loads == []
    assert load_job(toy.paths.control_db, workflow.job_key_of(small.job)) is None  # nothing was claimed


def test_the_request_profile_defaults_to_the_active_one_and_sets_the_timeout(
    toy: Toy, monkeypatch: pytest.MonkeyPatch
) -> None:
    for active, minutes in (("lite", 10), ("standard", 30), ("extended", 60)):
        monkeypatch.setenv("FACTORY_PROFILE", active)
        req = ob.build_request(toy.paths, case=CASE, candidate=CAND, source=toy.input(), chunk_rows=4)
        assert req.profile == active  # not the old hard-coded "lite"
        assert workflow.activity_options(req)["start_to_close_timeout"].total_seconds() == minutes * 60
    monkeypatch.setenv("FACTORY_PROFILE", "standard")
    smaller = ob.build_request(
        toy.paths, case=CASE, candidate=CAND, source=toy.input(), chunk_rows=4, profile="lite"
    )
    assert smaller.profile == "lite"


# ============================================================================= review round: history bound


def test_a_job_has_at_most_max_chunks_chunks_so_the_history_is_bounded() -> None:
    lim = limits_for("extended")
    lim.check_chunk_count(lim.max_chunks)
    with pytest.raises(BatchLimitError, match="chunks"):
        lim.check_chunk_count(lim.max_chunks + 1)
    # the bound: even all chunks plus the longest wait stay far below Temporal's history limit, with no
    # continue-as-new (the per-chunk budget is re-measured against a real history in the integration test)
    for name in PROFILES:
        n = limits_for(name).max_chunks
        assert limits_mod.history_events_bound(n) < limits_mod.HISTORY_EVENT_LIMIT // 3
    assert limits_for("lite").max_deferrals == limits_mod.MAX_DEFERRALS


def test_too_many_chunks_are_refused_at_submit_and_on_the_server_before_the_load(
    toy: Toy, loads: list[str], tmp_path: Path
) -> None:
    n = limits_for("lite").max_chunks + 1
    path = tmp_path / "many.parquet"
    pq.write_table(pa.table({"row_id": [f"r{i}" for i in range(n)], "x": [1.0] * n, "y": [1.0] * n}), path)
    with pytest.raises(BatchLimitError, match="chunks"):
        ob.build_request(toy.paths, case=CASE, candidate=CAND, source=path, chunk_rows=1)
    assert (
        not (toy.paths.factory / steps.INPUTS_DIR).exists() and loads == []
    )  # nothing staged, nothing loaded
    ok = ob.build_request(toy.paths, case=CASE, candidate=CAND, source=path, chunk_rows=2)  # 501 chunks
    forged = ok.model_copy(update={"chunk_size": 1})  # the server derives the count from the snapshot itself
    loads.clear()
    res = ob.prepare_sync(toy.root, forged, OWNER_A)
    assert (res.status, res.reason) == ("refused", "over_limit") and loads == []
    assert steps.input_row_count(steps.staged_input_path(toy.paths, ok.snapshot)) == n


# ============================================================================= review round: threads


def test_the_profiles_thread_caps_apply_while_loading_and_scoring_and_are_restored(
    toy: Toy, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from threadpoolctl import threadpool_info

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("FACTORY_PROFILE", raising=False)
    seen: dict[str, Any] = {}
    real_load = run_mod.load_predictor

    def snapshot() -> dict[str, Any]:
        return {
            "omp": os.environ.get("OMP_NUM_THREADS"),
            "profile": os.environ.get("FACTORY_PROFILE"),
            "pool": [i["num_threads"] for i in threadpool_info()],
            "torch": getattr(sys.modules.get("torch"), "threads", None),
        }

    def spy_load(paths: FactoryPaths, candidate: str, **kw: Any) -> LoadedCandidate:
        seen["load"] = snapshot()
        return real_load(paths, candidate, **kw)

    original = toy.predictor.predict

    def spy_predict(records: Any) -> Any:
        seen["predict"] = snapshot()
        return original(records)

    class FakeTorch:
        threads = 7

        def get_num_threads(self) -> int:
            return self.threads

        def set_num_threads(self, n: int) -> None:
            self.threads = n

    fake = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake)  # torch "already imported" in this process
    monkeypatch.setattr(run_mod, "load_predictor", spy_load)
    toy.predictor.predict = spy_predict  # type: ignore[method-assign]
    for rows, (profile, owner) in enumerate((("lite", OWNER_A), ("standard", OWNER_B)), start=12):
        n = PROFILES[profile].cpu_threads
        seen.clear()
        req = toy.request(n=rows, name=f"in-{profile}.parquet")  # another input each time: another job
        with toy.session(req, owner=owner, profile=profile) as s:
            s.open()
            assert s.next_chunk().status == "committed"
        assert seen["load"]["omp"] == seen["predict"]["omp"] == str(n)  # what the backends read at load
        assert seen["load"]["profile"] == seen["predict"]["profile"] == profile
        assert (
            seen["load"]["torch"] == seen["predict"]["torch"] == n
        )  # torch's pool, set while the chunk runs
        assert all(t <= n for t in seen["predict"]["pool"] + seen["load"]["pool"])  # BLAS/OpenMP pools
        assert "OMP_NUM_THREADS" not in os.environ and "FACTORY_PROFILE" not in os.environ  # restored
        assert fake.threads == 7  # and torch's own setting is back
    # a session without a profile (the CLI path) touches nothing
    seen.clear()
    with toy.session(toy.request(n=20, name="in-none.parquet"), owner="c" * 32) as s:
        s.open()
        s.next_chunk()
    assert seen["predict"]["omp"] is None


# ===================================================================== review round: remedy and cache


def test_the_process_conflict_names_the_exact_remedy(toy: Toy, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        steps,
        "verified_bundle",
        lambda paths, candidate: (
            SimpleNamespace(case="vision_demo", inference_backend=None),
            BUNDLE,
            toy.root,
        ),
    )
    monkeypatch.setitem(sys.modules, "lightgbm", object())
    with pytest.raises(steps.ProcessConflict) as err:
        toy.session(toy.request())
    assert "factory temporal worker --stop" in str(err.value)
    assert "factory temporal worker --detach" in str(err.value)
    assert "LIMITATION" in (steps.__doc__ or "") and "life of the worker process" in (steps.__doc__ or "")


def test_a_refused_request_leaves_nothing_in_the_cache(toy: Toy) -> None:
    jr = job_request(toy, toy.request())
    cache = ob.PreparedCache()
    with toy.session(toy.request(), owner=OWNER_B) as other:  # another live owner holds the job
        other.open()
        res = ob.prepare_sync(toy.root, jr, OWNER_A, cache)
        assert (res.status, res.reason) == ("refused", "in_progress")
        assert cache.get(jr.job) is None  # a refused prepare holds neither the table nor the Predictor
    forged = jr.model_copy(update={"job": "sha256:" + "ab" * 32})
    assert ob.prepare_sync(toy.root, forged, OWNER_A, cache).reason == "job_mismatch"
    assert cache.get(forged.job) is None and cache.get(jr.job) is None


def test_the_cache_holds_a_job_only_for_its_owner_and_drops_it_when_it_fails_or_ends(toy: Toy) -> None:
    jr = job_request(toy, toy.request(n=12, chunk_rows=4))
    cache = ob.PreparedCache()
    assert ob.prepare_sync(toy.root, jr, OWNER_A, cache).status == "ready"
    assert cache.get(jr.job) is not None  # inserted after open() returned owned
    toy.predictor.fail_with = RuntimeError("boom")
    assert ob.run_next_chunk_sync(toy.root, jr, OWNER_A, None, cache).status == "failed"
    assert cache.get(jr.job) is None  # a failed job keeps no table and no Predictor
    toy.predictor.fail_with = None
    assert ob.prepare_sync(toy.root, jr, OWNER_A, cache).status == "ready"  # taken over after the failure
    while ob.run_next_chunk_sync(toy.root, jr, OWNER_A, None, cache).status == "committed":
        assert cache.get(jr.job) is not None
    assert ob.finish_sync(toy.root, jr, OWNER_A, cache).reason == "completed"
    assert cache.get(jr.job) is None  # an ended job keeps nothing
    # a stranger's chunk step is refused and does not add anything either
    stranger = ob.PreparedCache()
    jr2 = job_request(toy, toy.request(n=8, chunk_rows=4, name="two.parquet"))
    ob.prepare_sync(toy.root, jr2, OWNER_A, ob.PreparedCache())
    assert ob.run_next_chunk_sync(toy.root, jr2, OWNER_B, None, stranger).reason == "lost_owner"
    assert stranger.get(jr2.job) is None


def test_a_cached_job_of_another_case_candidate_or_snapshot_is_not_used(toy: Toy) -> None:
    jr = job_request(toy, toy.request())
    cache = ob.PreparedCache()
    assert ob.prepare_sync(toy.root, jr, OWNER_A, cache).status == "ready"
    hit = cache.get(jr.job)
    assert hit is not None and ob._usable(hit, jr) is hit
    for field, value in (
        ("case", "fraud_demo"),
        ("candidate", "sha256:" + "e5" * 32),
        ("snapshot", "sha256:" + "f6" * 32),
    ):
        assert ob._usable(hit, jr.model_copy(update={field: value})) is None
    # with the same job digest but another case the cached job is not taken for it (it is re-planned: refused)
    wrong = jr.model_copy(update={"case": "fraud_demo"})
    assert ob.prepare_sync(toy.root, wrong, OWNER_A, cache).status == "refused"


# ============================================================================= review round: code digest


def test_only_the_output_deciding_batch_modules_name_the_job(
    toy: Toy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run_mod.OUTPUT_CODE_FILES == ("job.py", "run.py")
    pkg = tmp_path / "batchcopy"
    shutil.copytree(Path(run_mod.__file__).parent, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(run_mod, "BATCH_DIR", pkg)
    base = run_mod.code_digest(toy.predictor, CASE)
    assert base == run_mod.code_digest(toy.predictor, CASE)
    changed: dict[str, bool] = {}
    for f in sorted(pkg.glob("*.py")):
        original = f.read_text()
        f.write_text(original + "\n# an edit\n")
        changed[f.name] = run_mod.code_digest(toy.predictor, CASE) != base
        f.write_text(original)
    assert changed == {
        "__init__.py": False,
        "cli.py": False,
        "job.py": True,  # input checks, the plan, row ids
        "limits.py": False,
        "run.py": True,  # the Predictor call, output types, error codes, chunk and manifest bytes
        "steps.py": False,
        "workflow.py": False,
    }
    monkeypatch.undo()


# ============================================================================= review round: input snapshots


def test_the_snapshot_directory_is_private_and_its_files_too(toy: Toy) -> None:
    digest = steps.stage_input(toy.paths, toy.input())
    directory = toy.paths.factory / steps.INPUTS_DIR
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(steps.staged_input_path(toy.paths, digest).stat().st_mode) == 0o600
    directory.chmod(0o755)  # a loosened directory is tightened again at the next staging
    steps.stage_input(toy.paths, toy.input(name="other.parquet", n=5))
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700


def test_the_temporary_name_is_unpredictable_and_never_followed(
    toy: Toy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    directory = toy.paths.factory / steps.INPUTS_DIR
    directory.mkdir(parents=True, mode=0o700)
    # an attacker who guesses the temporary name plants a link there: O_EXCL | O_NOFOLLOW refuses, the target
    # is never written through
    monkeypatch.setattr(steps.secrets, "token_hex", lambda n: "0123456789abcdef")
    (directory / ".0123456789abcdef.tmp").symlink_to(victim)
    with pytest.raises(OSError):
        steps.stage_input(toy.paths, toy.input())
    assert victim.read_text() == "precious"
    (directory / ".0123456789abcdef.tmp").unlink()
    monkeypatch.undo()
    # two stagings use different temporary names
    names: list[str] = []
    real = steps.secrets.token_hex
    monkeypatch.setattr(steps.secrets, "token_hex", lambda n: (names.append(real(n)), names[-1])[1])
    steps.stage_input(toy.paths, toy.input(name="a.parquet", n=5))
    steps.stage_input(toy.paths, toy.input(name="b.parquet", n=6))
    assert len(set(names)) == 2 and not list(directory.glob(".*.tmp"))
    code = inspect.getsource(steps.stage_input)
    assert "O_TRUNC" not in code and "O_EXCL" in code and "O_NOFOLLOW" in code


@pytest.mark.parametrize(
    "bad",
    [
        "sha256:" + "A" * 64,  # not lowercase hex
        "sha256:" + "a" * 63,
        "sha256:../" + "a" * 61,
        "sha256:" + "a" * 60 + "/../",
        "sha1:" + "a" * 64,
        "../../etc/passwd",
        "",
        None,
    ],
)
def test_a_snapshot_is_named_only_by_a_strict_digest(toy: Toy, bad: Any) -> None:
    with pytest.raises(BatchRequestError):
        steps.staged_input_path(toy.paths, bad)
    assert steps.staged_input_path(toy.paths, "sha256:" + "a" * 64).name == "a" * 64 + ".parquet"


def _snapshot(toy: Toy, name: str, n: int, age_s: float = 0.0) -> str:
    import os

    digest = steps.stage_input(toy.paths, toy.input(n=n, name=name))
    f = steps.staged_input_path(toy.paths, digest)
    t = time.time() - age_s
    os.utime(f, (t, t))
    return digest


def test_purge_keeps_the_input_of_an_unfinished_job_and_removes_the_rest(toy: Toy) -> None:
    day = 86400.0
    unfinished = _snapshot(toy, "unfinished.parquet", 12, age_s=10 * day)  # a failed (resumable) job's input
    done = _snapshot(toy, "done.parquet", 8, age_s=10 * day)  # a completed job's input
    orphan = _snapshot(toy, "orphan.parquet", 6, age_s=10 * day)  # no job at all
    young = _snapshot(toy, "young.parquet", 5, age_s=0.0)
    old = _snapshot(toy, "old.parquet", 7, age_s=3 * day)

    def request_for(digest: str) -> BatchRequest:
        return BatchRequest(
            case=CASE, candidate=CAND, input_path=steps.staged_input_path(toy.paths, digest), chunk_rows=4
        )

    with toy.session(request_for(unfinished), owner=OWNER_A) as s:
        s.open()
        steps.release_job(toy.paths, s.key, OWNER_A, "workflow_cancelled")  # failed, resumable
    with toy.session(request_for(done), owner=OWNER_B) as s:
        s.open()
        run_all(s)
        assert s.finish().state == "completed"
    stray = toy.paths.factory / steps.INPUTS_DIR / "notes.txt"
    stray.write_text("not a snapshot")
    dry = steps.purge_inputs(toy.paths, older_than_days=1, dry_run=True)
    assert set(dry.removed) == {done, orphan, old} and set(dry.kept_unfinished) == {unfinished}
    assert all(
        steps.staged_input_path(toy.paths, d).is_file() for d in (done, orphan, old)
    )  # dry run: nothing
    report = steps.purge_inputs(toy.paths, older_than_days=1)
    assert set(report.removed) == {done, orphan, old}
    assert report.kept_unfinished == (unfinished,) and report.kept_recent == (young,)
    assert steps.staged_input_path(toy.paths, unfinished).is_file()
    assert steps.staged_input_path(toy.paths, young).is_file()
    assert not any(steps.staged_input_path(toy.paths, d).exists() for d in (done, orphan, old))
    assert stray.read_text() == "not a snapshot"  # files that are not snapshots are not touched
    # a snapshot younger than the grace is kept even with --older-than 0 (its job may not have claimed it)
    assert young in steps.purge_inputs(toy.paths).kept_recent
    # once the unfinished job is final (cancelled), its snapshot may go
    with toy.session(request_for(unfinished), owner=OWNER_B) as s:
        s.open()
        assert run_mod.cancel_batch(toy.paths, s.key) == "cancel_requested"
        assert s.finish().state == "cancelled"
    assert unfinished in steps.purge_inputs(toy.paths, older_than_days=1).removed


def test_the_purge_command_prints_digests_and_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from mlops_factory.batch.cli import batch_app

    root = _marked_root(tmp_path)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    res = CliRunner().invoke(batch_app, ["purge-inputs", "--dry-run"])
    assert res.exit_code == 0 and json.loads(res.output) == {
        "dry_run": True,
        "removed": [],
        "kept_unfinished": [],
        "kept_recent": [],
    }
    assert "purge" in (steps.stage_input.__doc__ or "").lower() and "PERSIST" in (steps.__doc__ or "")


# ===================================================================== review round: leases, reports


def test_a_failing_lease_release_is_retried_logged_and_never_silent(
    toy: Toy, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    real = exclusive.release
    calls = {"n": 0}

    def flaky(paths: FactoryPaths, holder: Any) -> bool:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk hiccup")
        return real(paths, holder)

    req = toy.request()
    with toy.session(req) as s:
        s.open()
        monkeypatch.setattr(exclusive, "release", flaky)
        with caplog.at_level("ERROR", logger="mlops_factory.batch"):
            assert s.next_chunk().status == "committed"  # the retry gave the lease back
        assert calls["n"] == 2 and any("release failed" in r.message for r in caplog.records)
        assert exclusive.current_holder(toy.paths) is None

        def broken(paths: FactoryPaths, holder: Any) -> bool:
            calls["n"] += 1
            raise OSError("still broken")

        calls["n"] = 0
        caplog.clear()
        monkeypatch.setattr(exclusive, "release", broken)
        with caplog.at_level("ERROR", logger="mlops_factory.batch"), pytest.raises(steps.LeaseReleaseError):
            s.next_chunk()
        assert (
            calls["n"] == steps.LEASE_RELEASE_ATTEMPTS and len(caplog.records) == steps.LEASE_RELEASE_ATTEMPTS
        )
        assert "OSError" in caplog.text and "still broken" not in caplog.text  # class name only
        assert [c.state for c in s.store.chunks(s.key)][:2] == ["committed", "committed"]  # the chunk is safe
        monkeypatch.setattr(exclusive, "release", real)
        holder = exclusive.current_holder(toy.paths)
        assert holder is not None and holder.kind == steps.LEASE_KIND  # the leak is real: it is reported
        exclusive.release(toy.paths, holder)


def test_a_lease_that_cannot_be_released_ends_the_step_failed_and_gives_the_job_up(
    toy: Toy, monkeypatch: pytest.MonkeyPatch
) -> None:
    jr = job_request(toy, toy.request(n=12, chunk_rows=4))
    assert ob.prepare_sync(toy.root, jr, OWNER_A).status == "ready"
    real = exclusive.release

    def broken(paths: FactoryPaths, holder: Any) -> bool:
        raise OSError("nope")

    monkeypatch.setattr(exclusive, "release", broken)
    res = ob.run_next_chunk_sync(toy.root, jr, OWNER_A)
    assert (res.status, res.reason, res.note) == ("failed", "integrity", "leasereleaseerror")
    job = load_job(toy.paths.control_db, workflow.job_key_of(jr.job))
    assert job is not None and job.state == "failed" and job.last_error == "lease_release_failed"
    holder = exclusive.current_holder(toy.paths)
    monkeypatch.setattr(exclusive, "release", real)
    if holder is not None:
        exclusive.release(toy.paths, holder)


def test_a_job_completed_by_an_earlier_attempt_reports_it(toy: Toy) -> None:
    req = toy.request(n=12, chunk_rows=4)
    s1 = toy.session(req, owner=OWNER_A, lease_s=0.05)
    s1.open()
    s1.next_chunk()
    time.sleep(0.15)
    with toy.session(req, owner=OWNER_B) as s2:
        s2.open()
        run_all(s2)
        assert s2.finish().state == "completed" and s2.summary().attempt == 2
    s1.close()
    jr = job_request(toy, req)
    res = ob.prepare_sync(toy.root, jr, "c" * 32)  # a third owner asks for the finished job
    assert res.status == "final" and res.reason == "completed"
    assert res.resumed is True  # it needed a second attempt
    assert res.facts is not None and res.facts.chunks_committed == res.facts.chunks_total == 3
    assert res.facts.attempt == 2


def test_the_job_state_is_read_without_claiming_anything(toy: Toy) -> None:
    jr = job_request(toy, toy.request(n=8, chunk_rows=4))
    assert ob.job_state_sync(toy.root, jr) is None  # no such job yet
    assert ob.prepare_sync(toy.root, jr, OWNER_A).status == "ready"
    facts = ob.job_state_sync(toy.root, jr)
    assert facts is not None and facts.state == "running"
    assert (facts.chunks_committed, facts.chunks_total) == (0, 2)
    while ob.run_next_chunk_sync(toy.root, jr, OWNER_A).status == "committed":
        pass
    assert ob.finish_sync(toy.root, jr, OWNER_A).reason == "completed"
    done = ob.job_state_sync(toy.root, jr)
    assert done is not None and done.state == "completed" and done.n_failed == 0 and done.manifest_digest


def test_a_running_chunk_stops_on_the_kill_switch_within_seconds(
    toy: Toy, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.control.budget import STOP_FLAG, Budget
    from mlops_factory.control.ledger import Ledger

    toy.predictor = _Predictor(delay_s=0.5)
    toy.predictor._info = dataclasses.replace(toy.predictor._info, max_batch=8)
    monkeypatch.setattr(
        run_mod,
        "load_predictor",
        lambda paths, candidate, **kw: LoadedCandidate(
            candidate=candidate,
            object_digest=BUNDLE,
            bundle_dir=toy.root / "bundle",
            manifest=None,  # type: ignore[arg-type]
            predictor=toy.predictor,
            warmed=True,
        ),
    )
    jr = job_request(toy, toy.request(n=64, chunk_rows=64), heartbeat_s=60)  # a heartbeat only every 20 s
    acts = ob.BatchActivities(toy.root)

    async def scenario() -> tuple[Any, float, int]:
        env = ActivityEnvironment()
        env.info = dataclasses.replace(env.info, workflow_id="batch-anomaly_demo-9-9-9")
        assert (await env.run(acts.prepare, jr)).status == "ready"
        calls = toy.predictor.calls
        task = asyncio.ensure_future(env.run(acts.run_next_chunk, jr))
        await asyncio.sleep(1.0)  # the chunk is under way: a couple of sub-batches are scored
        with Ledger(toy.paths.control_db) as led:
            Budget(led).set_flag(STOP_FLAG, "1", actor="test", reason="make stop")
        t0 = time.monotonic()
        res = await asyncio.wait_for(task, 20)
        return res, time.monotonic() - t0, toy.predictor.calls - calls

    res, waited, scored = asyncio.run(scenario())
    assert res.status == "interrupted"  # the activity stopped the chunk itself: no workflow cancel was needed
    assert waited < 4.0 and 1 <= scored < 8  # about one poll plus one sub-batch, not the rest of the chunk
    key = workflow.job_key_of(jr.job)
    assert list(run_mod.checkpoint_dir(toy.paths, key).iterdir()) == []  # nothing of it was written
    with BatchStore.open(toy.paths.control_db) as store:
        job = store.job(key)
        assert store.chunks(key)[0].state == "pending" and job is not None and job.state == "running"
