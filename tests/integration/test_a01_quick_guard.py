"""A01-S3 (M11): the run skeleton of Quick modeling with a real lease, a real kill switch and a real ledger.

Covers: manifest, request and step files are written atomically (fsync, rename) and verified by digest;
resume takes only `stopped` and crashed (`running`, lease free) runs, from the stored copy of the data,
skipping completed steps, and refuses a digest mismatch (`run_corrupt`), a code version change
(`code_changed`) and a failed run (`not_resumable`) while a succeeded run returns its stored result; the
test-claim protocol (B1); the exclusive lease is taken for the whole run (busy: exit 73, no run directory);
the kill switch set stops before the run directory exists (exit 75, one audit event), unreadable is exit 1;
audit events (entity `quick_run`, at-least-once, with `attempt`) hold no value and no job or budget row is
ever created.

No network. The lease and ledger live in a temporary project.
"""

from __future__ import annotations

import json
import os
import sqlite3
import traceback
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_factory.canonical import digest_file
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import guard
from mlops_factory.quick import intake as intake_module
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.guard import RunSession, start_resume, start_run
from mlops_factory.quick.ids import QuickPaths, new_run_id
from mlops_factory.quick.manifest import (
    QUICK_FORMAT,
    RunManifest,
    RunStore,
    atomic_write_bytes,
    changed_libraries,
    library_versions,
)
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import (
    STEP_NAMES,
    BaselineResult,
    BaselineScore,
    ColumnRef,
    ColumnRoles,
    FamilyTune,
    FeatureMapEntry,
    FeatureResult,
    FinalResult,
    IntakeResult,
    MetricInterval,
    ProfileResult,
    RecordResult,
    ReportResult,
    ScreenResult,
    SplitCounts,
    SplitResult,
    StepResult,
    TuneResult,
    Verdict,
)
from mlops_factory.quick.steps import (
    ResumeAction,
    RunOutcome,
    StepContext,
    StepSpec,
    TestClaimAction,
    check_test_claim,
    claim_test,
    decide_resume,
    emit_once,
    result_counts,
    run_steps,
    verify_run,
)
from mlops_factory.runtime import exclusive

CANARY = "CANARY_5d0e77"
D = "sha256:" + "ab" * 32
D2 = "sha256:" + "cd" * 32


# ----------------------------------------------------------------------------- helpers


@pytest.fixture
def proj(tmp_path: Path) -> FactoryPaths:
    paths = FactoryPaths(tmp_path / "proj")
    paths.root.mkdir()
    return paths


@pytest.fixture
def data_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame(
        {
            "amount": rng.normal(size=n),
            "kind": np.where(np.arange(n) % 2 == 0, f"{CANARY}-a", f"{CANARY}-b"),
            "y": np.arange(n) % 2,
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _request(data: Path, **kw: Any) -> QuickRequest:
    return QuickRequest(data=str(data), target="y", **kw)


def _refusal(fn: Callable[[], object]) -> QuickError:
    with pytest.raises(QuickError) as info:
        fn()
    return info.value


def _enter(factory: Callable[[], AbstractContextManager[RunSession]]) -> Callable[[], None]:
    def go() -> None:
        with factory():
            pass

    return go


def _everything_about(err: BaseException) -> str:
    return " ".join([str(err), repr(err), "".join(traceback.format_exception(err))])


def _set_kill_switch(paths: FactoryPaths, value: str = "1") -> None:
    with Ledger(paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, value, actor="test", reason="a01 test")


def _events(paths: FactoryPaths, run_id: str | None = None) -> list[dict[str, Any]]:
    with Ledger(paths.control_db) as led:
        rows = led.events(run_id) if run_id else led.events()
    return [e for e in rows if e["entity"] == "quick_run"]


def _quick_dirs(paths: FactoryPaths) -> list[str]:
    root = paths.factory / "quick"
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


def _table_counts(paths: FactoryPaths) -> dict[str, int]:
    with Ledger(paths.control_db) as led:
        return {
            t: int(led.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
            for t in ("jobs", "trials", "requests", "reservations", "reservation_scopes", "charges", "outbox")
        }


def _fake(name: str, data_sha256: str = D) -> StepResult:
    ref = ColumnRef(position=0, name="amount")
    if name == "intake":
        return IntakeResult(
            input_format="csv",
            file_bytes=10,
            n_rows=120,
            n_columns_file=3,
            n_columns_used=3,
            dtype_counts={"numeric": 2, "bool": 0, "datetime": 0, "object": 1},
            data_sha256=data_sha256,
        )
    if name == "profile":
        return ProfileResult(
            n_rows_in=120,
            n_rows=120,
            target_missing_dropped=0,
            task="binary",
            roles=ColumnRoles(target=ColumnRef(position=2, name="y"), features=(ref,)),
        )
    if name == "split":
        return SplitResult(
            strategy="stratified",
            seed=42,
            counts=SplitCounts(n_train=84, n_valid=18, n_test=18),
            realised_ratios=(0.7, 0.15, 0.15),
            assignment_digest=D,
        )
    if name == "screen":
        return ScreenResult(columns_checked=2)
    if name == "features":
        return FeatureResult(
            mapping=(FeatureMapEntry(source=ref, treatment="numeric", n_features=1),),
            n_features=1,
            expanded_matrix_bytes=8,
            transformer_digest=D,
        )
    if name == "baseline":
        return BaselineResult(
            primary_metric="average_precision",
            dummy=BaselineScore(name="dummy", valid_value=0.5),
            linear=BaselineScore(name="linear", valid_value=0.6),
        )
    if name == "tune":
        return TuneResult(
            direction="maximize",
            trials_requested=20,
            families=(FamilyTune(family="hgb", allocated_trials=20, completed=20, failed=0, best_value=0.7),),
            best_family="hgb",
            best_value=0.7,
        )
    if name == "final":
        return FinalResult(
            primary_metric="average_precision",
            direction="maximize",
            best_family="hgb",
            n_test=18,
            test_value=0.7,
            interval=MetricInterval(metric="average_precision", method="paired_bootstrap"),
            verdict_vs_dummy="better",
            verdict_vs_linear="no_detectable_difference",
            model_digests={"final": D, "dummy": D2},
        )
    if name == "record":
        return RecordResult(mlflow_experiment="quick/x", n_runs=3)
    return ReportResult(files=("report.md",), summary_digest=D)


class Recorder:
    """Fake steps that count their calls, can stop, crash or fail on demand."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail: dict[str, BaseException] = {}

    def specs(self) -> list[StepSpec]:
        def make(name: str) -> StepSpec:
            def run(ctx: StepContext) -> StepResult:
                self.calls.append(name)
                if name in self.fail:
                    raise self.fail[name]
                result = _fake(name, ctx.manifest.data_sha256 or D)
                if isinstance(result, FinalResult):  # the real final step claims the test split first
                    ctx.claim_test(result.model_digests)
                return result

            return StepSpec(name, run)

        return [make(n) for n in STEP_NAMES]


class Crash(BaseException):  # a process that dies: not an Exception, so nothing handles it
    pass


class Sink:
    """A fake emit that records (kind, detail) and can fail."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Mapping[str, object]]] = []
        self.fail_on: str | None = None

    def __call__(self, kind: str, detail: Mapping[str, object]) -> object:
        if self.fail_on is not None and f"{kind}:{detail.get('step')}" == self.fail_on:
            raise sqlite3.OperationalError("ledger unavailable")
        self.events.append((kind, dict(detail)))
        return len(self.events)


def _fresh_store(tmp_path: Path, request: QuickRequest | None = None) -> tuple[RunStore, RunManifest]:
    fp = FactoryPaths(tmp_path / "p")
    qp = QuickPaths(fp, new_run_id())
    qp.create_run_dirs()
    store = RunStore(qp)
    req = request or QuickRequest(data="d.csv", target="y")
    manifest = RunManifest.new(qp.run_id, req)
    store.create(req, manifest)
    return store, manifest


# ============================================================================= atomic writes and digests


def test_atomic_write_fsyncs_the_file_then_renames_then_fsyncs_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace
    fds: dict[int, str] = {}
    real_open = os.open

    def spy_open(path: Any, flags: int, *a: Any, **k: Any) -> int:
        fd = real_open(path, flags, *a, **k)
        fds[fd] = "dir" if flags & getattr(os, "O_DIRECTORY", 0) else "file"
        return fd

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(
        os, "fsync", lambda fd: (order.append(f"fsync-{fds.get(fd, '?')}"), real_fsync(fd))[1]
    )
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b))[1])
    target = tmp_path / "m.json"
    atomic_write_bytes(target, b"hello")
    assert order == ["fsync-file", "replace", "fsync-dir"]
    assert target.read_bytes() == b"hello"
    assert (target.stat().st_mode & 0o777) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["m.json"]  # no temporary file is left behind


def test_a_crash_between_the_temporary_write_and_the_rename_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "m.json"
    atomic_write_bytes(target, b"old")

    def boom(a: Any, b: Any) -> None:
        raise OSError("disk went away")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write_bytes(target, b"new")
    monkeypatch.undo()
    assert target.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["m.json"]  # the temporary file was removed


def test_a_crash_while_writing_the_manifest_leaves_the_previous_manifest_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, manifest = _fresh_store(tmp_path)
    changed = manifest.with_step("intake", "done", result_digest=D)
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("killed")))
    with pytest.raises(OSError):
        store.write_manifest(changed)
    monkeypatch.undo()
    assert store.read_manifest().steps["intake"].state == "pending"  # the old one, intact and verifying


def test_files_are_private_and_the_request_roundtrips(tmp_path: Path) -> None:
    req = QuickRequest(data="d.csv", target="y", exclude=["a"], seed=9)
    store, _ = _fresh_store(tmp_path, req)
    for p in (store.paths.request_path, store.paths.manifest_path):
        assert (p.stat().st_mode & 0o777) == 0o600
    assert store.read_request() == req


def test_every_file_is_digest_checked_and_a_tamper_is_run_corrupt(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    digest = store.write_step("screen", _fake("screen"))
    assert store.read_step("screen", digest) == _fake("screen")
    path = store.paths.manifest_path
    original = path.read_text()
    doc = json.loads(original)

    def tamper(mutate: Callable[[dict[str, Any]], None]) -> None:
        d = json.loads(original)
        mutate(d)
        path.write_text(json.dumps(d))
        err = _refusal(store.read_manifest)
        assert (err.reason, err.exit_code) == (Reason.run_corrupt, 1)
        path.write_text(original)
        store.read_manifest()  # restored: reads again

    tamper(lambda d: d["body"].update(state="succeeded"))  # content changed, digest not
    tamper(lambda d: d.update(digest="sha256:" + "0" * 64))
    tamper(lambda d: d.update(extra=1))
    tamper(lambda d: d["body"]["steps"]["intake"].update(state="done"))
    for broken in (
        "",
        "{",
        "[]",
        '{"digest": 1, "body": {}}',
        '{"digest": "x"}',
        original.replace('"run_id"', '"run_idx"'),
    ):
        path.write_text(broken)
        assert _refusal(store.read_manifest).reason is Reason.run_corrupt
    path.write_text(original)
    assert doc["digest"].startswith("sha256:")
    # a manifest that belongs to another run
    other = QuickPaths(store.paths.factory_paths, new_run_id())
    other.create_run_dirs()
    other.manifest_path.write_text(original)
    assert _refusal(RunStore(other).read_manifest).reason is Reason.run_corrupt
    # the request
    rq = store.paths.request_path.read_text()
    store.paths.request_path.write_text(rq.replace('"y"', '"z"'))
    assert _refusal(store.read_request).reason is Reason.run_corrupt
    # a step file: content, wrong step, wrong expected digest, missing
    sp = store.paths.step_path("screen")
    text = sp.read_text()
    sp.write_text(text.replace('"columns_checked":2', '"columns_checked":3'))
    assert _refusal(lambda: store.read_step("screen", digest)).reason is Reason.run_corrupt
    sp.write_text(text)
    assert (
        _refusal(lambda: store.read_step("screen", D)).reason is Reason.run_corrupt
    )  # manifest says otherwise
    sp.unlink()
    assert _refusal(lambda: store.read_step("screen", digest)).reason is Reason.run_corrupt
    assert manifest.run_id == store.paths.run_id


def test_step_results_must_match_their_step(tmp_path: Path) -> None:
    store, _ = _fresh_store(tmp_path)
    with pytest.raises(ValueError):
        store.write_step("split", _fake("screen"))
    with pytest.raises(ValueError):
        store.write_step("unknown", _fake("screen"))


def test_the_manifest_has_no_column_names_values_or_paths(tmp_path: Path) -> None:
    req = QuickRequest(
        data=str(tmp_path / f"{CANARY}_secret_file.csv"),
        target=f"{CANARY}_target",
        exclude=[f"{CANARY}_id"],
        time_column=f"{CANARY}_when",
    )
    store, manifest = _fresh_store(tmp_path, req)
    text = store.paths.manifest_path.read_text()
    assert CANARY not in text and "secret_file" not in text
    body = json.loads(text)["body"]
    assert set(body) == {
        "quick_format",
        "run_id",
        "request_digest",
        "profile",
        "libraries",
        "data_sha256",
        "state",
        "steps",
        "attempt",
        "test_claim",
        "test_evaluations",
        "artifacts",
        "ledger_emitted",
        "reason",
        "exit_code",
        "exception",
        "created_at",
        "updated_at",
    }
    assert set(body["steps"]) == set(STEP_NAMES)
    assert all(set(s) == {"state", "result_digest", "attempt", "reason"} for s in body["steps"].values())
    assert body["quick_format"] == QUICK_FORMAT == 1 and body["state"] == "running" and body["attempt"] == 1
    assert set(body["libraries"]) == {"numpy", "pandas", "scikit-learn", "optuna", "pyarrow"}
    # the request is where the typed names live, and it is not in the manifest's readable file
    assert CANARY in store.paths.request_path.read_text()
    assert manifest.request_digest == req.digest()


def test_step_results_hold_no_value_names_and_are_stable() -> None:
    for name in STEP_NAMES:
        r = _fake(name)
        dumped = json.dumps(r.model_dump(mode="json"))
        assert CANARY not in dumped
        assert r.digest() == type(r).model_validate(r.model_dump(mode="json")).digest()
    assert (
        _fake("final").digest()
        != FinalResult.model_validate({**_fake("final").model_dump(), "test_value": 0.71}).digest()
    )
    assert result_counts(_fake("split")) == {"seed": 42}  # top-level integer counts only
    assert set(Verdict.__args__) == {"better", "worse", "no_detectable_difference", "inconclusive"}  # type: ignore[attr-defined]
    with pytest.raises(Exception):
        FinalResult.model_validate({**_fake("final").model_dump(), "test_value": float("nan")})
    with pytest.raises(Exception):
        FinalResult.model_validate({**_fake("final").model_dump(), "verdict_vs_dummy": "passed"})
    with pytest.raises(Exception):
        ScreenResult.model_validate({"columns_checked": 1, "raw_rows": [1]})


# ============================================================================= the step runner and resume


def _run(
    store: RunStore, manifest: RunManifest, rec: Recorder, sink: Sink | None = None, **kw: Any
) -> RunOutcome:
    return run_steps(store, manifest, rec.specs(), emit=sink, **kw)


def test_a_full_run_checkpoints_every_step_and_succeeds(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    rec, sink = Recorder(), Sink()
    out = _run(store, manifest, rec, sink)
    assert (out.state, out.exit_code, out.reason) == ("succeeded", 0, None)
    assert rec.calls == list(STEP_NAMES) and out.ran == list(STEP_NAMES)
    final = store.read_manifest()
    assert final.state == "succeeded" and final.exit_code == 0
    for name in STEP_NAMES:
        st = final.steps[name]
        assert (st.state, st.attempt) == ("done", 1) and st.result_digest == _fake(name).digest()
        assert store.read_step(name, st.result_digest) == _fake(name)
        assert store.paths.step_path(name).exists()
    kinds = [k for k, _ in sink.events]
    assert kinds == ["step_done"] * 10 + ["finished"]
    assert [d["step"] for k, d in sink.events if k == "step_done"] == list(STEP_NAMES)
    assert all(d["attempt"] == 1 for _, d in sink.events)
    assert set(final.ledger_emitted) == {f"step_done:{n}" for n in STEP_NAMES} | {"finished"}
    assert sink.events[0][1]["counts"] == {
        "file_bytes": 10,
        "n_rows": 120,
        "n_columns_file": 3,
        "n_columns_used": 3,
    }


def test_a_step_result_is_on_disk_before_the_manifest_says_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, manifest = _fresh_store(tmp_path)
    seen: list[tuple[str, bool]] = []
    real = store.write_manifest

    def spy(m: RunManifest) -> None:
        for name, st in m.steps.items():
            if st.state == "done":
                seen.append((name, store.paths.step_path(name).exists()))
        real(m)

    monkeypatch.setattr(store, "write_manifest", spy)
    _run(store, manifest, Recorder())
    assert seen and all(exists for _, exists in seen)


def test_kill_switch_between_steps_stops_with_75_and_resume_skips_the_done_steps(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    rec, sink = Recorder(), Sink()

    def before(name: str) -> None:
        if name == "screen":
            raise QuickError(Reason.kill_switch_set)

    out = _run(store, manifest, rec, sink, before_step=before)
    assert (out.state, out.exit_code, out.reason) == ("stopped", 75, "kill_switch_set")
    assert rec.calls == ["intake", "profile", "split"]
    m = store.read_manifest()
    assert m.state == "stopped" and m.exit_code == 75 and m.reason == "kill_switch_set"
    assert m.done_steps() == ["intake", "profile", "split"] and m.steps["screen"].state == "pending"
    assert [k for k, _ in sink.events].count("stopped") == 1
    # resume: stopped continues
    assert decide_resume(m) is ResumeAction.CONTINUE
    resumed = m.touch(state="running", attempt=m.attempt + 1, reason=None, exit_code=None)
    store.write_manifest(resumed)
    rec2 = Recorder()
    out2 = _run(store, resumed, rec2, sink)
    assert rec2.calls == list(STEP_NAMES[3:])  # the three done steps were not run again
    assert (out2.state, out2.exit_code) == ("succeeded", 0)
    assert out2.results["intake"] == _fake("intake")  # loaded, verified, handed to later steps
    kinds = [k for k, _ in sink.events]
    assert kinds.count("step_done") == 10 and kinds.count("finished") == 1 and kinds.count("stopped") == 1


def test_a_stop_inside_a_step_also_ends_stopped_and_the_step_runs_again(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    rec = Recorder()
    rec.fail["tune"] = QuickError(Reason.kill_switch_set)
    out = _run(store, manifest, rec)
    assert (out.state, out.exit_code) == ("stopped", 75)
    m = store.read_manifest()
    assert m.steps["tune"].state == "pending" and m.steps["tune"].attempt == 1
    rec2 = Recorder()
    out2 = _run(store, m.with_state("running"), rec2)
    assert rec2.calls == ["tune", "final", "record", "report"] and out2.state == "succeeded"
    assert store.read_manifest().steps["tune"].attempt == 2


def test_a_crash_leaves_running_and_resume_continues_as_crashed(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    rec = Recorder()
    rec.fail["features"] = Crash()
    with pytest.raises(Crash):
        _run(store, manifest, rec)
    m = store.read_manifest()
    assert m.state == "running" and m.done_steps() == ["intake", "profile", "split", "screen"]
    assert m.steps["features"].state == "pending" and m.steps["features"].attempt == 1
    assert (
        decide_resume(m) is ResumeAction.CONTINUE
    )  # the caller holds the lease: a running run is a crashed one
    rec2 = Recorder()
    out = _run(store, m, rec2)
    assert rec2.calls == ["features", "baseline", "tune", "final", "record", "report"]
    assert out.state == "succeeded" and store.read_manifest().steps["features"].attempt == 2


def test_a_quick_error_in_a_step_fails_the_run_with_its_reason_and_exit_code(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    rec, sink = Recorder(), Sink()
    rec.fail["split"] = QuickError(Reason.split_too_small, train=5)
    out = _run(store, manifest, rec, sink)
    assert (out.state, out.reason, out.exit_code) == ("failed", "split_too_small", 1)
    m = store.read_manifest()
    assert (m.state, m.reason, m.exit_code) == ("failed", "split_too_small", 1)
    assert m.steps["split"].state == "failed" and m.steps["split"].reason == "split_too_small"
    assert m.done_steps() == ["intake", "profile"]
    assert (
        "failed",
        {"reason": "split_too_small", "step": "split", "exception": None, "attempt": 1},
    ) in sink.events
    err = _refusal(lambda: decide_resume(m))
    assert (err.reason, err.exit_code) == (Reason.not_resumable, 1)


def test_an_unexpected_exception_is_internal_error_with_only_the_class_name(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    rec, sink = Recorder(), Sink()
    rec.fail["profile"] = ValueError(f"bad cell {CANARY}")
    out = _run(store, manifest, rec, sink)
    assert (out.state, out.reason, out.exit_code, out.exception) == (
        "failed",
        "internal_error",
        1,
        "ValueError",
    )
    m = store.read_manifest()
    assert (m.reason, m.exception) == ("internal_error", "ValueError")
    for text in (
        store.paths.manifest_path.read_text(),
        json.dumps(sink.events, default=str),
        repr(out.exception),
    ):
        assert CANARY not in text


def test_a_step_returning_the_wrong_type_fails_as_internal_error(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    specs = [StepSpec("intake", lambda _p: _fake("screen"))]
    out = run_steps(store, manifest, specs)
    assert (out.state, out.reason) == ("failed", "internal_error")


def test_specs_must_be_known_unique_and_in_order(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    ok = Recorder().specs()
    for bad in ([ok[1], ok[0]], [ok[0], ok[0]], [StepSpec("nope", ok[0].run)]):
        with pytest.raises(ValueError):
            run_steps(store, manifest, bad)


def test_a_partial_spec_list_leaves_the_run_running_not_succeeded(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    out = run_steps(store, manifest, Recorder().specs()[:3])
    assert out.state == "running" and store.read_manifest().state == "running"


def test_a_done_step_is_skipped_only_when_its_digest_verifies(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    rec = Recorder()
    rec.fail["split"] = Crash()
    with pytest.raises(Crash):
        _run(store, manifest, rec)
    m = store.read_manifest()
    p = store.paths.step_path("profile")
    p.write_text(p.read_text().replace('"task":"binary"', '"task":"regression"'))
    rec2 = Recorder()
    err = _refusal(lambda: _run(store, m, rec2))
    assert (err.reason, err.exit_code) == (Reason.run_corrupt, 1)
    assert rec2.calls == []  # nothing ran on top of a result that does not verify


def test_resume_refuses_a_changed_code_version(tmp_path: Path) -> None:
    _, manifest = _fresh_store(tmp_path)
    stopped = manifest.with_state("stopped", reason="kill_switch_set", exit_code=75)
    assert decide_resume(stopped) is ResumeAction.CONTINUE
    future = stopped.model_copy(update={"quick_format": 2})
    err = _refusal(lambda: decide_resume(future))
    assert (err.reason, err.exit_code) == (Reason.code_changed, 1)
    libs = library_versions()
    for lib in ("numpy", "pandas", "scikit-learn", "optuna"):
        major, minor, *_ = libs[lib].split(".")
        bumped = f"{major}.{int(minor) + 1}.0" if minor.isdigit() else "0.0.0"
        err2 = _refusal(
            lambda lib=lib, bumped=bumped: decide_resume(stopped, current_libraries={**libs, lib: bumped})
        )  # type: ignore[misc]
        assert err2.reason is Reason.code_changed and err2.detail["libraries"] == [lib]
    # a patch release or a different pyarrow does not block a resume
    patched = {**libs, "numpy": libs["numpy"] + ".post1", "pyarrow": "0.0.1"}
    assert decide_resume(stopped, current_libraries=patched) is ResumeAction.CONTINUE
    assert changed_libraries({"numpy": "unknown"}, libs) == ["numpy", "pandas", "scikit-learn", "optuna"]


def test_resume_matrix_for_every_state(tmp_path: Path) -> None:
    _, manifest = _fresh_store(tmp_path)
    assert decide_resume(manifest.with_state("running")) is ResumeAction.CONTINUE
    assert decide_resume(manifest.with_state("stopped", reason="kill_switch_set", exit_code=75)) is (
        ResumeAction.CONTINUE
    )
    assert decide_resume(manifest.with_state("succeeded", exit_code=0)) is ResumeAction.RETURN_STORED
    err = _refusal(lambda: decide_resume(manifest.with_state("failed", reason="no_model", exit_code=1)))
    assert err.reason is Reason.not_resumable
    # a succeeded run is returned as stored even after the libraries changed (nothing is recomputed)
    assert decide_resume(manifest.with_state("succeeded"), current_libraries={}) is ResumeAction.RETURN_STORED


def test_verify_run_checks_the_stored_copy_of_the_data(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    df = pd.DataFrame({"a": [1, 2, 3], "y": [0, 1, 0]})
    store.paths.frame_path.parent.mkdir(exist_ok=True)
    df.to_parquet(store.paths.frame_path)
    intake = _fake("intake")
    assert isinstance(intake, IntakeResult)
    intake = intake.model_copy(update={"frame_digest": digest_file(store.paths.frame_path)})
    digest = store.write_step("intake", intake)
    m = manifest.with_step("intake", "done", result_digest=digest)
    store.write_manifest(m)
    assert set(verify_run(store, m)) == {"intake"}
    df.assign(a=[9, 9, 9]).to_parquet(store.paths.frame_path)  # the copy changed
    err = _refusal(lambda: verify_run(store, m))
    assert (err.reason, err.detail["file"]) == (Reason.run_corrupt, "frame")
    store.paths.frame_path.unlink()
    assert _refusal(lambda: verify_run(store, m)).detail["why"] == "missing"


def test_ledger_emission_is_at_least_once_and_attempt_tells_duplicates_apart(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    rec, sink = Recorder(), Sink()
    sink.fail_on = "step_done:profile"  # the ledger is unavailable at the second step's event
    with pytest.raises(sqlite3.OperationalError):
        _run(store, manifest, rec, sink)
    m = store.read_manifest()
    assert m.done_steps() == ["intake", "profile"]  # the checkpoint exists though the event did not go out
    assert m.ledger_emitted == ("step_done:intake",)  # recorded only after it was emitted
    assert m.state == "running"  # an audit failure does not fail the run: it can resume
    # resume (a new attempt): the missing event is emitted first, the recorded one is not repeated
    sink.fail_on = None
    m2 = m.touch(attempt=2)
    store.write_manifest(m2)
    out = _run(store, m2, Recorder(), sink)
    assert out.state == "succeeded"
    done = [d for k, d in sink.events if k == "step_done"]
    assert [d["step"] for d in done].count("intake") == 1
    profile = [d for d in done if d["step"] == "profile"]
    assert len(profile) == 1 and profile[0]["attempt"] == 2
    # a crash between the emit and the recording duplicates the event: same key, different attempt
    again = emit_once(store, "x:once", "step_done", {"step": "x"}, sink)
    assert "x:once" in again.ledger_emitted and emit_once(store, "x:once", "step_done", {"step": "x"}, sink)
    assert len([d for k, d in sink.events if d.get("step") == "x"]) == 1  # recorded: not repeated
    lost = store.read_manifest()
    store.write_manifest(  # the manifest write that was lost, and then the next execution (attempt 3)
        lost.touch(ledger_emitted=tuple(k for k in lost.ledger_emitted if k != "x:once"), attempt=3)
    )
    emit_once(store, "x:once", "step_done", {"step": "x"}, sink)
    dup = [d for k, d in sink.events if d.get("step") == "x"]
    assert [d["attempt"] for d in dup] == [lost.attempt, 3]  # duplicated, distinguishable by attempt


# ============================================================================= the test claim (B1)


def test_test_claim_protocol_all_branches(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    models = {"final": D, "dummy": D2}
    assert manifest.test_claim is None and manifest.test_evaluations == 0
    # (3) no declaration yet: declare
    assert check_test_claim(manifest, models, predictions_saved=False) is TestClaimAction.CLAIM
    # predictions without a declaration cannot happen in this order: tampering
    err = _refusal(lambda: check_test_claim(manifest, models, predictions_saved=True))
    assert (err.reason, err.exit_code) == (Reason.run_corrupt, 1)
    claimed = claim_test(manifest, models)
    assert claimed.test_claim is not None and claimed.test_claim.model_digests == models
    assert claimed.test_evaluations == 1 and manifest.test_claim is None  # pure: the input is not modified
    store.write_manifest(claimed)  # persisted (fsync) before the test split is touched
    persisted = store.read_manifest()
    assert persisted.test_claim == claimed.test_claim and persisted.test_evaluations == 1
    # declared, predictions saved: reuse, never evaluate again
    assert check_test_claim(persisted, models, predictions_saved=True) is TestClaimAction.REUSE_PREDICTIONS
    # declared, no predictions, same models: the same models may predict again
    assert check_test_claim(persisted, models, predictions_saved=False) is TestClaimAction.RECOMPUTE
    # declared with other models: test_already_used, in every state of the predictions
    other = {"final": D2, "dummy": D2}
    for saved in (False, True):
        e = _refusal(lambda saved=saved: check_test_claim(persisted, other, predictions_saved=saved))  # type: ignore[misc]
        assert (e.reason, e.exit_code) == (Reason.test_already_used, 1)
    assert _refusal(lambda: check_test_claim(persisted, {"final": D}, predictions_saved=False)).reason is (
        Reason.test_already_used
    )  # a different set of names is a different set of models
    # a second declaration: the same models change nothing, other models are refused; evaluations stay 1
    assert claim_test(persisted, models) is persisted
    assert _refusal(lambda: claim_test(persisted, other)).reason is Reason.test_already_used
    assert persisted.test_evaluations == 1


def test_test_claim_rejects_empty_or_malformed_digests(tmp_path: Path) -> None:
    _, manifest = _fresh_store(tmp_path)
    for bad in ({}, {"final": "not-a-digest"}, {"final": D, "dummy": "sha256:xyz"}):
        with pytest.raises(ValueError):
            claim_test(manifest, bad)
        with pytest.raises(ValueError):
            check_test_claim(manifest, bad, predictions_saved=False)


def test_the_claim_survives_a_crash_and_blocks_a_different_model_on_resume(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    store.write_manifest(claim_test(manifest, {"final": D}))
    after_crash = store.read_manifest()  # what a resumed process reads
    assert check_test_claim(after_crash, {"final": D}, predictions_saved=False) is TestClaimAction.RECOMPUTE
    assert _refusal(lambda: check_test_claim(after_crash, {"final": D2}, predictions_saved=False)).reason is (
        Reason.test_already_used
    )


# ====================================================== the lease, the kill switch, the audit


def test_start_run_creates_the_run_holds_the_lease_and_records_started(
    proj: FactoryPaths, data_csv: Path
) -> None:
    req = _request(data_csv)
    with start_run(proj, req) as session:
        rid = session.paths.run_id
        assert session.action == "new" and session.limits.profile == "lite"
        assert session.paths.run_dir.is_dir() and session.paths.request_path.exists()
        holder = exclusive.current_holder(proj)
        assert holder is not None and (holder.kind, holder.detail) == ("training", f"quick:{rid}")
        assert holder.pid == os.getpid()
        assert session.store.read_request() == req
        m = session.store.read_manifest()
        assert (
            m.state == "running"
            and m.data_sha256 == "sha256:" + __import__("hashlib").sha256(data_csv.read_bytes()).hexdigest()
        )
        assert m.request_digest == req.digest() and m.ledger_emitted == ("started",)
        with pytest.raises(exclusive.ExclusiveBusy):  # a second training is refused while the run is active
            exclusive.acquire(proj, "training")
    assert exclusive.current_holder(proj) is None  # released when the run's block ends
    ev = _events(proj, rid)
    assert [e["kind"] for e in ev] == ["started"]
    assert ev[0]["detail"] == {"request_digest": req.digest(), "data_sha256": m.data_sha256, "attempt": 1}
    assert ev[0]["entity"] == "quick_run" and ev[0]["actor"] == "quick"


def test_the_lease_is_held_across_all_steps_and_released_after_a_failure(
    proj: FactoryPaths, data_csv: Path
) -> None:
    holders: list[Any] = []

    def spy(_p: Mapping[str, StepResult]) -> StepResult:
        holders.append(exclusive.current_holder(proj))
        raise QuickError(Reason.too_few_rows)

    with pytest.raises(QuickError) as info, start_run(proj, _request(data_csv)) as s:
        out = run_steps(s.store, s.manifest, [StepSpec("intake", spy)], emit=s.emit)
        assert out.state == "failed"
        raise QuickError(Reason(out.reason or "internal_error"))
    assert holders and holders[0] is not None and holders[0].kind == "training"
    assert info.value.run_created is True and info.value.run_id is not None
    assert exclusive.current_holder(proj) is None


def test_busy_lease_is_exit_73_and_creates_no_run_directory(proj: FactoryPaths, data_csv: Path) -> None:
    with exclusive.hold(proj, "training", detail="some other training"):
        err = _refusal(_enter(lambda: start_run(proj, _request(data_csv))))
    assert (err.reason, err.exit_code) == (Reason.lease_busy, 73)
    assert err.run_created is False and err.run_id is not None
    assert _quick_dirs(proj) == [] and not (proj.factory / "reports" / "quick").exists()
    assert _events(proj) == []  # a refusal before the run is not a quick_run event
    with exclusive.hold(proj, "load_test", detail="locust"):  # a load test excludes it too
        assert _refusal(_enter(lambda: start_run(proj, _request(data_csv)))).exit_code == 73
    assert _quick_dirs(proj) == []


def test_kill_switch_set_is_exit_75_no_run_directory_one_stopped_event(
    proj: FactoryPaths, data_csv: Path
) -> None:
    _set_kill_switch(proj)
    rid = new_run_id()
    err = _refusal(_enter(lambda: start_run(proj, _request(data_csv), run_id=rid)))
    assert (err.reason, err.exit_code, err.run_id, err.run_created) == (
        Reason.kill_switch_set,
        75,
        rid,
        False,
    )
    assert _quick_dirs(proj) == []
    assert exclusive.current_holder(proj) is None  # the lease was never taken
    ev = _events(proj)
    assert len(ev) == 1 and (ev[0]["kind"], ev[0]["entity_id"]) == ("stopped", rid)
    assert ev[0]["detail"] == {"reason": "kill_switch_set", "attempt": 1, "run_created": False}
    # cleared: the next run starts
    _set_kill_switch(proj, "0")
    with start_run(proj, _request(data_csv)) as s:
        assert s.paths.run_dir.is_dir()


def test_kill_switch_unreadable_is_exit_1_and_no_run_directory(proj: FactoryPaths, data_csv: Path) -> None:
    proj.factory.mkdir()
    proj.control_db.write_bytes(b"this is not a sqlite database " * 20)
    err = _refusal(_enter(lambda: start_run(proj, _request(data_csv))))
    assert (err.reason, err.exit_code, err.run_created) == (Reason.kill_switch_unknown, 1, False)
    assert (
        _quick_dirs(proj) == []
    )  # and the best-effort `failed` event could not be written: no exception from it


def test_kill_switch_unknown_leaves_a_best_effort_failed_event_when_the_ledger_is_writable(
    proj: FactoryPaths, data_csv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(_root: Path) -> bool:
        raise QuickError(Reason.kill_switch_unknown)

    monkeypatch.setattr(guard, "kill_switch_state", unreadable)
    rid = new_run_id()
    err = _refusal(_enter(lambda: start_run(proj, _request(data_csv), run_id=rid)))
    assert (err.reason, err.exit_code) == (Reason.kill_switch_unknown, 1)
    ev = _events(proj)
    assert [(e["kind"], e["entity_id"]) for e in ev] == [("failed", rid)]
    assert ev[0]["detail"]["reason"] == "kill_switch_unknown"
    assert _quick_dirs(proj) == []


def test_kill_switch_state_reads_the_real_flag(proj: FactoryPaths) -> None:
    assert guard.kill_switch_state(proj.root) is False  # no database: not set
    _set_kill_switch(proj)
    assert guard.kill_switch_state(proj.root) is True
    _set_kill_switch(proj, "0")
    assert guard.kill_switch_state(proj.root) is False
    check = guard.running_kill_switch(proj.root)
    check("intake")
    _set_kill_switch(proj)
    err = _refusal(lambda: check("screen"))
    assert (err.reason, err.exit_code) == (Reason.kill_switch_set, 75)
    assert _events(proj) == []  # the running check writes no event: the runner records the stop


def test_start_order_path_then_header_then_kill_switch_then_lease(
    proj: FactoryPaths, data_csv: Path, tmp_path: Path
) -> None:
    _set_kill_switch(proj)
    bad_ext = tmp_path / "x.txt"
    bad_ext.write_text("a,y\n1,2\n")
    with exclusive.hold(proj, "training", detail="busy"):
        # the path (exit 1) is judged before the kill switch (75) and the lease (73)
        assert _refusal(_enter(lambda: start_run(proj, _request(bad_ext)))).reason is Reason.path_refused
        # then the header: a missing column (64)
        e = _refusal(_enter(lambda: start_run(proj, QuickRequest(data=str(data_csv), target="nope"))))
        assert (e.reason, e.exit_code) == (Reason.column_not_found, 64)
        # then the metric against the task argument (64)
        bad_metric = QuickRequest(data=str(data_csv), target="y", task="regression", metric="accuracy")
        assert _refusal(_enter(lambda: start_run(proj, bad_metric))).reason is Reason.metric_not_allowed
        # then the kill switch (75) before the lease (73)
        assert _refusal(_enter(lambda: start_run(proj, _request(data_csv)))).exit_code == 75
    assert _events(proj) == [] or {e["kind"] for e in _events(proj)} == {"stopped"}
    assert len(_events(proj)) == 1  # only the kill switch refusal made an event
    _set_kill_switch(proj, "0")
    with exclusive.hold(proj, "training", detail="busy"):
        assert _refusal(_enter(lambda: start_run(proj, _request(data_csv)))).exit_code == 73
    assert _quick_dirs(proj) == []


def test_start_run_refuses_a_header_without_header_row_and_a_symlink(
    proj: FactoryPaths, data_csv: Path, tmp_path: Path
) -> None:
    nohead = tmp_path / "n.csv"
    nohead.write_text("1,2,3\n4,5,6\n")
    assert _refusal(_enter(lambda: start_run(proj, _request(nohead)))).reason is Reason.header_missing
    link = tmp_path / "l.csv"
    link.symlink_to(data_csv)
    assert _refusal(_enter(lambda: start_run(proj, _request(link)))).reason is Reason.path_refused
    inside = proj.factory / "data" / "raw"
    inside.mkdir(parents=True)
    (inside / "d.csv").write_bytes(data_csv.read_bytes())
    assert _refusal(_enter(lambda: start_run(proj, _request(inside / "d.csv")))).reason is Reason.path_refused
    assert _quick_dirs(proj) == []


def test_profile_minutes_limit_is_checked_before_anything(proj: FactoryPaths, data_csv: Path) -> None:
    req = QuickRequest(data=str(data_csv), target="y", minutes=31)  # lite allows 30
    err = _refusal(_enter(lambda: start_run(proj, req)))
    assert (err.reason, err.exit_code) == (Reason.invalid_argument, 64)
    assert _quick_dirs(proj) == [] and _events(proj) == []


def test_audit_events_hold_no_job_or_budget_rows_and_the_chain_verifies(
    proj: FactoryPaths, data_csv: Path
) -> None:
    with start_run(proj, _request(data_csv)) as s:
        out = run_steps(s.store, s.manifest, Recorder().specs(), emit=s.emit)
        rid = s.paths.run_id
    assert out.state == "succeeded"
    ev = _events(proj, rid)
    assert [e["kind"] for e in ev] == ["started", *["step_done"] * 10, "finished"]
    assert all(e["entity"] == "quick_run" and e["actor"] == "quick" for e in ev)
    assert all(e["detail"]["attempt"] == 1 for e in ev)
    step_events = [e for e in ev if e["kind"] == "step_done"]
    assert [e["detail"]["step"] for e in step_events] == list(STEP_NAMES)
    sha = RunStore(QuickPaths(proj, rid)).read_manifest().data_sha256
    assert [e["detail"]["result_digest"] for e in step_events] == [
        _fake(n, sha or D).digest() for n in STEP_NAMES
    ]
    counts = _table_counts(proj)
    assert counts == {t: 0 for t in counts}, counts  # no job, trial, request, reservation or charge
    with Ledger(proj.control_db) as led:
        assert led.verify_chain() == []
        assert not [e for e in led.events() if e["entity"] in ("job", "budget", "reservation")]


def test_audit_detail_is_sanitised(proj: FactoryPaths) -> None:
    rid = new_run_id()
    guard.audit(
        proj,
        rid,
        "step_done",
        "quick",
        step="intake",
        digest=D,
        count=3,
        metric=0.5,
        nan=float("nan"),
        evil=f"{CANARY}\n<script>",
        obj=object(),
        counts={"rows": 5, "Bad Key": 1},
        BadKey=1,
    )
    (event,) = _events(proj, rid)
    detail = event["detail"]
    assert (
        detail["digest"] == D and detail["count"] == 3 and detail["metric"] == 0.5 and detail["nan"] is None
    )
    assert detail["evil"] == "<redacted>" and detail["obj"] == "<redacted>"
    assert detail["counts"] == {"rows": 5} and "BadKey" not in detail and detail["attempt"] == 1
    assert CANARY not in json.dumps(event, default=str)
    with pytest.raises(ValueError):
        guard.audit(proj, rid, "job_started")


def test_audit_is_at_least_once_the_same_event_may_appear_twice_with_attempts(proj: FactoryPaths) -> None:
    rid = new_run_id()
    emit = guard.make_emit(proj, rid)
    emit("step_done", {"step": "profile", "attempt": 1})
    emit("step_done", {"step": "profile", "attempt": 2})
    ev = _events(proj, rid)
    assert [e["detail"]["attempt"] for e in ev] == [1, 2] and len({e["seq"] for e in ev}) == 2


def test_a_failed_run_is_audited_and_not_resumable(proj: FactoryPaths, data_csv: Path) -> None:
    rec = Recorder()
    rec.fail["split"] = QuickError(Reason.split_too_small)
    with start_run(proj, _request(data_csv)) as s:
        out = run_steps(s.store, s.manifest, rec.specs(), emit=s.emit)
        rid = s.paths.run_id
    assert out.state == "failed"
    ev = _events(proj, rid)
    assert [e["kind"] for e in ev] == ["started", "step_done", "step_done", "failed"]
    assert ev[-1]["detail"]["reason"] == "split_too_small" and ev[-1]["detail"]["step"] == "split"
    err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err.reason, err.exit_code) == (Reason.not_resumable, 1)
    assert err.run_id == rid and err.run_created is True


# ============================================================================= resume through the guard


def _stopped_run(proj: FactoryPaths, data: Path, stop_at: str = "screen") -> tuple[str, Recorder]:
    """A real run that the kill switch stops before `stop_at`, with a stored copy of the data."""
    rec = Recorder()
    df = pd.read_csv(data)
    with start_run(proj, _request(data)) as s:
        calls = {"n": 0}

        def intake_with_copy(ctx: StepContext) -> StepResult:
            rec.calls.append("intake")
            frame_digest = intake_module.write_frame(s.paths, df)  # the helper A06 uses for the stored copy
            r = _fake("intake", ctx.manifest.data_sha256 or D)
            assert isinstance(r, IntakeResult)
            return r.model_copy(update={"frame_digest": frame_digest})

        specs = rec.specs()
        specs[0] = StepSpec("intake", intake_with_copy)

        def before(name: str) -> None:
            calls["n"] += 1
            if name == stop_at:
                _set_kill_switch(proj)
            s.before_step(name)

        out = run_steps(s.store, s.manifest, specs, before_step=before, emit=s.emit)
        assert (out.state, out.exit_code) == ("stopped", 75)
        return s.paths.run_id, rec


def test_resume_a_stopped_run_continues_from_the_stored_copy_and_skips_done_steps(
    proj: FactoryPaths, data_csv: Path
) -> None:
    rid, rec = _stopped_run(proj, data_csv)
    assert rec.calls == ["intake", "profile", "split"]
    assert exclusive.current_holder(proj) is None  # the stop released the lease
    # the kill switch is still set: resume is refused with 75 and one more stopped event (run unchanged)
    before = QuickPaths(proj, rid).manifest_path.read_text()
    err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err.reason, err.exit_code, err.run_created) == (Reason.kill_switch_set, 75, True)
    assert QuickPaths(proj, rid).manifest_path.read_text() == before
    stopped = [e for e in _events(proj, rid) if e["kind"] == "stopped"]
    assert [e["detail"]["attempt"] for e in stopped] == [1, 2]  # the in-run stop, then the refused resume
    # cleared; the original file is gone: the stored copy is what a resume uses
    _set_kill_switch(proj, "0")
    data_csv.unlink()
    with start_resume(proj, rid) as s:
        assert s.action == "continue" and s.manifest.attempt == 2 and s.manifest.state == "running"
        assert set(s.results) == {"intake", "profile", "split"}
        assert exclusive.current_holder(proj) is not None  # the lease is held again for the resumed run
        rec2 = Recorder()
        out = run_steps(s.store, s.manifest, rec2.specs()[3:], before_step=s.before_step, emit=s.emit)
        assert rec2.calls == list(STEP_NAMES[3:]) and out.state == "succeeded"
    ev = _events(proj, rid)
    kinds = [e["kind"] for e in ev]
    assert kinds.count("started") == 1 and kinds.count("finished") == 1
    assert [e["detail"]["step"] for e in ev if e["kind"] == "step_done"] == list(
        STEP_NAMES
    )  # no duplicates here
    assert max(e["detail"]["attempt"] for e in ev if e["kind"] == "finished") == 2
    assert _table_counts(proj) == {t: 0 for t in _table_counts(proj)}


def test_resume_a_succeeded_run_returns_the_stored_result_without_a_lease(
    proj: FactoryPaths, data_csv: Path
) -> None:
    with start_run(proj, _request(data_csv)) as s:
        run_steps(s.store, s.manifest, Recorder().specs(), emit=s.emit)
        rid = s.paths.run_id
    with exclusive.hold(proj, "training", detail="busy"), start_resume(proj, rid) as s2:  # no lease is needed
        assert s2.action == "return_stored" and s2.manifest.state == "succeeded"
        assert s2.results["final"] == _fake("final") and set(s2.results) == set(STEP_NAMES)
    _set_kill_switch(proj)  # nor does the kill switch matter for returning what is stored
    with start_resume(proj, rid) as s3:
        assert s3.action == "return_stored"
    assert len(_events(proj, rid)) == 12  # started + 10 step_done + finished: nothing was added


def test_resume_a_corrupt_succeeded_run_is_refused(proj: FactoryPaths, data_csv: Path) -> None:
    with start_run(proj, _request(data_csv)) as s:
        run_steps(s.store, s.manifest, Recorder().specs(), emit=s.emit)
        rid = s.paths.run_id
    p = QuickPaths(proj, rid).step_path("final")
    p.write_text(p.read_text().replace('"test_value":0.7', '"test_value":0.9'))
    err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err.reason, err.exit_code) == (Reason.run_corrupt, 1)


def test_resume_a_crashed_run_when_the_lease_is_free_and_refuse_with_73_when_it_is_not(
    proj: FactoryPaths, data_csv: Path
) -> None:
    rec = Recorder()
    rec.fail["features"] = Crash()
    with pytest.raises(Crash), start_run(proj, _request(data_csv)) as s:
        run_steps(s.store, s.manifest, rec.specs(), emit=s.emit)
    rid = s.paths.run_id
    assert (
        QuickPaths(proj, rid).exists() and RunStore(QuickPaths(proj, rid)).read_manifest().state == "running"
    )
    assert (
        exclusive.current_holder(proj) is None
    )  # the process that crashed let go of the lease on its way out
    # running while another training holds the lease: not resumable now (73), nothing changes
    with exclusive.hold(proj, "training", detail="someone else"):
        err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err.reason, err.exit_code, err.run_created) == (Reason.lease_busy, 73, True)
    assert RunStore(QuickPaths(proj, rid)).read_manifest().attempt == 1
    # lease free: the run is crashed and continues
    with start_resume(proj, rid) as s2:
        assert s2.action == "continue" and s2.manifest.attempt == 2
        out = run_steps(s2.store, s2.manifest, Recorder().specs(), before_step=s2.before_step, emit=s2.emit)
        assert out.state == "succeeded" and out.ran == list(STEP_NAMES[4:])


def test_resume_refuses_code_changed_and_an_unknown_or_malformed_run(
    proj: FactoryPaths, data_csv: Path
) -> None:
    rid, _ = _stopped_run(proj, data_csv)
    _set_kill_switch(proj, "0")
    qp = QuickPaths(proj, rid)
    store = RunStore(qp)
    old = store.read_manifest()
    store.write_manifest(old.model_copy(update={"quick_format": 2}))
    err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err.reason, err.exit_code) == (Reason.code_changed, 1)
    assert exclusive.current_holder(proj) is None  # the lease was released
    store.write_manifest(old)
    missing = new_run_id()
    e2 = _refusal(_enter(lambda: start_resume(proj, missing)))
    assert (e2.reason, e2.exit_code) == (Reason.run_not_found, 64)
    for bad in ("", "x", rid.upper(), "../" + rid, rid + "x"):
        e3 = _refusal(_enter(lambda bad=bad: start_resume(proj, bad)))  # type: ignore[misc]
        assert (e3.reason, e3.exit_code) == (Reason.run_not_found, 64)
    assert _quick_dirs(proj) == [rid]


def test_resume_a_run_whose_stored_copy_changed_is_run_corrupt(proj: FactoryPaths, data_csv: Path) -> None:
    rid, _ = _stopped_run(proj, data_csv)
    _set_kill_switch(proj, "0")
    qp = QuickPaths(proj, rid)
    pd.DataFrame({"amount": [1.0], "y": [1]}).to_parquet(qp.frame_path)  # someone replaced the copy
    err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err.reason, err.exit_code, err.detail["file"]) == (Reason.run_corrupt, 1, "frame")
    assert exclusive.current_holder(proj) is None


def test_runs_are_independent(proj: FactoryPaths, data_csv: Path) -> None:
    ids = []
    for _ in range(2):
        with start_run(proj, _request(data_csv)) as s:
            run_steps(s.store, s.manifest, Recorder().specs(), emit=s.emit)
            ids.append(s.paths.run_id)
    a, b = ids
    assert a != b and _quick_dirs(proj) == sorted(ids)
    import shutil

    shutil.rmtree(QuickPaths(proj, a).run_dir)  # a person deletes one run
    with start_resume(proj, b) as s2:
        assert s2.action == "return_stored"
    assert _refusal(_enter(lambda: start_resume(proj, a))).reason is Reason.run_not_found


def test_no_canary_reaches_the_manifest_the_steps_or_the_ledger_through_a_whole_run(
    proj: FactoryPaths, data_csv: Path
) -> None:
    from mlops_factory.quick import intake

    req = _request(data_csv, exclude=["amount"])
    with start_run(proj, req) as s:
        frame, facts = intake.load_frame(data_csv, req, s.limits, proj)
        assert frame["kind"].iloc[0].startswith(CANARY)  # the data does contain it
        specs = [StepSpec("intake", lambda _p: facts)]
        run_steps(s.store, s.manifest, specs, emit=s.emit)
        rid = s.paths.run_id
        rd = s.paths.run_dir
    blobs: list[str] = []
    for p in rd.rglob("*"):
        if p.is_file() and p.name != "request.json":
            blobs.append(p.read_text(errors="replace"))
    blobs.append(json.dumps(_events(proj), default=str))
    assert CANARY not in " ".join(blobs)
    assert "amount" not in (rd / "manifest.json").read_text()  # not even a column name in the readable file
    assert rid in " ".join(blobs)


# ======================================================================== review fixes: the test claim (B1)
#
# These run the REAL `run_steps` with steps that follow the protocol of design 18 section 5.10 through the
# `StepContext` (what A04's final step does), never a hand-written manifest.


class FinalProbe:
    """A `final` step written like the real one: claim -> save predictions -> record their digest -> result.

    `die_at` names the point where the process dies (a `Crash`, i.e. a BaseException) or stops (75)."""

    def __init__(self, models: Mapping[str, str], die_at: str | None = None, stop: bool = False) -> None:
        self.models = dict(models)
        self.die_at = die_at
        self.stop = stop
        self.actions: list[TestClaimAction] = []
        self.predictions_computed = 0
        self.claim_seen_before_predictions: list[bool] = []

    def _maybe_die(self, point: str) -> None:
        if self.die_at == point:
            raise QuickError(Reason.kill_switch_set) if self.stop else Crash()

    def __call__(self, ctx: StepContext) -> StepResult:
        self._maybe_die("before_claim")
        action = ctx.test_claim_action(self.models)
        self.actions.append(action)
        ctx.claim_test(self.models)
        self._maybe_die("after_claim")
        path = ctx.paths.artifact_path("final_predictions")
        if action is not TestClaimAction.REUSE_PREDICTIONS:
            self.claim_seen_before_predictions.append(ctx.manifest.test_claim is not None)
            self.predictions_computed += 1
            atomic_write_bytes(path, b"predictions-of-" + b"+".join(v.encode() for v in self.models.values()))
            self._maybe_die("after_preds_file")
            ctx.save_predictions_digest(digest_file(path))
        self._maybe_die("after_digest")
        result = _fake("final")
        assert isinstance(result, FinalResult)
        return result.model_copy(
            update={
                "model_digests": self.models,
                "predictions_digest": digest_file(path),
            }
        )


def _specs_with_final(
    final: Callable[[StepContext], StepResult], *, rec: Recorder | None = None
) -> list[StepSpec]:
    specs = (rec or Recorder()).specs()
    return [StepSpec("final", final) if sp.name == "final" else sp for sp in specs]


def test_the_claim_is_persisted_on_the_happy_path(proj: FactoryPaths, data_csv: Path) -> None:
    probe = FinalProbe({"final": D, "dummy": D2})
    with start_run(proj, _request(data_csv)) as s:
        out = run_steps(s.store, s.manifest, _specs_with_final(probe), emit=s.emit)
        rid = s.paths.run_id
    assert (out.state, out.exit_code) == ("succeeded", 0)
    for m in (
        out.manifest,
        RunStore(QuickPaths(proj, rid)).read_manifest(),
    ):  # what the runner returns, and the file
        assert m.state == "succeeded" and m.test_evaluations == 1
        assert m.test_claim is not None and m.test_claim.model_digests == {"final": D, "dummy": D2}
        preds = digest_file(QuickPaths(proj, rid).artifact_path("final_predictions"))
        assert m.test_claim.predictions_digest == preds == m.artifacts["final_predictions"]
    assert probe.claim_seen_before_predictions == [True]  # the claim was on disk before the predictions
    assert probe.actions == [TestClaimAction.CLAIM]
    with start_resume(proj, rid) as s2:  # a finished run still verifies against its claim
        assert s2.action == "return_stored" and s2.manifest.test_evaluations == 1


def test_a_stale_manifest_passed_to_run_steps_never_overwrites_the_stored_claim(tmp_path: Path) -> None:
    store, stale = _fresh_store(tmp_path)
    store.update_manifest(lambda m: claim_test(m, {"final": D}))  # the file moved on after `stale` was read
    assert stale.test_claim is None
    probe = FinalProbe({"final": D})
    out = run_steps(store, stale, _specs_with_final(probe))
    assert out.state == "succeeded" and probe.actions == [TestClaimAction.RECOMPUTE]
    m = store.read_manifest()
    assert m.test_claim is not None and m.test_claim.model_digests == {"final": D} and m.test_evaluations == 1
    assert out.manifest.test_claim == m.test_claim
    with pytest.raises(ValueError):
        run_steps(store, RunManifest.new(new_run_id(), QuickRequest(data="d.csv", target="y")), [])


@pytest.mark.parametrize("stop", [False, True], ids=["crash", "kill_switch"])
@pytest.mark.parametrize(
    ("die_at", "expected_action", "predictions_on_resume"),
    [
        ("after_claim", TestClaimAction.RECOMPUTE, 1),
        ("after_preds_file", TestClaimAction.RECOMPUTE, 1),  # the file exists but was never recorded
        ("after_digest", TestClaimAction.REUSE_PREDICTIONS, 0),  # recorded: never evaluated again
    ],
)
def test_claim_matrix_same_model_on_resume(
    proj: FactoryPaths,
    data_csv: Path,
    die_at: str,
    expected_action: TestClaimAction,
    predictions_on_resume: int,
    stop: bool,
) -> None:
    models = {"final": D, "dummy": D2}
    first = FinalProbe(models, die_at=die_at, stop=stop)
    if stop:
        with start_run(proj, _request(data_csv)) as s:
            out = run_steps(s.store, s.manifest, _specs_with_final(first), emit=s.emit)
            rid = s.paths.run_id
        assert (out.state, out.exit_code) == ("stopped", 75)
    else:
        with pytest.raises(Crash), start_run(proj, _request(data_csv)) as s:
            run_steps(s.store, s.manifest, _specs_with_final(first), emit=s.emit)
        rid = s.paths.run_id
    survived = RunStore(QuickPaths(proj, rid)).read_manifest()
    assert survived.test_claim is not None and survived.test_evaluations == 1  # the claim is on disk
    assert survived.test_claim.model_digests == models
    again = FinalProbe(models)  # the same models after a restart
    with start_resume(proj, rid) as s2:
        out2 = run_steps(
            s2.store, s2.manifest, _specs_with_final(again), before_step=s2.before_step, emit=s2.emit
        )
    assert out2.state == "succeeded"
    assert again.actions == [expected_action] and again.predictions_computed == predictions_on_resume
    final = RunStore(QuickPaths(proj, rid)).read_manifest()
    assert final.test_evaluations == 1 and final.test_claim is not None
    assert final.test_claim.model_digests == models and final.test_claim.predictions_digest is not None


@pytest.mark.parametrize("stop", [False, True], ids=["crash", "kill_switch"])
@pytest.mark.parametrize("die_at", ["after_claim", "after_preds_file", "after_digest"])
def test_claim_matrix_a_retrained_model_on_resume_is_test_already_used(
    proj: FactoryPaths, data_csv: Path, die_at: str, stop: bool
) -> None:
    """After the claim, a different model digest set can never be evaluated: not before the predictions were
    saved, not after. The run ends `failed`, and the claim and the evaluation count do not change."""
    models = {"final": D, "dummy": D2}
    first = FinalProbe(models, die_at=die_at, stop=stop)
    if stop:
        with start_run(proj, _request(data_csv)) as s:
            run_steps(s.store, s.manifest, _specs_with_final(first), emit=s.emit)
            rid = s.paths.run_id
    else:
        with pytest.raises(Crash), start_run(proj, _request(data_csv)) as s:
            run_steps(s.store, s.manifest, _specs_with_final(first), emit=s.emit)
        rid = s.paths.run_id
    before = RunStore(QuickPaths(proj, rid)).read_manifest().test_claim
    retrained = FinalProbe({"final": D2, "dummy": D2})
    with start_resume(proj, rid) as s2:
        out = run_steps(
            s2.store, s2.manifest, _specs_with_final(retrained), before_step=s2.before_step, emit=s2.emit
        )
    assert (out.state, out.reason, out.exit_code) == ("failed", "test_already_used", 1)
    assert retrained.predictions_computed == 0  # the test split was not touched again
    after = RunStore(QuickPaths(proj, rid)).read_manifest()
    assert after.test_claim == before and after.test_evaluations == 1
    assert after.test_claim is not None and after.test_claim.model_digests == models
    err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert err.reason is Reason.not_resumable  # and the run cannot be resumed to try again


def test_a_crash_before_the_claim_lets_a_different_model_claim_on_resume(
    proj: FactoryPaths, data_csv: Path
) -> None:
    first = FinalProbe({"final": D}, die_at="before_claim")
    with pytest.raises(Crash), start_run(proj, _request(data_csv)) as s:
        run_steps(s.store, s.manifest, _specs_with_final(first), emit=s.emit)
    rid = s.paths.run_id
    assert RunStore(QuickPaths(proj, rid)).read_manifest().test_claim is None
    other = FinalProbe({"final": D2})
    with start_resume(proj, rid) as s2:
        out = run_steps(
            s2.store, s2.manifest, _specs_with_final(other), before_step=s2.before_step, emit=s2.emit
        )
    assert out.state == "succeeded" and other.actions == [TestClaimAction.CLAIM]
    m = RunStore(QuickPaths(proj, rid)).read_manifest()
    assert m.test_claim is not None and m.test_claim.model_digests == {"final": D2}


def test_the_context_claim_is_idempotent_and_refuses_other_models(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    ctx = StepContext(store, "final", {})
    first = ctx.claim_test({"final": D})
    assert first.test_claim is not None
    again = ctx.claim_test({"final": D})
    assert again.test_claim == first.test_claim  # same models: nothing changes (not even `at`)
    assert _refusal(lambda: ctx.claim_test({"final": D2})).reason is Reason.test_already_used
    assert store.read_manifest().test_claim == first.test_claim and ctx.manifest.test_evaluations == 1
    for bad in ({}, {"final": "nope"}):
        with pytest.raises(ValueError):
            ctx.claim_test(bad)
    assert manifest.test_claim is None  # the snapshot the caller holds is not modified


def test_save_predictions_digest_checks_the_file_and_the_claim(tmp_path: Path) -> None:
    store, _ = _fresh_store(tmp_path)
    ctx = StepContext(store, "final", {})
    path = store.paths.artifact_path("final_predictions")
    atomic_write_bytes(path, b"p1")
    err = _refusal(lambda: ctx.save_predictions_digest(digest_file(path)))
    assert (err.reason, err.detail["why"]) == (Reason.run_corrupt, "no_claim")  # saved before a claim
    ctx.claim_test({"final": D})
    wrong = _refusal(lambda: ctx.save_predictions_digest(D))  # a digest that is not the file's
    assert (wrong.reason, wrong.detail["why"]) == (Reason.run_corrupt, "digest_mismatch")
    with pytest.raises(ValueError):
        ctx.save_predictions_digest("nope")
    assert not ctx.predictions_saved()
    saved = ctx.save_predictions_digest(digest_file(path))
    assert saved.test_claim is not None and saved.test_claim.predictions_digest == digest_file(path)
    assert ctx.save_predictions_digest(digest_file(path)).test_claim == saved.test_claim  # the same: nothing
    assert ctx.predictions_saved()
    atomic_write_bytes(path, b"p2")  # another evaluation
    assert _refusal(lambda: ctx.predictions_saved()).detail["why"] == "digest_mismatch"
    other = digest_file(path)
    assert _refusal(lambda: ctx.save_predictions_digest(other)).reason is Reason.test_already_used


def test_step_context_prior_is_typed_ordered_and_a_misuse_is_an_internal_error(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    seen: dict[str, object] = {}

    def profile(ctx: StepContext) -> StepResult:
        seen["intake"] = ctx.prior("intake", IntakeResult)  # the typed accessor: no cast in the step
        assert ctx.has_prior("intake") and not ctx.has_prior("split")
        for name, kind, exc in (
            ("intake", ProfileResult, TypeError),  # a result of another type
            ("split", SplitResult, ValueError),  # a later step
            ("profile", ProfileResult, ValueError),  # itself
            ("nope", IntakeResult, ValueError),
        ):
            with pytest.raises(exc):
                ctx.prior(name, kind)
        return _fake("profile")

    specs = Recorder().specs()
    specs[1] = StepSpec("profile", profile)
    out = run_steps(store, manifest, specs[:2])
    assert out.state == "running" and out.ran == ["intake", "profile"]
    assert seen["intake"] == _fake("intake")
    # a step that asks for a result that does not exist, or the wrong type, fails as internal_error
    for wrong, exc_name in ((lambda c: c.prior("intake", ScreenResult), "TypeError"),):
        s2, m2 = _fresh_store(tmp_path / "again")
        out2 = run_steps(s2, m2, [StepSpec("intake", lambda c: _fake("intake")), StepSpec("profile", wrong)])
        assert (out2.state, out2.reason, out2.exception) == ("failed", "internal_error", exc_name)
    s3, m3 = _fresh_store(tmp_path / "third")
    out3 = run_steps(
        s3, m3, [StepSpec("profile", lambda c: c.prior("intake", IntakeResult))]
    )  # intake not run
    assert (out3.state, out3.exception) == ("failed", "LookupError")


def test_the_context_manifest_is_a_fresh_read_every_time(tmp_path: Path) -> None:
    store, _ = _fresh_store(tmp_path)
    ctx = StepContext(store, "final", {})
    before = ctx.manifest
    store.update_manifest(lambda m: m.with_emitted("something"))
    assert "something" in ctx.manifest.ledger_emitted and "something" not in before.ledger_emitted
    assert ctx.manifest is not ctx.manifest  # a new object per access: nothing is cached
    assert ctx.store is store and ctx.paths is store.paths and ctx.step == "final"
    with pytest.raises(ValueError):
        StepContext(store, "not_a_step", {})


def test_a_recorded_artifact_survives_the_runner_and_is_verified_on_resume(
    proj: FactoryPaths, data_csv: Path
) -> None:
    def tune(ctx: StepContext) -> StepResult:
        (ctx.paths.models_dir / "m1.json").write_text('{"w": 1}')
        ctx.record_artifact("models")
        ctx.paths.study_path.write_bytes(b"sqlite-bytes")
        ctx.record_artifact("study_db")
        return _fake("tune")

    rec = Recorder()
    rec.fail["final"] = QuickError(Reason.kill_switch_set)
    specs = rec.specs()
    specs[6] = StepSpec("tune", tune)
    with start_run(proj, _request(data_csv)) as s:
        out = run_steps(s.store, s.manifest, specs, emit=s.emit)  # stops at final
        rid = s.paths.run_id
        assert out.state == "stopped"
    qp = QuickPaths(proj, rid)
    m = RunStore(qp).read_manifest()
    assert set(m.artifacts) == {"models", "study_db"}  # kept by the runner's later writes (stop path)
    assert m.artifacts["study_db"] == digest_file(qp.study_path)
    with start_resume(proj, rid) as s2:  # intact: resumes
        assert s2.manifest.artifacts == m.artifacts
    for tamper, name in (
        (lambda: (qp.models_dir / "m1.json").write_text('{"w": 2}'), "models"),
        (lambda: (qp.models_dir / "extra.json").write_text("{}"), "models"),
        (lambda: qp.study_path.write_bytes(b"other"), "study_db"),
    ):
        tamper()
        err = _refusal(_enter(lambda: start_resume(proj, rid)))
        assert (err.reason, err.detail["file"], err.detail["why"]) == (
            Reason.run_corrupt,
            name,
            "digest_mismatch",
        )
        assert exclusive.current_holder(proj) is None
        (qp.models_dir / "extra.json").unlink(missing_ok=True)
        (qp.models_dir / "m1.json").write_text('{"w": 1}')
        qp.study_path.write_bytes(b"sqlite-bytes")
    qp.study_path.unlink()
    assert _refusal(_enter(lambda: start_resume(proj, rid))).detail["why"] == "missing"


def test_the_saved_predictions_are_verified_on_resume(proj: FactoryPaths, data_csv: Path) -> None:
    probe = FinalProbe({"final": D}, die_at="after_digest", stop=True)
    with start_run(proj, _request(data_csv)) as s:
        run_steps(s.store, s.manifest, _specs_with_final(probe), emit=s.emit)
        rid = s.paths.run_id
    qp = QuickPaths(proj, rid)
    atomic_write_bytes(qp.artifact_path("final_predictions"), b"swapped predictions")
    err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err.reason, err.detail["file"]) == (Reason.run_corrupt, "final_predictions")
    qp.artifact_path("final_predictions").unlink()
    assert _refusal(_enter(lambda: start_resume(proj, rid))).detail["why"] == "missing"


def test_a_finished_final_step_must_be_backed_by_the_claim(proj: FactoryPaths, data_csv: Path) -> None:
    probe = FinalProbe({"final": D, "dummy": D2})
    with start_run(proj, _request(data_csv)) as s:
        run_steps(s.store, s.manifest, _specs_with_final(probe), emit=s.emit)
        rid = s.paths.run_id
    store = RunStore(QuickPaths(proj, rid))
    good = store.read_manifest()
    # (1) the claim removed: the result says the test split was used, the manifest says it was not
    store.update_manifest(lambda m: m.touch(test_claim=None, test_evaluations=0, artifacts={}))
    err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err.reason, err.detail["why"]) == (Reason.run_corrupt, "final_without_claim")
    # (2) a claim for other models than the result names
    other = good.test_claim.model_copy(update={"model_digests": {"final": D2}}) if good.test_claim else None
    store.write_manifest(good.touch(test_claim=other))
    err2 = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err2.reason, err2.detail["why"]) == (Reason.run_corrupt, "claim_model_mismatch")
    # (3) predictions of another digest than the claim's
    claim = good.test_claim
    assert claim is not None
    store.write_manifest(
        good.touch(
            test_claim=claim.model_copy(update={"predictions_digest": D2}),
            artifacts={"final_predictions": D2},
        )
    )
    err3 = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert err3.reason is Reason.run_corrupt
    store.write_manifest(good)
    with start_resume(proj, rid) as s3:
        assert s3.action == "return_stored"


def test_the_manifest_refuses_inconsistent_claims_and_artifacts(tmp_path: Path) -> None:
    store, m = _fresh_store(tmp_path)
    for bad in (
        {"test_evaluations": 1},  # evaluated without a claim
        {"test_claim": {"model_digests": {"final": D}, "at": "t"}},  # a claim without the evaluation count
        {"artifacts": {"unknown": D}},
        {"artifacts": {"models": "not-a-digest"}},
        {"test_claim": {"model_digests": {}, "at": "t"}, "test_evaluations": 1},
        {
            "test_claim": {"model_digests": {"final": D}, "at": "t", "predictions_digest": D2},
            "test_evaluations": 1,
            "artifacts": {"final_predictions": D},
        },
    ):
        with pytest.raises(ValueError):
            m.touch(**bad)
    fine = m.touch(
        test_claim={"model_digests": {"final": D}, "at": "t", "predictions_digest": D2},
        test_evaluations=1,
        artifacts={"final_predictions": D2},
    )
    store.write_manifest(fine)
    assert store.read_manifest() == fine


# ==================================================================== review fixes: identity on resume (M2)


def _tamper_manifest(store: RunStore, **changes: Any) -> None:
    store.write_manifest(store.read_manifest().touch(**changes))


def test_resume_refuses_a_manifest_that_disagrees_with_request_json(
    proj: FactoryPaths, data_csv: Path
) -> None:
    rid, _ = _stopped_run(proj, data_csv)
    _set_kill_switch(proj, "0")
    qp = QuickPaths(proj, rid)
    store = RunStore(qp)
    original = store.read_manifest()
    # (a) request.json was edited consistently (new seed, digest recomputed): the manifest's digest disagrees
    from mlops_factory.canonical import canonical_bytes, digest_json

    body = json.loads(qp.request_path.read_text())["body"]
    saved = qp.request_path.read_bytes()
    body.update(seed=7, minutes=30)
    qp.request_path.write_bytes(canonical_bytes({"digest": digest_json(body), "body": body}) + b"\n")
    err = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err.reason, err.exit_code, err.detail["why"]) == (
        Reason.run_corrupt,
        1,
        "request_digest_mismatch",
    )
    assert exclusive.current_holder(proj) is None
    qp.request_path.write_bytes(saved)
    # (b) the profile in the manifest was changed
    _tamper_manifest(store, profile="extended")
    err2 = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err2.reason, err2.detail["why"]) == (Reason.run_corrupt, "profile_mismatch")
    store.write_manifest(original)
    # (c) the data digest in the manifest is not the one the intake result recorded
    _tamper_manifest(store, data_sha256=D2)
    err3 = _refusal(_enter(lambda: start_resume(proj, rid)))
    assert (err3.reason, err3.detail["why"]) == (Reason.run_corrupt, "data_sha256_mismatch")
    store.write_manifest(original)
    with start_resume(proj, rid) as s:  # everything restored: it resumes
        assert s.action == "continue"


def test_resume_of_a_succeeded_run_checks_the_same_identity(proj: FactoryPaths, data_csv: Path) -> None:
    with start_run(proj, _request(data_csv)) as s:
        run_steps(s.store, s.manifest, Recorder().specs(), emit=s.emit)
        rid = s.paths.run_id
    store = RunStore(QuickPaths(proj, rid))
    _tamper_manifest(store, profile="standard")
    assert _refusal(_enter(lambda: start_resume(proj, rid))).detail["why"] == "profile_mismatch"


# ======================================================================= review fixes: terminal events (M3)


class OrderSink:
    """Records, at the moment of each event, the state the manifest file has."""

    def __init__(self, store: RunStore) -> None:
        self.store = store
        self.seen: list[tuple[str, str]] = []

    def __call__(self, kind: str, detail: Mapping[str, object]) -> object:
        self.seen.append((kind, self.store.read_manifest().state))
        return len(self.seen)


def test_the_terminal_event_goes_out_before_the_terminal_state_is_written(tmp_path: Path) -> None:
    for outcome, setup in (
        ("succeeded", lambda rec: None),
        ("stopped", lambda rec: rec.fail.__setitem__("tune", QuickError(Reason.kill_switch_set))),
        ("failed", lambda rec: rec.fail.__setitem__("split", QuickError(Reason.split_too_small))),
    ):
        store, manifest = _fresh_store(tmp_path / outcome)
        rec, sink = Recorder(), OrderSink(store)
        setup(rec)
        out = _run(store, manifest, rec, sink)  # type: ignore[arg-type]
        assert out.state == outcome and out.emit_error is None
        kind = {"succeeded": "finished", "stopped": "stopped", "failed": "failed"}[outcome]
        assert (kind, "running") in sink.seen  # when the event went out the manifest was still `running`
        assert store.read_manifest().state == outcome  # and the state is written after it


@pytest.mark.parametrize(
    ("outcome", "kind", "reason", "code"),
    [
        ("succeeded", "finished", None, 0),
        ("stopped", "stopped", "kill_switch_set", 75),
        ("failed", "failed", "split_too_small", 1),
    ],
)
def test_a_failing_terminal_event_keeps_the_outcome_and_is_caught_up_on_resume(
    proj: FactoryPaths, data_csv: Path, outcome: str, kind: str, reason: str | None, code: int
) -> None:
    rec = Recorder()
    if outcome == "stopped":
        rec.fail["tune"] = QuickError(Reason.kill_switch_set)
    if outcome == "failed":
        rec.fail["split"] = QuickError(Reason.split_too_small)

    with start_run(proj, _request(data_csv)) as s:
        rid = s.paths.run_id

        def flaky(k: str, detail: Mapping[str, object]) -> object:
            if k == kind:
                raise sqlite3.OperationalError("database is locked")
            return s.emit(k, detail)

        out = run_steps(s.store, s.manifest, rec.specs(), emit=flaky)
    # the original reason is not hidden by the emit exception; the class name is attached
    assert (out.state, out.reason, out.exit_code, out.emit_error) == (
        outcome,
        reason,
        code,
        "OperationalError",
    )
    stored = RunStore(QuickPaths(proj, rid)).read_manifest()
    assert stored.state == outcome and stored.exit_code == code
    assert not any(k.startswith(kind) for k in stored.ledger_emitted)  # not recorded: still owed
    assert kind not in [e["kind"] for e in _events(proj, rid)]
    # the next resume emits it (a succeeded run returns, a stopped run continues, a failed run is refused)
    if outcome == "failed":
        assert _refusal(_enter(lambda: start_resume(proj, rid))).reason is Reason.not_resumable
    else:
        with start_resume(proj, rid) as s2:
            assert s2.action == ("return_stored" if outcome == "succeeded" else "continue")
    emitted = [e for e in _events(proj, rid) if e["kind"] == kind]
    assert len(emitted) == 1 and emitted[0]["detail"]["attempt"] == 1  # the attempt of the run that ended
    if reason is not None:
        assert emitted[0]["detail"]["reason"] == reason
    # and only once: more resumes add nothing
    if outcome == "succeeded":
        with start_resume(proj, rid):
            pass
        assert len([e for e in _events(proj, rid) if e["kind"] == kind]) == 1


def test_a_step_event_that_cannot_be_emitted_still_propagates_and_is_caught_up(tmp_path: Path) -> None:
    store, manifest = _fresh_store(tmp_path)
    sink = Sink()
    sink.fail_on = "step_done:split"
    with pytest.raises(sqlite3.OperationalError):
        _run(store, manifest, Recorder(), sink)
    assert store.read_manifest().state == "running" and "split" in store.read_manifest().done_steps()


def test_a_crash_between_the_terminal_event_and_the_state_resumes_and_emits_again(
    proj: FactoryPaths, data_csv: Path
) -> None:
    with pytest.raises(Crash), start_run(proj, _request(data_csv)) as s:
        crashed = {"done": False}

        def emit_then_die(kind: str, detail: Mapping[str, object]) -> object:
            result = s.emit(kind, detail)
            if kind == "finished" and not crashed["done"]:
                crashed["done"] = True
                raise Crash  # the process dies right after the event went out, before it was recorded
            return result

        run_steps(s.store, s.manifest, Recorder().specs(), emit=emit_then_die)
    rid = s.paths.run_id
    assert RunStore(QuickPaths(proj, rid)).read_manifest().state == "running"  # no terminal state yet
    with start_resume(proj, rid) as s2:
        assert s2.action == "continue" and s2.manifest.attempt == 2
        out = run_steps(s2.store, s2.manifest, Recorder().specs(), before_step=s2.before_step, emit=s2.emit)
        assert out.state == "succeeded" and out.ran == []  # every step was done already
    finished = [e for e in _events(proj, rid) if e["kind"] == "finished"]
    assert [e["detail"]["attempt"] for e in finished] == [1, 2]  # at-least-once: twice, told apart by attempt


# ======================================================================== review fixes: manifest shape (m1)


def _write_raw_manifest(store: RunStore, mutate: Callable[[dict[str, Any]], None]) -> None:
    from mlops_factory.canonical import canonical_bytes, digest_json

    body = json.loads(store.paths.manifest_path.read_text())["body"]
    mutate(body)
    store.paths.manifest_path.write_bytes(
        canonical_bytes({"digest": digest_json(body), "body": body}) + b"\n"
    )


def test_a_manifest_with_missing_or_unknown_step_keys_is_run_corrupt_not_a_key_error(
    proj: FactoryPaths, data_csv: Path
) -> None:
    rid, _ = _stopped_run(proj, data_csv)
    _set_kill_switch(proj, "0")
    store = RunStore(QuickPaths(proj, rid))
    good = store.read_manifest()
    for mutate in (
        lambda b: b.update(steps={}),
        lambda b: b["steps"].pop("report"),
        lambda b: b["steps"].update(extra={"state": "pending", "attempt": 0}),
        lambda b: b["steps"].update(intake={"state": "done"}),  # done without its digest
    ):
        store.write_manifest(good)
        _write_raw_manifest(store, mutate)
        err = _refusal(_enter(lambda: start_resume(proj, rid)))
        assert (err.reason, err.exit_code) == (Reason.run_corrupt, 1)
        assert exclusive.current_holder(proj) is None
    store.write_manifest(good)


def test_a_manifest_transition_with_an_invalid_value_fails_when_it_is_built(tmp_path: Path) -> None:
    _, manifest = _fresh_store(tmp_path)
    for build in (
        lambda: manifest.with_state("failed", reason="Bad Reason!!", exit_code=1),
        lambda: manifest.with_state("failed", reason="x" * 50),
        lambda: manifest.with_state("failed", exception="x" * 500),
        lambda: manifest.with_step("intake", "failed", reason="NOT OK"),
        lambda: manifest.with_step("intake", "done", result_digest="nope"),
        lambda: manifest.touch(attempt=0),
        lambda: manifest.touch(state="exploded"),
        lambda: manifest.touch(unknown_field=1),
    ):
        with pytest.raises(ValueError):
            build()
    with pytest.raises(ValueError):
        manifest.with_step("not_a_step", "done")


# ========================================================== review fixes: stop on an unreadable switch (m4)


def test_an_unreadable_kill_switch_in_the_middle_of_a_run_stops_it_resumably_with_exit_1(
    proj: FactoryPaths, data_csv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}
    real = guard.kill_switch_state

    def flaky(root: Path) -> bool:
        calls["n"] += 1
        if calls["n"] == 4:  # the start check, then intake and profile: a transient error before `split`
            raise QuickError(Reason.kill_switch_unknown)
        return real(root)

    monkeypatch.setattr(guard, "kill_switch_state", flaky)
    rec = Recorder()
    with start_run(proj, _request(data_csv)) as s:
        rid = s.paths.run_id
        out = run_steps(s.store, s.manifest, rec.specs(), before_step=s.before_step, emit=s.emit)
    assert (out.state, out.reason, out.exit_code) == ("stopped", "kill_switch_unknown", 1)
    assert rec.calls == ["intake", "profile"]
    stored = RunStore(QuickPaths(proj, rid)).read_manifest()
    assert (stored.state, stored.reason, stored.exit_code) == ("stopped", "kill_switch_unknown", 1)
    stopped = [e for e in _events(proj, rid) if e["kind"] == "stopped"]
    assert [e["detail"]["reason"] for e in stopped] == ["kill_switch_unknown"]
    assert not [e for e in _events(proj, rid) if e["kind"] == "failed"]
    monkeypatch.undo()
    with start_resume(proj, rid) as s2:  # resumable, unlike a failed run
        assert s2.action == "continue"
        rec2 = Recorder()
        out2 = run_steps(s2.store, s2.manifest, rec2.specs(), before_step=s2.before_step, emit=s2.emit)
        assert out2.state == "succeeded" and rec2.calls == list(STEP_NAMES[2:])


# ============================================================================= review fixes: files (m7)


def test_atomic_write_flushes_the_drive_cache_on_macos_and_falls_back_to_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    flag = getattr(fcntl, "F_FULLFSYNC", None)
    if flag is None:
        pytest.skip("F_FULLFSYNC exists on macOS only")
    order: list[str] = []
    real_fcntl, real_replace = fcntl.fcntl, os.replace

    def spy(fd: int, cmd: int, *a: Any) -> Any:
        if cmd == flag:
            order.append("full_fsync")
            return 0
        return real_fcntl(fd, cmd, *a)

    monkeypatch.setattr(fcntl, "fcntl", spy)
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b))[1])
    target = tmp_path / "m.json"
    atomic_write_bytes(target, b"x")
    assert order == ["full_fsync", "replace"]  # flushed before the rename
    # a filesystem that refuses F_FULLFSYNC: the plain fsync already ran and the write still succeeds
    monkeypatch.setattr(fcntl, "fcntl", lambda *a, **k: (_ for _ in ()).throw(OSError(25, "not supported")))
    atomic_write_bytes(target, b"y")
    assert target.read_bytes() == b"y"


def _dead_pid() -> int:
    import subprocess
    import sys

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_stale_temporary_files_of_dead_processes_are_removed(tmp_path: Path) -> None:
    from mlops_factory.quick.manifest import remove_stale_temp_files

    run_dir = tmp_path / "run"
    (run_dir / "steps").mkdir(parents=True)
    (run_dir / "models" / "deep").mkdir(parents=True)
    dead = _dead_pid()
    stale = [
        run_dir / f".manifest.json.{dead}.0123456789ab.tmp",
        run_dir / "steps" / f".final.json.{dead}.abcdef012345.tmp",
        run_dir / "models" / "deep" / f".w.json.{dead}.ffffffffffff.tmp",
    ]
    keep = [
        run_dir / f".manifest.json.{os.getpid()}.0123456789ab.tmp",  # a live process (this one)
        run_dir / "manifest.json",
        run_dir / f".manifest.json.{dead}.tooshort.tmp",  # not one of ours by name
        run_dir / "steps" / f"final.json.{dead}.abcdef012345.tmp",  # no leading dot
    ]
    for p in (*stale, *keep):
        p.write_text("x")
    assert remove_stale_temp_files(run_dir) == 3
    assert not any(p.exists() for p in stale) and all(p.exists() for p in keep)
    assert remove_stale_temp_files(run_dir) == 0


def test_resume_removes_the_temporary_files_a_killed_write_left(proj: FactoryPaths, data_csv: Path) -> None:
    rec = Recorder()
    rec.fail["features"] = Crash()
    with pytest.raises(Crash), start_run(proj, _request(data_csv)) as s:
        run_steps(s.store, s.manifest, rec.specs(), emit=s.emit)
    rid = s.paths.run_id
    qp = QuickPaths(proj, rid)
    leftover = qp.steps_dir / f".features.json.{_dead_pid()}.0123456789ab.tmp"
    leftover.write_text("half a result")
    with start_resume(proj, rid):
        assert not leftover.exists()


# ============================================================================= review fixes: start (M5b)


def test_an_oversized_file_is_refused_before_it_is_hashed_or_the_run_is_started(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big = tmp_path / "big.csv"
    with open(big, "wb") as fh:
        fh.truncate(101 * 1024**2)  # a sparse file just over the lite cap of 100 MiB
    touched: list[str] = []
    monkeypatch.setattr(intake_module, "hash_data_file", lambda *a, **k: touched.append("hash") or D)
    monkeypatch.setattr(intake_module, "read_header", lambda *a, **k: touched.append("header") or ["y"])
    monkeypatch.setattr(guard, "check_kill_switch", lambda *a, **k: touched.append("kill_switch"))
    err = _refusal(_enter(lambda: start_run(proj, _request(big))))
    assert (err.reason, err.exit_code, err.detail["limit"]) == (Reason.too_large_for_profile, 1, "file_bytes")
    assert (
        err.run_created is False and touched == []
    )  # before the header, the kill switch, the lease, the hash
    assert _quick_dirs(proj) == [] and _events(proj) == []
    assert exclusive.current_holder(proj) is None


def test_a_failure_while_creating_the_run_leaves_no_half_made_run_and_releases_the_lease(
    proj: FactoryPaths, data_csv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: RunStore, request: QuickRequest, manifest: RunManifest) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(RunStore, "create", boom)
    with pytest.raises(OSError), start_run(proj, _request(data_csv)):
        pass
    assert _quick_dirs(proj) == [] and exclusive.current_holder(proj) is None


def test_the_input_is_hashed_with_the_cap_so_a_file_that_grew_is_refused(
    proj: FactoryPaths, data_csv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []
    real = intake_module.hash_data_file

    def spy(real_path: Path, limits: Any = None) -> str:
        seen.append(limits)
        return real(real_path, limits)

    monkeypatch.setattr(intake_module, "hash_data_file", spy)
    with start_run(proj, _request(data_csv)):
        pass
    assert len(seen) == 1 and seen[0] is not None and seen[0].max_file_bytes == 100 * 1024**2  # type: ignore[attr-defined]
