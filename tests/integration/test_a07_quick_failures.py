"""A07-S1 (M11): failure injection for Quick modeling, in real temporary projects (real exclusive lease, real
kill switch, real ledger, a real local MLflow store; no network).

A07-S1  A run that is stopped in the middle can be resumed: the completed checkpoints are the same bytes
        afterwards and the test split is evaluated once (`test_evaluations` stays 1), whichever step it
        was stopped before (a crash injected before each of the ten steps), also in the middle of `final`
        (after the test claim, before and after the predictions are saved) and in a REAL process killed
        with SIGKILL or SIGTERM. A second run cannot start while the first one holds the training lease
        (73, no run directory), nor can the killed run's resume while the first process lives. The kill
        switch stops a new run (75, no run directory) and a running run (75, `stopped`, the test split not
        touched, also between two trials) and the run resumes when it is cleared; an unreadable switch is
        1. Broken inputs (a truncated or ragged csv, binary junk, a file that is not Parquet, no header,
        a missing target column, a single class or a constant target, too few rows) are refused with their
        reason code and exit code and never echo a value; a table that is too large for the profile (too
        many rows or columns, a Parquet bomb, a file far over the byte cap) is refused before it is read.
        A run without the boosters completes with the remaining families and says so (`booster_unavailable`),
        and one run with the boosters enabled completes in a fresh `python -I` process (skipped, with the
        reason, if the OpenMP runtime is missing on this Mac). The same input and seed give the same split
        and the same numbers.

The pytest process never imports xgboost or lightgbm: the booster families are switched off with
`FACTORY_QUICK_DISABLE_BOOSTERS=1`; the run with boosters belongs to a child process.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import pipeline
from mlops_factory.quick.cli import OUTPUT_KEYS, quick_app
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.ids import QuickPaths
from mlops_factory.quick.manifest import RunStore
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import STEP_NAMES, FinalResult, TuneResult
from mlops_factory.runtime import exclusive

CANARY = "CANARY_a07fail"
ROOT_ENV = "FACTORY_PROJECT_ROOT"
TRIALS = 2
N = 160

app = typer.Typer()
app.add_typer(
    quick_app, name="quick"
)  # what `cli/main.py` does with `app.add_typer(quick_app, name="quick")`


class Crash(BaseException):  # a process that dies: not an Exception, so nothing handles it
    pass


# ----------------------------------------------------------------------------- the data


def table(n: int = N, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    kind = rng.choice([f"{CANARY}-u", f"{CANARY}-v", f"{CANARY}-w"], size=n)
    y = (x1 + 0.6 * rng.normal(size=n) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "kind": kind, "y": y})


def make_project(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    return root


class World:
    """A temporary project with its factory paths and one table."""

    def __init__(self, root: Path, frame: pd.DataFrame | None = None) -> None:
        self.root = make_project(root)
        self.paths = FactoryPaths(self.root)
        self.csv = self.root / "d.csv"
        (table() if frame is None else frame).to_csv(self.csv, index=False)

    def request(self, **kw: Any) -> QuickRequest:
        return QuickRequest(data=str(self.csv), target="y", trials=kw.pop("trials", TRIALS), minutes=2, **kw)

    def run_dir(self, run_id: str) -> Path:
        run_dir: Path = QuickPaths(self.paths, run_id).run_dir
        return run_dir

    def run_ids(self) -> list[str]:
        base = self.paths.factory / "quick"
        return sorted(p.name for p in base.iterdir()) if base.exists() else []

    def store(self, run_id: str) -> RunStore:
        return RunStore(QuickPaths(self.paths, run_id))

    def events(self, run_id: str) -> list[dict[str, Any]]:
        with Ledger(self.paths.control_db) as led:
            return [e for e in led.events(run_id) if e["entity"] == "quick_run"]

    def set_kill_switch(self, value: str) -> None:
        with Ledger(self.paths.control_db) as led:
            Budget(led).set_flag(STOP_FLAG, value, actor="test", reason="a07 failure test")

    def lease_rows(self) -> int:
        with Ledger(self.paths.control_db) as led:
            return int(led.conn.execute("SELECT COUNT(*) FROM leases").fetchone()[0])


class Result:
    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.out, self.err = code, out, err

    @property
    def json(self) -> dict[str, Any]:
        lines = self.out.splitlines()
        assert len(lines) == 1, self.out  # ONE line on stdout, always
        payload = json.loads(lines[0])
        assert isinstance(payload, dict) and set(payload) >= set(OUTPUT_KEYS) - {"exception"}
        return payload


def invoke(root: Path, *args: str) -> Result:
    env: dict[str, str | None] = {
        "FACTORY_NO_NETWORK": "1",
        "FACTORY_QUICK_DISABLE_BOOSTERS": "1",
        ROOT_ENV: str(root),
    }
    result = CliRunner().invoke(app, ["quick", *args], env=env, catch_exceptions=False)
    return Result(result.exit_code, result.stdout, result.stderr)


def run_cli(w: World, path: Path, *extra: str, target: str = "y") -> Result:
    return invoke(
        w.root, "run", "--data", str(path), "--target", target, "--trials", "2", "--minutes", "1", *extra
    )


def snapshot(directory: Path) -> dict[str, bytes]:
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def crash_before(step: str) -> Callable[[str], None]:
    def hook(name: str) -> None:
        if name == step:
            raise Crash

    return hook


@pytest.fixture(autouse=True)
def _boosters_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
    monkeypatch.setenv("FACTORY_NO_NETWORK", "1")


@pytest.fixture(scope="module", autouse=True)
def _module_env() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
        mp.setenv("FACTORY_NO_NETWORK", "1")
        yield


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> pipeline.QuickRun:
    """The run nobody interrupted: what every resumed run must say too (same table, request and seed)."""
    w = World(tmp_path_factory.mktemp("a07ref") / "proj")
    qr = pipeline.run_quick(w.paths, w.request())
    assert qr.outcome.state == "succeeded"
    return qr


def same_numbers(resumed: pipeline.QuickRun, reference: pipeline.QuickRun) -> None:
    got, want = resumed.outcome.results, reference.outcome.results
    assert got["split"].assignment_digest == want["split"].assignment_digest  # type: ignore[attr-defined]
    a, b = got["final"], want["final"]
    assert isinstance(a, FinalResult) and isinstance(b, FinalResult)
    assert a.test_value == pytest.approx(b.test_value) and a.dummy_value == pytest.approx(b.dummy_value)
    assert a.linear_value == pytest.approx(b.linear_value) and a.best_family == b.best_family
    assert (a.verdict_vs_dummy, a.verdict_vs_linear) == (b.verdict_vs_dummy, b.verdict_vs_linear)
    assert a.test_evaluations == b.test_evaluations == 1


def assert_resumed_cleanly(
    w: World, run_id: str, before: dict[str, bytes], done: list[str], resumed: pipeline.QuickRun
) -> None:
    steps_dir = w.run_dir(run_id) / "steps"
    after = snapshot(steps_dir)
    assert {k: after[k] for k in before} == before  # the completed checkpoints are the same bytes
    assert resumed.outcome.state == "succeeded" and resumed.outcome.exit_code == 0
    assert resumed.outcome.ran == [s for s in STEP_NAMES if s not in done]  # only what was not done
    manifest = w.store(run_id).read_manifest()
    assert manifest.state == "succeeded" and manifest.test_evaluations == 1 and manifest.attempt == 2
    assert manifest.test_claim is not None and manifest.test_claim.predictions_digest is not None
    # the audit events: `started` once, one `step_done` per step (none repeated by the resume), `finished`
    assert [e["kind"] for e in w.events(run_id)] == ["started", *["step_done"] * 10, "finished"]
    assert w.lease_rows() == 0


# ======================================================================================= stopped midway


@pytest.mark.parametrize("step", STEP_NAMES)
def test_s1_a_run_stopped_before_any_step_resumes_with_the_completed_checkpoints_unchanged(
    tmp_path: Path, step: str, reference: pipeline.QuickRun
) -> None:
    w = World(tmp_path / "proj")
    with pytest.raises(Crash):
        pipeline.run_quick(w.paths, w.request(), before_step=crash_before(step))
    (run_id,) = w.run_ids()
    done = list(STEP_NAMES[: STEP_NAMES.index(step)])
    manifest = w.store(run_id).read_manifest()
    assert manifest.state == "running" and manifest.done_steps() == done  # a dead process leaves `running`
    assert w.lease_rows() == 0  # and the lease is not held by the dead process
    # the claim on the test split exists only once `final` has started
    assert (manifest.test_claim is not None) == (STEP_NAMES.index(step) > STEP_NAMES.index("final"))
    steps_dir = w.run_dir(run_id) / "steps"
    before = {k: v for k, v in snapshot(steps_dir).items() if k != "final_predictions.npz"}
    assert sorted(before) == sorted(f"{n}.json" for n in done)
    stamps = {n: (steps_dir / f"{n}.json").stat().st_mtime_ns for n in done}
    resumed = pipeline.resume_quick(w.paths, run_id)
    assert resumed.action == "continue"
    assert_resumed_cleanly(w, run_id, before, done, resumed)
    assert {n: (steps_dir / f"{n}.json").stat().st_mtime_ns for n in done} == stamps  # never rewritten
    same_numbers(resumed, reference)


def test_s1_a_crash_in_the_middle_of_final_after_the_claim_keeps_one_test_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference: pipeline.QuickRun
) -> None:
    """The process dies after the test split was claimed but before the predictions are saved: the resume
    predicts again with THE SAME claimed model (not a re-evaluation), `test_evaluations` stays 1."""
    from mlops_factory.quick import final

    w = World(tmp_path / "proj")

    def die(*a: object, **k: object) -> None:
        raise Crash

    with monkeypatch.context() as mp:
        mp.setattr(final, "_predict_and_save", die)
        with pytest.raises(Crash):
            pipeline.run_quick(w.paths, w.request())
    (run_id,) = w.run_ids()
    manifest = w.store(run_id).read_manifest()
    assert manifest.state == "running" and manifest.done_steps() == list(STEP_NAMES[:7])
    claim = manifest.test_claim
    assert claim is not None and claim.predictions_digest is None  # claimed, nothing predicted yet
    assert not (w.run_dir(run_id) / "steps" / "final_predictions.npz").exists()
    before = snapshot(w.run_dir(run_id) / "steps")
    models = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (w.run_dir(run_id) / "models").iterdir()
    }
    resumed = pipeline.resume_quick(w.paths, run_id)
    assert_resumed_cleanly(w, run_id, before, list(STEP_NAMES[:7]), resumed)
    after = w.store(run_id).read_manifest()
    assert after.test_claim is not None and after.test_claim.model_digests == claim.model_digests
    assert after.test_claim.at == claim.at  # the same declaration
    for name, digest in models.items():  # the claimed models were not refitted
        assert hashlib.sha256((w.run_dir(run_id) / "models" / name).read_bytes()).hexdigest() == digest
    same_numbers(resumed, reference)


def test_s1_a_crash_after_the_predictions_were_saved_reuses_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference: pipeline.QuickRun
) -> None:
    from mlops_factory.quick import final

    w = World(tmp_path / "proj")

    def die(*a: object, **k: object) -> None:
        raise Crash

    with monkeypatch.context() as mp:
        mp.setattr(final, "_evaluate", die)
        with pytest.raises(Crash):
            pipeline.run_quick(w.paths, w.request())
    (run_id,) = w.run_ids()
    predictions = w.run_dir(run_id) / "steps" / "final_predictions.npz"
    manifest = w.store(run_id).read_manifest()
    assert manifest.done_steps() == list(STEP_NAMES[:7]) and predictions.is_file()
    assert manifest.test_claim is not None and manifest.test_claim.predictions_digest is not None
    predictions_bytes = predictions.read_bytes()
    before = snapshot(w.run_dir(run_id) / "steps")
    resumed = pipeline.resume_quick(w.paths, run_id)
    assert_resumed_cleanly(w, run_id, before, list(STEP_NAMES[:7]), resumed)
    assert predictions.read_bytes() == predictions_bytes  # the saved predictions were used, not recomputed
    same_numbers(resumed, reference)


# ======================================================================================= the kill switch


def test_s1_the_kill_switch_stops_a_new_run_with_75_and_creates_no_run(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    w.set_kill_switch("1")
    r = run_cli(w, w.csv)
    payload = r.json
    assert r.code == 75 and payload["exit_code"] == 75 and payload["state"] == "stopped"
    assert payload["reason"] == "kill_switch_set" and payload["run_created"] is False
    assert w.run_ids() == [] and w.lease_rows() == 0
    events = w.events(payload["run_id"])
    assert [e["kind"] for e in events] == ["stopped"]  # one audit event for the refusal
    w.set_kill_switch("0")
    ok = run_cli(w, w.csv)  # cleared: the same command now runs
    assert ok.code == 0 and ok.json["state"] == "succeeded" and len(w.run_ids()) == 1


@pytest.mark.parametrize("step", ["profile", "split", "features", "tune", "final", "record"])
def test_s1_a_kill_switch_raised_during_a_run_stops_it_and_a_resume_continues_it(
    tmp_path: Path, step: str, reference: pipeline.QuickRun
) -> None:
    w = World(tmp_path / "proj")

    def raise_the_switch(name: str) -> None:
        if name == step:
            w.set_kill_switch("1")  # the operator stops the factory while the run is about to start the step

    qr = pipeline.run_quick(w.paths, w.request(), before_step=raise_the_switch)
    assert qr.outcome.state == "stopped" and qr.outcome.exit_code == 75
    assert qr.outcome.reason == "kill_switch_set"
    run_id = qr.run_id
    done = list(STEP_NAMES[: STEP_NAMES.index(step)])
    manifest = w.store(run_id).read_manifest()
    assert manifest.state == "stopped" and manifest.exit_code == 75 and manifest.done_steps() == done
    if STEP_NAMES.index(step) <= STEP_NAMES.index("final"):
        # the test split is untouched when the stop is before `final` ran
        assert manifest.test_claim is None and manifest.test_evaluations == 0
    assert w.lease_rows() == 0
    assert [e["kind"] for e in w.events(run_id)].count("stopped") == 1
    before = snapshot(w.run_dir(run_id) / "steps")
    # still set: the resume stops at once with 75 and changes nothing
    stopped = invoke(w.root, "run", "--resume", run_id)
    assert stopped.code == 75 and stopped.json["state"] == "stopped" and stopped.json["run_id"] == run_id
    assert snapshot(w.run_dir(run_id) / "steps") == before
    assert w.store(run_id).read_manifest().attempt == manifest.attempt
    w.set_kill_switch("0")
    resumed = pipeline.resume_quick(w.paths, run_id)
    assert resumed.outcome.state == "succeeded" and resumed.outcome.ran == [
        s for s in STEP_NAMES if s not in done
    ]
    assert {k: snapshot(w.run_dir(run_id) / "steps")[k] for k in before} == before
    assert w.store(run_id).read_manifest().test_evaluations == 1
    same_numbers(resumed, reference)


def test_s1_a_kill_switch_raised_between_two_trials_stops_the_search_and_the_resume_finishes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = World(tmp_path / "proj")
    trials = 6
    state = {"in_tune": False, "calls": 0}
    real_kill = pipeline._Run.kill

    def kill(self: Any) -> None:
        if state["in_tune"]:
            state["calls"] += 1
            if state["calls"] == 4:  # between two trials of the search
                w.set_kill_switch("1")
        real_kill(self)

    def hook(name: str) -> None:
        state["in_tune"] = name == "tune"

    monkeypatch.setattr(pipeline._Run, "kill", kill)
    qr = pipeline.run_quick(w.paths, w.request(trials=trials), before_step=hook)
    assert qr.outcome.state == "stopped" and qr.outcome.exit_code == 75
    run_id = qr.run_id
    manifest = w.store(run_id).read_manifest()
    assert manifest.done_steps() == list(STEP_NAMES[:6])  # `tune` did not finish
    assert manifest.test_claim is None and manifest.test_evaluations == 0
    assert (w.run_dir(run_id) / "study.db").is_file()  # the study survives for the resume
    before = snapshot(w.run_dir(run_id) / "steps")
    w.set_kill_switch("0")
    resumed = pipeline.resume_quick(w.paths, run_id)
    assert resumed.outcome.state == "succeeded" and resumed.outcome.ran[0] == "tune"
    tune = resumed.outcome.results["tune"]
    assert isinstance(tune, TuneResult)
    # the trials the first execution completed are kept: the search ends with exactly the requested number
    assert tune.trials_requested == trials and tune.trials_completed + tune.trials_failed == trials
    assert sum(f.allocated_trials for f in tune.families) == trials
    assert {k: snapshot(w.run_dir(run_id) / "steps")[k] for k in before} == before
    assert w.store(run_id).read_manifest().test_evaluations == 1


def test_s1_an_unreadable_kill_switch_refuses_with_1_and_creates_no_run(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    w.paths.factory.mkdir(parents=True, exist_ok=True)
    w.paths.control_db.write_bytes(b"this is not a sqlite database" * 100)  # the ledger cannot be read
    r = run_cli(w, w.csv)
    payload = r.json
    assert r.code == 1 and payload["reason"] == "kill_switch_unknown" and payload["run_created"] is False
    assert w.run_ids() == []  # unknown is not "off": nothing ran
    assert r.err.strip().startswith("quick: kill_switch_unknown")


# ======================================================================================= exclusion


def test_s1_a_second_run_is_refused_while_the_training_lease_is_held(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    with exclusive.hold(w.paths, "training", detail="another"):
        r = run_cli(w, w.csv)
        with pytest.raises(QuickError) as busy:
            pipeline.run_quick(w.paths, w.request())
    payload = r.json
    assert r.code == 73 and payload["reason"] == "lease_busy" and payload["run_created"] is False
    assert (
        busy.value.reason is Reason.lease_busy and busy.value.exit_code == 73 and not busy.value.run_created
    )
    assert w.run_ids() == []  # no run directory, no checkpoint, no MLflow store
    assert not (w.paths.factory / "quick").exists()
    # and a resume is excluded the same way
    crashed = World(tmp_path / "other")
    with pytest.raises(Crash):
        pipeline.run_quick(crashed.paths, crashed.request(), before_step=crash_before("tune"))
    (run_id,) = crashed.run_ids()
    manifest = crashed.store(run_id).read_manifest()
    with (
        exclusive.hold(crashed.paths, "training", detail="another"),
        pytest.raises(QuickError) as resume_busy,
    ):
        pipeline.resume_quick(crashed.paths, run_id)
    assert resume_busy.value.exit_code == 73 and resume_busy.value.run_created
    assert crashed.store(run_id).read_manifest() == manifest  # nothing changed in the refused run


CHILD_BLOCKED_AT_TUNE = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.request import QuickRequest

    root, ready, data = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]

    def hook(name):
        if name == "tune":
            ready.write_text("ready")
            time.sleep(600)  # a long training: the parent kills this process

    pipeline.run_quick(
        FactoryPaths(root), QuickRequest(data=data, target="y", trials=2, minutes=2), before_step=hook
    )
    """
)


def start_child(w: World, ready: Path) -> subprocess.Popen[str]:
    env = {"FACTORY_NO_NETWORK": "1", "FACTORY_QUICK_DISABLE_BOOSTERS": "1", "PATH": "/usr/bin:/bin"}
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", CHILD_BLOCKED_AT_TUNE, str(w.root), str(ready), str(w.csv)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    deadline = time.monotonic() + 120
    while not ready.exists():
        if proc.poll() is not None:
            raise AssertionError(
                f"the child ended early: {proc.stderr.read()[-1500:] if proc.stderr else ''}"
            )
        if time.monotonic() > deadline:
            proc.kill()
            raise AssertionError("the child did not reach the tune step in time")
        time.sleep(0.1)
    return proc


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM], ids=["SIGKILL", "SIGTERM"])
def test_s1_a_real_process_killed_in_the_middle_of_a_run_is_resumed_and_meanwhile_excludes_others(
    tmp_path: Path, sig: signal.Signals, reference: pipeline.QuickRun
) -> None:
    w = World(tmp_path / "proj")
    ready = tmp_path / "ready"
    proc = start_child(w, ready)
    try:
        (run_id,) = w.run_ids()
        # a live training in ANOTHER process: no second run (73, nothing created), no concurrent resume
        second = run_cli(w, w.csv)
        assert (
            second.code == 73
            and second.json["reason"] == "lease_busy"
            and second.json["run_created"] is False
        )
        assert w.run_ids() == [run_id]  # still the first run only
        busy_resume = invoke(w.root, "run", "--resume", run_id)
        assert busy_resume.code == 73 and busy_resume.json["state"] == "running"
        assert w.store(run_id).read_manifest().state == "running"
        before = {k: v for k, v in snapshot(w.run_dir(run_id) / "steps").items()}
        assert sorted(before) == sorted(f"{n}.json" for n in STEP_NAMES[:6])
    finally:
        proc.send_signal(sig)
        proc.wait(timeout=60)
    assert proc.returncode == -int(sig)  # the process died by the signal: no cleanup ran
    if proc.stdout is not None:
        proc.stdout.close()
    if proc.stderr is not None:
        proc.stderr.close()
    manifest = w.store(run_id).read_manifest()
    assert manifest.state == "running" and manifest.done_steps() == list(STEP_NAMES[:6])
    # the lease of a dead process does not block: the run is resumed from the completed steps
    resumed = pipeline.resume_quick(w.paths, run_id)
    assert resumed.action == "continue"
    assert_resumed_cleanly(w, run_id, before, list(STEP_NAMES[:6]), resumed)
    same_numbers(resumed, reference)


# ======================================================================================= broken inputs


def good_frame(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {"x": x, "c": rng.choice([f"{CANARY}-a", f"{CANARY}-b"], size=n), "y": (x > 0).astype(int)}
    )


def put(w: World, name: str, raw: bytes) -> Path:
    path = w.root / name
    path.write_bytes(raw)
    return path


def assert_refused(
    w: World, r: Result, code: int, reason: str, *, created: bool | None = None
) -> dict[str, Any]:
    payload = r.json
    assert r.code == code and payload["exit_code"] == code and payload["reason"] == reason, (r.code, payload)
    assert payload["state"] == "failed" and payload["test_value"] is None and payload["report"] is None
    if created is not None:
        assert payload["run_created"] is created
        assert len(w.run_ids()) == (1 if created else 0)
    assert CANARY not in r.out + r.err  # no value of the table in what is printed
    assert r.err.strip().startswith(f"quick: {reason}") and len(r.err.splitlines()) == 1
    return payload


@pytest.fixture(scope="module")
def good_csv_bytes() -> bytes:
    text: str = good_frame().to_csv(index=False)
    return text.encode()


def test_s1_a_csv_cut_inside_a_quoted_cell_is_unreadable(tmp_path: Path, good_csv_bytes: bytes) -> None:
    w = World(tmp_path / "proj")
    raw = good_csv_bytes + f'1.5,"{CANARY}-cut'.encode()  # the file ends inside an open quote
    r = run_cli(w, put(w, "cut.csv", raw))
    assert_refused(w, r, 1, "unreadable_file", created=True)


def test_s1_a_csv_with_a_row_longer_than_the_header_is_unreadable(
    tmp_path: Path, good_csv_bytes: bytes
) -> None:
    w = World(tmp_path / "proj")
    r = run_cli(w, put(w, "ragged.csv", good_csv_bytes + f"1.0,{CANARY}-a,0,9,9\n".encode()))
    assert_refused(w, r, 1, "unreadable_file", created=True)


def test_s1_a_csv_cut_in_the_middle_is_a_short_table_not_a_crash(
    tmp_path: Path, good_csv_bytes: bytes
) -> None:
    w = World(tmp_path / "proj")
    r = run_cli(w, put(w, "half.csv", good_csv_bytes[: len(good_csv_bytes) // 2]))
    payload = assert_refused(
        w, r, 1, "split_too_small", created=True
    )  # about 60 rows: below the minimum split
    assert payload["steps"][0] == {"step": "intake", "state": "done"}


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (bytes(np.random.default_rng(1).integers(0, 256, size=4000, dtype=np.uint8)), "encoding_unreadable"),
        (b"\x00\x01\x02\xff\xfe" * 600, "encoding_unreadable"),
        (b"x,c,y\n" + "1.0,caf\xe9,0\n".encode("latin-1") * 80, "encoding_unreadable"),  # not utf-8
        (b"", "header_missing"),
        (b"1.5,2.5,0\n" * 80, "header_missing"),  # the first row is data: it would become the column names
        (b"x,x,y\n" + b"1,2,0\n" * 80, "unreadable_file"),  # two columns with the same name
    ],
    ids=["binary_junk", "nul_bytes", "latin1", "empty_file", "no_header", "duplicate_columns"],
)
def test_s1_a_file_that_is_not_a_table_is_refused_before_a_run_is_made(
    tmp_path: Path, raw: bytes, reason: str
) -> None:
    w = World(tmp_path / "proj")
    r = run_cli(w, put(w, "bad.csv", raw))
    assert_refused(w, r, 1, reason, created=False)
    assert not (w.paths.factory / "quick").exists()


def test_s1_a_file_with_the_parquet_extension_that_is_not_parquet_is_unreadable(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    good = w.root / "good.parquet"
    good_frame().to_parquet(good)
    raw = good.read_bytes()
    for name, content in (
        ("junk.parquet", b"this is not a parquet file" * 200),
        ("cut.parquet", raw[: len(raw) // 2]),  # truncated: the footer is gone
        ("tail.parquet", raw[:-8] + b"PAR2PAR2"),  # a damaged footer magic
    ):
        r = run_cli(w, put(w, name, content))
        assert_refused(w, r, 1, "unreadable_file", created=False)
    ok = run_cli(w, good)  # the intact file is a table
    assert ok.code in (0, 1) and ok.json["reason"] != "unreadable_file"


def test_s1_the_target_must_be_a_column_of_the_header(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    r = run_cli(w, w.csv, target=f"{CANARY}_no_such_column")
    payload = r.json
    assert r.code == 64 and payload["reason"] == "column_not_found" and payload["run_created"] is False
    assert CANARY not in r.out + r.err and w.run_ids() == []
    for extra in (["--time-column", "nope"], ["--group-column", "nope"], ["--exclude", "nope"]):
        again = run_cli(w, w.csv, *extra)
        assert again.code == 64 and again.json["reason"] == "column_not_found"
    assert w.run_ids() == []


def test_s1_a_single_class_a_constant_target_and_too_few_rows_are_refused_with_their_reason(
    tmp_path: Path,
) -> None:
    w = World(tmp_path / "proj")
    base = good_frame()
    cases = {
        "single.csv": (base.assign(y=1), (), "single_class"),
        "single_text.csv": (base.assign(y="spam"), (), "single_class"),
        "const_reg.csv": (base.assign(y=3.5), ("--task", "regression"), "single_class"),
        "const_reg_auto.csv": (base.assign(y=3.5), (), "single_class"),
        "const_int_reg.csv": (base.assign(y=7), ("--task", "regression"), "single_class"),
        "few.csv": (good_frame(40), (), "too_few_rows"),
        "all_nan_target.csv": (base.assign(y=np.nan), (), "too_few_rows"),
        "just_under_split.csv": (good_frame(60), (), "split_too_small"),
    }
    for name, (frame, extra, reason) in cases.items():
        path = w.root / name
        frame.to_csv(path, index=False)
        r = run_cli(w, path, *extra)
        assert_refused(w, r, 1, reason)
        run_id = r.json["run_id"]
        assert r.json["run_created"] is True and w.store(run_id).read_manifest().state == "failed"
        # a failed run is not resumed: a new run is the way on
        again = invoke(w.root, "run", "--resume", run_id)
        assert again.code == 1 and again.json["reason"] == "not_resumable"
        assert w.lease_rows() == 0
    assert len(w.run_ids()) == len(cases)


def test_s1_too_many_classes_is_refused(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    frame = good_frame(300).assign(y=lambda d: [f"class{i % 60}" for i in range(len(d))])
    path = w.root / "many.csv"
    frame.to_csv(path, index=False)
    assert_refused(w, run_cli(w, path), 1, "too_many_classes", created=True)


# ======================================================================================= too large


def test_s1_too_many_columns_for_the_profile_are_refused_from_the_header(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    rng = np.random.default_rng(3)
    wide = pd.DataFrame(rng.normal(size=(100, 300)), columns=[f"c{i}" for i in range(300)])
    wide["y"] = (wide["c0"] > 0).astype(int)  # 301 columns: one over the lite profile
    path = w.root / "wide.csv"
    wide.to_csv(path, index=False)
    r = run_cli(w, path)
    payload = assert_refused(w, r, 1, "too_large_for_profile")
    assert payload["steps"][0]["state"] == "failed"  # refused by the intake, nothing else started
    ok = wide.iloc[:, [0, 1, 300]]
    ok.to_csv(path, index=False)  # the same file shape with 3 columns is fine for the profile
    assert run_cli(w, path).json["reason"] != "too_large_for_profile"


def test_s1_too_many_rows_for_the_profile_are_refused_while_counting_not_after_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.quick import intake

    w = World(tmp_path / "proj")
    n = 500_001  # one row over the lite profile
    path = w.root / "long.csv"
    pd.DataFrame({"x": np.arange(n) % 97, "y": np.arange(n) % 2}).to_csv(path, index=False)

    def must_not_read(*a: object, **k: object) -> None:
        raise AssertionError("the table was read although the row count was over the limit")

    monkeypatch.setattr(intake, "_read_used", must_not_read)
    r = run_cli(w, path)
    assert_refused(w, r, 1, "too_large_for_profile", created=True)


def test_s1_a_parquet_bomb_is_refused_from_its_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Parquet file of a few KiB that declares 600,000 rows (a constant column compresses to nothing)."""
    from mlops_factory.quick import intake

    w = World(tmp_path / "proj")
    n = 600_000
    path = w.root / "bomb.parquet"
    pd.DataFrame({"x": np.zeros(n, dtype="float32"), "y": np.zeros(n, dtype="int8")}).assign(
        y=lambda d: np.arange(n) % 2
    ).astype({"y": "int8"}).to_parquet(path, compression="zstd")
    assert path.stat().st_size < 5 * 1024 * 1024  # small on disk, huge in memory

    def must_not_read(*a: object, **k: object) -> None:
        raise AssertionError("the Parquet data was decoded although the metadata was over the limit")

    monkeypatch.setattr(intake, "_read_parquet", must_not_read)
    started = time.monotonic()
    r = run_cli(w, path)
    assert_refused(w, r, 1, "too_large_for_profile", created=True)
    assert time.monotonic() - started < 30


def test_s1_a_file_far_over_the_byte_cap_is_refused_without_reading_it(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    path = w.root / "huge.csv"
    with open(path, "wb") as f:
        f.write(b"x,c,y\n1.0,a,0\n")
        f.truncate(8 * 1024**3)  # 8 GiB of holes: reading it would take minutes and fill memory or disk
    started = time.monotonic()
    r = run_cli(w, path)
    elapsed = time.monotonic() - started
    assert_refused(w, r, 1, "too_large_for_profile", created=False)  # refused before the run exists
    assert elapsed < 30, "the huge file was read before it was refused"
    # nothing was copied or hashed: no run directory and a small `.factory`
    assert w.run_ids() == []
    assert sum(p.stat().st_size for p in w.paths.factory.rglob("*") if p.is_file()) < 50 * 1024 * 1024


# ======================================================================================= boosters


def test_s1_a_run_without_the_boosters_completes_with_the_remaining_families(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    qr = pipeline.run_quick(w.paths, w.request(trials=6))  # FACTORY_QUICK_DISABLE_BOOSTERS=1 (fixture)
    assert qr.outcome.state == "succeeded"
    tune = qr.outcome.results["tune"]
    assert isinstance(tune, TuneResult)
    warned = sorted(wn.detail or "" for wn in tune.warnings if wn.code.value == "booster_unavailable")
    assert warned == ["lightgbm disabled", "xgboost disabled"]  # which family, and why
    families = {f.family: f for f in tune.families}
    assert set(families) == {"hgb", "logistic"}  # the boosters are not in F: the trials are shared by two
    assert all(f.allocated_trials == f.completed == 3 for f in families.values())
    assert sum(f.allocated_trials for f in families.values()) == 6
    assert "xgboost" not in sys.modules and "lightgbm" not in sys.modules
    shown = pipeline.summarize(qr.store)
    assert shown["warnings"] >= 2 and shown["best_family"] in {"hgb", "logistic"}
    report = (QuickPaths(w.paths, qr.run_id).report_dir / "report.md").read_text(encoding="utf-8")
    assert "booster_unavailable" in report  # the report says it too


BOOSTER_CHILD = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path
    import numpy as np, pandas as pd
    from mlops_factory.quick.boosters import available_boosters
    status = available_boosters()
    if not status.available:
        print(json.dumps({"available": False, "reason": status.reason}))
        raise SystemExit(0)
    root = Path(sys.argv[1]); root.mkdir()
    rng = np.random.default_rng(2)
    x1, x2 = rng.normal(size=300), rng.normal(size=300)
    pd.DataFrame({"x1": x1, "x2": x2, "y": 2 * x1 - x2 + 0.3 * rng.normal(size=300)}).to_csv(
        root / "d.csv", index=False)
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.request import QuickRequest
    qr = pipeline.run_quick(
        FactoryPaths(root), QuickRequest(data=str(root / "d.csv"), target="y", trials=8, minutes=3))
    tune, final = qr.outcome.results["tune"], qr.outcome.results["final"]
    models = sorted(p.name for p in (root / ".factory" / "quick" / qr.run_id / "models").iterdir())
    print(json.dumps({
        "available": True, "state": qr.outcome.state, "reason": qr.outcome.reason,
        "families": {f.family: [f.allocated_trials, f.completed, f.failed] for f in tune.families},
        "warnings": [w.code.value for w in tune.warnings],
        "best_family": final.best_family, "verdict": final.verdict_vs_dummy,
        "test_evaluations": final.test_evaluations, "models": models,
        "torch": "torch" in sys.modules,
    }))
    """
)


def test_s1_a_run_with_the_boosters_enabled_completes_in_a_fresh_process(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", BOOSTER_CHILD, str(tmp_path / "proj")],
        capture_output=True,
        text=True,
        timeout=420,
        check=False,
        env={"FACTORY_NO_NETWORK": "1", "PATH": "/usr/bin:/bin"},  # no FACTORY_QUICK_DISABLE_BOOSTERS
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    if not out["available"]:
        if out["reason"] == "libomp_missing":
            pytest.skip("libomp is not installed on this Mac (brew install libomp): no booster can be fitted")
        raise AssertionError(f"the boosters are unavailable for a reason other than libomp: {out['reason']}")
    assert out["state"] == "succeeded" and out["reason"] is None and out["torch"] is False
    assert set(out["families"]) == {"hgb", "ridge", "lightgbm", "xgboost"}
    assert all(
        allocated == completed == 2 and failed == 0
        for allocated, completed, failed in out["families"].values()
    )
    assert out["warnings"] == [] and out["test_evaluations"] == 1 and out["verdict"] == "better"
    # the boosters' models are stored in their own format, never as pickle
    assert not any(name.endswith((".pkl", ".pickle", ".joblib")) for name in out["models"])


# ======================================================================================= the same numbers


DROPPED = {
    "wall_seconds",
    "transformer_digest",
    "model_digests",
    "mlflow_experiment",
    "summary_digest",
    "digest",
}


def comparable(value: Any) -> Any:
    """A stored step result without what legitimately differs between two runs of the same request: the run
    id (inside the experiment name), clocks, and the byte digests of model files (an archive writer stamps
    them). The data, the split, every metric, interval and verdict, the prediction digest stay in."""
    if isinstance(value, dict):
        return {k: comparable(v) for k, v in value.items() if k not in DROPPED}
    if isinstance(value, list):
        return [comparable(v) for v in value]
    return value


def assert_equal_numbers(a: Any, b: Any, where: str = "") -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), where
        for key in a:
            assert_equal_numbers(a[key], b[key], f"{where}/{key}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), where
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            assert_equal_numbers(u, v, f"{where}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), where
    else:
        assert a == b, where


def stored_results(w: World, run_id: str) -> dict[str, Any]:
    steps = w.run_dir(run_id) / "steps"
    return {
        p.stem: comparable(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(steps.glob("*.json"))
        if p.stem not in ("record", "report")  # the experiment name and the report paths hold the run id
    }


def test_s1_the_same_input_and_seed_give_the_same_split_and_the_same_numbers(tmp_path: Path) -> None:
    w = World(tmp_path / "proj", table(300, seed=8))
    first = pipeline.run_quick(w.paths, w.request(trials=4))
    second = pipeline.run_quick(w.paths, w.request(trials=4))
    other_seed = pipeline.run_quick(w.paths, w.request(trials=4, seed=7))
    assert len({first.run_id, second.run_id, other_seed.run_id}) == 3
    a, b = stored_results(w, first.run_id), stored_results(w, second.run_id)
    assert sorted(a) == sorted(b) == sorted(s for s in STEP_NAMES if s not in ("record", "report"))
    assert_equal_numbers(a, b)  # intake .. final: every count, metric, interval, verdict and split digest
    assert a["split"]["result"]["assignment_digest"] == b["split"]["result"]["assignment_digest"]
    assert a["final"]["result"]["predictions_digest"] == b["final"]["result"]["predictions_digest"]
    # a different seed is a different split (the check is sensitive to what it claims)
    c = stored_results(w, other_seed.run_id)
    assert c["split"]["result"]["assignment_digest"] != a["split"]["result"]["assignment_digest"]
    # the stored result of a resume of a succeeded run is the same again
    assert (
        pipeline.resume_quick(w.paths, first.run_id).outcome.results["final"]
        == first.outcome.results["final"]
    )
    assert os.environ.get("FACTORY_QUICK_DISABLE_BOOSTERS") == "1"
