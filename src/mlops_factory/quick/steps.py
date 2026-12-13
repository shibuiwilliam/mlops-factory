"""Checkpointed steps, the resume rules and the test-claim protocol (design 18 sections 5.2, 5.2.1, 5.10).

`run_steps` runs the steps in order, skips a step that is `done` and whose stored result verifies, writes
`steps/<step>.json` atomically before it marks the step done in the manifest, and emits the audit events
after the checkpoint (at-least-once: an event is recorded in `ledger_emitted` only after it was emitted, so
a crash in between emits it again on resume, with a larger `attempt`).

Every change of `manifest.json` is a read-modify-write (`RunStore.update_manifest`): the runner never writes
a copy it read earlier, so what a step records (the test claim, an artifact digest) is never lost. A step
receives a `StepContext`, which is the only way a step reads earlier results or records such a fact.

The resume decision (`decide_resume`) and the test-claim protocol (`check_test_claim`, `claim_test`) are
pure functions of the manifest. The lease and the kill switch are the caller's (guard.py): a manifest in
state `running` is read as crashed because the caller already holds the training lease.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypeVar

from mlops_factory.canonical import digest_file, is_digest
from mlops_factory.quick.asset import audit_detail as asset_audit_detail
from mlops_factory.quick.errors import EXIT_FAIL, EXIT_OK, EXIT_STOPPED, QuickError, Reason
from mlops_factory.quick.ids import ARTIFACT_NAMES, QuickPaths
from mlops_factory.quick.manifest import (
    QUICK_FORMAT,
    RunManifest,
    RunState,
    RunStore,
    TestClaim,
    artifact_digest,
    changed_libraries,
    library_versions,
    now_utc,
)
from mlops_factory.quick.results import STEP_NAMES, FinalResult, IntakeResult, StepResult
from mlops_factory.quick.text_embed import audit_detail as text_audit_detail

R = TypeVar("R", bound=StepResult)
BeforeStep = Callable[[str], None]
Emit = Callable[[str, Mapping[str, object]], object]
FinishDetail = Callable[[Mapping[str, StepResult]], Mapping[str, object]]


# ----------------------------------------------------------------------------- resume


class ResumeAction(StrEnum):
    RETURN_STORED = "return_stored"  # a succeeded run: return the stored result (exit 0)
    CONTINUE = "continue"  # stopped, or running with the lease now held by the caller (crashed)


def decide_resume(
    manifest: RunManifest, *, current_libraries: Mapping[str, str] | None = None
) -> ResumeAction:
    """What `--resume` does with a stored run (design 18 section 5.2.1).

    `succeeded` returns the stored result; `failed` is `not_resumable`; `stopped` and `running` continue (the
    caller holds the training lease, so a `running` manifest is a crashed run) unless `quick_format` or a
    compared library (numpy, pandas, scikit-learn, optuna: major.minor) differs, which is `code_changed`.
    The digest checks (`run_corrupt`) are `verify_run`'s.
    """
    if manifest.state == "succeeded":
        return ResumeAction.RETURN_STORED
    if manifest.state == "failed":
        raise QuickError(Reason.not_resumable)
    libs = dict(current_libraries) if current_libraries is not None else library_versions()
    changed = changed_libraries(manifest.libraries, libs)
    if manifest.quick_format != QUICK_FORMAT or changed:
        raise QuickError(Reason.code_changed, quick_format=manifest.quick_format, libraries=changed)
    return ResumeAction.CONTINUE


def _corrupt(*, file: str | None = None, step: str | None = None, why: str | None = None) -> QuickError:
    return QuickError(Reason.run_corrupt, file=file, step=step, why=why)


def _check_identity(store: RunStore, manifest: RunManifest, results: Mapping[str, StepResult]) -> None:
    """The manifest, `request.json` and the intake result describe one run. Each file is digest-checked on its
    own, but a consistent edit of one of them (a changed seed, digest recomputed) is caught only here."""
    request = store.read_request()
    if manifest.request_digest != request.digest():
        raise _corrupt(file="manifest", why="request_digest_mismatch")
    if manifest.profile != request.profile:
        raise _corrupt(file="manifest", why="profile_mismatch")
    if (manifest.asset.asset if manifest.asset is not None else None) != request.asset:
        raise _corrupt(file="manifest", why="asset_mismatch")
    if (manifest.text_embedding.encoder if manifest.text_embedding is not None else None) != request.encoder:
        raise _corrupt(file="manifest", why="encoder_mismatch")
    intake = results.get("intake")
    if (
        isinstance(intake, IntakeResult)
        and manifest.data_sha256 is not None
        and intake.data_sha256 != manifest.data_sha256
    ):
        raise _corrupt(file="manifest", why="data_sha256_mismatch")


def _check_artifacts(store: RunStore, manifest: RunManifest) -> None:
    for name in ARTIFACT_NAMES:
        recorded = manifest.artifacts.get(name)
        if recorded is not None and artifact_digest(store.paths, name) != recorded:
            raise _corrupt(file=name, why="digest_mismatch")


def _check_final(manifest: RunManifest, results: Mapping[str, StepResult]) -> None:
    """A finished `final` step is backed by the claim: the claim exists, names the models the result names,
    and the saved predictions are the ones the result names (the test split was used once, by these)."""
    final = results.get("final")
    if not isinstance(final, FinalResult):
        return
    claim = manifest.test_claim
    if claim is None:
        raise _corrupt(file="manifest", why="final_without_claim")
    if claim.model_digests != final.model_digests:
        raise _corrupt(file="manifest", why="claim_model_mismatch")
    if final.predictions_digest is not None and final.predictions_digest != claim.predictions_digest:
        raise _corrupt(file="manifest", why="predictions_digest_mismatch")


def verify_run(store: RunStore, manifest: RunManifest) -> dict[str, StepResult]:
    """Load every `done` step and check everything a resume relies on (`run_corrupt` on a mismatch).

    - each `done` step against the digest in the manifest;
    - the manifest against `request.json` (digest, profile) and the intake result (`data_sha256`);
    - the files in `manifest.artifacts` (final predictions, models, study) against their digests;
    - a finished `final` step against the test claim;
    - the stored copy of the data against the digest the intake result recorded, because a resume
      continues from that copy and never from the original path.
    """
    results: dict[str, StepResult] = {}
    for name in STEP_NAMES:
        state = manifest.steps[name]
        if state.state != "done":
            continue
        if state.result_digest is None:
            raise _corrupt(step=name, why="no_digest")
        results[name] = store.read_step(name, state.result_digest)
    _check_identity(store, manifest, results)
    _check_artifacts(store, manifest)
    _check_final(manifest, results)
    intake = results.get("intake")
    if isinstance(intake, IntakeResult) and intake.frame_digest is not None:
        frame = store.paths.frame_path
        try:
            actual = digest_file(frame)
        except OSError:
            raise _corrupt(file="frame", why="missing") from None
        if actual != intake.frame_digest:
            raise _corrupt(file="frame", why="digest_mismatch")
    return results


# ----------------------------------------------------------------------------- the test claim (B1)


class TestClaimAction(StrEnum):
    __test__ = False  # not a pytest class

    CLAIM = "claim"  # no declaration yet: declare, then predict
    REUSE_PREDICTIONS = "reuse_predictions"  # declared and the predictions are stored: do not evaluate again
    RECOMPUTE = "recompute"  # declared for the same models, no predictions: the same models may predict again


def _check_model_digests(model_digests: Mapping[str, str]) -> dict[str, str]:
    out = dict(model_digests)
    if not out or not all(is_digest(v) for v in out.values()):
        raise ValueError("model digests must be a non-empty mapping of name to sha256 digest")
    return out


def claim_test(
    manifest: RunManifest, model_digests: Mapping[str, str], *, at: str | None = None
) -> RunManifest:
    """Declare the use of the test split for these models (call before any test X or y is touched).

    Pure: returns the manifest with the claim. A step does not call this on a copy it holds: it calls
    `StepContext.claim_test`, which persists the claim by read-modify-write before it returns. A second
    declaration for the same models changes nothing (the same manifest object comes back); for other models
    it is `test_already_used` (the test split is used once; `test_evaluations` stays 1).
    """
    digests = _check_model_digests(model_digests)
    if manifest.test_claim is not None:
        if manifest.test_claim.model_digests != digests:
            raise QuickError(Reason.test_already_used)
        return manifest
    return manifest.touch(test_claim=TestClaim(model_digests=digests, at=at or now_utc()), test_evaluations=1)


def check_test_claim(
    manifest: RunManifest, model_digests: Mapping[str, str], *, predictions_saved: bool
) -> TestClaimAction:
    """The branch of the final step on resume (design 18 section 5.10).

    - no declaration: `CLAIM` (steps 1 and 2 are done; declare). Saved predictions without a declaration
      cannot happen in this order and mean the run was tampered with: `run_corrupt`.
    - declared, predictions stored: `REUSE_PREDICTIONS` (never evaluate again).
    - declared, no predictions, same model digests: `RECOMPUTE` (identical result, no adaptation to test).
    - declared with other model digests: `test_already_used` (exit 1, not resumable).
    """
    digests = _check_model_digests(model_digests)
    claim = manifest.test_claim
    if claim is None:
        if predictions_saved:
            raise _corrupt(file="final_predictions", why="no_claim")
        return TestClaimAction.CLAIM
    if claim.model_digests != digests:
        raise QuickError(Reason.test_already_used)
    return TestClaimAction.REUSE_PREDICTIONS if predictions_saved else TestClaimAction.RECOMPUTE


# ----------------------------------------------------------------------------- what a step sees


class StepContext:
    """What a step receives from the runner (instead of a bare mapping of results).

    - `prior(name, Type)`: the verified result of an earlier step, typed (no cast in the step);
    - `manifest`: a fresh read of `manifest.json` every time it is accessed (never a copy from before);
    - `claim_test(model_digests)`: declare the test split for these models, persisted (read-modify-write)
      before it returns; `test_claim_action(model_digests)` tells which branch of section 5.10 applies;
    - `save_predictions_digest(digest)`: record that the test predictions were saved;
    - `record_artifact(name)`: record the digest of `models` or `study_db` (the runner verifies it on resume).
    """

    def __init__(self, store: RunStore, step: str, results: Mapping[str, StepResult]) -> None:
        if step not in STEP_NAMES:
            raise ValueError("unknown step")
        self._store = store
        self._step = step
        self._results = dict(results)

    @property
    def store(self) -> RunStore:
        return self._store

    @property
    def paths(self) -> QuickPaths:
        return self._store.paths

    @property
    def step(self) -> str:
        return self._step

    @property
    def manifest(self) -> RunManifest:
        return self._store.read_manifest()

    def has_prior(self, name: str) -> bool:
        return name in self._results

    def prior(self, name: str, kind: type[R]) -> R:
        """The result of the earlier step `name`, as a `kind`. A step reads only earlier steps (`ValueError`),
        a step that has no result is a `LookupError`, a result of another type is a `TypeError`: all are
        programming errors, which the runner records as `internal_error` with the class name."""
        if name not in STEP_NAMES or STEP_NAMES.index(name) >= STEP_NAMES.index(self._step):
            raise ValueError("a step reads only the results of earlier steps")
        try:
            value = self._results[name]
        except KeyError:
            raise LookupError("the earlier step has no result") from None
        if not isinstance(value, kind):
            raise TypeError("the earlier result is of another type")
        return value

    def claim_test(self, model_digests: Mapping[str, str]) -> RunManifest:
        """Persist the claim for these models (before any test X or y is touched) and return the manifest.

        Idempotent for the same models; other models are `test_already_used`."""
        return self._store.update_manifest(lambda m: claim_test(m, model_digests))

    def predictions_saved(self) -> bool:
        """True when the claim records saved predictions and `steps/final_predictions.npz` still has that
        digest. Recorded but missing or changed is `run_corrupt`."""
        claim = self.manifest.test_claim
        if claim is None or claim.predictions_digest is None:
            return False
        if artifact_digest(self.paths, "final_predictions") != claim.predictions_digest:
            raise _corrupt(file="final_predictions", why="digest_mismatch")
        return True

    def test_claim_action(self, model_digests: Mapping[str, str]) -> TestClaimAction:
        return check_test_claim(self.manifest, model_digests, predictions_saved=self.predictions_saved())

    def save_predictions_digest(self, digest: str) -> RunManifest:
        """Record that the test predictions were saved: `digest` must be the digest of the file
        `steps/final_predictions.npz` as it is now, and the test split must have been claimed. Saving the same
        digest again changes nothing; another digest is `test_already_used` (one evaluation per run)."""
        if not is_digest(digest):
            raise ValueError("not a sha256 digest")
        if artifact_digest(self.paths, "final_predictions") != digest:
            raise _corrupt(file="final_predictions", why="digest_mismatch")

        def change(m: RunManifest) -> RunManifest:
            claim = m.test_claim
            if claim is None:
                raise _corrupt(file="final_predictions", why="no_claim")
            if claim.predictions_digest is not None:
                if claim.predictions_digest != digest:
                    raise QuickError(Reason.test_already_used)
                return m
            return m.touch(
                test_claim=claim.model_copy(update={"predictions_digest": digest}),
                artifacts={**m.artifacts, "final_predictions": digest},
            )

        return self._store.update_manifest(change)

    def record_artifact(self, name: str) -> str:
        """Record the current digest of `models` or `study_db` (call it again after writing the files again).
        `final_predictions` goes through `save_predictions_digest`. Returns the digest."""
        if name not in ARTIFACT_NAMES or name == "final_predictions":
            raise ValueError("this artifact is not recorded here")
        digest = artifact_digest(self.paths, name)
        self._store.update_manifest(lambda m: m.with_artifact(name, digest))
        return digest


StepFn = Callable[[StepContext], StepResult]


# ----------------------------------------------------------------------------- the runner


@dataclass(frozen=True)
class StepSpec:
    name: str
    run: StepFn


@dataclass
class RunOutcome:
    state: RunState
    manifest: RunManifest
    results: dict[str, StepResult] = field(default_factory=dict)
    reason: str | None = None
    exit_code: int = EXIT_OK
    exception: str | None = None
    ran: list[str] = field(default_factory=list)  # steps executed in this call (not skipped)
    # class name of the exception the terminal audit event raised (the event is caught up on the next resume)
    emit_error: str | None = None


def result_counts(result: StepResult) -> dict[str, int]:
    """The integer counts at the top level of a result (rows, columns, features...): aggregates only."""
    return {
        k: v
        for k, v in result.model_dump(mode="json").items()
        if isinstance(v, int) and not isinstance(v, bool)
    }


def emit_once(
    store: RunStore, key: str, kind: str, detail: Mapping[str, object], emit: Emit | None
) -> RunManifest:
    """Emit an audit event unless `key` was already recorded, then record the key (at-least-once).

    The manifest is read from the file (never a copy), the event carries its `attempt`, and the key is
    recorded by read-modify-write after the event went out: a crash in between emits it again on resume.
    """
    current = store.read_manifest()
    if emit is None or key in current.ledger_emitted:
        return current
    emit(kind, {**detail, "attempt": current.attempt})
    return store.update_manifest(lambda m: m.with_emitted(key))


def _step_detail(name: str, digest: str | None, result: StepResult) -> dict[str, object]:
    return {"step": name, "result_digest": digest, "counts": result_counts(result)}


def _failed_step(manifest: RunManifest) -> str | None:
    return next((n for n in STEP_NAMES if manifest.steps[n].state == "failed"), None)


def catch_up_events(store: RunStore, emit: Emit | None, *, started: bool = False, steps: bool = True) -> None:
    """Emit the audit events a stored run is missing from `ledger_emitted` (a ledger that was unavailable, a
    crash before the key was recorded): `started` (when asked), one `step_done` per done step (unless
    `steps=False`: `run_steps` does that itself, with the counts), and the terminal event of a `succeeded`,
    `stopped` or `failed` run. At-least-once: an event may now appear twice,
    with the attempt of the execution that produced it. Exceptions from `emit` propagate; the key stays
    unrecorded, so the next resume tries again."""
    if emit is None:
        return
    manifest = store.read_manifest()
    if started and "started" not in manifest.ledger_emitted:
        detail = {
            "request_digest": manifest.request_digest,
            "data_sha256": manifest.data_sha256,
            **asset_audit_detail(manifest.asset),
            **text_audit_detail(manifest.text_embedding),
        }
        emit_once(store, "started", "started", detail, emit)
    for name in manifest.done_steps() if steps else []:
        digest = manifest.steps[name].result_digest
        emit_once(
            store,
            f"step_done:{name}",
            "step_done",
            {"step": name, "result_digest": digest, "catch_up": True},
            emit,
        )
    if manifest.state == "succeeded":
        emit_once(store, "finished", "finished", {"catch_up": True}, emit)
    elif manifest.state == "stopped":
        stopped: dict[str, object] = {"reason": manifest.reason, "step": None, "catch_up": True}
        emit_once(store, f"stopped:{manifest.attempt}", "stopped", stopped, emit)
    elif manifest.state == "failed":
        failed: dict[str, object] = {
            "reason": manifest.reason,
            "step": _failed_step(manifest),
            "exception": manifest.exception,
            "catch_up": True,
        }
        emit_once(store, "failed", "failed", failed, emit)


def _check_specs(specs: Sequence[StepSpec]) -> None:
    names = [s.name for s in specs]
    order = [STEP_NAMES.index(n) for n in names if n in STEP_NAMES]
    if len(order) != len(names) or order != sorted(set(order)):
        raise ValueError("steps must be known, unique and in the order of STEP_NAMES")


def run_steps(
    store: RunStore,
    manifest: RunManifest,
    specs: Sequence[StepSpec],
    *,
    before_step: BeforeStep | None = None,
    emit: Emit | None = None,
    finish_detail: FinishDetail | None = None,
) -> RunOutcome:
    """Run `specs` in order, resuming from the checkpoints in the stored manifest.

    The file `manifest.json` is authoritative: `manifest` (the session's snapshot) only has to be of the
    same run, and every change below is a read-modify-write of the file. Each step gets a `StepContext`.

    `before_step(name)` runs before each step that is not skipped: the kill switch check, which raises
    `QuickError(kill_switch_set)` (exit 75) to stop. A step that raises `QuickError` fails the run with that
    reason, or stops it for 75 and for `kill_switch_unknown` (state `stopped`, resumable); any other
    exception fails it as `internal_error` with only the class name kept. `BaseException`s (a crash) leave
    the manifest `running`, so the run resumes as crashed. The run becomes `succeeded` only when all ten
    steps are done; with fewer specs it stays `running`.

    Audit events: an exception from `emit` for a `step_done` event propagates and leaves the run resumable
    (the checkpoint is on disk; the event is caught up on resume). The terminal event (`finished`,
    `stopped`, `failed`) is emitted BEFORE the terminal state is written, and an exception from it does not
    hide the run's own outcome: the state is still written, the outcome carries the exception's class name
    in `emit_error`, and `catch_up_events` emits the missing event on the next resume.
    """
    _check_specs(specs)
    if manifest.run_id != store.paths.run_id:
        raise ValueError("the manifest belongs to another run")
    current = store.read_manifest()
    results = verify_run(store, current)  # skips nothing silently: a done step must verify
    if (
        current.state != "running"
        or current.reason is not None
        or current.exit_code is not None
        or current.exception is not None
    ):
        current = store.update_manifest(lambda m: m.with_state("running"))
    for name in current.done_steps():  # catch-up: a checkpointed step whose event was not recorded
        current = emit_once(
            store,
            f"step_done:{name}",
            "step_done",
            _step_detail(name, current.steps[name].result_digest, results[name]),
            emit,
        )
    ran: list[str] = []
    for spec in specs:
        if current.steps[spec.name].state == "done":
            continue
        try:
            if before_step is not None:
                before_step(spec.name)
        except QuickError as err:
            return _end(store, results, ran, err, emit, None)
        name = spec.name
        store.update_manifest(_start(name))
        try:
            result = spec.run(StepContext(store, name, results))
            if not isinstance(result, StepResult):
                raise TypeError("a step must return a StepResult")
            digest = store.write_step(name, result)
        except QuickError as err:
            return _end(store, results, ran, err, emit, name)
        except Exception as exc:  # noqa: BLE001 - the message can hold data; only the class name is kept
            return _end(store, results, ran, None, emit, name, exception=type(exc).__name__)
        results[name] = result
        ran.append(name)
        store.update_manifest(_done(name, digest))
        current = emit_once(store, f"step_done:{name}", "step_done", _step_detail(name, digest, result), emit)
    current = store.read_manifest()
    if all(current.steps[n].state == "done" for n in STEP_NAMES):
        detail = dict(finish_detail(results)) if finish_detail is not None else {}
        return _terminate(
            store,
            results,
            ran,
            emit,
            key="finished",
            kind="finished",
            detail=detail,
            change=lambda m: m.with_state("succeeded", exit_code=EXIT_OK),
            state="succeeded",
        )
    return RunOutcome("running", current, results, None, EXIT_OK, None, ran)


def _start(name: str) -> Callable[[RunManifest], RunManifest]:
    return lambda m: m.with_step(name, "pending", attempt=m.steps[name].attempt + 1)


def _done(name: str, digest: str) -> Callable[[RunManifest], RunManifest]:
    return lambda m: m.with_step(name, "done", result_digest=digest)


def _terminate(
    store: RunStore,
    results: dict[str, StepResult],
    ran: list[str],
    emit: Emit | None,
    *,
    key: str,
    kind: str,
    detail: Mapping[str, object],
    change: Callable[[RunManifest], RunManifest],
    state: RunState,
    reason: str | None = None,
    code: int = EXIT_OK,
    exception: str | None = None,
) -> RunOutcome:
    """Emit the terminal event, then write the terminal state (in this order: a crash in between leaves a
    `running` manifest that resumes, never a terminal state without its event). An exception from the event
    is kept as `emit_error`; the state is written regardless."""
    emit_error: str | None = None
    try:
        emit_once(store, key, kind, detail, emit)
    except Exception as exc:  # noqa: BLE001 - the ledger is down or full; the outcome must not be lost
        emit_error = type(exc).__name__
    manifest = store.update_manifest(change)
    return RunOutcome(state, manifest, results, reason, code, exception, ran, emit_error)


def _end(
    store: RunStore,
    results: dict[str, StepResult],
    ran: list[str],
    err: QuickError | None,
    emit: Emit | None,
    step: str | None,
    *,
    exception: str | None = None,
) -> RunOutcome:
    """Record a stop or a failure: the event first, then the state.

    A stop is exit 75 (`kill_switch_set`) and also `kill_switch_unknown` (exit 1): the run could not tell
    whether it may go on, so it is `stopped` and resumable, not `failed`.
    """
    if err is not None and (err.exit_code == EXIT_STOPPED or err.reason is Reason.kill_switch_unknown):
        reason = err.reason.value
        attempt = store.read_manifest().attempt
        return _terminate(
            store,
            results,
            ran,
            emit,
            key=f"stopped:{attempt}",
            kind="stopped",
            detail={"reason": reason, "step": step},
            change=lambda m: m.with_state("stopped", reason=reason, exit_code=err.exit_code),
            state="stopped",
            reason=reason,
            code=err.exit_code,
        )
    reason = err.reason.value if err is not None else Reason.internal_error.value
    code = err.exit_code if err is not None else EXIT_FAIL

    def fail(m: RunManifest) -> RunManifest:
        if step is not None:
            m = m.with_step(step, "failed", reason=reason)
        return m.with_state("failed", reason=reason, exit_code=code, exception=exception)

    return _terminate(
        store,
        results,
        ran,
        emit,
        key="failed",
        kind="failed",
        detail={"reason": reason, "step": step, "exception": exception},
        change=fail,
        state="failed",
        reason=reason,
        code=code,
        exception=exception,
    )
