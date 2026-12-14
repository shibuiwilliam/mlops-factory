"""The exclusive training lease, the kill switch and the audit events (design 18 sections 3.7, 5.2, 8.2).

Start order (`start_run`, section 3.7), each refusal before the next step and none of them creating the
run directory: validate the request -> the input path -> the file size cap -> the header (columns, metric)
-> the kill switch -> the exclusive lease -> hash the input -> the run directory with `request.json` and
`manifest.json`. `start_resume` follows the resume table (section 5.2.1) and catches up any audit event a
stored run is missing. The lease is held for the whole run (`with` block of the session).

The ledger gets audit events only (entity `quick_run`): no job row, no budget reservation. An event is
at-least-once and carries an `attempt`; its detail holds digests, counts, metrics and reason codes, never
a value or a column name.
"""

from __future__ import annotations

import contextlib
import math
import re
import shutil
import sqlite3
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import asset, intake, text_embed
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.ids import QuickPaths, new_run_id
from mlops_factory.quick.limits import Limits
from mlops_factory.quick.manifest import RunManifest, RunStore, remove_stale_temp_files
from mlops_factory.quick.request import (
    QuickRequest,
    ResumeRequest,
    check_metric_allowed,
    validate_for_profile,
)
from mlops_factory.quick.results import StepResult
from mlops_factory.quick.steps import (
    Emit,
    ResumeAction,
    catch_up_events,
    decide_resume,
    emit_once,
    verify_run,
)

if TYPE_CHECKING:
    import uuid

ACTOR = "quick"
ENTITY = "quick_run"
AUDIT_KINDS: frozenset[str] = frozenset({"started", "step_done", "finished", "failed", "stopped"})
_AUDIT_STR = re.compile(r"^[A-Za-z0-9_.:\- ]{0,100}$")
_KEY = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


# ----------------------------------------------------------------------------- the audit events


# Why a slash is allowed here at all: `asset_repo` is set only from `asset.AssetProvenance.repo` and
# `encoder_repo` (D07) only from `text_embed.TextEmbeddingProvenance.repo`, each an `owner/name` of the
# person's allow-list (the same shape, checked by the model and by the entry). A path would have more
# segments, a leading slash or `..`, and none of those match; two plain segments cannot be told from a repo
# id by shape, which is why no other key may use this pattern.
_AUDIT_REPO = re.compile(r"^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}$")


def _audit_value(value: object, depth: int = 0, key: str = "") -> object:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        # `asset_repo` (D06) and `encoder_repo` (D07) are `owner/name`, a public registry name the person
        # approved; no other string may hold a slash (a slash is how a path would get through)
        if key in ("asset_repo", "encoder_repo") and _AUDIT_REPO.fullmatch(value):
            return value
        return value if _AUDIT_STR.fullmatch(value) else "<redacted>"
    if isinstance(value, list | tuple) and depth < 2:
        return [_audit_value(v, depth + 1) for v in value[:50]]
    if isinstance(value, Mapping) and depth < 2:
        return {
            str(k): _audit_value(v, depth + 1) for k, v in list(value.items())[:50] if _KEY.fullmatch(str(k))
        }
    return "<redacted>"


def audit_detail(detail: Mapping[str, object]) -> dict[str, object]:
    """The detail of an event: digests, counts, metrics and codes. A string outside the safe alphabet (or any
    object that is not a plain value) is replaced, a key outside `[a-z][a-z0-9_]*` is dropped."""
    out = {k: _audit_value(v, 0, k) for k, v in detail.items() if _KEY.fullmatch(k)}
    out.setdefault("attempt", 1)
    return out


def audit(paths: FactoryPaths, run_id: str, kind: str, actor: str = ACTOR, **detail: object) -> int:
    """Append `quick_run/<run_id>/<kind>` to the control ledger (own transaction). Returns the event number.

    At-least-once: the caller may emit the same event again after a crash; `attempt` (default 1) tells
    them apart. Opens the ledger with the usual migration; creates no job and reserves no budget.
    """
    if kind not in AUDIT_KINDS:
        raise ValueError("unknown audit kind")
    from mlops_factory.control.ledger import Ledger

    with Ledger(paths.control_db) as led:
        return led.record(ENTITY, run_id, kind, actor, **audit_detail(detail))


def make_emit(paths: FactoryPaths, run_id: str) -> Emit:
    def emit(kind: str, detail: Mapping[str, object]) -> object:
        return audit(paths, run_id, kind, ACTOR, **dict(detail))

    return emit


# ----------------------------------------------------------------------------- the kill switch


def kill_switch_state(root: Path) -> bool:
    """True when the kill switch is set. A database that cannot be read is `kill_switch_unknown` (exit 1)."""
    from mlops_factory.orchestration.ledger import read_kill_switch

    try:
        return bool(read_kill_switch(root))
    except sqlite3.Error:
        raise QuickError(Reason.kill_switch_unknown) from None


def check_kill_switch(
    paths: FactoryPaths, run_id: str, *, attempt: int = 1, run_created: bool = False
) -> None:
    """The check before the lease (start and resume): set -> one `stopped` event and exit 75; unreadable ->
    exit 1 `kill_switch_unknown` and a best-effort `failed` event (none when the ledger cannot be written)."""
    try:
        stopped = kill_switch_state(paths.root)
    except QuickError as err:
        with contextlib.suppress(sqlite3.Error, OSError):
            audit(
                paths,
                run_id,
                "failed",
                ACTOR,
                reason=Reason.kill_switch_unknown.value,
                attempt=attempt,
                run_created=run_created,
            )
        raise err from None
    if stopped:
        audit(
            paths,
            run_id,
            "stopped",
            ACTOR,
            reason=Reason.kill_switch_set.value,
            attempt=attempt,
            run_created=run_created,
        )
        raise QuickError(Reason.kill_switch_set)


def running_kill_switch(root: Path) -> Callable[[str], None]:
    """The check for `run_steps(before_step=...)` and between trials: raises 75 when set, 1 when unreadable.

    It writes no event: the runner records `stopped` / `failed` in the run's own manifest and ledger.
    """

    def check(_step: str = "") -> None:
        if kill_switch_state(root):
            raise QuickError(Reason.kill_switch_set)

    return check


# ----------------------------------------------------------------------------- the lease


@contextmanager
def acquire(paths: FactoryPaths, run_id: str) -> Generator[object]:
    """Hold the exclusive `training` lease (`runtime.exclusive.hold`, detail `quick:<run_id>`) for the block.

    Another training or load test holding it is `QuickError(lease_busy)`, exit 73.
    """
    from mlops_factory.runtime import exclusive

    with contextlib.ExitStack() as stack:
        try:
            holder = stack.enter_context(exclusive.hold(paths, "training", detail=f"quick:{run_id}"))
        except exclusive.ExclusiveBusy:
            raise QuickError(Reason.lease_busy) from None
        yield holder


# ----------------------------------------------------------------------------- starting and resuming


@dataclass
class RunSession:
    """A started or resumed run, with the lease held until the `with` block ends."""

    action: Literal["new", "continue", "return_stored"]
    paths: QuickPaths
    store: RunStore
    request: QuickRequest
    manifest: RunManifest
    limits: Limits
    emit: Emit
    results: dict[str, StepResult] = field(default_factory=dict)  # verified results of the done steps
    before_step: Callable[[str], None] = field(default=lambda _name: None)


def _annotate(err: QuickError, fpaths: FactoryPaths, run_id: str) -> QuickError:
    if err.run_id is None:
        err.run_id = run_id
        err.run_created = QuickPaths(fpaths, run_id).exists()
    return err


def _data_arg(request: QuickRequest) -> str:
    """The `--data` path of a request that has no `--asset` (the request model allows exactly one)."""
    if request.data is None:
        raise QuickError(Reason.invalid_argument, fields=["asset", "data"], why="required")
    return request.data


@contextmanager
def start_run(
    fpaths: FactoryPaths,
    request: QuickRequest,
    *,
    run_id: str | None = None,
    now: datetime | None = None,
    uuid_factory: Callable[[], uuid.UUID] | None = None,
) -> Generator[RunSession]:
    """Validate, check the kill switch, take the lease, create the run (design 18 section 3.7).

    A refusal raises `QuickError` (with `run_id` and `run_created` set) and never leaves a run directory
    before the lease is held. The lease is released when the block ends.
    """
    rid = run_id or new_run_id(now, uuid_factory)
    try:
        limits = validate_for_profile(request)
        resolved = asset.resolve_asset(request.asset, fpaths) if request.asset is not None else None
        real = (
            intake.check_data_path(resolved.path, fpaths, asset_tree=True)
            if resolved is not None
            else intake.check_data_path(_data_arg(request), fpaths)
        )
        intake.check_file_size(real, limits)  # before anything reads, hashes or parses the file
        header = intake.read_header(real)
        intake.check_unique_columns(header)
        intake.validate_columns(request, header)
        check_metric_allowed(request.task, request.metric)
        # D07: the encoder asset and the text plugin are checked before a run directory exists
        prepared = text_embed.prepare(request.encoder, fpaths) if request.encoder is not None else None
        check_kill_switch(fpaths, rid)
        with acquire(fpaths, rid):
            paths = QuickPaths(fpaths, rid)
            # D07: sentences a killed earlier run left staged are removed before any data is read
            text_embed.sweep_stale_texts(paths.quick_root)
            # hashed before the run directory exists: a refusal here leaves no half-made run behind
            data_sha256 = intake.hash_data_file(real, limits)
            if resolved is not None and data_sha256 != resolved.provenance.data_sha256:
                raise QuickError(
                    Reason.path_refused, why="asset_changed"
                )  # changed between the verification and this read
            try:
                paths.create_run_dirs()
            except FileExistsError:
                raise QuickError(Reason.internal_error, why="run_exists") from None
            store = RunStore(paths)
            try:
                store.create(
                    request,
                    RunManifest.new(
                        rid,
                        request,
                        data_sha256=data_sha256,
                        asset=resolved.provenance if resolved is not None else None,
                        text_embedding=prepared.provenance if prepared is not None else None,
                    ),
                )
            except BaseException:
                shutil.rmtree(paths.run_dir, ignore_errors=True)  # no manifest yet: nothing to resume
                raise
            emit = make_emit(fpaths, rid)
            manifest = emit_once(
                store,
                "started",
                "started",
                {
                    "request_digest": request.digest(),
                    "data_sha256": data_sha256,
                    **asset.audit_detail(resolved.provenance if resolved is not None else None),
                    **text_embed.audit_detail(prepared.provenance if prepared is not None else None),
                },
                emit,
            )
            yield RunSession(
                "new",
                paths,
                store,
                request,
                manifest,
                limits,
                emit,
                before_step=running_kill_switch(fpaths.root),
            )
    except QuickError as err:
        raise _annotate(err, fpaths, rid) from None


def _catch_up(store: RunStore, emit: Emit, *, started: bool = False, steps: bool = True) -> None:
    """Emit the audit events a stored run is missing (best effort: a ledger that is still unavailable must not
    block returning a stored result or refusing a failed run; the keys stay unrecorded, so the next
    resume tries again)."""
    with contextlib.suppress(Exception):
        catch_up_events(store, emit, started=started, steps=steps)


@contextmanager
def start_resume(fpaths: FactoryPaths, run_id: str) -> Generator[RunSession]:
    """Resume a stored run (design 18 section 5.2.1): `succeeded` returns the stored results (no lease),
    `failed` is `not_resumable`, `stopped` and a crashed `running` run continue from the stored copy of the
    data after the kill switch check and under the lease. An unknown or bad run id is `run_not_found`."""
    ResumeRequest(run_id=run_id)
    paths = QuickPaths(fpaths, run_id)
    try:
        if not paths.exists():
            raise QuickError(Reason.run_not_found)
        store = RunStore(paths)
        manifest = store.read_manifest()
        emit = make_emit(fpaths, run_id)
        if manifest.state == "succeeded":
            results = verify_run(store, manifest)
            request = store.read_request()
            _catch_up(store, emit)
            yield RunSession(
                "return_stored",
                paths,
                store,
                request,
                store.read_manifest(),
                validate_for_profile(request),
                emit,
                results,
            )
            return
        if manifest.state == "failed":
            _catch_up(store, emit)
            raise QuickError(Reason.not_resumable)
        check_kill_switch(fpaths, run_id, attempt=manifest.attempt + 1, run_created=True)
        with acquire(fpaths, run_id):
            # D07: sentences a killed run left staged (this run's or another's) go before any data is read
            text_embed.sweep_stale_texts(paths.quick_root)
            manifest = store.read_manifest()  # re-read under the lease: another resume may have finished
            action = decide_resume(manifest)
            request = store.read_request()
            limits = validate_for_profile(request)
            results = verify_run(store, manifest)
            if action is ResumeAction.RETURN_STORED:
                _catch_up(store, emit)
                yield RunSession(
                    "return_stored",
                    paths,
                    store,
                    request,
                    store.read_manifest(),
                    limits,
                    emit,
                    results,
                )
                return
            remove_stale_temp_files(paths.run_dir)  # a write that a killed process left half done
            _catch_up(
                store, emit, started=True, steps=False
            )  # the events of the execution that ended, before the new one
            manifest = store.update_manifest(
                lambda m: m.touch(
                    state="running", attempt=m.attempt + 1, reason=None, exit_code=None, exception=None
                )
            )
            yield RunSession(
                "continue",
                paths,
                store,
                request,
                manifest,
                limits,
                emit,
                results,
                running_kill_switch(fpaths.root),
            )
    except QuickError as err:
        raise _annotate(err, fpaths, run_id) from None
