"""The steps of one batch job, one call each (J05, docs/dev/adr/0028-batch-inference.md, ADR-0068).

`batch.run.run_batch` does a whole job in one process. A workflow cannot: it runs the same job as several
activities, possibly in different processes and after a crash. This module cuts the SAME runner
(`run._Runner`: the same Predictor call, chunk files, ledger transitions, staging, ledger decision and
settlement) into calls that each do one thing and are safe to repeat or to lose:

    session = BatchSession(paths, request, owner=<token>)
    session.open()          claim the job (create, resume or find it final), reconcile files and chunks
    session.next_chunk()    the first chunk that is not committed: score it, write it, commit it
    session.finish()        stage everything, let the ledger decide, move the staging into place
    session.release(code)   give the job up as `failed` (resumable), e.g. the workflow was cancelled

Nothing here imports Temporal. The output of a job run this way is byte for byte the output of the CLI
(`tests/integration/test_j05_batch_workflow.py` compares the digests), because the code is the same.

Ownership. `owner` is a 32-64 hex token. Every step of one workflow presents the same token (derived from the
workflow id), and the ledger still requires the owning PROCESS to be alive (`BatchStore.claim`): a job whose
process died is taken over by the next `open` (attempt + 1) with the committed chunks reused, a job whose
owner is the same token in the same live process is simply continued.

Resources. A chunk is scored under the compute lease (`runtime.exclusive`, kind `load_test`: the existing
rule that a training and a load measurement never run together; batch scoring is the load). A live holder
defers the chunk: nothing is counted, no attempt is recorded, the caller waits and asks again.

Profile. The MACHINE's active profile (`backends.matrix_backend.active_profile`: `FACTORY_PROFILE`, else the
live runtime supervisor; undetermined means `lite`, the most restrictive) is the authority. A request names a
profile only to ask for caps at or below it (`effective_profile`); a larger one is refused. The profile's
thread count (`Profile.thread_env`, `cpu_threads`) is applied while the Predictor is loaded and while a chunk
is scored (`profile_threads`: the environment the backends read at load, the numpy/BLAS/OpenMP pools through
threadpoolctl, and torch's pool when torch is already imported), then restored.

Process mix. xgboost/lightgbm and multi-threaded torch cannot share a process (docs/dev/report/m7-spike.md).
A long-lived batch worker could be asked for both over its life, so `process_conflict` refuses a candidate
whose family conflicts with what the process already imported, before anything is loaded. LIMITATION: the
refusal lasts for the life of the worker process (the imported library cannot be unloaded); the remedy is
to restart the worker (`factory temporal worker --stop`, then `factory temporal worker --detach`). There is no
second worker or queue for it.

Input snapshots. `stage_input` copies an input into `.factory/batch-inputs/` (a 0700 directory, files 0600,
named by the digest of their bytes). They PERSIST until purged (`purge_inputs`, `factory batch purge-inputs`):
the raw input may be sensitive, and a job that is still unfinished needs its snapshot to resume.
"""

from __future__ import annotations

import contextlib
import logging
import os
import secrets
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq

from mlops_factory.backends.matrix_backend import active_profile
from mlops_factory.canonical import digest_bytes, digest_file, is_digest
from mlops_factory.interfaces.batch import BatchRequest
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import PROFILES
from mlops_factory.runtime import exclusive
from mlops_factory.serving.loader import verified_bundle

from .job import (
    FINAL_STATES,
    JOB_KEY,
    BatchError,
    BatchIntegrityError,
    BatchRequestError,
    BatchStore,
    JobRecord,
    LostOwnership,
    load_job,
    read_input,
)
from .limits import BatchLimitError
from .run import (
    ChunkInterrupted,
    PredictionFailed,
    PreparedJob,
    _Runner,
    prepare_request,
    settled_result,
)

BOOSTER_MODULES = ("xgboost", "lightgbm")
BOOSTER_KINDS = frozenset({"xgboost", "lightgbm"})
TORCH_CASES = frozenset({"vision_demo", "nlp_demo"})
LEASE_KIND = "load_test"
LEASE_DETAIL = "batch inference chunk"

INPUTS_DIR = "batch-inputs"
MIN_PURGE_AGE_S = 60.0  # a snapshot younger than this is never purged (its job may not have claimed it yet)
LEASE_RELEASE_ATTEMPTS = 2

log = logging.getLogger("mlops_factory.batch")

ChunkStatus = Literal["committed", "done", "deferred", "cancel_requested", "interrupted", "failed"]


class ProcessConflict(PredictorLoadError):
    """The candidate's library family cannot share this process with what it already imported."""

    code = "process_conflict"


class LeaseReleaseError(BatchError):
    """The compute lease of a chunk could not be given back (it stays held by this live process)."""


RESTART_REMEDY = (
    "restart the worker: `factory temporal worker --stop`, then `factory temporal worker --detach`"
)


# ----------------------------------------------------------------------------- profile


def _rank(name: str) -> int:
    return PROFILES[name].min_ram_gib


def active_profile_name() -> str:
    """The machine's active profile; `lite`, the most restrictive, when it cannot be determined."""
    prof = active_profile()
    return prof.name if prof is not None else "lite"


def effective_profile(requested: str | None) -> str:
    """The profile whose limits apply: the active one is the authority, a request may only ask for at most
    that (`None` = the active profile). A larger one raises `BatchLimitError` (nothing was started)."""
    active = active_profile_name()
    if requested is None:
        return active
    if requested not in PROFILES:
        raise BatchLimitError(f"unknown profile {requested!r}")
    if _rank(requested) > _rank(active):
        raise BatchLimitError(f"profile {requested!r} is above the active profile {active!r}")
    return requested


_ENV_LOCK = threading.RLock()


@contextmanager
def profile_threads(profile_name: str) -> Generator[int]:
    """Run the block with the profile's thread caps: its `thread_env` (what the backends read at load, with
    `FACTORY_PROFILE`), the OpenMP/BLAS pools of the libraries already loaded (threadpoolctl) and torch's
    pool when torch is imported. Everything is restored afterwards. The environment is process-wide, so a
    lock serialises these blocks; the worker has one activity slot, so nothing else runs meanwhile."""
    from threadpoolctl import threadpool_limits

    prof = PROFILES[profile_name]
    n = prof.cpu_threads
    with _ENV_LOCK:
        env = prof.thread_env
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        torch = sys.modules.get("torch")
        previous = torch.get_num_threads() if torch is not None else None
        try:
            with threadpool_limits(limits=n):
                if torch is not None:
                    torch.set_num_threads(n)
                yield n
        finally:
            if torch is not None and previous is not None:
                torch.set_num_threads(previous)
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def process_conflict(manifest: Any, modules: Mapping[str, object] | None = None) -> str | None:
    """Why a candidate cannot be loaded in a process with these imported `modules`, or None.

    A booster candidate (backend kind xgboost or lightgbm) needs a process that never imported torch (the
    registry's own guard says the same at load time); a torch candidate (vision, nlp, or backend kind torch)
    needs a process that never imported a booster library. The second order is NOT caught by the registry,
    and was measured to crash the process (docs/dev/report/m7-spike.md, S2-35)."""
    loaded = sys.modules if modules is None else modules
    backend = getattr(manifest, "inference_backend", None)  # candidate.v1 has none: the legacy path
    kind = getattr(backend, "kind", None)
    if kind in BOOSTER_KINDS and "torch" in loaded:
        return "torch_in_process"
    needs_torch = kind == "torch" or getattr(manifest, "case", None) in TORCH_CASES
    if needs_torch and any(m in loaded for m in BOOSTER_MODULES):
        return "booster_in_process"
    return None


@dataclass(frozen=True)
class Summary:
    """The job as the ledger records it now. Counts and digests, never a row value or a row id."""

    job_key: str
    state: str  # running | failed | completed | tolerance_exceeded | cancelled
    n_input: int
    n_failed: int | None  # None until the job decided (completed, tolerance_exceeded)
    attempt: int
    chunks_total: int
    chunks_committed: int
    output_digest: str | None
    manifest_digest: str | None
    failed_digest: str | None
    resumed: bool

    @property
    def n_scored(self) -> int | None:
        return None if self.n_failed is None else self.n_input - self.n_failed

    @property
    def coverage(self) -> float | None:
        return None if self.n_failed is None else (self.n_input - self.n_failed) / self.n_input

    @property
    def final(self) -> bool:
        return self.state in FINAL_STATES


@dataclass(frozen=True)
class OpenResult:
    summary: Summary
    owned: bool  # this owner may run chunks (False: the job is final)
    committed_at_open: int  # chunks reused from an earlier attempt


@dataclass(frozen=True)
class ChunkReport:
    status: ChunkStatus
    index: int | None = None
    remaining: int = 0
    scored: int = 0
    failed: int = 0
    reason: str = ""
    holder: str = ""  # who holds the compute lease (status deferred): its kind


def _summary(store: BatchStore, job: JobRecord, *, resumed: bool) -> Summary:
    chunks = store.chunks(job.job_key)
    return Summary(
        job_key=job.job_key,
        state=job.state,
        n_input=job.n_rows,
        n_failed=job.failed_rows if job.state in ("completed", "tolerance_exceeded") else None,
        attempt=job.attempt,
        chunks_total=job.n_chunks,
        chunks_committed=sum(1 for c in chunks if c.state == "committed"),
        output_digest=job.output_digest,
        manifest_digest=job.manifest_digest,
        failed_digest=job.failed_manifest_digest,
        resumed=resumed or job.attempt > 1,
    )


class BatchSession:
    """One job, one owner. Create one per step; `close()` it (or use `with`)."""

    def __init__(
        self,
        paths: FactoryPaths,
        request: BatchRequest,
        *,
        owner: str,
        prepared: PreparedJob | None = None,
        lease_s: float | None = None,
        profile: str | None = None,
    ) -> None:
        self.paths = paths
        self.request = request
        self.owner = owner
        self.profile = profile  # the (already checked) profile whose thread caps apply; None: none applied
        if prepared is None:
            manifest, _obj, _dir = verified_bundle(paths, request.candidate)
            why = process_conflict(manifest)
            if why is not None:
                raise ProcessConflict(
                    f"{why}: this process cannot load a {manifest.case} candidate; {RESTART_REMEDY}"
                )
            with self._threads():
                prepared = prepare_request(paths, request)
        self.prepared = prepared
        self.key = prepared.plan.job_key
        kwargs: dict[str, Any] = {} if lease_s is None else {"lease_s": lease_s}
        self.store = BatchStore.open(paths.control_db, token=owner, **kwargs)

    def _threads(self) -> contextlib.AbstractContextManager[Any]:
        return profile_threads(self.profile) if self.profile is not None else contextlib.nullcontext()

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> BatchSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ helpers

    def _runner(self, stop: Callable[[], bool] | None = None) -> _Runner:
        job = self.store.job(self.key)
        if job is None:
            raise BatchIntegrityError(f"batch job {self.key} is not in the ledger")
        p = self.prepared
        return _Runner(
            paths=self.paths,
            store=self.store,
            plan=p.plan,
            inp=p.inp,
            loaded=p.loaded,
            spec=p.spec,
            rate=p.rate,
            contract=p.contract,
            resumed=job.attempt > 1,
            attempt=job.attempt,
            stop=stop,
        )

    def summary(self) -> Summary:
        job = self.store.job(self.key)
        if job is None:
            raise BatchIntegrityError(f"batch job {self.key} is not in the ledger")
        return _summary(self.store, job, resumed=False)

    def _failed(self, runner: _Runner, code: str) -> Summary:
        """End this owner's attempt as `failed` (resumable) and report it."""
        runner._fail_quietly(code[:200])
        return self.summary()

    # ------------------------------------------------------------------ open

    def open(self) -> OpenResult:
        """Create the job, continue it (same owner), take it over (its process died, its lease ran out, or it
        failed) or find it final. For an owned job the files and chunks are reconciled exactly as a resumed
        CLI run does: torn and unreferenced files removed, an uncommitted chunk discarded, a committed chunk
        kept only if its file still has the recorded digest. Raises `BatchInProgress` when another live
        process owns the job."""
        claim = self.store.claim(self.prepared.plan)
        if not claim.owned:  # final (an accepted cancel ended it at the claim, too)
            result = settled_result(self.paths, self.store, self.key, resumed=False)
            job = self.store.job(self.key)
            assert job is not None
            return OpenResult(_summary(self.store, job, resumed=result.resumed), False, 0)
        runner = self._runner()
        try:
            runner._reconcile()
        except LostOwnership:
            raise
        except Exception as exc:  # noqa: BLE001 - any failure ends the attempt as failed (resumable)
            return OpenResult(self._failed(runner, f"error:{type(exc).__name__}"), False, 0)
        summary = self.summary()
        return OpenResult(summary, True, summary.chunks_committed)

    # ------------------------------------------------------------------ one chunk

    def next_chunk(self, stop: Callable[[], bool] | None = None, *, use_lease: bool = True) -> ChunkReport:
        """Score, write and commit the first chunk that is not committed.

        - `done`: every chunk is committed (nothing was done);
        - `deferred`: the compute lease is held by a live training or load test (nothing was counted);
        - `cancel_requested`: a cancel was accepted for the job; nothing was started (`finish` ends it);
        - `interrupted`: `stop()` turned true while the chunk was scored; nothing was written, the chunk
          is pending, the job is still owned (the caller releases it or asks again);
        - `failed`: the predictor failed on valid records, an output was invalid, or a file did not match
          its digest: the job ended `failed` (resumable) and this owner no longer owns it;
        - `committed`: the chunk is committed; `remaining` chunks are left.
        Raises `LostOwnership` when someone else owns the job now: this owner must touch nothing."""
        if all(c.state == "committed" for c in self.store.chunks(self.key)):
            return ChunkReport("done")  # nothing to score: no lease, no ledger write
        holder = None
        if use_lease:
            try:
                holder = exclusive.acquire(self.paths, LEASE_KIND, detail=LEASE_DETAIL)
            except exclusive.ExclusiveBusy as busy:
                return ChunkReport("deferred", holder=busy.holder.kind)
        try:
            with self._threads():
                report = self._next_chunk(stop)
        finally:
            if holder is not None:
                self._release_lease(holder)  # raises LeaseReleaseError when it cannot (visible, not silent)
        return report

    def _release_lease(self, holder: exclusive.Holder) -> None:
        """Give the compute lease back; one retry, every failure logged. A lease that cannot be released
        stays held by this LIVE process, so it must not pass unnoticed: `LeaseReleaseError`."""
        for attempt in range(1, LEASE_RELEASE_ATTEMPTS + 1):
            try:
                exclusive.release(self.paths, holder)
                return
            except Exception as exc:  # noqa: BLE001 - class name only
                log.error("batch lease release failed (attempt %d: %s)", attempt, type(exc).__name__)
        raise LeaseReleaseError("the compute lease could not be released; it is still held by this process")

    def _next_chunk(self, stop: Callable[[], bool] | None) -> ChunkReport:
        store, key = self.store, self.key
        pending = [c for c in store.chunks(key) if c.state != "committed"]
        if not pending:
            return ChunkReport("done")
        chunk = pending[0]
        if chunk.state == "written":  # an uncommitted file of this attempt: score it again
            store.discard_chunk(key, chunk.index, "uncommitted")
            chunk = next(c for c in store.chunks(key) if c.index == chunk.index)
        runner = self._runner(stop)
        if not store.begin_chunk(key, chunk.index):
            return ChunkReport("cancel_requested", index=chunk.index, remaining=len(pending))
        try:
            runner._process(chunk)
        except ChunkInterrupted:
            return ChunkReport("interrupted", index=chunk.index, remaining=len(pending))
        except LostOwnership:
            raise
        except BatchError as exc:
            code = str(exc) if isinstance(exc, PredictionFailed) else type(exc).__name__
            self._failed(runner, code)
            return ChunkReport("failed", index=chunk.index, remaining=len(pending), reason=code[:80])
        except Exception as exc:  # noqa: BLE001 - class name only: predictor text may quote values
            code = f"error:{type(exc).__name__}"
            self._failed(runner, code)
            return ChunkReport("failed", index=chunk.index, remaining=len(pending), reason=code[:80])
        done = next(c for c in store.chunks(key) if c.index == chunk.index)
        return ChunkReport(
            "committed",
            index=chunk.index,
            remaining=len(pending) - 1,
            scored=done.scored_rows or 0,
            failed=done.failed_rows or 0,
        )

    # ------------------------------------------------------------------ end

    def finish(self) -> Summary:
        """Decide the job. A cancel that was accepted wins (`cancelled`, nothing published). Otherwise
        everything is staged and fsynced first, then ONE ledger transaction decides (completed or
        tolerance_exceeded), then `settle` moves the staging into place: the manifest is final only after
        its files were checked against the ledger. Raises `LostOwnership` (touch nothing) or returns the
        summary; a failure while staging ends the job `failed` (resumable)."""
        job = self.store.job(self.key)
        if job is None:
            raise BatchIntegrityError(f"batch job {self.key} is not in the ledger")
        if job.state in FINAL_STATES:
            settled_result(self.paths, self.store, self.key, resumed=False)
            return self.summary()
        runner = self._runner()
        try:
            if job.cancel_requested:
                self.store.finish(self.key, "cancelled", error="cancel_requested")
            else:
                runner._decide()
        except LostOwnership:
            raise
        except BatchError as exc:
            self._failed(runner, str(exc) if isinstance(exc, PredictionFailed) else type(exc).__name__)
        except Exception as exc:  # noqa: BLE001
            self._failed(runner, f"error:{type(exc).__name__}")
        # the files are settled and, for a completed job, verified against the ledger (BatchIntegrityError
        # otherwise): the manifest is final only after that check
        settled_result(self.paths, self.store, self.key, resumed=False)
        return self.summary()

    # ------------------------------------------------------------------ give up

    def release(self, code: str) -> bool:
        """End this owner's attempt as `failed` with `code` (resumable by the next `open`), e.g. the
        workflow was cancelled or stopped. False when this owner no longer owns the job."""
        try:
            self.store.finish(self.key, "failed", error=code[:200])
        except LostOwnership:
            return False
        return True


# ----------------------------------------------------------------------------- input snapshots


def staged_input_path(paths: FactoryPaths, digest: str) -> Path:
    """Where the snapshot with this digest lives: `.factory/batch-inputs/<hex>.parquet`. The digest must be
    exactly `sha256:<64 lowercase hex>` (`canonical.is_digest`): nothing else, so no path part can get in."""
    if not (isinstance(digest, str) and is_digest(digest)):
        raise BatchRequestError("an input snapshot is named by its digest sha256:<64 hex>")
    name = f"{digest[len('sha256:') :]}.parquet"
    if "/" in name or ".." in name or "\\" in name:  # unreachable for a digest; kept as the stated rule
        raise BatchRequestError("an input snapshot is named by its digest sha256:<64 hex>")
    return paths.factory / INPUTS_DIR / name


def _private_dir(directory: Path) -> None:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(directory, 0o700)


def stage_input(paths: FactoryPaths, source: Path) -> str:
    """Copy the input file to its content-addressed snapshot and return its digest.

    A workflow payload carries refs and digests only, never a path, so the input travels as a snapshot
    named by the digest of its bytes (the same digest the job key uses: `job.read_input`). The bytes are read
    once and written to a temporary file with an unpredictable name, created exclusively and without
    following links (`O_EXCL | O_NOFOLLOW`, mode 0600) in a 0700 directory, fsynced and renamed; the staged
    file is then checked with `read_input` (a unique, non-empty string `row_id`, the Parquet table) and
    removed again when it is refused, so a bad input starts nothing. An existing snapshot with the same
    digest is reused.

    RETENTION: a snapshot persists until it is purged (`purge_inputs`, `factory batch purge-inputs`). The raw
    input may be sensitive; purge it when its job is done."""
    try:
        data = Path(source).read_bytes()
    except OSError as exc:
        raise BatchRequestError(f"cannot read the input file ({type(exc).__name__})") from exc
    digest = digest_bytes(data)
    dest = staged_input_path(paths, digest)
    _private_dir(dest.parent)
    if dest.is_file() and not dest.is_symlink() and digest_file(dest) == digest:
        read_input(dest)
        return digest
    tmp = dest.with_name(f".{secrets.token_hex(8)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    dfd = os.open(dest.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    try:
        read_input(dest)
    except BatchRequestError:
        dest.unlink(missing_ok=True)
        raise
    return digest


def input_row_count(path: Path) -> int:
    """The number of rows of a Parquet file from its footer (no data is read). BatchRequestError otherwise."""
    try:
        return int(pq.read_metadata(path).num_rows)
    except Exception as exc:
        raise BatchRequestError(f"the input is not a readable Parquet table ({type(exc).__name__})") from exc


@dataclass(frozen=True)
class PurgeReport:
    removed: tuple[str, ...]  # digests of the snapshots that were deleted
    kept_unfinished: tuple[str, ...]  # the input of a running or failed (resumable) job
    kept_recent: tuple[str, ...]  # younger than `older_than_days` (or the grace period)


def purge_inputs(
    paths: FactoryPaths,
    *,
    older_than_days: float = 0.0,
    dry_run: bool = False,
    now: Callable[[], float] = time.time,
) -> PurgeReport:
    """Delete the input snapshots that no UNFINISHED job needs and that are older than `older_than_days`
    (and always older than `MIN_PURGE_AGE_S`, a grace for a job that has not claimed its snapshot yet).
    A job that is `running` or `failed` (resumable) keeps its snapshot; a final job (completed,
    tolerance_exceeded, cancelled) does not need it any more. Files that are not snapshots are not touched."""
    directory = paths.factory / INPUTS_DIR
    if not directory.is_dir():
        return PurgeReport((), (), ())
    busy: set[str] = set()
    if paths.control_db.is_file():
        conn = sqlite3.connect(paths.control_db, timeout=15.0)
        try:
            busy = {
                str(r[0])
                for r in conn.execute(
                    "SELECT input_digest FROM batch_jobs WHERE state IN ('running','failed')"
                )
            }
        except sqlite3.OperationalError:  # no batch tables yet: no job needs anything
            busy = set()
        finally:
            conn.close()
    minimum = max(MIN_PURGE_AGE_S, older_than_days * 86400.0)
    removed: list[str] = []
    unfinished: list[str] = []
    recent: list[str] = []
    for f in sorted(directory.iterdir()):
        stem = f.name.removesuffix(".parquet")
        digest = "sha256:" + stem
        if f.is_symlink() or not f.is_file() or f.suffix != ".parquet" or not is_digest(digest):
            continue
        if digest in busy:
            unfinished.append(digest)
        elif now() - f.stat().st_mtime < minimum:
            recent.append(digest)
        else:
            if not dry_run:
                f.unlink(missing_ok=True)
            removed.append(digest)
    return PurgeReport(tuple(removed), tuple(unfinished), tuple(recent))


def read_summary(paths: FactoryPaths, job_key: str) -> Summary | None:
    """The job as the ledger records it, read only (no migration, no write lock); None when it is unknown."""
    job = load_job(paths.control_db, job_key)
    if job is None:
        return None
    conn = sqlite3.connect(paths.control_db, timeout=15.0)
    try:
        (n,) = conn.execute(
            "SELECT count(*) FROM batch_chunks WHERE job_key=? AND state='committed'", (job_key,)
        ).fetchone()
    finally:
        conn.close()
    return Summary(
        job_key=job.job_key,
        state=job.state,
        n_input=job.n_rows,
        n_failed=job.failed_rows if job.state in ("completed", "tolerance_exceeded") else None,
        attempt=job.attempt,
        chunks_total=job.n_chunks,
        chunks_committed=int(n),
        output_digest=job.output_digest,
        manifest_digest=job.manifest_digest,
        failed_digest=job.failed_manifest_digest,
        resumed=job.attempt > 1,
    )


def release_job(paths: FactoryPaths, job_key: str, owner: str, code: str) -> bool:
    """End `owner`'s attempt at the job as `failed` (resumable): no Predictor and no candidate needed.
    False when `owner` no longer owns the job (it ended, or someone took it over)."""
    if not JOB_KEY.fullmatch(job_key):
        raise BatchRequestError("not a batch job key (bj-<64 hex>)")
    with BatchStore.open(paths.control_db, token=owner) as store:
        try:
            store.finish(job_key, "failed", error=code[:200])
        except LostOwnership:
            return False
    return True
