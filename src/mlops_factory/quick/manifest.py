"""The run manifest, atomic writes and digest-checked reads (design 18 sections 5.2 and 8).

`manifest.json` may be read by Claude Code (a hook allows `**/manifest.json`), so it holds only a run id,
step states, digests, counts and reason codes: no column name and no value. `request.json` (which does
hold the column names the user typed) and `steps/*.json` live in a directory Claude Code cannot read.

Every file is an envelope `{"digest": "sha256:...", "body": ...}` (request, manifest) or
`{"step": name, "digest": ..., "result": ...}` (a step), written atomically: a temporary file in the same
directory, `fsync`, `rename`, `fsync` of the directory. A reader recomputes the digest; anything that does
not parse or does not match is `run_corrupt`. No pickle, no joblib.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import re
import secrets
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from mlops_factory.canonical import (
    CanonicalError,
    canonical_bytes,
    digest_file,
    digest_json,
    is_digest,
    loads_strict,
)
from mlops_factory.quick.asset import AssetProvenance
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.ids import ARTIFACT_NAMES, QuickPaths, is_run_id
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import STEP_NAMES, STEP_RESULT_TYPES, Part, StepResult
from mlops_factory.quick.text_embed import TextEmbeddingProvenance

try:  # POSIX only; the full flush of the drive cache is a macOS call
    import fcntl
except ImportError:  # pragma: no cover - not a supported platform
    fcntl = None  # type: ignore[assignment]

QUICK_FORMAT = 1
RunState = Literal["running", "succeeded", "failed", "stopped"]
StepStateName = Literal["pending", "done", "failed"]
# the libraries whose major.minor must not change under a stored run (design 18 section 5.2.1)
COMPARED_LIBRARIES: tuple[str, ...] = ("numpy", "pandas", "scikit-learn", "optuna")
RECORDED_LIBRARIES: tuple[str, ...] = (*COMPARED_LIBRARIES, "pyarrow")
_FILE_MODE = 0o600
_DIGEST_PATTERN = r"^sha256:[0-9a-f]{64}$"


# ----------------------------------------------------------------------------- atomic files


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _full_fsync(fd: int) -> None:
    """`os.fsync`, then (macOS) `F_FULLFSYNC`, which also flushes the drive's cache: on macOS `fsync` alone
    only reaches the drive. A filesystem that refuses the call keeps the plain `fsync` that already ran."""
    os.fsync(fd)
    flag = getattr(fcntl, "F_FULLFSYNC", None)
    if fcntl is not None and flag is not None:
        with contextlib.suppress(OSError):
            fcntl.fcntl(fd, flag)


def atomic_write_bytes(path: Path, data: bytes, *, mode: int = _FILE_MODE) -> None:
    """Write `data` to `path` so that a crash leaves either the old file or the new one (never a part).

    temporary file (exclusive, no link followed, mode 0600) in the same directory -> fsync (and
    `F_FULLFSYNC` on macOS) -> rename -> fsync of the directory. The temporary file is removed on failure;
    one that a killed process left behind is removed by `remove_stale_temp_files` on resume.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(tmp, flags, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            _full_fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    _fsync_dir(path.parent)


_TEMP_NAME = re.compile(r"^\..+\.(\d+)\.[0-9a-f]{12}\.tmp$")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


def remove_stale_temp_files(run_dir: Path) -> int:
    """Remove the `.<name>.<pid>.<token>.tmp` files below `run_dir` whose process no longer exists (a write
    that was killed before its rename). A file of a live process (including this one) stays. Links are not
    followed. Returns how many were removed."""
    removed = 0
    for dirpath, _dirs, files in os.walk(run_dir, followlinks=False):
        for name in files:
            m = _TEMP_NAME.fullmatch(name)
            if m is None or _pid_alive(int(m.group(1))):
                continue
            with contextlib.suppress(OSError):
                os.unlink(os.path.join(dirpath, name))
                removed += 1
    return removed


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ----------------------------------------------------------------------------- versions


def library_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in RECORDED_LIBRARIES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "unknown"
    return out


def _major_minor(version: str) -> str:
    return ".".join(version.split(".")[:2])


def changed_libraries(stored: dict[str, str], current: dict[str, str]) -> list[str]:
    """Compared libraries whose major.minor differs (a stricter reading of "major version"), or is unknown."""
    changed = []
    for name in COMPARED_LIBRARIES:
        old, new = stored.get(name, "unknown"), current.get(name, "unknown")
        if old == "unknown" or new == "unknown" or _major_minor(old) != _major_minor(new):
            changed.append(name)
    return changed


# ----------------------------------------------------------------------------- the manifest


class StepState(Part):
    state: StepStateName = "pending"
    result_digest: str | None = Field(default=None, pattern=_DIGEST_PATTERN)
    attempt: int = Field(default=0, ge=0)  # how many times the step was started
    reason: str | None = Field(default=None, pattern=r"^[a-z_]{1,40}$")  # a reason code when it failed


class TestClaim(Part):
    """The declaration that the test split is about to be used (before its X and y are touched).

    `predictions_digest` is set when the test predictions were saved (`steps/final_predictions.npz`); a
    claim without it means the same models may predict again, a claim with it means never evaluate again.
    """

    __test__ = False  # not a pytest class

    model_digests: dict[str, str]
    at: str
    predictions_digest: str | None = Field(default=None, pattern=_DIGEST_PATTERN)

    @field_validator("model_digests")
    @classmethod
    def _digests(cls, value: dict[str, str]) -> dict[str, str]:
        if not value or not all(is_digest(v) for v in value.values()):
            raise ValueError("model digests must be a non-empty mapping of name to sha256 digest")
        return value


class RunManifest(Part):
    quick_format: int = QUICK_FORMAT
    run_id: str
    request_digest: str = Field(pattern=_DIGEST_PATTERN)
    profile: Literal["lite", "standard", "extended"]
    libraries: dict[str, str]
    data_sha256: str | None = Field(
        default=None, pattern=_DIGEST_PATTERN
    )  # of the original bytes; record only
    asset: AssetProvenance | None = None  # D06: where an `--asset` run's data came from (None for `--data`)
    # D07: the encoder and the plugin of a `--text-column` run, and (after intake) what was embedded
    text_embedding: TextEmbeddingProvenance | None = None
    state: RunState = "running"
    steps: dict[str, StepState] = Field(default_factory=lambda: {n: StepState() for n in STEP_NAMES})
    attempt: int = Field(default=1, ge=1)  # 1 for the first execution, +1 for every resume
    test_claim: TestClaim | None = None
    test_evaluations: int = Field(default=0, ge=0, le=1)
    # digests of the files a later step depends on (ids.ARTIFACT_NAMES); verified on every resume
    artifacts: dict[str, str] = Field(default_factory=dict)
    ledger_emitted: tuple[str, ...] = ()
    reason: str | None = Field(default=None, pattern=r"^[a-z_]{1,40}$")
    exit_code: int | None = None
    exception: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,80}$")  # class name only
    created_at: str
    updated_at: str

    @model_validator(mode="after")
    def _consistent(self) -> RunManifest:
        if set(self.steps) != set(STEP_NAMES):
            raise ValueError("steps must be exactly the ten step names")
        if not set(self.artifacts) <= set(ARTIFACT_NAMES) or not all(
            is_digest(v) for v in self.artifacts.values()
        ):
            raise ValueError("artifacts must map known names to sha256 digests")
        if (self.test_claim is not None) != (self.test_evaluations == 1):
            raise ValueError("test_evaluations is 1 exactly when the test split was claimed")
        claim = self.test_claim
        if (
            claim is not None
            and claim.predictions_digest is not None
            and claim.predictions_digest != self.artifacts.get("final_predictions")
        ):
            raise ValueError("the claim's predictions digest must be the final_predictions artifact")
        return self

    @classmethod
    def new(
        cls,
        run_id: str,
        request: QuickRequest,
        *,
        data_sha256: str | None = None,
        asset: AssetProvenance | None = None,
        text_embedding: TextEmbeddingProvenance | None = None,
        libraries: dict[str, str] | None = None,
        now: str | None = None,
    ) -> RunManifest:
        if not is_run_id(run_id):
            raise ValueError("not a quick run id")
        stamp = now or now_utc()
        return cls(
            run_id=run_id,
            request_digest=request.digest(),
            profile=request.profile,
            libraries=libraries if libraries is not None else library_versions(),
            data_sha256=data_sha256,
            asset=asset,
            text_embedding=text_embedding,
            created_at=stamp,
            updated_at=stamp,
        )

    def stored(self) -> dict[str, Any]:
        """The JSON form written to `manifest.json`: `asset` and `text_embedding` are left out for a run that
        has none, so that its file has the keys it had before they existed."""
        doc = self.model_dump(mode="json")
        for key in ("asset", "text_embedding"):
            if doc.get(key) is None:
                doc.pop(key, None)
        return doc

    # pure transitions: each returns a new, validated manifest (an invalid value fails here, not on a read)
    def touch(self, **changes: Any) -> RunManifest:
        return RunManifest.model_validate({**self.model_dump(), "updated_at": now_utc(), **changes})

    def with_step(
        self,
        name: str,
        state: StepStateName,
        *,
        result_digest: str | None = None,
        attempt: int | None = None,
        reason: str | None = None,
    ) -> RunManifest:
        if name not in self.steps:
            raise ValueError("unknown step")
        old = self.steps[name]
        new = StepState(
            state=state,
            result_digest=result_digest if state == "done" else None,
            attempt=old.attempt if attempt is None else attempt,
            reason=reason,
        )
        return self.touch(steps={**self.steps, name: new})

    def with_state(
        self,
        state: RunState,
        *,
        reason: str | None = None,
        exit_code: int | None = None,
        exception: str | None = None,
    ) -> RunManifest:
        return self.touch(state=state, reason=reason, exit_code=exit_code, exception=exception)

    def with_emitted(self, key: str) -> RunManifest:
        if key in self.ledger_emitted:
            return self
        return self.touch(ledger_emitted=(*self.ledger_emitted, key))

    def with_artifact(self, name: str, digest: str) -> RunManifest:
        if self.artifacts.get(name) == digest:
            return self
        return self.touch(artifacts={**self.artifacts, name: digest})

    def done_steps(self) -> list[str]:
        return [n for n in STEP_NAMES if self.steps[n].state == "done"]


# ----------------------------------------------------------------------------- the store


def _corrupt(*, file: str, step: str | None = None, why: str | None = None) -> QuickError:
    return QuickError(Reason.run_corrupt, file=file, step=step, why=why)


def _read_json(path: Path, what: str) -> Any:
    try:
        return loads_strict(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, CanonicalError):
        raise _corrupt(file=what) from None


class RunStore:
    """Reads and writes the files of one run. Every read verifies a digest."""

    def __init__(self, paths: QuickPaths) -> None:
        self.paths = paths

    # request and manifest
    def create(self, request: QuickRequest, manifest: RunManifest) -> None:
        """Write `request.json` and `manifest.json` (atomically) right after the run directory exists."""
        self._write_envelope(self.paths.request_path, request.stored())
        self.write_manifest(manifest)

    def read_request(self) -> QuickRequest:
        body = self._read_envelope(self.paths.request_path, "request")
        try:
            return QuickRequest.from_mapping(body)
        except (QuickError, ValidationError, TypeError):
            raise _corrupt(file="request") from None

    def write_manifest(self, manifest: RunManifest) -> None:
        """Write `manifest` as it is. Only for a manifest that was just built from the file (`create`): code
        that changes a stored run uses `update_manifest`, so that a stale copy never overwrites a change
        (the test claim, a recorded event) made in between."""
        self._write_envelope(self.paths.manifest_path, manifest.stored())

    def update_manifest(self, change: Callable[[RunManifest], RunManifest]) -> RunManifest:
        """Read-modify-write: read the manifest from the file, apply `change`, write the result, return it.

        `change` is pure and returns its argument itself when there is nothing to change (nothing is
        written then). If it raises, nothing is written. The caller holds the training lease, so no other
        process writes the file in between.
        """
        current = self.read_manifest()
        updated = change(current)
        if updated is not current:
            self.write_manifest(updated)
        return updated

    def read_manifest(self) -> RunManifest:
        body = self._read_envelope(self.paths.manifest_path, "manifest")
        try:
            manifest = RunManifest.model_validate(body)
        except ValidationError:
            raise _corrupt(file="manifest") from None
        if manifest.run_id != self.paths.run_id:
            raise _corrupt(file="manifest", why="run_id_mismatch")
        return manifest

    # steps
    def write_step(self, name: str, result: StepResult) -> str:
        """Checkpoint a step result atomically; returns its digest."""
        if name not in STEP_RESULT_TYPES or not isinstance(result, STEP_RESULT_TYPES[name]):
            raise ValueError("the result type does not belong to the step")
        digest = result.digest()
        doc = {"step": name, "digest": digest, "result": result.model_dump(mode="json")}
        atomic_write_bytes(self.paths.step_path(name), canonical_bytes(doc) + b"\n")
        return digest

    def read_step(self, name: str, expected_digest: str | None = None) -> StepResult:
        if name not in STEP_RESULT_TYPES:
            raise ValueError("unknown step")
        doc = _read_json(self.paths.step_path(name), "step")
        try:
            if not isinstance(doc, dict) or doc.get("step") != name:
                raise _corrupt(file="step", step=name)
            result = STEP_RESULT_TYPES[name].model_validate(doc.get("result"))
        except ValidationError:
            raise _corrupt(file="step", step=name) from None
        digest = result.digest()
        if doc.get("digest") != digest or (expected_digest is not None and expected_digest != digest):
            raise _corrupt(file="step", step=name, why="digest_mismatch")
        return result

    # generic envelope
    def _write_envelope(self, path: Path, body: Any) -> None:
        atomic_write_bytes(path, canonical_bytes({"digest": digest_json(body), "body": body}) + b"\n")

    def _read_envelope(self, path: Path, what: str) -> Any:
        doc = _read_json(path, what)
        if not isinstance(doc, dict) or set(doc) != {"digest", "body"}:
            raise _corrupt(file=what)
        try:
            if digest_json(doc["body"]) != doc["digest"]:
                raise _corrupt(file=what, why="digest_mismatch")
        except CanonicalError:
            raise _corrupt(file=what) from None
        return doc["body"]


def _is_temp(name: str) -> bool:
    return _TEMP_NAME.fullmatch(name) is not None


def artifact_digest(paths: QuickPaths, name: str) -> str:
    """The digest of an artifact file as it is now: the file's sha256, or for `models` the digest of the
    sorted `{relative name: file digest}` of the files below `models/` (no link, no temporary file).
    A missing artifact is `run_corrupt`."""
    target = paths.artifact_path(name)
    try:
        if name != "models":
            return digest_file(target)
        if not target.is_dir() or target.is_symlink():
            raise FileNotFoundError
        files: dict[str, str] = {}
        for p in sorted(target.rglob("*")):
            if p.is_symlink():
                raise _corrupt(file=name, why="link")
            if p.is_file() and not _is_temp(p.name):
                files[p.relative_to(target).as_posix()] = digest_file(p)
        return digest_json(files)
    except OSError:
        raise _corrupt(file=name, why="missing") from None


def dump_manifest_text(manifest: RunManifest) -> str:
    """The manifest as the single-line JSON the file holds (for tests and `show`): the stored form, so a
    `--data` run has no `asset` key here either."""
    return json.dumps(manifest.stored(), sort_keys=True)
