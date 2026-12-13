"""The operations behind `factory discover init|profile`: files, intake and audit events (ADR-0088).

The ledger gets audit events only (entity `discovery`, kinds `initialized`, `profiled`, `proposed` and
`decided`): no job row, no budget reservation. An event's detail holds digests, counts and fixed field
names; the same sanitiser as quick's keeps a string outside a safe alphabet out of it.

Order of a write: the document is staged in a private temporary file with a unique name, the audit event is
recorded, and only then is the file renamed into place (`os.replace`, atomic). So a file never exists
without its event. The opposite can happen: a crash between the event and the rename leaves an event whose
file is missing, or (for a second profile) whose digest is not the digest of the `profile.json` on disk. The
digest in the event says which document it was, so such an orphan is detectable, not silent. A failed or
interrupted write BEFORE the event removes what it created; after the event is committed nothing is removed
(the event is a fact). Two profiles of one discovery that run at the same time each stage their own file and
rename atomically: the last rename wins and both events stay.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import secrets
import shutil
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.canonical import CanonicalError, digest_json, format_utc
from mlops_factory.discovery import options as options_mod
from mlops_factory.discovery import profile as profile_mod
from mlops_factory.discovery.errors import DiscoveryError, Reason, class_name
from mlops_factory.discovery.goal import GoalDocument, build_goal, load_goal
from mlops_factory.discovery.ids import DiscoveryPaths, is_discovery_id, new_discovery_id
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick.errors import QuickError

ENTITY = "discovery"
ACTOR = "discover"
PROFILE_MIN_ROWS = 2  # a small table is profiled coarsely (`profile.DETAIL_MIN_ROWS`), never in detail
_FILE_MODE = 0o600
_NAME_MAX_CHARS = 1000  # quick's request refuses a longer column name as its target


def audit(paths: FactoryPaths, discovery_id: str, kind: str, **detail: object) -> int:
    """Append `discovery/<id>/<kind>` to the control ledger (own transaction). Returns the event number."""
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.quick.guard import audit_detail

    try:
        with Ledger(paths.control_db) as led:
            return led.record(ENTITY, discovery_id, kind, ACTOR, **audit_detail(detail))
    except (sqlite3.Error, OSError):
        raise DiscoveryError(Reason.ledger_unavailable) from None


def _stage(directory: Path, name: str, text: str) -> Path:
    """Write `text` to a private temporary file next to its final place (exclusive create, no link followed,
    fsync) and return its path. `_publish` renames it."""
    tmp = directory / f".{name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(tmp, flags, _FILE_MODE)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return tmp


def _publish(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)
    with contextlib.suppress(OSError):
        fd = os.open(final.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _discard(tmp: Path | None) -> None:
    if tmp is not None:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def init_goal(
    paths: FactoryPaths,
    given: Mapping[str, Any],
    *,
    now: datetime | None = None,
    discovery_id: str | None = None,
) -> GoalDocument:
    """Create `.factory/discovery/<id>/goal.json` from the fields the user gave (all others unknown) and
    record the `initialized` event. The goal is validated before anything is created."""
    new_id = discovery_id or new_discovery_id()
    doc = build_goal(new_id, given, now=now or datetime.now(UTC))
    where = DiscoveryPaths(paths, new_id)
    try:
        where.create()
    except (OSError, NotADirectoryError):
        raise DiscoveryError(Reason.invalid_argument, why="cannot_create") from None
    tmp: Path | None = None
    committed = False
    try:
        tmp = _stage(where.directory, "goal.json", doc.to_json())
        audit(
            paths,
            new_id,
            "initialized",
            goal_digest=doc.digest,
            confirmed=doc.fields.confirmed_names(),
            unknown=doc.fields.unknown_names(),
            confirmed_count=len(doc.fields.confirmed_names()),
            unknown_count=len(doc.fields.unknown_names()),
        )
        committed = True
        _publish(tmp, where.goal_path)
        tmp = None
    except BaseException:
        _discard(tmp)
        if not committed:  # nothing was recorded: take back what this call created
            shutil.rmtree(where.directory, ignore_errors=True)
        raise
    return doc


def open_discovery(paths: FactoryPaths, discovery_id: str) -> tuple[DiscoveryPaths, GoalDocument]:
    """The locations and the validated goal of an existing discovery (a link in place of `.factory`,
    `.factory/discovery` or the directory is refused)."""
    if not is_discovery_id(discovery_id):
        raise DiscoveryError(Reason.discovery_not_found, why="bad_id")
    where = DiscoveryPaths(paths, discovery_id)
    if not where.exists():
        raise DiscoveryError(Reason.discovery_not_found)
    return where, load_goal(where.goal_path, discovery_id)


def _stand_in_target(header: list[str]) -> str:
    """quick's intake wants a request with a `target` that is a column of the file; the first column whose
    name its request model accepts stands in for it, only so that every column is read (nothing treats it as a
    target). A file none of whose column names is acceptable is refused with its own reason."""
    for name in header:
        if 1 <= len(name) <= _NAME_MAX_CHARS:
            return name
    raise DiscoveryError("unreadable_file", 1, why="column_name_length")


def run_profile(
    paths: FactoryPaths,
    discovery_id: str,
    data: str | Path,
    *,
    profile: str = "lite",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Profile `data` (no target) into `.factory/discovery/<id>/profile.json` and record the event.

    The table is read through quick's intake, so the same refusals apply (a link, a file under `.factory`, the
    size, row and column limits, the memory estimate, the encoding). A second profile of the same discovery
    replaces the first one. Returns the document that was written.
    """
    from mlops_factory.quick import intake
    from mlops_factory.quick.limits import limits_for
    from mlops_factory.quick.request import QuickRequest

    where, goal = open_discovery(paths, discovery_id)
    try:
        limits = dataclasses.replace(limits_for(profile), min_rows=PROFILE_MIN_ROWS)
        real = intake.check_data_path(data, paths)
        header = intake.read_header(real)
        intake.check_unique_columns(header)
        request = QuickRequest(data=str(real), target=_stand_in_target(header))
        frame, intake_result = intake.load_frame(real, request, limits, paths)
        facts = profile_mod.profile_frame(frame)
    except QuickError as err:
        raise DiscoveryError(err.reason.value, err.exit_code, **err.detail) from None
    except DiscoveryError:
        raise
    except Exception as exc:  # noqa: BLE001 - a library's text can quote a cell; only the class name leaves
        raise DiscoveryError(Reason.internal_error, exception=class_name(exc)) from None
    body: dict[str, Any] = {
        "schema_version": profile_mod.SCHEMA_VERSION,
        "untrusted_data": True,
        "note": profile_mod.UNTRUSTED_NOTE,
        "discovery_id": discovery_id,
        "created_at": format_utc(now or datetime.now(UTC)),
        "goal_digest": goal.digest,
        "data_sha256": intake_result.data_sha256,
        "input_format": intake_result.input_format,
        "file_bytes": intake_result.file_bytes,
        "caution": profile_mod.CAUTION,
        **facts,
    }
    try:
        doc: dict[str, Any] = {**body, "digest": digest_json(body)}
    except CanonicalError:
        raise DiscoveryError(Reason.internal_error, exception="CanonicalError") from None
    tmp: Path | None = None
    try:
        tmp = _stage(
            where.directory,
            "profile.json",
            json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
        )
        audit(
            paths,
            discovery_id,
            "profiled",
            profile_digest=doc["digest"],
            goal_digest=goal.digest,
            data_sha256=doc["data_sha256"],
            n_rows=doc["n_rows"],
            n_rows_bucket=doc["n_rows_bucket"],
            n_columns=doc["n_columns"],
            warnings=profile_mod.warning_counts(doc["warnings"]),
        )
        _publish(tmp, where.profile_path)  # after the event: a file never exists without its event
        tmp = None
    finally:
        _discard(tmp)
    return doc


def propose_options(
    paths: FactoryPaths,
    discovery_id: str,
    file: str | Path,
    *,
    now: datetime | None = None,
) -> options_mod.OptionsDocument:
    """Validate the options file `file` and store it as `.factory/discovery/<id>/options.json` (A09).

    The goal must load and the profile must exist and belong to the goal: the options are written against both
    and record their digests. A second proposal replaces the first one (the decision of the first, if any,
    no longer matches: it is stale). Nothing is written when the file is refused."""
    where, goal = open_discovery(paths, discovery_id)
    profile = profile_mod.load_profile(where.profile_path, discovery_id)
    if profile.get("goal_digest") != goal.digest:
        raise DiscoveryError(Reason.digest_changed, which="profile_goal")
    candidates = options_mod.validate_input(options_mod.read_input_file(str(file), paths.factory))
    doc = options_mod.build_options(
        discovery_id, candidates, goal_digest=goal.digest, profile_digest=str(profile["digest"]), now=now
    )
    replaced = where.options_path.exists()
    tmp: Path | None = None
    try:
        tmp = _stage(where.directory, "options.json", doc.to_json())
        audit(
            paths,
            discovery_id,
            "proposed",
            options_digest=doc.digest,
            goal_digest=goal.digest,
            profile_digest=doc.profile_digest,
            option_count=len(doc.options),
            kinds=[o.kind for o in doc.options],
            replaced=replaced,
        )
        _publish(tmp, where.options_path)  # after the event: a file never exists without its event
        tmp = None
    finally:
        _discard(tmp)
    return doc
