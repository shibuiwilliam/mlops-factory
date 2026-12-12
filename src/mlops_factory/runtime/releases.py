"""Release records: which release serves each case now (S04).

A release record (`factory.runtime.release/v1`) names the case, the release id, the frozen candidate,
the route generation, the permit it was admitted under and the release it replaced. Records are
append-only events in the control ledger (`events`: entity `release`, entity id = the case, kind
`release_recorded`), so they are hash-chained with the rest of the audit (`factory db verify`) and
persist across stop and restart. The current release of a case is its newest record.

A record is written with a compare-and-swap on the release the writer expected to be current, in one
IMMEDIATE transaction: two writers cannot both replace the same release.

Every record names the permit it was admitted under (`permit_id` and `permit_digest` are required):
`record_release` refuses (`ReleaseRefused`) a permit that is unknown, has another digest, is for
another candidate or case, or was revoked, in the same transaction as the write. S05 builds on this:
a release without a human permit cannot be recorded.

Who writes: S04's supervisor records the first release of a case only after the worker serving the
candidate was ready and G03's `check_permit` allowed the permit again immediately before the write
(a permit revoked or expired during warm-up is not recorded). A restart serves the recorded release
again; it is not a new release and needs no new permit, but it is refused when the permit was revoked
since, the candidate no longer verifies or the kill switch is set. S05's release controller records
later releases (new route generations) the same way and adds single-use permits.

Who reads: `current_release(paths, case)` / `provider(paths)` is the `current_release` source for
`check_permit` and `PermitDesk` (G03); the review page shows it as the rollback target.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from mlops_factory.canonical import is_digest, loads_strict
from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonNegInt,
    RecordCaseId,
    UtcDateTime,
)
from mlops_factory.control.db import write_tx
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths

if TYPE_CHECKING:  # the permit store pulls in lineage and evaluation code: import it when writing
    from mlops_factory.approval.permits import PermitStore

SCHEMA = "factory.runtime.release/v1"
ENTITY = "release"
KIND = "release_recorded"


class ReleaseConflict(RuntimeError):
    """The current release is not the one the writer expected (a concurrent release)."""


class ReleaseRefused(ValueError):
    """The permit named by the record does not admit this release."""


class ReleaseRecord(FactoryModel):
    schema_version: Literal["factory.runtime.release/v1"] = "factory.runtime.release/v1"
    case: RecordCaseId
    release_id: Identifier
    candidate: Digest
    route_generation: NonNegInt = 0
    permit_id: Identifier
    permit_digest: Digest
    evaluation_report: Digest | None = None
    previous_release: Identifier | None = None
    recorded_by: Identifier
    recorded_at: UtcDateTime


def release_id_for(candidate: str) -> str:
    """The single-slot release id of a candidate (`serving.records.ReleaseRef.single`)."""
    if not is_digest(candidate):
        raise ValueError(f"candidate {candidate!r} is not a digest")
    return "rel-" + candidate.removeprefix("sha256:")


def _rows(led: Ledger, case: str, *, newest_only: bool) -> list[ReleaseRecord]:
    q = "SELECT detail_json FROM events WHERE entity=? AND entity_id=? AND kind=? ORDER BY seq"
    if newest_only:
        q += " DESC LIMIT 1"
    rows = led.conn.execute(q, (ENTITY, case, KIND)).fetchall()
    return [ReleaseRecord.model_validate(loads_strict(r["detail_json"])) for r in rows]


def current_record(paths: FactoryPaths, case: str) -> ReleaseRecord | None:
    with Ledger(paths.control_db) as led:
        found = _rows(led, case, newest_only=True)
    return found[0] if found else None


def current_release(paths: FactoryPaths, case: str) -> str | None:
    """The release id that serves `case` now; None before its first release."""
    rec = current_record(paths, case)
    return None if rec is None else rec.release_id


def provider(paths: FactoryPaths) -> Callable[[str], str | None]:
    """`approval.permits.CurrentRelease` backed by the release records."""

    def current(case: str) -> str | None:
        return current_release(paths, case)

    return current


def history(paths: FactoryPaths, case: str) -> list[ReleaseRecord]:
    with Ledger(paths.control_db) as led:
        return _rows(led, case, newest_only=False)


def record_release(
    paths: FactoryPaths,
    *,
    case: str,
    candidate: str,
    expected_current: str | None,
    recorded_by: str,
    permit_id: str,
    permit_digest: str,
    route_generation: int = 0,
    evaluation_report: str | None = None,
    release_id: str | None = None,
    at: datetime | None = None,
) -> ReleaseRecord:
    """Append a release record if the current release is still `expected_current` (else
    `ReleaseConflict`) and the permit admits it (else `ReleaseRefused`); nothing is written otherwise."""
    from mlops_factory.approval.permits import PermitStore

    with Ledger(paths.control_db) as led:
        record = ReleaseRecord(
            case=case,  # ty: ignore[invalid-argument-type]
            release_id=release_id or release_id_for(candidate),
            candidate=candidate,
            route_generation=route_generation,
            permit_id=permit_id,
            permit_digest=permit_digest,
            evaluation_report=evaluation_report,
            previous_release=expected_current,
            recorded_by=recorded_by,
            recorded_at=at or led.clock(),
        )
        with write_tx(led.conn):
            problems = _permit_problems(PermitStore(paths, led.conn), record)
            if problems:
                raise ReleaseRefused("; ".join(problems))
            found = _rows(led, case, newest_only=True)
            current = found[0].release_id if found else None
            if current != expected_current:
                raise ReleaseConflict(
                    f"the current release of {case} is {current or 'none'}, not "
                    f"{expected_current or 'none'}: another release was recorded"
                )
            led._append_event(
                ENTITY,
                case,
                KIND,
                recorded_by,
                from_state=current,
                to_state=record.release_id,
                detail=record.model_dump(mode="json"),
            )
    return record


def _permit_problems(store: PermitStore, record: ReleaseRecord) -> list[str]:
    found = store.get(record.permit_id)
    if found is None:
        return [f"permit {record.permit_id} is unknown"]
    problems = []
    if found.digest != record.permit_digest:
        problems.append(f"permit {record.permit_id} has another digest")
    if found.permit.candidate != record.candidate or found.permit.target.case != record.case:
        problems.append(f"permit {record.permit_id} is for another candidate or case")
    if store.is_revoked(record.permit_id):
        problems.append(f"permit {record.permit_id} was revoked")
    return problems
