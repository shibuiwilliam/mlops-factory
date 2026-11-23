"""Keeping replaced releases for the recovery window (S05).

A release that a switch replaced stays restorable for the deployment contract's
`keep_previous_release_hours` after it was replaced: its candidate bundle must not be deleted, and
its worker stays up as the route's *retained* release until a later deploy needs its port (then it
is drained and stopped; a rollback inside the window starts it again from the kept bundle).
Independently of the window, a bundle referenced by an unfinished prediction reservation (S02:
`reserved` or `failed`, which a resend resumes on exactly that release) is never deletable
(`serving.records.ensure_not_referenced`).

`retention(paths, case)` lists every recorded release with why it is kept; `ensure_deletable`
raises unless a bundle may go. Nothing here deletes anything: a future GC/TTL job must call
`ensure_deletable` first.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime import releases
from mlops_factory.runtime.router import RouteError, read_route

from .checks import deployment_contract


class RetentionRefused(RuntimeError):
    def __init__(self, message: str, reasons: tuple[str, ...]) -> None:
        super().__init__(message)
        self.reasons = reasons


@dataclass(frozen=True)
class BundleRetention:
    release_id: str
    candidate: str
    bundle: str
    current: bool
    replaced_at: datetime | None
    keep_until: datetime | None
    unfinished_reservations: int
    retained_worker: bool
    reasons: tuple[str, ...]

    @property
    def deletable(self) -> bool:
        return not self.reasons

    def as_dict(self) -> dict[str, Any]:
        d = {**self.__dict__, "reasons": list(self.reasons), "deletable": self.deletable}
        for k in ("replaced_at", "keep_until"):
            d[k] = None if d[k] is None else d[k].isoformat()
        return d


def retention(paths: FactoryPaths, case: str, *, now: datetime | None = None) -> list[BundleRetention]:
    from mlops_factory.lineage.freeze import bundle_object_digest, load_candidate
    from mlops_factory.serving.records import inflight_references

    t = now or datetime.now(UTC)
    window = timedelta(hours=float(deployment_contract(paths, case).keep_previous_release_hours))
    hist = releases.history(paths, case)
    try:
        route = read_route(paths, case)
    except RouteError:
        route = None
    retained = {r.release_id for r in route.retained} if route is not None else set()
    pins = inflight_references(paths)
    out: list[BundleRetention] = []
    seen: set[str] = set()
    for i in range(len(hist) - 1, -1, -1):
        rec = hist[i]
        if rec.release_id in seen:
            continue
        seen.add(rec.release_id)
        current = i == len(hist) - 1
        replaced_at = None if current else hist[i + 1].recorded_at
        keep_until = None if replaced_at is None else replaced_at + window
        bundle = bundle_object_digest(load_candidate(paths, rec.candidate))
        refs = sum(
            p.reservations for p in pins if rec.candidate in (p.candidate, p.bundle) or p.bundle == bundle
        )
        reasons: list[str] = []
        if current:
            reasons.append("it is the current release")
        elif keep_until is not None and t < keep_until:
            reasons.append(
                f"recovery window: replaced at {replaced_at:%Y-%m-%dT%H:%M:%SZ}, "
                f"kept until {keep_until:%Y-%m-%dT%H:%M:%SZ}"
            )
        if refs:
            reasons.append(f"{refs} unfinished prediction reservation(s) may resume on it")
        if rec.release_id in retained:
            reasons.append("its worker is retained by the route")
        out.append(
            BundleRetention(
                release_id=rec.release_id,
                candidate=rec.candidate,
                bundle=bundle,
                current=current,
                replaced_at=replaced_at,
                keep_until=keep_until,
                unfinished_reservations=refs,
                retained_worker=rec.release_id in retained,
                reasons=tuple(reasons),
            )
        )
    return out


def ensure_deletable(paths: FactoryPaths, case: str, candidate: str, *, now: datetime | None = None) -> None:
    """Raise RetentionRefused (or serving's BundleInUse) unless the candidate's bundle may be deleted."""
    from mlops_factory.lineage.freeze import bundle_object_digest, load_candidate
    from mlops_factory.serving.records import ensure_not_referenced

    for r in retention(paths, case, now=now):
        if r.candidate == candidate and r.reasons:
            raise RetentionRefused(
                f"the bundle of {r.release_id} is kept: " + "; ".join(r.reasons), r.reasons
            )
    ensure_not_referenced(paths, candidate)
    ensure_not_referenced(paths, bundle_object_digest(load_candidate(paths, candidate)))
