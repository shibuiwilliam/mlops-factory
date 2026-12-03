"""Immutable data snapshots from mature cohorts, and their lineage to the next run (F01).

`build_snapshot(ledger, case, as_of, policy)` takes the labelled members of the case's mature
cohorts as of `as_of` (`cohorts.CohortView.labelled`; `as_of` may not be after the ledger's clock)
whose input is bound to a train/dev source row (`FeedbackLedger.bind_input`, checked against the
keyed input digest) and whose label chain was complete within the input retention (no version arrived
after it), and writes:

- `.factory/data/feedback/<case>/<hex>.parquet`: one row per labelled prediction (source split,
  source split manifest and row id, the current label, its feedback id/version/source and times),
  sorted, written once and made read-only; `<hex>` is the SHA-256 of the file bytes;
- a `DataManifest` (`factory.manifest.data/v1`, kind `labels_original`, or `labels_review` when a
  review/human label is used) in the lineage store, whose `parents` are the source split manifest(s)
  and the `FeedbackEvent` of every label used, and whose notes state the split origin and where the
  coverage policy came from (a recorded human decision, or the caller's value: `approved` or not).
  The events (every version of each used thread) and the labelled `PredictionEvent`s are put into
  the lineage store too, so the graph reads feedback -> snapshot (`derived_from`) and
  feedback -> prediction -> candidate -> raw data.

The same ledger state, `as_of` and policy give the same bytes and the same digest; a later `as_of`
with new labels gives a new snapshot and never changes an old one. The labels come from the ledger
only: a prediction's output is never written as a label, and a prediction without an observed label
is absent (never a negative).

`next_trial_inputs` makes the snapshot the next trial's data input (`TrialInputs.data_manifest`,
followed by `lineage.graph.feedback_to_next_runs`). It refuses a snapshot whose rows overlap the
selection (dev) rows of the trial's own split (replay snapshots of dev rows exercise the mechanism;
they are not training data for a trial on the same split) and a snapshot built with a coverage
policy that is not the case's recorded human decision, unless the caller marks the run simulated.
Consuming the rows in a case pipeline is the experiment loop's part (L01), not this module's.

Limits: only predictions whose input is bound to a source row can enter a snapshot. Online
predictions keep only keyed input digests (S02/S07), not inputs, so labels of non-replay traffic
reach quality metrics but not training until inputs are retained (not implemented).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json, format_utc, loads_strict
from mlops_factory.contracts.contracts import TimeSemantics
from mlops_factory.contracts.manifests import (
    DataManifest,
    Exclusion,
    FileEntry,
    PredictionEvent,
    SourceRef,
    TransformRef,
    TrialInputs,
)
from mlops_factory.lineage.docs import DocStore, LineageError, ManifestIndex, verify_data_manifest, write_once
from mlops_factory.paths import FactoryPaths

from .cohorts import CohortView, cohorts
from .ledger import AsOfInFuture, FeedbackLedger, StoredVersion
from .rules import CoveragePolicy, LabelRule

SNAPSHOT_VERSION = "feedback-snapshot/1.1.0"
TRANSFORM = "feedback-snapshot"
SNAPSHOT_DIR = ("data", "feedback")
SELECTION_SPLITS = ("dev",)  # rows a trial on the same split uses to select and compare models


class SnapshotError(RuntimeError):
    """No snapshot can be built (no rule, nothing mature and bound, a future `as_of`), a snapshot
    does not verify, or it may not be the next trial's input."""


@dataclass(frozen=True)
class Snapshot:
    digest: str  # the DataManifest's content digest (what the next trial names)
    manifest: DataManifest
    file: Path
    rows: int
    created: bool  # False: the same snapshot existed already
    view: CohortView

    @property
    def approved(self) -> bool:
        """Built with the case's recorded human coverage decision."""
        return self.view.approved

    def as_dict(self) -> dict[str, Any]:
        """Digests and counts only (no labels)."""
        return {
            "snapshot": self.digest,
            "asset_id": self.manifest.asset_id,
            "kind": self.manifest.kind,
            "file": self.manifest.files[0].path,
            "file_digest": self.manifest.files[0].digest,
            "rows": self.rows,
            "split_counts": dict(self.manifest.split_counts or {}),
            "created": self.created,
            "as_of": self.view.as_of.isoformat(),
            "mature_cohorts": len(self.view.mature()),
            "exclusions": {e.reason: e.count for e in self.manifest.exclusions},
            "parents": len(self.manifest.parents),
            "approved": self.approved,
            "policy_provenance": dict(self.view.policy_provenance),
        }


def code_digest() -> str:
    """Digest of this package's source files (the transform's code)."""
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(here.glob("*.py")):
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return "sha256:" + h.hexdigest()


def _label_type(rule: LabelRule) -> Any:
    import pyarrow as pa

    if rule.kind == "basket":
        return pa.list_(pa.string())
    if rule.kind == "text_class":
        return pa.string()
    return pa.int64()


def _table(rule: LabelRule, rows: list[dict[str, Any]]) -> Any:
    import pyarrow as pa

    ts = pa.timestamp("us", tz="UTC")
    schema = pa.schema(
        [
            ("row_id", pa.string()),
            ("split", pa.string()),
            ("split_manifest", pa.string()),
            ("label", _label_type(rule)),
            ("prediction_id", pa.string()),
            ("feedback_id", pa.string()),
            ("feedback_version", pa.int64()),
            ("label_source", pa.string()),
            ("observed_at", ts),
            ("recorded_at", ts),
            ("prediction_at", ts),
            ("cohort_start", ts),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def _parquet(rule: LabelRule, rows: list[dict[str, Any]]) -> bytes:
    """The snapshot file's bytes; SnapshotError when a label cannot be written in the case's type."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        table = _table(rule, rows)
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, compression="snappy")
    except (pa.ArrowException, OverflowError, TypeError, ValueError) as exc:
        raise SnapshotError(
            f"the labels cannot be written as a {rule.case} snapshot ({type(exc).__name__})"
        ) from None
    return bytes(sink.getvalue().to_pybytes())


def _store_events(
    store: DocStore, ledger: FeedbackLedger, heads: list[StoredVersion], as_of: datetime
) -> list[str]:
    """Put every version of the used threads and the labelled prediction events into the lineage
    store; return the digests of the head versions (the snapshot's feedback parents)."""
    parents = []
    for head in heads:
        for v in ledger.thread(head.prediction_id, as_of=as_of).versions:
            store.put(v.event())
        parents.append(head.event_digest)
        with ledger._lock:
            row = ledger.conn.execute(
                "SELECT event_json FROM prediction_events WHERE prediction_id=?", (head.prediction_id,)
            ).fetchone()
        if row is not None:
            store.put(PredictionEvent.model_validate_json(row["event_json"]))
    return parents


def build_snapshot(
    ledger: FeedbackLedger,
    case: str,
    as_of: datetime,
    policy: CoveragePolicy,
    *,
    splits: Collection[str] = ("train", "dev"),
) -> Snapshot:
    """A content-addressed snapshot of the case's mature, labelled, bound predictions as of `as_of`
    whose source rows are in `splits` (the others are counted as `split_<name>` exclusions)."""
    paths = ledger.paths
    try:
        view = cohorts(ledger, case, as_of, policy)
    except AsOfInFuture as exc:
        raise SnapshotError(str(exc)) from None
    as_of = view.as_of
    if view.rule is None:
        raise SnapshotError(f"no label rule: {view.rule_problem}")
    rule = view.rule
    bindings = ledger.bindings(case)
    excluded: Counter[str] = Counter()
    for c in view.cohorts:
        if c.status != "mature":
            excluded[f"cohort_{c.status}"] += c.predictions
            continue
        for m in c.members:
            if m.status != "labelled":
                excluded[f"label_{m.status}"] += 1
    rows: list[dict[str, Any]] = []
    heads: list[StoredVersion] = []
    split_manifests: set[str] = set()
    for c in view.mature():
        for m in c.members:
            if m.status != "labelled" or m.head is None:
                continue
            b = bindings.get(m.prediction.prediction_id)
            if b is None:
                excluded["no_input_binding"] += 1
                continue
            head = m.head
            if b["split"] not in splits:
                excluded[f"split_{b['split']}"] += 1
                continue
            if m.input_expired:  # a version of the chain arrived after the input retention
                excluded["input_expired"] += 1
                continue
            heads.append(head)
            split_manifests.add(b["split_manifest"])
            rows.append(
                {
                    "row_id": b["row_id"],
                    "split": b["split"],
                    "split_manifest": b["split_manifest"],
                    "label": rule.decode(head.label),
                    "prediction_id": m.prediction.prediction_id,
                    "feedback_id": head.feedback_id,
                    "feedback_version": head.version,
                    "label_source": head.source,
                    "observed_at": head.observed_at,
                    "recorded_at": head.recorded_at,
                    "prediction_at": m.prediction.event_at,
                    "cohort_start": c.start,
                }
            )
    if not rows:
        raise SnapshotError(
            f"no labelled prediction with a bound train/dev input in a mature {case} cohort"
            f" as of {as_of.isoformat()}"
        )
    rows.sort(key=lambda r: (r["split"], r["row_id"], r["prediction_id"]))
    data = _parquet(rule, rows)
    file_digest = digest_bytes(data)
    rel = "/".join((*SNAPSHOT_DIR, case, file_digest.removeprefix("sha256:") + ".parquet"))
    target = paths.factory / rel
    write_once(target, data)
    store = DocStore.for_paths(paths)
    index = ManifestIndex.load(paths, store)
    for d in sorted(split_manifests):
        man = index.get(d)
        if man is None:
            raise SnapshotError(
                f"the source split manifest {d} is not known (data/manifests or lineage store)"
            )
        store.put(man)
    feedback_parents = _store_events(store, ledger, heads, as_of)
    sources = {h.source for h in heads}
    replayed = sum(1 for h in heads if h.channel == "replay")
    split_counts = dict(Counter(r["split"] for r in rows))
    provenance = view.policy_provenance
    params = {
        "case": case,
        "as_of": format_utc(as_of),
        "rule": rule.describe(),
        "min_coverage": policy.min_coverage,
        "min_labels": policy.min_labels,
        "policy_approved": bool(provenance.get("approved")),
        "splits": sorted(set(splits)),
        "cohorts": [[format_utc(c.start), c.release_id, c.candidate] for c in view.mature()],
    }
    origin = ", ".join(f"{n} {s}" for s, n in sorted(split_counts.items()))
    notes = [
        f"labels of mature cohorts only as of {format_utc(as_of)}; unarrived, unobserved and incomplete "
        "labels are absent, never negative",
        "labels come from the feedback ledger (FeedbackEvent), never from model outputs",
        f"rows reference split rows by id ({origin}) of the split manifest(s) in parents; inputs are not "
        "copied; dev rows are selection rows of that split: not training data for a trial on it",
        f"coverage policy min_coverage {policy.min_coverage}, min_labels {policy.min_labels}: "
        + (
            "the case's recorded human decision (approved)"
            if provenance.get("approved")
            else "given by the caller, not a recorded human decision (unapproved)"
        ),
    ]
    if replayed:
        notes.append(
            f"simulated: {replayed} of {len(heads)} labels were disclosed by a replay, not real feedback"
        )
    manifest = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=f"{case}-feedback-{file_digest.removeprefix('sha256:')[:16]}",
        kind="labels_original" if sources <= {"original", "synthetic_truth"} else "labels_review",
        case=case,  # ty: ignore[invalid-argument-type]  # validated (CaseId)
        source=SourceRef(
            url=f"feedback://{case}/ledger",
            license="project-internal (labels recorded by the feedback ledger)",
            publisher="mlops-factory",
            generator=SNAPSHOT_VERSION,
        ),
        files=[FileEntry(path=rel, digest=file_digest, bytes=len(data))],
        row_id="row_id",
        row_count=len(rows),
        split_counts=split_counts,
        time_semantics=TimeSemantics(
            event_at="prediction_at",
            available_at_rule="a label recorded by as_of in a mature cohort (watermark and coverage)",
            source_timezone="UTC",
        ),
        transforms=[
            TransformRef(
                name=TRANSFORM,
                version=SNAPSHOT_VERSION,
                code_digest=code_digest(),
                params_digest=digest_json(params),
            )
        ],
        exclusions=[Exclusion(reason=k, count=v) for k, v in sorted(excluded.items()) if v],
        parents=sorted(split_manifests) + sorted(set(feedback_parents)),
        created_at=as_of,
        notes=notes,
    )
    digest = store.put(manifest)
    created = False
    with ledger._tx() as conn:
        if conn.execute("SELECT 1 FROM feedback_snapshots WHERE snapshot=?", (digest,)).fetchone() is None:
            conn.execute(
                "INSERT INTO feedback_snapshots(snapshot, case_id, as_of, file_path, file_digest, n_rows,"
                " approved, policy_json, cohorts_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    digest,
                    case,
                    format_utc(as_of),
                    rel,
                    file_digest,
                    len(rows),
                    int(bool(provenance.get("approved"))),
                    canonical_bytes(provenance).decode(),
                    canonical_bytes([c.as_dict() for c in view.cohorts]).decode(),
                    format_utc(datetime.now(UTC)),
                ),
            )
            created = True
    return Snapshot(digest, manifest, target, len(rows), created, view)


def _record(paths: FactoryPaths, digest: str) -> dict[str, Any] | None:
    from mlops_factory.control.db import connect

    conn = connect(paths.control_db)
    try:
        row = conn.execute(
            "SELECT file_digest, approved, policy_json FROM feedback_snapshots WHERE snapshot=?", (digest,)
        ).fetchone()
    finally:
        conn.close()
    return None if row is None else dict(row)


def load_snapshot(paths: FactoryPaths, digest: str) -> DataManifest:
    """A feedback snapshot's manifest, re-verified (its file re-hashed). SnapshotError otherwise:
    only a snapshot made by `build_snapshot` (a feedback-snapshot transform, recorded in the ledger)
    is a training input."""
    try:
        man = DocStore.for_paths(paths).get(digest, DataManifest)
    except LineageError as exc:
        raise SnapshotError(str(exc)) from None
    if not any(t.name == TRANSFORM for t in man.transforms) or man.kind not in (
        "labels_original",
        "labels_review",
    ):
        raise SnapshotError(f"{digest} is not a feedback snapshot")
    check = verify_data_manifest(paths, man)
    if not check.ok:
        raise SnapshotError("; ".join(check.problems))
    rec = _record(paths, digest)
    if rec is None or rec["file_digest"] != man.files[0].digest:
        raise SnapshotError(f"{digest} was not built from mature cohorts by this ledger")
    return man


def snapshot_approved(paths: FactoryPaths, digest: str) -> bool:
    """The snapshot was built with the case's recorded human coverage decision."""
    rec = _record(paths, digest)
    return rec is not None and bool(rec["approved"])


def read_snapshot(paths: FactoryPaths, digest: str) -> Any:
    """The verified rows of a snapshot (a pyarrow Table). Callers must not print its labels."""
    import pyarrow.parquet as pq

    man = load_snapshot(paths, digest)
    return pq.read_table(paths.factory / man.files[0].path)


def _selection_row_ids(paths: FactoryPaths, split_manifest: str) -> set[str]:
    """Row ids of the selection (dev) files of a split manifest (empty if it cannot be resolved)."""
    import numpy as np
    import pyarrow.parquet as pq

    man = ManifestIndex.load(paths).get(split_manifest)
    out: set[str] = set()
    if man is None:
        return out
    for f in man.files:
        name = f.path.rsplit("/", 1)[-1]
        if f.path.startswith("operator/") or name.split(".")[0] not in SELECTION_SPLITS:
            continue
        p = paths.factory / f.path
        if name.endswith(".parquet") and p.is_file():
            table = pq.read_table(p)
            if "row_id" in table.column_names:
                out.update(str(r) for r in table.column("row_id").to_pylist())
        elif name.endswith(".npz") and p.is_file():
            with np.load(p, allow_pickle=False) as z:
                if "row_ids" in z.files:
                    out.update(str(r) for r in z["row_ids"])
    return out


def next_trial_inputs(
    paths: FactoryPaths, base: TrialInputs, snapshot: str, *, simulated: bool = False
) -> TrialInputs:
    """The next trial's inputs: the same contracts, source and split as `base`, with the verified
    snapshot as its data manifest (lineage: snapshot -> trial `uses_data`). SnapshotError when the
    snapshot's rows overlap the selection (dev) rows of `base`'s split, or when it was built with a
    coverage policy that is not a recorded human decision and the run is not marked `simulated`."""
    import pyarrow.parquet as pq

    man = load_snapshot(paths, snapshot)
    table = pq.read_table(paths.factory / man.files[0].path, columns=["row_id", "split", "split_manifest"])
    rows = list(
        zip(
            table.column("row_id").to_pylist(),
            table.column("split").to_pylist(),
            table.column("split_manifest").to_pylist(),
            strict=True,
        )
    )
    same_split = sum(1 for _, s, m in rows if s in SELECTION_SPLITS and m == base.split_manifest)
    selection = _selection_row_ids(paths, base.split_manifest)
    shared = sum(1 for r, _, _ in rows if str(r) in selection)
    if same_split or shared:
        raise SnapshotError(
            f"{max(same_split, shared)} snapshot rows are selection (dev) rows of the trial's split: "
            "training on them would leak into model selection (use a snapshot of other rows)"
        )
    if not simulated and not snapshot_approved(paths, snapshot):
        raise SnapshotError(
            "the snapshot was built with a coverage policy that is not the case's recorded human "
            "decision; record the decision, or mark the run as simulated"
        )
    return TrialInputs(
        contract_digests=dict(base.contract_digests),
        source_digest=base.source_digest,
        data_manifest=snapshot,
        split_manifest=base.split_manifest,
    )


def snapshot_rows_digest(paths: FactoryPaths, digest: str) -> str:
    """Digest of the snapshot's (split, row id) pairs (comparisons without printing rows)."""
    table = read_snapshot(paths, digest)
    pairs = sorted(zip(table.column("split").to_pylist(), table.column("row_id").to_pylist(), strict=True))
    return digest_json([list(p) for p in pairs])


def snapshot_policy(paths: FactoryPaths, digest: str) -> dict[str, Any] | None:
    """The coverage policy and its provenance a snapshot was built with."""
    rec = _record(paths, digest)
    return None if rec is None else dict(loads_strict(rec["policy_json"]))


__all__ = [
    "SNAPSHOT_VERSION",
    "Snapshot",
    "SnapshotError",
    "build_snapshot",
    "load_snapshot",
    "next_trial_inputs",
    "read_snapshot",
    "snapshot_approved",
    "snapshot_policy",
]
