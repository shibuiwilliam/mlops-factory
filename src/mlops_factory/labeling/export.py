"""The review label dataset (F02): one row per resolved item of a case, content-addressed.

`.factory/data/review/<case>/<sha256 hex>.parquet`, written once (a temporary file, fsync, hard link
to the digest name) and read-only. Rows are sorted by item id, so the same queue state gives the same
bytes and digest. Columns: identifiers, the input's *position* (split, row id, split manifest) and
keyed digest, the selection (kinds, the audit inclusion probability), the AI prediction (output digest
and the model's own label) apart from the human judgement (the prediction's current label from F01,
its source, feedback id, version and event digest), the reviewers, double review, and the state.

No input is ever written. The label is data of the export file (as in F01's snapshots); the export's
record (`review_exports`, once per digest) and its audit entries (one per export, repeats
included) hold the digest, the path and counts only. Exports stop while the kill switch is on.
"""

from __future__ import annotations

import os
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from mlops_factory.canonical import canonical_bytes, digest_bytes, format_utc

from . import audit, signals
from .models import Channel
from .store import ReviewStore

RESOLVED = ("labelled", "confirmed")
COLUMNS = (
    ("item_id", pa.string()),
    ("case", pa.string()),
    ("prediction_id", pa.string()),
    ("candidate", pa.string()),
    ("prediction_at", pa.string()),
    ("split", pa.string()),
    ("row_id", pa.string()),
    ("split_manifest", pa.string()),
    ("input_digest", pa.string()),
    ("kinds", pa.string()),
    ("audit_probability", pa.float64()),
    ("ai_output_digest", pa.string()),
    ("ai_label_json", pa.string()),
    ("label_json", pa.string()),
    ("label_source", pa.string()),
    ("feedback_id", pa.string()),
    ("feedback_version", pa.int64()),
    ("feedback_event_digest", pa.string()),
    ("ai_agrees", pa.bool_()),
    ("reviewers", pa.string()),
    ("double_reviewed", pa.bool_()),
    ("adjudicated_by", pa.string()),
    ("state", pa.string()),
    ("decided_at", pa.string()),
)


def export_labels(
    store: ReviewStore, case: str, *, actor_id: str, actor_role: str, channel: Channel
) -> dict[str, Any]:
    """Write the case's label dataset; identifiers, digest, path and counts are returned."""
    rows: list[dict[str, Any]] = []
    states: dict[str, int] = {}
    for item in store.items(case):
        states[item.state] = states.get(item.state, 0) + 1
        if item.state not in RESOLVED:
            continue
        thread = store.ledger.thread(item.prediction_id)
        head = thread.head if thread.status == "labelled" else None
        if head is None:
            continue
        pred = store.ledger.prediction(item.prediction_id)
        mine = (
            signals.model_label(case, pred.output) if pred is not None and pred.output is not None else None
        )
        audit_sel = item.selection("random_audit")
        reviewers = sorted(
            {d.reviewer_id for d in item.decisions if d.action in ("label", "second_review", "correct")}
        )
        rows.append(
            {
                "item_id": item.item_id,
                "case": case,
                "prediction_id": item.prediction_id,
                "candidate": item.candidate,
                "prediction_at": item.prediction_at,
                "split": item.position.split,
                "row_id": item.position.row_id,
                "split_manifest": item.position.split_manifest,
                "input_digest": item.position.input_digest,
                "kinds": ",".join(sorted(item.kinds)),
                "audit_probability": audit_sel.probability if audit_sel is not None else None,
                "ai_output_digest": item.ai_output_digest,
                "ai_label_json": None if mine is None else canonical_bytes(mine).decode(),
                "label_json": canonical_bytes(head.label).decode(),
                "label_source": head.source,
                "feedback_id": head.feedback_id,
                "feedback_version": head.version,
                "feedback_event_digest": head.event_digest,
                "ai_agrees": None if mine is None else bool(mine == head.label),
                "reviewers": ",".join(reviewers),
                "double_reviewed": any(d.action == "second_review" for d in item.decisions),
                "adjudicated_by": next(
                    (d.reviewer_id for d in reversed(item.decisions) if d.reason_code == "adjudication"), None
                ),
                "state": item.state,
                "decided_at": item.decisions[-1].decided_at,
            }
        )
    rows.sort(key=lambda r: r["item_id"])
    schema = pa.schema(list(COLUMNS))
    table = pa.Table.from_pylist(rows, schema=schema)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    data = sink.getvalue().to_pybytes()
    digest = digest_bytes(data)
    folder = store.paths.data / "review" / case
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"{digest.removeprefix('sha256:')}.parquet"
    if not final.exists():
        tmp = folder / f".{final.name}.{os.getpid()}.tmp"
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, final)
        except FileExistsError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
        os.chmod(final, 0o444)
    rel = final.relative_to(store.paths.root).as_posix()
    summary = {"rows": len(rows), "items_by_state": dict(sorted(states.items()))}
    now = store.now()
    with store.tx() as conn:
        existing = conn.execute("SELECT 1 FROM review_exports WHERE export_digest=?", (digest,)).fetchone()
        # every export is audited (a repeat of the same bytes by anyone as well); the row is written once
        entry = audit.append(
            conn,
            "export",
            outcome="recorded",
            at=now,
            actor_id=actor_id,
            actor_role=actor_role,
            case=case,
            subject=digest,
            detail={"path": rel, "channel": channel, "repeat": existing is not None, **summary},
        )
        if existing is None:
            conn.execute(
                "INSERT INTO review_exports(export_digest, case_id, path, n_rows, summary_json, created_by,"
                " created_role, created_at, audit_hash) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    digest,
                    case,
                    rel,
                    len(rows),
                    canonical_bytes(summary).decode(),
                    actor_id,
                    actor_role,
                    format_utc(now),
                    entry.hash,
                ),
            )
    return {"case": case, "digest": digest, "path": rel, "created": existing is None, **summary}
