<!-- translation-of: docs/user/runbooks/retention.md sha256:578a3138d6051c640a3065e57ae32106e025a993c8c41725b8cc222a111209fc -->
> English translation of [docs/user/runbooks/retention.md](../../../user/runbooks/retention.md). The Japanese original is canonical; if they differ, the original is right.

# Retention periods, deletion, backup restore (Q02, X20)

The periods are the initial values of [10-security](../../design/10-security.md): inference and feedback events **30 days**, regenerable input payloads **7 days**. The original snapshots of public data and the deployment evidence follow the asset ledger and are not deleted here. The values are in `lifecycle/policy.py` (`RetentionPolicy`).

## What is deleted

| Target | Basis of the period | How it is deleted |
|---|---|---|
| Inference records (`ok`/`expired` of `prediction_requests` and `prediction_events`) | Completion time | The rows are deleted. Incomplete ones (`reserved`, `failed`) are not deleted (so that resending can resume) |
| feedback (`feedback_events`, `feedback_inputs`, `feedback_quarantine`) | Recording time of the latest version | Deleted after placing a tombstone in the ledger (0017 allows deletion only of rows with a tombstone. Without one, it is refused as before) |
| `.factory/events/predictions/*.jsonl` (export) | Follows the rows above | Rewritten without the expired events (deleted if empty) |
| Derived Parquet (feedback snapshot) | Contains even one expired prediction | The whole file is deleted (deleting only part of it would make a different artifact). The snapshot row remains as a reference |
| The DVC cache (`.factory/dvc-cache`. DVC is retired and new paths do not use it. Only if it remains), MLflow artifacts | The old bytes of deleted files and rewritten files | Deleted **by searching for the content** (DVC by MD5 name, MLflow by size + SHA-256) |
| The stage outputs and cache records of the Temporal path (`.factory/work/<case>/`, `.stage-cache/`) | — | **Not included in this deletion** (`lifecycle/copies.py` searches only the DVC cache and MLflow artifacts. Not added in M7). Whether derivatives made from expired records remain here has not been checked. To delete them, a human runs `rm -rf .factory/work/<case>` (stage 3 of the [per-case guides](../guides/cases/README.md)). An unaddressed limit |
| backup (`.factory/backups/*.sqlite`) | Contains expired rows | Migrated to the current schema, then the rows are deleted, and VACUUM with `secure_delete` |
| Input payloads (`.factory/work/payloads/**`) | mtime 7 days | The files are deleted. Regenerated files (with different content) are not deleted |

The control ledger itself also enables `secure_delete` when deleting, and checkpoints the WAL (TRUNCATE).

## Running it

```bash
uv run --frozen python -m mlops_factory.lifecycle ttl [--event-days 30] [--payload-days 7]   # 件数だけを表示
uv run --frozen python -m mlops_factory.lifecycle audit                                      # まだ到達できるものを表示（あれば終了1）
```

`ttl` is idempotent; the second run creates nothing. The order of processing: decide the expiry → write the tombstones to the log (fsync) → write to the ledger → delete → record the deleted references in `lifecycle_deletions` → clean up the backups → record the invalidations. Even if it stops part way, the tombstones come first, so a rerun continues where it left off.

## What is recorded

- `lifecycle_tombstones` (ledger) and `.factory/lifecycle/tombstones.jsonl` (a hash-chained log): the kind, identifier, rule and expiry time of each deleted target. **Only identifiers and digests**; no content (because there is an identifier, it can be found after a restore).
- `lifecycle_deletions`: what was done to each derived copy (kind, location, digest before and after, `deleted`/`rewritten`/`scrubbed`/`rows_deleted`).
- `lifecycle_invalidations`: records as **invalidated** the candidates trained on a deleted snapshot, and the completed evaluations of those candidates. The evaluation reports themselves are evidence and are not rewritten. Making permit issuance and deployment read this record is a separate change. (For developers: a requirement of ADR-0062)

## Restoring a backup

1. Stop the workers and the control API (no process may have the ledger open).
2. `uv run --frozen python -m mlops_factory.lifecycle restore <backup.sqlite>`
   - It verifies the chain of the tombstone log first. If it is broken, it exits with 2 **without replacing anything**.
   - It moves the current ledger aside to `.factory/backups/pre-restore-<時刻>.sqlite`, puts the backup in place, migrates it, puts all the tombstones of the log back into the ledger and applies them (reruns the deletions).
   - It audits for remains; if there are any, it lists them and exits with 1. If there are none, it exits with 0. The result is kept in `lifecycle_restores`.
3. Rows created after the restored backup (those within their period) are lost. This is by the definition of a restore.

The tombstone log is not a target of the restore (the log is not returned to an old state). Do not edit or delete the log by hand.

## Limits

- Deleting a file does not overwrite the storage blocks (APFS, SSD). Copies outside `.factory/`, such as Time Machine, are not reached.
- Idempotency records also disappear after the same period, so resending the same key after the period means a new inference. The binding of `feedback_inputs` without a label is not a target of expiry deletion.
- The file names of exports keep the original sequence range even after rewriting (with less content).
- For trained models and evaluations built from deleted predictions and labels, the fact that they cannot be reproduced is only recorded as an invalidation; the models are not deleted.
