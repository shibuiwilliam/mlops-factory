<!-- translation-of: docs/user/runbooks/control-ledger.md sha256:a59daf6cce9c409761bdde6266180d4e211d062cb2b80f8be14854aef95e4182 -->
> English translation of [docs/user/runbooks/control-ledger.md](../../../user/runbooks/control-ledger.md). The Japanese original is canonical; if they differ, the original is right.

# Runbook: stopping, resuming, backing up and recovering the control ledger

Scope: `.factory/control.sqlite` (W01–W04). All of these are procedures for a single Mac on loopback; this is not HA.

## Emergency stop (kill switch)

```bash
uv run --frozen factory stop --reason "<理由>"      # flagを立て、所有jobを停止
uv run --frozen factory resume --reason "<理由>"   # 原因を確認してから人が解除（操作者tokenで認証。監査に残る）
```

`stop` sends SIGTERM → grace period → SIGKILL only to processes whose pid, process start time and job token match the ledger. Those that do not match are marked `lost` and are **not stopped** (to protect against pid reuse after a Mac restart and against processes of other projects). While stopped, new budget reservations are refused.

## After a crash or restart

```bash
uv run --frozen factory reconcile
```

| Reconciliation result | Meaning | Human action |
|---|---|---|
| `queued (never started)` / `requeued` | Stopped before starting. Resubmitted as one logical job | None |
| `adopted` | Already started, but the parent died before recording it. Matched by token and monitoring was taken over | None |
| `succeeded (verified result)` | Completed outside monitoring. Adopted after verifying the digest of the manifest | None |
| `lost` | Ran, but the outcome is unknown (incomplete artifacts, pid mismatch). Partial artifacts go to `.factory/quarantine/` | Investigate the cause and, if needed, submit it as a **new attempt**. Do not rerun blindly |
| `settled` | Filled in the budget settlement after completion (no double settlement) | None |

## Backup and restore

```bash
uv run --frozen factory db backup        # SQLite backup APIで一貫したcopy、監査chainも検査
uv run --frozen factory db verify        # 監査chainの検査のみ
```

Restore: (1) `factory stop`, (2) stop MLflow, serving and so on, (3) move `control.sqlite` and its `-wal` and `-shm` aside and copy the backup in, (4) `factory db verify`, (5) `factory reconcile`. Facts that occurred after the backup (completed jobs and so on) disappear from the ledger, so reconcile matches them against the artifacts and processes, and whatever cannot be matched remains as `lost`. The stage cache and MLflow are not backups (docs/design/03-stack.md).

## The audit chain is broken

If `db verify` fails, direct editing of the DB by the same OS user (including deleting triggers) is suspected. native cannot prevent this; it can only detect it. Examine the difference from the last backup, and treat the evidence of the affected candidates, evaluations and deployments as invalidated.
