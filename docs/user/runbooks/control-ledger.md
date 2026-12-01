# Runbook：制御台帳の停止・再開・backup・復旧

対象：`.factory/control.sqlite`（W01–W04）。すべてloopback上の単一Macの手順であり、HAではない。

## 緊急停止（kill switch）

```bash
uv run --frozen factory stop --reason "<理由>"      # flagを立て、所有jobを停止
uv run --frozen factory resume --reason "<理由>"   # 原因を確認してから人が解除（操作者tokenで認証。監査に残る）
```

`stop`は台帳のpid・プロセス開始時刻・job tokenが一致するプロセスだけにSIGTERM→猶予→SIGKILLを送る。一致しないものは`lost`にして**停止しない**（Mac再起動後のpid再利用や他案件のプロセスを守るため）。停止中は新しい予算予約を拒否する。

## crash・再起動の後

```bash
uv run --frozen factory reconcile
```

| 照合結果 | 意味 | 人の対応 |
|---|---|---|
| `queued (never started)` / `requeued` | 起動前に止まった。1論理jobとして再投入 | 不要 |
| `adopted` | 起動済みだが記録前に親が落ちた。tokenで照合し監視を引き継いだ | 不要 |
| `succeeded (verified result)` | 監視外で完了。manifestのdigestを検証して採用 | 不要 |
| `lost` | 実行したが結末が不明（成果物不完全・pid不一致）。部分成果物は`.factory/quarantine/`へ | 原因を調べ、必要なら**新しいattempt**として投入。盲目的に再実行しない |
| `settled` | 完了後の予算精算を補った（二重精算なし） | 不要 |

## backupと復元

```bash
uv run --frozen factory db backup        # SQLite backup APIで一貫したcopy、監査chainも検査
uv run --frozen factory db verify        # 監査chainの検査のみ
```

復元：(1) `factory stop`、(2) MLflow・serving等を停止、(3) `control.sqlite`と`-wal`・`-shm`を退避して backupをcopy、(4) `factory db verify`、(5) `factory reconcile`。backup以後に起きた事実（完了したjob等）は台帳から消えるため、reconcileが成果物とプロセスから照合し、照合できないものは`lost`として残る。stage cache・MLflowはbackupではない（docs/design/03-stack.md）。

## 監査chainが壊れている

`db verify`が失敗した場合、同一OSユーザーによるDB直接編集（triggerの削除を含む）が疑われる。nativeでは防げず、検出だけができる。直前のbackupとの差分を調べ、影響する候補・評価・配備の証拠を失効扱いにする。
