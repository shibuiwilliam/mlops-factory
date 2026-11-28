# 保持期限・削除・backup復元（Q02、X20）

期限は[10-security](../../design/10-security.md)の初期値：推論・feedbackのevent **30日**、再生成できる入力payload **7日**。公開データの原snapshotと配備証拠は資産台帳に従い、ここでは削除しない。値は`lifecycle/policy.py`（`RetentionPolicy`）。

## 何を消すか

| 対象 | 期限の基準 | 消し方 |
|---|---|---|
| 推論の記録（`prediction_requests`の`ok`/`expired`と`prediction_events`） | 完了時刻 | 行を削除。未完了（`reserved`・`failed`）は消さない（再送が再開できる） |
| feedback（`feedback_events`・`feedback_inputs`・`feedback_quarantine`） | 最新versionの記録時刻 | tombstoneを台帳に置いた上で削除する（0017が、tombstoneのある行だけ削除を許す。無ければ従来どおり拒否） |
| `.factory/events/predictions/*.jsonl`（export） | 上の行に従う | 期限切れのeventを除いて書き直す（空なら削除） |
| 派生Parquet（feedback snapshot） | 期限切れの予測を1つでも含む | file全体を削除（一部だけ消すと別のartifactになる）。snapshot行は参照として残す |
| DVC の cache（`.factory/dvc-cache`。DVC は退役し、新しい経路は使わない。残っている場合だけ対象）、MLflow artifact | 削除したfile・書き直したfileの旧bytes | **内容で探して**削除（DVCはMD5名、MLflowはsize＋SHA-256） |
| Temporal 経路の stage の出力と cache の記録（`.factory/work/<case>/`、`.stage-cache/`） | — | **この削除の対象に入っていない**（`lifecycle/copies.py`は DVC cache と MLflow artifact だけを探す。M7 では追加していない）。期限切れの記録から作った派生物がここに残る可能性は、検査していない。消すときは人が `rm -rf .factory/work/<case>` する（[ケース別の手順書](../guides/cases/README.md)の段階 3）。未対応の限界 |
| backup（`.factory/backups/*.sqlite`） | 期限切れの行を含む | 現行schemaへmigrateしてから行を削除し、`secure_delete`でVACUUM |
| 入力payload（`.factory/work/payloads/**`） | mtime 7日 | file削除。regenerateしたfile（内容が違う）は消さない |

制御台帳自体も、削除時に`secure_delete`を有効にし、WALをcheckpoint(TRUNCATE)する。

## 実行

```bash
uv run --frozen python -m mlops_factory.lifecycle ttl [--event-days 30] [--payload-days 7]   # 件数だけを表示
uv run --frozen python -m mlops_factory.lifecycle audit                                      # まだ到達できるものを表示（あれば終了1）
```

`ttl`は冪等で、二度目は何も作らない。処理の順序：期限の判定 → tombstoneをlogへ書く（fsync） → 台帳へ書く → 削除 → 削除した参照を`lifecycle_deletions`へ記録 → backupの掃除 → 失効の記録。途中で止まっても、tombstoneが先にあるため再実行で続きを行う。

## 記録するもの

- `lifecycle_tombstones`（台帳）と`.factory/lifecycle/tombstones.jsonl`（hash連鎖のlog）：削除した対象の種類・識別子・規則・期限時刻。**識別子とdigestだけ**で、内容は持たない（識別子があるから復元後に見つけられる）。
- `lifecycle_deletions`：各派生copyに何をしたか（種類・場所・前後のdigest・`deleted`/`rewritten`/`scrubbed`/`rows_deleted`）。
- `lifecycle_invalidations`：削除したsnapshotで学習した候補と、その候補の完了した評価を**失効**として記録する。評価報告そのものは証拠であり書き換えない。permitの発行・配備がこの記録を読むようにするのは別の変更。（開発者向け：ADR-0062の要求）

## backupの復元

1. workerとcontrol APIを止める（台帳を開いているprocessが無いこと）。
2. `uv run --frozen python -m mlops_factory.lifecycle restore <backup.sqlite>`
   - tombstone logの連鎖を先に検証する。壊れていれば**何も置き換えずに**終了2。
   - 現行の台帳を`.factory/backups/pre-restore-<時刻>.sqlite`へ退避し、backupを置き、migrateし、logの全tombstoneを台帳へ入れ直して適用する（削除を再実行）。
   - 残存を監査し、あれば一覧して終了1。無ければ終了0。結果は`lifecycle_restores`へ残る。
3. 復元したbackupより後に作られた行（期限内のもの）は失われる。これは復元の定義どおり。

tombstone logは復元の対象外である（logを古い状態へ戻さない）。logを手で編集・削除しない。

## 限界

- file削除は記憶域のblockを上書きしない（APFS・SSD）。Time Machineなど`.factory/`外のcopyには到達しない。
- idempotency記録も同じ期間で消えるため、期間後の同じkeyの再送は再推論になる。labelの無い`feedback_inputs`の束縛は期限削除の対象にしていない。
- exportのfile名は書き直し後も元のsequence範囲を持つ（中身が少ない）。
- 削除した予測・labelで作られた学習済みモデルや評価は、再現できないことを失効として記録するだけで、モデルは削除しない。
