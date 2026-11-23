# ADR-0009: 制御台帳、executor、予算、照合と再起動回復

- 状態：採用（2026-11-14、W01–W04）
- 実装：`src/mlops_factory/control/{db,ledger,executor,budget,dispatch,crash,operations}.py`、`control/migrations/000{1,2,3}_*.sql`
- 運用手順：[docs/user/runbooks/control-ledger.md](../../user/runbooks/control-ledger.md)

## 決定

### 台帳（W01）
- `.factory/control.sqlite`：WAL、`synchronous=FULL`、`busy_timeout`、書込みは常に`BEGIN IMMEDIATE`の短いtransaction。migrationは番号付きSQLで、適用済みのchecksumが変わったら拒否する。
- 状態変更は(state, version)のcompare-and-swapで、同じtransactionで監査eventを追加する。版の不一致を合法性より先に判定するので、競争の敗者は必ず`StaleVersion`を受け取る。
- job状態（`planned→reserved→running→succeeded/failed/cancelled/lost`）と改善要求の状態（`Contracted…Stopped`、docs/dev/plan/state-machines.md）は別のtableと遷移表で管理する。`lost`は照合で証拠が得られた時だけ`succeeded`/`failed`へ解決する。
- 操作ごとの冪等key：同じpayloadなら同じjob、違えば`IdempotencyConflict`（HTTP 409相当）。trial specも同様に不変。
- 終端状態は最終。取消後の遅着成功は`LateResultRejected`とし、拒否の事実はrollbackされない別transactionで監査に残す。
- eventはtriggerでappend-only、さらにhash chainで連結する。triggerを削除する同一ユーザーの編集は防げないが`verify_chain()`で検出できる（WORMではない）。

### executor（W02）
- 閉じたoperation registryから`python -I -m <module>`のargvを作る。shell文字列・未登録operation・option様のpositionalを拒否する。
- 環境はallowlist（PATH/LANG/TMPDIR/TZ、profileのthread上限、job token、job専用HOME、`HF_HUB_OFFLINE=1`）。クラウド資格情報・SSH agent・API key・利用者のHOMEは渡さない。
- 子は独立したsession/process group。監視はpollingで、wall time、process tree RSS合計、log量、出力容量、heartbeat（hang検出）、取消要求、kill switch。違反時はgroupへSIGTERM→猶予→SIGKILL、残った子孫も個別にkill。
- 終了の分類：exit 0（resultを宣言するopはmanifestのdigest検証が必要）→succeeded、exit 86→`device_error`（MPS失敗をCPUの同一試行として続けない。CPUでの再実行は新しいattemptで、自動では作らない）、外部SIGKILL→`compute_resource`（OOM相当）、取消・kill switch中のsignal→cancelled、その他→`implementation_bug`。成功以外の部分成果物は`.factory/quarantine/`へ移す。
- 所有の判定は「pidのプロセス開始時刻」と「cmdline内のjob token」の両方が一致すること。一致しないプロセスには一切signalを送らず`lost`にする。
- 自分の子は`Popen.wait`だけでreapする（**実装時の不具合**：psutilの`wait_procs`がreapすると`Popen.returncode`がkill後でも0に化けた。回帰検査`test_wall_timeout`）。
- 停止側（`factory stop`）は取消要求を先に台帳へ書いてからsignalを送り、生きている監督プロセスが先に終端を記録した場合はそれを受け入れる（**実装時の不具合**：監督が「外部SIGKILL＝OOM相当」と先に記録し、停止側の遷移が拒否された）。

### 予算（W03）
- 予約は複数scope（`request:*`、`profile:*`、`session:*`等）と次元（trials、wall_seconds、cpu_seconds、evaluations、fixes、llm_usd_estimated）を1つのIMMEDIATE transactionで判定する。scopeまたは次元の上限が未定義なら拒否（情報不足で許可しない）。
- 冪等key（`job:<job_id>`）で同じ予約を返す。精算は1回だけ（応答喪失で二重精算しない）。spawn失敗は保留を解放する。
- 精算時に有料次元の費用が不明（CLIが費用を返さない等）なら、そのscopeの新しい有料予約を拒否する。wall/CPU時間の予約は止めない。CPU時間・wall time・推定LLM費用は別の次元として扱う。
- 上限は`contracts/policy/budgets.yaml`（保護された変更）。開発loopは1taskあたり15分・3修正・推定2 USD、session 10 USD（検証用の仮値）。
- kill switchは`flags.stop`。立っている間は新規予約を拒否し、executorは所有jobを止める。解除は`factory resume`（監査付き）。

### outbox・照合（W04）
- 投入は「job作成→予約→`planned→reserved`とoutboxの同一transaction」の3段で、各段は冪等。spawnの前にjob tokenを永続化し、子は最初に`started`を書く。
- 照合の規則（dispatch.pyのdocstringと同じ）：起動前→そのまま1回だけ投入、tokenに一致するプロセスあり→採用（pidと開始時刻を記録し、pollingで監視を引き継ぐ）、起動済みでプロセスなし→`lost`、manifestのdigestが合う→`succeeded`、合わない→`lost`と隔離、終端で未精算→精算。**学習を盲目的に再実行しない。**
- dispatcherは1つだけ：leaseに保持者のpidと開始時刻を記録し、保持者が生きていれば2つ目を拒否する。保持者が死んでいればleaseを引き継ぐ。
- crash pointは`FACTORY_CRASH_AT`（`after_reserve`、`after_token`、`after_spawn`、`after_finish`）と子側の`FACTORY_CRASH_AT_CHILD=after_result`で、`os._exit`による電源断相当の終了を注入する。
- backupはSQLite backup APIによる一貫したcopy（`factory db backup`）。復元は停止→置換→chain検査→照合。

## 保証の範囲

単一ホスト上のat-least-onceの通知を、冪等keyと照合で1つの論理結果へ収束させる。分散システムのexactly-onceではない。memory上限はpollingで、poll間の一瞬の超過やOSのOOM killは防げず、検出と分類だけができる。

## 検証

`tests/integration/test_ledger.py`（12）、`tests/integration/test_executor.py`（14）、`tests/integration/test_budget.py`（10）、`tests/scenarios/test_recovery.py`（9：X01・X02・X03・X17ほか）。

## 追記（2026-11-15）：並行migrationの回帰 W01-R1

`migrate()`は適用済みversionを`BEGIN IMMEDIATE`の前に読んでいたため、新しい台帳を2つのprocessが同時に開くと、遅い方が0001を再適用して`table jobs already exists`で失敗した（S02の実装役がBlue/Green相当の同時起動で発見）。書込みlockを取った後に適用済みかを再確認し、他processが適用済みならrollbackして次へ進む（checksumが違えば従来どおり`MigrationError`）。回帰検査：`tests/integration/test_ledger.py::test_concurrent_migrations_of_a_fresh_ledger_succeed`（8 processを同時に起動。旧実装では3試行で24中21が失敗、修正後は全成功）。
