# ADR-0029: ローカルruntime（supervisor・runtime manifest・router・release記録・排他）

- 状態：採用（2026-11-15、S04。同日のレビュー指摘1〜7と軽微1件を反映）
- 実装：`src/mlops_factory/runtime/{supervisor,manifest,router,releases,exclusive,review}.py`
- 検査：`tests/integration/test_runtime.py`（S04-S1〜S7と、レビュー指摘ごとの回帰検査8件）
- 共有interface：`src/mlops_factory/interfaces/batch.py`（`resolve_runner`・`BatchRequest`・`BatchResult`。変更していない）。S03とpipelinedで並行開発したため、S04のテストはbatchをこのinterface経由でだけ呼ぶ。runnerが解決できなければS04-S4は明示的なメッセージで失敗する（偽のrunnerは置かない）
- 前提：R01のMLflow server（ADR-0015）、S01 worker（ADR-0023）、S02推論記録（ADR-0025）、G03配備許可と`check_permit`（ADR-0027）、W03 kill switch・W04 lease（ADR-0009）

## 背景

設計（docs/design/02-mac-runtime.md、07-serving.md、11-commands.md）は、MLflow `:5001`、router `:8000`、Blue `:8101`、Green `:8102`、運用・レビュー `:8200`をloopbackに限り、衝突時は他プロセスを止めずに失敗すること、`make demo`が承認待ちでreview URLと再開方法を出して`waiting_human`へ遷移し、それを成功した配備として扱わないこと、`make stop`がこのFactoryの所有プロセスだけを止めて状態を残すこと、学習と負荷測定を排他にすることを求める。G03の`check_permit`は現行release（`current_release`）を引数に取るが、その出所はS04まで存在しなかった（`no_release_recorded`）。

## 決定

### supervisor（`runtime/supervisor.py`）

- `python -m mlops_factory.runtime.supervisor start|stop|restart|status`。supervisorは前景で動き、自分が起動したものを所有する。CLIの`factory demo`は`start`を同じprocess内で実行する。
- 起動前に次を拒否し、何も起動しない：同じprojectの二重起動（`.factory/runtime/supervisor.lock`をtimeout 0で取得。flockなのでsupervisorの異常終了で自動的に外れる）、このprojectの前回のrunの所有プロセスの残存（`make stop`を案内）、**他projectからcopyされたmanifestで、その元projectのプロセスがまだ動いているもの**（何にも触れず、元projectで止めるか、このcopyのmanifestを消すよう案内する。`make stop`は案内しない）、kill switch（`factory stop`で設定、`factory resume`で解除）、同じ値のport、使用中のport（connectとbindで検査し、相手には触れない）。
- 依存順に起動し、前段がreadyになってから次を起動する：MLflow（R01の`start_server`。`--no-mlflow`で省略）→ control/review（`runtime/review.py`、`/livez`）→ worker（`serving.worker`、`/readyz`の候補が一致）→ router（`runtime/router.py`、`/readyz`のrelease・世代が一致）。readyの判定ではそのportをlistenしているのが当該プロセス（とその子）であることも確かめる（psutil）。
- 各子プロセスは新しいsessionで起動し（停止はprocess group単位）、環境はallowlist（PATH、LANG、LC_ALL、TMPDIR、TZ）、profileのthread上限、telemetry無効、私的HOME（`.factory/runtime/home`）、`FACTORY_PROJECT_ROOT`、run毎のownership token（`FACTORY_RUNTIME_TOKEN`）だけにする。`python -I`で起動し、project rootのファイルがimportを横取りできない。
- 子は起動直後（ready待ちの前）にmanifestへ記録する。ready待ちの途中でsupervisorが落ちても、`stop`がそのプロセスを見つけて止められる。spawn直前にもportを再検査し、事前検査の後に取られたportと、子がport使用中で終了した場合（worker・routerのexit 75）、別のプロセスが応答した場合はbusy（73）として失敗する（軽微指摘）。
- URLはstdoutに1行のJSONとして、その状態で必要なserviceがすべてreadyになった後にだけ出す（進捗はstderr）。`running`ではmlflow・review・worker・router・predictのURL、`waiting_human`ではreview（とmlflow）のURL。manifestの`announced_at`は全`ready_at`以後である。
- 監視：子の終了、MLflowの所有の喪失、kill switchを監視する。kill switchが立てば自分で停止する。SIGINT・SIGTERM・SIGHUPで停止する。起動中に届いたsignalは待ちを即座に打ち切る（`_Interrupt`）。
- 停止順はrouter → worker → review → MLflow（このrunがspawnした場合だけ）。各process groupへSIGTERM、grace（既定15秒。workerのgraceful shutdownより長い）、SIGKILL。その後、このrunのtokenを環境に持ち、かつこのprojectのものであるプロセスを全て止める（記録前に起動した子の取りこぼし対策）。
- 制御DB（推論記録、予算、release記録、監査）、成果物、MLflowのstoreには触れない。
- exit code：0 runningの後に停止、1 serviceの失敗、3 project境界、64 usage、73 busy（二重起動・使用中port・前回の残存・copyされたmanifest）、75 `waiting_human`のまま停止（配備ではない）、77 kill switch、130 起動中の中断。

### 何を配るか（配備の判定）

- caseに記録済みの現行releaseがあれば、それを再び配る（再起動。新しいreleaseではなく、新しいpermitも要らない）。ただし次のどれかなら配らず、理由を付けて`waiting_human`にする（何も記録しない）：そのpermitが**取り消された**、permitが見つからない、候補束が`verify_candidate`に通らない、kill switchが立っている（指摘3）。
- 記録済みreleaseのpermitの**期限切れは拒否理由にしない**。permitの期限は「この候補を配備してよい期間」であり、その期間内に照合を通って配備されたreleaseを、後で再起動するたびに期限で止めると、停電・再起動のたびに稼働中のmodelを失う。取消は人が積極的に許可を撤回した判断なので、再起動を止める。復旧（rollback）や別releaseへの切替はS05の責任である。
- 記録済みreleaseが無ければ、現行release無しに対してG03の`check_permit`を通る最新のpermitを選ぶ。workerがreadyになった後、release記録の**直前に同じ段階でもう一度`check_permit`を呼ぶ**。warm-upの間に取り消された・期限が切れた・kill switchが立ったpermitは記録も公表もせず、起動したworkerを止めて`waiting_human`（理由付き）に戻る（指摘3）。
- 停止要求（signal、kill switch）は、選択の後でworkerをspawnする前と、release記録の前に確かめる。待機中のpermit照合の最中に届いたSIGTERMは、照合が終わった時点で配備を中止させる。そのrunは待機中の停止（75）か起動中の中断（130）で終わり、`deployed: true`を出さない（指摘4）。

### runtime manifest（`runtime/manifest.py`）

- `.factory/runtime/manifest.json`（`factory.runtime.manifest/v1`）。一時file・fsync・`os.replace`で原子的に書き、`manifest.lock`で直列化する。run id、case、profile、状態（`starting`/`waiting_human`/`running`/`stopping`/`stopped`/`failed`）、port、supervisorのpidと開始時刻、配るreleaseまたは待機理由とreview URL、停止理由とexit codeを持つ。子ごとにrole、pid、process開始時刻、port、URL、log、tokenの環境変数名とtoken、起動・ready・停止時刻、終了の種別（`stopped`/`gone`/`not_owned`/`foreign`/`left_running`）を持つ。
- 所有の判定（`ownership(entry, root)`）：pidが生きている、process開始時刻が記録と一致（0.05秒）、環境のtokenが記録と一致、**そしてそのプロセスがこのprojectのもの**（runtimeの子は環境の`FACTORY_PROJECT_ROOT`、MLflow serverは私的HOME `.factory/mlflow/home`をresolveして、呼び出し側の`paths.root`と比べる）。project以外が全部一致するものは`foreign`：project（`.factory`込み）がcopyされ、manifestが元projectのプロセスを指している。`foreign`・`not_owned`には合図しない。token sweepも同じ条件で行う（指摘1）。
- tokenは認証情報ではなく所有の目印である（同一ユーザーの他プロセスは環境を読める）。pidの再利用、他projectのruntimeの子、copyされたmanifestが指すプロセスには、token・開始時刻・projectのどれかが合わないので決して合図しない。
- supervisorの判定（`supervisor_alive`）：supervisorはlockを取った後、lockを保持したまま`supervisor.json`（pid、開始時刻、run token、run id）を書き、終了時にlockを放す前に消す。manifestのsupervisor欄がこの記録と一致し、そのpidが同じ開始時刻で生きていて、**このprojectの`supervisor.lock`を開いている**（psutilの`open_files`）ときだけ生きているとする。偽造された欄、copyされた記録、他projectのsupervisorは一致しないので、`stop`はSIGTERMもSIGKILLも送らない（指摘5）。lockの取得probeは使わない。
- 停止（`terminate`）は、leaderが所有と確認できる間だけprocess groupへ送る。leaderが消えた後はtokenを持つこのprojectのgroupの成員へ個別に送る。
- 前回のmanifestは次の起動時に`history/`へ写す（最新20件）。`status`はtokenを除いた表示に、各記録の所有状態を添える。

### MLflow serverの借用と停止（指摘2）

- このprojectのfactory MLflow server（`server.json`のpid・開始時刻・tokenが一致し、私的HOMEがこのproject）が同じportで既に動いていれば借用する（`managed: false`）。healthが一度失敗しても借用のままで、readyまで待つ（待ちきれなければ失敗するが、serverには触れない）。copyされた`server.json`が他projectのserverを指していれば借用せず、portが使用中なら拒否する。
- `managed`は健康probeではなく証拠で決める：`start_server`の前後で`server.json`の記録（pid・開始時刻）が変わり、かつそのserverがこのsupervisor processの直接の子であるときだけ、このrunがspawnしたとする。他のshellの`factory mlflow start`が競争に勝った場合も借用になる。
- 停止時は、`server.json`のserverがこのprocessの直接の子である場合だけ`stop_server`を呼ぶ。起動の失敗・中断でも、このrunがspawnしていないserverは止めない（`left_running`）。`server.json`に記録される前の中断は、このprocessの直接の子でcommand lineに自projectのbackend URIを持つものとして回収する。

### release記録（`runtime/releases.py`）

- release記録（`factory.runtime.release/v1`）：case、release id（単一slotでは`rel-<候補hex>`、`serving.records.ReleaseRef.single`と同じ）、候補digest、route世代、**permit idとpermit digest（必須）**、評価報告、置き換えたrelease、記録者、時刻。
- 新しいtableは作らず、制御台帳の`events`（entity `release`、entity id＝case、kind `release_recorded`）へ追記する。W01のhash chainに入り（`factory db verify`）、停止・再起動を跨いで残る。現行releaseはそのcaseの最新の記録。
- 書込みは1つのIMMEDIATE transactionで、期待する現行releaseとのcompare-and-swap（`ReleaseConflict`）と、permitの検査（`ReleaseRefused`：permitが存在する、digestが一致する、候補とcaseが一致する、取り消されていない）を行う。permitの無いreleaseは記録できない。S05のrelease controllerはこの上に作る（指摘7）。台帳の`_append_event`を使う（`Budget`と同じく制御層の内部APIの利用であり、S05でrelease表を作る場合はこの記録から移行する）。
- `current_release(paths, case)`と`provider(paths)`がG03の`check_permit`・`PermitDesk`への`current_release`の出所である。`runtime/review.py`と`approval/cli.py`はこれを使うので、画面の復旧先とpermitの期待releaseは実際の現行releaseになる。

### router（`runtime/router.py`）

- 1 caseに1 route、1 workerへの最小のloopback reverse proxy。`POST /v1/{case}/predict`をupstreamの`POST /v1/predict`へ転送する。`Idempotency-Key`が無ければrouterが生成して付けるので、応答を失ったclientは常に同じkeyで安全に再送できる（S02の再送は記録済みの応答を返す）。転送するheaderとbodyの上限を固定し、bodyをlogに出さない。Hostは127.0.0.1/localhostだけ。
- route文書`.factory/runtime/routes/<case>.json`（`factory.runtime.route/v1`）：case、**generation**、**release_id**、候補、**upstream**（`http://127.0.0.1:<port>`に限定）、書込時刻。`publish_route`は世代のcompare-and-swapで原子的に置き換え、**成功する書込みは必ず世代を増やす**。1つの世代はちょうど1つのroute（release・候補・upstream）を名指し、書き換えられない（指摘7）。routerはfileの変化で読み直し、検証に通らない・別case・世代が増えない文書は無視して現在のrouteを保つ。S05のBlue/Greenは新しい世代の書込みとして拡張する。
- 再起動では、既存のrouteが同じreleaseを同じupstreamで指していれば書き換えない（世代はそのまま）。同じreleaseでupstreamのportが変わったときは世代を1つ進める。別のreleaseを指すrouteがあれば起動を失敗させ、S05のrelease controllerに整合を任せる。workerの推論記録のroute世代はS05までは0固定（`ReleaseRef.single`）なので、portを変えた再起動の後はrouterの世代と記録の世代が一致しない（release idは一致する）。
- `/readyz`はrouteがあり、upstreamの`/readyz`がrouteの候補を返すときだけ200。

### 承認待ち（`waiting_human`）

配れるreleaseが無いとき（permitが無い、`check_permit`に拒否された、記録済みreleaseのpermitが取り消された等）、supervisorはMLflowとreview画面だけを起動したまま`waiting_human`になり、`deployed: false`、review URL（そのcaseの最新のpassした受入報告の`/review?report=`）、理由、再開方法をJSONで出す。workerもrouterも起動せず（起動済みのworkerは止め）、release記録もroute文書も書かない。待機中はpermitの一覧（id・取消）と現行releaseの指紋が変わったときだけ判定を呼び直す（拒否も監査に残るため、毎回は呼ばない）。人がreview画面でpermitを出し、それが照合を通れば同じrunが配備へ進む（docs/dev/plan/m5.mdの「承認後に同じ状態から進む」）。待機のまま止めるとexit code 75で、成功（0）と区別される。

### 学習・負荷試験の排他（`runtime/exclusive.py`、指摘6）

- W04の`leases`表の1行`exclusive:compute`で、学習または負荷試験の1件だけを許す（学習2件、負荷試験2件も拒否する。profileは学習1件）。
- leaseは1つのpidではなく**仕事**が持つ。行は取得したプロセス（pid・開始時刻）、lease毎のtoken、`run`ではcommandのprocess groupを記録する。次のどれかが成り立つ間、leaseは生きている：記録したプロセスが同じ開始時刻で生きている（再利用pidは別物）；このユーザーのプロセスがtokenを環境に持つ（`FACTORY_EXCLUSIVE_TOKEN`と、このprojectのrootを`FACTORY_EXCLUSIVE_ROOT`に）；`run`ではcommandのprocess groupにまだプロセスがいる（leaderのpidを再利用した新しいプロセスを除く）。macOSは自身のsystem binary（`/bin/sh`、`/bin/sleep`等）の環境をpsutilに見せないので、`sh -c`のようなwrapperはprocess groupで捉える。どれも成り立たないときだけstaleで、次の`acquire`が引き継ぐ（stale保持者を監査に残す）。
- 限界：process groupを離れ、かつ環境を見せない子孫（新しいsessionで起動したsystem binary、環境を消したプロセス）は見えない。「commandが動く間ちょうど有効」とは言わず、「commandと、tokenまたはprocess groupを継いだ仕事が動く間有効」とする。
- `acquire`は1つのIMMEDIATE transactionで許可するか、保持者の種類・pid・生きている理由を示して`ExclusiveBusy`で即座に拒否する（待たない）。`release`（`hold`の終了）は自分の行で、他にtokenを持つプロセスが無ければ消す。まだ動く仕事があれば行を「解放済み」にし（呼び出し側はもう数えない）、その仕事が終わればstaleになる。`hold`はblockの間このprocessの環境にtokenを置くので、その中で起動したsubprocessが継ぐ。
- `python -m mlops_factory.runtime.exclusive run --kind training|load_test -- CMD...`は自分で取得し、commandを自分のprocess groupのleaderにして（既にleaderならそのまま。端末の前景jobの中では、Ctrl-Cが届くように端末のjob groupを保ち、leaseはそのjob全体が終わるまで続く）、tokenを環境に入れて`exec`する（pidと開始時刻は保たれる）。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_runtime.py -n 4`。合成fixtureのanomaly projectを1 sessionに1回作り（学習、iforest候補の凍結、G02受入、業務責任者の損失仮定の決定は一時copyの中だけ）、各testが複製する。portはOSが割り当てた空きloopback port。testが合図するのは自分が起動したsupervisor、そのsupervisorが記録しtoken・projectで確認できる子、自分のsleeper・lock保持プロセス・偽MLflow serverだけである。

| scenario | 検査 |
|---|---|
| S04-S1 | MLflow込みで起動し、URLが1度目のrequestでready（MLflow `/health`、review `/livez`、worker `/readyz`、router `/readyz`、routerを通した予測）。OSのprocess開始時刻が前段の`ready_at`以後、全`ready_at`≤`announced_at`。SIGTERMで全停止しportが空く |
| S04-S2 | manifestのpid・開始時刻・port・URL・token・process group・listen socketが実プロセスと一致。別pid・別開始時刻・別token・別projectは所有と判定しない。`status`はtokenを出さない |
| S04-S3 | 学習中は負荷試験と2件目の学習を拒否しcommandを実行しない。SIGKILL後はstaleとして引継ぎ、解放後は学習が動く。再利用pidは保持者でない。監査chainが正しい |
| S04-S4 | 起動→routerを通したHTTP予測→interface経由のbatch→`make stop`相当（kill switch＋runtime停止）→推論記録・予算・release記録・route・候補束・batch manifestが不変→kill switch中の再起動は拒否→resume後の再起動は記録済みreleaseを配り、停止前のkeyの再送が同一の応答を返す |
| S04-S5 | SIGINTで所有プロセスが残らない（tokenを持つプロセスが0、portが空く）。無関係なプロセスと他projectのruntimeの子は生存。pidが他プロセスのものになったmanifestを`stop`しても誰にも合図しない |
| S04-S6 | 同じprojectの2回目の起動は即座に拒否し何も変えない。同じportの別projectはbusyで拒否し、1つ目のプロセスに触れない |
| S04-S7 | permit無しで`waiting_human`、review URL、再開方法。worker・router・release・routeが無い。停止はexit 75（≠0）。待機中のrunに対しreview画面のAPIで人がpermitを出すと、同じrunが配備しrelease記録を作る |

レビュー指摘の回帰検査（in-processで、仕事はsleeper等の安いプロセス）：

| 指摘 | test | 検査 |
|---|---|---|
| 1 | `test_copied_project_never_stops_the_original_runtime` | A（supervisor・worker・MLflow）をcopyしたBで、Aのプロセスは`foreign`、token sweepは空、`demo`は73で`make stop`を案内せず、`stop`は誰にも合図しない。A自身の`stop`はAを止める |
| 2 | `test_mlflow_server_this_run_did_not_spawn_is_never_stopped` | 既存serverはhealthが一度失敗しても借用で残る。healthが戻らない失敗でも残る。競争に勝った他の起動のserverも残る。このrunの子としてspawnしたserverだけ止まる |
| 3 | `test_permit_must_still_hold_when_the_release_is_recorded` | warm-up中の取消・期限切れ・kill switchでは記録もrouteも無く、workerは止まり`waiting_human`。妨げが無ければ記録・公表。記録済みreleaseは期限切れでは拒否せず、kill switch・束の改変・取消では拒否 |
| 4 | `test_stop_during_the_permit_check_never_deploys` | 待機中の照合の最中のSIGTERM・kill switchで、workerをspawnせず75で終わる |
| 5 | `test_forged_supervisor_entry_is_never_signalled` | 他人がlockを持ち、manifest（と偽のholder記録）が無関係なプロセスを指しても合図しない。本物のlock保持者だけ止まる |
| 6 | `test_exclusive_lease_lasts_while_its_work_runs` | `sh -c`のwrapperをkillしても子のsleepが動く間は拒否（process group）。新しいsessionに逃げた子もtokenで拒否。`hold`後も子が動く間は拒否 |
| 7 | `test_route_generations_only_increase_and_releases_need_a_permit` | 同じ世代の再公開と書き換えを拒否・無視、世代を増やす公開だけ通る。permit無し・未知permitのrelease記録を拒否 |
| 軽微 | `test_port_taken_after_the_checks_is_busy` | 事前検査の後にportを取られると73で失敗し、何も起動せず相手に触れない |

## 限界と未解決

- 排他は仕組みだけで、学習jobへの組込みはまだ無い。`pipelines/repro_job`（P01）の学習と、負荷試験（S05以降）が`exclusive.hold`または`exclusive run`を使う必要がある。
- `factory demo`は学習・評価を実行しない。学習は`factory pipeline run`、凍結は`factory candidate freeze`、受入は`factory acceptance`で行い、demoはその結果をpermitの有無に従って配るか待つ。学習から配備までの一続きの実行はM5で結線する。
- 記録済みreleaseのpermitが取り消された場合、S04は配らずに待つだけで、rollbackや別releaseへの切替はS05の責任である。permitの単回使用もS05が加える。
- R01の`tracking.server.stop_server`自体はprojectを確かめない（`server.json`のpid・開始時刻・tokenだけ）。S04はその前にprojectを確かめてから呼ぶが、`factory mlflow stop`をcopyしたprojectで実行すると元projectのserverを止めうる（R01の範囲。同じHOME検査を`is_owned`に加えるのが望ましい）。
- `native` profileでは所有の判定は同一UIDの論理分離であり、同じユーザーの悪意あるプロセスはtokenを読め、環境を偽装できる（docs/design/10-security.md）。
- 子の異常終了では自動再起動せず、全体を止めて失敗にする（再試行の責任を持たない。ADR-0009のcontrollerと重複させない）。
  - 2026-11-16（S08、[ADR-0052](0052-runtime-release-integration.md)）：routeの指すworkerの消失は、`--slot-grace-s`（既定30秒、rollbackのSLO）を超えて続いたときだけ失敗にする。release controllerのslot workerはsupervisorが採用し、停止で止める。
