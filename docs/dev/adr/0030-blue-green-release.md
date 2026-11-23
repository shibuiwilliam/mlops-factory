# ADR-0030: Blue-Green release（Green検査・route切替・drain・rollback・permitの単回使用）

- 状態：採用（2026-11-15、S05。同日のレビュー指摘1〜9を反映。下記「レビュー指摘への対応」）
- 実装：`src/mlops_factory/release/{controller,store,slots,checks,outcome,retention,cli,testkit}.py`、`src/mlops_factory/runtime/router.py`（S04のrouterを拡張）、`src/mlops_factory/batch/run.py`（`check_release`）、`src/mlops_factory/control/migrations/0008_releases.sql`
- 検査：`tests/integration/test_release.py`（S05-S1、S2、S4〜S9と、レビュー指摘ごとの回帰検査8件）、`tests/scenarios/test_x10_blue_green.py`（S05-S3、X10）
- 前提：S04のrelease記録・route文書・runtime manifest（ADR-0029）、G03の`check_permit`と`PermitDesk`（ADR-0027）、S02の推論記録と冪等予約（ADR-0025）、S03のbatch（ADR-0028）、W01の制御台帳、W04のcrash point（`FACTORY_CRASH_AT`）、R01のMLflow adapter（`set_alias`・`resolve_alias`）

## 背景

設計（docs/design/07-serving.md）は、Greenを起動・warm-up・互換性検査し、shadowで検証してから、routerのroute世代をcompare-and-swapで切り替え、旧slotはin-flightをdrainして保持すること、復旧は前処理・閾値・schema・routeを含むrelease束を戻すこと、MLflow aliasの更新は追従処理にすること、再送途中の切替で別releaseへ移さないことを求める。docs/dev/plan/m2.md#S05は、Green不健康・切替直前/直後のcrash・並行deploy・drain中のrequest・MLflow alias更新失敗から整合を回復し、routeが新旧不明にならず、既知版への復旧（初期SLO 30秒）を実測すること、誤答・5xxを含むrequest単位の記録から切替結果を説明でき、Registry aliasの変更だけで配備完了としないことを求める。

申し送りは3つあった。G03：permitは期限内なら何度でも照合に通るので、rollbackで同じreleaseに戻ると同じpermitが再び通り得る（単回使用はS05の責任）。S02：未完了keyの再送は別releaseのworkerでは409 `release_mismatch`になる。S03：batch jobの`release_id`は要求の値をそのまま記録しており、別候補のreleaseへ出力を帰属させ得る。S04はrelease記録・route文書（世代のCAS）・`current_release`を用意し、別releaseを指すrouteの整合をS05に任せた（ADR-0029）。

## 決定

### 何が「配備済み」か

- caseの配備は、**最新のrelease記録**（`runtime.releases`、hash chainの台帳）と、**それを名指すroute文書**（`runtime.router`、世代ごとに1つのroute）の2つで決まる。release記録が正本で、routeはそれに収束させる。
- routeはどの瞬間も1つのrelease・1つの世代を名指す（原子的な置換）。routerのすべての応答は`X-Factory-Route-Generation`と`X-Factory-Release`を持ち、成功応答の本文の候補はそのreleaseのものである。したがって「新旧どちらが答えたか分からない」応答はない（S05-S4、X10で全応答を検査）。
- Registry aliasは配備の証拠にしない。`ReleaseController.status()`は記録とrouteだけから`deployed`を決め、aliasは`alias`欄（指す版、releaseの版と一致するか）として並べ、`alias_decides_deploy: false`を返す（S05-S7）。

### release操作の状態機械（`release_operations`、migration 0008）

caseごとに同時に1つの操作（deploy・rollback・reconcile）だけが有効（`ended_epoch IS NULL`の部分unique index）。2つ目は`ReleaseBusy`で即座に拒否し、交互に進めない。各状態の遷移と観測値は`release_op_events`（追記のみ）に残る。所有者はlease（`lease_expires_epoch`、既定60秒）を持ち、状態の遷移と待ちの間（warm-up、drain、portの解放、shadow）に更新する。

**deployは何かに触れる前に拒否する**（`ReleaseRefused`）：現行release記録が無い・routeがそれを名指さない・期待世代と違う・同じ候補・kill switch・permit使用済み、そしてG03の`check_permit`（未知・取消・期限切れ・別候補・期待releaseの不一致など）。この時点ではslotを止めず、routeを書かず、workerを起動せず、予測もしない。`admitted`での再照合はそのまま残す。

deploy：

| 状態 | そこまでに済んだこと | 失敗したとき |
|---|---|---|
| `started` | 上記の前提とpermitの照合。Green slotの決定（routeが使っていないport、Blue `:8101`／Green `:8102`）。そのportを名指す`retained`の項目は、workerが既に死んでいても新しい世代で外す。そこに自分の保持workerがあれば、in-flightが0になるまで待ち（上限あり）、止める | `aborted`（routeは不変） |
| `green_ready` | Green workerの起動と、warm-up後の`/readyz`がその候補・caseを返すこと | `aborted`、Greenを停止 |
| `checked` | 入力・出力schema digestが現行releaseと一致（候補manifest同士と、Green自身の`/readyz`の両方）、束に前処理（`transform/`）と閾値・設定（`config/`）がある | 同上 |
| `shadowed` | shadow標本を現行releaseとGreenの検証済みPredictor（`load_predictor`：束の再hash、caseのloader、workerと同じ`predict`）へ、controllerのprocessの中で1 modelずつ通す。**workerを経由しないので、shadowの予測は推論記録・events export・drift windowのどこにも現れない**。Greenが全件に答え、出力の項目が現行と同じで、契約の`max_error_rate`以内、推論時間のp95が`p95_latency_ms`以内。出力の違いは件数として記録し、拒否理由にしない（新modelは違って当然で、品質は受入評価が決めた） | 同上 |
| `admitted` | G03の`check_permit`が、その時点の現行releaseに対してpermitを再び許可（検査中の取消・期限切れを拾う） | 同上（permitは未使用のまま） |
| `switching` | 1つのtransactionでpermitの使用（`permit_uses`）と状態を記録。routeが検査中に動いていないことの確認 | 以降の中断でもpermitは戻さない |
| `routed` | `publish_route`で世代g+1（gとのCAS）、Greenを名指し、Blueを`retained`に残す | 記録前なので取り消す：routeをBlueへ戻し（g+2）、Greenを止める → `rolled_back` |
| `recorded` | `record_release`（現行releaseとのCAS、permitの存在・digest・候補・未取消）。**これが確定点**。ReleaseManifestをlineage storeへ置く | （確定済み）以降の失敗は完了扱い |
| `completed` | **確定点で操作を終える**（操作のlockを放す）。その後の追従処理として、routerが新世代を読んだことの確認、旧世代でrouteされたin-flightのdrain、MLflow aliasの追従（`alias_timeout_s`、既定5秒で打ち切る。`alias_state`：done／failed／skipped）を行い、操作のdetailに追記する。これらはrollbackもguardも待たせない | alias失敗・timeoutはrouteも記録も変えない。`reconcile`が現行releaseの版へ合わせ直す |

rollback：現行releaseがdeployによるもの（`recorded_by=release-controller`）で、その`previous_release`が復旧先。復旧先のpermitが取り消されていれば拒否し現行を維持する（deployment契約の`fallback`）、束が`verify_candidate`に通らなければ拒否する。`started → green_ready`（保持されたworker、なければ起動。cold start）`→ switching → recorded`（rollbackの記録：`recorded_by=release-rollback`、復旧先自身のpermitを名指す。**確定点**）`→ routed`（routeを記録へ収束。並行書込みには世代を読み直して再試行）`→ completed`、その後deployと同じ追従処理。`recovery_s`（rollback開始からrouterが新世代を報告するまで）は**routerが確認したときだけ**記録し、確認できなければ`router_confirmed: false`と理由を残して復旧時間を主張しない。rollbackは記録を先に書くので、どこで落ちても「routeを記録へ収束させる」という同じ規則で復旧先に着く。kill switch中もrollbackとreconcileは許す（既知版への復旧であり、新しいdeployではない）。

### 復旧（`reconcile`。deploy・rollbackも最初に実行する）

- 有効な操作の所有者が生きているのは、leaseが切れておらず、かつpidと開始時刻が一致する（同じprocess内ではそのcontrollerが実行中である）間だけである。所有者が消えたか止まった（leaseが切れた。動き続けるprocessの中に取り残された操作もここに入る）操作は引き取り、**routeは最新のrelease記録に収束する**という1つの規則で終える。生きた所有者がいれば何もせず`busy`を返す：
  - 記録に至っていないdeploy：routeが公開済みなら記録のreleaseへ戻し（`rolled_back`）、未公開なら`aborted`。どちらもGreenを止める。
  - 記録済みのdeploy・rollback：routeが記録を名指していなければ収束させ、aliasを追従して`completed`。
  - 記録に至っていないrollback：routeは触っていないので`aborted`。cold startしたworkerは止める。
- その後、routeが記録と別のreleaseを名指していれば、**`reconcile`操作を開始してから**（他の操作が有効なら`busy`で何も書かない）、記録のreleaseのworker（routeが保持するもの、launcherがまだ動かしているslot、なければcold start）へrouteを書き直す。
- 操作を終えられない例外（何であれ）では、その場でleaseを放す（`release_lease`）。次のreconcileは、どのprocessからでも待たずに引き取れる。
- 最後に完了したdeploy・rollbackのalias追従が`failed`か、aliasが現行releaseの版を指していなければ、合わせ直す（打ち切られたalias呼出しの遅れた書込みもここで直る）。
- route文書が無い場合は収束させない（起動はsupervisorの責任。下記「限界」）。

| 故障（X10） | 結果 |
|---|---|
| Greenのwarm-up失敗・ready timeout | `aborted`、route・記録はBlue、Green停止、permit未使用 |
| 切替直前（`release_before_switch`）のcrash | 操作は`admitted`のまま所有者なし。reconcileで`aborted`、Green停止、permit未使用（同じpermitで再deployできる） |
| 切替直後（`release_after_route`）のcrash | routeはGreen（世代g+1）、記録はBlue。この間の応答はGreenで、ヘッダもGreenを名指す。reconcileでrouteをBlueへ（g+2）、Green process停止、`rolled_back`、permitは使用済み |
| 記録直後（`release_after_record`）のcrash | routeも記録もGreen（配備済み）。reconcileがaliasを追従し`completed` |
| rollback記録直後（`rollback_after_record`）のcrash | 記録はBlue。reconcileがrouteをBlueへ収束させ`completed` |
| 並行deploy・rollback | 2つ目は`ReleaseBusy`、何も変えない |
| 検査中の他者によるroute書込み | 切替前の世代確認とCASで`RouteConflict`、`aborted`、routeは他者の世代のまま |
| drain中のrequest | 旧世代でrouteされたrequestは旧releaseで完了し、deployの呼出しはそれを待ってから返る（操作自体は確定点で終わっており、rollbackを妨げない） |
| MLflow alias更新失敗 | `completed`・`alias_state=failed`、route・記録はGreenで一致。reconcileで再試行 |
| 切替後にGreenが落ちる | `guard`がGreenの`/readyz`とrequest記録の5xx率を監視し、即座にrollback |

### permitの単回使用（`permit_uses`）

- deployが`switching`へ進むtransactionでpermitの使用を記録する（主keyで1回だけ、UPDATE/DELETEはtriggerで拒否）。切替の前に中断したdeploy（不健康・互換性・shadow・permit拒否・crash）は使用せず、同じpermitで再試行できる。切替を始めた後はroute公開の失敗・rollbackでもpermitを戻さない。
- どれかのrelease記録が名指すpermit（supervisorの初回releaseを含む）も使用済みとみなす。
- したがって、rollbackで現行releaseがpermitの期待releaseに戻り、G03の`check_permit`だけなら再び許可されるpermitでも、release controllerは`already used`として前提確認で拒否する（S05-S5で、`check_permit`が許可を返すことと、deployが拒否されることを両方確かめる）。再配備には人の新しいpermitが要る。

### router（`runtime/router.py`）の拡張

- route文書に`retained`（切替で置き換えたreleaseのうちworkerがまだ動くもの：release id・候補・upstream）を加えた（省略時は空。S04の文書はそのまま読める）。`publish_route`は`retained`を受け取る。
- **未完了keyの再送（S05-S8）**：clientが付けた`Idempotency-Key`について、routerが推論記録（`prediction_requests`）を読み、そのkeyが別releaseに予約され未完了（`reserved`・`failed`）で、routeがそのreleaseを保持し、**そのworkerの`/readyz`が保持された候補を返せば**（route世代ごとに確かめ、1秒だけ信用する）、そのworkerへ送る（`X-Factory-Reserved-Release: true`）。servingのコードは変えていない。保持していなければrouteのworkerへ送り、workerが409 `release_mismatch`で拒否する（他のmodelへは移さない）。保持releaseのworkerが答えない・別の候補を返すときは503 `reserved_release_unavailable`でそのreleaseを名指し、別候補のworkerへは決して送らない。
- **完了keyの再送（replay）**：S02のworkerはどのworkerでも保存した本文をそのまま返す。routerは`Idempotent-Replayed: true`を転送し、`X-Factory-Release`を**その本文を作ったrelease**（keyの記録、なければ本文の候補）にする。保持workerがあればそこへ送り、接続できなければrouteのworkerが代わりにreplayする。したがって200の`X-Factory-Release`は常にその本文を作ったreleaseを名指す。
- in-flightをrouteした世代ごとに数え、読み込んだ世代と同じlockの下で増減させる。`GET /routez`（route、`retained`、世代ごとのin-flight、書けなかった記録の数）が世代gを報告した後は、g未満の世代でrouteされるrequestは増えない。drainはこれを使う。
- **request記録（`route_requests`）**：転送した各requestについて、世代・答えたrelease・upstream・key・予約先への転送か・replayか・status・error code（workerのJSONの`error`か、routerの`upstream_unavailable`／`upstream_timeout`／`reserved_release_unavailable`）・prediction id・latencyを、upstreamの応答の後・client応答の前に書く（`--record-timeout-s`、既定0.5秒で打ち切る）。書けなければ数えるだけで、workerが記録済みの応答を差し止めない。本文・record・header値は保存しない。keyは形の正しいもの（推論記録と同じ）だけをそのまま、不正なkey（clientの文字列）は`malformed:<sha256>`として保存する。
- **保持期間**：routerは1000件ごとに`--records-keep-hours`（既定24、契約の`keep_previous_release_hours`の既定）より古い行を消し、controllerは各操作の後に契約の値で消す。どちらも有効な操作の開始以後の行は残す。

### 切替結果の説明（`outcome.switch_outcome`、S05-S7）

操作の開始以後の`route_requests`と、同じkeyの推論記録を結合し、切替前／後の世代とrelease別に、request数・2xx・4xx・5xxとそのcode・予約先への転送・**replay**（完了keyの再送。本文を作ったreleaseの欄に別に数え、request数にも5xx率にも誤帰属にも入れない）・**誤帰属**（200なのに推論記録が別releaseを名指す）・**未記録**（200なのに完了した推論記録がない）・**誤答**（`judge(event)`を与えたとき。例：成熟ラベルを入力digestで引く。keyごとに1回）を数える。判定は切替後の新releaseについて、誤帰属・未記録が1件でもあるか5xx率が契約の`max_error_rate`を超えれば`rollback`、request数が`min_requests`未満なら`inconclusive`、それ以外は`keep`。誤答は数えて示すが、契約に閾値がないのでここでは判定しない。出力は件数・code・latencyだけで、record・出力値・ラベルを含まない。`SwitchTracker`は前回読んだ行の後だけを、1回の`update()`につき上限（既定2000行）まで読む。guardはpollごとにこれを使い、全件を読み直さない。

### 旧releaseの保持（`retention`、S05-S6）

- 置き換えられたreleaseは、置き換えられた時刻からdeployment契約の`keep_previous_release_hours`（anomalyは24時間）の間、束を削除してはならない。そのworkerはrouteの`retained`として動き続け、復旧期間内のrollbackは即座に戻せる（warm）。次のdeployがそのportを必要とするときだけ、in-flightが0になるまで待ってから止める（待ちきれなければdeployを`aborted`にし、workerに触れない）。止めた後も束は残り、rollbackはcold startで戻せる。
- 期間とは独立に、未完了の推論予約（S02の`reserved`・`failed`。再送はそのreleaseで再開される）が参照する束は削除できない（`serving.records.ensure_not_referenced`）。
- `retention()`が各releaseの保持理由（現行、復旧期間、未完了予約の件数、保持worker）を返し、`ensure_deletable()`は理由があれば拒否する。このモジュールは何も削除しない。将来のGC・TTLは削除の前に`ensure_deletable`を呼ぶ。

### batchのrelease帰属（`batch/run.py`、S05-S9）

`release_id`を指定したjobは、そのcaseの記録済みreleaseで、かつ記録の候補が要求の候補と同じものに限る（`check_release`、入力を読む前・jobを作る前）。別候補のrelease、記録されていないrelease idは`BatchRequestError`で拒否し、jobを作らない。`release_id`なしは従来どおり候補だけに帰属する。**後でpermitが取り消されたreleaseへの帰属は受け付ける**：帰属は「この出力はどの記録済みreleaseのmodel・前処理・閾値で作ったか」という履歴の事実であり、配備の許可ではない（取消は以後の配備・再起動を止める。ADR-0029）。

### slotとprocess（`slots.py`）

`ProcessLauncher`はGreenを`python -I -m mlops_factory.serving.worker`として新しいsessionで起動し、S04と同じ環境のallowlist・私的HOME・project root・所有tokenを与え、待つ前に`.factory/runtime/slots/<case>-<port>.json`（S04の`ProcessEntry`）へ記録する。所有の判定と停止はS04の`ownership`・`terminate`を使うので、再利用pid・他project・copyされたslot fileには合図しない。supervisorのrunが動いていればそのrunのtokenを持たせ、`make stop`のtoken sweepがGreenも止める。

### CLI（`release/cli.py`。`cli/main.py`への統合は主セッション）

`factory release deploy|rollback|reconcile|guard|status|outcome|retention`。各commandはJSONを1つ出し、exit code 0（完了・読取り。`reconcile`はrouteが記録を名指し有効な操作が残っていないとき、`guard`はrollbackが要らなかったとき）、1（`aborted`・`rolled_back`。routeは既知の前版。`reconcile`はまだ不整合か操作が有効、`guard`はrollbackした）、3（project境界）、64（前提で拒否、何も起動していない）、73（他の操作が有効）。`guard`はcommandが動いている間だけ監視する（常駐しない）。`deploy`の直後に、覆いたい時間だけ実行する。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_release.py tests/scenarios/test_x10_blue_green.py`。どのtestもG03のapproval template（合成fixtureのanomaly project、G02 intakeを通った3候補。損失仮定とfixture用評価契約は一時copyの中だけで決める）の新しいcopyで動き、permitはそのcopyでmodel operatorのtoken（メモリ上だけ）が実際の`PermitDesk`で発行する（agentは承認しない）。リポジトリの契約は変えない。Blue/Greenは実際のserving appと推論記録をin-processで、routerは実際のrouter appを、どちらも実loopback portで動かし、clientはrouterへHTTPで送る。期待値はclientが受け取った応答か台帳から求め、controllerの自己報告だけでは判定しない。

| scenario | 検査 |
|---|---|
| S05-S1 | warm-up失敗・別schema・shadow失敗（Greenのmodelが1件失敗）のGreenでは`aborted`、route・記録はBlue、Greenは停止、permit未使用。健全なGreenでは、Greenの`/readyz`の初回200がroute変更より前、Greenのshadow予測の最後の呼出しがroute文書の書込みより前、shadowのkeyを持つ推論記録は0件で、推論記録はclientが送ったkeyだけ、Greenへのclient requestは世代1以上だけ、状態は`green_ready → checked → shadowed → admitted → switching → routed → recorded → completed`の順 |
| S05-S2 | 別候補のpermit・取り消されたpermitは前提の`check_permit`で拒否され何も起動しない、期待世代の不一致も同じ、検査中に他者がrouteを書くとCASで拒否（routeは他者の世代）。Blueで保留したin-flight requestは切替後もBlue（旧世代のヘッダ）で200になり、deployの呼出しはその解放まで返らない（`drain.in_flight_seen ≥ 1`、drainの記録は解放の後）。その間、操作は確定点で終わっており有効な操作はない。切替後の新しいrequestはGreen、`router_confirmed`が真 |
| S05-S3（X10） | 上表の故障を1つのprojectで順に起こし、各段階でroute・記録・`/readyz`が一致することを確かめる。切替直後のcrashは実際のcontroller processの`os._exit(137)`で、Greenは実際のworker process（crash後も動き、routeはGreenを名指して答える）。reconcileでBlueへ戻り、Green processは止まりslot fileは消える。worker processでのcold rollbackは`router_confirmed`のときだけ時間を数える。全期間のclient trafficで、全応答が世代とreleaseを名指しそのreleaseから答え、世代は単調増加 |
| S05-S4 | 切替後、traffic中にGreenを異常終了させ、`guard`が検知してrollbackする。clientから見た復旧時間（kill → Blueの最初の200）とcontrollerの`recovery_s`（`router_confirmed`が真のときだけ）を測り30秒未満を確かめる。全応答が既知、世代は単調増加、失敗はkill後のGreen名指しの`upstream_unavailable`だけ。保持workerもmodelのcacheもない状態からのcold rollbackも測る |
| S05-S5 | rollback後、G03の`check_permit`は使用済みpermitを許可するが、deployは`already used`で拒否（何も起動しない）。supervisorの初回permitも使用済み。新しいpermitでは再配備できる（kill switch中はdeployを拒否し、rollbackは許す）。`permit_uses`のUPDATE/DELETEはDBが拒否。記録の履歴はdeploy・rollbackがそれぞれ正しいpermitを名指す |
| S05-S6 | 復旧期間内はBlueの束を削除できず、workerは保持されて答える。期間後も未完了予約がある間は削除できない。保持Blueでin-flight中は次のdeployがportを取れず`aborted`、Blueは動き続ける。予約が完了しworkerを止めた後、期間内は拒否・期間後は許可 |
| S05-S7 | aliasだけを別の版へ動かしてもstatusはBlueを配備済みとし、aliasの不一致を示す。切替後にGreenが誤答（判定の反転）と5xxを返すと、switch outcomeの件数（request・2xx・5xxとcode・誤答・判定数）がclientの受け取った応答とラベルから求めた値と一致し、判定は`rollback`。rollback後aliasはBlueの版へ追従し、再びaliasだけを動かしても配備は変わらない |
| S05-S8 | Blueで失敗した（未完了の）keyの再送は、切替後もBlueへ送られ200（`X-Factory-Reserved-Release`）、推論記録はBlueのattempt 2、eventにGreenが現れない。新しいkeyはGreen。完了keyの再送は保存本文をそのまま返し、`X-Factory-Release`は本文を作ったrelease、`Idempotent-Replayed: true`：Blueのkeyは切替後（保持Blueが答える場合と、Blueが落ちGreenのworkerがreplayする場合）もBlue、Greenのkeyはrollback後（保持Greenが答える場合と、Greenが落ちBlueのworkerがreplayする場合）もGreen。保持Blueが落ちていれば未完了keyは503 `reserved_release_unavailable`でBlueを名指し、Greenには移らない。rollbackでBlueを再起動すると完了する |
| S05-S9 | 記録済みのreleaseとその候補の組（現行と前版）は完了し、manifestがrelease idを持つ。別候補のrelease、未記録のrelease id、作ったidは拒否し、jobを作らない。`release_id`なしは別のjobになる |

レビュー指摘の回帰検査（すべて`tests/integration/test_release.py`）：

| 指摘 | test | 検査 |
|---|---|---|
| 1 | `test_replay_of_a_finished_key_names_its_release_and_never_rolls_back` | 切替前にBlueが答えたkeyを切替後に再送すると、本文はBlueの保存本文で`X-Factory-Release`はBlue。switch outcomeではBlueの`replayed`=1・request 0、誤帰属・未記録0、判定`keep`。guardはrollbackしない |
| 2 | `test_an_invalid_permit_changes_nothing` | 未知・取消・別候補・期限切れのpermitで、route文書（世代・保持）、release履歴、推論記録とevent数、起動したworkerの数、保持Blueの生死と`/readyz`、操作の数がすべて不変。Blueの未完了keyはその後もBlueで完了する。shadowのkeyを持つ推論記録は0件 |
| 3 | `test_rollback_is_not_blocked_after_the_commit_point` | Registryが5秒止まる間（deployはalias追従中）にGreenを落とすと、別のcontrollerのrollbackが1回目で成功し（`router_confirmed`、5秒未満）、Blueが答える。止まったRegistryのaliasは0.3秒で`AliasTimeout`として`failed`になり、reconcileが現行releaseの版へ合わせる。外から別の版へ書き換えられたaliasも、reconcileが直す |
| 4 | `test_an_operation_abandoned_in_a_live_process_is_taken_over_after_its_lease` | 動き続けるprocess（test自身）の中で切替直後に止まった操作は、別process（予めimportを済ませたsubprocess）から見てleaseの間は`busy`で何も変えず、lease後に引き取られ`rolled_back`、routeはBlue。終える処理まで失敗した（route収束の例外）操作はその場でleaseが0になり、次のreconcileが引き取る |
| 5 | `test_a_dead_retained_release_is_dropped_before_its_port_is_reused` | 保持Blueが死んだ後のdeployは、Green起動の前にBlueの`retained`項目を外す世代を書く（`retired_worker_alive: false`）。Blueの未完了keyは新しいworkerへ送られず、routeのworkerが409。同じportを名指す古い保持項目を書き込んでも、routerは別候補のworkerへ送らず503 `reserved_release_unavailable`、keyの記録は不変 |
| 6 | `test_reconcile_never_publishes_over_a_live_operation` | deployがroute公開後・記録前にいる間、reconcileは`busy`でrouteを書かず、`factory release reconcile`はexit 1。deployが終わった後はexit 0 |
| 7 | `test_request_records_are_bounded_and_malformed_keys_are_digested` | 不正なkeyは`malformed:<64 hex>`だけが残り、元の文字列は残らない。`SwitchTracker`は1回3行までで読み直さず、最後は`switch_outcome`と一致する。24時間より古い行をstoreもrouterも消す |
| 8 | `test_recovery_time_is_claimed_only_when_the_router_confirms_it` | routerの無いcontrollerのrollbackは`router_confirmed: false`・`recovery_s: null`と理由。`factory release guard`は健全なら exit 0、Greenを落とすとrollbackしてexit 1、`router_confirmed`と30秒未満の`recovery_s` |

### 実測値（2026-11-15、このMacBook、`-n 4`、値を読んだ各5回の実行の範囲。load average 12〜104）

測定はtestの中で行い、値はjunitのproperty（`record_property`）と各操作の`detail`（`recovery_s`、`router_confirmed`が真のときだけ）に残る。

| 対象 | 何を含むか | 値 |
|---|---|---|
| 保持Blueへのrollback（S05-S4） | clientから見た、Greenのkillから、routerを通したBlueの最初の200まで（`guard`の検知を含む） | 0.24〜0.34秒 |
| 同上 | controllerの`recovery_s`（rollback開始から、routeの公開とrouterの新世代の確認まで） | 0.11〜0.17秒 |
| cold rollback、in-process（S05-S4） | 束の検証・model load・warm-upを含む（process起動は含まない） | 0.22〜0.35秒 |
| cold rollback、worker process（X10） | Python process起動・import・束の検証・load・warm-upを含む | 2.3〜5.2秒（load averageにより変動） |
| 切替直後crashからのreconcile（X10） | 引取りからrouteがBlueへ戻りGreen processを止めるまで | 0.37〜0.46秒 |

いずれも初期SLO 30秒を下回った。これは合成fixtureの小さいmodelとローカル1台での値であり、実業務の負荷や大きいmodelでの復旧時間を示すものではない。warmの値は`guard`（または人の`rollback`）が動いていることを前提にする。guardを動かしていなければ、検知は人の操作を待つ。

## レビュー指摘への対応（2026-11-15）

1. **replayの帰属**：完了keyの再送は本文を作ったreleaseを`X-Factory-Release`で名指す（`router.py`の`answered_by`、`Idempotent-Replayed`の転送、`route_requests.replayed`）。switch outcomeはreplayを別に数え、誤帰属にもguardの判定にも使わない。
2. **permitの照合を先に、shadowは記録しない**：`check_permit`と単回使用の確認をdeployの前提に移し（`admitted`の再照合は残す）、無効なpermitではslot・route・worker・予測のどれにも触れない。shadowは**記録しない方式**を選んだ：workerを経由せず検証済みPredictorで行うので、推論記録・events export・drift windowの除外を他の部品に求める必要がない。
3. **確定点の後はlockを持たない**：deploy・rollbackは確定点（release記録とroute）で操作を終え、確認・drain・aliasは追従処理にした。aliasは`alias_timeout_s`で打ち切り`failed`とし、reconcileが現行releaseの版へ合わせ直す。
4. **lease**：所有者の生存はpid・開始時刻に加えてlease（進捗で更新）で決め、止まった所有者は引き取れる。終える処理で何が起きてもleaseを放す。`factory release reconcile`は不整合が残ればexit 1。
5. **古い保持項目**：portを再利用する前に、そのportを名指す`retained`項目を（workerの生死にかかわらず）新しい世代で外す。routerは保持workerの`/readyz`の候補を確かめ、別候補のworkerへ予約keyを送らない。
6. **reconcileのroute書直し**：`reconcile`操作（操作のlock）の下でだけ行い、他の操作が有効なら`busy`で何も書かない。
7. **費用の上限**：`route_requests`を復旧期間で間引き、不正keyはdigestで保存し、outcomeは増分で読む。
8. **復旧時間**：routerの確認があるときだけ`recovery_s`を記録する。`factory release guard`を追加した（`release/cli.py`。`release_app`は統合済みなので`cli/main.py`の変更は要らない）。
9. **取消後のbatch帰属**：受け付ける（上記「batchのrelease帰属」）。

migration 0008はこの対応で変更した（`release_operations`のkindに`reconcile`、`lease_s`・`lease_expires_epoch`、`route_requests.replayed`）。0008はどの永続DBにも未適用である（リポジトリの`.factory/control.sqlite`は1〜6）。変更前の0008で作った一時DB（レビュー用の`review-s05/base`など）は`changed after it was applied`で開けないので、作り直す必要がある。

## 検討した代替案

- **releaseを記録してからrouteを書く（deployでも）**：記録とrouteの間で落ちると「記録はGreen、routeはBlue」になり、Greenが死んでいればrollback記録が要る。deployはroute→記録（記録が確定点。確定前は取り消す）、rollbackは記録→route（確定後はrouteを従わせる）とし、どちらも「routeは記録に収束する」1つの規則で復旧できるようにした。
- **permitの使用を記録と同時に書く**：切替直後のcrashでrollbackした後に同じpermitで再deployできてしまう（Greenは既にtrafficを受けた）。trafficを受け得る直前（`switching`）に記録した。切替前の中断では使用しないので、Green不健康のたびに人が再承認する必要はない。
- **未完了keyの振り分けをserving（worker）で行う**：S02のコードの変更が要り、workerが他のworkerの所在を知る必要がある。routerは既にrouteを持つので、推論記録の予約を読むだけで済ませた。
- **shadowをworkerへ送る（当初の実装）・live trafficを複製する**：workerは必ず予測を記録するので、shadowが推論記録・events export・drift windowに混ざり、それぞれに除外を入れる必要がある。live trafficの複製はさらにrouterが本文を保持する必要がある。検証済みPredictorでの比較にし、Green worker自体はwarm-up後の`/readyz`と切替後のguardで確かめる。
- **出力の違いでshadowを不合格にする**：新modelは違って当然で、品質は受入評価が決めている。件数として示すだけにした。
- **確定点の後も操作を有効にしておく**：drainや遅いRegistryの間、rollbackとguardが`ReleaseBusy`になり、30秒のSLOを外れ得る（レビュー指摘3）。確定点で操作を終えた。
- **heartbeatを別threadで送る**：processが止まらずに処理だけが止まった所有者を見つけられない。進捗（状態の遷移と待ちのloop）でleaseを更新した。
- **Registry aliasで現行版を表す**：aliasは誰でも動かせ、候補（同じmodel版の別source snapshot）を区別できない（fixtureの3候補はすべて`anomaly-iforest` v1）。配備の判定から外し、追従処理にした。

## 限界と未解決

- **supervisorとの統合は未実装**（共有ファイル。2026-11-16にS08で対応、[ADR-0052](0052-runtime-release-integration.md)。以下は当時の記述）。(1) supervisorはrouteが記録と別のreleaseを名指すと起動に失敗する（ADR-0029）。`factory release reconcile`を案内するか、起動前にreconcileを呼ぶ必要がある。(2) supervisorは自分のworker（Blue `:8101`）の終了を全体の失敗として扱うので、release controllerはsupervisorのworkerを止めない（slot fileが無いので所有と判定しない）。そのため、supervisor配下で3つ目のreleaseを配るとportが空かず`aborted`になる。supervisorがslotを引き継ぐか、controllerが退役させたworkerを監視から外す変更が要る。(3) Green slotはruntime manifestに載らない。supervisorのrun中に起動したGreenはrun tokenで`make stop`に止められるが、supervisorなしで起動したGreenは止める入口がない（slot fileとprocess groupは残るので手で止められる）。
- workerの推論記録のroute世代はS02の`ReleaseRef.single`で0のままである。切替前後の世代はrouterの`route_requests`にあり、switch outcomeはそれを使う。worker側の世代を正しくするにはservingの変更が要る。
- 保持するのは直前のreleaseのworker 1つだけである（同時に動くmodelは最大2）。2つ前のreleaseに予約された未完了keyの再送は現行のworkerへ送られ、409 `release_mismatch`になる（他のmodelへは移さない）。
- shadowは呼出し側の標本だけを使い、live trafficの複製ではない。shadowはcontrollerのprocessに現行とGreenのmodelを**1つずつ**読み込む（同時には1つ。大きいmodelではその分の一時的なmemoryが要る）。latencyの検査は推論時間であり、HTTP経路を含まない。Green workerの実requestでの不具合は、切替後のguardで初めて分かる。
- `guard`はcontrollerまたは`factory release guard`が動いている間だけ監視し、常駐しない。誤答は数えるが判定しない（契約に閾値がない）。
- aliasの打ち切りでは呼出し自体は止められず、遅れて書き込むことがある（その時点の現行releaseと違う版になり得る）。次のreconcileが現行releaseの版へ合わせ直すまで、statusはaliasの不一致を示す。
- leaseは進捗で更新するので、1つの手順（束の再hashを含む`check_permit`など）がlease（既定60秒）より長く止まると、生きている所有者でも引き取られ得る。引き取られた所有者は次の更新で`LostOwnership`になって止まる。
- routerの保持workerの確認は1秒だけ信用するので、その間に落ちたworkerへの未完了keyは503 `reserved_release_unavailable`（完了keyはrouteのworkerがreplayする）。
- routerは応答ごとに制御DBへ1行書く（打ち切り0.5秒）。書けなかった記録は数えるだけなので、記録の欠落は`dropped_records`で分かるが復元できない。復旧期間より古い記録は消えるので、それより前の操作のswitch outcomeは`inconclusive`になる。
- `native` profileでは同一UIDのプロセスがDB・route文書・slot fileを書き換えられる（docs/design/10-security.md）。triggerとCASは誤操作と並行性への歯止めであり、改ざん耐性ではない。
