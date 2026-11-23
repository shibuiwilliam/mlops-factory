# M7の故障注入・資源の実測・再現（Q05）

task Q05（[ADR-0067](../adr/0067-m7-plan.md)・[ADR-0068](../adr/0068-temporal-orchestration.md)）。2026-11-22にこのMacで取った記録である。**測ったものだけを`measured`と書く。** 測れなかったものは`not_measured`（理由つき）とし、成功と数えない。資源の値は、意図して記録した測定 **`tests/scenarios/q05-record/m7-resources.json`**（下の「実行したコマンドと終了コード」の1番。testが読み直して検証する）からの転記で、他の実行の値は範囲として並べた。予算の上限・profileの目標・評価基準・承認policyは変えていない。受入データ（holdout）は使っていない。

## 結論

| 問い | 結果 |
|---|---|
| 各故障（X23–X30）で、状態が壊れず、学習が二重に走らず、`factory reconcile`と`resume`で回復し、回復できないものは理由つきで人へ戻るか | **戻った。** 実Temporal server・実worker・実console（X28bだけは実Optunaのstudyと実台帳）への注入13件（X23は3通り、X26のmirrorは2通り）が通った（22件のうち故障注入は13件）。変異検査で、二重学習・重複記録・409の欠落を入れた版は検査が失敗した（3件とも検出）。ただし、計画の文言と実装が違う点、既存のmatrixの穴など、人が判断する所見が11件ある（下の「見つかった事項」F1–F11）。**人が判断する** |
| server・worker・console・推論workerのRSS合計は`lite`の目標（2 GiB）内か | **この測定の範囲では内**：各成分のpeakの合計 883.2 MiB（0.862 GiB、目標の43.1%）。全成分が同時に生きて、pipelineを実行している間のpeakの合計は 767.1 MiB。記録の`verdict`は、未測定の項目があるので`partial_not_all_measured`で、目標との比較（`comparison.result`=`within_target`）は範囲（`scope`）つきで別に書いてある。**ただしfixtureの規模で、Factoryの全processではない**（MLflow・router・supervisorは起動していない）。実データ・実modelでの合計は未測定。超過ではないので予算改定の提案は無い。範囲外の見積りと限界は「資源の実測」に書く |
| 6ケースの新経路での学習・studyは再現するか | **一致**：6ケースのstage出力はDVCの記録した基準と一致（J04のtestを再実行、6件通過）。同じfixtureをTemporalで2回（別project）実行して全出力が一致、1つのparamsを変えると`train`と`predict_dev`だけが不一致。パラメータ探索は`tune report --reproduce`で一致（exit 0）、別のseedでは`not_reproducible`（exit 2）。**不一致の例**（記録を改竄したledger）はN03のtestの範囲で、再実行して通過 |

## 環境

| 項目 | 値 |
|---|---|
| 日付 | 2026-11-22（日） |
| machine | Apple M5 Max（Mac17,7）、arm64、論理CPU 18（performance 6）、RAM 128 GiB（`sysctl hw.memsize`＝`psutil`と同じ）、macOS 27.0.1、Python 3.12.9 |
| Temporal | `temporal` 1.6.1（Server 1.30.1、UI 2.45.3、Homebrew）。loopbackの空きport |
| load average | 測定中の1分値は14.7〜32.3（共有された機械。他の作業・仮想機械が動いていた）。RSSは時間より安定する。時間は目安であり判断に使わない |
| 固定した依存 | `uv run --frozen`（lockは変えていない） |

RAMは128 GiBで、liteの目標機（8 GiB）ではない。RSSはprocess単位の値でRAMの大きさに依存しないが、8 GiBの機械で他のアプリと同居したときのswapは測っていない。

## 読み方と限界

- **x86_64（Intel Mac）は`not_measured`**（実機が無い）。**MPSは`not_measured`**（測った経路はCPUのみ）。長時間（時間単位）のRSS・DBの増加は`not_measured`（最長でも分単位）。
- 故障は**processのレベルで注入**した（server・workerへのSIGKILL、DBファイルの書換え、HTTPの不正な要求）。パケットの欠落や、OSの電源断は試していない。「応答の喪失」は、作業を永続化した後にworkerが一度だけ例外を出すことで模擬した（本物の通信の欠落ではない）。
- worker死亡後のheartbeat timeout（60秒）は待たず、人の判断（terminate）で終わらせた。`failed/worker_lost`という型付きの終わり方はJ03のtestの範囲である。
- 資源の測定は**fixtureのpipeline**（5 stageの小さな学習）と**toyの候補**（anomalyのiforest）である。6ケースの実modelの学習は、fixtureのデータ量で別に測った（下の表）。実データ量でのRSSは未測定。
- 生のSMS・画像・顧客履歴・評価ラベルは使っていない（canaryの文字列は合成）。
- 検査の構造上の脆さ：資源の検査（`tests/integration/test_q05_m7_resources.py`）は、故障注入のmodule（`tests/scenarios/test_q05_m7_failures.py`）の補助関数と、N02・N03の検査moduleのhelperを`importlib`でfile pathから読み込む。それらのfileの名前・関数が変わると、この検査も壊れる（`tests`はpackageではないため。共有moduleへの移動は、Q05のpathの外になるので行っていない）。
- X24は孤児の`sleep`を14秒にしている。`factory reconcile`が孤児を`adopted`にするには、孤児がまだ生きている必要があり、余裕は約9秒である。非常に遅い機械では足りなくなりうる。
- 推論workerは通常の`serving.worker`である。V04のjob経路（`--jobs on`）は未測定。

## 1 故障注入 X23–X30

`tests/scenarios/test_q05_m7_failures.py`。各testは、tmp dirの下に私有のprojectと自分のTemporal serverを持ち（空きport、7233・8233は使わない）、tmp dirを名指しするprocessを監視する見張り（watchdog）を別sessionで起動する。**pytestがSIGKILLで死んでも、見張りが残りのprocessを消す**（確認済み、下の「process漏れの検査」）。各finalizerはworker・serverを止め、tmp dirの下にprocessが残れば**testを失敗**させる。`temporal`が無ければ失敗する（skipしない）。xgboost・lightgbm・torchはpytestのprocessでimportしない。

| ID | 注入 | 観察された事実（検査している内容） | 回復の所在 |
|---|---|---|---|
| X23a | server停止中に開始 | `temporal run`は理由`temporal_not_running`で拒否（exit 1、hangしない）。`temporal reconcile`も拒否（exit 1）。`factory reconcile`は「not checked」と言い、`consistent=`を出さない。clientの接続は30秒以内に例外。台帳にjobもpipelineのeventも無い。同じDB・同じportで再起動すると、同じrequestが完走し、`training_runs`=1、jobは5件 | 再起動で自動 |
| X23b | stage実行中にserverを`kill -9` | 停止中の開始は`RPCError`（成功を装わない）。`factory reconcile`は「not checked」。学習のjobは0件のまま、台帳は無傷（integrity_check・hash連鎖）。同じDBで再起動すると（旧recordは`recovered_from_pid`で置換）workflowは`RUNNING`のまま履歴が残り、workerは自分で再接続し、`train`のゲートを開けると完走。`train`のjobは1件、台帳へのeventは7件が1回ずつ。reconcileは`consistent` | 再起動で自動 |
| X23c | serverを`kill -9`し、停止中に学習が終わり、workerのclientが完了の配送を諦めるまで停止を続ける（**本物の挙動**） | `train`のjobは台帳で`succeeded`（1件）。workerのlogに`Network error while completing activity`が出る（待つ条件はこのlog）。stage activityは再試行されない（`maximum_attempts=1`）ので、再起動後もworkflowは`RUNNING`のままで、heartbeat timeout（60秒）の後に型付きの`failed/worker_lost`（`failed_stage`=`train`）で終わる。reconcileは`worker_lost`（原因`heartbeat_timeout_after_worker_loss`）。学習は二重にならない（`train`のjobは1件）。再開（`worker_lost`の終わりは`retry_failed`なしで新attempt）で、validate・split・features・trainが`hit`、`training_runs`=0、predict_devだけ実行 | 再開（controllerの判断。自動ではない） |
| X24 | stage実行中にworkerを`kill -9`（子processは残す） | Temporalはstageをretryしない（5秒待っても`RUNNING`）。reconcileは`worker_lost`（原因`worker_not_alive`・`orphan_subprocess`）。`factory reconcile`は孤児を`adopted`にして終了まで監督し、最後に`lost`と記録する。置換workerを起動しても学習は増えない。人がterminateし、再試行（`--retry-failed`）は`owner_dead`で拒否され`train`のjobは1件のまま。人が孤児を止め`clear_marker`（監査付き）した後の再試行で、validate・split・featuresは`hit`、`train`は1回だけ走る | **人**（terminateと、markerの解除） |
| X25 | stage中にworkerと子processを全て`kill -9` | `factory reconcile`は`lost`にする（`failure_class=lost`）。**予算の保留は`reserved`のまま保持される**（F1）。人が理由つきで解放する。半端な出力（`model.json.partial`）は隔離されず残るが、cacheの記録には入らない。markerは`owner_dead`で、人が解除する。再開でvalidate・split・featuresは再実行されず（jobは各1件）、`train`が1回だけ追加（合計2件：`lost`と`succeeded`） | **人**（保留の解放、markerの解除） |
| X26a | stageの結果が失われる（作業は永続化済み） | runは`failed`（成功にならない）。`train`のjobは`succeeded`が1件、cacheの記録がある。再試行で`train`は**cache hit**になり、`training_runs`=0、jobは1件のまま | controllerの判断（`retry_failed`）で自動 |
| X26b | 台帳への写し（mirror）の応答が失われる（`stage:train`と`finished`の2通り） | 同じ`activity_id`が`attempt`=1と2で配送され、台帳のeventは7件（started 1、stage 5、finished 1）が1回ずつ（`idempotency_key`が7つ全て異なる）、outboxも7行。学習は1回 | 自動（冪等なoutbox） |
| X27 | 同じworkflow idを二重に送信 | 同時の2つの同一requestは同じworkflow・同じrun。`request_id`・`attempt`が違っても同じ（メタデータ）。別の内容を同じidで送ると`PipelineConflict`（`http_status`=409、`request_conflict`、内容を本文に出さない）で、何も起動しない。workflowの実行は1件、`WorkflowExecutionStarted`は1件、jobは5件、学習は1回。終了後の再送は`existing_finished` | 自動（409は呼び出し側へ） |
| X28a | Temporalの永続DBの破損・欠落 | **破損**（先頭100バイトを書換え）：`start_server`は理由コード（`server_exited`または`start_timeout`）で失敗し、serverは残らず、recordも残らない。ファイルは空のDBに置換されず修復もされない。`factory reconcile`は「not checked」。**バックアップを戻すと**（人の操作）履歴が戻り`consistent`。**欠落**（終了済みのrun）：空のserverが起動し、`workflow status`は`workflow_not_found`、reconcileは差異を出さない（F3）。**欠落**（実行中のrun）：reconcileは`ledger_ahead`（原因`workflow_missing`、exit 1）。同じrequestを再実行すると全stageが`hit`、`training_runs`=0、jobは5件のまま（台帳とstage cacheが学習の事実を保持）。**失われたTemporalの履歴そのものは人が戻す** | **人**（履歴の復元） |
| X28b | Optunaのstudy DBの破損・欠落 | **破損**（試行の途中で停止した探索を再開）：loopは`halted`（exit 1）、`reason=step_error`・`error=StudyRefusal`、`errors.log`に`corrupt_db`（F4）。ファイルは修復・置換されず、台帳の試行数は変わらず、新しい試行は始まらない。**試行を一つも持たない依頼**では、型付きの`study_refused`・`corrupt_db`。**欠落**：失われた試行は`study_trial_missing`のeventとして明示され（黙って飛ばさない）、試行の上限は**台帳**の数で守られる（study側の数が0に戻っても上限は超えない） | **人**（`halted`の後） |
| X29 | 生データ・巨大なpayload・自由文のfield | 生の行（`text`・`label`）、自由文のfield、画像らしいblob、2 MBの値、bytesはいずれも送信前に`PayloadRefused`で拒否（理由コード）され、workflowは作られない。例外・traceback・worker log・server log・台帳のeventにcanaryも値の断片も無い。**外部のclient**（既定のconverter）が生の本文を送ると、workerは復号を拒否して何も起動せず（jobは0件、stage processは無い）、reconcileは`workflow_task_failing`と分類し、人がterminateする。**その本文は外部clientが書いたので、Temporal serverの履歴には残る**（工場の外で起きたこと） | **人**（terminate） |
| X30 | 実consoleへ不正なtoken・CSRF・Origin・script | 誤ったtokenは401でcookieなし。Origin無し（`origin_required`）・他のOrigin（`cross_origin`）・`Sec-Fetch-Site: cross-site`（`cross_site`）・rebindingのHost（`bad_host`）・CSRF無し／誤り（`csrf_invalid`）・未認証（`not_authenticated`）は各403/401で、kill switch・jobs・permitsは不変。別人のtokenは403、16 KiB超は413（`payload_too_large`）、読取り専用の役割は403（`read_only_role`）。`<script>…`を含むreasonは本文のまま保存され（バイト一致）、全応答はJSONで`nosniff`・CSP（`unsafe-inline`なし）が付き、HTMLとして反映されない。`factory resume`でswitchが戻る。consoleのlogにtoken・canaryは無い。ブラウザでの非実行はY07の範囲 | 自動（拒否） |

検査の強さ：変異検査で、(1) 台帳のmirrorの重複排除を外した版、(2) stage cacheのmarkerを無視する版、(3) workflow idの衝突検査を外した版に対して、X26b・X24・X27が失敗した（それぞれ`workflow_finished`の重複、`owner_dead`のはずが`succeeded`、`PipelineConflict`が出ない）。変異は作業領域の複製で行い、本体のsrcは変えていない。

## 2 資源の実測

`tests/integration/test_q05_m7_resources.py`。実processを起動し、process木のRSS（根のprocessと子孫の合計、0.25秒間隔、`bench.phases.RssSampler`）を測った。**合計は各成分のpeakの和**（peakは別々の時刻なので、同時に出る値の上界）で、`concurrent_peak`は全成分が同時に生きている間の合計のpeakである。

| 成分 | idle RSS (MiB) | peak RSS (MiB) | 負荷 |
|---|---|---|---|
| Temporal server（`temporal server start-dev`） | 125.8 | 144.1 | 5 stageのpipelineを1回 |
| pipelineのworker（stage processを含む） | 123.7 | 246.2 | 同上（fixtureのstageは小さい） |
| console（`factory console serve`） | 111.7 | 236.1 | ログインして主要な読取り4経路を30回（120回） |
| 推論worker（`serving.worker`、toyのiforest候補） | 253.1 | 256.8 | 予測40回（warm-up 5回は除く）。cold loadは2.9秒（共有機械） |
| **各peakの和** | — | **883.2 MiB（0.862 GiB）** | `lite`の目標 2048 MiB（2 GiB）の43.1% |
| 全成分が同時に生きている間の合計のpeak | — | 767.1 MiB | 同時のidleは614.3 MiB |

4回の実行（うち1回が上の記録）で、各成分のidleは±2%、peakは±5%に収まった。和は866.1〜889.5 MiB、`concurrent_peak`は764.8〜772.0 MiB。

**測定の限界（記録の`sampling`にも書いてある）**：RSSは0.25秒ごとの標本で、それより短いspikeは見逃す。したがって各peakは真のpeakの**下限**である。独立の確認として、全成分が生きている間にOS（psutil）から各process木を直接読み直した値（`os_reread_rss_bytes`）を記録し、検証器が標本の値（idleの0.3倍からpeakの1.5倍）と照合する。この読み直しも1回の時点の値で、peakの検証にはならない。

profileごとの比較（和 883.2 MiB）：`lite`（2 GiB）内、`standard`（6 GiB）内、`extended`（10 GiB）内。**どのprofileでも超過しなかったので、予算の改定を人に求める所見は無い。** 超過した場合は`finding_for_human`（予算の決定は人）が記録に入り、検査の検証器がその文言を要求する（超過を模したscale版の記録で検査している。それは測定値として扱わない）。

保存量（`.factory`、実体の大きさ、`lite`の上限3 GiB）：

| project | `.factory` | 備考 |
|---|---|---|
| pipelineのproject（pipeline 1回の後） | 1,521,861 bytes（1.45 MiB） | うち`temporal`（server DB・log）701,615 bytes、`work`45,000 bytes |
| consoleのfixture project | 8,595,664 bytes（8.2 MiB） | |
| 推論workerのproject | 6,029,027 bytes（5.7 MiB） | |
| `temporal.db`だけ | 700,416 bytes | 1 workflow＝約11 events（Z01の測定）、この規模では小さい |

いずれも上限内（実行後の小さなprojectの値で、長期の増加は未測定）。

### 6ケースのstage（fixtureデータ）のRSS

6ケースのfixture projectを、新経路（`pipelines.runner.run`：Temporal）で学習した（作業領域の測定script、testではない）。各caseは1回、`exit_code`=0、`state`=succeeded、`training_runs`=1。peakは、`train.json`の`resources`（stage自身の測定）と、serverとstageの合計を外からsampleした値。

| case | 実行時間 (s) | server＋stageのpeak (MiB) | うちstage (MiB) | modelごとのstage peak (MiB) |
|---|---|---|---|---|
| anomaly | 13.8 | 495.2 | 354.9 | baseline 324.7、iforest 354.8 |
| fraud | 13.3 | 487.3 | 344.9 | baseline 339.8、hgb 344.9、logreg 341.9 |
| forecast | 10.0 | 492.8 | 352.7 | baseline 333.5、hgb 352.6 |
| recommendation | 8.2 | 451.2 | 307.3 | baseline 242.0、item-cosine 243.8、svd-32 308.0 |
| vision | 23.4 | 840.3 | 700.0 | baseline 556.2、cnn 583.8、mobilenet 699.9 |
| nlp | 26.5 | 857.3 | 713.0 | minilm 712.7、tfidf 432.6 |

**導出した見積り（測定ではない。別々の実行の値を足したもの）**：最大のstage（nlpのminilm、713.0 MiB）を学習中に、server（peak 144.1）・worker待機（idle 123.7）・console（peak 236.1）・推論worker（peak 256.8）が同時にあるとすると、合計1,474 MiB（約1.44 GiB。144.1＋123.7＋713.0＋236.1＋256.8）。目標2 GiBとの差574 MiB（約0.56 GiB）に、**測っていない**MLflow・router・supervisorなどが入る。この差で足りるかは分からない。実データの量では、stageのRSSはさらに大きい可能性がある。→人の判断（下の「人の決定」）。

### 未測定（`not_measured`）

記録（`tests/scenarios/q05-record/m7-resources.json`）の`not_measured_items`に、理由とともに入っている。

| 項目 | 理由 |
|---|---|
| `--jobs on`の推論worker（V04） | routerとTemporalのjob queueが要る。通常のworkerまでを測った |
| MLflow server | この測定では起動していない |
| router・supervisor | 同上 |
| x86_64（Intel） | 実機が無い |
| MPS | 測った経路はCPUのみ |
| 時間単位のRSS・DBの増加 | 最長でも分単位 |
| 6ケースの実modelでの学習の資源（実データ量） | fixtureのデータ量で測った。実データでは`pipeline run`していない（M5の実状態に触れない規則） |

## 3 再現（新経路）

| 問い | 方法 | 結果（一致と不一致を別に） |
|---|---|---|
| 6ケースのstage出力はDVCの記録と一致するか | `tests/integration/test_j04_dvc_equivalence.py -k s1_temporal_stage_outputs`（6ケース、各stageの全出力のdigestを、廃止前に記録したDVCの値と照合。JSONは正確なpathで除いて比較） | **一致**：6件通過（exit 0）。基準は再生成できない（DVCは廃止済み）ので、不一致は原因を説明する必要がある。不一致は無かった |
| 同じprojectをTemporalで2回学習して一致するか | Q05のtest：fixtureを別projectで2回（実server・実worker）。stage cacheの記録のdigestのうちJSON以外（`features`・`model`・`predictions`のdirectory）を比較 | **一致**：全出力が一致（4件） |
| 1つのparamsを変えると不一致が出るか | 同じ方法で`train.scale`を1.0→1.7 | **不一致**：`train:.factory/work/fixture/model`と`predict_dev:.factory/work/fixture/predictions`だけ（validate・split・featuresは一致のまま）。不一致が見えること自体を検査している |
| 探索（study）の再現 | `tune report --reproduce`と同じ`rpt.report_command`（N03の実装）を実探索のloop（台帳・Optuna・評価器は実物、trialの実行だけ代用）に実行 | **一致**：exit 0、`space_digest_verified`=True、dev値は`OPTIMISTIC`と表示 |
| 別のseedでの探索の再現 | 同上、`seeds=[999]` | **`not_reproducible`**：exit 2（一致とは扱わない） |
| 記録が改竄されたledgerの探索 | N03のtest（`tests/integration/test_n03_tuning_evidence.py`、19件）を再実行 | **不一致**（exit 1）を含めて19件通過（exit 0） |

制約：上の一致は同じ機械・同じ環境での値である。別の機械・別のlibrary版での一致は測っていない。fixtureのprojectでの測定で、実データ（`.factory/data`の実取得物）では学習していない。

## 見つかった事項（人が読む）

どれも、計画（[m7.md](../plan/m7.md)）の文言と実装の違い、またはtestでは直せないものである。Q05は実装の挙動を**そのまま**検査し、基準・policy・予算には触れていない。

- **F1（X25：予算）**：m7.mdは「予算を精算する」と書くが、W04の規則は、`lost`のjobの保留を`reserved`のまま保持する（使用量が不明）。人が理由つきで`Budget.release`するまでscopeに数えられ続ける。testは「保持され、人が解放すると`released`」を検査する。CLIの解放操作は無い（APIのみ）。精算の経路を足すかは人の判断。
- **F2（X24：`factory reconcile`が長く止まる）**：controllerの`reconcile`は、生きた孤児のstage processを`adopted`にして、終了まで監督する。300秒眠る孤児では、CLIは120秒でも戻らなかった（最初の実行でtimeout）。本物の学習の孤児なら、profileの上限（lite：10分）まで`factory reconcile`が止まる。J03の「report only」はworkflowの比較の部分だけに当てはまる。孤児を待たない`reconcile`が要るかは人の判断。testは孤児を14秒に短くしている（孤児が`reconcile`の前に終わると`adopted`の行が出ず、testは失敗する。余裕は`kill`から`reconcile`までの約3〜5秒との差で、非常に遅い機械では足りなくなりうる）。待ちの長さはprofileの上限（lite：10分）で押さえられている。
- **F3（X28：Temporalの履歴の欠落）**：台帳が「終了した」と記録したworkflowについて、Temporal側の履歴が失われても、`reconcile`は差異を出さない（`ledger_ahead`は台帳が「未終了」のworkflowだけ）。`workflow status`が`workflow_not_found`を返すことで分かる。実行中だったrunは`ledger_ahead: workflow_missing`になる。module docstringは「knows a workflow Temporal does not」と一般的に書いている。
- **F4（X28：study DBの破損）**：途中で止まった探索を、破損したstudy DBのまま再開すると、`halted`の理由は`step_error`（`error=StudyRefusal`）で、`corrupt_db`は`errors.log`にだけある。原因は、`controller._study_of`が`StudyRefusal`を握りつぶして`None`を返し、その後の`settle_orphan_trial`が同じ拒否を投げて一般の`step_error`になる経路である（codeを読んだ事実。製品codeは変えていない）。試行を一つも持たない依頼では型付きの`study_refused`・`corrupt_db`が結果に出る。どちらも拒否・非修復・上限維持は同じで、理由コードの出方だけが違う。
- **F5（既存のQ01 crash matrixの穴、対処済み）**：`test_every_crash_point_has_a_recovery_test`が、N02の3点（`experiment_after_ask`・`experiment_after_point`・`experiment_before_tell`）に対して失敗していた。N02のtestはcrash pointを同一processの模擬で検査し、matrixはprocessのkillを要求する。Q05で`tests/scenarios/test_q05_n02_crash_points.py`を足した：別process（`python -I`）で実`ExperimentLoop`（trialの実行だけN02の代用）を`FACTORY_CRASH_AT`で各点でkill（exit 137）し、再開して、中断なしの実行と状態・点・typed record・値が等しいこと、試行は3件で二重も欠落も無いこと、台帳の連鎖が通ることを検査する。pipelineの実行は代用なので、Temporalの上の実trialでのkillは未検査。
- **F6（pydanticの検証エラーが入力値を含みうる）**：`ValidationError.errors()`は`input`（本文）を含む。`PayloadModel`（`hide_input_in_errors`を設定する唯一の場所は`orchestration/payloads.py`）の`str()`は含まないが、他のmodelの`str(ValidationError)`は`input_value`を含みうる。レビューの指摘では、`FreezeRefused`を投げる箇所が7つあり、`errors.log`は`format_exception`を使うので、入力値がlogに入りうる（私は`hide_input_in_errors`の設定箇所がpayloads.pyだけであることだけを確認した。他の箇所の漏れは調べていない）。X29のtestは`PayloadModel`の`str()`と`safe_validate`を検査している。製品codeは変えていない。
- **F8（X25：残った半端な出力）**：SIGKILLされたstageは出力を隔離できない。次の再開で、stageの自分の一時file名（`model.json.partial`）の古いfileは、原子的なrenameで消費される。**stageと無関係な名前の古いfile（`leftover.q05.partial`）は、消されも隔離もされず、model directoryの中に残り、記録された（検証される）directory digestに入る**（testが、digestにそのfileが入ることを、fileを退避した時のdigestとの違いで検査している）。つまり、検証済みの出力が、そのstageの出力だけとは限らない。製品codeは変えていない。
- **F9（X28：Temporal DBの破損の報告）**：破損したDBでのserverの起動失敗は、一般の`server_exited`または`start_timeout`で報告される。起動の前にDBを`quick_check`する経路は無い（m7.mdは「破損を検出して拒否する」と書く）。拒否・非修復・serverが残らないことは検査済みだが、理由の区別（破損か、portか、別の失敗か）は、log（`server.log`）を人が読まないと分からない。
- **F10（再現の手段）**：6ケースの資源（上の表）を取った測定scriptは作業領域にだけあり、リポジトリには無い。要点（この通りに実行すれば再現できる）：各caseで`mlops_factory.testing.<case>.make_project(dir)`でfixtureのprojectを作り、`mlops_factory.pipelines.runner.run(root, case)`（新経路。Temporal serverを自分で起動して止める）を実行する間に、外のthreadから`psutil.process_iter()`を0.2秒ごとに回し、command lineかcwdにprojectのdirを含むprocessのRSSを合計してpeakを取る。stage自身の値は、`<root>/.factory/work/<case>/model/*/train.json`の`resources.peak_rss_mib`。
- **F11（X23：serverの停止がactivityの完了の配送に重なると、run全体が`failed/worker_lost`になる。本物の挙動）**：`make verify`で1回だけ、X23bのtestが`failed`で失敗した。原因は**testの待ち条件の競合**と**本物の挙動**の両方である。ログ（`.factory/evidence/Q05/logs/…-pytest.log`と、そのtestのtmp dirの`worker-0.log`・台帳）で確認した事実：`features`のjobが台帳で`succeeded`になった（09:14:18.58）直後にtestがserverを`kill -9`した。その時点でworkerは`features`のactivityの完了をserverへ配送中で、`respond_activity_task_completed`が4回再試行（約6秒）した後、`Network error while completing activity`で**諦めた**（stage activityは`maximum_attempts=1`なので再配送されない）。workflowは`features`の結果を知らないまま`RUNNING`となり、ちょうど60秒後（09:15:18.98）にheartbeat timeoutで`failed/worker_lost`（台帳に`workflow_finished`）。`train`のjobは一度も作られず、学習の二重実行は無かった。testの欠陥は、「`features`のjobが`succeeded`」を待っただけで、「activityの完了が配送された」ことを待っていなかった点である。単独で2回実行したときは、`kill`が配送の窓に当たらなかった。修正：killの前に、(1) `validate`・`split`・`features`の3つのstageのmirror eventが台帳に入った（=完了が配送された）、(2) `train`のactivityをworkerが拾った（Temporalの`pending_activities`が`last_started_time`を持つ）、の2つを観測してから注入する。killからrestartまでの停止の長さも測り、40秒未満であることを検査する（60秒のheartbeat timeoutと混ざらないように）。**本物の挙動は別のtest（X23c）として、決定的に再現して検査している**：停止中に学習を終わらせ、workerのlogで完了の配送の断念を観測してから再起動する。server停止がactivityの完了の配送に重なり、停止がworkerのclientの再試行より長く続くと、そのrunは`failed/worker_lost`で終わり、人またはcontrollerが再開する必要がある。再開すればstage cacheで学習は二重にならない。製品codeは変えていない。

  F11の修正の後、8個の空回しprocessを加えた過負荷（load average 約30）での3回連続の実行で、別の2つの失敗が出た。**どちらもtestの余裕不足**で、製品の不具合ではない：(a) `temporal --version`（runtimeの上限20秒）が、4 workerの同時の最初の起動で時間切れになり、`temporal_version_unreadable`でsetupが失敗した（バイナリの欠落とは別の理由。このコードだけ数回再試行し、他の理由はすぐ失敗にする）、(b) CLIを呼ぶ子processの上限60秒が足りなかった（300秒へ）。待ちの上限（server起動180秒、worker 180秒、processの消滅60秒、CLI 300秒、各`until` 180秒）を負荷に耐える値にした。
- **F7（Temporalの孤立server）**：pid 6211（port 60998、J04の作業領域）とpid 12736（port 63920、`u06-s5-*`）が、Q05の開始前から残っている。Q05のtestは触れておらず、数も変わっていない。停止するかは人が決める。**（2026-11-22の最後の確認では、この2件はprocess表から消えていた。Q05の作業が止めたものではない。誰かが止めたと思われるが、確認していない。）**

## process漏れの検査

- 各testのfinalizerが、tmp dirの下に残ったprocessがあればtestを失敗させる。
- 見張りの検査：X24のtestの最中（server・worker・孤児の`sleep`が生きている間）にpytestのprocessを`kill -9`した。8秒後、`q05_worker.py`・`temporal server`（そのtestのもの）・`testing.procs`は全て消えていた。見張り自身も残っていなかった。
- 最後の実行の前後（`pgrep -fl "temporal|q05_worker|testing.procs|console serve|serving.worker|orchestration.worker"`）：増えたprocessなし。前後とも残っていたのはF7の2件だけ。

## 実行したコマンドと終了コード

| # | コマンド | 結果 |
|---|---|---|
| 1 | 資源の記録（意図して書く）：`FACTORY_NO_NETWORK=1 Q05_RECORD_DIR=tests/scenarios/q05-record uv run --frozen pytest -n 4 tests/integration/test_q05_m7_resources.py` | 終了0。6 passed、78.89秒。記録は`tests/scenarios/q05-record/m7-resources.json`（`measured_at` 2026-11-22T18:10:18+0900）。`-n 4`でも記録は1つのworkerだけが作り、他は読む（file lock） |
| 1b | `FACTORY_NO_NETWORK=1 uv run --frozen pytest -n 4 tests/scenarios/test_q05_m7_failures.py tests/integration/test_q05_m7_resources.py tests/scenarios/test_q05_n02_crash_points.py` | 終了0。22 passed（故障注入13、資源6、crash point 3）。安定性：続けて3回実行し、8個のCPUを使い切るprocessを同時に走らせた状態（load average 22〜35、18論理CPU）で、3回とも終了0・22 passed（238.2秒、175.2秒、123.7秒）。実行の前後でprocessの増加なし |
| 1c | `make verify TASK=Q05`で1回失敗（F11）→修正後、上の1bの3回連続 | F11を参照 |
| 2 | `uv run --frozen ruff check` / `ruff format --check`（Q05の3ファイル） | 終了0 |
| 3 | `uv run --frozen mypy src/mlops_factory` | 終了0。Success: no issues found in 464 source files |
| 4 | `pytest -n 4 tests/integration/test_j04_dvc_equivalence.py -k s1_temporal_stage_outputs` | 終了0。6 passed、37.95秒 |
| 5 | `pytest -n 4 tests/integration/test_n03_tuning_evidence.py` | 終了0。19 passed、15.06秒 |
| 6 | `pytest -n 4 tests/scenarios --deselect tests/scenarios/test_q05_m7_failures.py tests/integration/test_bench.py tests/integration/test_q04_report.py` | 終了1。84 passed、2 skipped（X16の`isolated`、既存）、2 failed：F5と、catalogの更新が要る`test_every_failure_scenario_maps_to_runnable_tests`（下の「統合に必要な変更」） |
| 7 | 6ケースのTemporal経路の学習の資源（作業領域の測定script、`pipelines.runner.run`） | 6件とも`exit_code`=0。値は上の表。scriptは作業領域にあり、リポジトリのtestでは実行しない |
| 9 | `pytest -n 3 tests/scenarios/test_q05_n02_crash_points.py`（F5） | 終了0。3 passed、15.24秒 |
| 10 | `pytest -q tests/unit/test_fixtures.py tests/scenarios/test_q01_crash_matrix.py`（catalog等の統合後） | 終了0。18 passed（matrixの`gaps == []`） |
| 8 | 変異検査（作業領域の複製のsrc、`PYTHONPATH`で差し替え） | 3件とも検査が失敗（X26b、X24、X27） |

## 統合に必要な変更（主セッション）

`docs/dev/plan/failure-scenarios.md`に、X23–X30の行を足した。次の2つが入るまで、`tests/unit/test_fixtures.py::test_scenario_catalog_covers_failure_table`と`tests/scenarios/test_q01_crash_matrix.py::test_every_failure_scenario_maps_to_runnable_tests`は失敗する（表が30件、catalogが22件）。

1. `tests/scenarios/catalog.yaml`の末尾に、X23–X30（`owner_task: Q05`、`tier: scenario`、各testのnode id）を足す。
2. `tests/unit/test_fixtures.py`の`== 22`を`== 30`にする。

`src/mlops_factory/harness/failures.py`の`RECORDED`は、実際に起きた失敗とその修正の登録であり、シナリオ表ではない。X23–X30の追加は要らない（F1–F11は修正済みの失敗ではなく、人の判断を待つ所見である）。

## 人の決定（Q05が決めていないこと）

- Factoryのprocess群のRSS目標（lite 2 GiB）に対して、MLflow・router・supervisor・API、実データの量での学習を含めた合計を測るか。今回の測定は、4成分の和が目標の43.1%であることと、導出した約1.44 GiBの見積りまでである。
- F1（lostのjobの保留の精算）、F2（孤児を待たない`reconcile`）、F3（履歴の欠落の検出の範囲）、F4（理由コードの出方）、F6（検証エラーが入力値を含みうる箇所）、F8（古い半端なfileを検証済み出力に入れない）、F9（Temporal DBの破損の理由の区別）の扱い。
- F5：N02のcrash pointをprocessのkillで検査するか。
- F7：孤立したTemporal serverの停止。
