# M7の結果（2026-11-22）

M7（[ADR-0067](../adr/0067-m7-plan.md)）の結果の記録。**測ったものだけを測定値と書く。** 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`で、この文書はそれを写す。Gitには何もコミットされていない（作業木の変更のまま。evidenceの`git_dirty`はすべて`true`）。

> **2026-11-26の注記（M9）：** この表のコンソール系task（Y01〜Y11など）の検査数と所要秒は、M9のログイン廃止に伴う試験の書き直しの後、`factory task sweep`で再検証した**後の値**である（`tasks/evidence/<ID>.json`が正本）。Y01〜Y07の検査数は完了時（2026-11-22）の値と異なる。完了時の値は残していない（evidenceは再検証のたびに上書きされる）。

## 結論

| 問い | 結果 |
|---|---|
| M7の28 taskは完了したか | **28件すべてdone（証拠あり）。** K05（文書の整備）はこの文書の初版の時点ではtodoだったが、その後doneにした。T07（全件回帰）は2026-11-23の2回目の`make verify TASK=T07`が終了コード0（1036秒、pytest 927.1秒、`factory check` 102.0秒、S1 2315/2315・S2 1495/1495・S3 87/87・S4 46/46）で、`factory task done T07`で記録した。1回目（終了コード2、1044秒）は`one_thread()`のOpenMPコントローラのキャッシュの不具合で1件失敗し、修正して再実行した（下の4章）。状態の正本は`tasks/T07.yaml` |
| パイプラインはTemporalで動くか | はい（dev server、loopback）。6ケースの`pipeline run`の経路はTemporal。DVCは退役（J04）。6ケースのバイナリ出力56件がDVCの記録と一致した（fixture） |
| 表形式モデル（XGBoost・LightGBM）は動くか | fraudとforecastにdev評価できる候補を追加した（M02・M03）。native保存。**受入評価は実行していない** |
| 推論backendは契約どおりか | `candidate.v2`が`inference_backend`を記録し、M5の候補（v1、`legacy`）は予測digestが変わらない。serving frameworkは採らなかった |
| 探索（Optuna）は動くか | 逐次の探索がanomalyとforecastで動く。探索の再現は同じseedで一致、別のseedで不一致を正しく報告する（Q05） |
| コンソールは動くか | FastAPI（`127.0.0.1:8300`）とTypeScript frontend。`console-check`（exit 0）と`console-e2e`（chromium r1254、PASS） |
| 故障注入（X23–X30）で状態は壊れないか | 13件の注入で、学習の二重起動は無く、台帳は無傷。回復できないものは人へ戻る。ただし人が判断する所見が11件（F1–F11）ある |
| 資源は目標内か | 測った成分（Temporal server・pipeline worker・console・推論worker）の各peakの和は883.2 MiB（lite目標2 GiBの43.1％）。**MLflow・router・supervisorは未測定。目標内と断定しない** |

## 1. task ごとの状態

| task | 内容 | 状態 | 証拠（`tasks/evidence/<ID>.json`） | 主な実行 |
|---|---|---|---|---|
| Z01 | 依存と実行条件の実測（スパイク） | done | pass、S1〜S5 各32/32 | pytest（`tests/integration/test_z01_spike.py`） |
| H09 | M7の土台（分類・snapshot・doctor・命令の割当て） | done | pass、S1 98/98、S2 86/86、S3 86/86、S4 10/10 | pytest |
| C03 | 契約の新版（candidate.v2・experiment v2・pipeline.spec・trial.v2） | done | pass、S1 17/17、S2 243/243、S3 243/243 | pytest（v1不変を検査） |
| M01 | tabular group（XGBoost・LightGBM）と保存・読込 | done | pass、S1 13/13、S2 113/113、S3 113/113、S4 13/13 | pytest |
| M02 | fraudにXGBoost・LightGBMの候補 | done | pass、S1 66/66、S2 23/23、S3 23/23 | pytest（受入データを読まない） |
| M03 | forecastにLightGBM・XGBoostの候補 | done | pass、S1 51/51、S2 16/16、S3 16/16 | pytest（受入データを読まない） |
| V01 | 推論backendの契約と選定表 | done | pass、S1〜S3 各87/87 | pytest |
| V02 | 表形式・推薦・sklearnのbackend | done | pass、S1 39/39、S2 39/39、S3 42/42 | pytest |
| V03 | 画像・NLPのbackend（測定で選ぶ） | done | pass、S1 22/22、S2 22/22、S3 35/35 | pytest（ONNX変換はlock環境で未実行） |
| V04 | 非同期推論API（job方式） | done | pass、S1 12/12、S2 12/12、S3 71/71 | pytest |
| J01 | Temporalのローカル実行基盤 | done | pass、S1 67/67、S2 9/9、S3 9/9、S4 67/67 | pytest |
| J02 | workflow契約・stage activity・stage cache | done | pass、S1 34/34、S2 133/133、S3 34/34 | pytest |
| J03 | ケースworkflowと台帳の整合 | done | pass、S1〜S3 各12/12、S4 98/98 | pytest |
| J04 | pipelineの切替とDVCの退役（同値の検査） | done | pass、S1 27/27、S2 27/27、S3 44/44 | pytest（`test_j04_dvc_equivalence.py`、`test_j04_switchover.py`） |
| J05 | バッチ推論のworkflow | done | pass、S1 22/22、S2 22/22、S3 98/98 | pytest |
| N01 | Optunaの探索基盤 | done | pass、S1 188/188、S2 188/188、S3 45/45、S4 45/45 | pytest |
| N02 | 実験loopへのOptuna統合 | done | pass、S1 28/28、S2 24/24、S3 24/24 | pytest |
| N03 | 探索の証拠・再現・過学習の限界 | done | pass、S1 25/25、S2 19/19、S3 25/25 | pytest |
| Y01 | コンソールのbackend基盤（認証・Origin/CSRF・OpenAPI） | done | pass、S1 82/82、S2 82/82、S3 125/125、S4 125/125 | pytest |
| Y02 | コンソールの読取りAPI | done | pass、S1 19/19、S2 19/19、S3 54/54 | pytest |
| Y03 | TypeScript frontendの基盤 | done | pass、S1 109/109、S2 29/29、S3 109/109。`console-check` exit 0 | pytest、`factory console-check` |
| Y04 | コンソールの画面（モデル〜台帳） | done | pass、S1 8/8、S2 58/58、S3 58/58。`console-check` exit 0 | pytest、`factory console-check` |
| Y05 | コンソールの画面（pipeline・探索・job） | done | pass、S1〜S3 各26/26。`console-check` exit 0 | pytest、`factory console-check` |
| Y06 | コンソールの操作と監査 | done | pass、S1 27/27、S2 27/27、S3 35/35。`console-check` exit 0 | pytest、`factory console-check` |
| Y07 | 実ブラウザ検査・security検査・手順書 | done | pass、S1 21/21、S2 24/24（evidenceに記録されたシナリオはS1・S2）。`console-check` exit 0、`console-e2e` exit 0 | pytest、`factory console-check`、`factory console-e2e` |
| Q05 | 故障注入・資源の実測・再現 | done | pass、S1 13/13、S2 6/6 | pytest（`tests/scenarios/test_q05_m7_failures.py`、`tests/integration/test_q05_m7_resources.py`） |
| K05 | M7の文書の整備 | done（この文書の初版の時点ではtodo） | [K05](../../../tasks/evidence/K05.json) | この文書、ADR、利用者向け手順、引継ぎ |
| T07 | M7の全件回帰 | done（2026-11-23の2回目で通過。1回目は失敗） | [T07](../../../tasks/evidence/T07.json) | 2回目：終了コード0、1036秒。1回目：終了コード2（pytest 3940 passed・1 failed）。詳細は4章 |

M7のevidence（この表の時点の26件。K05とT07は後でdoneにした）の`status`はすべて`pass`、`reasons`は空。`protected_mismatch`は空。evidenceの`git_dirty`はすべて`true`（未コミットの作業木で実行）。

## 2. 測定した値（出所つき）

| 項目 | 値 | 出所 |
|---|---|---|
| 機械 | Apple M5 Max、RAM 128 GiB、macOS 27.0.1、18論理CPU（共有された機械） | [m7-spike](m7-spike.md) 環境、[m7-measurements](m7-measurements.md) 環境 |
| Temporal CLI | 1.6.1（Server 1.30.1、UI 2.45.3）。最新の1.10.1は測っていない | m7-spike S1-01、S1-29 |
| Temporal dev serverのidle RSS | 118.5〜121.4 MiB（5回） | m7-spike S1-12 |
| Temporal dev serverの起動（ready） | 0.17〜0.20 s（9回）。別の再現で1.55 s・1.59 sも観測 | m7-spike S1-08 |
| 小さなworkflow 200件 | 6.92 sで全件正しく完了 | m7-spike S1-14 |
| 永続DBの大きさ（workflow 200件＋kill試験の後） | 9,375,744 bytes。1 workflowは約11 events | S1-16、S1-23 |
| payloadの上限 | 1,000,000 bytesは受理、3,000,000 bytesは拒否（閾値の正確な値は未測定） | S1-22 |
| 資源（Q05）：各成分のpeak RSS | Temporal server 144.1 MiB、pipeline worker 246.2 MiB、console 236.1 MiB、推論worker 256.8 MiB | [m7-measurements](m7-measurements.md) 2 |
| 資源（Q05）：各peakの和 | **883.2 MiB（0.862 GiB、lite目標2048 MiBの43.1％）**。全成分が同時に生きているときのpeakの合計は767.1 MiB | 同上 |
| 資源（Q05）の限界 | 標本は0.25 s間隔（peakは下限）。MLflow・router・supervisorは起動していない。fixtureの規模 | 同上 |
| 6ケースの学習のRSS（fixture） | server＋stageのpeakは451〜857 MiB（nlpのminilmが最大、stage単体713.0 MiB） | 同上の表 |
| 導出した見積り（測定ではない） | nlpの学習中のpeakとして約1.44 GiB。目標2 GiBとの差約0.56 GiBの中に、MLflow等が入るかは分からない | 同上 |
| 保存量（`.factory`、pipeline 1回の後） | 1,521,861 bytes（1.45 MiB） | 同上 |
| DVCとTemporalの同値（6ケース） | 出力ファイル計132件のうち、バイナリ56件がDVC同士・DVC対Temporalで一致。JSONは除外項目（run id・時刻・資源など）を除いて一致 | [m7-j04-equivalence](m7-j04-equivalence.md) 測定1 |
| 変更時に再実行されるstage | 多くは一致。`features`のparamsと特徴の値の変更で`predict_dev`が余分に再実行。出力削除時は再訓練（DVCは復元）。古い出力を残す差は見つからず | 同上 測定2 |
| M5の候補（v1） | 12件すべて`verify_candidate`で`ok`（廃止の前と後） | 同上 測定3 |
| Optuna | 5.1.0。逐次TPE（seed 11、15 trial）は別process2回で系列が完全一致。storageは13 table、BLOB列なし | [m7-spike](m7-spike.md) S2-01、S2-31、S2-32 |
| 探索の再現 | 同seed：一致（exit 0）。seed 999：`not_reproducible`（exit 2） | [m7-measurements](m7-measurements.md) 3 |
| 表形式の推論（native、batch-1 p50） | XGBoost `inplace_predict` 0.033 ms、LightGBM 0.023 ms（いずれも乱数の入力、共有機械） | [m7-serving-selection](m7-serving-selection.md) 2 |
| 推論の一致（ONNX対native） | 最大絶対差 1.0e-07〜3.8e-07（LogReg 1.8e-07、IsolationForest 2.2e-07、XGBoost 2.1e-07、LightGBM 1.0e-07、CNN 3.8e-07、MiniLM 2.1e-07）。推薦の行列は1.5e-05 | 同上 |
| console-e2e | PASS。chromium r1254、Playwright 1.65.0、Node 22.14.0。flow・agent・attack・scanの各specが通った | Y07の`console-e2e`のlog（`.factory/evidence/Y07/logs/`） |
| npm audit | 0件（2026-11-20、286 packages） | `console/AUDIT.md` |
| console RSS（Q05） | idle 111.7 MiB、peak 236.1 MiB（120回の読取り） | [m7-measurements](m7-measurements.md) 2 |

## 3. 実装した範囲

- Temporal dev server（loopback、`factory temporal start｜stop｜status｜worker｜run｜reconcile｜workflow`）。
- `CasePipelineWorkflow`とstage activity（`maximum_attempts=1`）、stage cache、`factory pipeline run`のTemporal経路、DVCの退役（`dvc`をpyprojectから除外、`dvc.yaml`・`dvc.lock`を削除）。
- バッチ推論のworkflow（`factory batch submit`）、非同期job API（`/v1/jobs`、`--jobs on`のserving workerだけ）。
- Optunaの探索（`factory tune run｜status｜records｜report`）。anomalyとforecastだけ。
- dependency group `tabular`（xgboost・lightgbm）、fraudとforecastの表形式候補、native保存。
- `InferenceBackend`の契約、`candidate.v2`の`inference_backend`、M5の候補の`legacy`経路。
- 管理コンソール：`factory console serve`（`127.0.0.1:8300`）、TypeScript frontend、認証・CSRF・Origin・CSP、読取りの画面、既存policyを通す操作、監査、`console-check`、`console-e2e`。

## 4. 実装しなかった範囲・計画との違い

- **T07（全件回帰）は2026-11-23に通った（2回目）。** 1回目（機械の負荷が低いとき単独。終了コード2、1044秒）は、pytest 3940 passed・1 failed（`tests/integration/test_fraud.py::test_one_thread_limits_restore_in_any_order`、`assert [1, 2] == [1, 1]`。単独実行では通る）、S2 1492/1493だった。
  - **原因（再現済み）：** `cases/fraud/models.py`の`_controller()`が`ThreadpoolController()`を最初の1回だけ作って使い回していた。M7で入れたLightGBM・XGBoostのlibompが後から読まれると制限の対象外になり、`OneThread`が適用されない（sklearn側は1、lightgbm側は18のまま）。製品コードの不具合で、`cases/forecast/hgb.py`の`_limited()`にも同じ構造があった。`recommendation`・`vision`・`batch`は`threadpool_limits`を毎回呼ぶので対象外。
  - **修正：** 最初の利用ごとに新しい`ThreadpoolController()`を作る（fraudは`OneThread.__enter__`、forecastは`_limited()`）。費用は実測で約0.25〜0.31 ms／回。推論のhot path（`SklearnBackend.predict`、`HGBScorer.score`、`hgb.predict`）でも約0.3 msの固定費だが、HGBの1行predict_probaは制限なし3.44 ms・制限内0.49 msで、制限がOpenMPのスピンを抑えるためむしろ速い。回帰試験は`tests/integration/test_m02_fraud_boosters.py`と`tests/integration/test_m03_forecast_boosters.py`に1件ずつ（fresh interpreter。修正前に2件とも失敗、修正後に通る。booster読込み後のOpenMP runtimeが2つ未満なら理由つきでskip）。
  - **手続き：** M02・M03はdoneで`factory task claim`が拒否されたため、claimなしで保護path外の`cases/fraud/**`・`cases/forecast/**`と試験だけを編集した（Sonnetの修正役）。`tasks/*.yaml`のstatusは手で変えていない。独立レビュー（Sonnetのreviewer、読取り専用）は重大な指摘なし。
  - **限界（コードは変えていない）：** (1) `hgb._limited()`は参照カウントがなく、`__enter__`・`__exit__`を手動で重ねて逆順exitすると制限が漏れる（現在の呼出しは`with`のみ。使い回すなら`OneThread`か同じ参照カウントが要る）。(2) `with one_thread()`の最中に初めて読まれるOpenMP runtimeは対象外（現在その経路は無く、boosterは`n_jobs`・`nthread`・`num_threads`を明示する）。
  - **2回目（修正後、編集が止まった状態で単独）：** 終了コード0、1036秒。evidence `.factory/evidence/T07/verify-20261122T235152216652Z-d73d7927.json`（status=pass）。期限（`harness/tasks.py`の`verify(timeout=1800)`）は変えていない。前夜の5回が期限に収まらなかったのは機械の負荷が高かったため（別プロジェクトがCPUを占有。load average 16〜22）で、今回の2回はload average 約4〜7で1040秒前後だった。負荷が高ければ再び収まらない可能性が残る。
- **serving frameworkは採らなかった。** BentoML・MLServer・Triton・Ray Serve・TorchServe・KServeは測定していない。採らない理由は設計上の判断（[m7-serving-selection](m7-serving-selection.md) 4章）。
- **nativeを既定にした。** ONNXは遅延・RSSで勝つ族があるが、既定は変えなかった（設計判断。同 3.2）。
- **candidate.v2の由来（workflow idとstage cache key）を持つのはfraudとforecastのbooster候補だけ。** fraudの`baseline`・`logreg`・`hgb`とforecastの`baseline`・`hgb`、ほかの4ケースは`candidate.v1`（`dvc_lock=None`）で固定される。
- **`factory candidate freeze --model xgboost|lightgbm`（fraud・forecast）は`provenance_missing`で拒否される。** CLIが`freeze_candidate`へ`pipeline`（workflowの由来）を渡さないため（`cli/main.py`の`candidate_freeze`、`cases/<case>/candidate.py`を読んで確認。CLIの実行はしていない）。booster候補の固定は、Pythonの`freeze_candidate(..., pipeline=pipeline_provenance(root, case))`だけで、M02・M03のtestが実行している。CLIの配線は人が決める。
- 探索はanomalyとforecastだけ（他は`case_not_supported`、終了64。N02のintegration test `tests/integration/test_n02_tuning_loop.py`で確認）。計画（ADR-0069 9）にあった、他の4ケースへの決定的な探索は**未実装**。並列trialは無い。prunerは使っていない（ADR-0069 10は未実装）。
- **`factory pipeline run`は1回に1ケース**（`--case all`は使えない。`pipeline status`・`pipeline cancel`は作っていない）。
- **コンソールのreview操作は保留と却下だけ**。計画（ADR-0071 5、設計17）の「訂正・承認」は実装していない（ラベルの訂正・付与は従来のreview画面 :8200）。
- **retentionの削除（`lifecycle ttl`）はTemporal経路のstage出力・cacheを探さない**（DVC cacheとMLflow artifactだけ。M7で足していない）。
- TF-IDF＋LogRegのbackendは未測定のため`legacy`のまま。
- Temporal UIとgRPCの埋込み・読取りは無い（設計どおり。Y05は台帳の記録に基づく）。
- x86_64（Intel Mac）とMPSは未測定。Firefox・WebKitも未確認。
- 長時間（時間単位）のRSS・DB増加は未測定（最長でも分単位）。

## 5. 限界（測定の条件）

- 測定は共有された1台のMacで行った。時間の値は目安（測定中のload averageは14.7〜32.3）。RSSは時間より安定。**時間の差は約3倍以上だけを判断に使う。**
- Temporal dev serverは単一プロセスの検証用で、本番向けではない（HA・耐障害性は無い）。
- 故障注入は、processのレベルで注入した（server・workerへのSIGKILL、DBファイルの書換え、HTTPの不正な要求）。パケット欠落・OSの電源断は試していない。「応答の喪失」は、作業を永続化した後にworkerが一度例外を出すことで模擬した。
- 資源の測定はfixtureのpipelineと、toyの候補（anomalyのiforest）。実データ（`.factory/data`）では学習していない。
- 再現の一致は、同じ機械・同じ環境での値。別の機械・別のlibrary版では測っていない。
- 生のSMS・画像・顧客履歴・評価ラベルは使っていない（canaryは合成）。学習データはfixture。
- **M7は新しい受入評価を実行していない。** 受入データ（holdout）を読んでいない。

## 6. 未解決の所見（人が判断する・直す）

[m7-measurements](m7-measurements.md)の所見（F1–F11）と、K05の引継ぎの未解決を、ここに写す。

| ID | 所見 | 扱い |
|---|---|---|
| F1 | `lost`のjobの予算の保留は`reserved`のまま残り、人が理由つきで`Budget.release`するまで数え続ける。CLIの解放操作は無い（APIのみ）。計画の「精算」と違う | 人が決める（精算の経路を足すか） |
| F2 | 生きた孤児のstage processを`factory reconcile`が終了まで監督する。profileの上限（lite 10分）まで止まりうる | 人が決める（孤児を待たないreconcileを足すか） |
| F3 | 台帳が「終了」と記録したworkflowについて、Temporal側の履歴が失われても`reconcile`は差異を出さない | 検出の範囲を人が決める |
| F4 | 破損したstudy DBで途中の探索を再開すると、理由コードは`step_error`（`errors.log`に`corrupt_db`）。試行が無い依頼では`study_refused`・`corrupt_db` | 拒否と非修復は同じ。理由コードの統一は未実施 |
| F5 | N02のcrash pointは、同一processの模擬で検査されていた。Q05で別processのkillによる検査を足した。Temporalの上のtrialでのkillは未検査 | 追加の検査の要否は人が判断 |
| F6 | pydanticの`ValidationError`が入力値を含みうる箇所がある（`PayloadModel`だけは隠す） | 他の箇所の漏れは未調査 |
| F7 | 孤立したTemporal serverが2件残っていた（pid 6211、pid 12736）。2026-11-22の最後の確認では消えていた。工場の作業（Q05）が止めたものではない。誰が止めたかは確認していない | 確認済みではない |
| F8 | SIGKILLされたstageが残した、stageと無関係な古い`.partial`ファイルは、消されず隔離もされず、検証されるdirectory digestに入る | 検証済み出力の定義を人が判断 |
| F9 | Temporal DBの破損は、起動前の検査が無く、`server_exited`・`start_timeout`として報告される（理由の区別はserver.logを読む必要がある） | 未実施 |
| F10 | 6ケースの資源の測定scriptは作業領域にあり、リポジトリには無い（手順はF10の記述のとおり） | 再現の手段が不足 |
| F11 | X23bの試験が1回失敗した（完了の配送とserver停止の競合）。試験の待ち条件を直した。X23cで本物の挙動（`failed/worker_lost`）を決定的に検査 | 本物の挙動。再開は人またはcontrollerが行う |

その他の既知の事項（K05の引継ぎ・調査による。確認した内容は括弧内）：

- **M5の候補はcodeに固定されている。** M7でcodeを変えたため、sandboxの受入を今実行すると`candidate_code_changed`になる（人が決める。再固定＝新候補、各ケースのholdout枠は約8件残る、または固定したcodeの復元）。M5では6ケースの受入評価を実行済み（すべて`inconclusive`、ADR-0065）で、M7は新しい受入評価を実行していない。
- **J04の同値の差異**：predict_devは超集合（特徴のparams・値の変更でDVCは再利用、stage cacheは再実行）。削除した出力はcacheから復元せず再訓練（測定はanomalyだけ）。loopのper-code run cacheは無くなった。caseごとのlockがDVCのrepo全体のlockを置き換えた。stage子processはliteのthread上限に従う。`pipeline run`の初回は全stageを再実行する。
- **J04の基準は再生成できない。** 基準のdigestは2026-11-21にDVCを実行して得た値で、DVCは廃止したため。この基準の値は`tests/integration/test_j04_dvc_equivalence.py`に記録されている。
- **candidate.v2の由来**：上の4章を参照。
- **contract_digestsの記録**：fraudのbooster候補の`contract_digests`は、`contracts/cases/<case>/experiment.yaml`（v1）の値を記録する（`cases/fraud/candidate.py`の`contract_digests`を読んで確認。実行はしていない）。v2の契約を参照するかは人が決める。
- **`assets/audit-exceptions.yaml`**：保護pathで、古いdiskcacheの項目（`via dvc -> dvc-data -> diskcache`、期限2027-02-14）が残る。diskcacheはuv.lockから消えている。整理は人の判断。
- **`src/mlops_factory/cases/anomaly/candidate.py`の13〜14行**：コメントが`dvc repro`・`dvc.lock`のまま（claim外のため未修正）。
- **ADR-0013・`docs/design/03-stack.md`・CLAUDE.md §3**はまだDVCを記述している（オーケストレータが更新する）。
- **`stderr_tail`**：失敗したstageの`job.log`の末尾（最大1200文字）が入る。生の行がlogに出ない保証はコードで検査していない（`test_nlp_text_never_leaks`は検査した範囲だけ）。
- **実験loopの試行**：`--retry-failed`と`--release-stale-markers`を常に渡す（`loops/experiment/workspace.py`で確認）。無限retryの禁止はcontrollerの規則に依存し、controller側の検査は未確認。
- **resume**：policy操作の`stop`として決めた（引継ぎ）。
- **ONNX converter**：lockしていない。V03の変換テストはlocked環境で未実行。
- **J05のjob key**：一度変わる（引継ぎ）。
- **stage trainingはexclusive leaseを取らない**（引継ぎ）。同時1件の規則は、pipeline全体のcase lockとloopの規則で守る。
- **x86_64とMPSは未測定**。
- **Y07の実ブラウザ**：headless chromium r1254、Playwright 1.65.0、macOS arm64だけ。Firefox・WebKit・Intel Macは未確認。
- **consoleのnpm記録**：`console/AUDIT.md`は286 packages（2026-11-20）。現在の`package-lock.json`の`packages`欄は290件（ルートを含む）。README等の数値は古い可能性がある。再作成は`make console-audit`（ネットワークを使う人の作業）。
- **N02**：study上限は、refusedを含めて抽選のたびに数える（label `study_cap`）。RSS上限は探索loopだけに掛かり、共有pageを二重に数える。
- **N03**：候補と探索の対応は、request idとrun idだけで結ぶ（対応が結べない可能性がある）。再現は記録されたdev値をreplayするもので、再学習はしない。
- **Y05**：「実行中」は台帳の記録に基づく（liveness未確認）。TemporalはgRPCで読んでいない。
- **Q05の資源測定**：各peakは0.25 s標本の下限。各peakの和（883.2 MiB）は、peakが別々の時刻に出るため同時の値の上界。全成分が同時に生きている間のpeakの合計は767.1 MiB。

## 7. 人の決定が未了の事項

| 事項 | 現状 | 決定の入口 |
|---|---|---|
| M5の候補のcode固定 | 候補はcodeに固定。M7のcode変更で受入はsandboxで`candidate_code_changed`になる | 再固定（新候補）か、codeの復元か |
| Factoryプロセス群のRSS目標（lite 2 GiB） | 測った4成分の和は43.1％。MLflow・router・supervisorは未測定なので、Factory全体が目標内かは分からない（測った範囲で超過は無い） | 残りの成分を測るか、目標を改定するか |
| Optunaのためのprofileの試行上限（lite 3、standard 8、extended 12） | 変えていない。liteでは探索の効果は限られる | 上げるかどうか |
| serving frameworkを採らないことの確認 | 測定していない設計判断 | 人の確認 |
| 評価閾値・損失仮定（M5から） | 未決。M7では決めていない。6ケースの受入は`inconclusive`のまま | 人が閾値を決める |
| consoleのnpm audit記録 | 2026-11-20の記録。package数の表記が古い | `make console-audit`（ネットワーク使用の人の作業） |
| DVCの廃止 | 実施済み（J04）。廃止前の`dvc.lock`の値はm7-j04-equivalenceに記録。バックアップは作業領域（`J04-impl/dvc-retired-backup.tgz`） | 確認のみ |
| 孤立したTemporal server（F7） | 2026-11-22の最後の確認で消えていた | 確認 |
| F1（lostの保留の解放）、F2（孤児を待つreconcile） | 未決 | 上の6章 |

## 8. 次の操作

1. （完了）K05の検証と`factory task done K05`。
2. （完了）T07（全件回帰）。2026-11-23に通過。回帰の後に`tasks/**`・`status.md`・`handoff/`・`report/`以外を編集したら、回帰を再実行する（ADR-0064）。
3. 人の決定（7章）。
