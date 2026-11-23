# ADR-0068: パイプラインの定義と実行をTemporalにする

- 状態：実装済み（一部）（2026-11-22）。J01–J05、V04、Q05はdone。**T07（全件回帰）は2026-11-23に通過した（終了コード0、1036秒）。状態の正本は`tasks/T07.yaml`、結果は`tasks/evidence/T07.json`**。切替後のDVCは退役済み（J04）
- 関連：[ADR-0067](0067-m7-plan.md)、ADR-0003（依存の固定）、ADR-0005（保護path）、ADR-0033、[state-machines.md](../plan/state-machines.md)、[07-serving](../../design/07-serving.md)
- 仕様：[15-orchestration-and-tuning](../../design/15-orchestration-and-tuning.md)

## 背景

現在はDVCが、(1)工程の依存（DAG）、(2)変わった工程だけの再実行、(3)実行、を担う。取消・再開・時間制限・資源監督は、Factory controller（SQLite台帳）と`control/executor`の監督付きsubprocessが担う。この構成では、(a)工程の途中状態が台帳とDVCに分かれ、(b)長時間のバッチ推論や非同期推論の進行を表すものが別の仕組み（バッチの`job.py`）になっている。

Temporalは、workflowの実行履歴を永続し、worker死亡後に続きから再開し、取消・待機・timeoutを共通の仕組みで扱う。依頼は、この役割をパイプラインの定義と実行に使うこと。

## 決定

1. **workflowとactivityに分ける。** workflowは工程の順序・分岐・待機だけを決定的に書く（時刻・乱数・I/Oを書かない）。stageの処理は`activity`で、既存の`pipelines/stage.py`の関数を、既存の監督付きsubprocess（wall time・RSS・取消・成果物の隔離）で実行する。
2. **定義は宣言（データ）にする。** `pipelines/<case>/pipeline.yaml`（`pipeline.spec.v1`、C03）にstage・依存・params・cache keyを書き、汎用の`CasePipelineWorkflow`が解釈する。stageの追加でworkflowのコードを増やさない。`dvc.yaml`・`dvc.lock`は廃止する（J04）。
3. **「変わった工程だけ再実行」はstage cacheで置き換える。** cache key = code digest（stageのdeps）・params digest・入力digest。同じkeyなら再実行せず、cache hitとして記録し、**新しい学習として報告しない**。粒度は旧DVCと同じ（J02-S1、J04-S1で同値を検査する）。
4. **正本の分担。** 予算・承認・状態遷移・permitはSQLite台帳が正本。Temporalは実行の履歴と進行。activityの結果は冪等なoutbox経由で台帳へ書く。`factory reconcile`が、台帳のjobとworkflowの状態を突合する。
5. **retryの責任を重複させない。** 学習・評価・配備のactivityは`maximum_attempts=1`で自動retryしない。応答喪失の後に学習を自動で二重起動しない（W03・W04の規則）。再試行は台帳のcontrollerが予算と状態遷移で決める。Temporalのretry policyは、冪等な読取り・待機に限る。
6. **冪等キー。** workflow idは、case・入力・paramsのdigestから作る。同じidの再送は同じworkflowを返し、内容が違えば409相当で拒否する（08-harness-loopsの規則）。
7. **payloadは参照とdigestだけ。** Temporalは入出力・例外をevent historyに保存する。そこに生のSMS・画像・顧客履歴・評価ラベル・秘密を載せない。型（Pydantic）で許す項目を固定し、例外メッセージにも本文を出さない（J02-S2）。巨大なpayloadは拒否する。
8. **実行基盤はローカルのdev server。** `temporal`の固定版binaryを`setup`で取得して（許可domain・checksum・license・revisionを台帳へ）、`127.0.0.1`だけで起動し、永続DBを`.factory/temporal/`に置く。Docker・外部DB・clusterは使わない。dev serverは**本番向けではない**ことを限界として明記する（単一Macの検証用）。
9. **停止の伝播。** `make stop`（kill switch）はworkflowを取消し、activityのsubprocess群にSIGTERM→猶予→SIGKILLを届け、成果物を隔離し、予算を精算する。`resume`で続きから再開し、cache hitのstageは再実行しない。
10. **非同期推論とバッチ推論もworkflowにする。** バッチ（J05）はchunkごとのactivity。非同期job API（V04）は、`router`を通して推論するactivity（release・割付・durable記録・起動モデル数の規則を保つ）。

## 却下した案

| 案 | 却下の理由 |
|---|---|
| DVCを残し、Temporalは外側のloopだけ | 依頼は「パイプラインの定義と実行」。DAGが2つになり、再実行の判定が二重になる |
| 台帳をTemporalへ移す | 予算・承認・permitの監査は台帳（保護path）にある。M5の証拠と整合し続ける必要がある。Temporalの履歴は保持期間があり、監査の正本にしない |
| Docker（Postgres付き）のTemporal | 資源が大きく、Mac上のRSS目標に収まらない見込み。dev serverで足りるかはZ01で実測する |
| 自動retryを許す | 学習の二重起動と予算の二重消費を招く（W03・W04）。再試行はcontrollerの責任 |
| workflowに処理を書く | workflowは決定的であるべきで、重い処理・I/Oはactivity。sandboxとreplayを壊す |

## 影響

- **候補の由来が変わる。** 新しい経路で固定する候補は`candidate.v2`（C03）で、由来にworkflow idとstage cache keyを持つ。M5の`candidate.v1`（`dvc_lock`を持つ）は変えず、`factory candidate verify`で通り続ける。
- **次の`pipeline run`は全stageを再実行する**（cache keyの体系が変わるため）。J04の引継ぎに書く。
- **資源。** Temporal serverとworkerが加わる。Z01・J01・Q05で実測し、profileの目標を超える場合は予算の改定を人の決定として報告する。
- **依存。** `temporalio`（SDK）をcoreに足し、`dvc`を外す（J04）。版はZ01で確認してから`uv.lock`へ固定する。
- **テスト。** workflowはreplay検査と、fixtureのlocal server上の統合検査。取得済みbinaryが無い環境では、理由つきのnonzeroで失敗する（スキップを成功にしない）。

## 検証して確かめる未確認事項（Z01）

dev serverの起動時間・idleと負荷時のRSS、`--db-filename`での永続と`kill -9`後の回復、loopback限定の起動、Python SDKのsandboxで工場のmoduleをimportできるか（import時間）、event historyの大きさの上限と、バッチの行数・chunk数での余裕。**これらは設計時点で測定していない。**

## 限界

dev serverは単一プロセスの検証用で、HA・耐障害性は無い。Macのスリープ中は進まない。履歴のSQLiteを同一OSユーザーが編集できる（`native`の限界、10-security）。Temporalの履歴は監査の正本ではない。

## 結果（2026-11-22）

### task の状態

| task | 状態 | 主な出所 |
|---|---|---|
| J01（Temporal dev serverの起動・停止・診断） | done | `tasks/evidence/J01.json`（S1〜S4 pass） |
| J02（workflow契約・stage activity・stage cache） | done | `tasks/evidence/J02.json` |
| J03（ケースpipeline workflowと台帳の整合） | done | `tasks/evidence/J03.json` |
| J04（pipelineの切替とDVCの退役） | done | `tasks/evidence/J04.json`、[m7-j04-equivalence](../report/m7-j04-equivalence.md) |
| J05（バッチ推論のworkflow） | done | `tasks/evidence/J05.json` |
| V04（非同期推論job API） | done | `tasks/evidence/V04.json` |
| Q05（故障注入X23–X30・資源・再現） | done | `tasks/evidence/Q05.json`、[m7-measurements](../report/m7-measurements.md) |

### 実装した範囲

- `factory temporal start｜stop｜status｜worker｜run｜reconcile｜workflow`。dev serverはloopbackだけで起動し、永続DBは`.factory/temporal/temporal.db`。
- `factory pipeline run`は、Temporalのworkflow（`CasePipelineWorkflow`）で6ケースのpipelineを実行する。`pipelines/<case>/pipeline.yaml`が定義の正本。`dvc.yaml`・`dvc.lock`・`.dvc/`は廃止し、`dvc`をpyprojectから外した。
- stage cache（code・params・入力のdigestのkey）。cache hitは新しい学習として報告しない。
- activityは`maximum_attempts=1`（学習は自動retryしない）。payloadは参照とdigestだけ（X29で拒否を確認）。
- `factory batch submit`（workflow）と、`/v1/jobs`（`--jobs on`で起動したserving workerだけ）。

### 測定した値

| 項目 | 値 | 出所 |
|---|---|---|
| temporal CLI | 1.6.1（Server 1.30.1、UI 2.45.3）。取得元と版はspike S1-01〜S1-07 | [m7-spike](../report/m7-spike.md) |
| dev serverの起動（ready） | 0.17〜0.20 s（9回）。別の再現では1.55 s・1.59 sの例もある | S1-08 |
| 負荷（小さなworkflow 200件） | 6.92 sで全件の結果が正しい | S1-14 |
| kill -9後の回復 | 同じDBで再起動、停止前のworkflowが見える。ただし最後の1〜4件の完了は20秒以内に終わらない例がある（原因は未調査） | S1-19〜S1-21 |
| payloadの上限 | 1,000,000 bytesは受理、3,000,000 bytesはserverが拒否（正確な閾値は未測定） | S1-22 |
| 1 workflowのevent数 | 11（activity 1回の最小workflow） | S1-23 |
| 6ケースの新経路の出力 | DVCの記録と一致（バイナリ56件） | J04の測定1 |
| 故障注入X23–X30 | 13件の故障注入（X23は3通り、X26のmirrorは2通り）が通った。変異検査で3件とも検出 | Q05、[m7-measurements](../report/m7-measurements.md) 1 |

### 計画との違い

- 資源：server＋worker＋console＋推論workerの各peakの和は883.2 MiB。MLflow・router・supervisorは測っていない。
- 同値：「変わったstageだけ再実行」の粒度は、DVCより再実行が多い方向に違う（上の測定値の節）。出力を消した場合は再訓練になる。
- X24の回復：孤児processが生きている間の`factory reconcile`は、孤児の終了まで監督する（F2）。
- X23c：server停止中に学習が終わり、完了の配送を諦めた場合、runは`failed/worker_lost`で終わり、人またはcontrollerの再開が要る（自動ではない）。stage cacheで学習は二重にならない。

### 実装しなかった範囲・未解決の所見（[m7-measurements](../report/m7-measurements.md)の F1–F11）

- **F1**：`lost`のjobの予算の保留は`reserved`のまま残り、人が理由つきで`Budget.release`しない限り数え続ける。CLIの解放操作は無い（APIのみ）。
- **F2**：生きた孤児のstage processを`factory reconcile`が終了まで待つ。profileの上限（lite 10分）まで止まりうる。
- **F3**：台帳が「終了」と記録したworkflowについて、Temporal側の履歴が失われても`reconcile`は差異を出さない。
- **F4**：破損したstudy DBで再開すると、理由コードは`step_error`（`errors.log`に`corrupt_db`）。
- **F6**：pydanticの検証エラーが入力値を含みうる箇所がある。`PayloadModel`だけは隠している。
- **F8**：SIGKILLされたstageが残した、stage無関係の古い`.partial`ファイルは、消されず隔離もされず、検証されるdirectory digestに入る。
- **F9**：Temporal DBの破損は、起動前の検査が無く、一般の`server_exited`・`start_timeout`として報告される。
- **owner_deadの印**：解除するCLIは無い。実験loopの再試行（controller）だけが監査付きで解除する。
- Temporal UI・gRPCの埋込みは無い（設計どおり）。x86_64と長時間（時間単位）のRSS・DB増加は未測定。
- 旧DVCの`dvc.lock`のdigestは記録した（廃止の前）。M5の候補（v1）は変えていない。

## 履歴

- 2026-11-20：提案。
- 2026-11-22：結果を記録（K05）。J01–J05・V04・Q05はdone、当時T07は未実施（2026-11-23に通過）。
