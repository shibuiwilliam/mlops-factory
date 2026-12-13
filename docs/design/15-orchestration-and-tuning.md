# パイプラインの実行（Temporal）とパラメータ探索（Optuna）

> 2026-11-20に追加（M7、[ADR-0067](../dev/adr/0067-m7-plan.md)・[ADR-0068](../dev/adr/0068-temporal-orchestration.md)・[ADR-0069](../dev/adr/0069-optuna-tuning.md)）。**2026-11-22時点で実装済み**（J01–J05・V04・N01–N03・Q05）。パイプラインの実行はTemporalで、DVCは退役した（J04）。[03-stack](03-stack.md)の現行の欄は、構成文書の整理の後に更新する。この文書は実装された仕様であり、実装していない範囲は末尾の「7 実装状況」に書く。測定していない値は書かない。

## 1. 役割の分担

| 担当 | 責務 | 正本 |
|---|---|---|
| Temporal（workflow・activity） | 工程の順序・待機・取消・再開、実行の履歴 | 実行の履歴（監査の正本ではない） |
| Factory controller（SQLite台帳） | 予算・承認・permit・状態遷移・outbox | **台帳** |
| stage cache | 変わった工程だけを再実行する判定 | 台帳と`.factory/work`のmanifest |
| MLflow | 実験とRegistry | MLflow（専用SQLite） |
| Optuna | 範囲内の点の選択 | 作業用のstudy（正本は台帳の型付きJSON） |

再試行の責任を重複させない。学習・評価・配備のactivityは自動retryしない。

## 2. パイプラインの定義

- `pipelines/<case>/pipeline.yaml`（`pipeline.spec.v1`）が、stage（validate・split・features・train・predict_dev）、依存、params、cache keyの入力を宣言する。汎用の`CasePipelineWorkflow`が解釈する。
- stageの処理は既存の`pipelines/stage.py`。activityが監督付きsubprocess（wall time・RSS・取消・成果物の隔離）で実行する。学習は同時1件。
- **cache key** = stageのcode digest・params digest・入力digest。同じkeyならcache hitとして記録し、新しい学習として報告しない。粒度は旧DVCとほぼ同じだが、完全には同じでない（特徴のparams・値の変更で`predict_dev`を余分に再実行し、出力を消したときは復元せず再訓練する。7章）。

## 3. 冪等性・状態・停止

- workflow id = case・入力・paramsのdigestから作る冪等キー。同じidの再送は同じworkflowを返し、内容が違えば409相当。学習を二重に起動しない。
- activityの結果は冪等なoutbox経由で台帳へ書く。`factory reconcile`が、台帳のjobとworkflowの状態を突合し、原因別に分類する。学習を自動で再起動しない。
- `make stop`はworkflowを取消し、subprocess群にSIGTERM→猶予→SIGKILLを届け、成果物を隔離し、予算を精算する（stopで取り消したjobの保留）。worker・子processが死んで`lost`になったjobの保留は`reserved`のまま残り、人が解放するまで数える（所見F1）。`resume`は続きから再開し、cache hitのstageを再実行しない。
- workflowは決定的に書く（時刻・乱数・I/Oを書かない）。replay検査を持つ。

## 4. payloadとセキュリティ

workflow・activityの入出力・例外は、参照とdigestだけ。生のSMS・画像・顧客履歴・評価ラベル・秘密を載せない。型で許す項目を固定し、巨大なpayloadは拒否する。dev serverは`127.0.0.1`だけで起動し、永続DBは`.factory/temporal/`に置く。固定版のbinaryは`setup`で取得し、checksum・license・revisionを資産台帳へ記録する。dev serverは本番向けではなく、HA・耐障害性は無い。

## 5. バッチ・非同期の推論

バッチ推論（J05）はchunkごとのactivity。chunk checkpoint・行ID・manifestの原子的確定は[07-serving](07-serving.md)のとおり。非同期推論（V04）は、routerを通して推論するactivityで、release・割付・durable記録・起動モデル最大2の規則を保つ。

## 6. パラメータ探索（Optuna）

- 探索空間は、各caseの`TUNABLES`（`loops/experiment/scope.py`）の範囲の内側。人が所有する値・禁止列・目的変数・ラベル・IDは入れられない。範囲を広げるには契約の新しい版が要る。
- 目的関数は、学習データ内の検証分割での主指標（評価器が再計算）。受入データに触れない。
- trial 1回 = 学習1件 = profileの試行上限（lite 3・standard 8・extended 12）の消費。上限は探索のために変えない。停止（改善停滞3回・上限・取消）はcontrollerが決める。
- samplerとseedは契約で固定する。逐次実行のときだけtrial系列の再現を検査する。
- studyは専用のSQLite（`.factory/tuning/`）に置く作業用で、pickleを使わない。結果は型付きJSONで台帳へ書く。
- trialは候補ではない。探索の後に候補を1件固定し、受入は1候補1回・1要求2候補・同一holdout累計10候補の規則のまま。探索はholdoutを消費しない。
- **多数のtrialから選んだdev値は楽観的**である。Model Cardと画面に常に明記し、dev値を成果として単独で報告しない。受入評価の結果でだけ効果を判断する。

## 7 実装状況（2026-11-22）

- 実装済み：Temporal dev server（loopbackのみ、永続DB、`factory temporal start｜stop｜status`）、`CasePipelineWorkflow`とstage activity（`maximum_attempts=1`）、stage cache、`factory pipeline run`のTemporal経路、DVCの退役（`dvc.yaml`・`dvc.lock`・`.dvc/`の削除）、バッチのworkflow（`factory batch submit`）、`/v1/jobs`（`--jobs on`）、Optunaの探索（`factory tune run｜status｜records｜report`）。
- 未実装・限界：探索の対象はanomaly_demoとforecast_demoだけ（他のケースは`case_not_supported`、終了64）。並列trialは無い。candidate.v2の由来（workflow idとstage cache key）を持つのはfraud_demoとforecast_demoのbooster候補だけで、他の候補は`candidate.v1`（`dvc_lock=None`）。出力を消したstageは、DVCのように復元せず再訓練する。owner_deadの印を解除するCLIは無い（実験loopのcontrollerだけが監査付きで解除する）。Temporal DBの破損を起動前に検査する経路は無い。
- 所見：[m7-measurements](../dev/report/m7-measurements.md)のF1–F11は、人が判断するものとして未解決（lostの予算保留の解放、孤児を待つreconcile、履歴欠落の検出の範囲など）。
