# 要求とタスクの対応・最終報告

> docs/dev/PLAN.md §13–14 から分割（2026-11-14）。タスクの状態の正本は`tasks/<ID>.yaml`、一覧は[status.md](status.md)。

| 要求 | 主実装 | 受入証拠 |
|---|---|---|
| ハーネスエンジニアリング | H01–H05、C01–C02、W01–W04 | 検査、制限、実Claude、回帰化、再開 |
| ループエンジニアリング | H04、L01–L03 | 停止/再開、有限予算、工場比較 |
| EDA | D03、U01–U06 | case別JSON/HTML、問題検知 |
| MLパイプライン開発 | P01、U01–U06 | DAG/lock、cache invalidation |
| 学習 | W02–W03、U01–U06 | CPU実行、基準/比較run、資源記録 |
| 評価 | G01–G02、S06 | 固定契約、CI、slice、判定保留 |
| 実験記録・管理 | R01、L01 | 成功/失敗/取消、仮説と採否 |
| モデルレジストリ | R01–R02、G03 | 数値version、digest、permit |
| リネージ | D02、R02、F01、O01 | rawからprediction、feedbackから次run、予測IDからの相関 |
| オンライン推論の実装・起動 | S01、S04、U01–U06 | 実HTTP requestと停止/再起動 |
| バッチ推論の実装・起動 | S03、U01–U06 | 実Parquet出力、resume、一致 |
| 推論記録 | S02、O01 | durable event、冪等、秘匿化 |
| A/Bテスト | S06、S09 | 安定割付、SRM、固定期間、合成結果の表示、6ケースの割付と記録の一致 |
| Blue-Green Deployment | S05、S08 | 2worker、原子的route、drain/rollback、supervisor下の連続release |
| フィードバックループ | F01、L02 | 成熟label、新snapshot、次trial |
| 説明可能性（追加） | E01–E04 | 忠実性検査、プライバシー、model card・許可画面・オンライン |
| テストの実行時間（追加） | H07、T02–T04 | 全件の所要時間、長いテストの分割 |
| ドリフト検知（追加） | O02–O03、L02、O01 | 6種の信号の区別、誤警報率と検出力、季節基準、6ケースの再生と診断 |
| Human-in-the-loop | G03、F02 | 実際の承認・訂正・保留・監査 |
| セキュリティ・責任限界 | C02、H02、Q02、R02 | 主体と権限、隔離検査、カード、非保証範囲 |
| 異常検知 | U01 | AI4I、正常限定fit、AP/alert rate |
| 不正検知 | U02 | 独自合成取引、遅延label、日次review容量 |
| 時系列データ予測 | U03 | Bike Sharing、rolling-origin、未来漏洩検査 |
| レコメンデーション | U04 | Online Retail、Top-K、cold-start/coverage |
| 画像認識 | U05 | Fashion-MNIST、CNNと公開MobileNet比較 |
| 自然言語処理 | U06 | SMS、TF-IDFと公開MiniLM比較 |
| MacBookでの実践 | B01–B02、S04、Q03–Q04 | 機種/CPU/容量、lock再構築、6case完走 |
| Temporalによるパイプラインの定義・実行（M7） | J01–J05、V04、Q05 | workflowの冪等・取消・再開、旧DVC経路との同値、故障注入X23–X30 |
| Optunaによるパラメータ探索（M7） | N01–N03 | 探索空間の制約、holdout不使用、再現、楽観性の表示 |
| 表形式モデル（XGBoost・LightGBM、M7） | M01–M03 | dependency group、native形式・pickle拒否、fraud・forecastのdev評価と候補固定 |
| モデル別の推論backendと非同期推論（M7） | C03、V01–V04 | 選定表、candidate.v2、legacyの不変、同期・非同期・バッチの一致 |
| 管理コンソール（M7） | H09、Y01–Y07 | 認証・CSRF・生データ非表示、実ブラウザ、操作の監査 |


## 最終報告に含めるもの

最終報告は設計と実測を分ける。機種・OS・lock・モデルrevision、ケース別データ/分割、基準と候補の指標/CI、採否、人の判断、全工程の所要時間/RSS/保存量、Claudeのmodel/version/推定費用、故障試験、未達・未検証を記載する。

Factoryの価値は「生成コード量」ではなく、同条件のtaskでの検証済み完了率、違反と見逃し、失敗からの回復、費用、人の介入で評価する。少数試行、合成取引/応答、公開benchmark、同一Macの権限境界では確認できない点を残す。法令準拠、本番金融不正への有効性、実利用者のCTR向上、無人での責任移転、HAを、この検証結果から保証しない。

設計根拠の公式資料は`docs/design/`の各選定箇所に併記した。追加の実装判断には対象versionの公式資料とADRを使い、古いAPIの記憶だけで実装しない。
