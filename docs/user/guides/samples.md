# サンプルを動かす

6 ケースの小さなサンプルを動かし、結果の読み方を覚える手順です。最初の 30 分の手順は[はじめて使う](getting-started.md)にあります。この文書は、その後に読んでください。

各手順の印は次の意味です（◎ 実行、○ 記録、△ 記述）。定義は [README の確認状況の印](../../../README.md#確認状況の印) にあります。○ は、実機確認の記録で実行したもの（fixture の project、ネットワークを使わない設定）。△ は未確認で、理由を書いています（開発者向け：[実機確認の記録](../../dev/report/m7-usage-check.md)）。

## 0. サンプルの性質（最初に読む）

- **すべて合成の小さな fixture です。** 開発用のテストと同じ作り方で、実データではありません。
- サンプルが確かめるのは、**縦断が動くこと**です。学習、分割、特徴量、予測、候補の固定、読込み、推論の形が、ケースごとに最後まで通るかを見ます。
- サンプルが示さないことは、次のとおりです。
  - モデルの性能（精度、誤検知率、誤差）。
  - 実データでの有効性や、実業務での効果。
  - 受入評価の合否や、配備の判断。
- 出力に出る数字（スコア、件数）は、動いたことの確認です。**性能の証拠として読まないでください。**
- ケースの ID は `anomaly_demo` などです。旧名（`anomaly` など）は入力として拒否されます（[ケース別の手順書](cases/README.md)）。表の印と所要時間は、改名の前の実行の記録を含みます。コマンドは新しい ID に直しましたが、新しい ID で再実行した記録ではありません。

## 1. 6 ケースの小さな確認（`make smoke`）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「6 ケースの小さな縦断確認を、1 ケースずつ別々に確かめて、ケースごとに成功したか失敗したかと、要約（モデルの数と候補の数）を表で報告して。6 ケースをまとめて 1 回で流さないこと。合成の小さなデータでの確認であり、性能の証拠ではないと添えること。」

ケースごとに、次のコマンドを 1 つずつ実行します。

```bash
make smoke CASE=<case> PROFILE=lite
```

| ケース | コマンド | 所要（記録） | 出力に出る要点（合成。品質の値ではない） | このサンプルが示すこと | 示さないこと | 確認 |
|---|---|---|---|---|---|---|
| `anomaly_demo` | `make smoke CASE=anomaly_demo PROFILE=lite` | 16 秒 | `models` に `baseline` と `iforest`。候補の digest が 2 件。予測 32 件 | 2 つの候補の固定と、読込み、予測までの流れ | 異常の検出の良さ | ○ |
| `fraud_demo` | `make smoke CASE=fraud_demo PROFILE=lite` | 26 秒 | `models` に `baseline`、`logreg`、`hgb`。`matches_dev_predictions: true` | 固定した候補の予測が、保存した dev の予測と一致すること | XGBoost と LightGBM（smoke には入らない。`pipeline run` で学習される） | ○ |
| `forecast_demo` | `make smoke CASE=forecast_demo PROFILE=lite` | 46 秒 | `models` に `baseline` と `hgb`。`fallback: 3`、`dev_mae_status: ok` | dev の MAE が計算され、代替の経路を通ること | LightGBM と XGBoost（smoke には入らない） | ○ |
| `recommendation_demo` | `make smoke CASE=recommendation_demo PROFILE=lite` | 17 秒 | `fallbacks: {none: 30, no_usable_history: 10}` | 履歴が使えない場合の代替の経路を含めて、推薦の流れが動くこと | 推薦の精度（Recall@10 の値） | ○ |
| `vision_demo` | `make smoke CASE=vision_demo PROFILE=lite` | 22 秒 | `matches_dev_predictions: true`。backbone は fixture で、実モデルではない | 画像の入力から予測までの流れ | 実際の画像分類の精度。実 backbone の性能 | ○ |
| `nlp_demo` | `make smoke CASE=nlp_demo PROFILE=lite` | 17 秒 | `refused_invalid: 4`。`ham_fpr_cap_status: proposal_pending_business_owner` | 不正な入力を拒否する経路。誤検知の上限が「提案のみ、事業責任者の決定待ち」の状態であること | spam 判定の精度 | ○ |

- 6 ケース合計で約 2.5 分（この環境）。
- `make smoke` の `CASE` は、1 ケースずつ指定します。`CASE=all` は使えません（終了コード 69）。
- 綴りを間違えると、`make` は 2、`factory` は 69 で止まります（[はじめて使う](getting-started.md#6-よくあるエラー)）。

## 2. 配備の入口を試す（`make demo`。permit が無いと待つ）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「設備の異常検知のデモの入口は、起動し続ける操作なので別の端末で私が行う。あなたは、配備の許可が無いので待機の状態で止まっていることの確認だけを担当して。私が止めたあとに、解除が要る状態かどうかを確かめて報告して。配備の許可には触れないこと。」

```bash
make demo CASE=anomaly_demo PROFILE=lite
```

- **所要**：約 20 秒で、待機の状態に入ります。○
- **期待される出力**：MLflow が ready になり、review の画面が ready になったあと、次の表示で止まります。

  ```text
  waiting_human: no servable release for anomaly_demo; review at http://127.0.0.1:8200/
  ```

- 待機中は、8200（review の画面）と 5001（MLflow）が応答します。router（8000）と推論の worker（8101）は起動しません。
- **これは仕様で、故障ではありません。** permit（人の承認）が無いので、配備せずに待ちます。承認なしに配備されないことを、ここで確かめられます。
- 止めるには、Ctrl-C を押します（終了コード 75）。または `make stop` を実行します（`factory stop` と同じ呼出し。○）。止めたあとは、人が `uv run factory resume --reason "<理由>"`（操作者 token が要る）で kill switch を解除します。○
- 人の承認と配備の手順（`permit issue`、`release deploy`、`rollback`）は、[運用の runbook](../runbooks/operations.md)にあります。M7 の記録では、まだ実行していません（△）。操作者の token の扱いは [README](../../../README.md#人の承認と操作者の-token) を見てください。

## 3. 結果の読み方

### 3.1 学習の記録（`pipeline-run.json`）

- **場所**：`.factory/work/<case>/pipeline-run.json`。`uv run factory pipeline run` が標準出力に出す JSON と同じ内容です。
- **見る項目**：
  - `state`：`succeeded` など。
  - `ran`：今回実行した stage。
  - `cache_hits`：変わっていないため、再利用した stage。
  - `disposition`：`revalidated` は、前回終わった実行を stage cache で確かめ直したこと（学習は再実行されない）。
  - `training_runs`：学習の回数。cache hit では増えません。
  - `exit_code`、`wall_seconds`（所要秒）、`stderr_tail`（失敗したときの末尾）。
- **見方の例**：2 回目の実行で `ran` が空で、`cache_hits` に 5 つの stage が並ぶなら、学習は再実行されていません。○

### 3.2 由来（`lineage trace`）

```bash
uv run factory lineage trace <digest>
```

- 候補から、パイプラインの実行、データまでの経路を出します。`complete: true` なら、経路が途切れていません。○

### 3.3 Model Card と Data Card（`report cards`）

```bash
uv run factory report cards --case anomaly_demo --candidate <digest> --out <folder>
```

- `outcome: not_evaluated` と出ます。受入評価をまだ行っていないことを示します。Model Card と Data Card のファイルの場所も出ます。○（約 4 秒）
- `--out` は必ず指定してください。既定の場所（`docs/dev/report/cards`）は開発者向けの場所です。

### 3.4 説明（`explain local`）

```bash
uv run factory explain local --candidate <digest> --input <record.json>
```

- `<record.json>` は、レコード 1 件の JSON です（`records` の中の 1 件）。`records` の 1 件目を取り出す一行の例は、[ケース別の手順書](cases/anomaly.md#43-説明診断用)にあります（この一行は、実機確認では個別に実行していません。△）。
- 出力は `method: exact_shapley`、`stored: false`（保存しない）、`basis` に「因果ではない」という旨が入ります。○
- 説明は診断です。合否や因果の根拠、個人への処分の根拠にしないでください。

### 3.5 受入評価の結果（`make acceptance`）

- `verdict`（`pass`、`fail`、`inconclusive`）、`reason_codes`、指標と信頼区間が出ます。
- `pass` は配備の許可ではありません。`threshold_pending` は、評価の閾値を人がまだ決めていないことを示します。
- 受入評価の前提（code の固定、閾値、1 候補 1 回、人の操作者 token）は [README の受入評価について](../../../README.md#受入評価について先に読む) にまとめています。
- △ M7 の記録では、受入評価を実行していません。手順は[ケース別の手順書](cases/README.md)の「③ 受入評価」にあります。

### 3.6 探索の報告（`tune report`）

```bash
uv run factory tune report --request <id>
```

- 試行の数、停止の理由、dev の値が出ます。dev の値には「探索で選んだ値であり楽観的」と付きます。○
- 探索の値を、それだけで成果として報告しないでください。

## 4. 通しの例：anomaly_demo を最初から最後まで

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「設備の異常検知を、構築から停止まで手順ごとに 1 つずつ実行し、手順ごとに成功したか失敗したかを表で報告して。受入評価は人が行うので、依頼に含めないこと。起動し続ける手順は別の端末で私が起動するので、あなたは起動後の応答の確認だけを担当して。失敗は成功と書かず、原因を示すこと。」

1 ケース（`anomaly_demo`）を、構築から停止まで順に行います。手順 1 から 5 は[はじめて使う](getting-started.md)と同じです。

| # | 手順 | コマンド | 所要（記録） | 確認 |
|---|---|---|---|---|
| 1 | 診断 | `make doctor PROFILE=lite` | 約 4 秒 | ○ |
| 2 | 環境の構築（ネットワーク） | `make setup PROFILE=lite` | 未測定 | △ 要ネットワーク |
| 3 | データ取得（ネットワーク） | `make fetch CASE=anomaly_demo` | 未測定（約 1 MB） | △ 要ネットワーク |
| 4 | 高速検査（MLOps Factory の開発者が使う。利用者は省略できる） | `make check` | 約 164 秒 | ○ |
| 5 | 小さな縦断確認 | `make smoke CASE=anomaly_demo PROFILE=lite` | 約 16 秒 | ○ |
| 6 | 学習（実データ） | `uv run factory pipeline run --case anomaly_demo` | fixture で約 13 秒。実データは未測定 | ○（fixture）、実データは △ |
| 7 | 基準の候補を固定 | `uv run factory candidate freeze --case anomaly_demo --model baseline --request-id req-anomaly-1 --reservation-id res-anomaly-base` | 約 4 秒 | ○ |
| 8 | 比較候補を固定 | `uv run factory candidate freeze --case anomaly_demo --model iforest --request-id req-anomaly-1 --reservation-id res-anomaly-cand` | 約 4 秒 | ○ |
| 9 | 候補の検査と由来 | `uv run factory candidate verify <digest> --data`、`uv run factory lineage trace <digest>` | 約 2 秒、1 秒未満 | ○ |
| 10 | 評価（基準、比較の順。人が実行する） | `make acceptance CASE=anomaly_demo CANDIDATE=<digest> REQUEST=req-anomaly-1`（実行の前に、[受入評価について](../../../README.md#受入評価について先に読む)の条件を満たすこと） | 未実行 | △ 人の判断が要る |
| 11 | Model Card | `uv run factory report cards --case anomaly_demo --candidate <digest> --out <folder>` | 約 4 秒 | ○ |
| 12 | 1 候補を起動（端末 A） | `uv run factory serve --candidate <digest> --port 8101` | 起動 3 秒以内 | ○ |
| 13 | 起動の確認（端末 B） | `curl -s http://127.0.0.1:8101/readyz` | — | ○ |
| 14 | 予測（端末 B） | `curl -s -X POST http://127.0.0.1:8101/v1/predict -H 'content-type: application/json' -d @/tmp/req.json` | 0.02 秒 | ○ |
| 15 | 説明（端末 B） | `curl -s -X POST http://127.0.0.1:8101/v1/explain -H 'content-type: application/json' -d @/tmp/req.json` | 約 2 秒 | ○ |
| 16 | 配備の入口（permit が無い） | `make demo CASE=anomaly_demo PROFILE=lite` | 約 20 秒で待機 | ○ |
| 17 | 停止 | 端末 A で Ctrl-C。`make demo` を動かしていたら `make stop` と、人の `uv run factory resume --reason "<理由>"` | 2 秒 | ○ |

- 手順 14 の `/tmp/req.json` は、`uv run --frozen python scripts/user/case_sample_request.py anomaly_demo > /tmp/req.json` で作ります。
- 手順 10 は、この記録では実行していません。受入評価は人の判断（閾値）と、候補の code の固定が要るため、結果は `inconclusive` になることがあります（想定どおりの結果です）。
- 手順 15 は HTTP の `POST /v1/explain` です。実機確認では、fixture の anomaly_demo で HTTP 200 を確認しました。

## 5. 次に進む

- ケース別の詳しい手順（構築、学習、実行、削除）：[ケース別の手順書](cases/README.md)。
- 探索、実験ループ、バッチ推論、非同期の推論、管理コンソール：[応用](advanced.md)。
- 承認、配備の切替と rollback、停止と復旧：[運用の runbook](../runbooks/operations.md)。
- もっと詳しい設計の根拠：[設計の仕様](../../design/11-commands.md)（コマンドの仕様）。
