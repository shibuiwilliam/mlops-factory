# forecast_demo：翌 1 時間の需要予測の手順書（構築 → 実行 → 削除、Claude Code 併用）

共通の前提・コマンドの意味・削除の考え方は[README](README.md)にあります。この文書は **`forecast_demo` ケース固有の値と注意**を持ちます。確認状況は[末尾の表](#9-確認状況)にあります（◎ 今回実行、○ 以前の実行記録、△ 未実行の記述）。

## 0. このケースの要点

| 項目 | 内容 |
|---|---|
| 題材 | 予測の起点 `t` から、次の 1 時間 `[t, t+1h)` の需要を予測する |
| データ | UCI Bike Sharing `hour.csv`（17,379 行、CC BY 4.0）。実際の天気・`casual`・`registered`・予測区間の `cnt` は入力に使わない |
| モデル（`--model` に渡す名前） | `baseline`（前週同時刻の seasonal naive）、`hgb`（過去 lag と暦の HistGradientBoosting、既定） |
| 主指標 | MAE（主）。RMSE と時間帯別誤差（副） |
| 入力 → 出力 | 起点 `origin`・暦・過去 336 時間の履歴 → `target_time`・`prediction`・`fallback` |
| Claude Code の実験ループ | **あり**（`forecast_demo`）。コードは対応、実 Claude での実行記録はなし |
| この環境の結果（M5、`lite`） | 基準 MAE 68.3、`hgb` 37.2 で改善の兆候だが `inconclusive`（閾値未決）。負荷 p95 33.6 ms、5xx 0 |
| 人の決定待ち | 評価閾値（評価責任者）。損失の仮定 |

## 1. 構築

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=forecast_demo         # ネットワーク：UCI から取得（約 1 MB）
uv run factory data split --case forecast_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=forecast_demo
```

- UCI のページは 17,389 行と記載していますが、実ファイルは 17,379 行です。（開発者向け：ADR-0010）
- 取得後の保存先と目安のサイズ（この環境）：`.factory/data/raw/bike-sharing` 約 1 MB、`.factory/work/forecast_demo` 約 1 MB
- `make smoke` は小さな固定データでの縦断確認で、モデルの品質は見ません。

## 2. Claude Code に頼む

プロジェクトで `claude` を起動し、次のように依頼します（共通の注意は[README §4](README.md#4-claude-code-の使い方共通)）。 下は書き方の型で、コマンドは書かず、目的・守ってほしい制約・報告してほしいことを文で書きます（コマンドは § 3 の CLI（補助）にあります）。**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

**構築**

> 型：このプロジェクトの作業ルールに従って、需要予測のケースを小さい資源の設定（lite）で構築して。診断、環境の構築、データの取得、データの検査と分割、高速検査、小さな縦断確認の順に、1 つずつ実行し、各手順の成功・失敗と所要時間を表で報告して。失敗は成功と書かず、原因を示して。系列の行は会話に出さず、EDA の報告と manifest だけを読むこと。ネットワークを使う手順は、実行の前に私に確認して。

**学習から評価まで**

> 型：需要予測の基準モデルと勾配ブースティング（HistGradientBoosting）の比較モデルを学習して、それぞれを候補として固定し、識別子（digest）を控えて。dev での評価（主指標の値と、基準との比較）の結果を報告して。受入評価は人が行うので、実行しないこと。受入は 1 要求 2 候補までなので、やり直しはしないこと。判定が決まらない（inconclusive）や現状維持は正常な結果なので、合格にするために閾値や契約を変えないこと。

**結果の確認**

> 型：需要予測の学習と候補の固定の結果を読んで、各工程が最後まで進んだか、固定した候補の由来が欠けずにたどれるか、dev の主指標（予測誤差）を基準と比べてどうかを報告して。dev の値は探索で選んだ値を含みうる楽観的な値なので、その旨を添えて。合格や配備してよいとは書かないこと。評価報告がすでにあるなら、その判定と理由コードを要約して報告し、判定や閾値を変えないこと。

**実験ループ（Claude が仮説を提案）**

> 型：需要予測の改善の実験を、仮説を提案する方式で、試行は 1 回だけ回して。終わったら、最終の結果、使った費用の見積もり、dev の指標と信頼区間を報告して。現状維持になっても正常な結果として書き、受入評価の合格とは書かないこと。

Claude が提案できるのは、次のパラメータの変更だけです（コードは触れません）：`train.hgb.max_iter`・`learning_rate`・`max_leaf_nodes`・`min_samples_leaf`・`l2_regularization`・`loss`。費用は見積もりで、上限は 1 要求あたり推定 2 USD です。

## 3. 学習・候補固定・評価

次のコマンドは、上の依頼で Claude Code が実行する内容のうち、受入評価を除く内容を、CLI（補助）として示したものです。

```bash
uv run factory pipeline run --case forecast_demo

uv run factory candidate freeze --case forecast_demo --model baseline \
    --request-id req-forecast-1 --reservation-id res-forecast-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case forecast_demo --model hgb \
    --request-id req-forecast-1 --reservation-id res-forecast-cand       # → CAND
```

`pipeline run` は、時間軸を検査してから lag を作ります。行順の shift を時間 lag と同一視しません。欠けた時間は `target_missing` の列で示されます。
M7 で、LightGBM と XGBoost の候補も学習されます（`tabular` の依存グループ。libomp が要る。導入は人が行います）。**ただし、CLI の `factory candidate freeze --model lightgbm` は、booster の候補を `provenance_missing` で拒否します**（CLI が workflow の由来を渡さないため。M7 では配線していない）。booster の候補を `candidate.v2` で固定できるのは、Python の `freeze_candidate(..., pipeline=pipeline_provenance(root, "forecast_demo"))` だけです（試験で確かめています）。固定すると `candidate.v2` になり、由来を持ちます。受入評価はまだ実行していません（dev の MAE だけ）。M5 までの候補（`hgb`）は変わりません。（開発者向け：`tests/integration/test_m03_forecast_boosters.py`）

出力の読み方（`forecast_demo` の主指標は MAE）：

- `verdict` が `pass` でも配備許可ではありません。`inconclusive` の主な理由は `threshold_pending`（閾値が人の決定待ち）です。
- 比較候補が基準を**上回らなければ現状維持**です。この環境では `hgb`（MAE 37.2）が基準（68.3）を大きく下回りましたが、閾値が未決のため `inconclusive` です。

**人が実行する（Claude Code に頼まない）**：受入評価は人が行います。自分の operator token（role は `model_operator` か `evaluation_owner`）を尋ねられます。記録の実行者は認証した actor の id で、`--actor` は省けます（付ける場合は認証した id と一致させます）。詳しくは[README §4.5](README.md#45-人の操作と-operator-token)。

```bash
uv run factory acceptance --case forecast_demo --candidate <基準のdigest> --request-id req-forecast-1 --actor <自分のid>
uv run factory acceptance --case forecast_demo --candidate <候補のdigest> --request-id req-forecast-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. 実行する

### 4.1 1 候補を直接起動して試す（permit 不要）

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py forecast_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 入力と出力

入力（`records` に 1 件以上、最大 256 件）：

`origin` は**正時**、`horizon_hours` は 1 だけです。`history` は `origin` の**直前 336 時間以内**の過去の観測（最大 336 件）で、窓の外の時刻は 422 で拒否されます。

```json
{"records":[{"origin":"2012-06-01T09:00:00Z","horizon_hours":1,
  "calendar":{"season":2,"yr":1,"mnth":6,"hr":9,"holiday":0,"weekday":5,"workingday":1},
  "history":[{"ts":"2012-05-18T09:00:00Z","cnt":95.0,"weathersit":1,"temp":0.5,"atemp":0.5,"hum":0.6,"windspeed":0.1},
             "…（336 件）"]}]}
```

履歴は件数が多いので、`scripts/user/case_sample_request.py forecast_demo` で生成します。`cnt` は欠損（null）可です。

応答の例（上の**合成の入力**に対するもので、品質の証拠ではありません）：

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"target_time":"2012-06-01T09:00:00.000000Z","prediction":90.59,"fallback":false}]}
```

`fallback` が `true` のときは、履歴が足りず代替の予測になっています。`prediction` は 0 以上です。

### 4.3 説明（診断用）

```bash
uv run --frozen python -c "import json,sys; print(json.dumps(json.load(sys.stdin)['records'][0]))" \
    < /tmp/req.json > /tmp/record.json
uv run factory explain local --candidate <CAND> --input /tmp/record.json     # 保存しない。呼び出し側にだけ返す
curl -s -X POST http://127.0.0.1:8101/v1/explain -H 'content-type: application/json' -d @/tmp/req.json
```

説明は診断であり、因果・合否・個人への処分の根拠にはなりません。

### 4.4 配備（人の承認が要る）

```bash
make demo CASE=forecast_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

permit の発行と `release deploy` の手順は[README §5 ⑤⑥](README.md#5-共通の手順各手順書のコマンドの意味)にあります。評価閾値が未決のため、この環境では permit を出せる状態ではありません。

## 5. 運用のときの注意

- 季節性が強いので、ドリフトは**季節基準**と比べます（前年同時期など。`docs/design/12-drift-detection.md`）。単純な前日比で再学習を判断しません。
- 実需要は予測の 1 時間後に確定します。ラベルが成熟してから品質を見ます。
- 履歴の窓（336 時間）を満たさない入力は拒否されます。上流の欠損に注意します。

## 6. 停止

- `make demo` / `factory serve`：そのターミナルで Ctrl-C。
- 工場全体：`make stop`。その後は人が `uv run factory resume --reason "<理由>"`（operator token が要る）で kill switch を解除します。
- 異常終了のあと：`uv run factory reconcile`。

## 7. 削除

**人が自分の端末で行います（Claude Code には頼まない）。** 先にサービスを止め、`du -sh` で大きさを確認します。共通の段階表と、消してはいけないものは[README §6](README.md#6-削除共通)にあります。

| 段階 | 消すもの（`forecast_demo`） | コマンド | 戻し方 |
|---|---|---|---|
| 1 | 実験ループの作業領域 | `uv run factory experiment clean`（`--request <id>` で絞れる） | 出力・台帳・MLflow は残る |
| 2 | 期限切れの記録 | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | 戻らない |
| 3 | 学習結果 `.factory/work/forecast_demo/` | `rm -rf .factory/work/forecast_demo` | `pipeline run` で再生成 |
| 4 | `.factory/data/raw/bike-sharing`（約 1 MB） | `rm -rf .factory/data/raw/bike-sharing` | `make fetch CASE=forecast_demo` |
| 5 | `.factory/` 全体 | `rm -rf .factory` | **戻らない（証拠も消える）** |

分割の manifest は消さないでください。

削除したあとは、README §6.3 の確認（`fetch --offline`、`lifecycle audit`、`make doctor`）を行います。

## 8. このケースの落とし穴

- 予測の起点より**後**の実測天気・`casual`・`registered`・予測区間の `cnt` を入力にしません（未来の漏洩）。
- 原データの時刻は集計区間の**開始**を表すと扱い、`[t-1h, t)` の需要が `t` に確定する、という再生上の仮定を置いています。
- 合成の履歴（サンプル）の予測値は、需要の予測として意味を持ちません。

## 9. 確認状況

| 手順 | 状況 | 根拠・備考 |
|---|---|---|
| `make check` | ◎ | 終了 0（確認時の内容：ruff・mypy・schema・fast tests。型検査はその後tyに替わり、tyでのこの手順は未確認） |
| `fetch` / `smoke` | ○ | 取得済みのデータが `.factory/data` に存在、`smoke` は全件回帰 T05 に含まれる |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | M5 の実行記録（DVC の時代）。今回は再実行していない。M7 で `pipeline run` は Temporal に切り替わった（6 ケースの fixture で、出力は DVC の記録と一致。J04）。この case の実データでは再実行していない（開発者向け：[ADR-0065](../../../dev/adr/0065-m5-results.md)） |
| `serve` → `/readyz`・`/v1/predict`・`/v1/explain` | ◎ | `scripts/user/case_sample_request.py` の合成入力で 3 つとも 200 |
| `explain local` | △ | `/v1/explain`（HTTP）で ◎。`explain local` は `nlp_demo` のみ ◎ |
| 実験ループ（Claude） | △ | コード上は対応（`devcompare.SUPPORTED`）。実 Claude での実行は未実施。決定的な提案者のテストは通る |
| `make demo`（permit なし） | ○ | `waiting_human`（終了 75）で止まった記録 |
| permit 発行・`release deploy`・`rollback` | △ | **permit は 1 件も出ていない**。手順は `--help` と runbook からの記述 |
| 削除（段階 1〜6） | △ | 実行していない。`lifecycle audit` のみ ◎（残存なし、終了 0） |
