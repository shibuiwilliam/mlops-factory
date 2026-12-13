# anomaly_demo：設備の異常候補抽出の手順書（構築 → 実行 → 削除、Claude Code 併用）

共通の前提・コマンドの意味・削除の考え方は[README](README.md)にあります。この文書は **`anomaly_demo` ケース固有の値と注意**を持ちます。確認状況は[末尾の表](#9-確認状況)にあります（◎ 今回実行、○ 以前の実行記録、△ 未実行の記述）。

## 0. このケースの要点

| 項目 | 内容 |
|---|---|
| 題材 | 設備の測定値から、点検に回す異常候補を選ぶ |
| データ | UCI AI4I 2020（人工データ 10,000 行、CC BY 4.0）。故障種別の列と目的変数は入力から除外 |
| モデル（`--model` に渡す名前） | `baseline`（頑健な距離スコア）、`iforest`（IsolationForest、既定） |
| 主指標 | Average Precision。アラート率の上限 5% 下での再現率 |
| 入力 → 出力 | `Type`（L/M/H）＋数値 5 列 → `anomaly_score`・`threshold`・`review_recommended` |
| Claude Code の実験ループ | **あり**（`anomaly_demo`）。実 Claude で 1 trial 実行した記録あり |
| この環境の結果（M5、`lite`） | 基準 AP 0.218（floor 判定で pass）、`iforest` 0.172 で `inconclusive` → **現状維持**。負荷 p95 24.1 ms、5xx 0 |
| 人の決定待ち | 損失仮定（見逃し費用）。アラート率上限 5% は事業責任者が承認済み（2026-11-15）だが、費用の最適値ではない |

## 1. 構築

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=anomaly_demo         # ネットワーク：UCI から取得（約 1 MB）
uv run factory data split --case anomaly_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=anomaly_demo
```

- 取得物は出典・ライセンス・SHA-256 とともに資産台帳に記録されます（`assets/assets.yaml`）。
- 取得後の保存先と目安のサイズ（この環境）：`.factory/data/raw/ai4i2020` 約 1 MB、`.factory/work/anomaly_demo` 約 1 MB
- `make smoke` は小さな固定データでの縦断確認で、モデルの品質は見ません。

## 2. Claude Code に頼む

プロジェクトで `claude` を起動し、次のように依頼します（共通の注意は[README §4](README.md#4-claude-code-の使い方共通)）。 下は書き方の型で、コマンドは書かず、目的・守ってほしい制約・報告してほしいことを文で書きます（コマンドは § 3 の CLI（補助）にあります）。**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

**構築**

> 型：このプロジェクトの作業ルールに従って、設備の異常検知のケースを小さい資源の設定（lite）で構築して。診断、環境の構築、データの取得、データの検査と分割、高速検査、小さな縦断確認の順に、1 つずつ実行し、各手順の成功・失敗と所要時間を表で報告して。失敗は成功と書かず、原因を示して。データ行は会話に出さず、EDA の報告と manifest だけを読むこと。ネットワークを使う手順は、実行の前に私に確認して。

**学習から評価まで**

> 型：設備の異常検知の基準モデルと異常検知の比較モデル（isolation forest）を学習して、それぞれを候補として固定し、識別子（digest）を控えて。dev での評価（主指標の値と、基準との比較）の結果を報告して。受入評価は人が行うので、実行しないこと。受入は 1 要求 2 候補までなので、やり直しはしないこと。判定が決まらない（inconclusive）や現状維持は正常な結果なので、合格にするために閾値や契約を変えないこと。

**結果の確認**

> 型：設備の異常検知の学習と候補の固定の結果を読んで、各工程が最後まで進んだか、固定した候補の由来が欠けずにたどれるか、dev の主指標（AP とアラート率 5% 下の再現率）を基準と比べてどうかを報告して。dev の値は探索で選んだ値を含みうる楽観的な値なので、その旨を添えて。合格や配備してよいとは書かないこと。評価報告がすでにあるなら、その判定と理由コードを要約して報告し、判定や閾値を変えないこと。

**実験ループ（Claude が仮説を提案）**

> 型：設備の異常検知の改善の実験を、仮説を提案する方式で、試行は 1 回だけ回して。終わったら、最終の結果、使った費用の見積もり、dev の指標と信頼区間を報告して。現状維持になっても正常な結果として書き、受入評価の合格とは書かないこと。

Claude が提案できるのは、次のパラメータの変更だけです（コードは触れません）：`train.iforest.n_estimators`・`max_samples`・`max_features`。費用は見積もりで、上限は 1 要求あたり推定 2 USD です。

## 3. 学習・候補固定・評価

次のコマンドは、上の依頼で Claude Code が実行する内容のうち、受入評価を除く内容を、CLI（補助）として示したものです。

```bash
uv run factory pipeline run --case anomaly_demo

uv run factory candidate freeze --case anomaly_demo --model baseline \
    --request-id req-anomaly-1 --reservation-id res-anomaly-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case anomaly_demo --model iforest \
    --request-id req-anomaly-1 --reservation-id res-anomaly-cand       # → CAND
```

`pipeline run` は validate → split → features → train → predict_dev を実行します。ラベルを使う点と、データが人工である限界は `docs/design/04-cases-data.md` に明記されています。

出力の読み方（`anomaly_demo` の主指標は AP と、アラート率 5% 下の再現率）：

- `verdict` が `pass` でも配備許可ではありません。`inconclusive` の主な理由は `threshold_pending`（閾値が人の決定待ち）です。
- 比較候補が基準を**上回らなければ現状維持**です。この環境では `iforest`（AP 0.172）が基準（0.218）を上回らず、現状維持でした。dev 上では実験ループで AP が 0.097 → 0.135 に上がった試行がありますが、探索結果であり、受入の結果ではありません。

**人が実行する（Claude Code に頼まない）**：受入評価は人が行います。自分の operator token（role は `model_operator` か `evaluation_owner`）を尋ねられます。記録の実行者は認証した actor の id で、`--actor` は省けます（付ける場合は認証した id と一致させます）。詳しくは[README §4.5](README.md#45-人の操作と-operator-token)。

```bash
uv run factory acceptance --case anomaly_demo --candidate <基準のdigest> --request-id req-anomaly-1 --actor <自分のid>
uv run factory acceptance --case anomaly_demo --candidate <候補のdigest> --request-id req-anomaly-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. 実行する

### 4.1 1 候補を直接起動して試す（permit 不要）

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py anomaly_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 入力と出力

入力（`records` に 1 件以上、最大 256 件）：

```json
{"records":[{"Type":"M","Air temperature [K]":300.1,"Process temperature [K]":310.2,
             "Rotational speed [rpm]":1500.0,"Torque [Nm]":40.0,"Tool wear [min]":100.0}]}
```

`Type` は `L`・`M`・`H`。数値は有限の実数。未知の欄は 422 で拒否されます。

応答の例（上の**合成の入力**に対するもので、品質の証拠ではありません）：

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"anomaly_score":0.4457,"threshold":0.5879,"review_recommended":false}]}
```

`review_recommended` は `anomaly_score >= threshold` の規則です。しきい値は固定した候補の一部で、勝手に変えられません。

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
make demo CASE=anomaly_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

permit の発行と `release deploy` の手順は[README §5 ⑤⑥](README.md#5-共通の手順各手順書のコマンドの意味)にあります。このケースは、アラート率の上限だけが承認済みで、評価閾値は決まっていません。

## 5. 運用のときの注意

- 異常ラベルは遅れて届きます。ドリフトは診断の起点で、それだけで再学習はしません（`factory drift init --case anomaly_demo --reference <parquet>`）。
- 人手レビューでは、`high_risk`・`uncertainty`・`random_audit` の種別でレビューを依頼できます（`factory review request`）。

## 6. 停止

- `make demo` / `factory serve`：そのターミナルで Ctrl-C。
- 工場全体：`make stop`。その後は人が `uv run factory resume --reason "<理由>"`（operator token が要る）で kill switch を解除します。
- 異常終了のあと：`uv run factory reconcile`。

## 7. 削除

**人が自分の端末で行います（Claude Code には頼まない）。** 先にサービスを止め、`du -sh` で大きさを確認します。共通の段階表と、消してはいけないものは[README §6](README.md#6-削除共通)にあります。

| 段階 | 消すもの（`anomaly_demo`） | コマンド | 戻し方 |
|---|---|---|---|
| 1 | 実験ループの作業領域 | `uv run factory experiment clean`（`--request <id>` で絞れる） | 出力・台帳・MLflow は残る |
| 2 | 期限切れの記録 | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | 戻らない |
| 3 | 学習結果 `.factory/work/anomaly_demo/` | `rm -rf .factory/work/anomaly_demo` | `pipeline run` で再生成 |
| 4 | `.factory/data/raw/ai4i2020`（約 1 MB） | `rm -rf .factory/data/raw/ai4i2020` | `make fetch CASE=anomaly_demo` |
| 5 | `.factory/` 全体 | `rm -rf .factory` | **戻らない（証拠も消える）** |

分割と manifest（`.factory/data/manifests/ai4i2020.manifest.json` など）は、固定した候補が参照するので消さないでください。

削除したあとは、README §6.3 の確認（`fetch --offline`、`lifecycle audit`、`make doctor`）を行います。

## 8. このケースの落とし穴

- AI4I は**人工データ**で、実在設備の連続した時刻・個体履歴はありません。ここでの成功を実設備の有効性と読み替えません。
- アラート率 5% は審査の人手の上限で、損失の最適化ではありません。
- 受入データ（holdout）は評価器だけが読みます。Claude Code に読ませようとしないでください。

## 9. 確認状況

| 手順 | 状況 | 根拠・備考 |
|---|---|---|
| `make check` | ◎ | 終了 0（確認時の内容：ruff・mypy・schema・fast tests。型検査はその後tyに替わり、tyでのこの手順は未確認） |
| `fetch` / `smoke` | ○ | 取得済みのデータが `.factory/data` に存在、`smoke` は全件回帰 T05 に含まれる |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | M5 の実行記録（DVC の時代）。今回は再実行していない。M7 で `pipeline run` は Temporal に切り替わった（6 ケースの fixture で、出力は DVC の記録と一致。J04）。この case の実データでは再実行していない（開発者向け：[ADR-0065](../../../dev/adr/0065-m5-results.md)） |
| `serve` → `/readyz`・`/v1/predict`・`/v1/explain` | ◎ | `scripts/user/case_sample_request.py` の合成入力で 3 つとも 200 |
| `explain local` | ○ | `nlp_demo` で ◎。このケースは `/v1/explain`（HTTP）が 200 |
| 実験ループ（Claude） | ○ | 実 Claude で 1 trial、見積もり 0.164 USD、`incumbent_kept`（開発者向け：ADR-0065） |
| `make demo`（permit なし） | ○ | `waiting_human`（終了 75）で止まった記録 |
| permit 発行・`release deploy`・`rollback` | △ | **permit は 1 件も出ていない**。手順は `--help` と runbook からの記述 |
| 削除（段階 1〜6） | △ | 実行していない。`lifecycle audit` のみ ◎（残存なし、終了 0） |
