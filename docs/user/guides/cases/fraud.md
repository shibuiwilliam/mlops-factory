# fraud_demo：要確認取引の検出の手順書（構築 → 実行 → 削除、Claude Code 併用）

共通の前提・コマンドの意味・削除の考え方は[README](README.md)にあります。この文書は **`fraud_demo` ケース固有の値と注意**を持ちます。確認状況は[末尾の表](#9-確認状況)にあります（◎ 今回実行、○ 以前の実行記録、△ 未実行の記述）。

## 0. このケースの要点

| 項目 | 内容 |
|---|---|
| 題材 | 取引から、人が確認する価値のある取引を選ぶ |
| データ | 自作の**合成取引**（`fraud-transactions-v1-lite`、再生成可能。顧客・端末・時刻・遅延ラベルを持つ）。実際の金融不正の性能ではない |
| モデル（`--model` に渡す名前） | `baseline`（金額ルール）、`logreg`、`hgb`（HistGradientBoosting、既定） |
| 主指標 | Average Precision。日次レビュー上限内の再現率、仮定した損失 |
| 入力 → 出力 | 取引 1 件と顧客・端末の履歴 → `fraud_score`・`threshold`・`review_recommended`・`policy` |
| Claude Code の実験ループ | **なし**（`case_not_supported`） |
| この環境の結果（M5、`lite`） | 基準 AP 0.059、`hgb` 0.206 で改善の兆候だが `inconclusive`（閾値未決）。負荷 p95 33.2 ms、5xx 0 |
| 人の決定待ち | 日次レビュー上限（`review_share` 0.02 は提案）、見逃し費用（20.0 は合成の仮定）、評価閾値 |

## 1. 構築

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=fraud_demo         # ネットワーク不要：生成器で合成データを作る（外部からは取得しない、約 3 MB）
uv run factory data split --case fraud_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=fraud_demo
```

- `fetch` は合成データを生成し、seed・生成器の版・配布条件を記録します。上流のコードや pickle は取り込みません。
- 取得後の保存先と目安のサイズ（この環境）：`.factory/data/raw/fraud-transactions-v1-lite` 約 3 MB、`.factory/work/fraud_demo` 約 1 MB
- `make smoke` は小さな固定データでの縦断確認で、モデルの品質は見ません。

## 2. Claude Code に頼む

プロジェクトで `claude` を起動し、次のように依頼します（共通の注意は[README §4](README.md#4-claude-code-の使い方共通)）。 下は書き方の型で、コマンドは書かず、目的・守ってほしい制約・報告してほしいことを文で書きます（コマンドは § 3 の CLI（補助）にあります）。**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

**構築**

> 型：このプロジェクトの作業ルールに従って、取引の不正検知のケースを小さい資源の設定（lite）で構築して。診断、環境の構築、データの取得、データの検査と分割、高速検査、小さな縦断確認の順に、1 つずつ実行し、各手順の成功・失敗と所要時間を表で報告して。失敗は成功と書かず、原因を示して。取引の行は会話に出さず、EDA の報告と manifest だけを読むこと。ネットワークを使う手順は、実行の前に私に確認して。

**学習から評価まで**

> 型：取引の不正検知の金額ルールの基準と勾配ブースティング（HistGradientBoosting）の比較モデルを学習して、それぞれを候補として固定し、識別子（digest）を控えて。dev での評価（主指標の値と、基準との比較）の結果を報告して。受入評価は人が行うので、実行しないこと。受入は 1 要求 2 候補までなので、やり直しはしないこと。判定が決まらない（inconclusive）や現状維持は正常な結果なので、合格にするために閾値や契約を変えないこと。

**結果の確認**

> 型：取引の不正検知の学習と候補の固定の結果を読んで、各工程が最後まで進んだか、固定した候補の由来が欠けずにたどれるか、dev の主指標（Average Precision と日次レビュー上限内の再現率）を基準と比べてどうかを報告して。dev の値は探索で選んだ値を含みうる楽観的な値なので、その旨を添えて。合格や配備してよいとは書かないこと。評価報告がすでにあるなら、その判定と理由コードを要約して報告し、判定や閾値を変えないこと。

**実験ループは使えません。** fraud_demo の実験ループの実行は、dev での比較がまだ無いため `case_not_supported`（終了 64）で拒否されます。調整できるパラメータ候補は `train.hgb.class_weight`・`train.logreg.class_weight`（実装済みの値は `balanced` のみ）です。変更を試すときは、`pipelines/fraud_demo/params.yaml` の値を人が決めるか、対話セッションで Claude Code に**変更案と理由**を出させ、人が採否を決めてください（評価基準や契約は変えない）。

## 3. 学習・候補固定・評価

次のコマンドは、上の依頼で Claude Code が実行する内容のうち、受入評価を除く内容を、CLI（補助）として示したものです。

```bash
uv run factory pipeline run --case fraud_demo

uv run factory candidate freeze --case fraud_demo --model baseline \
    --request-id req-fraud-1 --reservation-id res-fraud-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case fraud_demo --model hgb \
    --request-id req-fraud-1 --reservation-id res-fraud-cand       # → CAND
```

`pipeline run` は、顧客・端末・時刻を保持した時点整合な分割を使います。バーンイン期間（`burn_in_days: 7`）を設けています。
M7 で、XGBoost と LightGBM の候補も学習されます（`tabular` の依存グループ。OpenMP の libomp が要る。導入は人が行い、`make doctor` が有無を報告します）。**ただし、CLI の `factory candidate freeze --model xgboost` は、booster の候補を `provenance_missing` で拒否します**（CLI が workflow の由来を渡さないため。M7 では配線していない）。booster の候補を `candidate.v2` で固定できるのは、Python の `freeze_candidate(..., pipeline=pipeline_provenance(root, "fraud_demo"))` だけです（試験で確かめています）。固定すると `candidate.v2` になり、由来（workflow と stage cache の key）を持ちます。受入評価はまだ実行していません（dev の Average Precision だけ。閾値は人が決めます）。M5 までの候補（`hgb` など）は変わりません。（開発者向け：`tests/integration/test_m02_fraud_boosters.py`）

出力の読み方（`fraud_demo` の主指標は AP と日次レビュー上限内の再現率）：

- `verdict` が `pass` でも配備許可ではありません。`inconclusive` の主な理由は `threshold_pending`（閾値が人の決定待ち）です。
- 比較候補が基準を**上回らなければ現状維持**です。この環境では `hgb`（AP 0.206）が基準（0.059）を大きく上回りましたが、レビュー上限と損失が人の決定待ちのため `inconclusive` で、permit は出ていません。

**人が実行する（Claude Code に頼まない）**：受入評価は人が行います。自分の operator token（role は `model_operator` か `evaluation_owner`）を尋ねられます。記録の実行者は認証した actor の id で、`--actor` は省けます（付ける場合は認証した id と一致させます）。詳しくは[README §4.5](README.md#45-人の操作と-operator-token)。

```bash
uv run factory acceptance --case fraud_demo --candidate <基準のdigest> --request-id req-fraud-1 --actor <自分のid>
uv run factory acceptance --case fraud_demo --candidate <候補のdigest> --request-id req-fraud-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. 実行する

### 4.1 1 候補を直接起動して試す（permit 不要）

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py fraud_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 入力と出力

入力（`records` に 1 件以上、最大 256 件）：

```json
{"records":[{"tx_time":"2026-03-01T10:00:00Z","customer_id":"c-001","terminal_id":"t-001","amount":42.5,
             "customer_history":[],"terminal_history":[]}]}
```

`customer_history`・`terminal_history` は過去の取引の配列（各 `tx_time`・`amount`・`label`（null 可）・`label_observed_at`、最大 5000 件）。`tx_time` より後に確定したラベルは、入力に含めてはいけません（時点整合）。

応答の例（上の**合成の入力**に対するもので、品質の証拠ではありません）：

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"fraud_score":0.9199,"threshold":0.8570,"review_recommended":true,"policy":"score_gte_threshold"}]}
```

履歴が空の合成入力でも `review_recommended: true` になりました。これは入力が現実的でないための挙動の一例で、不正の判定ではありません。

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
make demo CASE=fraud_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

permit の発行と `release deploy` の手順は[README §5 ⑤⑥](README.md#5-共通の手順各手順書のコマンドの意味)にあります。レビュー上限と損失仮定が未決のため、この環境では permit を出せる状態ではありません。

## 5. 運用のときの注意

- ラベル（不正かどうか）は**遅れて**届きます。成熟したラベルだけで品質を見ます（`factory feedback cohorts --case fraud_demo`、`factory feedback snapshot --case fraud_demo`）。
- 人手レビューは `high_risk` の取引が中心になります。1 日のレビュー上限を超えないように依頼します。
- 顧客・端末の識別子と履歴は、実運用では個人情報になり得ます。このリポジトリは合成データだけを扱います。

## 6. 停止

- `make demo` / `factory serve`：そのターミナルで Ctrl-C。
- 工場全体：`make stop`。その後は人が `uv run factory resume --reason "<理由>"`（operator token が要る）で kill switch を解除します。
- 異常終了のあと：`uv run factory reconcile`。

## 7. 削除

**人が自分の端末で行います（Claude Code には頼まない）。** 先にサービスを止め、`du -sh` で大きさを確認します。共通の段階表と、消してはいけないものは[README §6](README.md#6-削除共通)にあります。

| 段階 | 消すもの（`fraud_demo`） | コマンド | 戻し方 |
|---|---|---|---|
| 1 | （該当なし） | このケースは実験ループを使えないため、作業領域がありません | — |
| 2 | 期限切れの記録 | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | 戻らない |
| 3 | 学習結果 `.factory/work/fraud_demo/` | `rm -rf .factory/work/fraud_demo` | `pipeline run` で再生成 |
| 4 | `.factory/data/raw/fraud-transactions-v1-lite`（約 3 MB、再生成可能） | `rm -rf .factory/data/raw/fraud-transactions-v1-lite` | `make fetch CASE=fraud_demo` |
| 5 | `.factory/` 全体 | `rm -rf .factory` | **戻らない（証拠も消える）** |

合成データは同じ seed と生成器の版から再生成されます。分割の manifest は消さないでください。

削除したあとは、README §6.3 の確認（`fetch --offline`、`lifecycle audit`、`make doctor`）を行います。

## 8. このケースの落とし穴

- 人工的な規則を学習できても、**現実の金融不正への性能とは呼びません。**
- 履歴にラベルを含める場合は、`label_observed_at` が予測の時刻以前のものだけにします。未来のラベルを入れると評価が無効になります。
- 損失仮定（見逃し 1 件あたりの費用）は合成の仮定です。この値で費用最適の判断をしません。

## 9. 確認状況

| 手順 | 状況 | 根拠・備考 |
|---|---|---|
| `make check` | ◎ | 終了 0（確認時の内容：ruff・mypy・schema・fast tests。型検査はその後tyに替わり、tyでのこの手順は未確認） |
| `fetch` / `smoke` | ○ | 取得済みのデータが `.factory/data` に存在、`smoke` は全件回帰 T05 に含まれる |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | M5 の実行記録（DVC の時代）。今回は再実行していない。M7 で `pipeline run` は Temporal に切り替わった（6 ケースの fixture で、出力は DVC の記録と一致。J04）。この case の実データでは再実行していない（開発者向け：[ADR-0065](../../../dev/adr/0065-m5-results.md)） |
| `serve` → `/readyz`・`/v1/predict`・`/v1/explain` | ◎ | `scripts/user/case_sample_request.py` の合成入力で 3 つとも 200 |
| `explain local` | △ | `/v1/explain`（HTTP）で ◎。`explain local` は `nlp_demo` のみ ◎ |
| 実験ループ（Claude） | ◎ | `experiment run fraud_demo` が `case_not_supported`（終了 64）で拒否された |
| `make demo`（permit なし） | ○ | `waiting_human`（終了 75）で止まった記録 |
| permit 発行・`release deploy`・`rollback` | △ | **permit は 1 件も出ていない**。手順は `--help` と runbook からの記述 |
| 削除（段階 1〜6） | △ | 実行していない。`lifecycle audit` のみ ◎（残存なし、終了 0） |
