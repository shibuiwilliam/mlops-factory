# recommendation_demo：次の買物かごの推薦の手順書（構築 → 実行 → 削除、Claude Code 併用）

共通の前提・コマンドの意味・削除の考え方は[README](README.md)にあります。この文書は **`recommendation_demo` ケース固有の値と注意**を持ちます。確認状況は[末尾の表](#9-確認状況)にあります（◎ 今回実行、○ 以前の実行記録、△ 未実行の記述）。

## 0. このケースの要点

| 項目 | 内容 |
|---|---|
| 題材 | 顧客の購買履歴から、次の買物かごに入りそうな商品を `k` 件推薦する |
| データ | UCI Online Retail（541,909 行、CC BY 4.0）。`lite` は学習する顧客を最大 500 人に絞る（SHA-256 による決定的な選択） |
| モデル（`--model` に渡す名前） | `baseline`（過去人気順）、`item-cosine`（疎行列 item-item cosine、既定）、`svd-32`（TruncatedSVD 32 次元） |
| 主指標 | Recall@10（主）、NDCG@10、catalog coverage |
| 入力 → 出力 | 顧客・購買履歴・`k` → `items`・`scores`・`fallback` |
| Claude Code の実験ループ | **なし**（`case_not_supported`） |
| この環境の結果（M5、`lite`） | 基準 recall@10 0.030、`item-cosine` 0.089 で改善の兆候だが `inconclusive`（閾値未決）。負荷 p95 20.2 ms、5xx 0 |
| 人の決定待ち | 評価閾値。A/B の設計値（MDE・ガードレール） |

## 1. 構築

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=recommendation_demo         # ネットワーク：UCI から取得（約 45 MB の xlsx）
uv run factory data split --case recommendation_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=recommendation_demo
```

- xlsx を読むので、取得と初回の検査に少し時間がかかります。データの整形規則は、次の記録にあります（開発者向け：[ADR-0038](../../../dev/adr/0038-recommendation-adapter.md)）。
- 取得後の保存先と目安のサイズ（この環境）：`.factory/data/raw/online-retail` 約 45 MB、`.factory/data/derived/online-retail` 約 6 MB、`.factory/work/recommendation_demo` 約 9 MB
- `make smoke` は小さな固定データでの縦断確認で、モデルの品質は見ません。

## 2. Claude Code に頼む

プロジェクトで `claude` を起動し、次のように依頼します（共通の注意は[README §4](README.md#4-claude-code-の使い方共通)）。 下は書き方の型で、コマンドは書かず、目的・守ってほしい制約・報告してほしいことを文で書きます（コマンドは § 3 の CLI（補助）にあります）。**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

**構築**

> 型：このプロジェクトの作業ルールに従って、商品の推薦のケースを小さい資源の設定（lite）で構築して。診断、環境の構築、データの取得、データの検査と分割、高速検査、小さな縦断確認の順に、1 つずつ実行し、各手順の成功・失敗と所要時間を表で報告して。失敗は成功と書かず、原因を示して。顧客の購買履歴の行は会話に出さないこと。ネットワークを使う手順は、実行の前に私に確認して。

**学習から評価まで**

> 型：商品の推薦の基準モデルとアイテム間の類似度（item-cosine）の比較モデルを学習して、それぞれを候補として固定し、識別子（digest）を控えて。dev での評価（主指標の値と、基準との比較）の結果を報告して。受入評価は人が行うので、実行しないこと。受入は 1 要求 2 候補までなので、やり直しはしないこと。判定が決まらない（inconclusive）や現状維持は正常な結果なので、合格にするために閾値や契約を変えないこと。

**結果の確認**

> 型：商品の推薦の学習と候補の固定の結果を読んで、各工程が最後まで進んだか、固定した候補の由来が欠けずにたどれるか、dev の主指標（Recall@10 など）を基準と比べてどうかを報告して。dev の値は探索で選んだ値を含みうる楽観的な値なので、その旨を添えて。合格や配備してよいとは書かないこと。評価報告がすでにあるなら、その判定と理由コードを要約して報告し、判定や閾値を変えないこと。

**実験ループは使えません。** recommendation_demo の実験ループの実行は、dev での比較がまだ無いため `case_not_supported`（終了 64）で拒否されます。調整できるパラメータ候補は ``train.item_cosine.neighbors`・`train.svd.n_components`・`train.svd.n_iter`・`train.repeat_weight`` です。変更を試すときは、`pipelines/recommendation_demo/params.yaml` の値を人が決めるか、対話セッションで Claude Code に**変更案と理由**を出させ、人が採否を決めてください（評価基準や契約は変えない）。

## 3. 学習・候補固定・評価

次のコマンドは、上の依頼で Claude Code が実行する内容のうち、受入評価を除く内容を、CLI（補助）として示したものです。

```bash
uv run factory pipeline run --case recommendation_demo

uv run factory candidate freeze --case recommendation_demo --model baseline \
    --request-id req-recommendation-1 --reservation-id res-recommendation-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case recommendation_demo --model item-cosine \
    --request-id req-recommendation-1 --reservation-id res-recommendation-cand       # → CAND
```

`pipeline run` は暗黙フィードバックを扱い、各顧客の最初の dev バスケットを評価します。`svd-32` も比較したい場合は `--model svd-32` で freeze します。

出力の読み方（`recommendation_demo` の主指標は Recall@10）：

- `verdict` が `pass` でも配備許可ではありません。`inconclusive` の主な理由は `threshold_pending`（閾値が人の決定待ち）です。
- 比較候補が基準を**上回らなければ現状維持**です。この環境では `item-cosine`（0.089）が基準（0.030）を上回りましたが、閾値が未決で `inconclusive` です。A/B は合成の応答での機構の検証だけで、実利用者の効果ではありません。

**人が実行する（Claude Code に頼まない）**：受入評価は人が行います。自分の operator token（role は `model_operator` か `evaluation_owner`）を尋ねられます。記録の実行者は認証した actor の id で、`--actor` は省けます（付ける場合は認証した id と一致させます）。詳しくは[README §4.5](README.md#45-人の操作と-operator-token)。

```bash
uv run factory acceptance --case recommendation_demo --candidate <基準のdigest> --request-id req-recommendation-1 --actor <自分のid>
uv run factory acceptance --case recommendation_demo --candidate <候補のdigest> --request-id req-recommendation-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. 実行する

### 4.1 1 候補を直接起動して試す（permit 不要）

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py recommendation_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 入力と出力

入力（`records` に 1 件以上、最大 256 件）：

```json
{"records":[{"customer_id":"c-demo","country":"United Kingdom","as_of":"2011-11-01T00:00:00Z","k":5,
  "history":[{"invoice_no":"600001","invoice_date":"2011-10-01T10:00:00Z","stock_code":"85123A","quantity":2,"unit_price":2.55},
             {"invoice_no":"600001","invoice_date":"2011-10-01T10:00:00Z","stock_code":"84029G","quantity":1,"unit_price":3.39}]}]}
```

`k` は 1〜50。`customer_id`・`country` は null 可。`history` は最大 5000 行。`as_of` より後の履歴は使いません。

応答の例（上の**合成の入力**に対するもので、品質の証拠ではありません）：

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"items":["85123A","84029G","82482","84406B","15056N"],"scores":[0.693,0.693,0.529,0.499,0.485],"fallback":"none"}]}
```

`scores` は非増加の順です。`fallback` は `none`／`unknown_customer`／`no_usable_history`。履歴が使えないときは、人気順などの代替になります。

### 4.3 説明（診断用）

```bash
uv run --frozen python -c "import json,sys; print(json.dumps(json.load(sys.stdin)['records'][0]))" \
    < /tmp/req.json > /tmp/record.json
uv run factory explain local --candidate <CAND> --input /tmp/record.json     # 保存しない。呼び出し側にだけ返す
curl -s -X POST http://127.0.0.1:8101/v1/explain -H 'content-type: application/json' -d @/tmp/req.json
```

局所説明は、履歴のバスケットを 1 つ除いたときの順位と score の変化です（最新 10 バスケットまで）。説明は診断であり、因果・合否・個人への処分の根拠にはなりません。

### 4.4 配備（人の承認が要る）

```bash
make demo CASE=recommendation_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

permit の発行と `release deploy` の手順は[README §5 ⑤⑥](README.md#5-共通の手順各手順書のコマンドの意味)にあります。A/B テストの割付単位は**顧客**です。`factory abtest template --case recommendation_demo --experiment-id <id> --salt <salt> --starts-at <ISO8601> --ends-at <ISO8601>` で計画の雛形を出し、人の値（MDE・ガードレールなど）を埋めてから `factory abtest register <plan_file>` します（値が未決のうちは `start` できません）。

## 5. 運用のときの注意

- A/B の割付は顧客単位の安定 hash で行い、割付・表示・fallback・結果を別々に記録します。主解析は当初割付に従います（ITT）。
- 履歴再生では、観測されていない施策の反実仮想報酬は作れません。推薦の CTR などは**合成の応答モデル**で機構を確かめるだけで、`simulated` と区別します。
- 顧客の識別子と購買履歴は、実運用では個人情報になり得ます。

## 6. 停止

- `make demo` / `factory serve`：そのターミナルで Ctrl-C。
- 工場全体：`make stop`。その後は人が `uv run factory resume --reason "<理由>"`（operator token が要る）で kill switch を解除します。
- 異常終了のあと：`uv run factory reconcile`。

## 7. 削除

**人が自分の端末で行います（Claude Code には頼まない）。** 先にサービスを止め、`du -sh` で大きさを確認します。共通の段階表と、消してはいけないものは[README §6](README.md#6-削除共通)にあります。

| 段階 | 消すもの（`recommendation_demo`） | コマンド | 戻し方 |
|---|---|---|---|
| 1 | （該当なし） | このケースは実験ループを使えないため、作業領域がありません | — |
| 2 | 期限切れの記録 | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | 戻らない |
| 3 | 学習結果 `.factory/work/recommendation_demo/` | `rm -rf .factory/work/recommendation_demo` | `pipeline run` で再生成 |
| 4 | `.factory/data/raw/online-retail`（約 45 MB）と `.factory/data/derived/online-retail`（約 6 MB） | `rm -rf .factory/data/raw/online-retail .factory/data/derived/online-retail` | `make fetch CASE=recommendation_demo` |
| 5 | `.factory/` 全体 | `rm -rf .factory` | **戻らない（証拠も消える）** |

45 MB と最も大きい取得データです。再取得にはネットワークが要ります。

削除したあとは、README §6.3 の確認（`fetch --offline`、`lifecycle audit`、`make doctor`）を行います。

## 8. このケースの落とし穴

- 学習に使う顧客は `lite` で最大 500 人です。カタログと人気順の基準は全 train の品揃えを使います。
- 履歴に `as_of` より後の購入を含めないでください（未来の漏洩）。
- 推薦のオフライン指標の向上は、実利用者の CTR や売上の向上を意味しません。

## 9. 確認状況

| 手順 | 状況 | 根拠・備考 |
|---|---|---|
| `make check` | ◎ | 終了 0（確認時の内容：ruff・mypy・schema・fast tests。型検査はその後tyに替わり、tyでのこの手順は未確認） |
| `fetch` / `smoke` | ○ | 取得済みのデータが `.factory/data` に存在、`smoke` は全件回帰 T05 に含まれる |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | M5 の実行記録（DVC の時代）。今回は再実行していない。M7 で `pipeline run` は Temporal に切り替わった（6 ケースの fixture で、出力は DVC の記録と一致。J04）。この case の実データでは再実行していない（開発者向け：[ADR-0065](../../../dev/adr/0065-m5-results.md)） |
| `serve` → `/readyz`・`/v1/predict`・`/v1/explain` | ◎ | `scripts/user/case_sample_request.py` の合成入力で 3 つとも 200 |
| `explain local` | △ | `/v1/explain`（HTTP）で ◎。`explain local` は `nlp_demo` のみ ◎ |
| 実験ループ（Claude） | △ | `devcompare.SUPPORTED` が `anomaly_demo`・`forecast_demo` のみ（`fraud_demo` で拒否を実測、このケースは未実行） |
| `make demo`（permit なし） | ○ | `waiting_human`（終了 75）で止まった記録 |
| permit 発行・`release deploy`・`rollback` | △ | **permit は 1 件も出ていない**。手順は `--help` と runbook からの記述 |
| 削除（段階 1〜6） | △ | 実行していない。`lifecycle audit` のみ ◎（残存なし、終了 0） |
