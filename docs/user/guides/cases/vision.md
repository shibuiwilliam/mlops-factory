# vision_demo：衣料画像の 10 分類の手順書（構築 → 実行 → 削除、Claude Code 併用）

共通の前提・コマンドの意味・削除の考え方は[README](README.md)にあります。この文書は **`vision_demo` ケース固有の値と注意**を持ちます。確認状況は[末尾の表](#9-確認状況)にあります（◎ 今回実行、○ 以前の実行記録、△ 未実行の記述）。

## 0. このケースの要点

| 項目 | 内容 |
|---|---|
| 題材 | 28×28 のグレースケール画像から、10 種類の衣料に分類する |
| データ | Fashion-MNIST（train 60,000 / test 10,000、MIT）。`lite` は同じ層化部分集合 2,000 枚で 3 モデルを学習。公式 test は受入用 |
| モデル（`--model` に渡す名前） | `baseline`（画素の線形分類）、`cnn`（小型 CNN、既定）、`mobilenet`（公開 MobileNetV3 の転移学習） |
| 主指標 | macro-F1（主）、accuracy・クラス別 Recall（副） |
| 入力 → 出力 | PNG（base64、16,384 バイト以下）→ `label`（0〜9）・`score_0`〜`score_9` |
| Claude Code の実験ループ | **なし**（`case_not_supported`） |
| この環境の結果（M5、`lite`） | 基準 macro-F1 0.798、`cnn` 0.630 で `inconclusive`（閾値未決）→ **現状維持**。負荷 p95 17.9 ms、5xx 0 |
| 人の決定待ち | 評価閾値 |

## 1. 構築

```bash
make doctor PROFILE=lite
make setup PROFILE=lite        # ネットワーク
make fetch CASE=vision_demo         # ネットワーク：画像は公開サイトから（約 29 MB）、backbone は Hugging Face の `timm/mobilenetv3_small_100.lamb_in1k` から（約 10 MB）
uv run factory data split --case vision_demo   # offline：生データを検査して分割し、manifest を書く（学習に必要）
make check
make smoke CASE=vision_demo
```

- MobileNetV3 の重みは固定した revision と digest で取得し、使う前に manifest を検査します（`trust_remote_code` は使わない）。
- 取得後の保存先と目安のサイズ（この環境）：`.factory/data/raw/fashion-mnist` 約 29 MB、`.factory/models/mobilenetv3_small_100` 約 10 MB、`.factory/work/vision_demo` 約 108 MB
- `make smoke` は小さな固定データでの縦断確認で、モデルの品質は見ません。

## 2. Claude Code に頼む

プロジェクトで `claude` を起動し、次のように依頼します（共通の注意は[README §4](README.md#4-claude-code-の使い方共通)）。 下は書き方の型で、コマンドは書かず、目的・守ってほしい制約・報告してほしいことを文で書きます（コマンドは § 3 の CLI（補助）にあります）。**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

**構築**

> 型：このプロジェクトの作業ルールに従って、衣料画像の分類のケースを小さい資源の設定（lite）で構築して。診断、環境の構築、データの取得、データの検査と分割、高速検査、小さな縦断確認の順に、1 つずつ実行し、各手順の成功・失敗と所要時間を表で報告して。失敗は成功と書かず、原因を示して。画像のバイト列や base64 は会話に出さないこと（集計値だけ）。ネットワークを使う手順は、実行の前に私に確認して。

**学習から評価まで**

> 型：衣料画像の分類の画素の線形分類の基準と小型 CNN の比較モデルを学習して、それぞれを候補として固定し、識別子（digest）を控えて。dev での評価（主指標の値と、基準との比較）の結果を報告して。受入評価は人が行うので、実行しないこと。受入は 1 要求 2 候補までなので、やり直しはしないこと。判定が決まらない（inconclusive）や現状維持は正常な結果なので、合格にするために閾値や契約を変えないこと。

**結果の確認**

> 型：衣料画像の分類の学習と候補の固定の結果を読んで、各工程が最後まで進んだか、固定した候補の由来が欠けずにたどれるか、dev の主指標（macro-F1）を基準と比べてどうかを報告して。dev の値は探索で選んだ値を含みうる楽観的な値なので、その旨を添えて。合格や配備してよいとは書かないこと。評価報告がすでにあるなら、その判定と理由コードを要約して報告し、判定や閾値を変えないこと。

**実験ループは使えません。** vision_demo の実験ループの実行は、dev での比較がまだ無いため `case_not_supported`（終了 64）で拒否されます。調整できるパラメータ候補は ``train.cnn.epochs`・`batch_size`・`lr`・`hflip_p`、`train.mobilenet.epochs`・`lr`・`weight_decay`` です。変更を試すときは、`pipelines/vision_demo/params.yaml` の値を人が決めるか、対話セッションで Claude Code に**変更案と理由**を出させ、人が採否を決めてください（評価基準や契約は変えない）。

## 3. 学習・候補固定・評価

次のコマンドは、上の依頼で Claude Code が実行する内容のうち、受入評価を除く内容を、CLI（補助）として示したものです。

```bash
uv run factory pipeline run --case vision_demo

uv run factory candidate freeze --case vision_demo --model baseline \
    --request-id req-vision-1 --reservation-id res-vision-base       # → 出力の "candidate" を BASE として控える
uv run factory candidate freeze --case vision_demo --model cnn \
    --request-id req-vision-1 --reservation-id res-vision-cand       # → CAND
```

`pipeline run` は 3 モデルとも学習します（`torch` を使う CPU 学習、`torch_threads: 2`）。このケースは学習が最も重いので、**他のケースと並行して実行しない**でください。`mobilenet`（30 epoch）を freeze して比べたい場合は `--model mobilenet` を使います。

出力の読み方（`vision_demo` の主指標は macro-F1）：

- `verdict` が `pass` でも配備許可ではありません。`inconclusive` の主な理由は `threshold_pending`（閾値が人の決定待ち）です。
- 比較候補が基準を**上回らなければ現状維持**です。この環境では `cnn`（0.630）が基準（0.798）を下回りました（`cnn` は 1 epoch の `lite` 設定）。現状維持が正常な結果です。

**人が実行する（Claude Code に頼まない）**：受入評価は人が行います。自分の operator token（role は `model_operator` か `evaluation_owner`）を尋ねられます。記録の実行者は認証した actor の id で、`--actor` は省けます（付ける場合は認証した id と一致させます）。詳しくは[README §4.5](README.md#45-人の操作と-operator-token)。

```bash
uv run factory acceptance --case vision_demo --candidate <基準のdigest> --request-id req-vision-1 --actor <自分のid>
uv run factory acceptance --case vision_demo --candidate <候補のdigest> --request-id req-vision-1 --baseline <基準のdigest> --actor <自分のid>
```

## 4. 実行する

### 4.1 1 候補を直接起動して試す（permit 不要）

```bash
uv run factory serve --candidate <CAND> --port 8101            # 別の端末で。Ctrl-C で停止
curl -s http://127.0.0.1:8101/readyz
uv run --frozen python scripts/user/case_sample_request.py vision_demo > /tmp/req.json
curl -s -X POST http://127.0.0.1:8101/v1/predict \
     -H 'content-type: application/json' -d @/tmp/req.json
```

### 4.2 入力と出力

入力（`records` に 1 件以上、最大 256 件）：

```json
{"records":[{"image_png":"<28x28 グレースケール PNG の base64>"}]}
```

PNG は 28×28 の 8 ビット・グレースケールで、base64 のデコード後 16,384 バイト以下。`scripts/user/case_sample_request.py vision_demo` が、合成の PNG を生成します。

応答の例（上の**合成の入力**に対するもので、品質の証拠ではありません）：

```json
{"candidate":"sha256:…","model_version":1,"predictions":[{"label":8,"score_0":0.220,"score_1":0.0006,"…":"score_9 まで"}]}
```

`label` は Fashion-MNIST のクラス番号：0 T-shirt/top、1 Trouser、2 Pullover、3 Dress、4 Coat、5 Sandal、6 Shirt、7 Sneaker、8 Bag、9 Ankle boot。サンプルは**生成した縞模様**で、実際の衣料画像ではないため、`label` に意味はありません。

### 4.3 説明（診断用）

```bash
uv run --frozen python -c "import json,sys; print(json.dumps(json.load(sys.stdin)['records'][0]))" \
    < /tmp/req.json > /tmp/record.json
uv run factory explain local --candidate <CAND> --input /tmp/record.json     # 保存しない。呼び出し側にだけ返す
curl -s -X POST http://127.0.0.1:8101/v1/explain -H 'content-type: application/json' -d @/tmp/req.json
```

局所説明は 4×4 画素の patch（49 個）を 0 にしたときの、予測クラスの確率の低下です。画像そのものは保存せず、記録には patch の位置と score・digest だけを残します。説明は診断であり、因果・合否・個人への処分の根拠にはなりません。

### 4.4 配備（人の承認が要る）

```bash
make demo CASE=vision_demo PROFILE=lite       # permit が無いと waiting_human（終了 75）で待機。配備はしない
```

permit の発行と `release deploy` の手順は[README §5 ⑤⑥](README.md#5-共通の手順各手順書のコマンドの意味)にあります。評価閾値が未決で、候補も基準を上回っていないため、この環境では permit を出す状況ではありません。

## 5. 運用のときの注意

- 入力の画像は、サービスの記録にも本文として保存されません（アクセス制限された入力参照と特徴量の要約だけ）。
- 人手レビューの画面では、画像そのものが**レビュー担当者にだけ**表示されます。画面を保存・複写しないでください。
- 入力の分布（画素の統計）は、ドリフト検知で見ます。

## 6. 停止

- `make demo` / `factory serve`：そのターミナルで Ctrl-C。
- 工場全体：`make stop`。その後は人が `uv run factory resume --reason "<理由>"`（operator token が要る）で kill switch を解除します。
- 異常終了のあと：`uv run factory reconcile`。

## 7. 削除

**人が自分の端末で行います（Claude Code には頼まない）。** 先にサービスを止め、`du -sh` で大きさを確認します。共通の段階表と、消してはいけないものは[README §6](README.md#6-削除共通)にあります。

| 段階 | 消すもの（`vision_demo`） | コマンド | 戻し方 |
|---|---|---|---|
| 1 | （該当なし） | このケースは実験ループを使えないため、作業領域がありません | — |
| 2 | 期限切れの記録 | `uv run --frozen python -m mlops_factory.lifecycle ttl` → `... audit` | 戻らない |
| 3 | 学習結果 `.factory/work/vision_demo/` | `rm -rf .factory/work/vision_demo` | `pipeline run` で再生成 |
| 4 | `.factory/data/raw/fashion-mnist`（約 29 MB）と `.factory/models/mobilenetv3_small_100`（約 10 MB） | `rm -rf .factory/data/raw/fashion-mnist .factory/models/mobilenetv3_small_100` | `make fetch CASE=vision_demo` |
| 5 | `.factory/` 全体 | `rm -rf .factory` | **戻らない（証拠も消える）** |

`.factory/work/vision_demo` は約 108 MB と最も大きい作業領域です（段階 3）。固定した候補の bundle には backbone が含まれるので、モデルを消しても `serve` はできます。新しい候補を作る（学習・freeze）ときは再取得が要ります。

削除したあとは、README §6.3 の確認（`fetch --offline`、`lifecycle audit`、`make doctor`）を行います。

## 8. このケースの落とし穴

- 公式 test は**受入用**です。学習・調整に使いません（評価器だけが読みます）。
- 1 epoch の `cnn` は `lite` の設定で、精度の上限を示すものではありません。
- 画像の入力サイズ・形式が違うと 422 で拒否されます。

## 9. 確認状況

| 手順 | 状況 | 根拠・備考 |
|---|---|---|
| `make check` | ◎ | 終了 0（確認時の内容：ruff・mypy・schema・fast tests。型検査はその後tyに替わり、tyでのこの手順は未確認） |
| `fetch` / `smoke` | ○ | 取得済みのデータが `.factory/data` に存在、`smoke` は全件回帰 T05 に含まれる |
| `pipeline run` / `candidate freeze` / `acceptance` | ○ | M5 の実行記録（DVC の時代）。今回は再実行していない。M7 で `pipeline run` は Temporal に切り替わった（6 ケースの fixture で、出力は DVC の記録と一致。J04）。この case の実データでは再実行していない（開発者向け：[ADR-0065](../../../dev/adr/0065-m5-results.md)） |
| `serve` → `/readyz`・`/v1/predict`・`/v1/explain` | ◎ | `scripts/user/case_sample_request.py` の合成入力で 3 つとも 200 |
| `explain local` | △ | `/v1/explain`（HTTP）で ◎。`explain local` は `nlp_demo` のみ ◎ |
| 実験ループ（Claude） | △ | `devcompare.SUPPORTED` が `anomaly_demo`・`forecast_demo` のみ（このケースは未実行） |
| `make demo`（permit なし） | ○ | `waiting_human`（終了 75）で止まった記録 |
| permit 発行・`release deploy`・`rollback` | △ | **permit は 1 件も出ていない**。手順は `--help` と runbook からの記述 |
| 削除（段階 1〜6） | △ | 実行していない。`lifecycle audit` のみ ◎（残存なし、終了 0） |
