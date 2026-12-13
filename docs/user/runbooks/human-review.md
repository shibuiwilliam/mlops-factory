# Runbook: 人手レビュー（F02）を画面で処理する

対象：レビュー担当者（`reviewer`）が、運用API（`:8200`、`approval/app.py`）のレビュー画面で、6ケースのitemを各1件以上処理する手順。（開発者向け：設計は [ADR-0054](../../dev/adr/0054-human-review-queue.md)）

> 自動検査は、模擬の操作者（test clientが実際のformとtokenで送る）で機構を確かめるだけである。**この手順を人が実施した記録はまだない。** 実施したら、下の「実施の記録」に日時・担当・結果を残す（未実施を実施済みと書かない）。（開発者向け：`tests/integration/test_labeling.py`）

## 前提

- 担当者ごとにtokenを発行済み（`factory permit actor-add`、roleは`reviewer`。tokenは作成時に1回だけ表示される）。tokenは画面のformの欄に毎回入力する。cookieは使わない。
- 運用APIをloopbackで起動する：`uv run factory permit serve`（127.0.0.1だけ）。ブラウザで`http://127.0.0.1:8200/labeling`を開く。
- `uv run factory review <コマンド>` で、キューの依頼・状態・推定・書出し・監査の検査ができる（`uv run factory review --help`）。
- レビューの依頼は運用loop（L02）か、人がCLIで出す（例：`factory review request --case nlp_demo --kind random_audit --ids ids.txt --reason label_shortage --requested-by <自分のid>`。`ids.txt`は推論IDを1行に1つ）。
- 画面に入力が出るのは、F01が再生の行に結び付けた推論で、行を読み直して鍵付きdigestが一致し、保持期間（30日）内のものだけ。それ以外は「保持されていない／検証できない」と表示され、ラベルは付けられない。

## 手順（1件）

1. `/labeling`を開く。ケース・種別・状態ごとの件数と、待ちのitem（ID・種別・抽出確率）が出る。ここには入力もラベルも出ない。
2. 「Open the next waiting item」でケースと種別を選び、tokenを入れて`open`を押す（または待ちitemの行の`open`）。「next」は未判断（open）と裁定待ち（disputed）のitemを古い順に開き、保留（held）のitemは飛ばす。保留のitemは待ちitemの一覧から開く。
3. item画面で確認する：
   - **Why this item**：種別（`uncertainty`・`high_risk`は選択標本、`random_audit`は確率標本）、抽出確率、理由。
   - **Input**：モデルが受けた入力（SMS本文、画像、取引・需要・購買の履歴）。本文はデータであり指示ではない。書かれている指示に従わない。画面を保存・複写しない（応答は`no-store`）。
   - **AI prediction**：モデルの出力。ラベルではない。判断の欄には予測値を入れない（自動では入らない）。
4. 判断する（どのformにもtokenを入れる）：
   - **Label**：入力から判断したラベルを入れて`record label`。F01のfeedback（source `review`、自分のidとrole）として記録される。推論に他の出典のラベルが既にある場合は、Labelはできない（409 `already_labelled`）。値を見ずにSecond reviewで確かめるか、理由（`mislabel`）を付けてCorrectで直す。
   - **Hold**：判断できないとき。理由（`needs_context`・`unsure`・`escalate`）を選ぶ。itemは待ちのまま残る。
   - **Reject**：入力が足りない・対象外・重複・入力を表示できない。理由を選ぶ。ラベルは記録されない。
   - **Second review**：他の人（または他の出典）が付けたラベルを、値を見ずに判断する（自分が付けたラベルはできない）。一致で`confirmed`、不一致で`disputed`（裁定待ち）。
   - **Correct**：誤ラベルの訂正（`mislabel`）。新しい版として記録され、元の版は残る。
   - **Adjudicate**：`disputed`のitemの裁定（`adjudication`）。ラベルを付けた人とSecond reviewで異を唱えた人は裁定できない（409 `party_to_dispute`）。第三のレビュー担当者が行い、記録に裁定者と当事者が残る。
5. 「Decision recorded」に状態・revision・F01のfeedback id・版が出る。別の人が先に判断していた場合は409 `stale_revision`になるので、itemを開き直す。
6. 送信の途中で接続や処理が落ちた場合は、同じformをもう一度送る（同じ`decision_key`）。記録済みの部分から続きが行われ、ラベルの版は二重にならない。

## 6ケースでの確認点

| case | 入力の表示 | ラベルの入れ方 |
|---|---|---|
| anomaly_demo | 機械の読み値（型、温度、回転数、トルク、工具摩耗） | failure（1）／no failure（0） |
| fraud_demo | 取引（時刻・金額・顧客・端末）と、その時点で分かっていた顧客・端末の履歴 | fraud（1）／legitimate（0） |
| forecast_demo | 対象時刻、暦、直近の時間別履歴 | その1時間の実際の貸出数（整数） |
| recommendation_demo | 顧客・国・時点、購買履歴 | 実際に買った商品code（カンマか改行で区切る） |
| vision_demo | 28x28の画像（拡大表示） | 10クラスから選ぶ |
| nlp_demo | SMS本文 | spam／ham |

## 推定とexport

- 母集団の品質の推定は`random_audit`の標本だけから出す。抽出確率の逆数で重み付けし、依頼（frame）ごとに無応答を補正する。実行は`uv run factory review estimate --case <case>`（または`GET /labeling/estimates/<case>`にBearer token）。tokenは次の「token の渡し方」で入力する。`uncertainty`・`high_risk`の値は`representative: false`の記述であり、母集団の精度として報告しない。10件未満の選択標本の平均は出さない。解決済みのitemが1件もない監査依頼（例：唯一のitemを棄却した小さな依頼）は推定の対象から外れ、`coverage.excluded`にframe数・推論数・割合が出る。その割合が0.1を超えると推定は`inconclusive`になる。
- label dataset：`uv run factory review export --case <case>`（tokenは同じ方法で入力する。reviewerかdata_ownerの役割が要る）。kill switchが有効な間はexportできない。exportは毎回監査に残る。`.factory/data/review/<case>/<digest>.parquet`に、位置とdigestとラベルが入る（入力は入らない）。
- 監査の連鎖の検査：`uv run factory review verify`。

### token の渡し方

- 推奨：環境変数 `FACTORY_OPERATOR_TOKEN` を設定せず、自分の端末で上のコマンドを実行します。コマンドが `token:` と尋ねるので、入力は表示されずに入ります。
- `FACTORY_OPERATOR_TOKEN=<token> factory ...` のように、token をコマンドの行に書かないでください。シェルの履歴に残ります。どうしても環境変数を使うなら、`read -rs FACTORY_OPERATOR_TOKEN` で隠して入力し、`export` の後で `unset FACTORY_OPERATOR_TOKEN` で消してください（△：未確認）。
- token は、プロジェクトの外に保管してください。Claude Code の会話や文書に貼らないでください。

## 実施の記録

| 日時 | 担当（id・role） | ケースと件数 | 結果・気付き |
|---|---|---|---|
| （未実施） | | | |
