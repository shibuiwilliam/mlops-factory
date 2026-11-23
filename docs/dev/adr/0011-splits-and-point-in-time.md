# ADR-0011: 固定分割、漏洩ゲート、時点整合性

- 状態：採用（2026-11-14、D02）
- 実装：`src/mlops_factory/data/{split,validate,cases,build}.py`（`split/1.0.0`）、`factory data split`
- データカード：`docs/user/cards/data/<case>.md`（生成物）

## 決定

- **決定的な割当て**：各row/groupに`u = SHA-256(seed:key)/2^64`を与え、層ごとにuの順で正確な比率で切る。ファイルの行順に依存しない。比率・cutoff・groupingは各data契約（C02）で固定し、dev探索より前に適用した。
- **ケース別の規則（実データで適用、件数はtrain/dev/acceptance）**

| case | 規則 | 件数 | 除外・注記 |
|---|---|---|---|
| anomaly | `Machine failure`で層化した60/20/20、seed 20261114 | 6000/2000/2000 | train内の故障203件はfitに使わない（記録） |
| fraud | 日単位で時間順に60/20/20 | 13540/4507/4508（lite） | train末時点で未到着のtrainラベルを計数 |
| forecast | 時間cutoff（train<2012-05-01≤dev<2012-09-01≤acceptance<2013-01-01）。17,544時間の等間隔gridへalign | 11664/2952/2928 | 欠測165時間は評価不能としてcoverageへ。horizon 1hの境界purgeは0件 |
| recommendation | invoiceの最小時刻でcutoff（train<2011-09-01≤dev<2011-11-01≤acceptance≤2011-12-09）。invoiceを分断しない | 225558/89236/81543行 | 取消9,288、数量≤0 1,336、単価≤0 2,517、非商品code 2,950、CustomerID欠損135,080（重複計上あり） |
| vision | 公式trainをlabel層化で90/10、公式testをacceptance | 54000/6000/10000 | 完全重複画像の分割またぎは0 |
| nlp | 正規化本文（小文字化・数字置換・記号/空白の圧縮）の重複群で層化group分割60/20/20 | 3315/1153/1106 | 5,574件・5,103群、重複群に属する行789、ラベル混在群0 |

- **受入集合の置き場**：acceptance行とそのラベルは`.factory/operator/acceptance/<case>/`へ書き、dev側の`.factory/data/splits/<case>/`と分ける。hook・policyはoperator配下の読取りを拒否する。nativeでは同一UIDの論理分離にすぎないことをデータカードに明記した。
- **原ラベルとレビューラベル**：レビューラベルは別dataset（`.factory/data/labels/review/<case>.parquet`、kind `labels_review`、空で開始）。F01/F02が書く。
- **漏洩ゲート**（`validate.py`）：禁止列の特徴利用、目的変数の再現（forecastでは`casual+registered = cnt`を検出し、両列が禁止であることを確認）、group/invoiceの分割またぎ、打ち切り不変性による未来rollingの検出、`available_at <= prediction_at`によるラベル利用の検査（未到着は陰性にしない）、版付きラベルの時点ビュー（後日の訂正を先取りしない）、schemaの異なるsnapshotの結合拒否、変換器のfit対象行のdigest照合。
- **時刻**：Bike SharingとOnline Retailの時刻はtimezoneが提供されていない。名目上の現地時刻をUTCとして扱う再生上の仮定を契約とデータカードに記録した（DST変換をしない）。
- **manifest**：`<case>-split`（kind `split`）は親に元資産manifestのdigestを持ち、分割コードのdigestと分割パラメータのdigestを`transforms`に、除外と件数を記録する。

## 検証

`tests/unit/test_split_and_gates.py`（決定性・順序非依存・比率、時間順の連続性、cutoffとpurge、group分割、各ゲート、schema検査、小売fixtureの除外）、`tests/integration/test_splits_real.py`（実データを一時projectで再構築：全行の一意な割当て、acceptanceの分離、manifestのdigest、規則の成立、ゲートの記録、レビューdataset、データカード、決定性）。
