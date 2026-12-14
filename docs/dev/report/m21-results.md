# M21の結果：Hugging Faceのdatasetとモデルの取込み

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`。この文書は状態を主張しない。決定は[ADR-0087](../adr/0087-huggingface-import.md)、計画は[m21.md](../plan/m21.md)、手順書は[huggingface.md](../../user/guides/huggingface.md)。

## 実施したtask（レーンで検証し、完了を記録した）

| task | 内容 | 検証の要点 |
|---|---|---|
| D05 | 許可一覧（`contracts/hf/allow-list.yaml`）・ライセンスの関門・`factory hf inspect`・`factory fetch --asset hf:<id>` | 偽の転送で試験。branch・tag・gated・一覧外・pickle・py・`auto_map`・大きすぎるfileを拒否。tokenは送らず記録に残さない |
| D06 | `factory quick run --asset hf:<id>` | 取得済みで一覧と一致するdatasetだけを入力にでき、出所を記録し値は出さない |
| D07 | plugin `text-embed`（固定したencoderで文章の列を埋め込む）、`--text-column`・`--encoder` | 50試験。別process、有界（行5万・文字4千・token 512・model 192 MiB）、文章と埋め込みの値を記録に出さない（canary） |
| D08 | 設計04・10・18の追記、手順書（日英）、`tests/unit/test_d08_hf_docs.py` | 92試験。文書のcommand・option・理由コード・数値をコードと照合。英語版はfresh |
| T21 | 全件回帰 | `tasks/T21.yaml`が正本（経過は下） |

## 変えなかったもの

評価基準・承認policy・予算上限・契約v1・M5の証拠、受入評価（M21では実行しない）。`--data`の既存の経路のdigestと挙動。

## 独立レビューで見つけて直した欠陥（完了の前）

| task | 欠陥 |
|---|---|
| D07 | 強制kill・OOM後に文章が`work/text_embed/`に残る（起動・再開のたびの掃除を足した）。「networkが全く無い」と書いていたが、hostは遮断しない（「宣言とレビューで、強制ではない」に直した。digestを計算し直した）。chunkをバイト数で切る（`ensure_ascii`の12倍の膨らみで、hostの入力上限を超えて原因不明の拒否になりうる）。memory規則を早く検査。入力過大に専用の理由コード |
| D08 | 出力の記述の過大（provenance.jsonには目的・承認者等の生のtextも入る）、quickのprofile別の上限の欠落、拒否の順序の誤り（encoder→pluginの順）、標準エラーに出ない`why`を出ると書いていた、試験の`code_exists`が部分文字列で通る、数値が行に結び付いていない |

## 限界・人の決定が要るもの

- **Hugging Faceへの実接続は未確認**（許可一覧`contracts/hf/allow-list.yaml`が空。許可するライセンスの集合・個人データを含むdatasetの扱い・各repoの登録は人が決める）。redirect先のhost（`HF_DOWNLOAD_HOSTS`）とmetadata APIの形は、コードから推測した値で実測していない。実接続の確認の手順は手順書の8章。
- **plugin `text-embed`のdigestは人が承認する**（`contracts/plugins/allow-list.yaml`には入れていない。承認の前は`quick --encoder`が`path_refused plugin_not_allowed`ではなく、先に`encoder_not_listed`で拒否される）。現在のdigestは`plugins/text_embed/factory-plugin.toml`の`distribution_digest`（ヘッダの文言を直したので、2026-12-14の引継ぎの値から変わった）。
- token数の上限は、pluginの呼び出しごとに見つかる（早期ではない）。大きな入力の埋め込み時間は未計測。
- 保護pathの変更（承認済み）：D05・D07で`contracts/`・`src/mlops_factory/{data,quick}/`等。

## 回帰T21の経過

| 回 | 結果 | 原因と対処 |
|---|---|---|
| 1 | 不合格 | 並走作業の負荷で3600秒の期限に達した（直列の再実行と静的検査が走れなかった）。落ちた実試験は`test_v07_s3_objectstore`の1件（再実行では合格）とOpenAPI系 |
| 2 | 不合格 | `discovery.project`↔`discovery.ranking`のimport循環（層の試験の上限49→51）。登録方式に直した |
| 3 | **合格** | 9,314＋3,389＋87＋742件。OpenAPI系7試験は並列で落ち、直列の再実行で合格（下の未解決を参照） |

## 未解決：OpenAPI系の試験が並列でだけ落ちる（M20のT20には無かった）

`test_y01_console_app`・`test_y03_web_scaffold`・`test_y04_views`・`test_y09_open_read_ui`のOpenAPI比較（`console/openapi.json`と`openapi_document()`の一致）が、並列（`-n 14`）の1回目で落ち、レーンの直列の再実行で合格する（T21の3回目とT22で、静かな機械でも出た）。落ちた差分は`metric_direction`等のenumの並び（`maximize`・`minimize`の順）。`quick`は`Literal["minimize","maximize"]`、他は`Literal["maximize","minimize"]`で、`Literal`は集合として等しいため、どこかのcacheが先に作られた並びを共有する疑いがある。**再現できていない**：import順を変えた新しいprocess（6通り）、ハッシュseed（0〜5）、新しい試験を全て同じprocessで走らせた後のOpenAPI試験、のどれでも一致した。並びを統一する変更も試したが、再現しなかったので入れていない（根拠が無いため）。T22・T21の判定はレーンの規則（1回の直列の再実行で合格）による。次の人は、並列の全件で落ちるworkerのtest順（`-n 14`のlog）から汚染源を探す。