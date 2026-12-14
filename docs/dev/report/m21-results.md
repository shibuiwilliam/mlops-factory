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
