# ADR-0087: Hugging Faceのデータセットとモデルの取込み（M21）

- 関連：[ADR-0076](0076-quick-modeling.md)、[ADR-0079](0079-ports-adapters-plugins.md)、[ADR-0083](0083-plugin-project-environment.md)
- 仕様：[設計04](../../design/04-cases-data.md)・[設計10](../../design/10-security.md)・[設計18](../../design/18-quick-modeling.md)（M21のD08で追記する）。計画：[m21.md](../plan/m21.md)

## 状態

採用・実装済み（M21、2026-12-14。状態の正本は`tasks/<ID>.yaml`のD05〜D08・T21で、この文書は結果を主張しない）。依頼（2026-12-11）に基づく。**Hugging Faceへの実接続は未確認**（許可一覧が空）。pluginのdigestの承認と許可一覧への登録は人が行う。

## 背景（現状の調査）

- 取得元はUCIとGitHubの許可一覧だけ。Hugging Faceのモデルは固定の2件（`assets/models.yaml`、commit SHA固定、safetensors）で、汎用の取込みは無い。`datasets`ライブラリは依存に無い。
- 利用者の自分のデータは`factory quick run`（CSV・TSV・Parquet）だけ。
- 既存の弱点：モデルの検査がlockと版を照合せず、版を変えても「cached」になりうる。`HF_TOKEN`が環境にあると送られうる。

## 決定

1. **人が許可一覧に登録したものだけを取り込む**（依頼者の決定）。`contracts/hf/allow-list.yaml`（保護path）に、id・種類・repo・**commit SHA**・file名と大きさとSHA-256・ライセンス・用途・個人データの有無・承認者・日付を持つ。branchとtagは拒否する。
2. **ライセンスの関門**：人が決めたSPDXの集合だけを通す。無し・`other`・非商用・gatedは拒否する。ライセンスの表示は、学習データの権利の確認ではない（権利は人が確認する）。
3. `factory hf inspect <repo> --revision <sha>`はmetadataだけを読み、登録の案を出す。行やcardの本文は出さない。`factory fetch --asset hf:<id>`が既存のdownload経路で取得する（fileごとの上限、hostの許可）。tokenは送らない（v1ではprivate・gatedを扱わない）。
4. **形式**：モデルはsafetensorsと設定・tokenizerだけ。pickle・`*.py`・`auto_map`・`trust_remote_code`は拒否。データはParquet（とCSV）をpyarrowで読む。loading scriptは実行しない。
5. **使い道（v1）**：dev評価のquickだけ。表形式は`quick run --asset hf:<id> --target <列>`。文章の列は、固定したencoderで埋め込みを作るplugin（別process。network無しは**宣言とレビューで、hostは遮断しない**。実際の統制はdigestを人がコードを読んで承認すること）を通し、`--text-column`・`--encoder hf:<id>`で使う。fine-tuningはしない。受入・配備には接続しない。
6. 先に既存の弱点を直す（D04）。

## 限界

- 実接続の確認は人が`network`の明示で行う。redirect先のhostは実測して許可に足す。
- 埋め込みはplugin hostの入出力の上限があり、大きなデータは扱えない。
- D07の独立レビュー（2026-12-14）で、強制kill後に文章が`work/`に残る穴を見つけ、起動・再開のたびの掃除で塞いだ。token数の上限は呼び出しごとに見つかる（早期ではない）。
- 画像・音声・入れ子の列は扱わない。

## 人の決定が要るもの

許可するライセンスの集合、個人データを含むdatasetの扱い、各repoの登録、pluginのdigestの承認。

## 検証

[m21.md](../plan/m21.md)の各taskの受入シナリオと、回帰T21。通常の検査はnetworkを使わない（偽の転送）。
