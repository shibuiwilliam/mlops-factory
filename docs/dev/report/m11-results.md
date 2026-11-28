# M11の結果：Quick modeling（表形式データの素早い検証）

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`、一覧は[status.md](../plan/status.md)。この記録の日付は2026-11-28〜29。この文書は状態を断定せず、実装した範囲・しなかった範囲・限界を述べる。計画は[m11.md](../plan/m11.md)、決定は[ADR-0076](../adr/0076-quick-modeling.md)、仕様は[設計18](../../design/18-quick-modeling.md)、利用者向けの手順書は[quick-modeling.md](../../user/guides/quick-modeling.md)。

## 1 依頼

Quick modelingの追加：データと目的変数と最小限のパラメータから、データ分割・特徴量・ベースライン・ハイパーパラメータ探索・評価・記録・レポートまでを自動で行う。実行名は`{YYYYMMDD}-{uuid4}`で、各実行は単独で記録する。目的は、モデル開発の価値を簡単に検証すること。

評価基準・承認policy・予算上限・契約v1・M5の証拠は変えない。M11でも受入評価は実行しない。quickは6ケースの受入・permit・配備・Registry・候補の固定に接続しない。

## 2 実装した範囲

`factory quick run|list|show|report`と、`src/mlops_factory/quick/`のパッケージ（取り込み・データの理解・分割・screen・特徴量・ベースライン・探索・最終の評価・記録・レポート・排他・kill switch・監査・checkpointと再開）。task別の状態は`tasks/`が正本（H14、A01〜A07、K13、T11）。

## 2.1 状態（2026-11-29の記録）

M11の全task（H14、A01〜A07、K13、T11）がdoneで、全件回帰T11が合格した。T11：pytest（全tier・オフライン）2222.1秒・終了コード0、`factory check` 592.6秒・終了コード0、S1 5042/5042・S2 2422/2422・S3 87/87・S4 186/186。証拠は`tasks/evidence/T11.json`。一覧は[status.md](../plan/status.md)（done 141）。

## 3 開発の経過で見つかり、直したもの

各taskは、実装役（Sonnet）→独立した読み取り専用のレビュー（Sonnet）→指摘を実装役へ戻す→`make verify`→`task done`の順で進めた。文書はHaikuが下書きし、事実はSonnetがコードと照合した。

- **A04**：最初の実装は、区間に加えてラベルの置換検定を`better`・`worse`の条件にしていたが、仕様に無く、rmse・mae・log_loss・r2で`worse`・`better`が出なくなる校正の欠陥があった（再現）。取り除いて仕様（区間だけ）に戻した。ほかに、読み込み時のdigest照合が循環していた点と、claimの後に失敗してtestを使い切りうる点を直した（重要度などを宣言の前に移した）。
- **A05**：データ概要がscreenの除外を反映していなかった点、比較が空のときにverdictが出ない点、test使用回数を固定文で書いていた点、図の欠落時の注記、CSP、資源の指標名、MLflow artifactの図の欠落を直した。
- **A06**：相対`--data`のまま保存すると、取り込み前の中断から別のdirectoryで再開できない点、`report`が最終の前の実行に`failed`を返す点、拒否時のrun id（設計4.1）を直した。
- **A07**：定数の回帰目的変数が成功扱いになる点、新しいHOMEでmatplotlibのfont cacheのログがstderrに出る点を直した。

## 4 限界（仕様の限界。コードでは直していない）

- 信号の無いデータで、二値Average Precisionがdummyに対して`better`と述べる割合は、n_test=450でも約13%（30表中4表）だった。n_test=100の模擬では約11%。多クラスの`macro_f1`はdummyに対して信号が無くても30表中30表で`better`（linearに対しては8/30）。設計18 §6.4に記録し、手順書とレポートの限界に書いた。
- `--minutes`は探索の上限で、最終の評価・記録・レポートは予算の外。再開ごとに時計を数え直す。
- 上の数値（約11%・約13%・30/30・8/30・約89秒）は、エージェントが実行して測った値で、証拠ファイルには残していない。
- 実データ・実際のClaude Codeでの応答・Claude Codeの許可の挙動は確認していない（手順書の確認状況の□）。
- ブースター（LightGBM・XGBoost）は、libompが無いMacでは理由つきで候補から外れる。ブースターありの通しは、libompのあるこのMacの子processで確認した。
- 日本語の文書は人の確認を受けていない。

## 5 人の決定が要るもの

日本語の文書の確認、利用者のCSVを読ませない`deny`の追加（任意）、M11のcommit（作業ツリーは未コミット）。
