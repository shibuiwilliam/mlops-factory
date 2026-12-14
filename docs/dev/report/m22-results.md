# M22の結果：目的から始める開発（discovery）

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`。この文書は状態を主張しない。決定は[ADR-0088](../adr/0088-goal-driven-discovery.md)、計画は[m22.md](../plan/m22.md)、仕様は[設計21](../../design/21-discovery.md)、手順書は[discovery.md](../../user/guides/discovery.md)。

## 実施したtask（レーンで検証し、完了を記録した）

| task | 内容 | 検証の要点 |
|---|---|---|
| A08 | `factory discover init`・`profile`（目的変数なしのデータ調査） | goal.jsonはunknownを埋めない。profileは集計だけ（値を出さない。canary） |
| A09 | `discover propose`・`decide`（人が選ぶ関門） | 案は3〜5件・何もしない案を含む・仮定の連鎖は未検証。decideは操作者token・agentのsessionとbrokerで拒否 |
| A10 | `discover scaffold`・`evaluate`・`report`（表形式。quickを呼ぶ） | 27試験。決定のdigest・台帳との結び付き・testの使用は1回・実行後のdata digest再確認 |
| A11 | 推薦の雛形（人気順・item cosine・SVD、時間分割、Recall@10・NDCG@10・coverage） | 52試験。評価の指標の実装は読み取りで再利用（`evaluation/`は変えない）。検索は`not_supported` |
| A12 | skill `discover-measures`、`contract.md`の入口と生成物（`discover decide`は人だけ） | 21試験。目的の整理から始め、CLIの集計だけを使い、人の関門で止まる |
| A13 | 設計21、手順書（日英）、合成データでの通しの試験 | 29試験。文書の例のcommandを実際に端から端まで実行（本物の`decide`） |
| T22 | 全件回帰 | `tasks/T22.yaml`が正本（経過は下） |

## 変えなかったもの

評価基準・承認policy・予算上限・契約v1・M5の証拠。受入評価・holdout・permit・配備・Registry（discoveryは接続しない）。台帳はjob行・予算予約を作らず、監査イベントだけ。`evaluation/`・`policy/`・`harness/`・`control/`は読み取りの再利用だけ。

## 独立レビューで見つけて直した欠陥（完了の前）

| task | 欠陥 |
|---|---|
| A10 | 失敗した評価が`scaffold`を永久に塞ぐ（行き止まり）、壊れた`project.json`が黙って置き換わり「1つの成功評価」の規則を回避できる、評価がprofile済みの表と違うbytesで「成功」と記録されうる、`project.json`が台帳に結び付いていない（digestを再計算して書き換えると未検証のtargetで実行できる）、試験の穴（optimisticの断言が別の語で満たされる等） |
| A11 | モデルfitの失敗が、1回しかないtestの使用を燃やす（claimの前にfitを済ませるよう修正）、`dd/mm/yyyy`の日付が黙って誤順になる（text時刻はISO 8601だけを受ける）、非有限の重みでNaNのscore、停止・時間制限の経路が試験されていない |
| A12 | 人の関門の回帰を試験が見逃す（トークンを求める文・「本人の代わりに選ぶ」・options.jsonをrepo内に書く・dataをReadする・「本番に出せる」等）、空虚な断言（常に真）、skillが拒否される語（`unknown`・`none`）を書かせる、options fileの置き場がgit管理下になりうる、`factory-case`の人だけの一覧に`discover decide`が無い |
| A13 | 合成データの信号が仕込みであることが本文に無い、主張の検査が否定語で丸ごと隠れる（節単位の検査に変更）、環境変数のtoken経路が人の自動化向けで、agentは読まない・設定しないと文書に無い、時刻の粗さで分割の比率が変わる記述の欠落 |

## 回帰の途中で見つけた欠陥

T21（M21の全件回帰）の2回目で、`discovery.project`と`discovery.ranking`の間に**import循環**ができていた（層の試験`test_p02_s2`の循環の上限49→51）。上限は上げず、ranking側が起動時にscaffoldを登録する方式へ直した（`project.register_template_scaffold`）。副作用：`project.scaffold(template="ranking")`は、`ranking`をimportしていないと`RuntimeError`になる（CLIは先にimportする）。

## 限界・人の決定が要るもの

- **dev評価だけ**。offlineの代理指標の改善は、KPIの改善を意味しない。推薦の評価の「次の商品」だけで、「次の買物かご」は作っていない。検索・ランキング（queryつき）は`not_supported`。
- **skillの実機での動作（Claude Codeの応答）は確認していない。** 試験は文面・構造・CLIとの整合の検査で、検査は保守的な目安で証明ではない（見逃しと誤検知がある）。
- **`discover decide`の防止は完全ではない**：agentのsessionとbrokerでは拒否するが、同じmacOSのユーザーのprocessは、読めるtokenを使える。
- **人が決めること**：`.claude/settings.json`の`permissions.deny`に`Bash(uv run factory discover decide:*)`を足すか、`permissions.allow`に`discover init|profile|propose|scaffold|evaluate|report`を足すか（Claudeは設定を変えていない）。人だけの操作の一覧を持つ利用者向けの文書（README・MLOPS_FACTORY・docs/user/runbooks等）の多くは、`discover decide`をまだ挙げていない（`contract.md`・skill・`factory-case`の一覧・設計21・手順書には挙げた）。
- `project.json`は利用者の列名とdataの絶対pathを持つ（0600。標準出力・report・台帳には出さない）。
- `scaffold`は、profileが日付と見る列でも、`evaluate`がISO 8601でないtextとして拒否することがある（claimの前の拒否で、費用はない）。
- `data_changed`（評価中に表が入れ替わった）の実行は、設計を消費しない扱いにした（方針の選択で、確認してよい）。
- 日本語の文書・skillの文言は人の確認が要る。
- 保護pathの変更（依頼者の承認済み）：`.claude/skills/discover-measures/`、`factory-case`のskill、`contract.md`と生成物（`CLAUDE.md`・`AGENTS.md`・`generated.json`）、`src/mlops_factory/approval/tokens.py`・`agents/broker.py`（A09）。

## 回帰T22の経過

| 回 | 結果 | 備考 |
|---|---|---|
| 1 | **合格** | 13,532件。`test_release`の1件とOpenAPI系7試験が並列で落ち、直列の再実行で合格 |

## 未解決：OpenAPI系の試験が並列でだけ落ちる（M20のT20には無かった）

`test_y01_console_app`・`test_y03_web_scaffold`・`test_y04_views`・`test_y09_open_read_ui`のOpenAPI比較（`console/openapi.json`と`openapi_document()`の一致）が、並列（`-n 14`）の1回目で落ち、レーンの直列の再実行で合格する（T21の3回目とT22で、静かな機械でも出た）。落ちた差分は`metric_direction`等のenumの並び（`maximize`・`minimize`の順）。`quick`は`Literal["minimize","maximize"]`、他は`Literal["maximize","minimize"]`で、`Literal`は集合として等しいため、どこかのcacheが先に作られた並びを共有する疑いがある。**再現できていない**：import順を変えた新しいprocess（6通り）、ハッシュseed（0〜5）、新しい試験を全て同じprocessで走らせた後のOpenAPI試験、のどれでも一致した。並びを統一する変更も試したが、再現しなかったので入れていない（根拠が無いため）。T22・T21の判定はレーンの規則（1回の直列の再実行で合格）による。次の人は、並列の全件で落ちるworkerのtest順（`-n 14`のlog）から汚染源を探す。