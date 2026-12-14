# ADR-0088: 目的から始める開発（KPIの改善の依頼から、分析・施策の検討・MLの設計へ）（M22）

- 関連：[ADR-0076](0076-quick-modeling.md)、[ADR-0080](0080-agent-neutral-operation.md)、[ADR-0086](0086-rename-demo-cases.md)
- 仕様：設計21（M22のA13で書く）。計画：[m22.md](../plan/m22.md)

## 状態

採用・実装済み（M22、2026-12-14。状態の正本は`tasks/<ID>.yaml`のA08〜A13・T22で、この文書は結果を主張しない）。依頼（2026-12-11）に基づく。

**実装との差**（正本は[設計21](../../design/21-discovery.md)）：(1) 推薦の雛形は**次の商品**だけで、「次の買物かご」は作っていない。(2) `profile.json`の役割の候補は、id・時刻・category・数値・文章・booleanの型に基づく（query・labelの役割は持たない）。(3) 推薦の評価は`discover evaluate`が直接行い、quickの実行は作らない（表形式だけがquickを使う）。(4) KPIの改善・因果・合否は主張しない。skillの実機での動作（Claude Codeの応答）は確認していない。

## 背景（現状の調査）

- 改善要求の状態機械は`Contracted`（caseが決まった後）から始まる。目的の整理から施策を選ぶ段階は、どこにも無い。
- EDAは契約のあるcaseだけ。quickは目的変数が要る。**目的変数なしでデータを調べる手段が無い。**
- 利用者のデータで推薦を学習する経路は無い。検索・ランキングはどこにも無い。
- 新しい正式なcaseは、保護pathの編集なしには作れない。

## 決定

1. **dev評価だけの砂場`discovery`**を作る（依頼者の決定：devの検証まで）。受入評価・permit・配備・Registryに接続しない。台帳は監査イベントだけ。projectのidは`.factory/discovery/<id>/`の名前空間で、caseのidと衝突しない。
2. 段階と成果物：

| 段階 | command | 成果物と主な項目 |
|---|---|---|
| 1 目的の整理 | `factory discover init` | `goal.json`：KPIの名前と定義、向き、影響する意思決定、対象、打ち手、データ。各項目は`confirmed`か`unknown` |
| 2 データの調査 | `discover profile`（目的変数なし） | `profile.json`：型・欠損・濃度・期間・役割の候補（user・item・時刻・query・label）・漏洩と個人情報の注意。**集計だけ** |
| 3 施策の案 | `discover propose --file` | `options.json`：3〜5案。ML以外、「先にデータを集める」「何もしない」を含む |
| 4 人の選択 | `discover decide`（**人**） | `decision.json`：選んだ案と、goal・profile・optionsのdigest、操作者 |
| 5 雛形 | `discover scaffold` | `project.json`：template、列、分割、基準、指標。合う決定が無ければ拒否 |
| 6 評価 | `discover evaluate` | quickか推薦の砂場を実行 |
| 7 報告 | `discover report` | devの結果、限界、未検証のKPIの連鎖、オンラインで確かめる計画、次の決定 |

3. 各案は、打ち手・**KPIにつながる仮定の連鎖（未検証と明記）**・offlineの代理指標と基準・データの足り方・risk・費用・反証の条件・オンラインでしか分からないことを持つ。**KPIが改善すると断言する案はCLIが拒否する。**
4. **人の関門**：`decide`は操作者tokenの人の操作で、agentのsessionでは拒否し、brokerでも拒否する。同じOSのユーザーのprocessは防げない（既知の限界）。
5. **template（v1）**：表形式の二値・多クラス・回帰（quickを呼ぶ）と、次の商品・次の買物かごの推薦（user・item・時刻。人気順・item cosine・SVD、時間分割、Recall@10・NDCG@10・coverage）。検索は案には載せられるが`not_supported`と示す。
6. **skill**`.claude/skills/discover-measures/`：目的の形の依頼で起動し、足りないKPIの事実を尋ね、CLIの集計だけを使い、データのfileを開かず、案を示して人の関門で止まる。`decide`は実行しない。

## 限界

- offlineの代理指標の改善は、KPIの改善を意味しない。
- agentは利用者のCSVをtoolで読めうる（設計18の既存の限界）。skillは手順で禁じるが、強制ではない。
- 検索・ランキングの学習、受入と配備、実験loopとの接続は、この版に含めない。

## 未決

列名やclass名を会話に出してよいか（既定は出してよい。値は出さない）。

## 検証

[m22.md](../plan/m22.md)の各taskの受入シナリオと、回帰T22。
