# MLOps Factory 実装計画（索引）

作成日：2026-11-14。実装エージェント：Claude Code。実行環境：ローカルMacBook。

実装の目的・制約は[CLAUDE.md](../../CLAUDE.md)と`docs/design/`を正本とし、この文書と`docs/dev/plan/`は設計の詳細、作業順序、検証方法を定める。タスクの状態の正本は`tasks/<ID>.yaml`であり、一覧は[docs/dev/plan/status.md](plan/status.md)に生成する。この索引の記述は、コマンド、ディレクトリ、サービス、性能値の存在や動作を意味しない。

## 1. 到達点と実装順序

「Claude Codeがモデルを一つ作れた」ではなく、「目的から変更を提案し、証拠を残して学習・評価・配備し、運用観測から次の改善へ戻れる」を到達点にする。まず異常検知の縦断経路を完成させる。次に不正検知と需要予測で時点整合性を、推薦で割付とフィードバックの難しさを、画像・NLPでモデル形式と資源制約を検証する。

| マイルストーン | 完了時にできること | 主なタスク | 詳細 |
|---|---|---|---|
| M0: 実行可能な土台 | Macで固定環境を再構築し、契約とコマンドを検査 | B01–B02、C01–C02、H01–H03 | [m0.md](plan/m0.md) |
| M1: 制御と証拠 | ジョブを中断・再開し、入力・実験・候補を追跡 | W01–W04、D01–D03、P01、R01–R02 | [m1.md](plan/m1.md) |
| M2: 最初の製品経路 | 異常検知の学習からローカル推論、承認、復旧まで | U01、G01–G03、S01–S05、H04–H05、T02 | [m2.md](plan/m2.md) |
| M3: 全6ケース | 残り5ケースが同じ契約で動く | U02–U07、G04、T03 | [m3.md](plan/m3.md) |
| M4: 閉じた改善ループ | A/B、成熟ラベル、人手レビュー、ドリフト検知・説明から改善案件を再開 | S06、S08–S09、F01–F02、O02–O03、L01–L03、O01、E01–E04、H07、T04 | [m4.md](plan/m4.md) |
| M5: 検証結果 | 故障・権限・再現性・資源・全ケースの証拠を揃える | Q01–Q04、H08、T05 | [m5.md](plan/m5.md) |
| M6: 整理 | 開発用と利用用の資料・入口・コードの境界を分ける | K01–K04、T06 | [m6.md](plan/m6.md) |
| M7: 基盤の刷新（状態は`tasks/<ID>.yaml`が正本） | パイプラインをTemporalで、探索をOptunaで実行し、表形式モデル（XGBoost・LightGBM）とモデル別の推論backendを持ち、ブラウザの管理コンソールで管理する | Z01、H09、C03、M01–M03、V01–V04、J01–J05、N01–N03、Y01–Y07、Q05、K05、T07 | [m7.md](plan/m7.md) |
| M8: 管理コンソールの閲覧を認証なしにする（状態は`tasks/<ID>.yaml`が正本） | `GET`・`HEAD`はセッションなしで応答し、ブラウザで開けば全般が見える。書込みは従来どおり認証を要する（ADR-0072） | H10、Y08–Y11、K06、T08 | [m8.md](plan/m8.md) |
| M9: 管理コンソールの使いやすさの改善（計画。状態は`tasks/<ID>.yaml`が正本） | 説明チップ・Project選択・グラフと図解・数値と日時の整形・明るい配色・相互リンク・Getting Started・ログインの廃止と認証なしの操作（stop・resume・cancel・review。permitはコンソールから外す）（ADR-0073） | H11、Y12–Y20、Y22–Y23、K07、T09 | [m9.md](plan/m9.md) |
| M10: Claude Codeを主な入口にする・コンソールの英日切替・全体像の2文書（計画。状態は`tasks/<ID>.yaml`が正本） | 利用者向け文書をClaude Code中心に改める（CLIは補助）、管理コンソールの英語・日本語の文言とプルダウン、ARCHITECTURE.md（開発者向け）とMLOPS_FACTORY.md（利用者向け）（ADR-0074） | H12、Y24–Y30、K08、K09、H13、K10、K11、K12、T10 | [m10.md](plan/m10.md) |

M2以降の各マイルストーンは、最後に全件の回帰task（`T0n`）を単独で実行してから完了とする。feature taskの検証は関係するテストだけで行い、回帰taskを待たない（ADR-0033）。順序の正本は各タスクの依存IDとする。日数の断定はせず、M2時点の実測から残工数を見積もる。通常の検査や学習のたびにClaudeを呼ぶ構成にはしない。LLMなしのdeterministic経路と、LLMによる変更提案経路を分けて比較する。

## 2. 依存の流れ

```text
B01 → B02 → C01 → C02 ─┬→ H02
              └→ H01 ──┼→ H03 → W01 → W02 → W03 → W04
                       └→ D01 → D02 → D03
D02+W02+H01 → P01 ; B02+W01+D02 → R01 ; R01+P01+C01 → R02
M2: U01 → G01 → G02 → G03 ; U01 → S01 → S02 → S03 → S04 → S05 ; S04 → H04 → H05
M3: G04、U02–U06（並列、ADR-0034） → U07 → T03
M4: S06 → S09 ← S08、F01 → F02、O02 → O03、L01 → L02 → L03、O01 → H07 → T04（ADR-0048） ; M5: H08、Q01 → Q02 → Q03 → Q04 → T05（ADR-0059） ; M6: K01 → K02 → K03 → K04 → T06（ADR-0066） ; M7: Z01 → {H09、C03} → {J01–J05、N01–N03、M01–M03、V01–V04、Y01–Y07} → Q05 → T07（ADR-0067） ; M8: H10 → Y08 → {Y09 → Y10、Y11} → K06 → T08（ADR-0072） ; M9: H11 → {Y12 → Y16、Y13、Y14 → {Y15、Y18}、Y20 → Y22} → Y17・Y19 → Y23 → K07 → T09（ADR-0073） ; M10: H12 → Y24 → {Y25・Y26・Y27・Y29・Y30} → Y28 → K08 → K09 → {H13、K10} → {K11、K12} → T10（ADR-0074・ADR-0075）
追加：H06（並列開発、ADR-0014）、O02–O03（ドリフト検知、ADR-0018）、E01 → E02/E03 → E04（説明可能性、ADR-0042）
```

H04が完成するまではClaude Codeを対話的に使ってbootstrapし、同じ証拠様式（`make verify`と`tasks/evidence/`）を手動で残す。

## 3. 詳細文書

| 文書 | 内容 |
|---|---|
| [design-decisions.md](plan/design-decisions.md) | ストレージと状態の所有者、インターフェース、データの時間と分割、資源と評価の段階 |
| [layout.md](plan/layout.md) | ディレクトリ構成 |
| [task-contract.md](plan/task-contract.md) | `tasks/<ID>.yaml`の項目、状態、証拠の要件 |
| [m0.md](plan/m0.md) – [m9.md](plan/m9.md) | 各タスクの依存・成果物・実装・検証・完了条件 |
| [state-machines.md](plan/state-machines.md) | 改善要求の状態機械、ループの停止規則、retryの責任 |
| [failure-scenarios.md](plan/failure-scenarios.md) | 必須の故障注入シナリオX01–X22（X23–X30はM7のQ05で実装し、13件の注入が通った） |
| [traceability.md](plan/traceability.md) | 要求とタスクの対応表、最終報告に含めるもの |
| [docs/dev/adr/](adr/) | 計画・設計の変更記録 |
