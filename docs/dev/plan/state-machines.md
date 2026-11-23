# 状態機械とループの停止規則

> docs/dev/PLAN.md §11 から分割（2026-11-14）。タスクの状態の正本は`tasks/<ID>.yaml`、一覧は[status.md](status.md)。

製品の改善要求は次の状態を持つ。これはjobのprocess状態とは別である。

```mermaid
stateDiagram-v2
    [*] --> Contracted
    Contracted --> Exploring: 予算予約
    Exploring --> Exploring: devで改善
    Exploring --> Frozen: 候補固定
    Frozen --> Evaluating: 受入申請
    Evaluating --> Rejected: fail
    Evaluating --> Inconclusive: 証拠不足
    Evaluating --> WaitingHuman: pass
    WaitingHuman --> Deploying: 有効permit
    Deploying --> Operating: readyとroute確定
    Deploying --> Restored: 切替失敗
    Operating --> Restored: ガードレール違反
    Operating --> Contracted: 新しい改善要求
    Exploring --> Stopped: 予算・停滞・取消
```

停止・取消・期限切れ・評価失効はすべての活動状態に適用する。`Rejected/Inconclusive/Stopped`からの再挑戦は新しいtrial/candidateにし、要求全体の予算と受入照会履歴を引き継ぐ。`WaitingHuman`はプロセスを占有せずDB状態として保持する。

| 制御対象 | 自動継続できるもの | 止める条件 | 再開条件 |
|---|---|---|---|
| 開発loop | 許可path内の実装、対象検査、最大3修正 | 同一失敗2回、15分、予算、保護版変更、仕様不明 | 根拠付きtask修正または人の判断 |
| 学習job | 1件、固定profile内の実行 | timeout/RSS/disk/取消 | 原因を分類して新attempt。盲目的なretryは禁止 |
| 実験loop | profile内の仮説・trial | 上限、改善停滞3回、評価申請上限 | 新しい契約/予算が必要。既存履歴を保持 |
| 運用loop | 監視、診断、既知rollback、改善案件発行 | ラベル不足、権限外、未確定な原因 | label到着・review・原因解明 |
| Factory改善loop | 固定課題で候補harnessを比較 | 回帰、予算、評価集合不足 | 新版の明示的採用。製品受入契約とは別 |

実retry上限は、通信等の一時障害に限り最大2回とする。schema違反、policy deny、統計的な不合格はretry対象にしない。DVC stage、executor、controllerがそれぞれretryして増殖しないよう、retryの責任はcontrollerに一本化する。
