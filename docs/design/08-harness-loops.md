# ハーネスエンジニアリングとループエンジニアリング

> CLAUDE.md §9 から分割（2026-11-14）。目的・制約の正本の一部であり、要約はCLAUDE.mdにある。

ハーネスは、文書、環境、型付き操作、制約、検査、可観測性、故障再生を含む、Claude Codeの外側の実行基盤である。ループは、観測から次の行動を選び、結果を状態へ戻し、停止する仕組みである。プロンプトだけを両者の実装とみなさない。

| ループ | 入力 → 行動 → 証拠 | 終了・人へ戻す条件 |
|---|---|---|
| 開発 | task → 実装 → fast検査・対象シナリオ・差分検査 → 修正 | DoD達成、最大3修正、同一失敗2回、時間/費用上限、仕様判断待ち |
| 実験 | 仮説 → 予算予約 → 学習 → dev評価 → 次仮説/候補固定 | profileの試行上限、改善停滞3回、学習不能、受入申請上限 |
| 運用 | 再生イベント・drift・成熟ラベル → 診断 → 修復/レビュー/再学習提案 | 原因不明、ラベル不足、権限外操作、停止、改善案件の発行済み |
| 工場改善 | 失敗trace → harness変更候補 → 固定回帰課題で比較 | 検査の悪化、費用超過、回帰課題不足。製品評価器とは別版で昇格 |

Claude Codeは原則一つのタスクを逐次実行する。長時間状態はSQLiteに置き、会話履歴や自動継続の有無に依存させない。`planned → reserved → running → succeeded/failed/cancelled/lost`をジョブ状態とし、実験・評価・配備の状態は別に管理する。

SQLiteの短いtransactionとunique keyで予算予約・状態遷移を確定し、outboxと照合処理でプロセス起動・MLflow記録との不整合を回復する。冪等キーに同じ内容の再送なら同じjob IDを返し、異なる内容なら409とする。lease、heartbeat、PID開始時刻を記録し、Macの再起動後に未知のプロセスを誤ってkillしない。実行後の応答喪失で、学習を自動二重起動しない。

実験の停止はLLMの判断待ちにしない。監督プロセスがwall time、子プロセス群RSS、保存量、取消を検査し、SIGTERM、猶予、SIGKILL、成果物隔離、予算精算を行う。メモリ検査はポーリングなので一瞬の上限超過やOSによるOOM停止を完全には防げない。CPU時間・wall time・外部LLM費用を区別する。

Claude Codeの呼出しはprint mode、構造化出力、許可ツール、turn・時間・費用の上限を指定するadapterから行う。起動時に実CLIのversion/helpを検査する。`--max-budget-usd`はクライアントの推定値であり請求額の厳密上限ではないため、親controllerにもセッション横断予算と余裕枠を持たせる。[CLI reference](https://code.claude.com/docs/en/cli-reference)

`SessionStart`でtaskと残予算を復元し、`PreToolUse`で操作・パス・契約を検査し、`PostToolUse`で結果参照、`PostToolUseFailure`で実行失敗を記録し、`Stop`で完了証拠を照合する。実行前の入力拒否や中断等、これらのhookで捕捉できない結果はadapter/controller側で補足する。hookは短く、hookから学習やClaudeを再帰起動しない。`stop_hook_active`を考慮し、無限の継続を防ぐ。hookは補助であり、重要な制約は実行controller側でも検査する。[Hooks reference](https://code.claude.com/docs/en/hooks)

**M7で加えた実験loopの変更（実装済み）**：実験loopのtrialは、1件ずつpipeline workflow（Temporal）で実行する。パラメータ探索（Optuna）はanomaly_demoとforecast_demoだけで、範囲内の点の選択はOptunaが行う（N02）。停止（改善停滞3回・profile上限・取消）と予算は既存のcontrollerが決める。詳細は[15-orchestration-and-tuning](15-orchestration-and-tuning.md)。


**M15：エージェントの指定と隔離（G10・G14）**

- 開発loopは`factory loop run <ID> --agent claude|codex|opencode --isolation none|worktree`でagentと隔離を選ぶ。既定は`claude`・`none`で、M14までと同じ動きである。
- `--isolation worktree`では、呼び出しごとに使い捨ての作業tree（sourceだけの写し）を作り、OSの境界（macOSのSeatbelt。canaryが通ったときだけ）の中でagentを動かす。controllerは、差分が許可の中で保護pathの外のときだけ、確かめたbytesを二段で取り込む（ひとつでも外れれば何も取り込まず、人を待つ）。残るprocessがあれば取り込まない。
- Claude Code以外のagentは、`--isolation worktree`のときだけ、adapterの能力が段T2に届くときに動く（[設計20](20-agent-interfaces.md) §4）。届かなければ、`agent_refused`として理由つきで開始しない。呼び出しの記録（`claude_started`・`claude_result`。名前は変えない）に`agent`と`agent_version`が残る。G14より前の記録にはそれが無く、Claude Codeとして読む。
- 実験loopの提案役にCodex・OpenCodeは選べない（提案は段T1で、toolなしの実行と1回の費用の上限が要る）。工場改善loopの比較はClaude Codeの腕だけである。
- 限界：取り込んだ後の速い検査とシナリオは境界の外で走るので、agentの書いた試験はその間、権限のある環境で動く。
