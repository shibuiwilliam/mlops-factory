# タスクの実行契約

> docs/dev/PLAN.md §4 から分割（2026-11-14）。タスクの状態の正本は`tasks/<ID>.yaml`、一覧は[status.md](status.md)。

各タスクを`tasks/<ID>.yaml`へ具体化する。最低限、`id`、`depends_on`、`status`、`owner_role`、`allowed_paths`、`inputs`、`outputs`、`acceptance_scenarios`、`verify_commands`、`budget`、`protected_digests`、`evidence_refs`を持つ。状態は`todo/in_progress/waiting_human/blocked/done`。完了時の証拠要約は`tasks/evidence/<ID>.json`に保存し、詳細な実行ログは`.factory/evidence/`に置く（Git対象外）。会話での「完了」を状態の根拠にしない。H04が完成するまではClaude Codeを対話的に使ってbootstrapし、同じ証拠様式を手動wrapperで残す。

以下では`検証`を完了条件に含める。検査が未実装なら、それを先に実装する。`make verify TASK=<ID>`は該当taskの検査を呼ぶ。初期bootstrapだけは直接コマンドを記録する。検査は、制御・時間・状態・データ漏洩等の意味を確かめ、実装の行をそのまま写すだけのテストを増やさない。

証拠にはtask、入力digest、source digest、実行argv、開始終了、終了コード、検査結果、資源、出力digestを含める。巨大ログや生データをClaudeへ返さず、失敗の分類と参照を返す。taskを実装するClaudeが検査定義を変更できても、比較元の保護版との差分と、別の受入scenariosによる検査を残す。

**検査の範囲（ADR-0033）**：taskには`kind`がある。
- `feature`（既定）：verifyは、そのtaskに関係するテストだけを実行する。pytestの対象のうち、残るのは次の3つ：
  - node id（`file::test`）
  - taskのtest file（`allowed_paths`に`**`を含まない形で書いたもの）
  - 受入シナリオのfile単位のcheck

  それ以外のfileやdirectoryは、受入シナリオのcheckのうちその中にあるものへ絞る。何もなければ外し、絞り込みの記録は証拠の`selection`に残す。全体に掛かるcommand（`factory check`）はfeature taskのverifyに入れない。他taskのコードを変えたときは、そのtaskを再検証する（`factory task sweep <ID>`）。
- `regression`：オフラインの全件と静的検査をまとめて実行する（`T02`以降、マイルストーンごとに1つ）。そのマイルストーンのfeature taskがすべてdoneになってから、編集が止まった状態で単独に実行する。feature taskは回帰taskに依存できない。回帰taskの失敗は、壊したコードの持ち主のtaskで直す。
