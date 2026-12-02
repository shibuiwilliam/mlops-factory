# Runbook：サブエージェントによる並列開発（ADR-0014）

## オーケストレータの手順

1. `uv run --frozen factory task plan` で並列に進められるbatchを確認する（pipelinedは依存先と同時に開発してよいが完了は後）。
2. batchの各taskについて、`tasks/<ID>.yaml`（allowed_paths、受入シナリオと**テストのnode id**、verify command）を書く。taskのtest fileは`allowed_paths`に`**`なしで明記する（そのfileだけが丸ごと走る。ADR-0033）。pipelinedの前提となるinterfaceを`src/mlops_factory/interfaces/`に固定する。
3. 各taskに実装役を1つずつ、同じメッセージで並列に起動する（`factory-implementer`、旧セッションでは汎用agentに`.claude/agents/factory-implementer.md`を読ませる）。読取り専用のレビュー役を並行させてもよい。
4. 実行中はclaimされた範囲を編集しない。formatterやlinterの自動修正も自分の範囲に限定する（`ruff format src tests`のような全体適用はbatchの外でだけ行う。ADR-0014の実践記録4）。`factory task claims`で状況を確認できる。
   - interfaceの不足が報告されたら、`src/mlops_factory/interfaces/`を直し、影響する実装役へ`SendMessage`で伝える。
5. 完了報告を受けたら、差分が範囲内か確認し、共有ファイルの依頼（CLIのcommand、catalogの登録等）を統合する。
6. 全員が終わって編集が止まってから、依存順に1つずつ`make verify TASK=<ID>` → `make done TASK=<ID>`。verifyはそのtaskに関係するテストだけを実行する。統合の後に全件を走らせて完了の条件にしない（ADR-0033）。
   - 失敗は再現ケースにして直す（自分で直すか、同じ実装役に`SendMessage`で依頼する）。
   - 統合で他taskのコード（完了済みtaskを含む）を変えたら、そのtaskを`factory task sweep <ID>`で再検証する。
7. claimは`task done`（`sweep`を含む）が自動で解放する（M3から）。doneにせず作業を打ち切るときは`factory task release <ID>`で解放する。
8. マイルストーンのfeature taskがすべてdoneになったら、回帰task（`T0n`、`factory task plan`に`regression ... ready`と出る）を、実装役のいない状態で単独に`make verify TASK=T0n` → `make done TASK=T0n`する。
   - 失敗は壊したコードの持ち主のtaskで直し、そのtaskを再検証してから回帰taskを再実行する。
   - 回帰taskの失敗で他のfeature taskを止めない。

## 長い検証の前のpreflight（I06、ADR-0078）

- 時間のかかる`make verify TASK=<ID>`（とくに回帰task）の前と、文書を直した後に`make preflight`を実行する。`factory check --static`（format・lint・型・schema）と、文書を読む単体の試験を続けて実行し、どちらかが失敗すれば非0で終わる（片方が失敗しても両方を実行する）。
- 文書の試験の選択は`tests/unit`の試験のsourceから導く（文書の木を読むfileと、文書の試験の名前の型）。選ばれたfileは`--list`で表示できる（`uv run --frozen python scripts/dev/preflight.py --list`）。
- 最後に、選んだ試験のうちskipされた件数を表示する（skipされた試験は何も確かめていない）。文書の試験の名前の型のfileでskipがあれば、その試験を名指しする。
- **preflightは検証ではない。** 証拠を書かず、taskの状態を変えない。通っても`make verify TASK=<ID>`が要る。失敗したら、長い検証を始める前に直す。

## 実装役の手順

`.claude/agents/factory-implementer.md`を参照。最初に`factory task claim <ID> --owner <name>`、範囲内だけを編集、対象テストだけを実行、`verify`/`done`はしない、共有ファイルの変更は報告で依頼する。

## うまくいかない時

| 症状 | 原因 | 対応 |
|---|---|---|
| `claim refused: ... overlap` | 範囲が他のclaimと重なる | 範囲を分けるか、後のbatchに回す |
| `subagent ... must claim a task` | claim前の書込み、またはclaimが失敗した | claimを実行し直す |
| `... is a shared integration file` | 共有ファイルの編集 | 報告で変更内容を依頼する |
| `verify/done run only in the orchestrator` | サブエージェントが検証しようとした | 対象テストだけを実行する |
| `task done`が`source changed`で拒否 | 検証中に誰かが編集した | 編集が止まってからverifyし直す |
| verifyが`no verify command has a test relevant to the task` | 対象のfileが他taskのもので、受入シナリオのcheckが中にない | 受入シナリオにnode idを書くか、taskのtest fileを`allowed_paths`に明記する |
| `task done`/sweepが`source changed during verification`で失敗する（誰も編集していない） | verifyの中の実pipeline（`factory pipeline run`）が、古くなっていた`pipelines/<case>/dvc.lock`を書き換えた（共有fileの変更でtrainがstale） | sweepの前に対象ケースの`factory pipeline run --case <case>`を実行し、cache hitになってからverifyし直す |
| 全件で関係のないテストが失敗する | 他taskの回帰、検査どうしの干渉 | 回帰taskの失敗として持ち主のtaskで直す。feature taskの完了は止めない |
