# Runbook：サブエージェントによる並列開発（ADR-0014、ADR-0089）

## 1つのtaskの流れ

1. 実装役は**1つの作業ツリー**を共有し、それぞれのclaimの範囲内だけを並列に編集する（範囲の重なりはclaimが拒む）。
2. 読取り専用のレビュー役が、変更を独立に調べる。指摘は同じ実装役に`SendMessage`で戻す。
3. オーケストレータが共有fileの依頼を統合し、そのtaskの持ち場と依存先のdone記録をcommitする。
4. commitした版を**検証レーン**で検証する：`uv run --frozen factory verify <ID> --lane`。
5. レーンの証拠で完了を記録する：`uv run --frozen factory task done <ID> --at <rev>`。

レーンは本体と別の作業ツリーで動くので、**検証の間も本体を編集でき、レーンを同時に複数動かせる**。commitは1本のbranchに順に積むので、mergeの衝突は起きない。

## オーケストレータの手順

1. `uv run --frozen factory task plan`で、並列に進められるbatchを確認する（pipelinedは依存先と同時に開発してよいが、完了は後）。
2. batchの各taskについて、`tasks/<ID>.yaml`（allowed_paths、受入シナリオと**テストのnode id**、verify command）を書く。taskのtest fileは`allowed_paths`に`**`なしで明記する（そのfileだけが丸ごと走る。ADR-0033）。pipelinedの前提となるinterfaceを`src/mlops_factory/interfaces/`に固定する。
3. 各taskに実装役を1つずつ、同じメッセージで並列に起動する（`factory-implementer`）。
4. 実行中はclaimされた範囲を編集しない。formatterやlinterの自動修正も自分の範囲に限定する（`ruff format src tests`のような全体適用はbatchの外でだけ。ADR-0014の実践記録4）。`factory task claims`で状況を確認する。interfaceの不足が報告されたら直して、影響する実装役へ伝える。
5. 完了報告を受けたら差分が範囲内か確認し、共有fileの依頼を統合する。CLIの新しいcommandは`cli/commands/`のmoduleで足すので、`cli/main.py`の統合は要らない。
6. taskごとに：持ち場をcommit → `factory verify <ID> --lane` → `factory task done <ID> --at <rev>`。
   - 作業ツリーで実行した`verify`の証拠は`--at`に使えない（`--at`なしの`task done`は従来どおり、編集が止まった状態の証拠を要る）。
   - 失敗は再現ケースにして直し、commitし直して、その版をレーンで検証し直す。
   - 統合で他taskのコードを変えたら、そのtaskを再検証する（`factory task sweep <ID>`、またはレーン）。
7. claimは`task done`が自動で解放する。doneにせず打ち切るときは`factory task release <ID>`。
8. マイルストーンのfeature taskがすべてdoneになったら、回帰task（`T0n`）を`factory verify T0n --lane` → `factory task done T0n --at <rev>`で実行する。回帰の失敗は壊したコードの持ち主のtaskで直し、他のfeature taskを止めない。

## 検証レーン

`factory verify <ID> --lane`は、commit済みの版（既定はHEAD、`--rev REV`で指定）を、projectの外の一時領域（`<TMPDIR>/mlops-factory-lanes/<projectのdigest>/`。`FACTORY_LANES_DIR`で変えられる）の`git worktree`に取り出し、その中で通常の`verify`を実行する。証拠は本体の`.factory/evidence/`に、レーンの印（版とdigest）とともに持ち帰る。終わるとレーンを消す（`--keep`で残す）。

- 写すもの：`.factory`の`data`・`models`・`reports`・`objects`・`lineage`と台帳（copy-on-write）、`console/node_modules`。環境は`uv sync --offline`で作る。
- 写さないもの：`.factory/operator/`（人の操作者token）、`runtime`・`temporal`・`evidence`など。
- 強制終了でレーンが残ったら、`git worktree remove --force <dir>`。一時領域が消えていれば`git worktree prune`。

`factory task done <ID> --at <rev>`は、次をすべて満たすときだけ完了を記録する。

1. その版のレーンが作った証拠が合格。
2. 版がHEADの祖先。
3. 版の時点で依存がすべてdone（依存先のdone記録をcommitに含める）。
4. featureのtaskは、`allowed_paths`（共有fileを含み、`tasks/**`を除く）が版の後に変わっていない。
5. その版より後の版のレーンで、失敗したままのものが無い。

回帰は版を記録し、その版で全件が通ったことだけを主張する。

限界：commit済みの版だけを検証する。レーンはsandboxではなく、同じユーザーのfileは読める。レーンの印は記録で、`.factory`に書ける同じユーザーのprocessは偽造できる。

## 不安定な試験の再実行

pytestが終了1で、失敗した試験が10件以下のときだけ、**失敗した試験だけを直列で1回**再実行する。全部が通れば合格とし、`[flaky]`の行と証拠の`flaky_rerun`に残す。次の場合は再実行しない（不合格のまま）：期限切れ、収集の失敗、fixtureの準備・後片付けのerror、testsの置き場がprojectのrootと違う設定、11件以上の失敗、検証中のsourceの変更。再実行でskipになった試験は通ったと数えない。`[flaky]`で合格した試験は、後で原因を直す。

## 編集中の確認（検証ではない）

| 目的 | command | 性質 |
|---|---|---|
| 変更の影響を受ける試験 | `make test-changed` | 取りこぼしを避ける側に選ぶ。中心的なmoduleでは全試験時間の40〜80% |
| 直接関係する試験だけ | `make test-changed DIRECT=1` | 速いが取りこぼす。何も選べないと終了5 |
| 選ぶ理由の確認 | `uv run --frozen python scripts/dev/affected.py --list` | 実行しない |

どれも証拠を作らない。taskの完了はレーンの検証と回帰で決まる。長い検証の前と文書を直した後は`make preflight`（静的検査と文書の試験。これも検証ではない）。

## 衝突を減らす書き方

- CLIの新しいcommand：`src/mlops_factory/cli/commands/<name>.py`に`PANEL = "use"`か`"dev"`と`register(app)`を書く。`cli/main.py`は編集しない。
- 新しいマイルストーン：`contracts/tasks.py`の`Milestone`に足して`uv run factory schema export`。ほかの一覧や件数は直さない。

## 速さの目安（2026-12-11の1回ずつの実測。目安で保証ではない）

全件の試験は`-n 8`で40分、`-n 14`で26分（高負荷下）。回帰taskは`-n auto --maxprocesses=14`。試験中はmacOSのSpotlightとウイルス対策がCPUを多く使う（一時領域の除外は人が判断。効果は未測定）。負荷が高いと時間に敏感な試験が不安定になりうるので、レーンを同時に多く動かしすぎない。

## 実装役の手順

`.claude/agents/factory-implementer.md`を参照。最初に`factory task claim <ID> --owner <name>`、範囲内だけを編集、対象の試験だけを実行（`make test-changed DIRECT=1`が目安）、`verify`/`done`はしない、共有fileの変更は報告で依頼する。

## うまくいかない時

| 症状 | 原因 | 対応 |
|---|---|---|
| `claim refused: ... overlap` | 範囲が他のclaimと重なる | 範囲を分けるか、後のbatchに回す |
| `subagent ... must claim a task` | claim前の書込み、またはclaimの失敗 | claimを実行し直す |
| `... is a shared integration file` | 共有fileの編集 | 報告で変更内容を依頼する |
| `verify/done run only in the orchestrator` | サブエージェントが検証しようとした | 対象の試験だけを実行する |
| `verify --lane`が「task's paths differ」で拒否 | 持ち場に未commitの変更がある | commitしてから検証する |
| `done --at`が依存未完了で拒否 | 版の時点で依存がdoneでない | 依存先のdone記録をcommitし、その版を検証し直す |
| `done --at`が持ち場の変更で拒否 | 版の後で持ち場や共有fileが変わった | 新しい版をレーンで検証し直す |
| `done`が`changed outside its claim`で拒否 | claimの後に範囲外のfileが変わった（統合など） | 一覧を確認し、`--acknowledge-outside`（台帳に記録） |
| `task done`が`source changed`で拒否（レーンでない） | 検証の後に誰かが編集した | レーンで検証する、または編集を止めて検証し直す |
| verifyが`no verify command has a test relevant to the task` | 対象のfileが他taskのもので、受入シナリオのcheckが中にない | 受入シナリオにnode idを書くか、test fileを`allowed_paths`に明記する |
| 全件で関係のない試験が失敗する | 他taskの回帰、検査どうしの干渉 | 回帰の失敗として持ち主のtaskで直す |
