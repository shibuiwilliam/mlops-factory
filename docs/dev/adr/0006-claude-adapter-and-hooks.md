# ADR-0006: Claude Code adapter、hook、最小権限

- 状態：採用（2026-11-14、H02）。固定したCLI：Claude Code 2.1.316
- 実装：`src/mlops_factory/harness/claude_adapter.py`、`src/mlops_factory/harness/hooks.py`、`.claude/settings.json`、`.claude/loop-settings.json`、`.claude/hooks/factory_hook.sh`

## 確認した事実（2.1.316、公式docs）

- `--print`、`--output-format json`、`--json-schema`、`--allowedTools`、`--permission-mode`（acceptEdits/auto/bypassPermissions/manual/dontAsk/plan）、`--max-budget-usd`、`--settings`、`--no-session-persistence`、`--model`、`--append-system-prompt`は`--help`に載る。**`--max-turns`は`--help`に載らない**。
- hookのイベント：SessionStart（`source`、出力`additionalContext`は1万字上限）、PreToolUse（`permissionDecision`: allow/deny/ask/defer）、PostToolUse（`tool_response`、`duration_ms`）、PostToolUseFailure（`error`、`is_interrupt`）、Stop（`stop_hook_active`、`last_assistant_message`。連続継続は8回で保護）。exit 2だけがblockし、他のnonzeroは非blockingのエラー。
- PostToolUseFailureは、ツール実行のキャンセル、permission拒否、validationでの拒否（未知のツール名・schema違反）では発火しない。これらはadapter/controller側で補足する。
- 設定ファイルはfile watcherでセッション中に再読込され、`permissions`と`hooks`の変更も即時に効く。`deny`はworkspace trustを待たない。project設定からは`bypassPermissions`を既定にできない（v2.1.257以降）。
- sandboxが覆うのはBash（とその子プロセス）だけであり、Read/Edit等のファイルツールとhook自身は覆わない。

## 決定

- **adapter**：起動時に`--version`/`--help`で必須flagを確かめ、欠ければ`cli_incompatible`で実行しない。`--max-turns`は対応時だけ付け、非対応ならwall timeoutと予算で代替したことを結果に記録する。argvのみで起動し（shell不使用）、permission modeは`default/dontAsk/plan/acceptEdits`以外を拒否、`--max-budget-usd`は(0, 10]に制限する。子の環境はallowlist（PATH/HOME/USER/LANG/TMPDIR/ANTHROPIC_API_KEY等）で、クラウド資格情報・SSH agent・GitHub tokenを渡さない。timeoutではプロセスgroupごとSIGTERM→SIGKILLする。構造化出力はJSON Schemaで再検証し、費用が無い場合は`cost_unknown`としてW03の予算台帳が新規の有料操作を拒否する。`--max-budget-usd`はクライアントの推定値であり請求額の上限ではない。
- **hook**：補助であり権限境界ではない。hookの失敗はexit 1（非blocking）にし、重要な制約はcontroller・executor側でも検査する。
  - 常時：ファイルツールによる`.factory/**`への書込み（証拠の改ざん防止）、project外への書込み（session scratchpadと対話時のClaude Code memoryは除く）、秘密の読み書き、`.factory/data|operator|models|mlflow|objects|events`の読取り（manifestは許可）を拒否する。Bashは`claude ... --dangerously-skip-permissions`を起動する行だけを拒否する。
  - loopモード（`.factory/runtime/active_task.json`の`mode: loop`）：書込みをtaskの`allowed_paths`とC02の`decide(edit_source)`で検査し、保護path（contracts、評価器、`.claude/settings.json`）を拒否する。Bashは保護path・生データ・`claude -p`（再帰起動）の文字列を粗く遮る。Stopは現在のsnapshotで合格した証拠がなければ1回だけblockし、`stop_hook_active`ではblockしない。
  - 再入防止：`FACTORY_IN_HOOK`。hookはClaudeも学習も起動しない。PostToolUseは応答のサイズとSHA-256だけを記録し、内容を残さない。
- **設定の実際の有効範囲と除外**：
  - `.claude/settings.json`（このprojectの全セッション）：deny（`.env`、`.factory/operator/**`の読取り、`.factory/**`の編集）とhook。sandboxは有効にしない。対話的なbootstrapセッションは`uv sync`・データ取得でネットワークを使うためであり、この除外をここに記録する。
  - `.claude/loop-settings.json`（adapterが`--settings`で渡す、H04の上限付きloop専用）：sandbox有効・`failIfUnavailable`・`allowUnsandboxedCommands: false`・network allowlist空、`~/.ssh`等のdenyRead、`contracts`・`.claude/settings.json`等のdenyWrite、`.factory/**`のRead/Edit deny、`Bash(claude *)`・WebFetch・WebSearchのdeny。
- **実CLIの接続確認**：予算上限0.30 USDを予約して1回だけ実行した（`tests/integration/test_real_claude.py`、marker `real_claude`）。結果：成功、構造化出力一致、推定費用0.157 USD、2 turn、6.9秒、loop設定のsandboxで起動。記録は`.factory/evidence/H02/`。

## 回帰ケース

- **H02-R1**：初版のhookはBashコマンド全体に対して部分文字列（`.factory/operator`等）で遮断していた。このADRをheredocで書くコマンドが、本文にそれらの文字列を含むだけで拒否された（対話作業の誤検知）。原因：境界ではない粗い検査を対話モードに適用していた。修正：対話モードは`claude`のbypass起動行だけを拒否し、文字列での遮断はloopモードに限定した。回帰検査：`test_regression_heredoc_mentioning_protected_paths_is_not_blocked`。

## 検証

`tests/unit/test_hooks.py`、`tests/integration/test_claude_adapter.py`（fake CLI）。

## 追補（2026-11-15、H04レビューへの対処）

H04（上限付きの開発loop）のレビューが、adapterとhookの次の不備を再現した。
- Claudeの呼出しが正常終了しても、呼出しが起動した切り離しprocess（`setsid`、標準入出力を閉じたもの）が残る。そのprocessはloopの検査中にsourceを差し替えられた。
- loopが子のpidを記録する前に落ちると、孤児になった子を再開時に止められない。
- loop中の子は、hookではverify/doneを拒否されなかった（拒否されるのはsubagentだけだった）。

決定：
- **起動直後の通知**：`run(cap, req, *, on_start=None)`は、子の起動直後、promptを送る前に`on_start(pid, create_time, call_id)`を呼ぶ。call idも渡すので、loopが直後に落ちても再開時にその呼出しのprocessを探せる。子の環境には`PYTHONDONTWRITEBYTECODE=1`を入れる（loopは新しい`.pyc`を拒否するため）。`on_start`が例外を出したら子を止め、例外をそのまま伝える。
- **呼出しの後始末**：呼出しごとに`FACTORY_CLAUDE_CALL=<id>`を子の環境に入れる。呼出しの終了後（成否を問わず）、そのprocess groupと、call idを持つprocessをすべて止め、止めたpidを`ClaudeResult.stray_pids`に返す。`live_call_processes(call_id)`で残存を確かめられる。
  - 環境を置き換えたprocessや、macOSが環境を隠すsystem binaryは見つけられない。これは同一UIDでの論理的な分離の限界である（10-security.md）。
- **verifyとdoneの拒否**：loop modeのとき、および`FACTORY_CLAUDE_CHILD=1`の子のhookでは、Bashの`factory task verify|done`・`make verify|done`を拒否する。
- **loopの子のsandbox**：`.claude/loop-settings.json`は`./.factory`全体と`./.venv`への書込みを拒否する。前者は台帳のWAL・`-shm`とreportを含み、後者は`.pth`による起動時のcode注入を防ぐ。

検査：
- `tests/integration/test_claude_adapter.py::test_on_start_reports_the_child_before_the_call_proceeds`
- `::test_a_failing_on_start_stops_the_child`
- `::test_processes_left_after_a_normal_exit_are_stopped_and_reported`（後始末を無効にすると失敗することを確かめた）
- `tests/unit/test_hooks.py::test_the_loop_child_never_verifies_or_completes`
- `::test_project_settings_wire_every_required_event`

## 追記（2026-11-17、M4のL03のverifyで見つかった失敗 H02-R2）

- 現象：L03のverifyで、factory loopのadd-correctの1 runが、Claudeの呼出しの後に`waiting_human/harness_error`で止まり、checksに進まなかった。L03の実装役が480件の並列の開発loopで2回再現した（1回はguardから`run_loop`の外へ例外が漏れた）。
- 原因：macOSのpsutil 7.2.2は、`KERN_PROCARGS2`の読取りがerrno 0で失敗したprocessについて、`Process.environ()`から`SystemError`を投げる。adapterのprocess走査（`live_call_processes`・`_group_members`）は`psutil.Error`しか捕まえず、H04の`_step`はguardを`try`の外で呼んでいた。
- 修正（主セッション、M4のT04の前に）：
  - 2つの走査は、`SystemError`と`OSError`を`AccessDenied`と同じく「読めないprocess」として飛ばす。
  - H04の`_step`は、guardを`try`の中で呼ぶ。guardの例外は他のharness errorと同じく`harness_error`で止まり、状態を保つ。
- 回帰：`tests/integration/test_claude_adapter.py::test_review_an_unreadable_process_never_breaks_the_scans`、`tests/integration/test_dev_loop.py::test_review_a_failing_guard_scan_pauses_the_loop_as_a_harness_error`。修正を戻すと両方失敗することを確かめた。H05の`RECORDED`に`H02-R2`として登録した。H02・H04を再検証する。
- L03は、これとは別に、harnessの不具合で止まったrunを同じ開始状態から最大2回やり直す（ADR-0056）。
- 追加（同日、M4の全件実行）：同じ`SystemError`が、S08のテストのprocess走査（`cmdline()`）でも起きた。`cmdline()`・`environ()`を読む箇所は本体だけで8か所あり（runtime、release、tracking、executor、adapter）、どれも`psutil.Error`だけを捕まえていた。そこでpackageの読込み時に`psutil.Process.environ`・`cmdline`を包み、この`SystemError`をそのpidの`psutil.AccessDenied`にする（`src/mlops_factory/_psutil_compat.py`、`mlops_factory/__init__.py`）。読めるprocessの値と、他の例外は変えない。回帰：`tests/unit/test_psutil_compat.py`（包みを外すと失敗することを確かめた）。
