# ADR-0008: M0独立レビューの指摘と修正

- 状態：採用（2026-11-14）
- 経緯：M0完了後、実装に関与していないレビューagentに不変条件の破り方を探させた（ファイル変更なし、関数を直接呼んで確認）。11件の指摘はすべて再現可能で妥当と判断し、修正と回帰検査を加えた。

| # | 指摘（重大度） | 修正 | 回帰検査 |
|---|---|---|---|
| 1 | パス判定が大文字小文字を区別するが、macOSのFSは区別しない。`.FACTORY/evidence`への書込み、`.ENV`の読取り、`Evaluation/`の保護path回避が可能（高） | `pathrules.py`に照合を一本化し、case-foldして比較。`resolve_inside`もcase-insensitiveに判定 | `test_pathrules.py`、`test_review_regressions_denied`、`test_review_path_regressions` |
| 1b | `complete()`が保存された`status`を信用し、手書きの`status: pass`で完了できた（高） | `EvidenceRecord`が内容と`status`の一致を検証し、`complete()`は内容から再判定、`ev.task`も照合 | `test_forged_pass_evidence_is_refused` |
| 2 | `.factory`自体へのGrep、`dvc-cache`・`work`・`backups`・`control.sqlite`等が読めた（高） | `.factory`配下の読取りをallowlist（reports・evidence・logs・manifest）に変更 | `test_review_regressions_denied`、`test_reports_and_evidence_are_readable` |
| 3 | agentのgrantが強制側のコード・task定義・証拠を含み、依存taskのYAMLを`done`に書けば完了できた（高） | 保護pathに`policy/**`・`harness/**`・`control/**`・`.claude/**`・`tasks/*.yaml`・`tasks/evidence/**`・監査例外を追加し、grantから`.claude/hooks/**`を除外。依存は`tasks/evidence/<ID>.json`の合格も要求。verify引数で`--deselect`・`-k`・`-p`・`-x`等を禁止。loop用sandboxで`.factory/evidence`・`.factory/runtime`・`tasks`・強制側コードへのBash書込みを拒否 | `test_dependency_needs_evidence_not_just_yaml_status`、`test_verify_commands_cannot_drop_tests`、`test_loop_protects_enforcement_code_and_task_state` |
| 4 | policyの秘密globがtop-levelの`*.key`や入れ子の`.env`、`.envrc`・`.netrc`等を見逃す（中高） | 秘密globを`pathrules.SECRET_GLOBS`に一本化し、policy・hook・snapshotで共有 | `test_secret_coverage`、`test_source_files_are_not_secrets` |
| 5 | decideの既定値がfail-open：paths空のedit、path範囲のないgrant、caseなし・route世代不明のdeploy、未来のgrant/permit。route世代0が欠損扱い（中） | 空pathsはinconclusive、範囲なしgrantはdeny、deployはcaseと現行route世代を必須に、未来の`granted_at`/`issued_at`は無効、欠損判定は`None`のみ（0/Falseは値）。失敗した評価報告での承認申請はinconclusiveではなくdeny | `test_edit_without_paths_is_inconclusive`他5件 |
| 6 | adapterのpromptが`--allowedTools`に吸われる/flagとして解釈され得る。stdinを継承（中） | promptはstdinで渡し、argvに置かない | `test_prompt_travels_by_stdin_and_cannot_become_a_flag` |
| 7 | timeout時、TERMを無視する別session子孫がpipeを握ると無期限に待つ（中） | psutilで子孫ごとTERM→KILLし、読取りにもtimeout、最後はpipeを閉じる | `test_timeout_survives_an_escaped_term_ignoring_descendant` |
| 8 | snapshotで入れ子repo・ignoreされたファイル・symlinkの付け替えが記録されず、`credentials.py`が秘密として除外された（中） | 入れ子repoは`nested-repo`、ignore対象は`git-ignored`として列挙、symlinkはtargetをdigestへ含める、秘密globを絞った | `test_snapshot_records_nested_repos_ignored_files_and_symlink_targets` |
| 9 | doctorの不正な引数が終了コード2（blocking）になる。範囲外portで例外（中低） | argparseの`error`を64へ、port範囲を検査。CLI全体もusage errorを64へ（typerが同梱するclickの例外を型名で判定） | `test_cli_bad_arguments_are_usage_errors_not_blocking` |
| 10 | `content_digest()`のdatetime表記がADR-0004（`.ffffffZ`）と違い、独立実装で再現できない（低） | python modeでdumpしcanonical.pyで整形 | `test_model_digest_follows_adr_datetime_format` |
| 11 | loopモードでdecide内の例外が非blocking扱いで書込みが通る（低） | loopモードのPreToolUseで例外はdeny（fail closed） | `test_loop_check_errors_fail_closed` |

非strictなxfailが想定外に通るとpassになる点も、`xfail_strict = true`で失敗にした。

## 残る限界

同一OSユーザー（native profile）の範囲では、Bash経由のファイル改ざんやhook・設定の書換えを完全には防げない。証拠の整合性検査とhash chainは改ざんの検出を助けるが、外部WORMでも独立した署名でもない（docs/design/10-security.md）。

## 影響

指摘の修正でM0タスクの検証対象コードとtask定義が変わったため、M0の全タスクを同じ状態からまとめて再検証し、`tasks/evidence/`を更新する（M1完了時）。

## 追補（2026-11-15、H04レビューへの対処：verifyの証拠）

H04のレビューが、verifyの証拠を誤らせる次の経路を再現した。
- 誤ったsourceの横に、正しいcodeからcompileし、誤ったsourceのmtimeとsizeをheaderに持つ`__pycache__/*.pyc`を置くと、検査はそれを実行して合格する。source snapshotは`__pycache__`を対象外にしている。
- `verify(timeout=...)`がcommandごとに適用され、上限時間がcommand数倍になる。
- verifyの実行中にsourceが変わっても、証拠は実行前のsnapshotだけを記録する。

決定（`src/mlops_factory/harness/tasks.py`）：
- **bytecodeの破棄**：verifyは実行前に、projectの`src/`・`tests/`・`scripts/`の下の`__pycache__`を消してからsnapshotを取る（`purge_project_bytecode`）。projectのmoduleはsourceから作り直す。`.venv`の第三者packageのcacheには触れない。
- **一つの期限**：`timeout`は全commandに対する一つの期限とする。期限を過ぎて始められないcommandは、終了コード124（not started）で記録する。
- **実行後のsnapshot**：commandの実行後にもう一度snapshotを取る。実行前と違えば、証拠を`source changed during verification`で不合格にする。

これらは、検査中に起動して検査後に元へ戻すprocessまでは捕まえない。そのようなprocessは呼出しの後始末で止める（ADR-0006の追補、H04側の照合）。

検査：`tests/integration/test_harness.py`の次の3件。`purge_project_bytecode`を無効にすると、3件目が失敗することを確かめた。
- `::test_one_deadline_covers_all_verify_commands`
- `::test_sources_changed_during_verification_fail_the_evidence`
- `::test_planted_bytecode_does_not_replace_the_source`

## 追補（2026-11-16、M3のT03）：H01-R3

- 失敗：同じtaskを同じ秒に2回verifyすると、2回目のcommandのlogが1回目のlogを上書きした。1回目の証拠の`log_ref`は、別の実行の出力を指していた。T03では、開発loopの速い2回目の試行で、失敗した試行のlogが消えた（`test_loop_runs_a_task_to_done_with_fake_claude`）。
- 原因：logのfile名が秒の分解能で、書込みで開いていた。
- 修正：実行ごとのprefix（microsecondと乱数8桁）にし、logを排他的に作る（`harness/tasks.py`、`log_prefix`）。
- 回帰：`tests/integration/test_harness.py::test_two_verify_runs_in_one_second_keep_their_own_logs`。旧実装（秒のprefix・上書き）では失敗することを確かめた（mutation check、1/1）。
