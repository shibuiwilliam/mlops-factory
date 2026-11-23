# ADR-0060: harnessの強化（gitの安全な呼出し・`.git`の保護・bytecode・ネストしたproject）（M5のH08）

- 状態：実装済み・未verify（2026-11-19、H08。実装役impl-h08。verifyとdoneは主セッションが行う。共有fileの変更は下記「共有fileへの依頼」）
- 実装：`src/mlops_factory/snapshot.py`、`loops/checks.py`、`loops/protected.py`、`loops/factory/controller.py`・`workspace.py`（`loops/testkit.py`は確認のみ）
- 検査：`tests/integration/test_harness_hardening.py`（18件、約7秒）
- 関連：ADR-0001（snapshot）、ADR-0031（開発loop）、ADR-0056（L03。統合項目3–5、再レビュー指摘N1）、ADR-0059（M5の計画）

## 背景

M4のL03で、M4の範囲外のharnessの課題が3つ残った（ADR-0056の統合項目3–5）。

1. **gitの設定は、作業木を書ける者が決めるdataである。** snapshotの`git status`は、`.git/config`の`core.fsmonitor`・`core.hooksPath`、`.gitattributes`が指す`filter.<name>.clean`、`include`先の設定を通じて、commandをharnessのprocess（Claudeのsandboxの外）で実行しうる。実Claudeがrunのrepositoryの`.git/config`を書けば、harnessがそれを実行する。
2. **pytestのfast checkがbytecodeを書く。** 開発loopは、自分のverifyの後に新しい`__pycache__`・`.pyc`を禁止fileとして拒否する（H04）。fast checkのpytestが書いたbytecodeが次の試行で拒否され、loopが完了しない。
3. **git-ignoredなdirectoryの中のprojectで、snapshotが空になる。** `git ls-files`は外側のcheckoutに答えるので何も列挙せず、diffの検査と「verify以降にsourceが変わっていない」検査が空虚に通る。

## 決定

### snapshotのgit呼出し（`snapshot.py`）

- 全ての呼出しを`git --no-pager -c core.fsmonitor=false -c core.hooksPath=/dev/null -c core.untrackedCache=false -C <root> ...`で行う（command-lineの設定は、全ての設定fileに勝つ）。
- 環境は、呼出し側の`GIT_*`変数を全て除き（`GIT_DIR`・`GIT_WORK_TREE`・`GIT_CONFIG_*`の注入を防ぐ）、`GIT_CONFIG_NOSYSTEM=1`・`GIT_CONFIG_GLOBAL=/dev/null`・`GIT_OPTIONAL_LOCKS=0`・`GIT_NO_REPLACE_OBJECTS=1`を足す。利用者・systemの設定を読まず、indexを書かない（index hookが発火しない）。
- 作業木の設定は、gitがindexを読む前に`git config --list --show-scope -z`（fileを解析するだけ）で列挙し、`UNSAFE_CONFIG`のkey（`include`・`includeIf`・`filter.*`・`core.fsmonitor`・`core.hooksPath`・`core.sshCommand`・`core.pager`・`core.editor`・`core.worktree`・`diff.external`・`credential.helper`・`gpg.program`・`remote.*.uploadpack`・`trace2.*`ほか）を持つ作業木は`SnapshotRefused`で拒否する。理由はkeyの形（`core.fsmonitor`、`filter.*.clean`）だけで、値と副名は出さない。設定を読めない時は`config:unreadable`で拒否する（安全側）。
- 実行するgitのsubcommandは`rev-parse`・`config --list`・`ls-files`・`ls-tree`だけ。どれも内容を変換しないので、設定がcheck後に変わってもfilterは動かない。`git_dirty`は`git status`をやめ、`ls-files --stage -v`・`ls-tree`のgit blob IDと作業木のfileから自前で計算する（`git status`と同じ意味。ただしeol・ident・filterの変換は行わない：変換するrepositoryは`git status`がcleanでもdirtyと報告しうる）。
- 作業木が外側のcheckoutの中にある（`git rev-parse --show-toplevel`がrootと違う）時、またはgitがない時は、directoryを走査する（`WALK_SKIP`：`.git`・`.venv`・`.factory`。directoryへのsymlinkはfileとして列挙し、辿らない）。ADR-0001の列挙（tracked＋untracked・非ignored）は、rootが自分の作業木の先頭にある普通のrepositoryでは変わらない（同じdigest）。

### `.git`の保護（`protected.py`、loop settings）

- 保護版に`git` groupを足し、`git_control(root)`が**gitを実行せずfileとして**読む：`.git`がfile・linkならそのpointer、gitdir（linked work treeでは`commondir`も）の`config`・`config.worktree`・`commondir`・`hooks/**`・`info/**`・`objects/info/alternates`・`http-alternates`、`modules/`の各submoduleの同じfile、`worktrees/`の各`config.worktree`・`commondir`。index・refs・logs・objectsは通常のgit利用で変わるので固定しない。変更は`protected_changed`（`waiting_human`）で、checkやgitより前に止まる。`git` groupを持たない古いbaselineは、その群を除いて比べる。
- `.git`と`.git/**`は保護patternに加え、taskの`allowed_paths`がこれと重なれば`protected_overlap`で開発loopに乗せない。
- `.claude/loop-settings.json`の`sandbox.filesystem.denyWrite`に`./.git`、`permissions.deny`に`Edit(./.git/**)`を加える（共有file。下記）。

### pytestのfast check（`checks.py`）

- `check_env(kind)`：`pytest`のfast checkだけ`PYTHONDONTWRITEBYTECODE=1`を足す。verify run（`harness.tasks.verify`）は変えない（loopが後で再走査する）。

### L03の封じ込めの置換（`factory/controller.py`、`workspace.py`）

- `REAL_CLI_ALLOWED = False`を廃止し、`HARDENING`（5項目）と`hardening_problems()`に置き換える。実CLIの`FactoryLoop`は、強化を**実際に動かして**確かめる：fsmonitor・index hookを持つ探索用repositoryに対するsnapshotがhookを動かさず拒否すること、`git_control`が探索用repositoryの`config`とhookを固定すること、run projectに配るloop settings（`workspace.layer_sources`）が`./.git`のsandbox書込拒否と`Edit(./.git/**)`を持つこと、pytestのfast checkがbytecodeを書かないこと。欠ければ`Refused(["real_cli_blocked:<項目>"])`で、何も書かず、何も呼ばない（CLIのexitは64）。scripted CLIは`.git`を書かないので検査しない。
- `workspace._git`も同じ`GIT_CONFIG_OVERRIDES`と、呼出し側の`GIT_*`を除いた環境で動かす（`init`・`add`・`commit`は書くので`GIT_OPTIONAL_LOCKS`は付けない）。

## 代替案

- **`git status`を使い続け、危険な設定を`-c`で上書きする**：filter driverと未知の設定keyが残る。内容を変換しないsubcommandだけを使う方が、列挙より閉じている。
- **`GIT_CONFIG_*`だけで設定を無効化し、拒否しない**：`include`先・filterの有無を呼出し側が気付けない。危険な設定は、実行を防ぐだけでなく、理由付きで拒否する（事実を残す）。
- **外側のcheckoutのignoreを`git check-ignore`で調べる**：それでも外側のrepositoryの設定を読む。走査の方が単純で、設定に依存しない。

## 限界

- `git_dirty`は内容変換を行わない（上記）。tracked fileは全て走査時にhashするので、巨大なtracked fileが多いrepositoryでは遅くなる（git statusのstat cacheを使わない）。このrepositoryの840 filesは約0.2秒。
- 拒否するkeyは列挙である。列挙にないkeyがcommandを動かしても、実行するsubcommandが内容を変換しない・hookを読まないことが第二の防御になる（`rev-parse`・`config --list`・`ls-files`・`ls-tree`のみ）。
- 実CLIがsandbox内で`.git`へ書けないことは、Claude Codeのsandboxの文書に基づく。実Claudeでは確認していない（Q04）。loop settingsの拒否は第一の防御、`git_control`の固定は変更の検出（第二の防御）であり、どちらかだけに頼らない。
- 既存のsubmodule・linked work treeの内部（`modules/`・`worktrees/`）は、上記のfileだけを固定する。

## 実装役の再レビュー（前の実装役が中断した部分の確認）

前の実装役の途中の編集を、読み直して検証した（信用せず、全ての受入シナリオを実行した）。

- `snapshot.py`・`checks.py`・`protected.py`・`controller.py`・`workspace.py`は、受入の挙動を満たしており、変更は不要だった。`testkit.py`は変更不要。
- 実git 2.50.1で、`git config --list --show-scope -z`の出力形式（`scope\0key\nvalue\0`）と、このrepository自身の`.git/config`が拒否されないこと（`remote.origin.url`は拒否対象でない）を確かめた。
- testは、罠を実際に仕掛け（H08前のsnapshotと同じplain gitがsentinel fileを書くことを先に確かめ）、sentinelが書かれないことと拒否の理由keyを確かめる。独立のoracleは`git status`・`hashlib`・`os.walk`。
- 変異（仮想のpluginで差し替え）の検査：`UNSAFE_CONFIG=()`、設定検査の無効化、`GIT_CONFIG_GLOBAL`の除去、呼出し側`GIT_*`の持込み、`git_control`を空にする、`check_env`をbytecode有りにする、`_same_dir`を常に真にする、のそれぞれで、対応するtestが失敗することを確かめた。

## 検証

| シナリオ | test | 内容 |
|---|---|---|
| H08-S1 | `test_snapshot_never_runs_repository_configured_commands`（10 case） | fsmonitor・hooksPath・filter・include・includeIf・`.git`file・`.git`link（拒否と理由）、既定のhooks directory・利用者設定・呼出し側`GIT_*`（拒否せず、実行もしない。別repositoryの内容を見ない）。ほかに`test_ordinary_repositories_keep_their_snapshot_digest`（digest・excluded・dirtyが`git status`と一致） |
| H08-S2 | `test_git_control_files_are_protected_during_a_loop`（config・hooks・info） | loop settingsとClaudeに渡したsettingsが`.git`書込を拒否。変更でloopが`waiting_human`/`protected_changed`、check・evidence前に停止、人の再開は変更中は拒否、復元後に1回の呼出しのまま完了。ほかに`test_git_control_pins_follow_pointers_and_links` |
| H08-S3 | `test_fast_checks_write_no_bytecode_and_a_second_attempt_completes` | 修正前相当のpytestがbytecodeを書くこと（oracle）、fast checkは書かないこと、1回目失敗・2回目が拒否されず完了 |
| H08-S4 | `test_nested_project_in_an_ignored_directory_is_walked` | plain gitは空を返すこと、snapshotは`os.walk`と一致し空でないこと、diffの検査が許可外の変更を検出 |
| H08-S5 | `test_factory_loop_admits_a_real_cli_only_with_the_hardened_harness` | 5項目それぞれを欠くと`real_cli_blocked:<項目>`で拒否（FactoryLoopとCLI exit 64、何も書かず呼ばない）、全て揃うと実CLIのshimで比較が動く。実CLIは呼ばない |

## 共有fileへの依頼（主セッションが入れる）

1. `.claude/loop-settings.json`（H08-S2・S5が要る）：
   - `permissions.deny`に`"Edit(./.git/**)"`を足す（例：`"Edit(./.factory/**)"`の次）。
   - `sandbox.filesystem.denyWrite`に`"./.git"`を足す（例：`"./.factory"`の次）。
   - この変更は`protected`の`hooks` group（`.claude/**`）の変更なので、loopの再baselineと、H02・H04・L03・X19の再verifyを伴う。
2. `tests/integration/test_factory_loop.py::test_real_cli_comparisons_pin_the_cli_and_need_a_model`（L03の既存test。`controller.REAL_CLI_ALLOWED`を参照するので、今は`AttributeError`で失敗する）：`# re-review N1`の行から`monkeypatch.setattr(controller, "REAL_CLI_ALLOWED", True)`までを、コメント1行（`# H08 (ADR-0060): the hardened harness admits a real CLI; the refusal is tested in test_harness_hardening`）に置き換える。以降は変更なし。上の1.を入れた状態で通ることを確認した。`monkeypatch`・`CliRunner`・`factory_loop_app`・`controller`がそのtest fileで他に使われなくなれば、importを整理する。
3. `src/mlops_factory/loops/factory/cli.py`のdocstring（`A real CLI is refused for now (...)`の文）：「実CLIは、harnessの強化（H08）が入っている時だけ受け付ける（`real_cli_blocked:<項目>`で拒否）。受け付ける場合も明示的な`--model`が要り、pinされる」の趣旨に書き換える。
4. `docs/dev/adr/0056-factory-improvement-loop.md`：「統合時に必要な変更」5と`REAL_CLI_ALLOWED`への言及に、「H08（ADR-0060）で置換済み」を追記する。
5. 主セッションの再verify：H01（snapshot）・H04（checks・protected・開発loop）・L03、およびsnapshotを使うtask（lineage・候補のmanifestなど）。外側のcheckoutの中のprojectのsnapshotが、`git ls-files`のcwd相対の列挙から走査に変わった（rootが自分の作業木の先頭にあるprojectの列挙は変わらない）。
