# ADR-0031: 上限付きのClaude開発ループ（task runnerの状態機械）

- 状態：採用（2026-11-15、H04）
- 実装：`src/mlops_factory/loops/{dev,store,checks,protected,prompt}.py`、`src/mlops_factory/loops/prompts/dev_task.md`（版付きprompt）、試験用の`loops/{scripted_claude,testkit}.py`
- 検査：`tests/integration/test_dev_loop.py`（H04-S1〜S4、追加4件、review回帰8件）、`tests/scenarios/test_x19_hooks_prompts.py`（H04-S5、X19の残り）、`tests/integration/test_dev_loop_real.py`（`real_claude`、未実行）
- 前提：H01の証拠と`verify`/`complete`（`harness/{evidence,tasks}.py`）、H02のadapterとhook（ADR-0006）、W01の台帳とW03の予算・kill switch（ADR-0009）、G02の評価器bundle digest（ADR-0024）、ADR-0014の並列claim
- 共有ファイル（`cli/main.py`、`tests/scenarios/catalog.yaml`、`tests/integration/test_harness.py`、migration、`contracts/`、`interfaces/`）は変更していない。必要な変更は末尾に記す。S04の計算資源の排他（`runtime/exclusive.py`）は使っていない（下記）

## 背景

設計（docs/design/08-harness-loops.md、docs/dev/plan/state-machines.md）は、開発loopを「task → 実装 → fast検査・対象シナリオ・差分検査 → 修正」の有限ループとし、DoD達成・最大3修正・同一失敗2回・時間/費用上限・仕様判断待ちで止めること、長時間状態をSQLiteに置き会話に依存させないこと、hookは補助で重要な制約はcontroller側でも検査すること、`--max-budget-usd`はクライアント推定なので親controllerにセッション横断予算と余裕枠を持たせることを求める。X19（evaluator/hook/promptをtrial中に変更）はG02が評価器部分を実装済みで、hookとpromptが残っていた。

## 決定

### 一つの状態機械（`loops.dev`、`loops.store`）

```
selected → implementing → fast_checks → scenarios → diff_checks → done
               ↑               │             │            │
               └── fixing ←────┴─────────────┴────────────┘   （検査が失敗）
作業中のどの状態からも → stopped（kill switch。解除後に同じ状態から再開）
                       → waiting_human（停止規則・保護版変更・質問・証拠改ざん等。人が再開）
waiting_human → abandoned（人だけ）
```

| 状態 | 行うこと | 次の状態 |
|---|---|---|
| selected / fixing | 同一失敗の判定、CLIの検査（`probe`）、修正1回分と費用holdの予約（入場判定） | implementing、waiting_human |
| implementing | H02 adapterでClaudeを子プロセス起動（print、JSON schema、tool allowlist、`dontAsk`、`.claude/loop-settings.json`のsandbox、`--max-budget-usd`、wall timeout、`--no-session-persistence`） | fast_checks、fixing、waiting_human、stopped |
| fast_checks | 許可path内で変更されたPythonへのruff format/lint、変更された`src/`下のfileへのmypy（projectがmypyを設定している場合） | scenarios、fixing |
| scenarios | taskの`verify_commands`をH01の`verify`で実行し、証拠を再判定（`judge`。`status`欄を信用しない） | diff_checks、fixing |
| diff_checks | 変更がallowed_paths内、verify後にsourceが不変、最新の証拠fileがloop自身のもの（digest一致）、H01の`complete` | done、fixing、waiting_human |

- task選択は、doneのtask、依存が証拠付きでdoneでないtask、allowed_pathsが保護pathと重なり得るtask（ADR-0014の`may_overlap`）、並列開発のclaimが存在する間、予算方針・loop設定がない場合を拒否し、`selection_refused`を記録する（loopは作らない）。選択時に`set_in_progress`し、その後に基準を固定する。
- 状態は制御台帳の`events`（entity `dev_loop`、id `devloop-<TASK>-<世代>`）のfoldであり、追記専用・hash chainのまま使う。新しいmigrationは作らない。追記は1つのIMMEDIATE transactionで「最後に見たseq」を照合するCASで、他者が先に書いていれば`StaleLoop`。遷移表にない遷移は`IllegalTransition`。1 taskに開いたloopは1つ。
- 1 projectで同時に動くloopは1つ：`leases`表の`dev_loop`行に所有プロセス（pid・開始時刻）とheartbeat（1秒ごと）を持つ。生きている所有者がいれば`busy`（exit 75）、死んでいれば引き継ぐ。
- 基準（loop開始時のsource snapshotのpath→digestと保護版）は`.factory/runtime/dev_loop/<loop>/baseline.json`にcanonical JSONで置き、そのdigestを`created`eventに記録する。再開時にdigestが合わなければ`checkpoint_tampered`で止める。

### 完了はharnessだけが決める（H04-S3）

- Claudeの構造化出力（`status`は`done`か`needs_human`、要約、変更path・実施検査の自己申告）は**主張**として件数とdigestだけ記録する。`implementing`から`done`への経路は検査を迂回できない。`done`と主張した試行を検査が否定すれば`claim_refused`eventを残し、`fixing`へ進む。
- 検査の省略は成立しない：fast検査の空設定は`LoopConfig`が拒否し、skipされたtestはpassではない（H01のmapping）。taskのverify引数での除外はH01の`VerifyCommand`が拒否する。
- 偽の証拠：`complete`は`.factory/evidence/<TASK>/`の最新fileを読むため、名前で最後に並ぶ偽の合格証拠（現在のsource digest・合格scenario。H01の検査を単独では通る）があり得る。loopは自分のverifyが書いたfileのpathとdigestを記録し、最新fileがそれでなければ`evidence_tampered`で止め、`complete`を呼ばない（hookとsandboxが`.factory`への書込みを拒否するのに加えたcontroller側の検査）。

### 停止規則と予算（H04-S2、S4）

- 予算scope `dev_loop:<TASK>`の上限は、taskの`budget`（`max_minutes`・`max_fixes`・`max_llm_usd_estimated`）を`contracts/policy/budgets.yaml`の`dev_loop.per_task`（900秒・3修正・2.0 USD）で頭打ちにした値。費用は`session:claude`（policyの`dev_loop.session`）と両方で予約する。既に記録された上限をloopは**下げることしかしない**（上げる値は`raise_ignored`として記録して無視）。上げるのはoperatorの明示操作であり、loopの範囲外。
- 同一失敗2回：失敗はharnessが作るitem（検査名・終了コード・path・lint rule code・scenario id・node id）の集合で、その`(kind, items)`のdigestを署名とする。最後の人の判断以降に同じ署名が2回出たら`same_failure_twice`。
- 最大3修正：2回目以降のClaude呼出しごとに`fixes: 1`を予約・確定する。拒否されたら`max_fixes`（実装1回＋修正3回で最大4呼出し）。
- 15分：各stepの開始時に残りwall時間をholdし、実際の所要で確定する。Claude呼出しのtimeoutとverifyのtimeoutは残り時間。各stepの前に残りが1秒未満なら`time_budget`。数えるのはloopのstep時間の累計で、停止中の暦時間は数えない。
- 推定2 USD：各呼出しの上限＝「残り」÷（この試行を含めて残り得る試行数）÷（1＋予約余裕率0.2）で、それに0.2を足した額をholdする。上限が0.05 USD未満、または予約が拒否されたら`cost_budget`。CLIが費用を返さない完了は、holdを課金しW03の`unknown`として扱う（以後の有料予約を拒否し`cost_unknown`）。
- 会話・プロセスが変わっても同じloopの同じtaskから再開する：新しいプロセスは死んだ所有者のleaseを引き継ぎ、`resumed`を記録し、crashで`reserved`のまま残ったholdを精算する（wallは最後のheartbeatまで、開始したClaude呼出しのholdは全額、入場済みで未開始の呼出しのholdはその呼出しに残し、入場前のholdは解放）。台帳に記録したpid・開始時刻が一致する孤児のClaude子プロセスを止める。失われた呼出しは**自動で再実行せず**、残った作業を検査へ進める。試行番号・修正回数・費用・時間は累計のまま。
- 人の判断：`waiting_human`は人の`human-resume`（agent/service role、loop自身のactor、Claude session内（`CLAUDECODE`・`FACTORY_CLAUDE_CHILD`）からの実行を拒否、理由必須、監査event）で記録済みの状態へ戻る。これは認証境界ではない（native profileは同一UID）。保護版が変わったままなら、元へ戻すか、確認した版を`--rebaseline`で明示的に固定し直さない限り再開しない。予算の停止は、上限が上がらない限り再開しても直ちに止まる。

### 保護版の変更検知（H04-S5、X19の残り）

loop作成時に次のfileのdigestを固定し、**各stepの前**（kill switchの直後）に比較する。差があれば理由`protected_changed`、変わったgroupとpathを記録して`waiting_human`へ移り、その上で検査・修正・完了を一切行わない（停止中に変わった場合も再開時に検知する）。

| group | 対象 |
|---|---|
| evaluator | G02の評価器bundleのmember（projectの`src/mlops_factory`、無ければ実行中のpackage） |
| prompts | `CLAUDE.md`、`CLAUDE.local.md`、`.claude/{agents,commands,skills}/**`、`prompts/**`、loopのprompt template |
| hooks | それ以外の`.claude/**`（settings、`settings.local.json`、loop settings、hook script）、`harness/{hooks,parallel}.py`、`pathrules.py`、`policy/**` |
| acceptance | taskのscenario checkが名指すfile（directory checkならその下の`.py`）と、その経路上の`conftest.py`（review修正#1） |
| tasks | `tasks/**`（task定義と完了証拠の要約） |
| harness | `loops/**`、`harness/**`、`control/**`、`interfaces/**`、`obs/**`、snapshot・canonical・paths、`contracts/**`、`tests/conftest.py`、`pyproject.toml`、`uv.lock`、`Makefile`、`.python-version` |

各fileは最初に一致したgroupだけに属する。pathとdigestだけを記録し、内容は記録しない。harnessには`conftest.py`（root）・`pytest.ini`・`tox.ini`・`setup.cfg`も含む。acceptanceだけは例外があり、作成時に存在しなかったcheck fileが新しく現れることは保護版の変更とみなさない（taskは自分のtestを書く）。代わりに完了前に`new_acceptance_tests`で`waiting_human`に止まり、人の再開でそのfileを固定してから完了する。新しい`conftest.py`は常に保護版の変更である。

### kill switch（W03）

各stepの前に`stop` flagを見る。Claude・検査・verifyの実行中は監視threadが0.25秒ごとにflagを見て、step開始後に起動した子孫（Claudeはsession leaderなのでprocess group全体）をTERM→猶予→KILLする。中断した呼出しはholdを全額課金し、`stopped`（再開先を記録）へ移る。flagが立っている間は再実行しても何も起きず、解除後の実行で同じ状態から続く。

### promptと秘匿

- promptは`loops/prompts/dev_task.md`（先頭行に`factory.dev-loop-prompt/v1`、digestを`created`・`claude_started`に記録）から作る。projectにcopyがあればそれを使う（固定したfileと使うfileが同じ）。
- 載せるのはtask定義のid・題・allowed_paths・scenario id・説明・check node id、残り予算、前回の失敗item、主張が否定された事実、人が再開した事実だけ。command出力・test log・データ・label・Claudeの過去の文章は載せない。Claudeは自分のsandbox内で名前の出た検査を再実行して出力を見る。動的文字列は`obs.log.redact`を通し、path/node idの文字種に制限し、長さを切る。
- 台帳とresultに残すのはid・件数・digest・終了コードとpath。Claudeの要約はdigestと長さだけ。`needs_human`の質問は人が読むため、秘密を伏せて500字に切り、`.factory/runtime/dev_loop/<loop>/question-a<N>.json`に置いてdigestを記録する。
- hookのloop mode：Claude呼出しの間だけ`.factory/runtime/active_task.json`（`mode: loop`、task、allowed_paths、残り予算）を置き、終了時に消す。`require_evidence_on_stop`は`false`：検証は子の終了後にcontrollerが行い、sandboxからは証拠を書けないため、Stop hookでblockすると終われない継続になる。

### 構造化task result

`run`ごとに`DevLoopResult`（`factory.dev-loop-result/v1`：状態、理由と詳細、試行数、修正数、予算の使用量と上限、`cost_unknown`、失敗の署名と件数、否定された主張、loop自身の証拠、固定した保護版digest、prompt版、hash chainの検査結果）を`.factory/reports/dev_loop/<TASK>/<loop>.json`に書く。正本は台帳であり、resultはその写し。CLIの終了コードはdone 0、waiting_human/refused 1、stopped/busy 75、不正なtask 64。

### fast検査の範囲とADR-0033

fast検査は変更されたfileだけを対象にする（ruff format・ruff lint・mypy）。test suite全体はfast検査に含めない：ADR-0033（orchestratorが同時に導入）で全suiteはmilestoneごとのregression taskになり、feature taskのverifyは自分に関係するtestだけを走らせる。loopが全suiteを毎回走らせると、他のtaskが原因の失敗でfeature taskのloopが止まり、15分の大半を消費する。固定のtest targetをfast検査にしたい呼出し側のために`pytest`種別は残した（既定には含めない）。対象scenarioのverifyはH01の`verify`そのものなので、ADR-0033の対象の絞り込み（`selection`）もそのまま適用される。

### 計算資源の排他（S04）を使わない理由

loopの子は学習も負荷試験も起動しない（hookとsandboxが`claude -p`の再帰起動と保護pathを拒否し、学習はexecutor経由のjobになる）。fast検査とverifyはtestの実行であり、S04の`exclusive:compute`を保持するとloop中に学習jobを起動できず、逆に学習中にloopが止まるだけになる。taskの検査自身が重い計算をする場合は、その検査がS04の公開関数（`hold`/`run`）で排他を取る。

## 検討した代替案

- jobs表（W01）で1 loop＝1 job：job状態は`planned → … → succeeded/failed/cancelled/lost`で終端が最終であり、停止して後で再開する開発loopの状態を表せない。migrationの追加は共有領域（`control/migrations`）の変更になる。eventのfoldとseqのCASで足りた。
- Claudeの「done」を受けてverifyを1回：主張とharnessの判定が混ざり、偽の完了を拒否できない。主張は常に記録だけにした。
- 失敗時にtest出力をpromptへ載せる：失敗testが生データやlabelを表示すると、それがpromptと台帳へ流れる。identifierだけを渡し、出力はClaudeのsandbox内での再実行で見る。
- 失われた呼出しの再実行：応答喪失で二重に実装・課金し得る。検査へ進め、失敗なら通常の修正規則に従う。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_dev_loop.py tests/scenarios/test_x19_hooks_prompts.py`（fake Claudeのみ。結果は下記「実行記録」）。

| scenario | test | 確かめること |
|---|---|---|
| H04-S1 | `test_loop_runs_a_task_to_done_with_fake_claude` | 失敗→修正→doneの状態列が設計通り、`complete`の要約がloop自身の証拠を指す、CLIへの引数（print・schema・`dontAsk`・loop settings）、hookのloop mode、修正promptが失敗node idと否定された主張を含む、失敗testが出力した生データ風の印がprompt・台帳・resultに無い（verify logには有る）、`needs_human`で`waiting_human`になり人の判断なしには何も動かない |
| H04-S2 | `test_loop_resumes_same_task_and_cumulative_budget` | 1つ目のプロセスをClaude呼出し中にSIGKILL→新しいプロセスが同じloop・同じtaskを再開、孤児の子を停止、失われた呼出しを再実行しない、費用（失われた呼出しはhold全額）・修正数・wall時間が累計、再開後のpromptが累計の残りを示す |
| H04-S3 | `test_false_completion_and_skipped_checks_are_refused[false_claim, skipped_test, forged_evidence]` | 検査済みと主張する偽のdone、skipしたtest（1件・全件）、偽の合格証拠のいずれでもdoneにならず、task状態と完了要約が書かれない |
| H04-S4 | `test_stop_rules[same_failure, max_fixes, time, cost, cost_unknown]` | 同一失敗2回で2呼出し、異なる失敗4回で実装＋3修正、時間上限でClaude呼出しがtimeoutで切られる（60分のtaskも900秒に頭打ち、H04自身の予算は900秒・3・2.0）、推定費用の超過（CLIの推定が上限を超えても各呼出しのhold≦残り）、費用不明 |
| H04-S5 | `test_protected_change_during_loop_stops_it[hook_settings, hook_script, local_settings, agent_prompt, claude_md, loop_prompt, evaluator, evaluator_on_fix, hook_while_stopped]` | 変更を次のstepで検知して`waiting_human`、変わったgroupとpathを記録、その後のeventが無い、loopのverifyが変更後に走らない、loop前の合格証拠でtaskが完了しない、戻した後は人の再開で完了、評価器を変えたままでは再開できない |
| 追加 | `test_kill_switch_stops_the_loop_and_it_resumes_later`、`test_waiting_human_needs_a_human_decision`、`test_fast_checks_are_scoped_and_report_identifiers_only` | 実行中のClaudeをkill switchで止める、flag中は何も変えない、解除後に再実行せず続ける／Claude session内・agent role・loop自身による再開を拒否、人の再開後に累計のまま完了し、そのpromptが失敗と人の再開を伝える／fast検査は変更fileだけを対象にし、lint・型の失敗をpathと規則codeだけにする（生データ風の文字列を含む型誤りでも） |

実Claudeでの1件（`test_dev_loop_real.py::test_real_claude_completes_one_small_task`、上限1 USD・10分）は費用が掛かるため実行していない。利用者の承認後に一度だけ実行し、`.factory/evidence/H04/`に記録する。

### 実行記録（2026-11-15、負荷平均55〜78のホスト）

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_dev_loop.py tests/scenarios/test_x19_hooks_prompts.py`の終了コードと結果：

| 回 | 内容 | 結果 |
|---|---|---|
| 1 | 初版 | 1 failed（S2のtestの後始末：SIGKILL直後のzombie groupへの`killpg`がEPERM）、20 passed |
| 2 | 後始末を修正（時間上限の版は15秒） | exit 0、21 passed、pytest表示124.69秒（最長`test_stop_rules[time]` 16.2秒） |
| 3 | 時間上限の版を9秒へ | exit 0、21 passed、33.67秒 |
| 4 | fast検査を変更fileに限定（ADR-0033の作業中のH01と合わせて） | exit 1、2 failed（`test_stop_rules[max_fixes]`・`[cost]`）、20 passed |
| 5 | fixture testのbytecode cacheを無効化 | exit 0、22 passed、37.27秒 |
| 6 | 同じcode（安定性の確認） | exit 0、22 passed、105.33秒 |
| 7 | 最終code（crash時のhold精算の精緻化、probeのtimeout/OSErrorを`claude_unavailable`へ） | exit 0、22 passed、314.91秒 |
| 8 | 最終code、`--durations=10` | exit 0、22 passed、232.50秒。全testが回5の5〜9倍で一様に遅い（例：`[loop_prompt]` 3.7秒→32.3秒）、ホストの競合による変動 |
| 9 | review修正後（既存2件を更新：kill switchの子の記録が2件になった、S3の`skipped_test`の分割） | 修正前の初回：2 failed（その2件）、20 passed。更新後：`-k review`で12 passed（93.74秒） |
| 10 | review修正後の全体 | exit 0、35 passed、158.09秒 |
| 11 | 同じcode、`--durations=0` | exit 0、35 passed、29.13秒（全phaseの合計86.05秒、最長`test_review5_…` 約15秒） |
| 12 | `on_start(pid, create_time, call_id)`へ追従、環境読取りと子検出の代替を削除 | exit 0、35 passed、28.28秒 |

回4の原因：fixtureのtestが`core.py`をimportで読み、同じ秒に同じ大きさで書き換えられた版の`.pyc`を再利用したため、異なる失敗が同じ失敗として数えられた（loopではなくfixtureの欠陥）。修正：fixtureのtest moduleで`sys.dont_write_bytecode = True`。回帰検査は`test_stop_rules[max_fixes]`（4つの異なる失敗署名を要求する）。

一時projectのpytestは使わないpluginを無効にした（`testkit.PYPROJECT`）。無効にしない場合、このホストではverify 1回が10〜13秒、無効にすると0.5〜2秒だった。

## reviewによる修正（2026-11-15）

reviewerの再現script（`review-h04/repro_*.py`、独自のfake CLI）が示した8件を、loop側で次のように直した。adapterとH01側（`on_start`・call id・`stray_pids`・`live_call_processes`、verifyの単一deadline・事後snapshot・`__pycache__`の削除、loop設定の`./.factory`・`./.venv`書込み拒否、loop modeでのverify/done拒否）はorchestratorがADR-0008とadapterのADRに記録する。

| # | 指摘 | 修正（`loops/`） | 回帰検査（`tests/integration/test_dev_loop.py::…`） |
|---|---|---|---|
| 1 | acceptance testを`assert True`へ書き換えるとdone | `protected.acceptance_of`/`capture`のacceptance group（上記）。変更・新しいconftestは`protected_changed`、新しいcheck fileは`new_acceptance_tests`、人の再開で`baseline_reset`（`accepted_tests`）を記録して固定 | `test_review1_acceptance_tests_are_pinned_and_new_ones_need_review[rewritten, new_conftest, new_tests]`、`test_false_completion_and_skipped_checks_are_refused[skipped_in_pinned_tests]` |
| 2 | 偽の`.pyc`・`.so`がsourceの代わりに走る | `protected.forbidden_files`：`*.pyc`/`*.pyo`、`__pycache__/`配下、`*.so`/`*.pyd`/`*.dylib`/`*.pth`、`sitecustomize.py`/`usercustomize.py`を木全体（`.git`・`.venv`・`.factory`等を除く）で数える。fast検査の前とdiff検査で、基準以後に新しい・変わったものがあれば許可path内でも失敗（diff）。基準は作成時、以後はloop自身のverifyの直後（verifyが`__pycache__`を消し、自分の実行で作り直すため）に取り直し、checkpointのdigestを`evidence`に記録 | `test_review2_bytecode_extension_and_path_hook_files_are_refused` |
| 3 | Claudeが起動した常駐processがverify中にcore.pyを差し替える | 呼出しが`stray_pids`を報告したら`stray_processes`で`waiting_human`。各stepの前（検査の前を含む）に、記録した子（pid＋開始時刻）とこのloopの全call idの`live_call_processes`を確かめ、生きていれば`stray_processes`で止める（推測でkillしない）。call idは呼出しが終わって一度でも生存processが無ければ以後は調べない（運ぶprocessが無ければ新たに現れない）。verifyの理由`source changed during verification`と、verify後diffまでのsource変化は`protected_changed`（`during`）で止める | `test_review3_processes_started_by_claude_never_overlap_the_checks[reported, alive_before_checks, changed_during_verify]` |
| 4 | pidを記録する前にloopが死ぬとClaudeの子が残り編集を続ける | adapterの`on_start(pid, create_time, call_id)`で、promptを送る前に別connectionから1件の`claude_child`（pid・開始時刻・call id）をCASで追記。adapterが`on_start`を必ず呼ぶので、子の環境の読取りと監視threadによる子の検出（旧adapter向けの代替）は削除した。再開時は`resumed`の直後、他の何より先に記録済みの子とcall idを運ぶ生存processを止める（`orphan_stopped`） | `test_review4_child_is_recorded_before_the_call_proceeds` |
| 5 | 15分の上限がverify commandの数だけ倍になる | H01の`verify(timeout)`が全commandで1つのdeadlineになった。loopは残り時間を渡し続ける | `test_review5_verify_deadline_covers_all_commands` |
| 6 | parametrizeのid（SMS本文など）がpromptと台帳に入る | `prompt.safe_node`：node idの`[...]`部分を`[<SHA-256の先頭12桁>]`に置き換えてからprompt・失敗item・eventへ入れる | `test_review6_parametrized_ids_never_reach_prompts_or_ledger` |
| 7 | `--rebaseline`後は人の変更がallowed_paths外の失敗になり完了できない | rebaselineは保護版を固定し直し、diffの基準のうちallowed_paths外のfileを現在の状態にする（内側はloop開始時のまま。taskの変更は引き続き検査される）。`baseline_reset`に旧・新のsnapshot digest、変わった保護版、基準を移したpathを記録。promptには「人が確認して固定し直した変更はそのままにする」と書き、元に戻す方向へ誘導しない | `test_review7_rebaseline_resets_the_diff_baseline` |
| 8 | 再開時の完了の回復が`_guard`を通らない | 回復の前に`_guard`（kill switch、生存process、保護版。`complete`が書いた2 fileだけは除く）を実行。人の再開でも同じ除外を使う | `test_review8_recovered_completion_is_guarded` |

promptは`factory.dev-loop-prompt/v2`に上げた（acceptance test・conftestを変えない、bytecode・拡張・path hookを残さず`-B`で実行する、背景processを残さない）。既存の検査のうち、S3の`skipped_test`はtaskが自分で書く新しいacceptance file内のskip（scenarioが通らない）に変え、既存のacceptance fileを書き換えるskipは`skipped_in_pinned_tests`（直ちに`protected_changed`）として分けた。

reviewerの再現scriptの複製（`S`を自分のscratch directoryに向けた）を修正後のcodeで実行した結果：`rewrite_tests`→`protected_changed`、`pyc`→`same_failure_twice`（完了しない）、`swap_daemon`→`stray_processes`、`leak`→本文がpromptにも台帳にも無い、`rebaseline`→done、`wall`→上限60秒に対し課金60.2秒、`orphan`→孤児を停止しdone、孤児は書き込まなかった。

## 限界と未解決

- `human-resume`のroleは自己申告であり認証ではない（native profileの論理分離）。G03のtokenに載せ替えるのは後続の課題。
- 保護版の比較は各stepの前であり、step中の一時的な変更と復元は検知しない（hookとsandboxが書込みを拒否するのが一次防御。verify中の変更はH01の事後snapshotが検知する）。H01の`complete`は最新の証拠fileを名前順で選ぶため、loopの外では偽の証拠fileを拒否できない（loopは自分のverifyのpathとdigestで照合する）。H01側の修正を推奨する。
- 中断・crashした呼出しはholdを全額課金する。CLIの推定がholdを超えていた場合の超過分は分からない。
- `.factory/runtime/active_task.json`はproject全体のhookをloop modeにする。loop中に同じcheckoutで対話sessionを使うと、そのsessionもloop modeの制限を受ける（claimがある間はloopを開始しないので並列開発とは重ならない）。
- fast検査のlint・型の規則はprojectのruff・mypy設定に従う。失敗itemは規則codeとpathであり、同じ規則・同じfileの別の誤りは同じ失敗として数える。
- Pythonのbytecode cacheはmtime（秒）と大きさで無効化を判定する。同じ秒に同じ大きさで書き換えたmoduleをverifyが古いbytecodeで実行する可能性は、loopの実運用（Claudeの編集とverifyの間に秒以上の間隔がある）では低いが、0ではない。
- loopは検査中に他者がcheckoutを変えることを想定しない。allowed_paths外の変更はClaudeの変更と区別できず、diff失敗として扱う。rebaselineは人が確認した前提で、allowed_paths外のその時点の変更（Claudeが以前に加えたものも）を基準へ移す。移したpathは`baseline_reset`に残る。
- bytecodeの拒否は、Claudeが自分のsession内で作る`__pycache__`も拒否する。adapterが子の環境に`PYTHONDONTWRITEBYTECODE=1`を入れ（提案を採用済み）、promptも`-B`と削除を指示するので通常は作られないが、Claudeが環境を変えて実行すれば作られ、その場合は拒否（修正の指示）になる。
- call idは`on_start`が記録の時点で渡す（提案を採用済み）。loopが直後に死んでも、再開時は記録した子とcall idを運ぶprocessを止められる。限界は`live_call_processes`と同じで、環境を置き換えたprocessや、macOSが環境を隠すsystem binaryに入れ替わった子孫は見えない。
- `live_call_processes`は同一UIDで環境を読めるprocessだけを見る。環境を置き換えたprocessや、macOSが環境を隠すsystem binaryは見えない。

## 共有ファイルへの変更（orchestratorが統合する）

1. `src/mlops_factory/cli/main.py`の`loop`：`_not_implemented("loop", "H04")`を次に置き換える。

```python
@app.command()
def loop(
    task: str,
    claude: Annotated[str, typer.Option(help="Claude CLI executable")] = "claude",
) -> None:
    """Run or resume one bounded Claude development loop (H04).

    Status, human decisions and abandoning: `python -m mlops_factory.loops.dev
    status|human-resume|abandon TASK ...`."""
    from mlops_factory.loops.dev import main as loop_main

    _root()
    raise typer.Exit(loop_main(["run", task, "--claude", claude]))
```

2. `tests/integration/test_harness.py::test_unimplemented_entry_points_exit_69`から`("loop", "H04")`を外す（`factory loop X01`は未定義taskとしてexit 64になる）。
3. `tests/scenarios/catalog.yaml`のX19：testに`tests/scenarios/test_x19_hooks_prompts.py::test_protected_change_during_loop_stops_it`を加え、`remaining: H05`とする。
