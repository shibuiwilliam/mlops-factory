# ADR-0032: ハーネスの観測と失敗の回帰化（失敗の分類・上限付きtrace・実際の失敗の登録）

- 状態：採用（2026-11-15、H05）
- 実装：`src/mlops_factory/harness/failures.py`（分類表・集計・失敗の登録と機械検査）、`src/mlops_factory/harness/trace.py`（上限付きtrace）
- 検査：`tests/integration/test_harness_observe.py`（H05-S1〜S4）
- 手順：[docs/dev/runbooks/failure-regression.md](../runbooks/failure-regression.md)
- 前提：H04の開発loop（ADR-0031）、H01の証拠（ADR-0008・0033）、H02のadapterとhook（ADR-0006）、W01の台帳とjob・W03の予算（ADR-0009）、G01/G02の評価器（ADR-0022・0024）、`contracts.manifests.FailureClass`
- 共有ファイル（`cli/main.py`、`tests/scenarios/catalog.yaml`、`loops/**`）は変更していない。必要な変更は末尾に記す（X19の台帳とCLIは統合済み）。
- review（2026-11-15）の指摘8件を修正した。末尾の「reviewによる修正」に記す。

## 背景

設計（docs/design/08-harness-loops.md）は、工場改善のループを「失敗trace → harness変更候補 → 固定回帰課題で比較」とし、計画（docs/dev/plan/m2.md#H05）は次の3つを求める。

- 失敗を7種類に区別する：仕様不明・データ違反・実装bug・依存/環境・計算資源・統計的改善なし・ポリシー拒否。
- traceにtask・job・契約・候補のIDを含める。
- 実際に起きた失敗から「最小再現 → 修正 → 回帰検査」を作る。harness自身の失敗を、製品モデルの性能低下として集計しない。

M0〜M2では、実際の失敗が各ADRに散らばって記録されていた。例：H06-R2、W01-R1、H01-R1（ADR-0014の実践記録）、ADR-0033の問題、H04のreview指摘（ADR-0031）。これらには、失敗の種類、回帰検査のnode idが実在するか、修正が記録されているかを機械的に確かめる手段がなかった。

失敗の種類は、run・MLflowの記録用に`FailureClass`（12値）が既にあった。7種類はその先頭7値と同じ名前にした。

## 決定

### 失敗の種類（kind）

| kind | 意味 | 例 |
|---|---|---|
| `spec_unclear` | task・契約・閾値について人の判断が欠けている | 開発loopで`needs_human`、`threshold_pending` |
| `data_violation` | dataが契約に違反した | D02の`LeakageError`、holdoutの変更 |
| `implementation_bug` | code（変更・候補・Factory）が誤って動く | 対象scenarioの失敗、jobのexit 1、`harness_error` |
| `dependency_environment` | 依存・CLI・device・hostの環境が失敗した | Claude CLIがない、jobのlost、device error |
| `compute_resource` | wall time・memory・出力量・予算が尽きた | RSS上限、timeout、W03の予約拒否、開発loopの15分・2 USD |
| `no_statistical_improvement` | 評価器が、候補の方が良いことを示せない | gateの`no_clear_difference`・`regressed`・`below_floor`・`ci_too_wide` |
| `policy_denied` | policy・保護・人の停止が続行を拒否した | hookのdeny、adapterの`refused_request`、`protected_changed`、`evaluator_changed`、kill switch |

`FailureClass`のうち7種類にない値は、次のように写す（source `job`）。
- `device_error`・`infrastructure_transient`・`lost` → `dependency_environment`
- `timeout` → `compute_resource`
- `cancelled`（人の取消・kill switch） → `policy_denied`

### 何についての証拠か（subject）

| subject | 意味 |
|---|---|
| `model` | 凍結した候補の挙動と、測った品質。評価器の判定と、候補自身の出力に関する受入の拒否 |
| `data` | 製品のdataとその契約 |
| `change` | 開発中のcode変更が、harnessの検査を通らなかった（開発loop） |
| `harness` | Factory自身とそのhost。code・test・hook・Claude adapter・planner・台帳・executorのjob・予算・保護。例：H01-R1の検査どうしの干渉、W01-R1のmigrationの競合 |

### 分類は信号の表で決める

- 分類の入力は信号`Signal(source, code)`である。sourceは観測した経路、codeはその経路の安定したcodeである。表`RULES`が`(kind, subject, model outcome)`を返す。
  - sourceとcodeは表のkeyと完全に一致しなければならない。大文字小文字や空白を正規化しない。
  - 出力文・log・assertion messageは解析しない。同じ信号は常に同じ分類になる。
  - `rule`欄に、判定した表の行（例：`claude:cli_missing`）を残す。
- source：
  - `job`：W01の`failure_class`
  - `dev_loop`：H04の失敗記録`failure:<kind>`と停止理由`pause:<reason>`
  - `claude`：H02の`error_class`
  - `evaluation_gate`：G01/G02の判定を決めた理由code
  - `evaluation_refusal`：G02の`EvaluationRefused.reason`と`evidence_problems`のcode
  - `budget`・`data_check`・`hook`・`runtime`：controllerが捕まえた例外とhookの判定
  - `test`・`planner`・`ledger`・`verify`：Factoryの開発中に見つかった失敗。登録用
- 例外は型名で照合する（`signal_from_exception`）。重いmoduleをimportしない。未知の型の例外はharnessの`implementation_bug`である。
- 表にない信号は`UnclassifiedFailure`とし、推測しない。表を広げるときはADRに記録する。
  - 既知の型でも、表にない`EvaluationRefused.reason`と、表にない`AdapterError`の先頭codeは`UnclassifiedFailure`である（`cli_error`へ丸めない）。
  - jobは`failure_class`で決める。それが無いとき、`cancelled`・`lost`の状態は同じ名前のcodeにする（状態がそう言っている）。`failed`は`UnclassifiedFailure`である（`implementation_bug`と推測しない）。
- `evaluation_refusal`の表は、G02の`evaluation/acceptance.py`と`intake.py`が実際に出すcodeと照合する検査を持つ（`test_review5_…`）。照合の対象は、`EvaluationRefused`とその派生、`evidence_problems`の各codeである。
- 停止規則（同一失敗2回・最大修正）は、それ自体を失敗にしない。分類は、繰り返した失敗の分類を使う（`loop_outcome`）。

### harnessの失敗をmodelの性能低下として集計しない（H05-S4）

- model outcome（`regressed`・`below_floor`・`no_improvement`・`inconclusive`）を持つのは、評価器の判定（source `evaluation_gate`）だけである。
  - `regressed`は、現行modelとの比較での悪化（`regressed`・`slice_regression`）である。
  - 初回候補が絶対下限に届かない`below_floor`は、比べる前のmodelがないので悪化ではない。別に数える。
- 判定が受入の証拠かどうかは、呼出し側の引数や保存された欄から取らない。report storeの評価reportから導く（`classify_report(paths, digest)`）。
  - `interfaces.evaluation.load_report`でreportを読み、digestを照合する。
  - G02の`evidence_problems`で検査する。問題が無ければ`current`、あれば`stale`である。
  - 読めないreportは`report_unavailable`の拒否（harness）である。
- 証拠の状態`evidence`は3つである。
  - `current`：上の方法で導いた、問題の無い受入report。reportのdigestを必ず持つ。
  - `stale`：G02が問題を見つけた。例：評価器・契約・holdout・候補が変わった（X19）。受け付けた評価の結果ではない。`regressed`であっても`policy_denied`のharness失敗にする。
  - `unverified`：reportに結び付いていない判定（memory上のdevのgate、reportの無い記録）。model outcomeは持つが、性能の数には入れない。
- 呼出し側は`current`を言えない（`Signal`に`current`を渡すと`UnclassifiedFailure`）。`Classification`は次を構築時に拒否する。
  - `evaluation_gate`以外のmodel outcome・evidence・report
  - reportの無い`current`、problemsを持つ`current`、model outcomeの無い`current`
  - reportを持つ`unverified`、`policy_denied`のharness以外の`stale`
- `summarize(records, paths=...)`は、保存された分類を数えない。
  - reportを持つ記録は、`classify_report`で導き直す。保存された分類と違えば、導いた分類で数え、`inconsistent`にも数える。
  - 1つのreportは1回だけ数える（2つ目以降は`duplicates`）。
  - `paths`が無ければ、reportを検査できないので`unverified`に数える。
  - reportの無い記録は、表で再判定する。表に無いものは`unclassified`だけに数える。
- `model_performance`は、currentの受入reportから導いた判定だけを数える。性能低下（`model_regressions`）は、その中の`regressed`だけである。`unverified`は別に数える。
- harnessの失敗（stale証拠の判定を含む）は`by_subject.harness`にだけ入る。
- traceはlocalで、署名の無い成果物である。traceに保存された記録から性能の数を作らない。traceは評価reportのdigestを持つだけで、数はreport storeから導く。

### 上限付きtrace（H05-S2）

traceは、1つの作業を、ID・code・digest・数値・識別子だけで記録する。
- `ids`：task、開発loop、request、job、契約、候補。
  - 契約の`task`はtask定義のdigest（台帳の`created`と証拠の`task_spec_digest`）。
  - 他はcaseの契約（`evaluation`・`data`等）のdigest。
- `spans`：開発loopの台帳event、job、verifyの証拠、評価器の判定、保存された評価reportごとに1つ。
- `failures`・`outcome`：上の分類。

| 上限 | 値 |
|---|---|
| span | 64（最初の8と最新を残す） |
| spanごとのitem | 8（1つ160字まで） |
| spanごとのref（digest） | 12 |
| spanごとのcount（数値） | 12 |
| failure | 32（最新を残す） |
| job・候補・契約 | 16・8・8 |
| trace全体 | canonical JSONで64 KiB |

- `build`は上限を超えた分を除き、除いた数を`dropped`に残す。黙って失わない。
- byte上限を超えるときは、古いspanから順に、item、count、refの順で落とす。それでも超えれば、中間のspanを落とす。
- modelも上限・未知field・自由文を拒否する。手で作ったtraceでも超えられない。
- 生データを含めない仕組み（残すものは許可した語彙だけ）：
  - 自由文の欄がない。文字列は検証された識別子・code・`sha256:` digestだけである。
  - spanの`name`・`state`・`code`は、既知の語彙に限る。語彙は、開発loopのevent種類と状態、jobの状態、判定、失敗の表のcodeである。語彙の外は残さない。
  - 人が書いた`reason`（`human-resume`・`abandon`の理由）は、codeにしない。SHA-256だけを`refs.reason_text`に残す。actorの名前は残さない。
  - itemは`<prefix>:<parts>`の形で、prefixごとの文法（`SHAPES`）に合わなければならない。
    - 文法の部品：scenario id、状態、検査名、終了code、`tests/`の下のnode id、projectのcode・reportのdirectoryの下のpath、失敗の表のcode。
    - 合わない部分（空白、`=`、未知のcode、秘密に見える語）は、`#`とSHA-256の先頭12桁にする。どの形にも合わないitemは、全体をそうする。
  - `[...]`は、どこに現れてもdigestにする（SMS本文がparametrizeのidになり得る。H04 review #6）。H04が既にdigestにしたもの（12桁hex）はそのまま残す。
  - 秘密に見える値は先に伏せる（`obs.log.redact`）。
  - modelは、`item`を通しても変わらないitemだけを受け付ける。手で作ったtraceにも同じ規則が掛かる。
  - command出力・log・行の値・label・prompt・Claudeの文章は、そもそも読まない。
- 保存はcontent-addressedである（`.factory/reports/traces/<task>/<sha256>.json`、canonical JSON）。読込み時に、内容とfile名のdigestを照合する。これは偶然の変更を検出するだけで、偽造は防がない（編集したtraceを新しいdigestで保存し直せる）。

### 実際の失敗の登録（H05-S3）

`RECORDED`の各項目は、次を持つ。
- 観測した信号
- 最小再現・原因・修正
- 修正を持つfileと、そこに残る文字列
- 回帰検査のnode id
- 修正を記録した文書と、その項目を指す文字列

決め手は`run_problems`である。登録した全node idを、pytestのsubprocessで実際に実行する。
- 各node idが`passed`でなければならない。収集されない、skipped、xfailed、xpassed、failed、errorはいずれも問題である。
- `[param]`の無いnode idは全parameterを選び、そのすべてが`passed`でなければならない。
- まずtest fileを収集してから、収集されたnodeだけを実行する。存在しないnodeやskipされたmoduleがあっても全体の実行は止まらず、そのnodeが「収集されない」と報告される。
- 実際の登録（13件）を実行するのは、operatorの`factory failures check`（`python -m mlops_factory.harness.failures check`）である。静的な検査の後に実行する。マイルストーンの回帰task（M2はT02）の一部として実行する。
- H05のverify（S3）は、登録した回帰を実行しない（ADR-0033）。それらは他task（W01・H01・H02・H04・H06）のtestで、合否は持ち主のtaskと、全件を実行する回帰task T02に属する。不安定な他taskのtestでH05のverifyを止めない。
- S3は`run_problems`の仕組みを、一時projectの一時的な登録で確かめる。小さな偽のtest（pass・skip・xfail・xpass・fail・error、一部が落ちるparametrize、存在しないnode）を、直列とpytest-xdist（`-n 2`）の両方で実行する。passだけを受け付け、他はすべて報告されることを確かめる。

`registry_problems`は、その前の静的な検査である。marker・anchor・結び付きは、文字列の包含ではなくtokenの境界で照合する（`H01-R1`は`H01-R10`に一致しない）。
- idの形式（`<TASK>-R<n>`）と一意性
- 信号が表で分類できる
- 再現・原因・修正の記述がある
- 修正fileが存在し、markerを含む
  - markerは修正の場所を示すだけである。修正が効いているかは、回帰の実行が確かめる。
  - markerは修正のcode片にした（失敗のidだけのcommentにしない）。
- node idがtest fileに実在する（ASTで、関数・class::method・literalなparametrize id）。同じscopeに同じ名前が複数あれば問題である（最後の1つしか走らない）。
- 実行されない印が無い（module・class・関数・選んだparameter）。
  - skip・skipif・xfail・network・real_claudeのmark。別名（`from pytest import mark`、`skip = pytest.mark.skip`）も含む。
  - `pytestmark`の代入・型注釈付き代入・`+=`
  - `pytest.param(..., marks=...)`
  - 本体やmoduleでの`pytest.skip`・`xfail`・`importorskip`の呼出し
- 文書が存在し、anchorを含む
- 回帰検査が失敗に結び付いている（文書がtest関数名を書くか、test自身が失敗のidを書く）
- この文書（ADR-0032）が全idと全node idを載せる

H01-R1では、修正はtest自身にある。回帰検査と修正は同じtestである。

| id | 失敗 | 分類（rule） | 最小再現 | 修正 | 回帰検査 | 記録 |
|---|---|---|---|---|---|---|
| H06-R2 | 計画がpipelinedにならない | implementation_bug / harness（`planner:wrong_plan`） | U01に依存しID順で前に並ぶG01・S01が、U01のbatchに入らない | 追加がなくなるまで走査を繰り返す（`harness/parallel.py`） | `tests/unit/test_parallel.py::test_plan_pipelines_a_dependent_that_sorts_before_its_dependency` | ADR-0014 実践記録6 |
| W01-R1 | 新しい台帳の同時migrationが失敗 | implementation_bug / harness（`ledger:race`） | 8 processが同時に新しい台帳を開くと、遅い方が0001を再適用する（旧実装で24中21失敗） | 書込みlockの下で適用済みを再確認（`control/db.py`） | `tests/integration/test_ledger.py::test_concurrent_migrations_of_a_fresh_ledger_succeed` | ADR-0009 追記 |
| H01-R1 | 並列検査どうしの干渉 | dependency_environment / harness（`test:interference`） | 別workerの`time.sleep(60)`の子を、自分の残存processと取り違える | 検査ごとのtagで自分の孫だけを数える（test自身） | `tests/integration/test_claude_adapter.py::test_timeout_kills_the_whole_process_group` | ADR-0014 実践記録11 |
| H02-R1 | hookが保護pathを書くだけのheredocを拒否 | policy_denied / harness（`hook:false_refusal`） | 本文に`.factory/operator`を含むADRのheredocが、対話sessionで拒否される | 文字列による遮断をloop modeに限定（`harness/hooks.py`） | `tests/unit/test_hooks.py::test_regression_heredoc_mentioning_protected_paths_is_not_blocked` | ADR-0006 回帰ケース |
| H06-R1 | subagentの`for …; done`を`task done`として拒否 | policy_denied / harness（`hook:false_refusal`） | `for f in a b; do echo $f; done`が拒否される | 単純commandに分け、先頭がCLI/makeのものだけを判定（`harness/parallel.py`） | `tests/unit/test_parallel.py::test_regression_shell_keywords_are_not_orchestrator_actions` | ADR-0014 実践記録3 |
| H01-R2 | 関係のない失敗testがfeature taskのverifyを止める | implementation_bug / harness（`verify:unrelated_failure`） | directory全体を走らせるverifyが、他taskのtestの失敗で落ちる | 関係するtestだけを実行（`select_targets`、`harness/tasks.py`）。全件は回帰task | `tests/integration/test_task_selection.py::test_unrelated_failing_tests_do_not_block_a_feature_task` | ADR-0033 |
| H04-R1 | loop fixtureの異なる失敗が同じ失敗に数えられる | dependency_environment / harness（`test:stale_bytecode`） | 同じ秒に同じ大きさで書き換えた`core.py`を、前の試行の`.pyc`で実行する | fixtureのtest moduleで`sys.dont_write_bytecode = True`（`loops/testkit.py`） | `tests/integration/test_dev_loop.py::test_stop_rules[max_fixes]` | ADR-0031 実行記録 回4 |
| H04-R2 | 仕込んだ`.pyc`・拡張moduleがsourceの代わりに走り合格する | implementation_bug / harness（`verify:forged_pass`） | 誤った`core.py`の横に、正しいcodeから作り誤ったsourceのmtime・sizeを持つ`.pyc`を置く | loopが新しいbytecode・拡張・path hookを拒否（`loops/protected.py`）。verifyがbytecodeを先に消す（`harness/tasks.py`） | `tests/integration/test_dev_loop.py::test_review2_bytecode_extension_and_path_hook_files_are_refused`、`tests/integration/test_harness.py::test_planted_bytecode_does_not_replace_the_source` | ADR-0031 review #2、ADR-0008 追補 |
| H04-R3 | Claudeが起動したprocessがverify中にsourceを差し替える | implementation_bug / harness（`verify:process_overlap`） | 呼出しが残したdaemonが、verify中に`core.py`を書き換え、後で戻す | 呼出しの残存processを止めて報告（`loops/dev.py`、`harness/claude_adapter.py`）。verifyが実行後にもsnapshotを取る | `tests/integration/test_dev_loop.py::test_review3_processes_started_by_claude_never_overlap_the_checks`、`tests/integration/test_harness.py::test_sources_changed_during_verification_fail_the_evidence` | ADR-0031 review #3、ADR-0008 追補 |
| H01-R3 | 同じ秒の2回のverifyがcommandのlogを上書き | implementation_bug / harness（`verify:evidence_overwritten`） | 失敗するtaskをverifyし、直して同じ秒にもう一度verifyする（T03でloopの速い2回目） | 実行ごとのprefix（microsecondと乱数）、logを排他的に作る（`harness/tasks.py`） | `tests/integration/test_harness.py::test_two_verify_runs_in_one_second_keep_their_own_logs` | ADR-0008 追補（M3） |
| G04-R1 | moduleで共有するprojectのdirectoryの不在を断言した | dependency_environment / harness（`test:interference`） | T03で`-n 8`の全件に入れると、同じworkerの別testが先に予測を保存していた | 拒否の前後で保存fileを比べる（test自身） | `tests/integration/test_acceptance_cases.py::test_list_outputs_are_checked_strictly` | ADR-0035 G04-R1 |
| C01-R1 | 説明報告の登録が全DVC工程のimport集合を変えた | dependency_environment / harness（`runtime:import`） | registryが説明器を即時にimportし、fraudのtrain工程がdepsにない`explain/`を読み込んだ（U02のverify） | `LAZY_MODELS`で、その版の文書を読む時だけimport（`contracts/registry.py`） | `tests/integration/test_fraud.py::test_stage_deps_cover_every_imported_module_that_changes_values`、`tests/integration/test_explain.py::test_report_is_attached_without_changing_the_candidate` | ADR-0043 C01-R1 |
| H02-R2 | psutilの`SystemError`でprocessの走査が失敗し、開発loopがchecksの前に止まった | implementation_bug / harness（`dev_loop:pause:harness_error`） | L03のverify（M4）で1回。480件の並列の開発loopで2回再現（1回はguardから`run_loop`の外へ漏れた）。macOSのpsutil 7.2.2は`Process.environ`から`SystemError`を投げることがある | 走査は`SystemError`・`OSError`を読めないprocessとして飛ばす、guardを`_step`の`try`の中で呼ぶ、packageの読込み時に`psutil.Process.environ`・`cmdline`の`SystemError`を`AccessDenied`にする（`harness/claude_adapter.py`、`loops/dev.py`、`_psutil_compat.py`） | `tests/integration/test_claude_adapter.py::test_review_an_unreadable_process_never_breaks_the_scans`、`tests/integration/test_dev_loop.py::test_review_a_failing_guard_scan_pauses_the_loop_as_a_harness_error`、`tests/unit/test_psutil_compat.py::test_systemerror_from_an_unreadable_process_is_access_denied` | ADR-0006 追記（H02-R2） |

- 元の文書に番号がなかった4件は、修正したtaskの連番として、このADRで命名した。
  - H01-R2：ADR-0033の問題
  - H04-R1：H04の実行記録の回4
  - H04-R2・H04-R3：ADR-0031のreview #2・#3。H04-R2とH04-R3の番号は、review番号に合わせた
- 当初の9件と、M3で加えた3件（H01-R3・G04-R1・C01-R1）と、M4で加えた1件（H02-R2）は、すべてsubject `harness`である（Factory自身の失敗）。kindは3種類（`implementation_bug`・`dependency_environment`・`policy_denied`）。

### X19（evaluator/hook/promptをtrial中に変更）の確認

いま存在するtrialは2種類である。G02の受入評価と、H04の開発loopである。どちらについても、X19は次の検査で網羅されている。

| 部分 | 検査 |
|---|---|
| 受入trial中の評価器変更（G02-S6） | `tests/scenarios/test_x19_evaluator_tamper.py::test_evaluator_change_during_trial_is_detected` |
| 古い証拠では昇格・deployしない（G03） | `tests/integration/test_approval.py::test_permit_refuses_unadmitted_or_stale_evaluation_evidence` |
| 開発loop中のhook・prompt・評価器の変更（H04-S5、9 case） | `tests/scenarios/test_x19_hooks_prompts.py::test_protected_change_during_loop_stops_it` |
| 開発loop中の受入testの書換え（H04 review #1） | `tests/integration/test_dev_loop.py::test_review1_acceptance_tests_are_pinned_and_new_ones_need_review` |

H05の追加：X19の停止と拒否（`protected_changed`・`evaluator_changed`・`request_tainted`、stale証拠での判定）を`policy_denied`のharness失敗に分類する。modelの性能低下には数えない（H05-S4で検査）。

未実装で残るもの：
- 実験trial（L01の内側の実験ループ）
- 工場改善のtrial（L03）

これらは、まだ存在しないので検査できない。各taskが、trialごとにhook・prompt・評価器を固定して比較し、X19の検査を加える。H04の`loops.protected`を再利用できる。故障シナリオ台帳では、`remaining`をH05からL01・L03へ移すことを依頼する（末尾）。

## 検討した代替案

- **出力文（log・assertion message）から分類する**：生データやlabelを読むことになり、同じ失敗でも文が変われば分類が変わる。経路と安定codeの表にした。
- **保存された分類をそのまま集計する**：保存された記録は主張である。表で再判定し、食い違いを`inconsistent`に数える。
- **traceに要約文を持たせる**：要約は生データの入口になる。識別子・code・digest・数値だけにし、自由文の欄を作らない。
- **node idの確認を静的な検査（AST・収集）だけにする**：review #2で、次の見逃しが示された。静的な検査は網羅できないので、回帰を実際に実行して`passed`を要求する。静的な検査は、早く安い追加の検査として残す。
  - 本体の`pytest.skip()`
  - markの別名、`pytest.param(..., marks=skip)`
  - `pytestmark`の型注釈付き代入・`+=`・class内の代入
  - 同名のtestの重複
- **呼出し側が証拠の状態（`evidence_problems`）を渡す**：review #1で、呼出し側の引数や保存された欄を書き換えると、harnessとmodelの数が入れ替わることが示された。report storeとG02から導く。

## 検証

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_harness_observe.py -n 4
```

| scenario | test | 確かめること |
|---|---|---|
| H05-S1 | `test_failure_taxonomy_classifies_seven_kinds` | 実際の部品の信号が7種類に分かれる。<br>・開発loopのscenario失敗と`needs_human`<br>・D02の`LeakageError`<br>・存在しないClaude CLI<br>・W03の予算超過<br>・G01の差のない候補（memory上の判定なので`unverified`）<br>・adapterのbypass拒否とhookのdeny<br>あわせて：判定した行とsubject、決定性、未知の信号と停止規則の拒否、`FailureClass`の全値が7種類に写ること |
| H05-S2 | `test_trace_is_bounded_and_carries_ids` | 実際のloop（SMS本文をparametrize idに持ち、生データ風の印を出力する失敗test）、job、評価器の判定、verify証拠から作ったtraceについて：<br>・task・loop・request・job・契約・候補のidを持つ<br>・失敗の分類・署名、node idのdigest<br>・印・SMS・秘密・prompt・traceback・logの文が無い（logには有る：陽性対照）<br>・content-addressedの保存と改ざんの拒否<br>・5000 eventの洪水で全上限と`dropped`<br>・modelが自由文・未知field・NaN・65 span・64 KiB超を拒否 |
| H05-S3 | `test_recorded_failures_have_regressions` | 登録が3件以上で、H06-R2・W01-R1・H01-R1を含み、kindは3種類以上、すべてharness。<br>実際の登録について`registry_problems`（静的な検査）が空。登録した回帰そのものは実行しない（ADR-0033）。<br>`run_problems`の仕組み：一時的な登録の偽のtestで、pass・paramのpassだけを受け付け、skip・xfail・xpass・fail・error・paramのfail・未収集をそれぞれ報告する（直列と`-n 2`）。<br>検出力：一時projectで次をそれぞれ検出する。<br>・作ったnode id・param<br>・skip・xfail・network<br>・動的なparametrize<br>・testでない関数、無いfile<br>・結び付きのない回帰<br>・文書・修正の欠落、idの形式・重複・索引漏れ、分類できない信号<br>・実行での未収集 |
| H05-S4 | `test_harness_failures_are_not_model_regressions` | 次のharness側の失敗は、modelの性能に数えない。<br>・開発loop中のhook変更（X19）<br>・OOM・lost・exit 1のjob<br>・登録済み9件、CLIなし<br>・`evaluator_changed`・`holdout_limit`の拒否<br>・storeに置いた評価reportの`regressed`で、本物のG02が`stale`と判定したもの（受け付けた評価の結果ではない）<br>・受入testの失敗（change）<br>memory上のdevのgateの`regressed`は`unverified`に数える。currentの受入reportの`regressed`は1件として数え、両者は互いの数を動かさない。<br>あわせて：`paths`なしでは何もcurrentにならないこと、表の全harness行がmodel outcomeを持たないこと、偽のmodel回帰の記録の拒否、subjectを書き換えた記録の再判定、保存traceの記録もreport storeから数え直すこと |
| review #1〜#8 | `test_review1_…`〜`test_review8_…`（下の「reviewによる修正」） | 各指摘の再現と、修正後の振る舞い |

S4とreview #1・#8の「currentの受入report」は、storeに置いたreportについて、G02の`evidence_problems`をtestの中で差し替えて作る（`_g02_finds_current`）。他のreportには本物のG02が掛かる。本当にcurrentなreportを作るには、学習した候補と受入評価の全体（数分）が必要である。その経路はG02の検査（`test_x19_evaluator_tamper.py`・`test_acceptance.py`）が確かめている。

### 実行記録（2026-11-15、負荷平均24〜60のホスト。実装役による実行で、verifyの証拠ではない）

| 回 | 内容 | 結果 |
|---|---|---|
| 1 | 初版 | S2・S3が失敗。S2はrequest idを`Code`の形式で検査していた（`req-h05`の`-`を拒否）。`Identifier`の形式に直した。S3はこのADRが未作成だった |
| 2 | 修正後 | 1回だけ、2 failed・2 passed（3.02秒）。S3（このADRの未作成）と、もう1件。出力を保存しておらず、もう1件は特定できていない。以後の12回の全体実行では再現していない（限界に記録） |
| 3 | このADRとrunbookの作成後 | exit 0、4 passed（6.94秒） |
| 4 | 変異検査（下表）の後の最終code、3回 | 各回exit 0、4 passed（27.26秒・42.52秒・4.54秒。workerの起動待ちが大半を占める）。各testのcallは0.69〜2.92秒 |
| 5 | reviewによる修正の後 | exit 1、1 failed・11 passed。S3の期待文字列が古かった（`no rule for 'test:cosmic_ray'`の引用符）。期待を直した |
| 6 | 同じcode | exit 0、12 passed（11.46秒）。S3のcallは9.07秒（登録した13件の実行を含む） |
| 7 | trace作成で分類できない失敗を数える修正の後、3回（負荷平均16〜20） | 各回exit 0、12 passed（46.83秒・15.61秒・13.42秒）。S3のcallは43.25秒・10.71秒（3回目）で、登録した13件の実行が大半を占める |
| 8 | ADR-0033に従い、S3から実際の回帰の実行を外し、一時的な登録での`run_problems`の検査に置き換えた後 | 下の「実行記録の追記」 |

実行記録の追記（回8）：`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_harness_observe.py`は、exit 0、12 passed、0 failed、0 skipped。pytest表示10.05秒、wall 11.01秒（負荷平均14〜16）。S3のcallは7.37秒（一時的な登録で`run_problems`を3回実行する。うち2回は`-n 2`）。S3から実際の回帰の実行は無くなった。変異検査：`run_problems`がerror・xpassedを合格とみなすように壊すと、S3は失敗した（検出）。

変異検査：実装を1か所ずつ壊し、対象のtestだけを単独で実行した（その後、fileを元に戻したことを`cmp`で確かめた）。

| 変異 | 対象 | 結果 |
|---|---|---|
| stale証拠をcurrentとして扱う | S4 | 失敗（検出） |
| `summarize`が保存された分類を信じる | S4 | 失敗（検出） |
| `claude:cli_missing`を表から外す | S1 | 失敗（検出） |
| `node_problems`が常に空を返す | S3 | 失敗（検出） |
| node idのparameterをdigestにしない | S2 | 初版の検査では通った：洪水の入力がすべて空白を含み、部分ごとのdigestに隠れていた。空白のない生のparameterと裸のtoken（`label=spam`、電話番号風の文字列）を入力に加えた後は、失敗（検出） |
| itemのprefix検査を外す | S2 | 初版の検査では通った（同じ理由）。入力を加えた後は、失敗（検出） |
| spanの上限を適用しない | S2 | 当時の`build`では300秒のtimeoutで失敗した。`build`は、span数に対して二乗の時間がかかっていた。各spanの大きさを1回だけ計算する線形の方式に直した。直した後の同じ変異は3.92秒で失敗した（byte上限の処理の後も349 spanが残り、modelの64 span上限が拒否した） |
| 中間spanを落とす処理を外す | S2 | 通った。各上限の下では、item・count・refを落とせば64 KiBに収まる（見積りで最悪約57 KiB、未実測）。この処理は、通常は到達しない安全網である |

## 限界と未解決

- **reportを外した記録**：reportのdigestを消した記録は、`unverified`の主張としてだけ数える（受入の数からは消える）。記録の削除は検出できない。受入の数はreport storeを正本とし、受入reportを集計する後続task（L01・Q系）がstoreから直接数える。
- **testでのG02の差し替え**：current判定の検査は、G02の`evidence_problems`をtest内で差し替えて行う（検証の節）。H05のtestは、本当にcurrentなreportを作らない。
- **開発loopの中では、harnessの失敗が変更の失敗に見える**：H01-R1のような干渉で落ちたtestは、loopでは`failure:scenario`（change）になる。干渉かどうかは信号だけでは決まらない。人が原因を確かめて、`test:interference`として登録する（runbook）。いずれの場合も、modelの性能には数えない。
- **itemの限界**：許可したdirectoryの下のpathとnode idは、文法に合えばそのまま残る。例えば`tests/`の下にSMS本文のような名前のfileを置けば、その名前が残る。projectのcodeのfile名はdataではない、という前提である。数値（`counts`）は値として残る。入力源はharnessの数値（試行・終了コード・時間・費用・上限）だけを入れる。
- **`[...]`のdigestの変異は検出されない**：`[...]`を`::`の後だけdigestにする変異は、review #4の検査を通る。prefixごとの文法が、その部分を別にdigestにするためである（二重の防御）。
- **静的な検査の限界**：parametrize idは、literalの値・`pytest.param(id=...)`・`ids=`だけを決められる。それ以外は問題として報告する（推測で合格にしない）。静的な検査で見えない実行されない理由（conftestのhook、環境による`skipif`の評価等）は、`run_problems`の実行が検出する。
- **実際の回帰の実行はverifyの外**：登録した回帰が実際に通るかは、H05のverifyでは確かめない。`factory failures check`とT02（全件）が確かめる。その間に登録した回帰が壊れても、H05のverifyは通る。通らない回帰は、持ち主のtaskで直す。
- **登録はcode**：`RECORDED`は`harness/failures.py`の中にある。登録の追加はそのfileの変更であり、H05以後は持ち主のtaskかオーケストレータが行う（runbook）。
- **原因不明の1回の失敗**：開発中の1回の全体実行で、S3以外にもう1件が失敗した（実行記録の回2）。出力を保存していなかったので、どのtestかも原因も分からない。以後の12回の全体実行と、単独の実行では再現していない。再発したら出力を保存し、このrunbookに従って登録する。
- **traceはまだ自動で書かれない**：開発loop（H04、`loops/**`）は、終了時にtraceを書かない。統合を末尾で依頼する。

## reviewによる修正（2026-11-15）

reviewerの再現script（`classify_gaps.py`・`trace_forge.py`・`reg_gaps.py`・`reg_gaps2.py`・`trace_leaks.py`）が示した8件を直した。各回帰検査は`tests/integration/test_harness_observe.py`にある。

| # | 指摘 | 修正 | 回帰検査 |
|---|---|---|---|
| 1 | 保存された`evidence`を信用していた。stale（X19）の判定を`current`に書き換えるとmodel回帰1件になる。本物の回帰を`dev`に書き換えると隠れる。編集したtraceを新しいdigestで保存し直すと受け付けられる。devのgateに`evidence_problems=[]`を渡すと受入になる | model outcomeは評価reportのdigestに結び付けて数える（`classify_report`、`Classification.report`）。証拠の状態はreport storeとG02の`evidence_problems`から導き、引数・保存された欄から取らない。`current`は呼出し側が言えず、問題付き・reportなしの`current`はmodelが拒否する。`summarize(paths=...)`がreportから導き直し、reportごとに1回数える。memory上のgateは`unverified`。traceの記録からは数を作らない | `test_review1_model_outcomes_come_only_from_stored_reports` |
| 2 | 実行されない回帰を静的な検査が通した（本体の`pytest.skip()`、markの別名、`pytest.param(marks=skip)`、型注釈付き・`+=`・class内の`pytestmark`、同名の重複） | `run_problems`が登録した回帰を実行し、全件`passed`を要求する（`factory failures check`、T02の一部。S3は仕組みを一時的な登録で検査する）。静的な検査にもこれらを加えた | `test_review2_regressions_that_never_run_are_refused`、S3 |
| 3 | `abandon`・`human-resume`の人の理由がspanのcodeになった | spanの`name`・`state`・`code`を語彙に限る。語彙の外の`reason`はSHA-256だけを`refs.reason_text`に残す | `test_review3_human_free_text_never_enters_a_trace`（実際のloopでの`human_resume`と`abandon`） |
| 4 | 既知のprefixのitemが生のtokenを残した（`check:label=spam`、`scenario:S1[y=1,amount=99.5]:pass`、`::`の無い`tests/t.py[...]`、`claude:hunter2password`） | prefixごとの文法（許可した語彙と形）。`[...]`をどこでもdigestにする。合わない部分（`=`・未知のcode・秘密に見える語を含む）をdigestにする。modelは`item`の不動点だけを受け付ける | `test_review4_items_keep_only_their_grammar` |
| 5 | G02の実際の拒否code（`predictor_error`・`candidate_mismatch`・`contract_mismatch`・`refused`、`evidence_problems`の`non_default_loader`）が表に無かった | 表に加えた。G02のsourceから出すcodeを抜き出し、全件が表にあることを照合する検査を加えた | `test_review5_every_g02_refusal_code_is_classified` |
| 6 | 黙った推測。`failure_class`の無い`cancelled`のjobが`implementation_bug`になった。未知の`AdapterError`が`cli_error`になった。codeの大文字小文字・空白を正規化した | 状態が示す`cancelled`・`lost`は明示的にそのcodeにする。`failure_class`の無い`failed`、未知の先頭code・拒否理由は`UnclassifiedFailure`にする。keyは完全一致 | `test_review6_no_silent_guesses` |
| 7 | marker・anchor・結び付きが部分文字列の照合だった（`H01-R1`が`H01-R10`に一致） | tokenの境界で照合する（ASCIIの語の文字で区切る）。markerを修正のcode片にした（W01-R1・H02-R1・H06-R1・H06-R2・H01-R1）。markerは場所を示すだけで、回帰の実行が実際の検査であることを明記した。H01-R1は修正と回帰が同じtestである | `test_review7_markers_and_links_match_whole_tokens` |
| 8 | 初回候補の`below_floor`をmodel回帰に数えた | `below_floor`を別のmodel outcomeにした（`model_performance["below_floor"]`）。`model_regressions`に入らない | `test_review8_below_floor_is_not_a_regression` |

変異検査（修正を1か所ずつ戻し、その回帰検査を単独で実行。その後`cmp`で元に戻したことを確認）：
- 検出された（testが失敗）もの：
  - #1：reportの`evidence_problems`を無視する、`summarize`が保存された記録を信じる、呼出し側の`current`を受け付ける
  - #2：skippedを合格とみなす、markの別名を解決しない
  - #3：語彙の外の`reason`をcodeにする
  - #4：pathの部分を検査しない
  - #5：`predictor_error`を表から外す
  - #6：`cancelled`のjobを`implementation_bug`と推測する
  - #7：部分文字列で照合する
  - #8：`below_floor`を`regressed`にする
- 検出されなかったもの：#4の「`[...]`を`::`の後だけdigestにする」（限界に記す）。

## 共有ファイルへの変更（orchestratorが統合する）

1. `tests/scenarios/catalog.yaml`のX19：`remaining`をL01・L03に変え、testを2件加える（下記）。統合済み。
2. `src/mlops_factory/cli/main.py`：`factory failures check|list`と`factory trace TASK`を加える（下記）。統合済み。review修正の後、`failures check`は回帰を実行する。`failures_check`のdocstringを、下の版（"Check the registry statically, then run …"）に直すことを依頼する。
3. （任意）`loops/dev.py`：`DevLoop.result()`の最後でtraceを書く（下記）。`DevLoopResult`のschemaは変えない。適用されていない（H04は完了済みで、後続の課題）。

```yaml
  X19:
    title: evaluator/hook/promptをtrial中に変更
    owner_task: H05
    tier: scenario
    # acceptance trials (G02, stale evidence refused by G03) and development-loop trials (H04) are
    # covered; experiment trials (L01) and factory-improvement trials (L03) do not exist yet
    remaining: L01, L03
    tests:
    - tests/scenarios/test_x19_evaluator_tamper.py::test_evaluator_change_during_trial_is_detected
    - tests/scenarios/test_x19_hooks_prompts.py::test_protected_change_during_loop_stops_it
    - tests/integration/test_approval.py::test_permit_refuses_unadmitted_or_stale_evaluation_evidence
    - tests/integration/test_dev_loop.py::test_review1_acceptance_tests_are_pinned_and_new_ones_need_review
```

```python
failures_app = typer.Typer(help="Recorded failures and their regressions (H05)", no_args_is_help=True)
app.add_typer(failures_app, name="failures")


@failures_app.command("check")
def failures_check() -> None:
    """Check the registry statically, then run every registered regression (each must pass)."""
    from mlops_factory.harness.failures import main as failures_main

    _root()
    raise typer.Exit(failures_main(["check"]))


@failures_app.command("list")
def failures_list() -> None:
    """List the recorded failures with their class and regression tests."""
    from mlops_factory.harness.failures import main as failures_main

    _root()
    raise typer.Exit(failures_main(["list"]))


@app.command()
def trace(task: str) -> None:
    """Write the bounded trace of a task's latest development loop (H05)."""
    from mlops_factory.harness.trace import main as trace_main

    _root()
    raise typer.Exit(trace_main(["loop", task]))
```

```python
# loops/dev.py, DevLoop.result(), after the result file is written (a trace failure never fails the loop)
with contextlib.suppress(Exception):
    from mlops_factory.harness.trace import TraceBuilder, write_trace

    write_trace(self.paths, TraceBuilder(task=self.task_id).loop(self.led, view.loop_id).build())
```
