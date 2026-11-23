# ADR-0033: タスク単位の検証と全件回帰の分離

- 状態：採用（2026-11-15、利用者の指示「テストはタスクに関係のあるテストケースのみを実行し、全件テストは個別のタスクとして適切なタイミングで実行する。全件テストの関係ないテストでタスクが進まないのを回避する」）
- 実装：
  - `src/mlops_factory/contracts/tasks.py`（`kind`、`REPO_WIDE_FACTORY_COMMANDS`）
  - `src/mlops_factory/harness/tasks.py`（`select_targets`、`own_test_patterns`、回帰taskへの依存の拒否）
  - `src/mlops_factory/harness/evidence.py`（`Selection`、directory単位のcheck）
  - `src/mlops_factory/harness/parallel.py`（回帰taskをbatchに入れない、`regression_status`、claimの拒否）
  - CLIの`task plan`
- 検査：`tests/integration/test_task_selection.py`（H01-S7）
- 関連：ADR-0008（証拠の偽装防止）、ADR-0014（並列開発）

## 背景

M2のbatch 3まで、オーケストレータは実装役の作業を統合した後に、オフラインの全件（約610件、高負荷下で約10分）を走らせてから、各taskをverify→doneしていた。全件には、そのtaskと関係のない故障が入る。
- 例：並列検査どうしの干渉H01-R1。
- 例：MLflowの共有serverの待機。
- 例：別taskが作業中のコード。

これらの一つでも失敗すると、関係のないtaskの完了まで止まった。task定義の側にも、関係の薄い検査が混ざっていた。
- M1の5 task（D01・D02・W02・W03・W04）は、レビュー回帰をまとめた`test_m1_review_regressions.py`をfileごと実行する。
- H01はrepository全体の`factory check --fast`を実行する。

そのため、他taskの回帰が壊れると、再検証の時にこれらのtaskも失敗する。

## 決定

### feature taskの検証は関係するテストだけ

`TaskSpec.kind`は`feature`（既定）か`regression`である。feature taskのverifyでは、pytestのcommandごとに対象を次のように絞ってから実行する（`select_targets`）。

| 対象 | 扱い |
|---|---|
| node id（`file::test`） | そのまま実行する |
| taskのtest file（`allowed_paths`のうち`tests/`以下で`**`を含まないpatternに一致する） | file全体を実行する（同じfileの回帰検査も含む） |
| 受入シナリオのfile単位のcheck | file全体を実行する |
| それ以外のfile | 受入シナリオのcheckのうち、そのfile内のnode idへ絞る |
| directory | 受入シナリオのcheckとtaskのtest fileのうち、その下にあるものへ絞る |
| 絞った結果が空 | 外す。対象のないcommandは実行しない（対象なしのpytestは全件を走らせるため） |

- `tests/**`のような広いglobはtest fileを所有したことにしない（M0–M1のtaskの書き方）。これらのtaskは受入シナリオのcheckだけで検証する。
- 何を絞り、何を外したかは、証拠の`selection`（command、要求した対象、実行した対象、絞ったもの、外したもの）に残す。外したテストを合格とは数えない。受入シナリオのcheckに一致するテストが1件も走らなければ、従来どおりそのシナリオは失敗する。
- 関係するテストがひとつもないtaskは、verifyを拒否する。
- 全体に掛かるcommand（`factory check`）は、feature taskのverifyに書けない（契約の検証で拒否する）。
- 既存の`-k`・`--deselect`等の禁止（ADR-0008）はそのまま残る。taskは自分の関係するテストを黙って外せない。
- オーケストレータが他taskのコードを変えたときは、そのtaskを関係するテストで再検証する（`factory task sweep <ID>`）。全件は走らせない。

### 全件は回帰taskとして単独で

`kind: regression`のtask（`T02`以降、マイルストーンごとに1つ）は、オフラインの全件（`tests/`、networkとreal_claudeを除く）と`factory check`を実行する。絞り込みは行わない。受入シナリオは`tests/unit/`のようなdirectory単位のcheck（末尾`/`）で、そのtier全体の合格を要求する。

- **時機**：そのマイルストーンのfeature taskがすべてdoneになってから実行する。実装役の編集が止まった状態で単独に実行する。`factory task plan`は回帰taskをbatchへ入れず、待っている依存か「ready」を別に表示する。回帰taskはclaimできない。
- **進行を止めない**：feature taskは回帰taskに依存できない（`all_tasks`が拒否する）。回帰taskの失敗は、最小再現にして、壊したコードの持ち主のtaskで直す。そのtaskを関係するテストで再検証してから、回帰taskを再実行する。その間も他のfeature taskは進めてよい。マイルストーンの完了は回帰taskのdoneを含む。
- **合格の水増しをしない**：失敗したテストを再実行して通しただけでは合格にしない。不安定なテストは原因を直すか、harnessの失敗として記録する（H05）。

## 影響

- **spec digest**：taskの内容digestは、`kind`がdumpに入るため全taskで変わる。完了済みtaskの証拠は変更しない（遡及しない）。次にverifyしたときに新しいdigestで証拠を作る。
- **H01の定義**：`factory check --fast`はT02へ移した（H01-S7を追加）。
- **test fileの持ち主を明記**：`tests/**`だけを持つM0–M1のtaskと、統合時にオーケストレータが加えたtest file（G01・G02・S01・U01）は、そのままではtest fileを所有しない。そこで、各taskの受入シナリオだけが参照するfileを、そのtaskの`allowed_paths`に明記した（20 task）。
  - `test_hooks.py`はH02とH06の両方が持つ。
  - `test_harness.py`はH01が持つ（H03はnode idで参照する）。
  - 複数taskが参照する`test_m1_review_regressions.py`は共有のまま、各taskは自分のnode idだけを実行する。
  - S02の`verify`からはS01のtest file（`test_serving.py`・`test_serving_anomaly.py`）を外した。servingを変えたらS01を再検証する。
  - R01には、複製projectのserver停止の回帰（`test_tracking_ownership.py`、R01-S8）を加えた。
- **確認**：全taskの選択をdry runで確認し、絞られるのは共有fileと未作成のfile（S05・H05・O03）だけであることを確かめた。
- **見落としの扱い**：関係するテストだけでは、間接に壊れた箇所を見落とし得る。それはマイルストーンの終わりの回帰taskで検出し、持ち主のtaskで直す。見落としを減らすため、統合時に他taskのコードを変えたらそのtaskを再検証する。
- **`task done`のsnapshot**：`task done`がsource snapshot全体の一致を要求する点は変えていない。実装役が編集中の間は、別taskのverify→doneはできない（ADR-0014の手順6）。

## 検証

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_task_selection.py tests/integration/test_harness.py tests/unit/test_parallel.py
```

`test_unrelated_failing_tests_do_not_block_a_feature_task`は、絞り込みを無効にすると失敗することを確かめた（mutation check、2026-11-15）。

## 実績（2026-11-15、T02の初回）

- **初回**：M2のfeature taskがすべてdoneになった後、T02を単独で実行した。757件中3件が失敗した（`tests/integration/test_drift.py`）。
- **原因**：S05-S9（batch jobの`release_id`は記録済みreleaseに限る）は、O02の完了後に入った。O02のbatch window検査は、記録されていないrelease idを使っていた。
- **意味**：taskごとの関係するテストでは見えず、全件の回帰taskで初めて見える、task間の回帰である。この種の回帰をこの設計で拾える実例になった。
- **修正**：持ち主のO02のテストで、release記録を代役にした（predictorの代役と同じ扱い。S05自身の照合は走る）。O02を再検証してからT02を再実行し、757件すべてと`factory check`が通った（pytest 251秒）。その間、他のfeature taskは止めていない。

## 実績（2026-11-16、T03＝M3の全件回帰）

- **1回目**：1件の失敗と`factory check`の失敗。
  - G04の`test_list_outputs_are_checked_strictly`が、共有projectのdirectoryの不在を断言していた。`-n 8`の全件では、同じworkerの別testが先に予測を保存していた（G04-R1）。
  - オーケストレータが統合時に書いたtest fileの、import順と空行（ruff）。
- **2回目**：別の1件が失敗した（H04の`test_loop_runs_a_task_to_done_with_fake_claude`）。
  - 原因はharnessの欠陥だった。同じ秒の2回のverifyが、commandのlogを上書きしていた（H01-R3）。証拠の`log_ref`が、別の実行の出力を指す。
  - 持ち主のH01で直し、回帰検査とmutation checkを加えた。
- いずれも持ち主のtaskで直し、そのtaskを関係するテストで再検証した（G04・H01・H04・H05）。その後T03を再実行し、合格した。
  - offline全件903件（unit・property 362、integration 505、scenario 28、security 8）、pytest 194秒。
  - `factory check`は19秒。
- 実際の失敗3件（H01-R3・G04-R1・C01-R1）を、H05の登録に加えた。`factory failures check`は12件で問題0だった。
- 失敗したtestを再実行して通すことはしていない。どれも原因を特定して直した。

## 追記（2026-11-18、M4のH07）

- T04の前に全件の時間を測った：変更前460.0秒（1,100件）、変更後412.9秒（1,109件、`-n 8`）。複数ケースを順に回す説明のテストをケースごとに分け、xdistのworkerごとにスレッドをコア数の等分に制限した（[ADR-0058](0058-test-runtime.md)）。
- 以後、マイルストーンの回帰taskの前に`--durations`で上位を記録し、伸びた理由を確かめる。
