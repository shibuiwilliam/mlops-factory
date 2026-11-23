# Runbook：新しい失敗を登録済みの回帰検査にする（ADR-0032）

対象：Factoryの開発・検証・運用で起きた失敗。例：testの失敗、loopの停止、jobの失敗、hookの誤判定、reviewの指摘。
目的：失敗を「最小再現 → 修正 → 回帰検査」にして、`src/mlops_factory/harness/failures.py`の`RECORDED`に登録する。
道具：`harness.failures`（分類・登録の検査）、`harness.trace`（上限付きtrace）。

## 0. してはいけないこと

- 失敗したtestを再実行して通っただけで、解決とみなす（ADR-0033）。不安定なtestは原因を直すか、harnessの失敗として登録する。
- 生のSMS本文・行の値・label・秘密・log全文を、登録・ADR・trace・promptに書く。書くのは、node id・path・code・digest・件数だけである。
- harnessの失敗（干渉・環境・Factoryのbug）を、modelの性能低下として報告する（H05-S4）。
- 評価基準・保護された評価器・予算上限を変えて、失敗を消す（CLAUDE.md §2）。

## 1. 事実を集める

1. 失敗を観測した経路（source）と、その経路の安定code（code）を確かめる。

   | 経路 | sourceとcode |
   |---|---|
   | 開発loopの停止 | `dev_loop`と`pause:<reason>`。失敗記録なら`failure:<kind>` |
   | job | `job`と`failure_class` |
   | adapter | `claude`と`error_class` |
   | 評価器 | `evaluation_gate`（判定を決めた理由code）か`evaluation_refusal`（`EvaluationRefused.reason`） |
   | hook | `hook`と`deny`。誤った拒否なら`false_refusal` |
   | 例外 | `signal_from_exception(exc)` |

2. 関係するidを控える：task、loop、job、request、契約digest、候補digest。開発loopなら、traceを書く。
   - `python -m mlops_factory.harness.trace loop <TASK>`：`.factory/reports/traces/<TASK>/<digest>.json`に書き、そのpathを表示する。
   - traceには、識別子・code・digest・件数だけが入る。
3. 分類する：`classify(Signal(source, code))`。
   - `UnclassifiedFailure`になったら推測しない。`RULES`に行を足す。その理由を、失敗の持ち主のADRかADR-0032に書く。
4. harnessの失敗か確かめる。
   - 開発loopのscenario失敗は`change`になる。だが原因がFactory側のこともある。例：H01-R1の並列検査の干渉、H04-R1のbytecode cache。
   - 原因を確かめてから、`test:interference`・`test:stale_bytecode`等で登録する。
   - 性能の数（`summarize(..., paths=...).model_performance`）に入るのは、report storeの評価reportから導いた、G02が問題なしとした判定だけである（`classify_report`）。harnessの失敗はそこに入らない。
   - 判定を記録するときは、reportのdigestから`classify_report(paths, digest)`で作る。`current`を自分で書かない（拒否される）。memory上のgateの判定は`unverified`になる。

## 2. 最小再現

1. 失敗を起こす最小の入力を作る。一時project（`testing.kits.loops.make_project`）、合成配列、fake CLI（`loops.scripted_claude`）を使う。network・実Claude・生データは使わない。
2. それを、失敗したcodeの持ち主のtaskのtest fileにtestとして書く。testのdocstringかcommentに、失敗のid（次節）を書く。
3. 修正前のcodeで、そのtestが失敗することを確かめる（mutation check）。修正を一時的に戻してもよい。何回中何回失敗したかを、事実として記録する（例：W01-R1は旧実装で24中21失敗）。

## 3. 修正と回帰検査

1. 持ち主のtaskの範囲で直す。並列開発中なら、そのtaskの実装役に依頼する（ADR-0014）。
2. 回帰testと、そのtaskの関係するtestを実行する。
   `FACTORY_NO_NETWORK=1 uv run --frozen pytest -q <test file> -n 4`
   終了コードはpytest自身のものを見る（`| tail`で隠さない）。
3. 他taskのcodeを変えたら、そのtaskを`factory task sweep <ID>`で再検証する（オーケストレータ）。

## 4. 記録して登録する

1. idを決める：`<修正したtask>-R<n>`。そのtaskで未使用の番号にする（既存：H01-R1・R2、H02-R1、H04-R1〜R3、H06-R1・R2、W01-R1）。
2. 持ち主のtaskのADRに、次を書く。
   - id、最小再現、原因、修正
   - 回帰検査のnode id（またはtest関数名）
   - mutation checkの結果
3. `harness/failures.py`の`RECORDED`に`RecordedFailure`を1つ足す。H05の完了後は、オーケストレータか、そのfileをclaimしたtaskが行う。
   - `observed`：1.の信号
   - `reproduction`・`cause`・`fix`：短い事実
   - `fixed_in`：修正したfileと、修正後のそのfileに残るcode片（関数の定義、修正した行等）。失敗のidだけのcommentにしない。markerは場所を示すだけで、修正が効いているかは回帰の実行が確かめる。
   - 修正がtest自身にあるとき（H01-R1）は、修正fileと回帰のfileが同じになる。
   - `regressions`：node id（`tests/...py::test_x`、parametrizeは`[id]`まで）
   - `documented_in`：ADRのpathと、その項目を指す文字列（idかtest関数名）
4. ADR-0032の登録表に、1行を足す。idと全node idを、そのまま書く。
5. 機械検査を実行する。
   - `uv run --frozen python -m mlops_factory.harness.failures check`
   - 0なら登録完了。1なら問題が1行ずつ表示される。
   - 静的な検査：node idの実在と一意性、実行されない印（skip・xfail・network等のmark、その別名、`pytestmark`、`pytest.param(marks=...)`、`pytest.skip()`の呼出し）が無いこと、修正のmarker、文書のanchor、結び付き、ADR-0032の索引。照合はtokenの境界で行う（`H01-R1`は`H01-R10`に一致しない）。
   - 静的な検査が通れば、登録した全回帰をpytestで実行する（`run_problems`）。各node idが`passed`でなければ問題になる（skipped・xfailed・xpassed・failed・error・収集されない）。
   - これはoperatorの命令（`factory failures check`）である。登録の追加時と、マイルストーンの回帰task（M2はT02）の一部として実行する。feature taskのverifyでは実行しない（ADR-0033）。H05のverifyは、この仕組みを一時的な登録の偽のtestで確かめるだけで、登録した回帰そのものは実行しない。
6. H05の受入検査を実行する（登録の静的な検査と、実行の仕組みの検査。登録した回帰そのものは5.で実行済み）。
   `FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_harness_observe.py -n 4`

## うまくいかない時

| 症状 | 原因 | 対応 |
|---|---|---|
| `no rule for <source>:<code>` | 分類表にない信号 | 表に行を足し、理由を記録する。似た行で代用しない |
| `... is a stop rule` | 同一失敗2回・最大修正を、失敗として分類しようとした | `loop_outcome(view)`を使う。繰り返した失敗の分類になる |
| `... has no test ...`・`not collected` | node idの書き間違い、testの改名、skipされたmodule | `pytest --collect-only -q <file>`で正しいidを見る。idを作らない |
| `<node>: skipped`・`xfailed`・`xpassed`・`failed` | 回帰が実行されない、または通らない | 回帰が通らないのは修正が効いていない事実である。原因を直す。再実行で通るまで繰り返さない |
| `parameter ids are not literal` | parametrizeの値が変数・関数呼出し | `ids=[...]`をliteralで書くか、param無しのnode id（全paramを選ぶ）を登録する |
| `marked ['skip']`・`calls ['pytest.skip']`・`defined 2 times` 等 | 回帰testが通常のoffline検査で走らない、または同名の別のtestが走る | markや呼出しを外し、名前を一意にする。外せないなら、それは回帰検査として登録しない |
| `no rule for ...`（`EvaluationRefused`・`AdapterError`・jobの分類） | 表に無いcode、`failure_class`の無い`failed`のjob | 表に行を足し、理由をADRに記録する。似た行で代用しない |
| `is not linked` | 文書がtest関数名を書かず、testも失敗のidを書かない | ADRにnode idを書くか、testのdocstringにidを書く |
| `... does not list ...` | ADR-0032の登録表の漏れ | 表にidとnode idを足す |
