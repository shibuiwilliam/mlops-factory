# ADR-0014: 複数サブエージェントによる並列開発のハーネス

- 状態：採用（2026-11-14、利用者の指示による。M1のR01・R02で実践）
- 実装：`src/mlops_factory/harness/parallel.py`、`src/mlops_factory/harness/hooks.py`（subagent規則）、`.claude/agents/factory-implementer.md`、`.claude/agents/factory-reviewer.md`、`src/mlops_factory/interfaces/`、CLI `factory task plan|claim|release|claims`
- 手順：[docs/dev/runbooks/parallel-development.md](../runbooks/parallel-development.md)

## 背景

1つのセッションが全タスクを逐次に実装していた。依存しないタスクや、interfaceを先に固定できるタスクは並行して進められるが、同じcheckoutを複数のagentが同時に編集すると、互いの変更の上書き、共有ファイル（task定義・CLI・lock）の衝突、検証中の編集によるsnapshot不一致（`task done`の拒否）が起きる。

## 決定

- **役割**：オーケストレータ（主セッション）が計画・task定義・共有interface・共有ファイルの統合・`verify`/`done`を担当する。実装役のサブエージェントは1タスクだけを、そのclaimの範囲で実装する。レビュー役は読取り専用で並行に検査する。
- **計画**：`factory task plan`は依存を満たすtaskを、`allowed_paths`が重なり得ない組（保守的な判定：wildcard前の固定接頭辞が包含関係なら重なるとみなす）にまとめる。未完了の依存先が同じ組にあるtaskは**pipelined**として並行開発を許すが、`task done`は依存順を強制する（`complete()`が依存先の完了証拠を要求）。pipelinedの前提となるinterfaceはオーケストレータが`src/mlops_factory/interfaces/`に先に固定する（例：`interfaces/tracking.py`のTrackingStoreとInMemoryTracking）。
- **claim**：`factory task claim <ID> --owner <name>`はO_EXCLで排他的なclaim fileを作り、既存claimと範囲が重なれば拒否する。共有ファイル（`tasks/**`、`src/mlops_factory/cli/main.py`、`pyproject.toml`、`uv.lock`、`tests/scenarios/catalog.yaml`、`tests/conftest.py`、`CLAUDE.md`、`docs/dev/PLAN.md`、`contracts/**`、`.claude/**`、`assets/assets.lock.json`、`src/mlops_factory/interfaces/**`）はclaimの範囲から除く。
- **hookによる強制**（payloadの`agent_id`があるサブエージェントだけに適用し、主セッションは対象外）：
  - Bashで`factory task claim <ID>`を実行したサブエージェントの`agent_id`をそのtaskに束ねる。claim fileが存在しなければ書込みは拒否する（claimの失敗や解放で権限も消える）。
  - claimを持たないサブエージェントは、種類に関係なくproject内へ書き込めない（読取り専用のレビュー役はこれで書けない）。
  - claimの範囲外と共有ファイルへの書込みを拒否する。
  - `factory verify`・`factory task done`・`make verify`はサブエージェントから実行させない。検証は、編集が止まった状態でオーケストレータが1タスクずつ行う（並行編集中にverifyするとsnapshotが動き、`done`が正しく拒否されるため）。
- **agent定義**：`.claude/agents/`の`factory-implementer`（Read/Write/Edit/Bash/Grep/Glob、claim手順・対象テストのみ実行・共有ファイルの変更は報告で依頼・最終報告の形式）と`factory-reviewer`（Read/Grep/Glob/Bash、読取り専用）。
- **このセッションでの制約**：agent定義はセッション起動時に読み込まれるため、追加したこのセッションでは`subagent_type`に指定できなかった（`Agent type 'factory-implementer' not found`）。代わりに汎用agentへ同じプロトコルfileを読ませて起動した。書込み範囲の強制は種類ではなく`agent_id`とclaimで行うので、保護は同等に働く。次のセッションからは専用typeで起動できる。

## 限界

- hookは補助であり、同一OSユーザーのBash経由の書込みは完全には防げない（native profileの限界、ADR-0006）。統合時にオーケストレータが差分を範囲と照合する。
- 範囲の重なり判定は保守的（重なり得るものは同時に割り当てない）で、並列度を最大化しない。
- 同じ論理変更を複数agentが別々に必要とする場合（共有interfaceの不足）は、実装役は変更せず報告し、オーケストレータが判断する。

## 検証

`tests/unit/test_parallel.py`（重なり判定、共有ファイルの除外、batchとpipelined、claimの排他と多プロセス競合、未claimのサブエージェントの書込み拒否、範囲内外・共有ファイル、主セッションは対象外、verify/doneの拒否、解放で権限消失、agent定義）。実践の記録は下の節に追記する。

## 実践記録（2026-11-14、M1のbatch 1）

| subagent | 役割 | 結果 | 所要（負荷下） |
|---|---|---|---|
| impl-r01 | R01の実装（claim：`tracking/**`ほか） | 受入テスト9件合格。ADR-0015、runbook。共有ファイルの変更4件を報告で依頼 | 約52分 |
| impl-r02 | R02の実装（R01に対してpipelined、claim：`lineage/**`ほか） | 受入テスト12件合格（mutation checkで検出力も確認）。ADR-0016。共有ファイルの変更2件を依頼 | 約43分 |
| reviewer | M1コードの敵対的レビュー（読取り専用） | 13件の指摘（ADR-0017で全件修正） | 約10分 |

- hookは2つの実装役の`agent_id`をそれぞれR01・R02へ束ね、範囲外への書込みが必要になる場面はなかった。
- 共有interfaceの不足（存在しないrunの例外が未定義）をR02が報告し、オーケストレータがinterfaceに例外の約束を明記して、実行中のR01へ`SendMessage`で伝えた。R01はそれに合わせて実装し検査した。
- オーケストレータは報告の依頼に従い、共有ファイル（故障シナリオ台帳のX05・X06、CLIの`mlflow`・`candidate`・`lineage`、子job・テストのテレメトリ無効化）を統合し、claimを解放してから、依存順に一括再検証した。

### 実践で見つかった問題と対処

1. **agent定義がセッション中に読み込まれない**：上記の制約。汎用agent＋プロトコルfileで代替した。
2. **束縛の偽装と`verify`/`done`の回避**（レビュー役の指摘）：束縛をclaim成功後のPostToolUseに移し、claim fileの`agent_id`と照合する。オーケストレータ専用操作は単純コマンドごとに判定する（ADR-0017 #1・#2）。
3. **hookの誤検知 H06-R1**：初版の修正がシェルの`for …; done`まで拒否した（実装役が報告）。単純コマンドへ分け、先頭がCLI/makeのものだけを判定するよう直し、回帰検査を加えた。
4. **オーケストレータによる境界侵害**：batch実行中にオーケストレータが`ruff format src tests`を全体へかけ、実装役が編集中のfileを整形した（意味は不変だが、相手のEditの前提を崩し得る）。教訓：batch中のオーケストレータは自分の範囲だけを整形・修正する（runbookに追記）。
5. **実行中のclaim stateの直接編集はauto modeに拒否された**：強制機構のruntime stateを直接書き換える操作は監督の回避と判定される。妥当な判断として受け入れ、修正前のclaimは従来の束縛で扱い、解放で新方式へ移行する設計にした。

## 実践記録（2026-11-15、M2のbatch 1：U01・G01・S01）

6. **pipelinedにならない計画 H06-R2**：`factory task plan`がtaskをID順に1回だけ走査していたため、依存先より前に並ぶtask（U01に依存するG01・S01）が依存先と同じbatchに入らず、pipelinedにならなかった。batchに追加がなくなるまで走査を繰り返すよう直し、回帰検査`tests/unit/test_parallel.py::test_plan_pipelines_a_dependent_that_sorts_before_its_dependency`を加えた。
7. **共有interfaceの先行固定**：`src/mlops_factory/interfaces/predictor.py`（Predictor protocol、`LOADERS`、ToyPredictor）と`interfaces/evaluation.py`（予測fileの列規約、MetricFn、Estimate・Comparison・GateResult）を起動前に固定し、G01・S01はU01の実装を待たずにsynthetic配列とToyPredictorで開発する。anomalyとの結合検査（S01のシナリオ7）はU01の統合後にオーケストレータが追加する。
8. **batch 1の結果**：U01・G01・S01を3つの実装役で並列に開発し、完了後にレビュー役（G01・S01）を並行させた。レビューは6件（多クラスのNaN labelを正解扱い、class欠落でpass、lone surrogateによる要求内容のログ混入、timeout後の成功記録、dev限定検査の迂回、草案の契約への書込み）を再現し、同じ実装役へ`SendMessage`で差し戻して回帰検査付きで直した。統合時にオーケストレータが見つけた問題（`recall_at_alert_rate`が受入時に閾値を切り直す、trial keyにない記録param）も同様に回帰化した。検証は`make verify`の終了コードを`tail`で隠して一度誤読したため、以後は`make`自身の終了コードを確認する。
9. **batch 2（G02・S02、G03をpipelined）**：G03はG02の評価reportを読むだけなので、report storeの継ぎ目（`interfaces/evaluation.py`の`save_report`/`load_report`）を起動前に固定し、G02には実行中に`SendMessage`で採用を依頼した。統合時に「intakeを経ていないreport」をG03が受け入れ得ることが分かり、G02の`evidence_problems`を許可・deploy照合の条件にした。G02・S02の完了後のレビューはG02の高重大度3件（digestに含まれない候補code、受入fileの再読込み、公開された差替え用の引数）を再現した。
10. **高負荷時の計測**：ホストのload averageが60–100の間、同じ検査の所要時間が4–10倍に伸びた（例：`test_acceptance_cli.py`が246秒）。時間の数値は上限値として扱い、並列数を増やさない。MLflow検査の待機（1 workerが最大180秒待つ）を`xdist_group`で1 workerへ寄せる案は、この環境でgroup名がnode idに付かず効果がなかったため取り下げた（未解決として引継ぎへ記録）。
11. **並列検査どうしの干渉 H01-R1**：`test_claude_adapter.py::test_timeout_kills_the_whole_process_group`が全体実行で1回失敗した。残存processを「新しく現れた`time.sleep(60)`を含むprocess」で探していたため、別workerの`test_executor`・`test_recovery`が意図的に起動する無関係なsleepを取り違えた。fake Claudeの孫processに検査ごとのtagを付けて自分の残存だけを数え、kill後の待ちを最大10秒にした（陽性対照：tag付きの孫が見つかり、group killで消えることを確認）。
12. **batch 3（S03、S04とO02をpipelined）**：S03・S04・O02が共有するbatchの継ぎ目（`interfaces/batch.py`の`BatchRequest`・`BatchResult`・`BATCH_RUNNER`）を起動前に固定した。完了後に3つのレビュー役を並行させ、S03で8件（完了していないjobの出力が完了として公開されたまま残る、出力型の黙った変換、受け付けたcancelの無視ほか）、S04で7件（複製したprojectからの`make stop`が元projectのruntimeを止める、起動していないMLflowの停止、warm-up中に取り消されたpermitでのrelease記録ほか）、O02で10件（品質の失敗が予測driftとして出る＝X13の取り違え、検証されないbatch manifestの受理、受入dataのbaseline化、決して失敗しない較正検査ほか）を指摘した。各実装役へ差し戻した。interfaceが固定していなかったmanifestのkey名は、O02がS03の公開関数（`read_manifest`・`verify_published`）で検証する形にし、S03にはその名前と引数を保つよう伝えた。releaseとbatch出力の対応の照合はreleaseを記録するS05へ移した（S05-S9）。故障シナリオ台帳には、一部だけ実装したシナリオを完了と表示しないよう`remaining`を加えた（X13・X19）。
13. **全件の検査をtaskの完了条件から外す（ADR-0033）**：batch 3までは統合のたびに全件（約610件、高負荷下で約10分）を走らせてから各taskをverify→doneしていた。関係のない失敗（並列検査どうしの干渉、MLflowの共有serverの待機、作業中の別task）で完了が止まるため、利用者の指示によりやめた。verifyはtaskに関係するテストだけを実行し（証拠の`selection`に記録）、全件はマイルストーンの終わりの回帰task（M2はT02）が単独で行う。feature taskは回帰taskに依存できない。
14. **batch 4（S05・H05）とM2の完了**：
    - S05とH05を並列に開発した。
    - レビューの指摘：
      - S05は5件。主なものは、完了済みkeyの再送がhealthyなGreenをrollbackさせること、無効なpermitで副作用が先に起きること、commit後もrollbackが塞がれること。
      - H05は8件。主なものは、記録の`evidence`値を信用して、harnessの失敗とmodelの劣化を入れ替えられること、skipされる回帰を登録検査が通すこと。
      - H04は7件と、低重大度の3件。主なものは偽の完了の3経路。
    - いずれも実装役が回帰検査付きで直した。
    - H05の検証が他taskの回帰13件を実行していたので、ADR-0033に合わせ、仕組みの検査だけに絞った（実際の実行は`factory failures check`とT02）。
    - 最後にT02（全件）を単独で実行し、task間の回帰1件を見つけて持ち主のtaskで直してから、M2を完了した。
15. **M3 batch 1（G04・U02–U06を並列6）**：
    - 起動前に、ケースpackageの入口と5ケースのrequest/responseを固定した（ADR-0034）。共有fileの依頼は、CLI等ではなく、`stage_validate`の資産の場所とcatalogの登録だけだった。
    - 6つのレビュー役が、全taskで実際の欠陥を見つけた。
      - 最も重いもの：G04は、候補が返した出力を、後のrequestでlabelを見た後に書き換えられること。U05は、APNGのchunkでV1検査の後に別の画像へ差し替わること。
      - 全ケースに共通した型：trainが読む・importするfile（`evaluation/metrics.py`等）がDVCのdepsにもtrial keyにもない。そのため、変更後もcache hitで古い指標が残るか、`TrackingConflict`で止まる。各ケースが、stage processでimportされるmoduleを全件照合する検査を持った。anomaly（U01）も直した。
      - human decisionの状態（承認済みか）をparamsの文字列から写していた（U02・U06）。保護された契約から導く形に直した。
    - **統合の副作用**：
      - `contracts/registry.py`が説明器（E01）をimportすると、全ケースのstage processのimport集合が変わり、fraudのdeps照合が失敗した。説明報告のmodelを`registry.model_for`で遅延読込みにした。
      - 共有moduleがtrainのdepsになったので、共有file（`interfaces/cases.py`、`evaluation/`）の変更は全ケースの学習をやり直させる。verifyの中の実pipelineが`dvc.lock`を書き換え、`source changed during verification`で失敗した（U03）。**sweepの前に、全ケースの`factory pipeline run`で`dvc.lock`を最新にしておく**（runbookに追記）。
      - 評価器のdigestを固定する検査（S05の`test_release.py`等）は、誰かが`evaluation/`を編集している間は失敗する。検査は編集が止まってから行う。
    - E01（説明可能性）を、範囲の重ならない7本目として並行した。そのレビューの指摘は、M3のsweepが終わるまで差し戻しを保留した（編集中はverify→doneができないため）。
16. **M3 batch 2（U07・S07）と、E01の差戻し**：
    - U07（受入評価の縦断とbuilderの相互照合）で、5ケース中4ケースは一致した。recommendationの`country`で、信頼側が予測対象basketのCountry（予測時点で未知）を読んでいた。規則R4を定め、信頼側を直した。二つの独立な実装の照合が、実際の漏洩を見つけた例である。
    - U07のレビューでは、検査の弱さが7件見つかった。最も重いのは、比較modelの予測が本当に比較modelのものかを確かめていなかったこと。各指摘に、計画的な変異（mutation）で失敗することを示した。
    - S07のレビューでは、鍵の消失時に新しい鍵を黙って作ることと、漏れる構成（鍵の半分をkey idにする）でも検査が通ることが見つかった。
    - S07が、別taskの検査の隔離の欠陥を見つけた。`monkeypatch.delitem`の巻き戻しで`LOADERS`の順序が変わり、G04の評価器の実行時検査が、同じworkerの後のrelease検査をすべて拒否した。test側で表を順序ごと戻す形に直した。保護された評価器の検査は緩めていない。
    - M3はT03（全件903件）の合格で完了した（ADR-0033の実績）。
17. **doneにしたtaskのclaimが残った**：
    - M3の後、E02のclaimが、doneのE01のclaimと重なって拒否された。手順7（`task release`）を、batch 1・2のtaskで実行していなかった。
    - `task done`がclaimを自動で解放するように直した（`harness/tasks.py`の`complete`）。
    - 回帰：`tests/integration/test_harness.py::test_done_releases_the_tasks_claim`。
18. **共有scratchpadでのscript名の衝突（M4 batch 1、2026-11-16）**：
    - 実装役は同じscratchpadを使う。L01の変異（mutation）scriptが`mutate.py`という一般的な名前で置かれ、F01とS06の実装役が、それぞれ自分のscriptのつもりで実行した。
    - L01の`controller.py`・`scope.py`に変異が適用され、`finally`で戻された。2回目は、L01自身の変異中に取った写しで戻したため、1行（`bad = led.verify_chain()`）が`bad = []`のまま残った。L01の実装役が見つけて戻し、参照の写しとhashで確かめた。
    - 対処：実装役の定義（`.claude/agents/factory-implementer.md`の規則7）に、scratch fileはtask名のsubdirectoryだけに置くことを加えた。起動中の実装役にはmessageで伝えた。
    - 教訓：hookの書込み範囲（claim）は、Bashで実行したscriptがclaimの外のfileを書くことを止めない。scratchの分離は手順で守る。
    - 同じbatchでは、S06・F01がmigration（0009・0010）を編集している間に、他taskのテストが`MigrationError`（適用済みのmigrationの変更）で失敗した。適用前のmigrationの編集は、実DBに当たっていないことを確かめてから行った（projectの台帳は0006まで）。done以降は変更しない。
