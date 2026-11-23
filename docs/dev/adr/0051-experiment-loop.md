# ADR-0051: 上限付きの実験ループ（反証可能な仮説・変更範囲・DVC trial・devの比較・停止・再開・記憶の索引）

- 状態：採用（2026-11-16、L01。2026-11-16に主セッションがL01のverify（終了0）とdoneを行った。証拠は[tasks/evidence/L01.json](../../../tasks/evidence/L01.json)）。同日のレビューと再レビューの指摘を反映した（末尾「レビュー修正」「再レビュー修正」）
- 実装：`src/mlops_factory/loops/experiment/`
  - `hypothesis.py`（仮説のschema、反証条件の機械形）
  - `scope.py`（tunable paramと`allowed_changes`の対応、範囲外の拒否）
  - `store.py`（台帳のevent、fold、CAS、lease）
  - `workspace.py`（trialの作業領域、DVC trial、失敗の分類）
  - `devcompare.py`（保存した予測からのdevの再計算）
  - `proposers.py`（決定的な提案者、Claudeの提案者）
  - `controller.py`（状態機械、停止規則、予算予約、再開、候補spec）
  - `memory.py`（記憶の索引）
  - `cli.py`（`experiment_app`）
- 検査：`tests/integration/test_experiment_loop.py`（L01-S1〜S5の7件と、レビュー修正・再レビュー修正の回帰検査5件）
- 前提：ADR-0009（台帳・予算・kill switch）、ADR-0013（DVC）、ADR-0022（devの評価gate）、ADR-0024（受入の受付）、ADR-0031（開発loop）、ADR-0048（M4の計画）
- 共有ファイル（`cli/main.py`、`contracts/**`、`pyproject.toml`、`tests/conftest.py`、migration）は変更していない。migration `0014`は作らなかった。必要な変更は末尾に記す

## 背景

設計（docs/design/08-harness-loops.md、docs/dev/plan/state-machines.md）は、実験loopを「仮説 → 予算予約 → 学習 → dev評価 → 次仮説/候補固定」とし、profileの試行上限・改善停滞3回・学習不能・受入申請の上限で止めることを求める。停止はLLMの判断待ちにしない。retryは一時障害に限り最大2回で、retryの責任はcontrollerに一本化する。

L01の前にあったもの：

- C01の`Hypothesis`（claim・mechanism・falsify_if）。反証条件は文章だけで、機械が判定できる形はなかった。
- 実験契約の`allowed_changes`・`forbidden_changes`。人が書いた文章で、具体的なparamとの対応はなかった。
- H04の開発loop（event-sourcedな台帳、lease、H02 adapter、scripted Claude）。

## 決定

### 仮説のschema（`factory.experiment.hypothesis/v1`）

| 欄 | 内容 |
|---|---|
| `observation` | 何を観測したか（集計値だけ） |
| `change`・`mechanism` | 提案する変更と、効く理由 |
| `scope.params` | 具体的なparam（`pipelines/<case>/params.yaml`の点区切りpath）と新しい値 |
| `scope.paths` | 変更が触れるfile。実験loopはparamだけを変えるので、常に拒否する |
| `model` | 指標を予測する対象のmodel |
| `expected` | devの主指標、期待する方向（`increase`/`decrease`）、最小効果（指標の単位、0より大きい） |
| `refute_if` | 反証条件（文章） |

- 欠けた欄、最小効果が0以下、未知の欄はschemaで拒否する（`not_falsifiable`）。
- 反証条件の機械形（`hypothesis.verdict`）：向きをそろえたpaired差分（正＝改善）のCI上限が最小効果より小さければ`refuted`。CI下限が0より大きく、点推定が最小効果以上なら`supported`。それ以外は`inconclusive`。
- 文章の欄は人が読むための主張である。controllerは文章で何も決めない。

### 変更範囲：tunable paramと`allowed_changes`の対応（`scope.TUNABLES`）

各paramは、契約の`allowed_changes`の1項目と、型・範囲を持つ。

| case | param | allowed_changes |
|---|---|---|
| anomaly | `train.iforest.{n_estimators, max_samples, max_features}` | IsolationForestのハイパーパラメータ |
| forecast | `train.hgb.{max_iter, learning_rate, max_leaf_nodes, min_samples_leaf, l2_regularization, loss}` | HistGradientBoostingのハイパーパラメータ |
| fraud | `train.{hgb,logreg}.class_weight`（実装済みの`balanced`のみ） | class weight |
| recommendation | `train.item_cosine.neighbors`、`train.svd.{n_components, n_iter}`／`train.repeat_weight` | 類似度・近傍数・SVD次元／repeat購入の重み |
| vision | `train.cnn.{epochs, batch_size, lr}`／`train.cnn.hflip_p`／`train.mobilenet.{epochs, lr, weight_decay}` | CNN構成・epoch／trainに限定したaugmentation／転移headの学習設定 |
| nlp | `train.tfidf.{ngram_max, min_groups}`／`train.{tfidf,minilm}.C`／`train.minilm.max_seq_length` | TF-IDFの語彙・n-gram／分類器の正則化／最大token長 |

`scope.check`が、予算を予約する前に、すべての拒否理由を返す。

| code | 対象 |
|---|---|
| `not_tunable` | 表にないparam。人が決める値（`train.alert_rate_cap`・`train.review_share`・損失仮定・`train.ham_fpr_cap`）を含む |
| `not_in_contract` | 対応する`allowed_changes`が契約にないparam（契約の新しい版で許可を外すと、そのparamも外れる） |
| `forbidden_change` | データ契約が禁止・目的変数・ID・ラベル付随とした列名を値に含む（例：anomalyの故障種別、forecastの`casual`/`registered`） |
| `acceptance_data` | 受入集合を指すpath・値（`.factory/operator/**`、`acceptance`・`holdout`を含む名前） |
| `evaluation_contract` | 評価契約・評価器のpath（`contracts/cases/*/evaluation.yaml`、`src/mlops_factory/evaluation/**`） |
| `protected_path` | 契約・policy・`.claude`・task・test・harness・controlなど |
| `code_change` | それ以外のfile（codeの変更は開発loopの仕事） |
| `out_of_range`・`wrong_type`・`wrong_model` | 範囲外の値、型違い、別modelのparam |
| `wrong_metric`・`not_an_improvement` | 主指標と違う指標、悪化の方向の予測 |
| `seed_not_in_contract` | 契約の`seeds`以外のseed |
| `no_change` | 現在値と同じ |

機械形のないforbidden_change（例：「train内故障行でのfit」）は、それを表すparamが表にないので`not_tunable`になる。

### 状態機械と台帳のevent

```
observing → proposing → checking → running → comparing → proposing …
                ↑           │                  （decisionを記録）
                └───────────┘（範囲外の提案はtrialの前に拒否）
proposing/checking/running/comparing → frozen | kept | halted（最終）
作業中のどの状態からも → stopped（kill switch。解除後に記録した状態から再開）
```

- 状態は制御台帳の`events`（entity `experiment_loop`、id `exploop-<request>-<世代>`）のfoldである。追記専用・hash chainのまま使い、新しいtableとmigrationは作らない（`0014`は未使用）。
- 追記は「最後に見たseq」を照合するCASで、遷移表にない遷移は`IllegalTransition`。1つの改善要求に開いたloopは1つ。
- 1 projectで同時に動く実験loopは1つ：`leases`表の`experiment_loop`行に所有process（pid・開始時刻）を持つ。生きた所有者がいれば`busy`（exit 75）、死んでいれば引き継ぐ。
- 主なevent：`created`（契約・policy・dev splitのdigest、上限、基準paramのdigest）、`trial_admitted`、`attempt_reserved`、`trial_started`（DVCのpid）、`trial_result`、`retry`、`trial_failed`、`observed`、`decision`、`claude_started`・`claude_child`・`claude_result`（提案の答えを含む）、`proposal`、`proposal_refused`、`claim_refused`、`resumed`、`orphan_stopped`。
- 改善要求（W01の`requests`）も動かす：最初の予約で`Exploring`、`frozen`で`Frozen`、`kept`/`halted`で`Stopped`。開始できるのは`Contracted`・`Exploring`・`Rejected`・`Inconclusive`の要求だけ。

### trialの作業領域（`workspace.py`）

projectの`pipelines/<case>/params.yaml`・`dvc.lock`・`.factory/work/<case>`は書き換えない。各loopは`.factory/experiments/<loop>/workspace/`を1回だけ作る。

- 写すもの：実行するcode、`pyproject.toml`、`uv.lock`、`contracts/`、`pipelines/<case>/`、caseのasset manifestとその列挙するfile（raw、train/devのsplit）。
- 実行するcode：factoryが動かしている`mlops_factory` package（install済みのpackage）の木を、bytecodeを除いて`src/mlops_factory/`へ写す。
  - 写しの木のdigest（全file）は、loopの作成時に記録した`executed_code`と一致しなければならない。各trialの前後にも写しを確かめる。
  - `code_root`は、install済みのpackageの代わりをする木を渡すtest hookである。`FACTORY_EXPERIMENT_TEST_HOOKS=1`のときだけ受け付け、それ以外は開始を拒否する（`test_hook_refused`）。CLIの`--code-root`も、その変数があるときだけ存在する。hookで作ったloopは、`created.code_root`に`test_hook`と記録され、その変数とhookなしでは再開できず、決して`frozen`にならない（改善しても`halted`、`test_hook_not_frozen`）。
  - stageは`PYTHONPATH=<workspace>/src`で走る。editable installは`.pth`のpath項目なので、`PYTHONPATH`が先に来る。DVCがhashするstageの依存（`src/`の下）と、stageがimportするcodeは同じfileになる。
  - 各trialの前に、同じ環境の子processが`mlops_factory`をworkspaceからimportすることを確かめる（`executed_package`）。違えば`code_isolation_failed`で止まる。
- 受入のfileは、projectのfileへのsymlinkにし、写さない。validate stageがsplit manifestの全fileのdigestを取るので、fileの場所は要る。paramで読む場所は変えられず、提案者にtoolはない。
- `.factory/mlflow`は、experiment共通の追跡store（`.factory/experiments/mlflow`）へのsymlink。
- DVCのcacheは、実行するcodeごとに共通（`.factory/experiments/dvc-cache/<executed_codeのdigestの先頭16桁>`）。同じcodeの前のloopが計算したstageはrun cacheから戻る（cache hitとして記録し、新しい学習とは呼ばない）。DVCの依存に入っていないmoduleだけが違うcodeの出力が、run cacheから戻ることはない。`clean`は、開いたloopが要らないcacheを消す。
- DVCの設定（`.dvc/config`のtelemetry・更新確認・auto-stageの無効化、`.dvc/config.local`のcache場所、`.dvcignore`）は、`pipelines.runner.init_repo`と同じ内容を直接書く。workspaceごとにDVCを5回起動するのを避けるためである。
- trialは、現職のparamに仮説の上書きを足して`pipelines.runner.render`で書き、`dvc repro`を別sessionのleaderとして走らせる（`workspace.bounded`）。実行中に強制するもの：
  - kill switch：0.25秒ごとに確認する。
  - 壁時計のhold。
  - CPU時間のhold：sessionの全memberの和。leaderの子孫を毎poll、session全体（親が終わってlaunchdへ移った孫を含む）を1秒ごとに数える。holdを超えたらsession全体を止める（`cpu_exceeded`、失敗の分類は`compute_resource`）。
  - leaderの終了後に残ったmemberは止めて、数を記録する（`strays`）。
- CPU時間は、数えた和と、回収した子のrusageの大きい方。stageの出力はloopのdirectoryのlog fileに置く。台帳には、exit code、走ったstageとcache hit、失敗の分類、logのdigest、実行したcodeのdigestだけを残す。
- 成功したtrialのdev予測は、loopのcontent-addressedなstore（`outputs/<sha256>.parquet`）へ写す。根拠run（MLflowのrun id・trial key・train記録のdigest）とworkspaceの`dvc.lock`のdigestを記録する。

### 予算予約（W03）

- 予算scopeは`request:<id>`。上限は、実験契約の`budgets[profile]`と`contracts/policy/budgets.yaml`の`profiles[profile]`の小さい方：
  - 試行数：`max_trials_per_request`と`trials`
  - 壁時計：`max_request_minutes`と`wall_seconds`
  - CPU：`max_cpu_hours`と`cpu_seconds`
  - 推定LLM費用：`max_llm_usd_estimated`
- 最初のloopが設定し、同じ要求の後のloopは下げることしかしない。履歴と使用量は要求全体で引き継ぐ（state-machines.mdの「要求全体の予算を引き継ぐ」）。設定で試行数の上限だけを下げられる（`max_trials`）。
- trialの各試行（attempt）は、予約してから走る。
  - 試行数1は最初のattemptだけが持ち、現職の測定（trial 0）は0。
  - 壁時計・CPUのholdは「1 trialの分数」と「残り」の小さい方で、切り捨てる（切り上がると上限を超えて予約が拒否される）。holdが`min_trial_seconds`（10秒）未満なら`budget`で止まる。
  - 実測で精算する。kill switchで止めたattemptも、実測で精算する。crashで失われたattemptは、holdを全額課金する。
  - 実測がholdを超えた分（poll間隔の分）は、`trial_result.over_hold`に明示する。要求の使用量が上限を超えたら、次の提案の前に`budget`（`over_limit`）で止まる。黙って超えたまま続けない。
- Claudeの呼出しは2つの予約を持つ。要求scopeには推定USDと壁時計、`session:claude`（policyの`dev_loop.session`）には推定USD。
  - CLIが費用を返さなければholdを課金し`unknown`とする。W03により、以後の有料予約は拒否される（`cost_unknown`）。
  - 中断した呼出しはholdを全額課金する。

### 中断と例外に強いこと（レビュー修正）

- 各eventは、それが記録する作用の後に書く。予算の予約は、新しく計算する前に、その冪等keyで既にある予約を探して使う。crashの後に残りから計算し直すと額が変わり、冪等keyの衝突で再開できなくなるからである。
- 状態ごとに、作用の後・eventの前で死んだときの再開を決めている。
  - `comparing`：比べるtrialは遷移のdetailから読む。決定が既にあれば、遷移だけを書く。
  - `checking`・`proposing`：admitted済みで完了していないtrialがあれば、先に`running`へ進み、その予約で走らせる。
  - `running`：開始したが結果のないattemptは失われたattemptとして扱う。予約だけのattemptは、その予約で走らせる。
- step内の例外は、loopを`halted`（`step_error`、例外の型と状態、tracebackはloopの`errors.log`）で終える。開いたまま毎回同じ所で失敗するloopを残さない。leaseを失った場合（`StaleLoop`・`LoopBusy`）は何も書かない。
- loopを終えるとき（`kept`・`frozen`・`halted`）に、まだ持っている予約を片づける。始まった作業のholdは全額課金し、始まらなかった作業のholdは解放する。走らなかったadmitted trialは`trial_failed`（`not_run`）にする。同じparamの再提案を`already_tested`にするのは、実際に結果のあるtrialだけである。
- 台帳のhash chainが壊れていれば、何も書かずに`refused`（`ledger_chain_broken`）を返す（新規も再開も）。
- loopの作成時に記録・固定するもの：実行するcode（`executed_code`、写す木の全fileのdigest）、`uv.lock`、projectのsource snapshot（ADR-0001の`take_snapshot`）、controllerがこのprocessで動かすcode（`in_process_code`）。
  - `in_process_code`は、`workspace.IN_PROCESS_CODE`（台帳・予算・契約・評価library・interface・prompt・adapter・runner）とcaseの評価用module（`__init__`・`features`・`report`）の`.py`だけ。
  - 生きた木のうち、各stepの前に比べるのはこれだけである。それ以外の編集（他taskのmodule、`.txt`など）ではloopは止まらない。trialはworkspaceの固定した写しを走らせ、その写しを各trialの前後に確かめる。
  - 各trialに実行したcodeのdigestを記録し、候補specに`code_root`・`executed_code`・`in_process_code`を入れる。R02のfreezeは、生きたpackageの`code_digest`が`executed_code`と同じことを先に確かめなければならない（L01の外。下の「限界」）。
  - `in_process_code`が途中で変われば、次のstepの前に`protected_changed`で止まる。workspaceの写しがtrialの間に変わったら、そのtrialの出力を使わず`checkpoint_tampered`で止まる。
- 保存量：現職の測定の前とtrialを認める前に、`.factory`全体（workspace・保存した予測・DVCのcacheを含む）の大きさをprofileの上限（設定で下げられる）と比べ、超えていれば`storage_cap`で止まる。

### devの比較と採否（`devcompare.py`）

trialも提案者も、自分で報告した数値は使わない。

- 予測：loopのstoreに保存したdev予測を読む。先に、台帳に記録したdigestと照合する。
- 正解：projectのD02 split（`.factory/data/splits/<case>/dev.parquet`、信頼側）を読む。trialが走ったworkspaceのものは使わない。
- 指標：評価契約の主指標を、G01の指標libraryで再計算する。CIは契約のCI方式（anomalyは行、forecastは日のblock bootstrap）で、契約の`min_samples`（`gate.sample_problems`）を適用する。
- 現職との比較：同じ再標本でpairedにする。
- 採用：向きをそろえた差分のCI下限が閾値を超えること。閾値は、評価ownerが`min_improvement`を決めていればその値（anomaly 0.037）、未決なら0（forecast）。どちらを使ったかを決定に書く。
  - 証拠不足（`min_samples`未満、指標が未定義）は採らない。
  - 採らない決定は現職の維持であり、正常な結果として記録する。
- 仮説の判定（supported/refuted/inconclusive）は決定に記録する。採否には使わない。
- 提案者の`assessment`（過去のtrialが改善したか）は主張である。保存した決定と比べ、矛盾すれば`claim_refused`を残す。決定は変えない。
- G01のgate（`evaluate_gate`）そのものは使わない：forecastは閾値が未決なので常に`inconclusive`になり、探索で何も採れない。受入の判定はG02のholdoutで行う。

### 停止規則（controllerが決め、LLMを待たない）

各提案の前に、次の順で確かめる。

1. 改善停滞：採用のないtrialが続けて`stagnation_limit`（契約、既定3）回。失敗したtrialも数える。
2. 試行上限：要求scopeの`trials`。
3. 続けて`max_refusals_in_row`（3）回の範囲外提案。

ほかに、次でも止まる。

- 予約の拒否：壁時計・CPU・推定USD・費用不明。
- 受入申請の上限：開始時と固定の前に、G02の受付表を数える。数えるのは、要求ごとの件数（2、または契約の小さい方）と、そのcaseのholdoutごとの最大件数（10、同）。受付の規則そのものは変えない。
- 提案者の`stop`。
- 学習不能：現職の測定が失敗した場合。
- kill switch：各stepの前に確かめ、DVC・Claudeの実行中も確認する。
- 作成時に固定した契約・policy・dev split・`uv.lock`・in-processのcodeの変更（`protected_changed`）。
- `.factory`の保存量の上限（`storage_cap`）。
- 要求の使用量が上限を超えた（`budget`、`over_limit`）。

### 一時障害のretryと、同じ仮説の再実験

- retry：同じtrialの新しいattempt。trial番号と試行数は変えない。一時障害（`infrastructure_transient`）に限り最大2回。crashで失われたattempt（`lost`）も一時障害として扱う。
- 一時障害の判定：DVCのlock取得、`database is locked`、一時的な資源不足などの出力、workspaceのlock競合。
- 一時障害でないもの：timeout、資源枯渇、データ違反、実装誤り。retryせず、そのtrialを`trial_failed`にする。kill switchの中断は失敗に数えず、解除後に新しいattemptで続ける。
- 同じ仮説の再実験：seedだけを契約の`seeds`の別の値に変えた提案。新しいtrial（`rerun_of`）として、試行数と予算を使う。
- まったく同じparamの提案は`already_tested`で拒否する。どのtrialと同じかも記録する。

### 再開

- 新しいprocessは、死んだ所有者のleaseを引き継ぎ、`resumed`を記録する。
- 記録したpid・開始時刻が一致する孤児（DVCのgroup、Claudeの子）を止め、`orphan_stopped`を記録する。開始時刻が記録されていない、または一致しないprocessには、何もsignalを送らない（`identity_unverified`と記録する）。
- 保存済みの提案は再生し、再生成しない。保存した答え（`claude_result.answer`）があり提案eventがない呼出しは、台帳から提案を作る。答えのない呼出し（失われた呼出し）はholdを課金し、次の提案は新しい呼出しになる。
- crash点（`FACTORY_CRASH_AT`）：`experiment_after_claude_result`、`experiment_after_proposal`、`experiment_trial_started`。

### 候補固定（`frozen`）

- 停止規則で止まったとき、最良のtrialが開始時の現職と違う場合だけ固定へ進む。
  1. 開始時の現職と保存した予測から比べ直す。
  2. 改善が確かで、受入の枠が残っていれば、候補spec（`factory.experiment.frozen/v1`）を書き、要求を`Frozen`にする。specに入るもの：param、開始時からの差分、仮説、根拠run、devの比較、受入の枠、契約digest。
- 枠がなければ`halted`（`acceptance_cap`）。
- 候補bundleの作成（R02 `freeze`）と受入申請（G02）は、別の操作のままである。

### 提案者

- 決定的な提案者：固定の仮説list。listがなければ、modelのtunable paramを順に2倍・半分にするgrid。n番目の答えは、nと保存した履歴だけで決まる。
- Claudeの提案者：H02 adapterで呼ぶ。
  - prompt：版付き（`factory.experiment-prompt/v1`）で、集計値だけを載せる。行・本文・画像・ラベル・row idは載せない。
  - 呼出しの設定：print、答えのJSON schema、toolなし、`dontAsk`、1呼出しの推定USD上限、壁時計timeout、loopのdirectory内の空の作業directory。
  - 費用：promptのdigestと長さ、費用、所要時間を記録する。
  - testではscripted Claude（`loops/scripted_claude.py`）を使う。

### 記憶の索引（`memory.py`）

- 索引は台帳からその都度作る。会話の要約は記憶にしない。
- entryの種類：
  - `observation`：現職の測定
  - `trial`：仮説、結果、判定、指標と差分のCI、理由、根拠run
  - `proposal`：拒否された提案と理由
  - `claim`：否定された主張
  - `loop`：最終状態、理由、最良のtrial、候補spec
- `search`はcase・要求・loop・結果・種類で絞り、仮説の文章・param path・同一性digestの接頭辞で検索する。

### CLI（`loops/experiment/cli.py`、主セッションが`experiment`として登録する）

| command | 内容 |
|---|---|
| `run CASE --request REQ [--profile] [--model] [--proposer deterministic\|claude] [--hypotheses FILE] [--claude PATH] [--claude-model] [--max-trials N]` | loopを開始、または再開する |
| `status --request REQ` | 要求の最新loopの状態 |
| `search [--case] [--hypothesis] [--outcome] [--request] [--kind]` | 記憶の索引をJSON linesで出す |
| `clean [--request REQ]` | 終わったloopのworkspaceと、開いたloopが要らないDVCのcacheを消す（leaseを取る。loopの実行中は75） |

- 終了コード：`frozen`・`kept` 0、`halted` 1、`stopped`・`busy` 75、開始の拒否 64。
- 重いimportは関数の中で行う（moduleのimportは0.05秒、pandas等を読まない）。

## 代替案

- **新しいtable（migration 0014）**：H04と同じevent-sourcedな台帳で足りた（ADR-0048の方針）。
- **projectのpipelineでtrialを走らせる**：projectの`params.yaml`・`dvc.lock`・work（freezeとservingが読むもの）を書き換える。中断すると、どの版が正かが分からなくなる。
- **G01のgateで採否を決める**：forecastは閾値が未決で、常に`inconclusive`になる。探索の採否には、契約の`min_improvement`（決まっていれば）とpairedのCIを使う。受入はholdoutで判定する。
- **Claudeに採否や停止を判断させる**：主張が指標と食い違っても採ってしまう。停止がLLMの応答待ちになる。主張は記録と照合だけにした。
- **失われたattemptを新しいtrialとして数える**：基盤の障害で試行数が減り、仮説の再実験とも区別できない。
- **loopの中で候補bundleをfreezeする**：workspaceのsource snapshotとobject storeで固定され、projectの受入（G02）が使えない。候補specを固定し、bundleはprojectのR02 freezeで作る。

## 限界

- **devの比較はanomalyとforecastだけ**：他のcaseは開始時に`case_not_supported`で拒否する。必要なのは、caseごとのparam（凍結した閾値、日、class数、subject）を持つdev入力である。fraud・recommendation・vision・nlpのtunable paramの範囲は、trialの前の検査であり、実際のtrialで確かめていない。fraudの`class_weight`は実装済みの`balanced`だけなので、実質的に変えられない。
- **paramのない許可変更**：次の`allowed_changes`には、現在のadapterにparamがない。範囲外（`not_tunable`）になり、codeの変更（開発loop）が要る。
  - anomaly：「許可列内の特徴変換」「devでのアラート率制約下の閾値選択」
  - forecast：「lag・rolling…と暦特徴」「欠損lag時のbaseline fallback」
  - fraud：「as-of顧客・端末集計の窓」「devでの閾値・日次上限の選択」
  - recommendation：「新規顧客の人気順fallback」
- **受入holdoutの上限**：受入行を読まずにholdoutを特定できない。そのcaseで最も多く使われたholdoutの件数で判定する（保守的）。
- **実行するcodeの固定**：各stepの前に比べる生きた木は、in-processのcodeの一覧（`IN_PROCESS_CODE`）だけである。一覧は人が保つ。controllerが後で新しいmoduleをimportするようになったら、一覧へ足す必要がある。一覧の外の`.py`の変更はloopを止めない。その変更がR02のfreezeまで残れば、freezeが`executed_code`との違いで気づく（R02の側の検査はL01の外で、未実装）。`.py`以外のfile（migrationのSQLなど）は比べない。migrationは台帳自身の検査（適用済みの変更の拒否）が守る。
- **CPU時間の計測**：sessionのmemberを数えるpollingである。poll間（0.25秒、session全体は1秒）に始まり終わったprocessのCPUは、回収されたものだけがrusageで数わる。sessionを抜けたprocess（`setsid`）は見えない。holdの超過はpoll1回分まで起こりうる。超過は記録し、要求の上限を超えれば止まる。
- **作業領域**：
  - caseのデータを写すので、loopごとにdiskを使う。`clean`（workspaceとcache）で消せるが、loopの終わりに自動では消さない（同じcodeの次のloopがrun cacheを使えるように）。保存量は上限で止める。
  - 受入fileへのsymlinkは、同一UIDのtrial codeから読める。`native`は論理分離に留まる（10-security）。projectのfileも同じく読める。
  - workspaceの`src/`の写しはDVCの依存のhashに使う。stageのprocessは、install済みのpackage（projectのsrc）をimportする。既存のpipelineと同じ。
- **devでの多重比較**：同じdevで何度も比べ、補正しない。devの採用は探索であり、受入はG02のholdout（候補1回、1要求2候補、同一holdout累計10候補）が決める。
- **失敗の分類**：一時障害の判定は、出力の文字列による経験則である。
- **kill switch**：0.25秒ごとのpollingである。Claude呼出しの停止は、process groupと、adapterの残存process検出に依る。
- **fixtureの数値**：fixtureは合成データで、数値は性能の証拠ではない。anomalyのfixture（4000行）は信号が弱く、試したIsolationForestのparamはどれも採用されなかった（現職維持）。forecastは`max_iter`5→300で採用された。
- **実Claude**：実Claudeでの実行はしていない。taskのverifyは`-m`の絞り込みなしで`tests/integration/test_experiment_loop.py`を走らせるので、`real_claude`のtestをこのfileに置くと費用が掛かる。別file（例：`tests/integration/test_experiment_loop_real.py`）が要るが、L01の`allowed_paths`の外である。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_experiment_loop.py`（scripted Claudeのみ、DVC trialは実際に走る）。

| scenario | test | 確かめること |
|---|---|---|
| L01-S1 | `test_hypotheses_are_falsifiable_and_bounded_by_the_contract` | 欠けた欄・最小効果0以下・未知の欄の拒否、反証条件の機械形、6ケースすべてのtunable paramが契約の`allowed_changes`にあること、人が決める値が表にないこと、上の拒否code（契約から許可を外した版を含む）、controllerが範囲外の提案3件をtrialの前に拒否すること（試行数の予約0、DVCのlogは現職の測定だけ、4件目の提案は求めない）、projectのparam・dvc.lock・workが不変（testが先にprojectの`dvc.lock`とwork（validate/split/features）を作り、digestで比べる。S2・S3の`[stagnation]`も同じ） |
| L01-S2 | `test_trials_run_and_decisions_follow_stored_metrics[anomaly, forecast]` | 予約→`trial_started`→結果の順、DVCで`train`・`predict_dev`が走ったこと、workspaceの`dvc.lock`、MLflowの根拠run、要求とsessionの使用量（試行2、USD 0.06）、記録した指標・現職の指標・差分を、testがsklearn／numpyで保存予測とprojectのdev splitから独立に計算した値と照合、CIが点推定を含むこと、採否をtest自身の判定（自前のbootstrap：anomalyは行、forecastは日の単純な再標本、別seed。明確な場合だけを数え、どのtrialも明確であることを要求）と照合、trial 2が改善しなかったこと（独立に確認）と「改善した」というClaudeの主張の否定（条件なしで要求）、各trialの実行codeのdigestが固定値・workspaceの写しと一致すること、forecastの採用・`refuted`・`frozen`のspec（digest、差分、根拠、実行code、source snapshot、`uv.lock`）、要求の状態、台帳に行単位のlistがないこと、promptと台帳にdevのrow idがないこと |
| L01-S3 | `test_no_improvement_keeps_the_incumbent_and_limits_stop_the_loop[stagnation, limits]` | 改善なし3回で`kept`（exit 0、4件目の提案を求めない、要求`Stopped`、報告file、specなし）。試行上限1で停止。DVC実行中のkill switchでtrialの子を止め、flag中は何も動かず、解除後に同じtrialの新しいattemptで続ける。Claude呼出し中（60秒sleep）のkill switchで20秒以内に止まり、提案は残らない。推定USDの上限で2回目の呼出しをしない。費用不明で以後の有料呼出しを拒否する |
| L01-S4 | `test_resume_replays_stored_proposals_and_separates_retry_from_rerun` | 3つのcrash点で死んだprocessの後、新しいprocessが台帳から再開する。保存した答え・提案を再生し、Claudeを呼び直さない（呼出し4回）。DVC実行中に死んだtrialの失われたattemptを一時障害として同じtrialの2回目にする（`retry`、試行数は増えない、失われたholdは課金）。seed違いは`rerun_of`付きの新しいtrial、同じparamは`already_tested`。一時障害は3回で打ち切り、実装誤りはretryしない（`classify`と、障害を注入したrunner） |
| L01-S5 | `test_memory_index_finds_decisions_and_their_evidence` | case・仮説の文章・param path・同一性digest・結果・種類での検索。entryの採否・理由・指標・差分が台帳のdecisionと一致し、根拠run（MLflow、保存予測のdigest、`dvc.lock`のdigest）が解決できる。別processのCLI（`search`・`status`）が同じentryを返す |

| レビュー#1b・#1c・#2 | `test_review_crashes_between_effects_and_events_resume_cleanly` | `store.append`の直前で4回死ぬ（現職の`trial_admitted`の前、trial 1の`trial_admitted`の前、`running`への遷移の前、`decision`の後の遷移の前）。要求の上限は壁時計・CPU 3000秒で、1 trialのhold 1800秒は残りから計算し直すと変わる。新しいprocessが毎回続きから進み、最後は`proposer_done`で終わる。予約は2件だけで、どちらも精算済み（最初のholdを再使用）。trial 1は1回だけ走り、決定は1件、`already_tested`の拒否はない。試行数1、hash chainは正しい |
| レビュー#1a・#1・#4・low、再レビュー（孤児） | `test_review_step_errors_end_in_a_recorded_halt` | 10の400乗の整数は`out_of_range`で拒否され、loopは正常に終わる。runnerが例外を出すと`halted`（`step_error`、`errors.log`に記録）になり、走らなかったtrialは`not_run`、そのholdは解放（試行数0）、要求は`Stopped`。同じ要求の再実行は`request_state`で拒否され、新しい要求は進む。CPUのholdを100秒超えたrunは`over_hold`に記録され、次の提案の前に`budget`（`over_limit`）で止まる。改ざんしたhash chainの上では`ledger_chain_broken`で拒否し、eventを1件も足さない。開始時刻のない、または開始時刻の違うpidには`stop_group`がsignalを送らない。失われたClaude呼出しの回復でも、開始時刻のない子は止めずに`identity_unverified`と記録し、holdは課金する |
| レビュー#3、再レビュー#2・#3 | `test_review_executed_code_is_the_pinned_code` | 子processが`mlops_factory`をworkspaceの写しからimportする。`created.executed_code`と`trial_started`のdigestが一致する。trial 1の後に一覧の外を編集しても（`serving/UNRELATED_NOTE.txt`、`serving/app.py`）trial 2は固定した写しで走る。trial 2の後にin-processのcode（`evaluation/gate.py`）を変えると、次のstepの前に`protected_changed`（`in_process_code`）で止まり、trial 3は認められない。同じparamで別codeのloopの現職測定はrun cacheから戻らず、`train`が走る。trial中にworkspaceの写しを変えると、出力を使わず`checkpoint_tampered`。`clean`は、終わった3 loopのworkspaceと、開いたloopが要らないcache（最初のcodeのもの）を消し、開いたloopのcacheと保存した予測は残す。保存量の上限（1 byte）では、workspaceを作る前に`storage_cap`で止まる |
| 再レビュー#1 | `test_review_test_hook_is_gated_and_never_frozen` | 変数なしの`code_root`は`test_hook_refused`で、eventは1件も書かれない。CLIに`--code-root`はなく、exit 2（No such option）になる。変数ありではCLIが受け付ける。forecastで本当に改善したtrial（`max_iter`5→300、`adopted`）でも、hookのloopは`frozen`にならず`halted`（`test_hook_not_frozen`）になり、specはなく、要求は`Stopped`。hookで開いたloopは、変数とhookなしでは再開を拒否する |
| レビュー#4 | `test_review_cpu_hold_is_enforced_during_the_trial` | 親が終わってsessionに残った孫がCPUを使い続けても、hold（1.5秒）を超えた時点でsession全体を止める（15秒以内、孫は消える）。leaderの後に残ったprocessは止めて数える |

### 実行記録（2026-11-16）

| 回 | 内容 | 結果 |
|---|---|---|
| 1 | S1単独 | 1 passed（11.2秒） |
| 2 | S2（2件、`-n 2`） | 2 failed：`stop`の答えに付いた主張を照合していなかった。`_check`で、答えの種類より先に主張を照合するよう修正 |
| 3 | S2再実行 | 2 passed（34.6秒） |
| 4 | S3（`-n 2`）、S4、S5を個別に | すべてpassed（31.2秒、52.6秒、27.3秒） |
| 5 | 全7件、`-n 4` | exit 0、7 passed、wall 81秒 |
| 6 | Claudeの答えを`claude_result`に保存して再生、S4を3つのcrash点へ拡張した後の全7件、`-n 4` | exit 0、7 passed、wall 77秒（最長は`[limits]`の46.6秒） |
| 7 | レビュー修正後の全11件、`-n 4` | exit 1、3 failed（`MigrationError`：F01が実行中に`0010_feedback.sql`を変えた。L01の欠陥ではない）、8 passed、wall 99秒 |
| 8 | 同じ（負荷平均21） | exit 1、4 failed（`MigrationError`：0009・0010の同時編集）、7 passed、wall 203秒。失敗した4件だけの再実行は4 passed（247秒、負荷平均21） |
| 9 | 同じ（負荷平均19） | exit 1、1 failed（`test_review_step_errors…`：holdの四捨五入で現職を測定できず停止。上の「追加」の欠陥）、10 passed、wall 142秒 |
| 10 | holdの切り捨てと回帰検査の追加後、mutation M1〜M12の通し実行の後の全11件、`-n 4`（負荷平均12〜15） | exit 0、11 passed、wall 117秒（pytest表示115.9秒、最長は`[limits]`の59.0秒）。実行の前後で3 fileのSHA-256は同じ |
| 11 | 再レビュー修正後 | 変えた6件の部分実行で1 failed（`test_review_step_errors…`。testの誤り：kill switchを立てたまま、test自身が予約しようとした）、5 passed。testを直した後の全12件（`-n 4`、負荷平均4〜5）：exit 0、12 passed、wall 65秒 |
| 12 | mutation M1〜M12・N1〜N7の通し実行（他のprocessなし） | 19件すべて失敗（上の理由）。N4は旧logicを正確に戻して再実行した。実行の前後で10 fileのSHA-256は同じ |
| 13 | 最終版の全12件、`-n 4`（負荷平均4〜6） | exit 0、12 passed、wall 67秒。workspaceのdocstringを直した後にもう一度：exit 0、12 passed、wall 63秒（pytest表示62.7秒、最長は`test_review_executed_code…`の30.9秒）。実行の前後でSHA-256は同じ |

`uv run --frozen ruff check`・`ruff format`（package・test）と、`uv run --frozen mypy src/mlops_factory/loops/experiment`はエラーなし（最終版で再確認）。

## レビュー修正（2026-11-16）

reviewerの再現script（`scratchpad/l01/probe.py`：狙ったappendの直前で`store.append`に例外を出させる）と指摘に対し、L01の範囲内で次のように直した。

| # | 指摘 | 修正 | 回帰検査（`tests/integration/test_experiment_loop.py::…`） |
|---|---|---|---|
| 1a | 巨大な整数（float範囲外）の提案で`math.isfinite(float())`が`OverflowError`になり、保存した提案の再生のたびに落ちる | `Tunable.problem`：絶対値が2の53乗を超える整数は`out_of_range` | `test_review_step_errors_end_in_a_recorded_halt` |
| 1b | `decision`の後、`proposing`への遷移の前に死ぬと、再開時に比べるtrialがなく、毎回assertで落ちる | foldが最後の遷移のdetailを持ち、`comparing`は遷移のdetailのtrialを比べる。決定が既にあれば遷移だけを書く | `test_review_crashes_between_effects_and_events_resume_cleanly` |
| 1c | 予約の後、eventの前に死ぬと、再開時に残り（宙に浮いたholdを引いた額）からholdを計算し直し、冪等keyの衝突で毎回落ちる | 予約は、冪等keyで既にある予約を探して使う（trialのattempt、Claude呼出しの2つの予約） | 同上 |
| 1（全般） | stepの例外で、開いたまま回復できないloopが残る（新しいloopも作れない） | `_drive`がstep内の例外を受け、`halted`（`step_error`、型と状態、tracebackは`errors.log`）で終える。leaseを失った場合は何も書かない | `test_review_step_errors_end_in_a_recorded_halt` |
| 2 | `attempt_reserved`の後、`running`への遷移の前に死ぬと、admitted trialが走らず、予約は`reserved`のまま残る。同じparamは`already_tested`で拒否される | `proposing`・`checking`は、完了していないadmitted trialがあれば先に`running`へ進み、その予約で走らせる。終了時に残った予約を精算または解放する。走らなかったtrialは`not_run`。`already_tested`は結果のあるtrialだけを数える | `test_review_crashes_between_effects_and_events_resume_cleanly`、`test_review_step_errors_end_in_a_recorded_halt` |
| 3 | 根拠runが、実行したcodeを示さない（stageはeditable installの生きた`src/`をimportし、DVCは写した`src/`をhashする。srcは固定されず、specにsource snapshotがない） | 実行するpackageを写してworkspaceの`PYTHONPATH`にし、子processのimport先を確かめる。`executed_code`・`uv.lock`・source snapshotを作成時に固定し、trialとspecに記録し、途中の変更で止まる。DVCのcacheをcodeごとに分ける | `test_review_executed_code_is_the_pinned_code`、S2（spec・digest） |
| 4 | CPUの予算をtrialの後にしか確かめない（holdは壁時計と同じ、実行中は壁時計だけ、精算は任意の額） | `workspace.bounded`がsession全体（親が変わった孫を含む）のCPUを実行中に数え、holdを超えたら止める。holdの超過は`over_hold`に明示し、要求の上限を超えたら`budget`（`over_limit`）で止まる | `test_review_cpu_hold_is_enforced_during_the_trial`、`test_review_step_errors_end_in_a_recorded_halt` |
| 6 | testが不変条件でなく実装を確かめていた（`project_state`は`dvc.lock`の有無だけで、fixtureにはどちらもない。S2の採否の照合は同語反復。anomalyの主張の否定は条件付き） | projectの`dvc.lock`とworkを先に作りdigestで比べる。採否は、test自身の値と自前のbootstrapによる独立の判定と照合する（どのtrialも明確な場合であることを要求）。trial 2が改善しなかったことを独立に確かめたうえで、主張の否定を条件なしで要求する | S1・S2・S3 |
| 追加（全件実行で発見） | holdを「残り」の四捨五入にしていたので、切り上がると使用量＋holdが上限をわずかに超え、W03が予約を拒否して`budget`で止まった（例：残り58.9996秒→59.000、0.4ミリ秒の超過。全件実行で一度、CPU 60秒の要求で起きた） | holdは「残り」の切り捨て（壁時計・CPUは小数3桁、推定USDは6桁） | `test_review_step_errors_end_in_a_recorded_halt`（先に1.0004秒を使った要求。切り捨てなら58.999で現職を測定できる） |
| low | `verify_chain`の結果を報告するだけだった | 実行の初めにhash chainを検査し、壊れていれば何も書かずに拒否する | `test_review_step_errors_end_in_a_recorded_halt` |

指摘でないが記録するもの：受入fileのsymlinkは、validate stageがsplit manifestの全fileのdigestを取るためにある。paramで読む場所は変えられず、提案者にtoolはない（「trialの作業領域」に記した）。

### 回帰検査が古い挙動を捕まえることの確認（mutation）

修正を1つずつ元に戻し、対応する検査を走らせた（`scratchpad/l01-impl/mutate.py`）。

| mutation | 戻した修正 | 結果 |
|---|---|---|
| M1 | 予約を冪等keyで探さない | 失敗（再開が衝突し、次のcrash点まで進まない） |
| M2 | `comparing`がopenなtrialを比べる（旧） | 失敗（`halted`になる） |
| M3 | admitted trialを`running`へ戻さない | 失敗（次のcrash点まで進まない） |
| M4 | 整数の大きさを確かめない | 失敗（`OverflowError`） |
| M5 | stepの例外を受けない | 失敗（`RuntimeError`がrunの外へ出る） |
| M6 | hash chainを確かめない | 失敗（改ざんした台帳の上で`kept`まで進む） |
| M7 | 使用量の上限超過で止まらない | 失敗（`over_limit`がない） |
| M8 | DVCのcacheをcodeで分けない | 失敗（別codeの現職測定がrun cacheから戻り、`train`が走らない） |
| M9 | `PYTHONPATH`をworkspaceにしない | 失敗（stageが生きた`src/`をimportする） |
| M10 | 実行中にCPUを強制しない | 失敗（`cpu_exceeded`にならない） |
| M11 | trialのparamをprojectにも書く | 失敗（projectの`params.yaml`のdigestが変わる） |
| M12 | holdを四捨五入に戻す | 失敗（先に1.0004秒を使った要求で現職を測定できず、`halted`） |

最初の実行では、M6が他taskの同時編集（migration 0009の変更）で別の理由で失敗した。M8は、cache directoryの比較（実装の確認）で失敗したので、振る舞い（`train`が走ること）を先に確かめるよう検査を直した。その後、他のprocessがいないことを確かめてM1〜M12を通しで再実行し、12件すべてが上の理由で失敗することを確かめた（各検査は修正版では成功する）。

### 並列開発中の事故（記録）

- scratchpadの`mutate.py`という名前が他の実装役（F01）と衝突し、19:42:40〜19:42:55にL01の`controller.py`へM1が適用されて戻された。
- S06の実装役が同じscriptの写し（`mutate5.py`）を19:48〜19:50に実行し、M1〜M5を適用して戻した。その戻しは、私がM6を確かめていた間に読んだ写しを書き戻したので、`controller.py`にM6（`bad = []`）が残った。
- 確認したこと：
  - 全mutationの対象文字列が修正版のまま、mutationの文字列がないことを確かめ、M6の1行を戻した。
  - 参照copyを`scratchpad/l01-impl/ref/`に残した（当時のcontrollerのhashは`162effa617af`。以後の修正で変わった。最終版は下の表）。
  - 以後の全件実行の前後で、hashが一致することを確かめた。
- 以後のscratch scriptは`scratchpad/l01-impl/`に置く。
- 最終版（再レビュー修正の後、最後の編集の後）のSHA-256の先頭12桁。最後の2回の全件実行の前後で同じだった。

| file | SHA-256（先頭12桁） |
|---|---|
| `loops/experiment/controller.py` | `45500a68b299` |
| `loops/experiment/workspace.py` | `4751b48863d7` |
| `loops/experiment/scope.py` | `587d7f6d7e85` |
| `loops/experiment/store.py` | `81ddf492dc0a` |
| `loops/experiment/cli.py` | `92b58773ab11` |
| `loops/experiment/devcompare.py` | `9a97c0c58363` |
| `loops/experiment/hypothesis.py` | `c5d786cdce93` |
| `loops/experiment/memory.py` | `285541a29f6a` |
| `loops/experiment/proposers.py` | `259e716cc1fb` |
| `loops/experiment/__init__.py` | `b27cdfaa141d` |
| `tests/integration/test_experiment_loop.py` | `476cbcbe099b` |

## 再レビュー修正（2026-11-16）

再レビュー（`scratchpad/l01/probe2.py`）は、前回の指摘1a・1b・1c・2・3・4と、halted時の予約の漏れがないことを確かめた。そのうえで、修正が持ち込んだ問題を指摘した。

| # | 指摘 | 修正 | 回帰検査 |
|---|---|---|---|
| 1 | `--code-root`のtest hookがtestの外でも使えた。変えたpackageで走ったloopが`kept`になり、改善すれば`frozen`になりえた。specにcode rootがなく、project側のsourceと比べる手段もない | `FACTORY_EXPERIMENT_TEST_HOOKS=1`のときだけ受け付け、それ以外は何も書かずに拒否する。CLIの`--code-root`は、その変数があるときだけ定義する。hookのloopはfreezeしない（`halted`、`test_hook_not_frozen`）。変数とhookなしの再開も拒否する。specに`code_root`を記録する | `test_review_test_hook_is_gated_and_never_frozen`、S2（specの`code_root`） |
| 2 | 生きたpackage全体を固定したので、無関係な編集（`serving/`への`.txt`）でもloopが止まり、実行中のholdの課金と、現職の再学習（cacheはcodeごと）が起きた | 各stepで比べるのは、controllerがこのprocessで動かす`.py`（`IN_PROCESS_CODE`とcaseの評価用module）だけにする。trialは固定した写しを走らせ、各trialの前後に確かめる。specの`executed_code`を、R02のfreezeが生きた木と比べる（その検査はR02の側で、未実装） | `test_review_executed_code_is_the_pinned_code` |
| 3 | DVCのcacheがcodeの版ごとに溜まる（`clean`はworkspaceだけを消した） | `clean`（leaseを取る）が、開いたloopの`executed_code`以外のcacheを消す。開始時とtrialを認める前に、`.factory`全体（cacheを含む）を保存量の上限と比べる | `test_review_executed_code_is_the_pinned_code` |
| 4 | ADRのcontroller.pyのhashが古い | 最後の編集の後に更新した（下） | — |
| 理論上 | 開始時刻のないClaudeの子を、身元を確かめずに止めていた | `stop_group`は、記録した開始時刻と一致するときだけsignalを送る。回復では`identity_unverified`と記録する | `test_review_step_errors_end_in_a_recorded_halt` |

あわせて、workspaceのDVC設定を直接書くようにした（DVCの5回の起動をなくす）。testの所要時間を約2分以内に保つためである。

### 回帰検査が古い挙動を捕まえることの確認（mutation N1〜N7）

| mutation | 戻した修正 | 結果 |
|---|---|---|
| N1 | `code_root`を変数なしでも受け付ける | 失敗（変数なしで`created`が書かれる） |
| N2 | hookのloopも`frozen`にする | 失敗（hookのloopが`frozen`になる） |
| N3 | 生きたpackage全体を固定する（旧） | 失敗（一覧の外の編集でtrial 2の前に止まる） |
| N4 | 開始時刻なしでも`stop_group`がsignalを送る（旧） | 失敗（開始時刻なしの`stop_group`がsignalを送る。最初の版のmutationは旧logicを正しく再現していなかった（`TypeError`）ので、旧logicそのものに直して再実行した） |
| N5 | `clean`がcacheを消さない（旧） | 失敗（最初のcodeのcacheが残る） |
| N6 | 保存量の上限を確かめない | 失敗（1 byteの上限で止まらない） |
| N7 | CLIに`--code-root`を常に置く（旧） | 失敗（変数なしのCLIが`--code-root`を受け、exit 64になる。2ではない） |

同じ通し実行で、前回のM1〜M12も再び確かめた（結果は実行記録）。

## 共有ファイルへの変更（主セッションが統合する）

1. `src/mlops_factory/cli/main.py`：他のsub-appと同じ形で、次の2行を足す。

```python
from mlops_factory.loops.experiment.cli import experiment_app  # noqa: E402  (heavy imports are deferred inside)
app.add_typer(experiment_app, name="experiment")
```

2. `contracts/registry.py`の`LAZY_MODELS`：L01はpydantic modelを1つ足した（`factory.experiment.hypothesis/v1`、`mlops_factory.loops.experiment.hypothesis:ExperimentHypothesis`）。schemaとして書き出すなら、`"factory.experiment.hypothesis/v1": "mlops_factory.loops.experiment.hypothesis:ExperimentHypothesis"`を追加する。L01自身は登録を必要としない。候補spec（`factory.experiment.frozen/v1`）と結果（`factory.experiment.result/v1`）はcanonical JSONの記録で、modelは持たない。
3. policy・予算：変更不要。
