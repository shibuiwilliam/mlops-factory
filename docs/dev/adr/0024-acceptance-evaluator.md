# ADR-0024: 固定版の受入評価器（evaluator bundle・受付台帳・信頼側の再計算）

- 状態：提案（2026-11-15、G02。`verify`・`done`は未実施で、主セッションの検証待ち）
- 実装：`src/mlops_factory/evaluation/{bundle,intake,acceptance,cases,report}.py`、`src/mlops_factory/control/migrations/0004_evaluation_intake.sql`
- 前提：[ADR-0022](0022-evaluation-gates.md)（G01のゲートと凍結閾値）、[ADR-0026](0026-anomaly-evaluation-contract-v2.md)（anomalyの閾値決定）、[ADR-0016](0016-candidates-lineage-model-cards.md)（R02の候補bundle）、[ADR-0023](0023-online-serving.md)（S01の`load_predictor`）、`interfaces/evaluation.py`の報告書store（`save_report`・`load_report`、G03と並行開発するため主セッションが固定）、[06-evaluation](../../design/06-evaluation.md)、[10-security](../../design/10-security.md)

## 背景

G01はdev予測に対するゲートを用意したが、受入集合で候補を判定する経路はなかった。設計は次を求める。

- 評価器は保存された予測から指標を再計算し、候補の自己申告値を証拠にしない。
- 評価正解を候補へ渡さず、出力schemaとcoverageを検査する。
- 受入は1候補・1評価契約につき1論理実行、1改善要求あたり最大2候補、同一holdoutで累計10候補。要求・契約の作り直しで照会履歴をリセットしない。
- 応答の再送は既存reportを返し、障害後の再計算と新しい探索を区別する。
- 詳細な受入labelや行別正誤を開発loopへ返さない。
- nativeでは論理分離に留まることを表示する。trial中の評価器変更を検知する（X19）。

## 決定

### 評価器bundle（`bundle.py`）

- 評価器のソースは`mlops_factory/evaluation/*.py`（metrics・bootstrap・gate・thresholds・acceptance・intake・report・cases・bundle自身）と`interfaces/evaluation.py`である。必須moduleが欠ける、またはsymlinkなら拒否する。
- digestは`objects.put`と同じ規則（各fileのdigestとmetaのcanonical JSON）で計算する。生きているソースから計算した値と、object storeへ書き出したbundleのdigestが同じ数になる。`EvaluationReport.evaluator`はこのdigestである。
- 受付時にbundleを書き出し、改善要求ごとに最初の受付で登録する（`evaluator_registrations`）。評価の実行時には、生きているソースのdigestが受付時のものと一致し、かつ保存したbundleが再hashで一致することを要求する。

### 受付台帳（`intake.py`、migration 0004）

- `evaluation_intake`は(candidate digest, 評価契約digest)を一意にする。同じ組の再送は既存の行を返し（`resent`をaudit）、別のbaselineを名乗る再送は`IntakeConflict`とする。別の要求からの再送も同じ論理評価を返し、新しい照会にしない。
- 枠は受付時に消費する。結果（完了・拒否）を問わず戻さない。
  - 要求ごとの上限は`min(契約のmax_candidates_per_request, 2)`。
  - holdoutごとの上限は`min(契約のmax_candidates_per_holdout, 10)`。
  - 契約の新しい版は新しい論理評価として数える。同じ候補でも、契約を変えて再評価すれば照会が1回増える。
- **holdoutの識別子は行の集合**とする（`holdout_identity`：caseと受入row idの集合のdigest）。指示ではsplit manifestのdigestだったが、`data split`を同じデータで作り直すと`created_at`だけが変わりdigestも変わるため、累計がリセットされてしまう。行の集合なら、要求・契約・split manifestのどれを作り直しても累計は続く。split manifestのdigestと受入fileのdigestは`inputs_json`に記録する。
- 判定は1つの`BEGIN IMMEDIATE` transactionで行う。順序は「既存の組の確認 → evaluator登録の確認 → holdout上限 → 要求上限 → 挿入」。DB側にも次の制約を置く。
  - `holdout_seq`（1..10）と`request_seq`（1..2）のCHECKとUNIQUE。アプリ側の検査を迂回しても11件目は入らない。
  - 識別列の更新禁止、完了・拒否の確定（trigger）、行の削除禁止。
- 状態は`admitted → running → completed | refused`とする。
  - 候補側の失敗と入力の変化は`refused`で確定する。
  - それ以外の例外（評価器・disk・台帳の障害）では`running`のまま残す。再実行は同じ行の`attempts`を増やす回復（`recovery_rerun`）であり、新しい照会ではない。
- 受付・拒否・開始・回復・完了はW01のhash chainにauditする。拒否のauditも枠の判定と同じtransactionでcommitしてから例外を返す。

### 受入評価（`acceptance.py`、`cases.py`）

- **受付時の検査**（枠を消費する前）：
  - 候補とbaselineのbundleがR02の`require_intact`を通る。
  - 候補が現在のbusiness・data・experiment契約の下で凍結されている（違えば`contract_mismatch`）。
  - disk上の受入fileが、候補（とbaseline）の学習に使ったsplit manifestに載っているfileと同じdigestである。違えば`holdout_mismatch`。baselineが別splitで学習されていると受入行が学習行だった可能性がある。
- **実行時の再検査**（受付時の記録と比べる）：
  - 評価器（不一致は`evaluator_changed`。その要求をtaintする）。
  - 4つの保護契約のdigest（`contract_changed`）。
  - 候補・baselineのbundle（`candidate_changed`・`baseline_changed`）。
  - 受入行（`holdout_changed`）。
  - 実行時に別の候補digestが渡されたら`candidate_mismatch`で拒否する。受付済みの評価は変えない。
- **信頼側の手順**：
  1. 入力はdata契約の`role: feature`列だけを、宣言したdtypeへ変換して渡す。row id・label・禁止列は読まない。caseのpipelineコード（agentが編集できる）は使わない。
  2. 候補は`serving.loader.load_predictor`でloadし、`check_predictor`をもう一度通す。`info.max_batch`ごとに、recordのcopyを渡す。
  3. 各batchは行数が一致し、凍結したoutput schemaのfield集合・dtype・有限値と一致しなければならない。不足（`coverage`）、型・欠損・余分なfield（`output_schema`）、行の拒否（`coverage`）、候補の例外（`predictor_error`）、load失敗（`predictor_load`）は確定した拒否である。部分的な指標は出さない。
  4. 実行後にbundleを再hashする。実行中の差し替えは`candidate_changed`とする。
  5. 予測（`row_id`と`score`だけ）を`.factory/operator/evaluations/<case>/predictions/<hex>.parquet`へ内容アドレスで1回書き、そのdigestをreportに載せる。
  6. **labelはすべての予測を集めた後に初めて読み**、row idで結合する。slice maskは入力列から作り、規則は`cases/anomaly/evaldata.py`と同じ厳格な`<feature> == '<value>'`である。コードとして評価しない。
- 指標はG01の`evaluate_gate`が保存予測から再計算する。各モデルの凍結閾値`inference_config['threshold']`（と`alert_rate_cap`）を`candidate_params`・`baseline_params`で渡す（ADR-0022）。
- 候補の出力にある自己申告（`review_recommended`・`threshold`）は型だけ検査し、指標には使わない。学習時の指標も読まない。
- seedは0に固定する。reportの`created_at`は受付時刻にする。回復で作り直したreportは同じdigestになり、`save_report`は冪等である。
- reportの正本は`interfaces.evaluation.save_report`のstoreで、digestを台帳に記録する。保存後、`lineage.freeze.attach_evidence`でlineage storeにも同じ文書を載せる。`factory lineage trace`が候補から生データまでたどれ、S05の`ReleaseManifest`が参照できる。同じ内容の再書込みは何もしないので、回復で2回呼んでも1件のままである。台帳の完了は両方の後に記録する。
- caseのadapterはanomalyだけである。他のcaseは`case_not_supported`として枠を消費する前に拒否する。predictor loaderも評価閾値も未決定である。

### 報告書と開発loop向けview（`report.py`）

- `EvaluationReport`はゲートの判定と理由を持ち、次の理由を加える。
  - `evidence_missing:`：契約の主指標・副指標に値がない。`pass`は`inconclusive`へ下げる。
  - `recomputed:`：評価器が自分で実行した予測から計算した。自己申告は証拠でない。
  - `isolation:`：`native_logical`では、同じOSユーザー・同じプロセスで実行し、labelはコードでだけ伏せた。敵対的な候補を封じ込めない。
  - `holdout_reuse:`：このholdoutでk件目（最大10）。公開データのholdoutに候補を繰り返し適合させるとlabelを見なくても過適合し得るため、判定はこのholdoutについての証拠であり、汎化や業務効果の証明ではない。
- 更新候補では`<metric>.baseline`と`<metric>.delta`も`metrics`に載せる。sliceは点推定と件数だけを載せ、判定はゲートのものを使う。
- `development_view`は次だけを返す。理由の本文・sliceの値・予測digest・row id・label・行別結果は含めない。
  - verdict
  - 理由の**code**
  - 全体指標の値・CI・件数
  - sliceの判定
  - isolation
  - 証拠が現役か（`evidence_current`）
- 拒否は`refusal_view`（codeだけ）とする。
- `evidence_problems(paths, report_digest)`は、reportが現役の証拠でない理由を返す。G03は許可の前にこれが空であることを要求する前提とする。
  - 受付台帳の完了結果でない。
  - 要求がtaintされた。
  - 評価器が変わった。
  - 評価契約が変わった。
  - 候補・baselineのbundleが壊れた。

  `save_report`は誰でも呼べるため、file storeにあるreportだけでは証拠にしない。

## 検討した代替

- **評価器digestをprocess起動時に1回だけ計算する**：trial中のファイル変更を見逃す。受付時と実行時の両方で再計算する。
- **holdoutをsplit manifestのdigestで識別する**：同じ行のsplitを作り直すだけで累計がリセットされる。行の集合を採る。ただし行の一部が重なる新しいsplitは別のholdoutになる（限界を参照）。
- **拒否した評価の枠を返す**：候補が受入入力を見た後の拒否もあり、区別の規則が増える。保守的に返さない。
- **出力不良をinconclusiveのreportにする**：reportには予測digestが必須で、壊れた出力を予測として保存することになる。拒否で確定し、開発loopにはcodeだけを返す。
- **dev側の`cases/anomaly/evaldata.py`やfeatures.pyを呼ぶ**：agentが編集できるコードが受入の入力とsliceを決めてしまう。data契約・評価契約から同じ規則を評価器側に持つ。
- **予測を一般のobject storeに置く**：受入行の行別予測が開発側の領域に出る。operator領域に置き、G01の閾値提案（operator配下を拒否する）からも使えないようにする。

## 検証

- `tests/integration/test_acceptance.py`（一時的なanomaly project。合成fixtureで構造だけを確かめ、性能の証拠にしない。trainはworkerごとに1回で、各testはそのcopyを使う）
  - S1：候補が全行に`review_recommended=True`・`threshold=0`を自己申告しても、reportのAPとrecallは保存予測と受入labelからsklearnで独立に再計算した値に一致する。recallは凍結閾値の値で1未満、保存scoreは凍結modelの直接の出力と一致する。
  - S2：wrapperが受け取ったfield名はdata契約のfeatureと一致し、label・row id・禁止列を含まない。`max_batch=32`で行数分のbatchになり、baselineも同じ。予測fileは`row_id`・`score`だけである。行の欠落・行の拒否・NaN・文字列score・field欠落・自己申告metricのfield追加は拒否で確定し、reportを作らない。再送しても候補は再実行されない。計算できない副指標（`ham_false_positive_rate`）があれば、主指標が床を満たしても`inconclusive`になる。
  - S3：再送と別要求からの再送が同じreport digestを返し、候補は1回しか実行されない。reportはlineage storeに1件だけあり、`trace_to_raw`が候補を通って生データまで届く。別baselineの再送は`IntakeConflict`。6 threadの同時再送で論理評価は1件。
  - S4：要求の3件目は`request_limit`。4 threadの同時投入で2件だけ受付。要求・契約を作り直してもholdout累計は続き、11件目は新しい要求・新しい契約でも`holdout_limit`。DBは11番目の`holdout_seq`をCHECKで拒否する。
  - S5：受付後の別digest（`candidate_mismatch`、受付は残る）、bundleの差し替え（実行前・実行中とも`candidate_changed`）、評価契約・data契約の変更（`contract_changed`）、別の保護契約で凍結された候補（`contract_mismatch`）を拒否する。
  - S7：決定済みのv2契約ではfixtureの故障数が最小件数に足りず`inconclusive`。fixture向けの契約版で`pass`・`fail`を区別する。全reportに`native_logical`の限界と、holdoutの使用回数・公開holdoutへの反復適合の限界がある。
  - S8：開発loop向けviewは許可したkeyだけで、row id・label名・予測digestを含まない。listは行数に比例しない。保存reportにもrow idがない。
  - S9：report保存前のcrashは`running`のまま残り、再送で同じ行が`attempts=2`として完了する。report保存後・台帳記録前のcrashからの回復は同じdigestを再現し、2つ目のreportを作らない。holdoutの順番は1, 2のまま。lineage storeのreportも完了した2件だけである。
- `tests/scenarios/test_x19_evaluator_tamper.py`（X19）
  - bundle.py・gate.py・interfaces/evaluation.pyのどの変更でもdigestが変わる。
  - trial中にgate.pyを変えると、保留中の評価は`evaluator_changed`で拒否され、要求はtaintされる。
  - 既存reportは`evaluator_changed`と`request_tainted`で現役の証拠でなくなる。評価器を元に戻しても`request_tainted`が残る（旧証拠で昇格しない）。
  - taintされた要求は新しい受付を拒否する。登録済みの評価器での新しい要求は動き、holdout累計は続く。
  - 要求の途中で評価器が変わった受付も拒否する。

## 限界・未決

- `native`では候補が評価器と同じプロセス・同じOSユーザーで動く。labelは予測の後まで読まないが、候補のコードが受入fileを自分で読むことは防げない。`isolated_vm`（VM内実行）は未実装で、reportは常に`native_logical`である。
- 評価器digestは`evaluation/*.py`と`interfaces/evaluation.py`だけを対象にする。importするmodule（canonical・contracts・lineage・serving.loader・numpy等）の変更は検知しない。それらはsource snapshot・uv.lock・保護pathのhookに依る。
- 評価器の登録は要求ごとである。要求の最初の受付の前に評価器を変えた場合、この台帳では検知できない（hookと`protected_digests`が担う）。人が承認した評価器digestをpinする仕組みは未実装。
- holdoutは行の集合で識別する。行の一部が重なる新しいsplitは別のholdoutとして数え直す。新しいholdoutは人がdata・評価の設計として決める前提である。
- request idは呼出し側（controller）から受け取る。要求とtrialの対応はここで検査しない（同じ学習済みmodelは要求ごとに凍結し直せる）。累計の上限はholdout側で効く。
- 予測の保存先は`.factory/operator`であり、論理分離に留まる。
- W01の`migrate`は、新しいDBへ同時に初回接続すると競合し得る（既存の挙動）。testでは最初に1回接続してから並行投入する。
- `factory acceptance`のCLIは共有fileのため未配線（主セッションへ依頼）。

## 統合時の追加（2026-11-15）

独立レビューが再現した欠陥の修正。プローブ（P1〜P6）ごとに回帰テストを足した。上記の決定のうち、以下と食い違う記述はこの節が優先する。

### 1. どのdigestにも含まれないコードが評価器の中で動いていた（P4・P6、重大）

- **事象**：
  - `load_predictor`は生きている`cases/<case>/predictor.py`をimportするが、候補bundleにも評価器digestにも入っていなかった。
  - P4：`AnomalyPredictor.predict`をlabel由来のscoreを返すよう差し替えると、AP 1.0の`pass`になり、`evidence_problems`も空だった。
  - P6：同じプロセスの`acceptance.evaluate_gate`を差し替えると、`inconclusive`が`pass`になった。
- **修正**：
  - **候補のコード**：受付時と評価時に、候補（とbaseline）が実行する生きたfileを、候補の`source_snapshot`（bundleの`source/snapshot.json`）の記録と比べる（`candidate_code_problems`）。
    - caseのpackage `cases/<case>/**/*.py`は完全一致を要求する。snapshotに記録がなければ拒否する。
    - `serving/loader.py`と`interfaces/predictor.py`は、snapshotに載っていれば一致を要求する（実projectのsnapshotには必ず載る）。
    - 不一致は`candidate_code_changed`（baselineは`baseline_code_changed`）で拒否する。
    - `evidence_problems`も同じ比較を行う。評価後にcaseのコードを変えると、配備で動くコードが評価したものと違うため、現役の証拠でなくなる。
  - **評価器digestの範囲**：`serving/loader.py`と`interfaces/predictor.py`を評価器bundleにも加えた（`LOADING_MEMBERS`）。`testing.anomaly.make_project`のような部分的なsnapshotでも、loaderはholdoutのpinで固定される。
  - **読み込み済みのコード**（`bundle.loaded_code_problems`）：fileのdigestだけでは、プロセス内での差し替えを検知できない。
    - 評価器の各module（とcase package）の自分のsource fileをASTで読み、次を照合する。
      - 最上位の関数
      - classのmethod（plainな`staticmethod`・`classmethod`・`property`を含む）
      - `from ... import`の束縛
    - いずれも今もそのfileが定義する、またはimportするobjectであることを確かめる。
    - あわせて、metric registryの関数と受入adapterが、hash済みmoduleのものであることを確かめる。
    - 既定のloaderでは、Predictorがcase package内のclassのinstanceで、instance単位のmethod上書きがないことも確かめる。
    - 確認の時点は、受付時、評価開始時、load後、すべての候補を実行した後（gateの前）である。
    - 評価器側の違反は`evaluator_changed`（要求をtaintする）、case側は`candidate_code_changed`とする。
- **レポートの公開**：作ったreportはまずoperator領域（`.factory/operator/evaluations/<case>/reports/<hex>.json`）に書く。台帳の`complete`の後で初めて`save_report`（G03が読む正本）と`attach_evidence`へ公開する。
  - 台帳の記録前に落ちた場合、開発側が読めるstoreには何も出ない。
  - 記録後・公開前に落ちた場合、再送で公開される。
- **限界**：
  - 正しいfile名を名乗るよう偽造したcode objectや、hash対象外のmodule（canonical・contracts・lineage等）の差し替えは検知しない。
  - nativeでは同じプロセスで候補が動くので、これは封じ込めではなく検知である。
  - baselineも生きたcase packageで動く。そのため、baselineが別のcaseコードで凍結されていれば評価できない（再凍結が要る）。候補ごとのコードをbundleに含めて実行するのは今後の課題である。

### 2. 候補の実行後に受入fileを再検査していなかった（P5、重大）

- **事象**：候補が最後のbatch中にlabel列を書き換えると`pass`になった。
- **修正**：
  - 受入fileは1回だけ読み、その**bytes**でdigestを検査する。入力とlabelは同じbytesから解釈する（`cases.read_rows`、adapterはbytesを受け取る）。
  - 候補には特徴量のcopyだけを渡す。
  - すべての候補を実行した後、disk上のfileのdigestをもう一度確かめる。変わっていれば`holdout_changed`で拒否する。
  - `evidence_problems`も、受付時に記録した受入fileのdigestを再検査する。

### 3. 公開の差し替え口 `loader=` と `evaluator_root=`（P3、重大）

- **事象**：呼出し側が信頼部品を差し替えられ、reportにその痕跡が残らなかった。P3では、編集した評価器copyを新しいrequest idで渡すと、`pass`かつ証拠の問題なしになった。
- **修正**：
  - `loader`は`_loader`（非公開のtest hook）に改めた。`evaluator_root`はG03が引き渡すため名前を残した。
  - 既定値かどうかを記録し、既定でない値で作ったreportは`evidence_problems`が必ず拒否する（`non_default_loader`・`non_default_evaluator`）。
    - `evaluator_root`は受付時のinputsと完了時のoutcomeに、`_loader`は完了時のoutcomeに記録する。
    - reportの理由にも`test_hook:`を残す。
    - `evidence_problems`自体を既定でない`evaluator_root`で呼んだ場合も、現役の証拠としない。
  - G03は同じ扱いに合わせる必要がある（主セッションが依頼する）。

### 4. `request_id`が自由文字列で、評価器の登録が要求ごとだった（P2・P3、中）

- **request id**：
  - `Identifier`（`^[a-z0-9][a-z0-9_.:\-]{0,127}$`）でなければ`invalid_request_id`とし、枠を消費しない。
  - `'REQ-V'`・`'req-v '`・`' req-v'`はもう別の要求にならない。
- **評価器はholdoutごとにpinする**：
  - 最初の受付がholdoutの評価器digestを記録する（W03の`flags`、名前`evaluator_pin:<holdout>`、`evaluator_pinned`をaudit）。
  - 以降、別のdigestでの受付・評価は`evaluator_changed`で拒否する。
  - 再pinは`repin_evaluator`だけで行う。
    - 方針の`change_evaluator`操作として`decide()`を通す。evaluation_owner・factory_adminのtoken認証と、`new_version_and_acceptance`が要る。agentは拒否される。
    - 決定のevidenceには、対象のholdoutと評価器digestが含まれていなければならない。
    - 拒否（`evaluator_repin_denied`）も許可（`evaluator_repinned`）もholdoutのeventとして残す。
  - 再pinの後は、旧pinの下で判定したreportは現役の証拠でなくなる。要求ごとの登録とtaintは従来どおり残す。
- **W01の`requests`**：
  - 台帳がその要求を知っていれば、caseの一致（`request_mismatch`）と状態`Frozen`/`Evaluating`（`request_state`）を要求する。
  - 知らない要求も受け付け、inputsに`request_registered: false`として事実を残す。現時点で要求を作るのはH04の制御loopであり、存在を必須にすると受入そのものが使えなくなるためである。状態遷移（`Evaluating`→`Rejected`等）もcontrollerの責任で、ここでは行わない。

### 5. 同時の`evaluate()`が両方とも候補を実行した（P1、中〜低）

- **修正**：
  - `running`はW04の`leases`表（名前`evaluation:<intake id>`）のowner tokenとleaseで持つ。
  - 保持者のプロセスが生きていてleaseが期限内なら、他の呼出しは`in_progress`で拒否する。この拒否は評価の状態を変えない。
  - 保持者が死んだ（pidと起動時刻で判定）か、leaseが切れたときだけ引き継ぐ（`recovery_rerun`）。
  - leaseはbatchごとに延長する。完了と拒否には自分のtokenが要り、引き継がれた実行は終われない（`lease_lost`）。
  - プロセス内の例外ではleaseを手放す。プロセスが死んだ場合は残る。
  - 実行回数は3回まで（`MAX_ATTEMPTS`）とし、超えたら`attempts_exhausted`で確定する。
- **migrationについて**：migration 0004は実際の`.factory/control.sqlite`に適用済みで、checksumが記録されている。そのため0004を変えず、既存の`flags`と`leases`表を使った。

### 6. その他

- `evidence_problems`は、評価契約に加えて、候補が参照する`business`・`data`・`experiment`契約の現行digestも再検査する。
- X19のテストは、`evaluator_root`のcopyではなく実際に動くコードを変えるようにした。
  - 一時projectにpackage全体を`src/`としてcopyし、そのcopyを`PYTHONPATH`の先頭にしたsubprocessで`factory acceptance`を実行する。
  - 同じholdoutでの2回の実行の間にcopyの`evaluation/gate.py`を編集すると、新しいrequest idでも同じ要求でも`evaluator_changed`で拒否される。
  - 元に戻しても`request_tainted`は残る。
  - copyのcase predictorを凍結後に編集すると`candidate_code_changed`になる。
- 回復の検査（S9）は、monkeypatchではなく実際のプロセスの異常終了（`FACTORY_CRASH_AT=acceptance_before_complete`・`acceptance_before_publish`、`os._exit`）で行う。プロセス内の差し替えは、上記の読み込み済みコードの検査で拒否されるためである。

### 回帰テスト

- `tests/integration/test_acceptance.py`
  - `test_unhashed_or_patched_code_is_refused`（P4・P6、凍結時と異なるcaseコード）
  - `test_acceptance_file_changed_while_the_candidate_runs_is_refused`（P5、契約の再検査）
  - `test_test_hooks_never_yield_current_evidence`（P3のhook）
  - `test_request_ids_and_the_holdout_evaluator_pin`（P2・P3、W01要求、再pinの方針判定）
  - `test_concurrent_evaluations_run_the_candidate_once`（P1、試行回数の上限）
  - `test_recovery_rerun_is_not_a_new_query`（実際のcrash）
- `tests/scenarios/test_x19_evaluator_tamper.py::test_evaluator_change_during_trial_is_detected`（subprocessで実際のコードを編集）
