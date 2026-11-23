# ADR-0022: dev評価の指標・信頼区間・品質ゲートと閾値の提案

- 状態：提案（2026-11-15、G01。`verify`・`done`は未実施で、主セッションの検証待ち）
- 実装：`src/mlops_factory/evaluation/{metrics,bootstrap,gate,thresholds}.py`
- 前提：`src/mlops_factory/interfaces/evaluation.py`（`MetricFn`・`Estimate`・`Comparison`・`GateResult`。U01とpipelinedで並行開発するため先に固定、ADR-0014）、評価契約（C02、`contracts/cases/*/evaluation.yaml`）、[06-evaluation](../../design/06-evaluation.md)

## 背景

評価契約の主指標・副指標・slice・最小件数・CI法はC02で決まったが、`absolute_floor`・`min_improvement`・`non_inferiority_margin`とsliceの非劣性幅は`unknown`（owner：evaluation_owner、resolution_task：G01）のままである。設計は「閾値の数値は初回baselineの**dev**測定後、受入集合を開く前に固定する」「初回baseline配備には絶対下限、以降は現行版に対する比較」「点推定だけで昇格しない」「標本不足・class欠落・必須証拠欠損は`inconclusive`」を求める。G01は、これを判定できる指標library・CI・ゲートと、devだけから閾値の草案を作る手段を用意する。数値そのものは人が決める。

## 決定

### 指標（`metrics.py`）

- 6契約に現れる名前をそのままregistryのkeyにする：`average_precision`、`recall_at_alert_rate`、`recall_at_daily_review_cap`、`ham_false_positive_rate`、`mae`、`rmse`、`macro_f1`、`accuracy`、`recall_at_10`、`ndcg_at_10`、`catalog_coverage`。各`MetricDef`はtask kind・direction・必須parameterを持ち、契約のdirectionやケースのkindと食い違えばゲートは`GateError`で止まる。
- **定義できないときは`None`**（0にしない）：行なし、片方のclassしかない（AP）、陽性なし（recall系）、hamなし（誤検知率）、関連itemを持つ対象者なし（推薦）、宣言したclassに正解行がない・classが1つ（macro-F1）、予測に非有限値がある。正当に悪い結果（警報枠に陽性が入らない等）は`0.0`のまま区別する。parameterの不足・未知のparameter・行数の不一致・2値でないラベルは誤用として`MetricParamError`。
- Average Precisionは`average_precision_score`と同じ「異なる閾値ごとの(R_k − R_{k−1})·P_k」の和で、台形積分のPR-AUCではない。bootstrapで何千回も呼ぶため、sklearnを呼ばずnumpyで実装し、テストでsklearnとの一致を確かめる。
- 警報枠・日次レビュー枠は「scoreの上位k件」で、境界の同点は一様な乱択の期待値で按分する（枠を超えて警報しない、かつ決定的）。`recall_at_daily_review_cap`の日付は信頼側（split）から来るので、`y_true`を`(n, 2)`の`[label, day_code]`にする（ゲートは`GateInputs.days`から組み立てる）。予測側の列は`PREDICTION_COLUMNS`のまま。
- 推薦の`y_true`は対象者ごとの関連item集合、`y_pred`は順位付きlist。重複推薦は1回と数え、上位10件の異なるitemだけを使う。`catalog_coverage`は`catalog_size`を必須parameterにする。

### 信頼区間（`bootstrap.py`）

- 契約の`ci.method`ごとに標本化器を変える：`paired_bootstrap`は行のi.i.d.復元抽出、`cluster_bootstrap`は`cluster_key`の群単位、`block_bootstrap`は時間単位（`block: day`）の移動block（block長の既定はceil(U^(1/3))、U=単位数）。どれも**対**であり、候補とbaselineを同じ再標本で計算し、差（正＝良い向き）を再標本ごとに取る。CIはpercentile法、`level`・`resamples`は契約の値。
- 乱数は`numpy.random.default_rng([seed, crc32(label)])`だけから作る。同じ入力とseedなら同じCIになる。sliceは別のlabelで独立な系列を使う。
- 指標が定義できない再標本は数えて`Interval.undefined`に残す。その割合が`max_undefined_fraction`（既定1%）を超える、または全行での点推定が定義できないときは、区間の上下限を出さず理由を付ける（ゲートでは`metric_undefined`で`inconclusive`）。黙って除外して区間を狭めない。

### ゲート（`gate.py`、`evaluate_gate(contract, GateInputs, ...) -> GateResult`）

- **初回baseline**（`baseline is None`）は`absolute_floor`だけで判定する。maximizeではCI下限 ≥ floorでpass、CI上限 < floorでfail、それ以外は`inconclusive`。minimizeではfloorを「許容できる最悪値」とみなし、CI上限 ≤ floorでpass、CI下限 > floorでfail。比較用の閾値が未定でも判定できる。比較結果の`baseline`は`method="absolute_floor"`のEstimate、`delta`はfloorとの差（正＝floorより良い）で表す。
- **更新候補**は現行版との対比較だけで判定する。差のCI下限 > `min_improvement`でpass、差のCI上限 < −`non_inferiority_margin`でfail、それ以外は`inconclusive`。必須sliceは、差のCI上限 < −slice幅でfail、CI下限 > −slice幅で非劣性を確認（pass）、その間は`inconclusive`。全体がpassでも、必須sliceが1つでもfailならfail、pass以外ならinconclusive。更新候補には`absolute_floor`を使わない（passは現行版に対する厳密な改善を要求し、現行版は配備時にfloorを通っている）。
- **判定しない条件**（すべて`inconclusive`、理由は先頭のcodeで機械判別できる）：
  - `threshold_pending:` 判定に要る閾値が`Unknown`（初回：`absolute_floor`、更新：`min_improvement`・`non_inferiority_margin`・必須sliceの幅）。このときは推定値だけを報告し、判定理由（`improved:`等）を一切出さない。
  - `class_missing:` 陽性/陰性の欠落、多クラスで宣言classの欠落（`n_classes`を渡したとき）。
  - `min_samples:` 契約の`positives`/`negatives`（多クラスはclassごと）・`subjects`・`time_blocks`未満。
  - `evidence_missing:` cluster/block idがない、必須sliceのmaskがない、日付が要る指標で日付がない。
  - `metric_undefined:` 点推定が定義できない、未定義の再標本が多すぎる。
  - `ci_too_wide:` 判定に使う区間（初回は候補のCI、更新は差のCI）の幅が`max_ci_width`を超える。
  - slice側：`slice_too_small:`（sliceにも契約の`min_samples`を適用）、`slice_undefined:`、`slice_inconclusive:`。
- sliceのCIは多重性をBonferroniで扱い、水準を1 − (1 − level)/slice数にする。sliceの判定は更新候補だけ（slice幅は非劣性幅なので初回baselineには適用しない）。
- sliceで使う指標は主指標。ただしvisionのslice（`label == k`）では正解classが1つでmacro-F1が定義できないため、既定を`accuracy`（そのsliceではclass別Recallに等しい）にする（`DEFAULT_SLICE_METRIC`、引数で変更可）。
- 副指標は比較として報告するが判定しない（契約に副指標の幅がない）。必須parameter（`alert_rate`・`review_cap`・`threshold`・`catalog_size`）が渡されなければ`secondary_skipped:`として省く。

### 閾値の提案（`thresholds.py`）

- `propose_thresholds(contract, y_true, baseline, split=..., source=...)`は**devのbaseline予測だけ**から草案を作る。`split`が`acceptance`（契約の`acceptance_split`、大文字小文字を無視）なら拒否し、`dev`以外も拒否する。`source`のpathが`.factory/operator/`配下（symlinkを解決し、APFSに合わせてcase-fold）またはファイル名が`acceptance.*`なら拒否する（`ThresholdInputRefused`）。`read_dev_predictions`は同じ検査の後に`dev.parquet`だけを読み、`PREDICTION_COLUMNS`と`row_id`の一意性を確かめる。
- 草案の規則（契約のCI法・水準・再標本数でdev baselineをbootstrapし、se＝再標本の標準偏差、hw＝CI幅の半分）：
  - `absolute_floor`：maximizeはCI下限 − hw（minimizeはCI上限 + hw）、指標の値域でclip。受入集合がdevと同じ大きさで分布が変わらなければ、同等のbaselineは高い確率で通り、devより明らかに悪いものは通らない。
  - `min_improvement`と`non_inferiority_margin`：se（その大きさのdevで指標自体が揺れる幅より小さい改善を意味のある改善とみなさない）。
  - sliceの幅：slice上のse。`min_samples`に満たないsliceは提案せず（`None`）警告を残す。
  - 係数（`floor_halfwidths`・`se_multiplier`、既定1）は引数で変えられるが、どれも**evaluation_ownerが確認して決める草案**である。
- 草案は`write_threshold_draft`で`.factory/reports/evaluation/<case>/threshold-proposal-v<version>.json`へ書く（`status: draft`、`requires_confirmation_by: evaluation_owner`、契約digest、集計値のみ）。`contracts/`へは書かない。契約への記入は人が新しい版として行い、既存の証拠を書き換えない。

## 代替案

- **sklearnの指標をそのまま使う**：定義の一致は確かだが、未定義時に0や警告を返す（`zero_division`）ため`None`の規約と合わず、bootstrapでの呼出しコストも大きい。採らず、テストで一致だけ確かめる。
- **未定義の再標本を常に除外する**：区間が楽観的に狭くなり、少数classの不安定さが隠れる。数えて閾値を超えたら`inconclusive`にする。
- **更新候補にもabsolute_floorを課す**：床と比較幅の両方が決まるまで更新を判定できず、規則が重複する。passが現行版に対する厳密な改善を要求するので採らない。現行版がfloor検査を経ていない場合の扱いはG02/G03で確認する。
- **sliceを全体と同じ水準で検査する**：sliceの数だけ偶然のfailが増える。Bonferroniを採る（保守的で、検出力は下がる）。
- **閾値を固定の相対値（例：baselineの1%）にする**：dev件数による揺れを無視する。seとCI幅に基づく草案を出し、決定は人に残す。

## 検証

- `tests/unit/test_metrics.py`：6ケースの全指標を手計算値と比較（APの同点、警報枠の同点按分、日次枠が日別であること、NDCGの理想DCG、上位10件の打切り、macro-F1）、APとmacro-F1はsklearnとも一致。未定義は`None`、正当な0は`0.0`、誤用は例外。契約に出る全指標がregistryにありdirectionが一致。
- `tests/property/test_bootstrap.py`（hypothesis）：同じseedで同じ区間、3方式すべてで一定の差dが[d, d]として回復、候補とbaselineの入替えで差の区間が符号反転、cluster標本が群を丸ごと含む、移動blockが連続単位の列。固定例で、正解率85%対75%の差0.10が3方式のCIに入り0を含まない、群内で行が重複するとcluster CIが行単位より広い、未定義の再標本が数えられ閾値で区間が出なくなる。
- `tests/integration/test_quality_gate.py`：良化/悪化/不変がpass/fail/inconclusive（APとMAE、必須sliceの悪化はfail）、class欠落・最小件数・CI幅過大・slice不足・maskなし・cluster idなし・time block不足・多クラスのclass欠落がinconclusive、初回の床と更新の比較が互いの閾値なしで判定でき互いを代替しない、閾値提案がacceptance（名前・operator配下・symlink・大文字小文字・ファイル名）を拒否し`contracts/`を変えず草案を`.factory/reports`へ書く、6ケースの未確定契約ではどの判定理由も出さずinconclusive。

## 限界・未決

- （統合時の追加で解消）当初、評価契約にCI幅の上限の欄がなく、`max_ci_width`はゲートの引数だけだった。現在は`ci.max_width`を読む（下記）。
- sliceの`min_samples`が未設定なら全体と同じ`min_samples`を適用するため、anomalyの`type_h`のように陽性が少ないsliceは現行の件数では`slice_too_small`となり、更新候補は`inconclusive`になり得る。sliceごとの最小件数（`SliceSpec.min_samples`、統合時の追加）か`required: false`はevaluation_ownerの判断事項である。
- 閾値の草案の数値は、U01（anomaly）のdev baseline予測が統合された後に実データで作る。このADRの時点では合成データでしか計算していない。どの数値も契約へは記入していない。
- bootstrapのpercentile CIは小標本・境界付近（APが0や1に近い）で被覆が名目値を下回り得る。最小件数はその手続き上の下限であり、検出力の証明ではない。

## 統合時の追加（2026-11-15）

独立レビューで再現された欠陥の修正と、主セッションが追加した契約欄の配線。各項目に回帰テストを足した（`tests/unit/test_metrics.py`、`tests/integration/test_quality_gate.py`の末尾）。上記の決定のうち、以下と食い違う記述はこの節が優先する。

### レビューによる修正

1. **多クラスのラベルを黙って整数化しない**：予測・正解のclassラベルに`astype(int)`を使っていたため、NaNが0（x86では`INT64_MIN`）に、0.9が0になり、class 0の予測がすべてNaNのvision候補が初回・更新の両方で合格し得た。`class_labels`で検査し、非有限値は`None`（未定義、ゲートは`metric_undefined`で`inconclusive`）、整数でない数値や数値でない値は`MetricParamError`とする。2値ラベルと、ゲートの件数検査・日付付きtruthの組立てにも同じ検査を使う。
2. **多クラスのclass集合を推測しない**：`n_classes`がないとき観測ラベルからclassを決めていたため、class 9が欠けたまま合格し得た。多クラスでは主指標の`n_classes`を必須の証拠とし、ないときは`evidence_missing:`で`inconclusive`にする。`0..n_classes-1`の外のラベルは`GateError`。閾値の提案も`n_classes`なしでは作らない。
3. **devだけであることを名前以外でも確かめる**：`source`を必須にし（`None`は拒否）、存在する通常fileであることを要求する。次のいずれかに当たれば拒否する。
   - `acceptance`で始まるpath要素（case-fold。`acceptance.v2.parquet`や`.../acceptance/dev.parquet`）。
   - `.factory/operator/`の下にある（与えられたpathとsymlinkを解決したpathの両方で判定）。
   - `.factory/operator/`配下のfileと`(st_dev, st_ino)`が同じ（別名のhard link）。探す範囲は、渡された`FactoryPaths`のoperatorと、sourceの上位にある`.factory/operator`。
   
   `dev_row_ids`（`dev_row_ids_from_assignment`で`assignment.parquet`から作れる）を渡したときは、予測の`row_id`がすべてdev行であることを要求する。CLIは`dev_row_ids`を渡す前提。草案にはsourceのdigestと行照合の有無を記録する。
4. **草案の書込み先**：書込み先は常に`resolve()`し、解決後の`.factory/reports/evaluation`の下でなければ拒否する。`contracts/`の下も拒否する。`mkdir`の後にもう一度検査する。一時fileからの`os.replace`で置き換え、書込み先にあるsymlinkはたどらずに置き換える。`.factory/reports`・`reports/evaluation/<case>`・書込み先fileのいずれかが`contracts/`を指すsymlinkでも書かない。
5. **parameterの検査と`catalog_coverage`**：
   - `review_cap`・`alert_rate`・`threshold`・`n_classes`・`catalog_size`の非有限値は`MetricParamError`にする。
   - `catalog_coverage`では、推薦された異なるitemが`catalog_size`を超えたら`MetricParamError`にする。指標には件数しか渡らずcatalog外のitemを識別できないので、1を超える値を報告したり上限で切ったりして黙って隠すことはしない。itemごとのcatalog照合はG02の出力schema検査で行う。
6. **閾値はdevで決めて受入時に動かさない**（[06-evaluation](../../design/06-evaluation.md)「閾値・校正はdevで決め、受入時に動かさない」）：`recall_at_alert_rate`は評価対象の行で上位floor(alert_rate·n)件を選び直していた。これは評価集合で閾値を選び直すことに等しい。
   - `threshold`を渡したときは、候補に固定されたcut（U01は`inference_config`に保存し、predictorは`review_recommended = score >= threshold`）のrecallを返す。`alert_rate`は上限としてだけ使う。実際の警報率は`observed_alert_rate(y_pred, threshold)`で求め、ゲートは`note:`として上限と並べて報告する（上限超過を明示する）。
   - `threshold`なしの上位k件は**devの探索専用**であり、ゲートはそう注記する。
   - **受入評価（G02）は候補の固定済み`threshold`を必ず渡す**。
   - 候補とbaselineはそれぞれ自分の固定値を持つので、`evaluate_gate`の`candidate_params`・`baseline_params`（`metric_params`をモデルごとに上書き）と、`paired_interval`の`baseline_params`で別々に渡す。
- 判定を止める理由（`threshold_pending:`等）が1つでもあるときは、判定理由（`improved:`・`floor_met:`・`slice_regression:`等）を出さず、sliceの判定もすべて`inconclusive`にする（推定値は`comparisons`に残す）。

### 契約欄の配線

- `CISpec.max_width: PosFloat | Unknown | None = None`：初回は候補のCI、更新は差のCIについて、判定に使う区間の幅の上限。
  - `None`なら`max_ci_width`引数を使う（引数も`None`なら幅で止めない）。
  - 数値なら引数より優先する。
  - `Unknown`なら`threshold_pending: ci.max_width`で、初回・更新とも`inconclusive`にする。
- `SliceSpec.min_samples: MinSamples | None = None`：sliceの件数検査に使う。`None`なら契約全体の`min_samples`を使う。閾値の提案でも同じ。
- `contracts/cases/*/evaluation.yaml`ではどちらの欄も未設定のまま。evaluation_ownerが新しい契約版で記入する。
- 更新候補の判定には引き続き`absolute_floor`を使わない。これを課すかどうかは、上記「代替案」に記録したまま、evaluation_ownerの判断待ちとする。
