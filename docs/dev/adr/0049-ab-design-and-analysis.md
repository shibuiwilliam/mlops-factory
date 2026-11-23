# ADR-0049: A/Bの設計と解析（固定計画・安定割付・記録・必要標本・SRM・ITT・A/Aの校正）

- 状態：採用（2026-11-16、S06。2026-11-16に主セッションがS06のverify（終了0）とdoneを行った。証拠は[tasks/evidence/S06.json](../../../tasks/evidence/S06.json)）
- 実装：`src/mlops_factory/abtest/`（新規）
  - `plan.py`：`ABPlan`（`factory.abtest.plan/v1`）、`PlannedValue`、`Arm`、`PrimaryMetric`、`Guardrail`、`CASE_DESIGNS`、`make_plan`、`template_plan`、`required_for`
  - `assignment.py`：`bucket`・`buckets`・`arm_index`・`assign`、`AssignmentDecision`（`to_contract`で`Assignment`へ）、`UnknownSubject`
  - `stats.py`：`required_sample`（`SampleSize`）、`conversion_test`（pooled score検定と、それを反転したscore区間）、`mean_difference`（Welch）、`too_few_events`、`srm_test`
  - `store.py`：`ABStore`（注入できる時計とその検査、時刻のhigh-water mark、計画・run・割付・予測・exposure・outcome・解析の記録、固定したfinal）
  - `analysis.py`・`report.py`：`analyse`、`RecordSet`、`ABReport`（`factory.abtest.report/v1`）、`derive_reasons`、`decide`
  - `responder.py`：`SimulatedResponder`、`simulated_plan`、`simulate`・`write_replay`、`replay_many`（再生ごとに`analysis.analyse`を呼ぶ）
  - `cli.py`：`abtest_app`（`factory abtest template|sample-size|register|start|stop|analyse|replay-aa`）
  - `src/mlops_factory/control/migrations/0009_ab_experiments.sql`
- 検査：
  - `tests/property/test_abtest_properties.py`（S06-S1と追加4件）
  - `tests/integration/test_abtest.py`（S06-S1〜S5・S7と、追加3件）
  - `tests/scenarios/test_x11_ab_integrity.py`（S06-S6、X11の19件）
- 前提：[07-serving](../../design/07-serving.md)（A/Bの段落）、[ADR-0048](0048-m4-plan.md)（S06とS09の分割、migration番号）、[ADR-0025](0025-prediction-records.md)（推論記録と`Assignment`）、[ADR-0030](0030-blue-green-release.md)、[ADR-0038](0038-recommendation-adapter.md)、[ADR-0004](0004-contracts-and-canonical-json.md)
- 変更していないもの：共有interface（`interfaces/**`）、契約（`contracts/**`。`Assignment`もそのまま使う）、`serving/**`・`runtime/**`・`release/**`（routerとworkerはS09）、`cli/main.py`、依存。
- 主セッションへの依頼（共有file）：
  - `cli/main.py`に2行：`from mlops_factory.abtest.cli import abtest_app`と`app.add_typer(abtest_app, name="abtest")`
  - `contracts/registry.py`の`LAZY_MODELS`に2件：`"factory.abtest.plan/v1": "mlops_factory.abtest.plan:ABPlan"`、`"factory.abtest.report/v1": "mlops_factory.abtest.report:ABReport"`。その後、`contracts/schemas/v1`のschemaを書き出す（`tests/unit/test_contracts.py`のschema driftのため）。
  - `tests/scenarios/catalog.yaml`のX11に`tests/scenarios/test_x11_ab_integrity.py`を載せる。

## 背景

07-servingは、A/Bの要件を次のように定めている。

- `experiment_id + salt + subject_id`の安定hashで割り付ける。
- 確率・assignment・実際のexposure・fallback・outcomeを、別々に記録する。
- 主指標・MDE・alpha・検出力・必要標本・固定終了時点・guardrail・label成熟を、開始前に定める。
- 主解析は当初の割付によるITTで、fallback利用者を除かない。
- SRMと、欠損・重複を検査する。日次のp値の覗き見で、勝者を決めない。

ADR-0048は、これをS06（設計と解析を、オフラインの再生で検証する）と、S09（routerとworkerによるオンラインの割付）に分けた。

S06の時点で、実利用者はいない。推薦の履歴（Online Retail）にあるのは購入の記録だけである。推薦を表示した介入の記録は無い。そこで、効果の検出は合成の応答器で確かめる。その結果は、実利用者のCTRとも施策の効果とも呼ばない。

## 決定

### 計画（`ABPlan`、開始前に固定する不変の文書）

- 識別：canonical JSONのSHA-256（`ABPlan.digest()`）。
- 固定する項目：
  - experiment id、版、ケース
  - `evidence`：`simulated`（合成の応答器による再生）または`online`（S09）。
    - 「履歴」という種類は無い。履歴の購入率は介入の効果ではないからである。
  - 割付：salt、単位（ケースの設計どおり）、subject不明の扱い（`control_excluded`か`refuse`）、腕。
    - 腕はちょうど2つ（control 1つ、treatment 1つ）で、確率の和は1。
  - 解析の種類（下表）
  - 主指標：名前、種類（`conversion`か`mean`）、向き、窓（時間）、説明
  - 計画の基準値（`baseline`）とMDE（絶対差）
    - alphaは0.05、powerは0.8、SRMのalphaは0.001に固定する。他の値は拒否する。
  - 説明できないexposure欠損の許容（既定1%）
  - 開始・固定終了時点、label成熟の時間、guardrail（`fallback_rate`の上限）
- 必要標本は、計画から計算する（下の「必要標本」）。validatorが計算し直し、書き込まれた数と違えば拒否する。
- 人が決める値（基準値・MDE・guardrailの上限）は、ケースの雛形では`Unknown`（未決）である。
  - 所有者は`business_owner`、解決taskはS09、止める操作は`deploy`。
  - 未決の値を持つ計画は登録できるが、開始（`start`）は`PlanNotReady`で拒否する。
- 合成の値は`PlannedValue(source="simulated")`で表す。
  - 合成の値を1つでも持つ計画は、`evidence="simulated"`でなければならない。
  - そのときは`SIMULATED_NOTE`を持つ（validatorが両方向に確かめる）。
- 計画は開始前に作る。`created_at`が`starts_at`より後なら拒否する。主指標の名前に`ctr`は使えない。
- 検査を止めてしまう値は拒否する（未決にはできるが、黙って受け入れない）：
  - 腕の確率が0.1未満（`stats.MIN_ARM_PROBABILITY`）。小さい腕では、計画の検定が当てにならない。
  - `fallback_rate`のguardrailが無い。上限は未決でもよいが、決めた上限は0以上0.5以下（`MAX_FALLBACK_LIMIT`）。
  - exposure欠損の許容が0、または0.05（`MAX_UNEXPLAINED_EXPOSURE_LOSS`）を超える。
  - 窓、またはlabel成熟が1時間未満。

### 検定と必要標本（`stats.py`）

- conversion（subjectごとの0/1）：**pooled score検定**とその反転区間を使う。
  - 検定：H0 `p_t = p_c`の`z = (p̂_t − p̂_c) / sqrt(p̄(1−p̄)(1/n_c + 1/n_t))`（`p̄`はpoolした率）。
  - 区間：差`δ`のうち、制約付き最尤推定（Farrington–Manningの閉じた式、N/(N−1)の補正なし）のscore `|z(δ)|`が`z_{1−α/2}`以下になる範囲。二分法で求める。
  - `δ = 0`の制約付き推定はpoolした率なので、区間が0を含まないのは`p < alpha`のときに限る。
  - 事象0の腕も、H0の下で正の分散を持つ。
- mean（単位ごとの予測損失）：Welchの大標本z検定と区間（`se = sqrt(s_c²/n_c + s_t²/n_t)`）。
- 有効性の下限：
  - 解析時、conversionで、pooled率から見たある腕の期待事象数（または非事象数）が5未満なら検定しない（`too_few_events`、`inconclusive`）。真の率が計画の基準値よりずっと低い場合が、これに当たる。
- 必要標本（`required_sample`）：
  - 検定の標本数：`N_test = ((z_{1−α/2}·sd0 + z_power·sd1) / mde)²`（Fleiss）。
    - `sd0`は計画の比でpoolした率による、H0の下の`sqrt(N)(p̂_t − p̂_c)`の標準偏差である。
    - `sd1`は計画の対立仮説の下の、同じ量の標準偏差である。
    - meanでは、計画の標準偏差`σ`から`σ·sqrt(1/w_c + 1/w_t)`とする。
  - 腕ごとの最小（`required_per_arm`）：解析したsubjectの数で数え、`max(ceil(w_i·N_test), 有効性の下限)`とする。
    - 下限は、腕あたり30 subjectである。
    - conversionでは、計画の率で期待事象数・非事象数がそれぞれ10以上になる数も下限にする。
  - 割り付ける総数（`required_total`）：計画の比の無作為な割付で、各腕が確率0.999で最小に届く最小の`N`（二項の正規近似）。
    - したがって、`required_total`人のrunの検出力は、outcomeの欠損が無ければ0.8以上になる。
  - 解析の`insufficient_sample`は、腕ごとに解析したsubjectが最小に届かないことである。総数ではない。

### ケースごとの設計（`CASE_DESIGNS`）

| ケース | 単位 | 解析の種類 | 主指標 | subject不明 |
|---|---|---|---|---|
| recommendation | 顧客（`customer_id`） | `subject_itt`：顧客ごとに、窓内のconversionを1つに集約したITT | `conversion_within_window`（窓168時間、成熟72時間の既定） | `control_excluded`（R3のnull顧客。controlで答え、実験に含めない） |
| fraud | 顧客（`customer_id`） | `predictive_loss`：ラベルは腕に依存しないので、成熟labelでの予測損失を比べる | `transaction_loss`（平均、小さいほど良い） | `refuse` |
| anomaly・vision・nlp | 鍵付きのrecord digest（ADR-0047。同じ入力は同じ腕） | `predictive_loss` | `record_loss`・`image_loss`・`message_loss` | `refuse` |
| forecast | originの日（日単位のswitchback） | `mechanism_and_backtest`：利用者単位の因果推定はしない。機構（割付・記録・fallback・SRM）を検査し、modelの比較は受入評価器のbacktestで行う | なし | `refuse` |

- 推薦の計画には、`HISTORICAL_NOTE`を載せる。内容は「履歴の推薦購入率はCTRでも、推薦を表示した効果でもない」である。
- `predictive_loss`の計画には、損失の比較であって利用者への因果効果ではないことを書く。
  - 判断を表示しない・取引を止めると、ラベルが観測されないことがある。その仮定も書く。
- 雛形の窓と成熟の時間は既定値で、MDE・基準値・guardrailの上限とは違って未決にしていない（限界を参照）。

### 安定割付（`assignment.py`）

- bucket：SHA-256の先頭53 bitを2^53で割った値（[0, 1)）。入力は次のUTF-8である。
  - `"mlops-factory/abtest/assignment/v1\n" + experiment_id + "\x1f" + salt + "\x1f" + subject_id`
  - experiment idとsaltは識別子（`\x1f`を含まない）なので、区切りは曖昧にならない。
- 腕：計画の順で累積確率がbucketを超える最初の腕。
- 他の入力は無い。そのため、process・再起動・要求の順序で変わらない。saltを変えれば（新しい版）、独立に割り付け直す。
- subject idの前後の空白は除く。空・空白だけ・Noneは「subject不明」として、計画の扱いに従う。
  - 要求idでの割付はしない。同じ人が両方の腕に入るからである。

### 時計の規則（`ABStore`）

- 時刻は、storeの時計（注入できる。既定はシステム時計のUTC）から取る。
  - `start`・`stop`・`analyse`の時刻と、記録を読む時刻を、呼び出し側は選べない。
  - `load_records`に読込み時刻の引数は無い（storeの今で読む）。CLIにも`--at`・`--as-of`・`--no-record`は無い。
- 書込みと解析は、そのtransactionの中で時計を検査する。
  - 時計がシステム時計より`MAX_CLOCK_SKEW`（5秒）を超えて進んでいれば拒否する（`ClockError`）。未来に合わせた時計のprocessは、部分的なデータからfinalを固定することも、記録を書くこともできない。
  - 時計が、保存した時刻のhigh-water mark（`ab_clock`。storeが書いた最も遅い時刻）より5秒を超えて遅れていれば拒否する。
  - 5秒以内の遅れなら、storeの時刻はhigh-water markとする。markは前にだけ進む（減らすUPDATE・DELETE・REPLACEはtriggerで拒否）。
  - テストは、計画をシステム時計の過去に置けば、仮想の時計で動かせる（`REPLAY_START`は2025-06-02）。
- 記録の時刻は、storeの今より後であってはならない（`ClockError`）。
  - 割付・予測：runの期間内である。
  - exposure：予測より後で、runの最後のlabel cut-off以前である。
  - outcome：観測時刻が今以前である。
- 解析は、記録の読込みと解析の記録を1つのtransactionで行い、すべて記録する（`ab_analyses`）。
  - runの終わりより前の解析は途中の参照である。報告は`inconclusive`で推定を持たず、後の報告の`interim_analyses`に数える。
- 純粋な`analysis.analyse`も、時刻を2つの方向で縛る。
  - `as_of`は、記録を読んだ時刻（`RecordSet.read_at_us`）より後であってはならない。run中に読んだデータを、終わった後のように解析できない。
  - `as_of`は、読む記録のどの時刻より前でもいけない。すでにあるデータを、選んだ早い時点で切れない。
- final：最後のlabel cut-offの後の最初の解析を、finalとして固定する（`final=1`、計画ごとに1つ）。
  - 後の`analyse`は、同じ報告を返す。
  - finalの後は、割付・予測・exposure・outcomeの記録を受け付けない。
  - 保存したfinalを読むたびに検証する。報告の`plan_digest`がその計画のdigestと違えば、整合性の誤り（`ABError`）とする。計画を黙って閉じることはしない。

### 記録（migration 0009、`ABStore`）

| 表 | 内容 |
|---|---|
| `ab_plans` | digestごとに1行の計画。(experiment, 版)ごとに1つのdigest |
| `ab_runs` | 開始と、1つの終わり（`stopped`、`superseded`） |
| `ab_assignments` | subjectの最初の割付（腕、bucket、確率、時刻） |
| `ab_unknown_subjects` | subject不明の要求（idは無く、`served_control`か`refused`だけ） |
| `ab_predictions` | 生成した予測と、答えた腕。fallbackは理由を持ち、割付の腕は変えない（CHECK制約） |
| `ab_exposures` | 予測ごとに1件：表示した、または理由つきで表示しなかった |
| `ab_outcomes` | 届いたoutcome（id、subject、値、発生時刻、観測時刻、内容digest） |
| `ab_analyses` | 行ったすべての解析（as-of、final、verdict、報告とそのdigest） |

- すべての表は追記のみである。
  - UPDATE・DELETEは、triggerで拒否する。
  - `INSERT OR REPLACE`は、衝突した行をDELETE triggerなしで消す（`recursive_triggers`は無効）。そこで、各表に`BEFORE INSERT` triggerを置き、一意のkey（主key・UNIQUE・部分index）がすでにある行を拒否する。このtriggerはREPLACEが消す前に動く。
  - storeは`INSERT OR IGNORE`を使わない。既存の行を読んでから、新しい行だけを入れる。
- 計画の登録：
  - 同じdigestは冪等である。
  - 同じ(experiment, 版)で別のdigestは`PlanConflict`になる。
  - 版は直前の版+1に限る。ケースは変えられない。
  - 読むたびにvalidatorを通し、digestを確かめる。
- 開始・停止：
  - 開始できるのは、計画の期間内で、未決の値が無いときだけである。
  - 新しい版を開始すると、古い版の進行中のrunは`superseded`で終わる。古い版のデータは古いdigestのまま残り、新しい版では解析しない。純粋な`analyse`も、計画自身のdigestでない記録を拒否する。
  - 開始前・停止後・固定終了時点以後は、新しいsubjectを割り付けない（`ExperimentNotRunning`・`ExperimentClosed`）。
- outcome：
  - subject idは、割付と同じく前後の空白を除く。空なら拒否する。
  - 値は有限である。conversionの計画では0か1だけを受け付ける（0は観測された非conversion）。
- 再送：
  - 予測・exposure・outcomeの同一内容の再送は、二重に保存しない。
  - 予測・exposureで同じidに別の内容が来たら、`RecordError`で拒否する。
  - outcomeで同じidに別の内容が来たら、追記して`conflict`を返す。解析はそれを重複として`invalid`にする。API外で書かれた重複行も、解析が見つける。

### 解析（`analysis.analyse`、固定期間）

- 対象：[開始, 終わり)に最初に割り付けられ、as-of以前のsubject。
  - 終わりは、固定終了時点か、停止・supersedeの時刻の早い方。
  - 割付は記録された腕で数える（ITT）。fallbackしたsubjectも、当初の腕のまま数える。
  - 要求・予測・outcomeが何件あっても、subjectは1つの標本である。
- label cut-off：outcomeを数えるのは、次の両方を満たすときだけである。
  - 発生時刻が、subjectの窓[最初の割付, +窓)にある。
  - subjectのcut-off（窓の終わり+label成熟）以前に観測された。
  - cut-off後の観測は除き、`after_cutoff`として数える。したがって、最後のcut-offの後の解析は、いつ行っても同じ結果になる。
- subjectごとの値：
  - conversion：数えたoutcomeに値1が1件以上あれば1、なければ0。
  - mean：数えたoutcomeの値の平均。値の無いsubjectは解析しない。腕ごとのcoverage（解析数÷割付数）を比べる。
- 理由（reason）は、`report.derive_reasons`が報告の時刻と数から導く。報告のvalidatorも同じ関数を使う。

| 理由 | 種類 | 条件 |
|---|---|---|
| `sample_ratio_mismatch` | 整合性 | 割付数のχ²適合度検定（自由度1）がp < 0.001。期待数が5未満の腕があれば検定しない |
| `duplicate_outcomes` | 整合性 | 同じoutcome idの行が2つ以上ある（集計では1回だけ使う） |
| `unexplained_exposure_loss` | 整合性 | 窓より古い予測のうち、exposureの記録が無い割合が、ある腕で許容を超える。理由つきの「表示しなかった」は説明済み |
| `assignment_mismatch` | 整合性 | 記録された腕が、計画のhashの腕と違う |
| `differential_outcome_missingness` | 整合性 | meanの指標で、腕のcoverageが等しいというpooled検定がp < 0.001 |
| `outcomes_without_assignment` | 整合性 | runで割り付けられていないsubjectのoutcomeが、outcome idの1%を超える（結合が壊れている） |
| `not_started`・`analysis_before_fixed_end`・`labels_not_mature` | 証拠不足 | 開始前、runの終わりの前、最後のcut-offの前 |
| `insufficient_sample` | 証拠不足 | ある腕の解析したsubjectが、その腕の最小（`required_per_arm`）に届かない |
| `too_few_events` | 証拠不足 | conversionで、ある腕のpooled期待事象数・非事象数が5未満 |
| `stopped_early`・`plan_superseded` | 証拠不足 | 固定終了時点の前にrunが終わった |
| `guardrail_exceeded.fallback_rate` | 証拠不足 | treatmentの予測のうちfallbackの割合が上限を超えた |
| `no_causal_estimate` | 情報 | `mechanism_and_backtest`の計画 |

- verdict（`report.decide`。名前は、データが支える範囲だけを言う）：
  - `invalid`：整合性の理由が1つでもある。原因を先に探す。
  - `inconclusive`：証拠不足の理由がある。
  - `mechanism_checked`：forecastで、機構の検査を通った。効果の推定は無い。
  - `no_detectable_difference`：理由が1つも無く、CIが0を含む。等しいことの証明ではない（MDEに対してだけ検出力を計画した）。
  - `winner`：理由が1つも無く、CIが0を含まない。`winner_arm`は、指標の向きでよい方の腕。
- 主推定は、効果の解析で理由が1つも無いときだけ出す。停止も含め、どの拒否も推定を隠す。
  - SRMは実行中にも見てよい（割付比の監視は覗き見ではない）。
- 副解析（`per_exposure_secondary`）：実際に表示された腕でsubjectを分ける。両方の腕を表示されたsubjectは除く。
  - 「無作為化されていない」と表示し、verdictには使わない。主推定があるときだけ出す。
- 報告（`ABReport`）：解析した計画をそのまま埋め込み（`plan`）、`plan_digest`はその計画のdigestである。ほかは時刻・数・率・推定・検査だけを持ち、subject id・記録・ラベルは持たない。
  - 閾値（alpha、SRMのalpha、腕の確率、腕ごとの最小、fallbackの上限、exposure欠損の許容、窓、成熟、固定終了時点、指標、向き、evidence）は、報告のfieldに写さない。すべて埋め込んだ計画から取る。
  - label成熟のcoverage（成熟したsubject÷割り付けたsubject）を常に示す。
  - outcomeの内訳を示す：行数、id数、重複id、未割付、窓外、cut-off後。
  - runの終わりより前のas-ofで記録された解析の数（`interim_analyses`）を示す。
- 報告のvalidatorは、報告自身の結論も閾値も信用しない。
  - `plan_digest`が埋め込んだ計画のdigestであることを確かめる。計画自身のvalidatorが、必要標本を計算し直す。
  - 腕が計画の腕であることを確かめる。
  - 時刻と数から、計画の閾値でphase・SRM・coverage・理由を導き直す。
  - 推定の指標・alpha・検定の種類が、計画のものであることを確かめる。notesは、計画から決まるものと同じでなければならない。
  - 各推定を、その推定自身の数（事象数、または平均と標準偏差）から計算し直す。p値・区間・`p < alpha`と区間の一致を確かめる。
  - 主推定の数が、腕の解析数・事象数と同じことを確かめる。
  - 導いた理由と推定からverdictと勝者を決める。どれか1つでも違う報告は拒否する。
  - 判定は`p < alpha`である。区間が0を含まないことは、pがalphaから1e-9以内の丸めを除いて一致しなければならない（境界の丸めで解析が失敗しない）。
  - 確かめられないこと：報告は、埋め込んだ計画とは整合する。読む側は、`plan_digest`が期待する計画のdigestか確かめる（storeはfinalで確かめる）。数が記録の数であることは、記録で解析し直して確かめる。

### 合成応答器と再生（`responder.py`、すべてsimulated）

- 合成の固定値：基準率、効果、異質性（Beta）、要求数（1+Poisson）、fallback率、表示率、label遅延、窓外のoutcome、未割付のoutcome。
  - いずれも実利用者の仮定ではない。報告と計画には`SIMULATED_NOTE`を載せる。
- 効果がかかるのは、treatmentを少なくとも1回表示されたsubjectだけである。
  - したがって、fallbackと非表示は、ITTの差を薄める（`itt_difference`）。
- 割付は本物のhashを通す。
  - `simulate`：1回の実験を、すべての記録つきで作る。
  - `write_replay`：時刻が(since, until]の記録だけを、storeの公開APIで書く。untilの既定はstoreの今なので、記録は未来から来ない。
  - `replay_many`：再生ごとにsalt `<salt>-r<r>`で割り付け直し、subject単位のデータをnumpyで作る。各再生を`analysis.analyse`そのもので判定する。理由と判定を再実装しない。
- 推薦の凍結候補（`testing.m3.shared_trained`）は使わない。理由は次の2つ。
  - 合成の応答は候補の出力に依存しない。
  - 学習済みfixtureの共有は、このtaskの検証時間（目安90秒）に見合わない。

### レビュー修正（2026-11-16）

主セッションのレビューの指摘ごとの変更である。各指摘には回帰テストがある。

| 指摘 | 変更 | 回帰テスト |
|---|---|---|
| 1 未来の`as_of`での覗き見 | storeの時計だけを使う。`as_of`・`--no-record`を廃止し、すべての解析を記録する。純粋な解析は、記録を読んだ時刻より後と、記録より前の`as_of`を拒否する | `test_early_peeking_shows_no_estimate_and_is_counted`、CLIのテスト |
| 2 pool無しのWaldによる偽の勝者 | pooled score検定とscore区間、Fleissの必要標本、腕の確率0.1以上、`too_few_events`。A/Aは`analysis.analyse`を通す | `test_an_arm_with_almost_no_events_is_not_a_winner`、`test_aa_calibration_holds_for_unbalanced_splits_and_rates_below_the_plan`、`test_score_test_p_value_and_interval_agree` |
| 3 validatorが自分の理由を信用した | `derive_reasons`、推定の再計算、数の一致 | `test_forged_reports_are_refused` |
| 4 遅いlabelでverdictが変わった | subjectごとのcut-off、finalの固定 | `test_late_labels_do_not_change_the_final_result` |
| 5 meanの欠損の偏り | coverage検定、腕ごとの最小 | `test_differential_outcome_missingness_is_invalid` |
| 6 digestの照合なし | `plan.digest() != digest`で拒否 | `test_plan_is_fixed_before_start_and_changes_are_new_versions` |
| 7 検査を止める計画値 | guardrail必須、許容と成熟・窓の上下限 | `test_plan_values_cannot_switch_checks_off` |
| 8 conversionが値を無視した | 値1だけをconversionに数え、0/1以外を拒否 | `test_conversion_counts_only_outcomes_with_value_one` |
| 9 `INSERT OR REPLACE`による書換え | `BEFORE INSERT` trigger、`INSERT OR IGNORE`の廃止 | `test_insert_or_replace_cannot_rewrite_records` |
| 10 outcomeのsubject idの正規化 | 割付と同じ正規化、未割付outcomeの理由 | `test_outcome_subject_ids_are_normalised_and_unassigned_outcomes_are_a_reason` |
| 11 停止したrunが推定を示した | 理由があれば推定を出さない | `test_emergency_stop_is_inconclusive_and_hides_the_estimate` |

2回目のレビュー（2026-11-16）の指摘と変更：

| 指摘 | 変更 | 回帰テスト |
|---|---|---|
| 1 libraryからの覗き見（呼出し側が選ぶ読込み時刻、未来の時計の別process） | `load_records`の`read_at`を廃止。書込みと解析で、システム時計より進んだ時計と、high-water markより遅れた時計を拒否。解析を1つのtransactionで行う | `test_a_future_clock_cannot_fix_the_final_from_partial_data`、`test_a_clock_behind_stored_times_is_refused_and_a_small_skew_is_tolerated` |
| 3 報告が持つ閾値を信用した | 計画を報告に埋め込み、閾値をすべてそこから導く。閾値のfieldを報告から除く | `test_forged_reports_are_refused`（埋め込んだ計画の閾値の書換え、guardrailの削除、別の計画の差込みを含む） |
| 新（低）final_reportがplan digestを照合しない | 照合し、違えば整合性の誤り | `test_a_planted_final_of_another_plan_is_refused` |
| reprobe6 境界の丸め | 判定を`p < alpha`にし、境界の丸めを許す | `test_boundary_rounding_never_breaks_an_estimate` |

- 修正前のコードは、追跡されていないfileを上書きしたため残っていない。そのため、回帰テストを修正前のコードでは実行していない。
- 代わりに、各修正を1つずつ元に戻し（mutation）、対応するテストが失敗することを確かめた（「検証」を参照）。

## 代替案

- **pool無しのWald検定**（当初の実装）：事象0の腕の分散が0になり、不均等な割付と低い率で偽の勝者が出た（レビュー指摘2）。
- **Fisherの正確検定**：少ない事象でも正しい。しかし、差の区間と必要標本の計算が別の手順になる。S06では、score検定とその反転区間、事象数の下限（不足なら判定しない）を選んだ。
- **要求を標本にする**：1人の要求は独立でない。CIが狭くなりすぎる。
- **exposureしたsubjectだけで主解析する（per-protocol）**：fallbackと表示の選択は腕に依存する。無作為化が崩れる。副解析として表示するだけにした。
- **重複outcomeを黙って1件にする**：同一内容の再送は冪等にした。内容の違う重複は、記録して`invalid`にした（黙って正さない）。
- **途中の解析で早期に勝者を出す（逐次検定）**：S06は固定期間の設計である。途中の解析は推定を隠して記録し、数だけを後の報告に出す。逐次検定（alpha消費）は将来の別の版とする。
- **全体のcut-off（runの終わり+窓+成熟）でlabelを切る**：早く割り付けたsubjectほど、label到着の時間が長くなる。subjectごとのcut-offにした。
- **割付をPythonの`hash()`や乱数で行う**：processごとに変わる。SHA-256の決まった配置にした。
- **3腕以上**：v1は2腕に限った。多重比較とSRMの自由度を、別の版で扱う。

## 限界

- すべてオフラインの再生である。オンラインの割付（routerが実験文書を読み、腕のworkerへ送る）と、6ケースで割付と実際のmodel記録が一致することは、S09で行う。
  - `Arm.candidate`は記録できるが、S06では検査していない。
- 合成応答器の結果（検出力、A/Aの偽陽性率）は、手続きの正しさの証拠である。実利用者の効果や、実運用でのCTRの証拠ではない。
- 検定は漸近的である。少ない事象では、正確検定を使わずに判定しない（`too_few_events`）。
  - その下限（腕あたり期待5事象、計画では10事象・30 subject）は慣例による値である。
  - 低い率では、A/Aの偽陽性率がalphaを下回る（保守的）ことを確かめた。例えば10/90で真の率0.01のとき、偽の勝者は1000回中37〜45件だった。
- 計画の検出力0.8は下限である。割付の余裕のため、`required_total`人での検出率は約0.81〜0.84だった。
- 窓（推薦168時間）と成熟（72時間）は雛形の既定値で、人が決めた値ではない。開始前に、人が確かめる必要がある。
  - MDE・基準値・guardrailの上限は、未決のままである。
- label成熟の仮定が短すぎる場合（cut-off後にoutcomeが届く）について：
  - `after_cutoff`として数えるが、理由にはしない。
  - 計画の時点で、cut-off後の到着の多さを予測する仕組みは無い。
- 上限値（腕の確率0.1、許容0.05、未割付outcome 1%、fallbackの上限0.5、窓・成熟1時間）は、S06が決めた検査の値である。人の判断ではない。
- 時計の規則が縛るのは、`ABStore`とCLIである（同じUIDの限界）。
  - 同じUIDのprocessは、SQLiteを直接書ける。未来の時刻の行を入れれば、解析は拒否する（`analysis refused`）。finalの行を差し込めば、計画が違う場合は整合性の誤りになる。同じ計画の偽のfinalは、報告のvalidatorを通る範囲（埋め込んだ計画と整合する数）でしか作れないが、数そのものは偽れる。
  - 純粋な`analysis.analyse`は、呼出し側が組んだ`RecordSet`（`read_at_us`を含む）を信じる。
  - システム時計そのものを進めた環境（OSの時刻の変更）は検出しない。
  - 仮想の時計がシステム時計の過去にあるテストでは、未来の時計の検査は働かない。それを確かめるテストは、システム時計で動くrunで行う。
- finalの固定の後にSQLで直接書いた行は、finalを変えない。finalは返し続ける。
- 1つのtransactionで読み・解析・記録することは設計上の性質で、それを単独で確かめるテスト（並行の書込み）は無い。
- 説明できないexposure欠損は「窓より古い予測で、記録が無い」で判定する。届くのが窓より遅いexposureは、欠損と数える。
- SRMは割付数だけで検定する。exposure数のSRM（triggered解析）は無い。
- `predictive_loss`の損失の値は、信頼側が成熟labelから計算して`record_outcomes`に渡す前提である。
  - その計算（ケースの評価損失の選択）は、S06では実装していない。テストは合成の損失で、平均の比較の機構だけを確かめた。
  - fraudの判断が取引を止めてラベルを隠す場合、比較は偏る（計画のnotesに明記）。
- `ABStore`は、計画のcandidateとreleaseを照合しない。runtimeのroute・release controllerとの排他（実験中のdeploy・rollbackの拒否）も、S09の範囲である。

## 検証

- `FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_abtest.py tests/property/test_abtest_properties.py tests/scenarios/test_x11_ab_integrity.py`：33 passed、終了コード0。
  - 2回目のレビュー修正の後、2回実行し、pytestの所要は20.3秒と16.5秒だった（手元、load average約17〜25。他のtaskの検査と同時）。
  - 1回目のレビュー修正の後は29 passedで、10.1秒と9.1秒（load average約10〜13）だった。
- `uv run --frozen ruff check`・`ruff format`（変更したfile）、`uv run --frozen mypy src/mlops_factory/abtest`：問題なし。
- `tests/integration/test_ledger.py`（migrationの適用）：13 passed。
- mutationの確認（scratchのscript、手元）：次の修正を1つずつ元に戻し、対応するテストが失敗することを確かめた。戻した後は元に復元した。
  - 読込み時刻の検査（指摘1）
  - `too_few_events`（指摘2、2つのテスト）
  - 理由の導き直し（指摘3）
  - cut-off、finalの固定（指摘4）
  - coverage検査（指摘5）
  - digestの照合（指摘6）
  - guardrail必須（指摘7）
  - 値1の数え方（指摘8）
  - REPLACEのtrigger（指摘9）
  - subject idの正規化（指摘10）
  - 停止時の推定（指摘11）
  - 2回目のレビュー修正の後も、同じmutationを再実行した。指摘6（digestの照合）を1つだけ外しても、テストは通った。報告のvalidatorが`plan_digest`と埋め込んだ計画のdigestの違いを独立に拒否し、その誤り文にも「digest」が含まれるためである（二重の防御で、拒否は保たれている）。他はすべて失敗を確かめた。
  - 2回目の修正のmutation：システム時計の検査、high-water markの検査、skew内でmarkをstoreの時刻にすること、報告のdigest照合、finalのdigest照合、境界の丸めの許容。それぞれ外すと、対応するテストが失敗した。
  - 最初の実行では、指摘7と指摘11のテストが失敗しなかった。原因は、どちらもテストが別の理由でも拒否していたことである。テストを直し（それぞれの誤り文を照合する、停止だけが理由になる標本数にする）、再実行で失敗を確かめた。
- テスト外の確認（scratch、`replay_many`は`analysis.analyse`を通す）：
  - 50/50・基準率0.10のA/A（1000回）：偽の勝者54件。
  - 10/90・真の率0.03のA/A：49件・45件。
  - 10/90・真の率0.01のA/A：37件・45件（約6.5%は`too_few_events`）。
  - 10/90・真の率0.002のA/A：0件（すべて`too_few_events`）。
  - 50/50・真の率0.005のA/A：23件（約46%は`too_few_events`）。
  - MDEの注入（1000回、3つのseed）：検出811〜837件。
- 受入シナリオ：
  - **S06-S1**
    - `test_assignment_is_stable_and_follows_the_planned_split`（hypothesis 25例）：1件ずつ・順序を変えて・一括で、同じ腕になる。同じ内容で作り直した計画でも同じになる。前後の空白を無視する。割付比は計画の確率の5σ以内に入る。saltを変えると、腕の変わる割合が2w(1−w)の5σ以内に入る。
    - `test_assignment_survives_a_restart_and_unknown_subjects_follow_the_plan`：次を確かめる。
      - 別processが計画文書だけから、同じ400件の腕を計算する。
      - storeを開き直し、逆順で割り付け直しても、同じ腕で行は増えない。最初の割付時刻は変わらない。
      - subject不明は、`control_excluded`ではcontrolで答えて実験外として数え、`refuse`では`UnknownSubject`で拒否して数える。
      - 開始前、今より後の時刻、固定終了時点以後の割付は拒否する。
  - **S06-S2**（`test_plan_is_fixed_before_start_and_changes_are_new_versions`、`test_plan_values_cannot_switch_checks_off`）：次を確かめる。
    - 書き込んだ必要標本、alpha 0.1、power 0.9、開始後の作成、逆の期間を拒否する。
    - 検査を止める値は、それぞれの誤り文で拒否する：guardrail無し、上限1.0、許容1.0と0、成熟0、窓0.5時間、5/95の割付。
    - MDEを半分にすると、必要標本が3倍を超える。
    - 未決の雛形は開始できない。同じ版の変更・版の飛ばしは`PlanConflict`になる。計画の行はUPDATEできない。
    - 版2の開始で版1は`superseded`になり、新しい割付を拒否する。
    - 版1の300人とoutcome 30件は版1の報告にだけ現れる（推定なし）。版2の報告は版2の100人だけを持つ。版1の記録を版2の計画で解析すると拒否する。
  - **S06-S3**（`test_itt_counts_subjects_not_requests_and_keeps_fallback_users`）：要求はsubjectの3倍を超え、fallback率は35%である。次を確かめる。
    - 主推定のnは各腕のsubject数で、事象数は再生の正解（窓内でcut-off以前のoutcomeの有無）と一致する。
    - treatmentの予測がすべてfallbackしたsubjectがいて、treatmentに数えられる。
    - 副解析は「not randomized」と表示され、nが主解析と違う。
    - store経由の報告と、配列から直接の報告が一致する。
    - 同じsubjectの予測とoutcomeを足した別のstoreでも、主推定は同じである。
  - **S06-S4**
    - `test_aa_replays_calibrate_the_false_positive_rate`：2000回のA/A（fallback 20%）を、`analysis.analyse`で判定する。次が、それぞれの99.9%二項区間に入る。
      - 偽の勝者の数（0件を合格にしない）と、両方向それぞれの数
      - 推定のあった再生のうち、CIが0を含む数
      - SRMのp<0.05の数
    - 同じテストで、SRMの警報が二項の上側点以下であることと、`insufficient_sample`の再生がちょうど腕が最小に届かなかった再生であることを確かめる。
    - `test_aa_calibration_holds_for_unbalanced_splits_and_rates_below_the_plan`：10/90の計画で、真の率0.03（1000回）の偽の勝者がalphaの区間に入り、CIの被覆が0.95の区間に入る。真の率0.002（300回）では、偽の勝者は0件で、すべて`too_few_events`の`inconclusive`である。
  - **S06-S5**（`test_injected_effect_is_detected_at_the_planned_power`）：MDEと同じ差を注入した1000回。
    - treatmentの勝ちの数が、0.8の99.9%区間の下限以上、0.86の区間の上限以下に入る。
    - 逆向きの勝ちは2件以下である。CIの被覆が0.95の区間に入る。
    - fallback 50%で差が半分に薄まると、検出率は0.5未満に下がる。
  - **S06-S6**（`tests/scenarios/test_x11_ab_integrity.py`、19件）：
    - 故障なしの同じ再生は、注入した勝者を出す。
    - 次の故障では、どれも勝者も推定も出さない。それぞれの理由が報告に載る。
      - treatmentの記録の25%欠損（SRM）
      - outcomeの内容違いの重複と、API外の重複行（同一の再送は変化なし）
      - treatmentのexposure記録の5%欠損（理由つきの非表示は欠損としない）
      - 成熟前の解析（その時刻までの記録だけを書く。coverageは0.5〜1で増え、cut-off後は1.0で勝者）
      - 実行中の2回の参照（推定もp値も出ない。`as_of`は指定できない。run中に読んだ記録を後の時刻で解析すると拒否する。3回とも記録され、finalの`interim_analyses == 2`）
      - 計画の半分の標本（データだけなら有意でも、`insufficient_sample`）
      - hashに従わない割付行（`assignment_mismatch`）
      - 緊急停止（理由は`stopped_early`だけで、推定を隠す）
      - cut-off後に届いた300件のconversion：数えれば勝者になるが除かれる。finalは成熟時点の解析と同じで、固定され、その後の記録を拒否する。
      - meanの計画で、treatmentの高損失のlabelが届かない（`differential_outcome_missingness`。観測されたlabelだけなら有意）
      - 前後に空白のあるoutcomeのsubject id（同じsubjectに数える）と、5%の未割付outcome（`outcomes_without_assignment`）
      - 値0のoutcome（conversionに数えない。0.5は拒否する）
      - 0/1100と4/1100（`too_few_events`）
      - 8つの表（`ab_clock`を含む）への`INSERT OR REPLACE`（拒否し、行は変わらない）
      - 11種類の偽造した報告。すべて拒否する：SRM、phase、割付の不一致、重複、埋め込んだ計画の腕の最小、埋め込んだ計画のguardrail削除、同じdigestでの緩い計画の差込み、p値、verdict、理由と推定の組合せ、notes。
    - 時計：
      - システム時計で1週間目のrunに対し、成熟時点に合わせた時計の別processは、解析・割付・outcome・停止のどれも`ClockError`になる。finalは固定されず、runは続き、次の参照も途中の参照である。
      - high-water markより遅れた時計は拒否する。2秒のずれは許し、解析の時刻はmarkになる。markを減らすSQLは拒否する。
    - 別の計画（同じ記録を緩い計画で解析した、それ自体は正しい報告）を差し込んだfinalは、解析・final_report・記録のどれでも整合性の誤りになる。
  - **S06-S7**（`test_every_case_has_a_unit_and_an_honest_analysis_kind`）：6ケースの雛形が、上表の単位と解析の種類を持ち、未決の値で開始できない。次を確かめる。
    - 推薦は`HISTORICAL_NOTE`を持つ。
    - 次のものは、どれも拒否される。
      - ケースの設計と違う種類・単位
      - `evidence: historical`
      - `ctr_uplift`という指標名
      - online計画の合成値
      - nlpの`subject_itt`
    - forecastの開始済みの計画は`mechanism_checked`で、推定を持たない。
    - nlpの合成損失では、損失の小さい腕が`winner`になる。coverageの検定は通る。
- CLI（`test_cli_template_register_start_and_analyse`）：一時projectで次を確かめた。
  - 6ケースの`template`、`sample-size`、`register`、`start`（2回目は終了1）。
  - システム時計で実行中の計画の`analyse`は、2回とも推定のない`inconclusive`である。`interim_analyses`は0、1と増える。
  - `--as-of`・`--no-record`は使えない（終了コードが0でない）。
