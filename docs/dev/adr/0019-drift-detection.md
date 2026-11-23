# ADR-0019: ドリフト検知の基盤（6信号・校正した閾値・抑止・DriftReport）

- 状態：提案（2026-11-15、O02。`verify`・`done`は未実施で、主セッションの検証待ち）
- 実装：`src/mlops_factory/monitoring/drift/{stats,config,guard,baseline,windows,signals,report,calibrate,alerts,html,cli}.py`、ケース別の既定設定`src/mlops_factory/monitoring/drift/defaults/<case>.yaml`
- 検査：`tests/unit/test_drift_stats.py`（手計算の値）、`tests/integration/test_drift.py`（O02-S1〜S7、レビュー回帰O02-R1〜R10の10件、補助3件）
- 前提：[12-drift-detection](../../design/12-drift-detection.md)、[ADR-0018](0018-drift-detection-plan.md)、D03のEDA（train/devのみ・集計のみ）、S02の`PredictionEvent`のexport（`serving.events.read_events`）、S03の固定interface（`interfaces/batch.py`）、G01の指標とbootstrap、canonical JSON（ADR-0004）
- 共有interface・契約・lineageは変更していない（`interfaces/*`、`contracts/`、`lineage/`、`cli/main.py`）

## 背景

ADR-0018でドリフト検知の基盤（O02）を計画に加えた。設計は、品質・入力・予測・ラベル事前分布・概念・運用の信号を区別し、品質障害をdriftと混同せず（X13）、未成熟ラベルで性能劣化を断定せず、閾値をunknownで始めてドリフトのない窓の誤警報率から校正し、cooldownと重複抑止で再学習stormを防ぎ、driftを診断の起点に留めることを求める。O02は、この判定を行うlibraryと、追跡できる`DriftReport`を用意する。ケース別の数値と再生シナリオはO03が決める。

## 決定

### 信号と判定語彙（`signals.py`、`report.py`）

| 信号 | 判定 | 比べるもの |
|---|---|---|
| quality | `ok / failed / inconclusive` | 列の有無（schema）、数値列の非数値、欠損率の基準からの増加、未知カテゴリ率、宣言範囲外の率、online の`rejected`率・batch の失敗行率 |
| input | `no_drift / drift / inconclusive` | 入力：基準profile と窓 |
| prediction | 同上 | 出力（onlineとbatchで同じ出力field） |
| label_prior | 同上 | 成熟ラベルの分布 |
| concept | 同上 | 成熟cohortでの主指標と基準cohortの差のCI |
| operational | `ok / failed / inconclusive` | online のerror率とp95遅延（batch jobは運用記録を持たない） |

- 品質と運用の信号は`drift`という判定を**持てない**（`SignalResult`のvalidatorが拒否）。品質検査に落ちたfieldは、その窓のdrift検定から除外して`inconclusive`とする。品質障害はdriftと別の警報になり、診断は`quarantine_inputs`（隔離）になる（X13）。
- 数値：PSI（基準で一度だけ切った固定bin、`inverted_cdf`の十分位、空binは1e-4でclip）とKS。KSは基準を1001点のquantile sketch（集計値）で持ち、その分布関数との距離を取る（原子の跳びを保つ。正確な2標本KSとの差は約1/1000以内、単体検査で確認）。p値はKolmogorov分布の漸近式（Stephensの補正、`n_eff = n·m/(n+m)`）。
- カテゴリ：Jensen–Shannon距離（底2、0〜1）と2×kのχ²検定。基準にないカテゴリは、品質の上限（`max_unknown_rate`）以下なら1つの未知bucketとして数え（入力drift）、上限を超えると品質障害。契約で閉じた集合（anomalyの`Type`、未知値は推論で拒否）は上限0。
- テキスト・画像・推薦（items）は同じinterfaceの後ろに置き、`not implemented for this case (O03)`の`inconclusive`を明示する。
- **多重性：Holm–Bonferroni（既定）**。1つの信号の検定したfieldのp値をまとめて調整し、「窓ごとの誤警報（どれか1つでもdrift）」である族全体の誤り率を制御する。Bonferroniと Benjamini–Hochberg（FDR）も選べるが、変えた場合は校正をやり直す。
- fieldがdriftになるのは、調整p値 < `alpha` **かつ** 効果量（PSIまたはJS）> 閾値のときだけ。大きな窓で実用上無意味な差を拾わず、小さな窓で偶然の大きな値を拾わない。比較は報告に載る丸めた値で行い、報告だけから判定を再現できる。
- 信号の判定：どれかのfieldがdriftならdrift。検定できるfieldをすべて検定してどれもdriftでないときだけ`no_drift`。閾値・最小件数がunknown、窓や成熟ラベルが最小件数未満、検定できないfield、基準がない、のいずれかは`inconclusive`（統計量は報告する）。
- 報告全体の`verdict`は、品質がfailedなら`quality_failure`（driftにはならない）、それ以外で4つのdrift信号のどれかがdriftならdrift、4つすべてがno_driftならno_drift、それ以外はinconclusive。品質は`quality`欄にも持つ。
- 品質がfailed、または監視対象fieldの品質が決められない（上限がunknown）窓では、prediction・label_prior・conceptの判定を保留して`inconclusive`にする（統計量は残す）。出力やラベルの変化が壊れた入力によるものかもしれないため（R1、R3）。品質が決められないfieldは検定するが判定を出さない。人が`quality_monitored: false`と明示したfieldだけは品質判定を待たない。

### 基準と窓（`baseline.py`、`windows.py`）

- 基準は**train/devだけ**から作る（`acceptance`は拒否）。数値はbin境界・bin件数・quantile sketch・平均と標準偏差、カテゴリは既知カテゴリの件数、ラベル分布、概念の基準（主指標の値とbootstrap再標本値）。行・識別子・テキストは持たない。D03のprofileは四分位までしか持たないため、bin境界とsketchはO02が同じtrain/devから作る（「境界は基準で決め、窓では切り直さない」という同じ規則）。
- 季節基準（任意、`season_column`）：同じ固定binで季節値ごとのprofileを作り、窓に含まれる季節の構成比で混合した分布と比べる。通常の季節変化をdriftと誤認しない（X21の土台。季節列の決定はO03）。`seasonal=False`で全体基準との比較も記録でき、両者を`baseline_mode`で区別する。
- 窓は3つの入口から同じ形にする。keyはどれも`serving.records.summary_key`の規則（`Air temperature [K]`→`air_temperature_k`）。
  - online：exportされた`PredictionEvent`。入力は`ok`の`feature_summary`（数値のみ）。カテゴリ・テキスト・画像は記録されないので`unrecorded`と明示し、推測しない。
  - batch：S03の台帳とS03の公開関数（`describe_job`・`load_job`・`verify_published`・`read_manifest`）で確かめた完了jobだけ。呼出し側の`BatchResult`からはjob keyだけを使う（件数・状態は検証したmanifestから取る）。case・candidate・releaseはrequestと一致が必要で、manifestがrequestを上書きすることはない。出力は`manifest.parent / manifest.output_file`。入力・出力・manifest・失敗行のfileはproject内に限り、相対pathとdigestを記録する。数値入力はonlineと同じ`feature_summary`の規則を通す。
  - frame：`split`の明示が必須（`train / dev / replay / serving`、`acceptance`は拒否）。`train / dev / replay`の窓は行idがsplit assignmentでそのsplitに属することを確かめる（`rows_verified`）。
- 窓のdigestは記録（event idと入力digest、またはファイルdigest）を識別する。窓そのものはどこにも書かない。
- ラベルcohortは窓のdigestに結び付く。online窓では、窓のcase・release・時間範囲のeventを選び直して窓のdigestを再現できたときだけ作り、そのeventへのfeedbackだけを使う。`check`は別の窓のcohortを拒否する（R10）。`maturity=mature`かつ`as_of`までに観測・記録された最新版だけを使い、未成熟の件数は数えて除く（X22の土台）。

### 閾値・最小件数・設定の版（`config.py`、`calibrate.py`）

- ケース別の`MonitoringConfig`（`factory.monitoring.drift/v1`）。既定（version 1）は`defaults/<case>.yaml`で、閾値・最小件数・品質と運用の上限・概念の許容劣化幅はすべて`Unknown`（owner：evaluation_owner、resolution_task：O03、blocks：submit_trial）。監視するfieldは各ケースのデータ契約と出力schemaから取った（anomaly以外の出力名は、各ケースのpredictor（U02–U06）が決めるまでの仮置きで、O03が確かめる）。
- `calibrate(config, baseline, fit_windows, held_out_windows, ...)`は、ドリフトのないdev/再生窓から新しい版（`calibrated`）を作る（R6）。
  - 窓の条件：`rows_verified`のdev・replay窓、simulatedでない、fitとheld-outで別の窓、それぞれ`ceil(2/cap)`窓以上。基準は`train`だけ（dev窓と行を共有しない）。
  - fit窓で決めるもの：`alpha` = cap、効果量の閾値（窓ごとの最大PSI/JSの経験分位点`1 − cap/(2k)`、method `higher`、上へ丸め、kは効果量の種類数）、`min_window_rows` = 窓の大きさ。
  - held-out窓で誤警報率を測り、これを正本として信号ごとに記録する（fit窓の率は参考）。どれかがcapを超えれば校正を拒否する。drift信号の率は品質の関門を通した状態で測る。校正窓は品質障害を含めない（拒否）ので、後で人が品質の上限を決めても、それは判定を保留する向きにだけ働く。
  - 決めないもの（`not_calibrated`に理由を記録し、率0とは書かない）：品質の上限（人が決める。窓で見た最大値は`quality_observed`に観察として残し、上限には使わない）、`min_mature_labels`がunknownのときのlabel_prior、検定できるfieldのない信号。品質の上限がすべて決まっていれば、品質の誤警報率もheld-out窓で測る。
  - 注入した変化の検出力（`PowerEstimate`、`simulated`）も同じ版に記録する。
- 信号ごとの校正には`signal_basis`（その校正が依存する値のdigest：field、多重性、PSIのbin数、季節列、閾値、最小件数）を記録する。値がbasisと合わない版はvalidateに通らない（`check`も`store_config`も再validateする）。`decide`は、変更でbasisが変わった信号の校正を外して`not_calibrated`に理由を記録し、その信号の閾値のうち明示的に決めなかったものを`Unknown`に戻す（R5）。品質専用の属性（`valid_range`、`max_unknown_rate`、`quality_monitored`）はdrift信号のbasisに入らない。
- 人が持つ値（品質の上限、rejected率、運用の上限、概念の許容劣化幅、最小成熟ラベル数）は`decide`で新しい版（`decided`、人の役割のみ、理由付き）にする。
- `check`は、校正したときと別の基準で使われた設定を拒否する。
- `store_config`は版を一度だけ読取り専用で`.factory/monitoring/drift/<case>/v<NNNN>-<hex>.json`に書く。同じ版番号の別内容と、保存されていない親を名乗る版は拒否する。閾値の変更は新しい版とその検査であり、上書きしない。

### 抑止（`alerts.py`）

- incidentは（case、releaseまたはcandidate、信号）。1つの報告の各信号について、`suppressed_duplicate`（同じ窓は判定済み：再検査・再生・別の設定版でも同じ）、`none`（立っていない）、`pending_confirmation`（`confirm_windows`=2の連続未満）、`suppressed_cooldown`（`cooldown_hours`=24以内に発報済み）、`raise`を決める。
- `raise`の次の手は`diagnose`だけで、再学習・昇格・rollbackはしない。
- 台帳`.factory/monitoring/drift/alerts.sqlite`は追記専用の表1つ（UPDATEとDELETEをtriggerで拒否）。可変の状態表は持たず、判定はすべて過去の行から導く。1報告1 transaction（R8）。
- `record`に渡す設定は報告の`monitoring_config`と同じdigestでなければ拒否する（抑止を緩めた別の設定で判定させない）。報告digestも照合する。
- 確認の連続は呼出し順ではなく窓の時間範囲で数える。今の窓の開始から過去へ、連鎖の開始以前に終わり、間隔が今の窓の長さ以内のflag付き窓が連続を延ばす。flagなしの窓か、それより長い間隔で切れる。連鎖と重なる窓は数えない。時間範囲のない窓は他の窓で確認できない。
- cooldown 24時間と確認2窓は抑止の既定値で、検知の閾値ではない（警報を減らす向きにだけ働く）。人が新しい版で変えられる。

### DriftReport（`report.py`）

- `factory.drift/v1`の不変documentで、自分のdigestを持たない。参照するもの：
  - candidate digest、release id
  - 設定のdigest・版・状態
  - 基準のdigest・split・mode
  - 窓のdigest、元ファイル（project相対path、digest）
  - ラベルcohortのdigestと成熟・未成熟件数
  - 6信号、総合判定、品質、診断の候補
  - `effect: diagnostic_only`、`simulated`
- 集計値だけ：統計量、件数、設定由来のfield key、digest、時刻、生成した理由文。窓で見たカテゴリ値・行id・prediction id・冪等key・本文・ラベル値は入らない。`assert_aggregate_only`が、digest以外で語彙外の文字を含む文字列や長い文字列を拒否する（補助の防御。主な保証は「データから文字列を作らない」実装）。
- 保存は`.factory/reports/drift/<hex>.json`（write-once・読取り専用・`sha256(file) == name`）。`verify_sources`は報告が名指す元ファイルを再hashし、欠落・変更を返す。再確認できない元（メモリ上のframe、元の記録がない窓）は`unverifiable source`として返す（R7）。
- **lineageへの登録は保留**：`lineage.freeze.attach_evidence`と`DocStore`は`contracts.registry`に登録されたschemaしか読めない。未登録のdocumentを`DocStore`に入れると`DocStore.iter()`全体が読めなくなるため、別の場所に置いた（「統合時に必要な変更」）。

### オフラインHTML（`html.py`）

- Evidently 0.7.23（pandas 2.3.3でimport可を確認）の`DataDriftPreset`で、設定の数値・カテゴリ入力だけ（report keyに改名、id・テキスト・ラベル・出力は渡さない）を描画する。先頭に「判定の正本はDriftReport <digest>、Evidentlyの既定閾値は何も決めない」という帯を入れ、`.factory/reports/drift/html/<hex>.html`に一度だけ書く。importが遅い（load average 55前後のこのホストで22〜70秒、CPU時間は約3秒）ため、描画するときだけimportし、検査は`slow` markerを付けた1件に限る。

### CLI（`cli.py`、`drift_app`）

- `factory drift init --case C --reference PATH [--outputs PATH] [--split train]`：既定設定（v1）を未保存なら保存し、train/devのParquetから基準を作って保存する。fileは`guard.check_reference_file`（`.factory/operator`配下、symlinkの解決先、`acceptance`で始まるpath要素、operator配下のfileと同じinodeを拒否。評価器の`check_dev_source`と同じ規則をO02内に実装）を通り、全行がsplit assignmentでそのsplitに属する必要がある（R4、errorは件数だけ）。
- `factory drift check --case C [--release R] [--since T] [--until T] [--baseline D] [--config-version N]`：exportされたeventを1 releaseの窓にして判定し、報告を保存し、抑止の判定を記録し、JSONの要約を出す。
- 終了コード：報告を書いたら0（driftは発見でありエラーではない）、実行できなければ1、project境界の外なら3。`cli/main.py`への登録は主セッションに依頼する。

## 代替案

- **EvidentlyやscipyのKSの既定閾値で判定する**：設計が禁じる（判定を外部ライブラリの既定に委ねない）。p値の基準と効果量の閾値は、このprojectの校正の結果にする。
- **PSIだけ、またはp値だけで判定する**：PSIだけでは窓の大きさで雑音の水準が変わる（小さい窓で誤警報）。p値だけでは大きな窓で無意味な差を拾う。両方を要求した。
- **基準の生の値を保存してKSを正確に計算する**：基準が行の値を持つことになる（fraudの金額など）。1001点のsketchで誤差約1/1000に抑えた。
- **BH（FDR）を既定にする**：「その窓で1件でも誤警報が出るか」を上限にするにはFWERの制御が合う。fieldが多いケース向けにBHを選択肢として残した。
- **incidentをfieldの組で分ける**：driftするfieldが窓ごとに少し変わるだけで別incidentになり、stormを防げない。信号単位にし、fieldは各判定に残る報告で見る。
- **抑止の状態を`control.sqlite`に置く**：migrationの追加が共有の`control/`に及ぶため、O02では別file（`alerts.sqlite`）にした。統合時に移してもよい。

## 検証

- `tests/unit/test_drift_stats.py`（7件）：PSI・KS・JS・χ²・Holm/Bonferroni/BHを小さい配列で手計算と照合し、scipy（`ks_2samp`、`chi2_contingency`、`jensenshannon`）とも照合する。固定binの境界の扱い、離散値でのbinの縮約、sketchの原子と正確なKSへの近さ、季節混合のCDFも検査する。
- `tests/integration/test_drift.py`：
  - S1：1つずつ注入した変化が自分の信号だけを動かす（x3の平均のずれ→input、出力の平行移動→prediction、関係の消失→concept、有病率→label_prior（APは有病率に依存するのでconceptも動き得る）、errorと遅延→operational、rejected→quality）。語彙の分離も検査する。
  - S2：dev 60窓で校正し、別seedの200窓でquality・input・predictionの誤警報率、100 cohortでlabel_priorの誤警報率がcap 0.05以下。既定（unknown）ではinconclusive。窓の不足・acceptance・simulatedを拒否し、版の保護（同じ版の別内容・親の不一致を拒否、読取り専用）を確かめる。季節基準では夜の窓の誤警報率が上限以下、全体基準では9割以上でdriftと記録する。
  - S3：500件の窓・各30回で、平均0.5σ、分散（sd×1.6）、カテゴリ比率、未知カテゴリ10%の検出力が0.8以上で、設定版に記録される。0.05σの小さな差は検出力が低いと記録される。driftはずらしたfieldだけに帰属する。
  - S4：最小件数未満の窓、unknownの設定、未成熟ラベル（全件・一部）でinconclusive。成熟後は同じcohortで劣化を検出する。`as_of`後に記録されたラベルは見えない。
  - S5：列の欠落、NaNの集中、閉じた集合の未知カテゴリ、開いた集合の未知の急増、単位誤り（範囲外）、型の破損は品質障害で、driftにならない。真の変化と品質障害が同じ窓にあれば別々に報告する。抑止台帳では品質のincidentだけが立つ。
  - S6：10窓連続のdriftで発報は1回（確認待ち1、cooldown中8）。同じ窓の再判定（別の設定版でも）は重複。no-driftで連続が切れ、cooldown後に再発報する。
  - S7：event fileから窓・報告・保存までを辿り、窓digestの再計算、元ファイルのdigest照合、変更の検出を確かめる。batchの完了jobからも報告を作る。行id・prediction id・冪等key・SMS本文・窓で見たカテゴリ値が報告に現れないこと、自由文を含む報告の保存拒否を確かめる。
- 補助：既定6ケースの読込みとunknownによる阻止、未実装の信号の明示、acceptanceからの基準の拒否、Evidentlyの描画（slow）、CLIの`init`・`check`。

## 限界・未決

- KSのp値は漸近近似で、離散値や同点の多い列では保守的になる。PSIのbinが縮約された列（2値など）は自由度が小さい。誤警報率は校正窓の大きさで測ったもので、それより小さい窓では効果量の閾値が甘くなる（p値と最小件数で抑える）。
- 季節混合は窓に含まれる季節の構成比で重み付けする。窓の中の季節と値の相関までは見ない。季節列・前年同期の扱いはO03（X21）。
- online窓ではカテゴリ・テキスト・画像の入力を見られない（`feature_summary`は数値だけ）。これらの入力driftはbatch入力か、O03の要約で扱う。
- batch窓はS03の公開関数（`describe_job`・`verify_published`・`read_manifest`）と`batch.job.load_job`、`BatchManifest`の項目名に依存する。S03がこれらを変えればO02も直す必要がある。検査は、S03の実runnerを代替predictorで動かしている（`mlops_factory.batch.run.load_predictor`の差替え。S03の内部名に依存する）。S03の実装と合わせて確かめる必要がある。
- 合成データでの誤警報率・検出力はこの合成分布での測定であり、実運用の頻度や効果を示さない（`simulated`）。
- `DriftReport`はlineageの文書storeに未登録（下記の統合作業）。
- 抑止の状態は`control.sqlite`ではなく`alerts.sqlite`にある。旧形式（`drift_incidents`表のある）台帳は移行しない（実台帳はまだない）。
- 品質の上限がunknownの間は、入力・予測・ラベル・概念の判定がすべて保留になる。既定YAMLはどのfieldにも`valid_range`を宣言していないので、単位誤りを品質障害として捕まえるにはO03か人が範囲を決める必要がある。

## 統合時に必要な変更（主セッション）

1. `src/mlops_factory/monitoring/__init__.py`（1行のdocstring）を追加する。O02の書込み範囲外で、今は名前空間packageとして動いている。
2. `cli/main.py`に`factory drift`を登録する。
3. `tests/scenarios/catalog.yaml`のX13（owner L02）に、O02の部分検査`tests/integration/test_drift.py::test_quality_failures_are_not_drift`を加える。L02の診断分岐は別に必要。
4. lineageへの登録（任意）：
   - `DriftReport`を`contracts.registry`（`MANIFEST_MODELS`か同等の表）に登録する。
   - `attach_evidence`に、candidateの`require_intact`とreleaseの記録を確かめる分岐を足す。
   - 登録すれば`DocStore`にも置ける。

## レビュー指摘の修正（2026-11-15、O02-R1〜R10）

| # | 指摘 | 修正 | 回帰検査（`tests/integration/test_drift.py::`） |
|---|---|---|---|
| R1 | 入力の品質障害が予測driftとして出る（X13） | 品質failed・未決の窓ではprediction・label_prior・conceptを保留する。総合判定は`quality_failure` | `test_quality_failure_withholds_output_and_label_signals`。S5も壊れた行を採点するよう変更 |
| R2 | batch窓が呼出し側と未検査のmanifestを信用する | S03の台帳と検証関数だけから読み、件数はmanifestから取る。case・candidate・releaseの一致を要求する | `test_batch_windows_are_read_only_from_the_verified_ledger` |
| R3 | 品質の上限がunknownでも単位誤りが入力driftになる | 品質を決められないfieldは判定を保留する。`quality_monitored: false`のfieldだけ例外 | `test_undecided_quality_blocks_drift_verdicts` |
| R4 | acceptanceが基準・校正窓になり得る | file guard（symlink・hard link・path要素）、行単位のsplit照合、窓の`split`必須化、`check`・`calibrate`での確認 | `test_acceptance_data_never_becomes_a_reference`、`test_cli_init_refuses_acceptance_files` |
| R5 | `decide`が当てはまらない校正記録を残す | 信号ごとの`signal_basis`。不一致は無効。`decide`は校正を外して閾値をunknownに戻す | `test_decisions_void_calibrations_they_invalidate` |
| R6 | 校正の拒否が発火しない（同じ窓でfitと検査） | held-out窓で誤警報率を測って記録・拒否する。品質の上限は自動設定しない。未決の最小件数は「未校正」と記録する | `test_calibration_false_alarm_rate_is_measured_out_of_sample` |
| R7 | 検査対象がなくても`verify_sources`が通る | `unverifiable source`を返す。batch窓はpathを記録する | `test_unverifiable_sources_are_reported` |
| R8 | 抑止台帳を迂回できる | 報告の設定digestを照合する。UPDATE・DELETEを拒否する。確認は時間範囲で連続する別の窓で数える | `test_alert_ledger_is_bound_to_the_report_and_append_only` |
| R9 | batchの失敗行が運用信号になる | 品質（拒否された入力）として`max_rejected_rate`と比べる。診断は`quarantine_inputs` | `test_batch_failed_rows_are_a_quality_signal` |
| R10 | ラベルcohortが窓に結び付かない | cohortに窓digestを持たせ、online窓ではeventを選び直してdigestを照合する。`check`で照合する | `test_label_cohorts_belong_to_their_window` |

- 互換性のない変更：
  - `build_baseline`は`paths`が必須で、行id（`row_id`列か`row_ids`）が要る。
  - `window_from_frame`は`split`が必須。
  - `window_from_batch(paths, config, request, result)`。
  - `calibrate(config, baseline, fit_windows, held_out_windows, ...)`。
  - `cohort_from_arrays(window, ...)`、`cohort_from_feedback(window, events, feedback, ...)`。
  - `OperationalLimits.max_failed_row_rate`は廃止し、既定YAMLからも削除した。
  - `DriftReport.verdict`に`quality_failure`を追加した。
  - `WindowRef.split`は必須で、`serving`を含む。
  - `LabelRef.window`を追加した。
- レビュー役の再現script（`scratchpad/review-o02/`）は旧APIを呼ぶため、新APIでは`TypeError`で止まる（`build_baseline`の`paths`、`window_from_frame`の`split`）。各指摘の状況は上の回帰検査で再現して確かめた。`repro_accept.py`のCLI部分は、3つのfileとも終了コード1で拒否される。
