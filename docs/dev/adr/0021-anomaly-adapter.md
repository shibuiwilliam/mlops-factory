# ADR-0021: 異常検知ケースのアダプタ（基準・比較・閾値・Predictor）

- 状態：採用（2026-11-15、U01）
- 実装：`src/mlops_factory/cases/anomaly/{__init__,features,artifacts,baseline,iforest,models,threshold,devmetrics,pipeline,candidate,predictor}.py`、`src/mlops_factory/pipelines/{stage,runner}.py`（anomalyの`train`/`predict_dev`への振分けとdeps）、`pipelines/anomaly/{dvc.yaml,params.yaml}`（runnerで再生成）
- 前提：共有interface `interfaces/predictor.py`（`LOADERS["anomaly"]`）と`interfaces/evaluation.py`（dev予測fileの配置と列）は変更していない（ADR-0014）。R01のMLflow adapter（ADR-0015）、R02の候補固定（ADR-0016）、P01のDVC DAG（ADR-0013）、D02の分割（ADR-0011）を使う。

## 背景

anomalyケース（UCI AI4I 2020、合成データ）は、正常データからの頑健な距離を基準、IsolationForestを比較とし、Average Precisionとアラート率制約下の再現率で比べる（docs/design/04-cases-data.md）。データ契約は`UDI`・`Product ID`・故障種別`TWF/HDF/PWF/OSF/RNF`・目的変数`Machine failure`を入力禁止とし、train内の正常行だけでfitすることを求める。閾値はdevで選び、候補に固定する必要がある。推論はオンラインとバッチで同じ`Predictor`を使う（S01・S03）。業務契約の損失仮定は未決（`unknown`、business_owner）で、アラート率の上限も人が決める項目である。

## 決定

### 入力列と前処理（`features.py`、`anomaly-features/1`）

- 入力はデータ契約で`role: feature`の6列（`Type`と数値5列）だけ。学習・推論とも、禁止列（上記8列）を**先に明示的にdrop**し、その後で許可列だけを選び、結果に禁止列がないことを再検査する。params `features`はデータ契約と照合し（`data.validate.check_feature_columns`）、禁止・目的変数・id列を足すと`LeakageError`、契約が故障種別列を禁止から外した場合も拒否する。
- 符号化は数値5列（float64）＋`Type`のone-hot（固定順L/M/H）の8列。未知の`Type`をゼロベクトルへ写さず拒否し、欠損・NaN・Infも拒否する。前処理は何もfitしないので、推論時に再fitするものがない。説明は`preprocess.json`として各モデルに添付し、bundleのものがコードの仕様と違えばloadを拒否する。

### 正常限定fit

- trainの`Machine failure == 0`の行だけをfitに使う。0/1以外のlabel（欠損を含む）はdata違反として止め、正常扱いしない。fitした行のrow id集合のdigest（`data.validate.FitRecord`と同じ規則）、行数、除外したtrain故障行数を`train.json`とMLflow paramに記録する。

### 基準：robust距離（`baseline.py`、model `robust-distance`、npz）

- 数値5列ごとに正常train行の中央値とMAD×1.4826を持ち、scoreはrobust zの二乗平均平方根（0が正常の中央値、大きいほど遠い）。MADが0の列は標準偏差、それも0なら1.0で代替し、代替した列数を記録する。
- `Type`は入力として検証するが距離には使わない（one-hot列のMADは0になり、代替尺度では少数のtypeが距離を支配するため）。
- |z|は`Z_CAP = 1e6`で飽和させる。極端だが有限の入力（例：1e308）を有限の最大級scoreとして採点し、overflowでinf・NaNにしない。

### 比較：IsolationForest（`iforest.py`、model `iforest`、skops）

- `n_estimators=100`、`max_samples=min(256, 正常行数)`、`max_features=1.0`、`random_state`は実験契約の`seeds[0]`（0）、`n_jobs=1`（学習は同時1件・CPU）。列名`ENCODED_NAMES`付きのDataFrameでfitし、`feature_names_in_`が入力列を記録・強制する。
- score＝`-score_samples(x)`（scikit-learnの値は正常ほど大きいので符号を反転し、**大きいほど異常**に揃える）。
- 木はfloat32で評価され、float32の範囲を超える有限値はscikit-learnが拒否する。入力を±1e30へ丸めてから渡す。木の分割点はすべて学習範囲内にあるので、学習範囲より外の値は丸めても同じ枝を通り、scoreは変わらない（テストで1e6・1e30・1e308が同じscoreになることを確認）。
- 保存はskops（pickle・joblibは使わない）。承認済みの型allowlistは`sklearn.tree._tree.Tree`だけで、loadは`get_untrusted_types`の結果がallowlistの外なら拒否する。

### byte決定的なartifact（`artifacts.py`）

- `np.savez`とskopsはzip memberに壁時計の日時を書き、skopsはさらにmember名と`__id__`をCPythonの`id()`から作るため、同じモデルでもprocessごとにbytesが変わる。npzは固定日時・固定順のzipで書き、skopsは`schema.json`の出現順に`__id__`とmember名を振り直して（1対1の対応なので同じobjectに戻る）固定日時で書き直す。書き直したarchiveを読み戻し、元のモデルと同じscoreになることを毎回確かめる。
- これにより同じtrialの再実行は同じartifact digestを生み、MLflowのparam（不変）と衝突せず、同じ内容の再固定は同じ候補digestになる。JSON（`preprocess.json`・`threshold.json`）はcanonical JSON。

### scoreの向き

- 両モデル、dev予測file（`score`）、Predictor（`anomaly_score`）すべてで「大きいほど異常」。`review_recommended`は`anomaly_score >= threshold`。

### 閾値（`threshold.py`）

- devのscore分布だけから選ぶ（labelは使わない）。予算を`floor(cap × n)`件とし、`score >= t`の件数が予算以下になる**最小の観測値**を閾値にする。同点は分割しない（同点群はまとめて警報するかしないか）ので、devのアラート率は上限を超えない。最高値の同点群だけで予算を超える場合（`cap × n < 1`を含む）は、最高値の次のfloatを閾値にする（devの警報0件）。
- **`alert_rate_cap = 0.05`は提案値**で、承認された運用点ではない。業務契約の損失仮定が未決（business_owner、G01で解決予定）のため、`pipelines/anomaly/params.yaml`に`alert_rate_cap_status: proposal_pending_business_owner`と注記を置き、同じ状態を`threshold.json`・MLflow param・候補の`inference_config`へ記録する。値を変えるとtrial keyが変わり、新しいtrialになる。

### dev指標（`devmetrics.py`）

- `average_precision`（`sklearn.metrics.average_precision_score`）と`recall_at_alert_rate`（閾値以上の故障の割合）。行0件・正常のみ・故障のみのとき`status="inconclusive"`、`value=None`とし、0や（全行故障のときのAPの自明な）1.0を出さない。inconclusiveの指標はMLflow metricにせず、tag `dev.<metric>.status`に`inconclusive`を残す。G01の指標libraryへ差し替えられるよう、この1 moduleに閉じた。
- 出力は集計値だけ（件数・陽性数・値）。行単位のlabelや予測を印字・記録しない。

### DVC stage（`pipeline.py`、`pipelines/stage.py`、`pipelines/runner.py`）

- `stage.py`は`--case anomaly`の`train`・`predict_dev`をこのアダプタへ渡す。`fixture`は従来どおり、他のcaseは引き続き終了コード69で失敗する（U02–U06が実装するまで成功扱いしない）。
- `runner.render`は、anomalyの`train`のdepsにアダプタのmodule（`__init__`・`artifacts`・`baseline`・`devmetrics`・`features`・`iforest`・`models`・`pipeline`・`threshold`）とデータ契約を、`predict_dev`のdepsにscore計算に使うmoduleを追加する（`cases/anomaly/__init__.py`の`STAGE_DEPS`）。候補固定と推論のmodule（`candidate`・`predictor`）はDAGに入れない。paramsの`train`は`seed`・`alert_rate_cap`・`alert_rate_cap_status`・`iforest`。
- `train`の出力は`.factory/work/anomaly/model/<baseline|iforest>/`に`model.npz`または`model.skops`、`preprocess.json`、`threshold.json`、`train.json`（trial key・MLflow run id・fit行・閾値・dev指標・artifact digest・code digest・入力digest・開始/終了時刻・資源）。devのscoreは保存したfileを読み戻して計算する。
- `predict_dev`は保存したartifactのdigestを`train.json`と照合してから読み、`.factory/work/anomaly/predictions/<baseline|iforest>/dev.parquet`（`row_id` str、`score` float64、label列なし）を書く。閾値を選んだときと警報件数が違えばfailする。
- P01の「工程は時計を読まない」の例外：`train`はMLflowへ記録し、`train.json`に実行の時刻と資源を書く。モデルfile自体はbyte決定的である。cache hitで復元される`train.json`は、そのartifactを作ったrunの記録そのものである。

### MLflow（ADR-0015のadapter経由）

- experiment `anomaly`、1モデル1 run。trial keyは`anomaly-<baseline|iforest>-<digest先頭20桁>`で、digestは入力features fileのdigest・特徴列・params（seed・上限・モデルのhyperparameter）・前処理仕様・train工程のcode digestから作る。同じ入力の再実行は既存のFINISHED runを見つけて同じ記録を再送する（差分なしでno-op、違えば`TrackingConflict`で止まる）。DVCのcache hitはMLflowに何もしない。
- 新規runは`RUNNING`（param・dataset参照・signature）→ artifactを`model/`へlog → `FINISHED`（metric・資源）の順に記録する。param：model id・family・seed・上限とその状態・前処理版・scoreの向き・fit行数とdigest・train行数・除外した故障行数・code digest・`hp.*`・`artifact.<file>`（digest）。metric：`dev.average_precision`・`dev.recall_at_alert_rate`（定義できるときだけ）・`dev.alert_rate`・`dev.threshold`・`dev.rows`・`resource.*`。tag：`factory.baseline`（基準はtrue）・`dev.<metric>.status`。dataset参照はtrain/devのfeatures fileのdigest（データ本体は送らない）。signatureは作った例（実データ行ではない）から推定したschemaだけ。
- 記録先は、Factoryのloopback MLflow serverが起動していればHTTP、なければ同じ`.factory/mlflow/mlflow.db`へのSQLite直結（ADR-0015のオフライン道具の扱い、serverと同時には使わない）。

### 候補の固定（`candidate.py`）

- `freeze_candidate(root, model, tracking, *, request_id, budget_reservation_id, profile="lite")`。事前に、workのartifactが`train.json`のdigestのままであること、train工程のcodeが学習時から変わっていないこと、pipelineがcopyした分割manifestが変わっていないこと、trial keyのFINISHED runがあることを確かめ、違えば`FreezeRefused`（`digest_mismatch`・`source_mismatch`・`data_integrity`・`run_not_tracked`）。
- TrialSpec（仮説・seed・device `cpu`・契約digest・分割とその親資産のmanifest）とRunRecord（job id `dvc-<trial key>`、`train.json`の時刻と資源、出力4 file）を先に組んで検証し（不正なrequest id等は`inconsistent_inputs`で、何も登録しない）、その後でMLflow registryへ`anomaly-<model id>`の数値versionを登録する（candidate key＝trial key、sourceはrunの`model/` artifact。S01のserving loaderは数値versionのない候補を配信しない）。`model_name`・`model_version`を渡してR02の`freeze`で`model/model.{npz,skops}`・`transform/preprocess.json`・`config/threshold.json`を束ねる。
- `inference_config`：`threshold`・`alert_rate_cap`・`alert_rate_cap_status`・`dev_alert_rate`・`score_direction`（`higher_is_more_anomalous`）・`alert_rule`（`anomaly_score_gte_threshold`）・`preprocess_version`。source snapshotは`dvc repro`が`dvc.lock`を書いた後のfreeze時に取るので、候補の`dvc_lock`はこの出力を固定したlockになる。
- `load_frozen(paths, digest)`は束を検証（`require_intact`）してからPredictorとして読む。

### Predictor（`predictor.py`、`LOADERS["anomaly"]`）

- `load(bundle_dir, manifest)`：case・model id、`candidate.json`のdigest、入出力schemaのdigest（このアダプタのschemaと一致すること）、各artifactのdigest、前処理仕様、`inference_config`の閾値・向き・規則と`threshold.json`の一致、skopsの型を確認し、違えば`PredictorLoadError`。`PredictorInfo.model_version`は`manifest.run.mlflow_model_version`、`candidate`は`manifest.content_digest()`、`max_batch=256`。
- `validate`：listでない入力、256件超、objectでないrecord、余分・欠けたfield、`Type`が文字列でない・未知、数値がbool・文字列・None・NaN・Inf・floatにできない巨大整数を、record番号とfield付きの`InvalidInput`で拒否する（値そのものはエラー文に出さない）。入力は変更しない。有限の極端値は拒否せず採点する。
- 出力は1 recordにつき`{"anomaly_score": float, "threshold": float, "review_recommended": bool}`、同じ順・決定的。`warmup`は作例の1件で推論する。

## 代替案

- **基準に`Type`を含める／type別の中央値**：one-hotのMADは0で、代替尺度では少数のtypeが距離を支配する。type別の統計はH（約1割）の小標本で不安定になる。基準は単純さを優先し不採用。
- **距離の集約に最大|z|**：1列の偏りしか見ない。複数の読取り値の同時の偏りを反映するRMSを採用。
- **skopsのbytesを非決定的なまま使う**：同じtrialの再実行でMLflowのparam（artifact digest）が衝突し、同内容の再固定が別の候補digestになる。不採用。
- **IsolationForestを自前でnpzへ変換**：実験契約のloaderはskopsで、scikit-learnの推論を再実装すると誤りの余地が増える。不採用。
- **devのlabelで閾値を最適化（F1等）**：損失仮定が未決で、devへの過適合を招く。上限内の最小閾値はlabelを使わない。
- **未定義の指標を0・NaNで記録**：0は「最悪の性能」と読まれ、NaNはMLflowが拒否する。`inconclusive`と`None`にした。
- **train工程でregistryへ登録**：候補にしないモデルまでversionが増える。固定するときだけ登録する。

## 限界

- テストは合成のfixture（`testing/fixtures.anomaly`）で構造と振る舞いを確かめるもので、性能の証拠ではない。実データでのdev指標は探索の値であり、受入評価（G02）ではない。
- `alert_rate_cap = 0.05`は未承認の提案値。business_ownerの決定で変えたら新しいtrialとして学習し直す。
- AI4Iは合成データで、故障は特徴量の規則から生成されている（データ契約の既知の限界）。実在設備の保全判断には使わない。
- 物理的にありえない値（負の工具摩耗など）も有限なら拒否せず採点する。範囲検査は入力契約が決まれば追加する。
- IsolationForestは1つの読取り値だけが極端な場合のscoreが基準ほど大きくならず、devの閾値を超えないことがある（テストで観測）。全読取り値が極端な場合は両モデルとも閾値を超える。
- MLflow DBだけを消してDVC cacheが残ると、cache hitでrunは作り直されず、固定は`run_not_tracked`で拒否される。回復は`dvc repro -f`で`train`を再実行する。artifactのlog中に中断すると`RUNNING`のrunが残り、再実行が同じrunを完了させる。`FAILED`になったrunは同じtrial keyで`FINISHED`にできない。
- registry versionは`freeze`の前に作るので、`freeze`が拒否されてもversionは残る（同じkeyの再送は同じversionを返す）。
- SQLite直結で作ったexperimentのartifact locationはfile URIで、後からserver経由で書くと混在する（同一Macのローカル利用を前提とする）。

## 実測（2026-11-15、実データ、devのみ）

`uv run --frozen factory pipeline run --case anomaly`（終了コード0、5工程を実行、MLflowはSQLite直結）。train 6,000行のうち正常5,797行でfitし、故障203行を除外。dev 2,000行（故障68行）で、上限0.05の閾値はどちらもdevの警報100件（0.05）。基準robust距離：AP 0.1604、recall_at_alert_rate 0.1471。比較IsolationForest：AP 0.0969、recall_at_alert_rate 0.1618。これはdevでの探索値で、受入評価・統計的比較（G01/G02）ではない。比較モデルの仮説（devのAPで基準を上回る）はこの値では支持されていない。実データでの候補の固定は行っていない（request id・予算予約を持つ実行経路がまだないため、テストの一時projectでだけ固定した）。

## 検証

`tests/integration/test_anomaly.py`（U01-S1〜S7）：禁止列を足した特徴設定・禁止を外した契約の拒否、学習済みモデルの入力列、禁止列を並べて攪乱しても同じartifactになること（S1）。fit行がtrainの正常行と一致し、train故障行の読取り値を壊しても同じartifact、正常行1件の変更では変わること、0/1以外のlabelの拒否（S1）。正常の中央値から各読取り値を学習範囲外へ動かすとscoreが上がること、外れ値を上位に並べること（APが0.9超、符号反転で0.5未満）、dev予測fileとPredictorの向きの一致（S2）。dev予測fileから再計算したアラート率が上限以下で閾値が最小であること、固定された閾値がbundleとPredictorで同じこと、workの変更後も固定値は不変で再固定は拒否・復元後は同じdigest、同点・連続値300通りでの選択の性質（S3）。不正入力14種の拒否とrecord番号、件数超過、入力の不変、極端値の有限な採点と飽和（S4）。全正常・全故障・0件で`inconclusive`、手計算の値、train工程経由でMLflow metricに値がないこと（S5）。実DVCで5工程を実行し、2 runのparam・metric・dataset・artifact digest・signature・予測fileの列を確認、2回目は全工程cache hitでrunが増えないこと（S6）。固定候補の検証、`resolve_loader`経由のload、registry version、ローカルのscoreとdev予測fileとの完全一致、出力が素のfloat/boolで`allow_nan=False`のJSONになること、S01の`serving.loader.load_predictor`が同一性検査（候補digest・case・model id・数値version・schema digest）を通してloadすること、壊した束・別caseのmanifestの拒否（S7）。

既存の`tests/integration/test_pipeline.py::test_unimplemented_training_is_not_success`は「anomalyのtrainが未実装」を前提にしていたため、未実装のcase（fraud）で同じ性質を確かめる形への書換えを主セッションへ依頼した（本taskの書込み範囲外）。

## 統合時の追加（2026-11-15、オーケストレータ）

- **指標の一本化**：`devmetrics`の値はG01の`mlops_factory.evaluation.metrics`から計算する（同じ指標の定義を2つ持たない）。再現率は候補に凍結したdevの閾値で数え、評価対象の行で切り直さない（ADR-0022）。
- **trial keyの回帰**：アラート率上限の承認（ADR-0026）で`alert_rate_cap_status`が変わったが、trial keyに含まれていなかったため既存runを再利用しようとして`TrackingConflict`になった。MLflowへparamとして記録する非派生の値はtrial keyに含める（`test_logged_status_is_part_of_the_trial_key`）。
- **共有の検査用builder**：一時projectの構築を`tests/integration/test_anomaly.py`から`src/mlops_factory/testing/anomaly.py`へ移し、S01のシナリオ7（`tests/integration/test_serving_anomaly.py`）・`make smoke`・閾値草案の検査で再利用する。
- **`make smoke CASE=anomaly`**：小fixtureでvalidate→split→features→train→predict_dev→freeze→serving loaderでのload→予測を縦断する（約12秒。project外の一時directoryで実行し、終了後に削除。`.factory/**`はsnapshotの対象外のため、その中ではfreezeできない）。
- **信頼側の評価入力**：`cases/anomaly/evaldata.py`がdev予測（labelなし）にdevのlabelとslice maskを結合する。sliceの定義は`<列> == '<値>'`だけを厳格に解釈し、コードとして評価しない。trainのdepsには含めない。
- **CLI**：`factory candidate freeze`・`factory eval propose-thresholds`・`factory serve`・`factory smoke`を追加した。
- **起動時間**：skopsはimport時にscikit-learnの全submoduleを走査して信頼型の一覧を作り、その過程で`sklearn.externals.array_api_compat.torch`経由でtorchをimportしていた（高負荷のMacで36秒中約15秒。anomalyの学習・freeze・推論・受入のすべてのprocessで発生）。`mlops_factory/skops_io.py`がtorch未loadのときだけimport中にtorchを隠す。信頼型の一覧はtorchありと同一で、その後の`import torch`も通常どおり動く（`tests/integration/test_skops_io.py`）。

## 追補（2026-11-15、M3のレビューから）

- `train`工程の`STAGE_DEPS`と`code_digest`に`src/mlops_factory/evaluation/metrics.py`を加えた。`devmetrics`はG01の指標libraryでdev指標を計算し、MLflowへ記録するためである。
- 以前は、指標の定義が変わってもDVCはcache hitで古い指標を残し、`dvc repro -f`は`TrackingConflict`で止まっていた。U03〜U06のレビューで同じ型の欠落が見つかり、anomalyにも同じ欠落があった。
- trial keyが変わるため、anomalyは次の実行で学習し直し、新しいMLflow runを作る。既存のrunと証拠は書き換えない。
