# ADR-0037: 時系列需要予測ケースのアダプタ（seasonal naive・lag/暦の回帰・rolling-origin）

- 状態：採用（2026-11-15、U03）
- 実装：`src/mlops_factory/cases/forecast/{__init__,artifacts,features,naive,hgb,models,report,pipeline,builder,candidate,predictor,evaldata}.py`、`src/mlops_factory/testing/forecast.py`、`pipelines/forecast/{dvc.yaml,params.yaml}`（`runner.render`で再生成）
- 前提：共有interfaceは変更していない（ADR-0014・ADR-0034）。`interfaces/cases.py`（forecastの入出力と規則F1–F3）、`cases/__init__.py`の入口、`interfaces/predictor.py`の`LOADERS["forecast"]`、`interfaces/evaluation.py`（dev予測fileの配置と列）をそのまま使う。分割はADR-0011（等間隔gridへのalignと欠測時間）、DAGはADR-0013、MLflowはADR-0015、候補の固定はADR-0016に従い、実装の形はanomaly（ADR-0021）に倣った（他ケースのpackageはimportせず、必要な小関数は`cases/forecast/artifacts.py`へ複製した）。

## 背景

forecastケース（UCI Bike Sharing `hour.csv`）は、翌1時間の貸出数`cnt`を予測する。data契約の規則は次のとおり。

- `casual`・`registered`は`cnt`の内訳で禁止。
- 天気（`weathersit`・`temp`・`atemp`・`hum`・`windspeed`）と`cnt`は`available_after: 1h`で、予測対象区間の値は未来情報。
- 暦（`season`・`yr`・`mnth`・`hr`・`holiday`・`weekday`・`workingday`）は将来も既知。

D02は17,544時間の等間隔gridへalignし、欠測時間を`target_missing`として残した（train 125時間、devは0時間）。実験契約は基準`seasonal-naive`（168h、json）と比較`hgb-lag`（HistGradientBoostingRegressor、skops）を定め、評価契約はMAEを主、RMSEを副、日単位のblock bootstrap、時間帯と週末のslice、`min_samples.time_blocks: 30`を定める。閾値（`min_improvement`等）は未決（evaluation_owner）。

推論はオンライン・batch・受入で同じ`Predictor`を使い、requestは起点・horizon・対象時間の暦・過去336時間の観測を持つ（ADR-0034、F1–F3）。学習時の特徴（vectorized）とrequestから計算する特徴の一致は、このケースが確かめる。

## 決定

### 時点と窓（`features.py`、`forecast-features/1`）

- 起点`t`の対象は`[t, t+1h)`の需要。`t`で既知なのは、`t-1h`以前の時間の`cnt`と天気（lag ≥ 1h）と、対象時間の暦だけとする。
- 特徴はすべて**窓**から計算する。窓は`t-336h .. t-1h`の336 slot（F1）と対象時間の暦。
  - pipelineは、hourly grid（train→devの連続した時間軸）から全起点の窓を`sliding_window_view`で作る（`Grid.windows`）。
  - Predictorは、requestから同じ配列を作る。
  - どちらも同じ`window_features`を呼ぶ。このため、F1–F3で組んだrequestの予測はdev予測fileと完全に一致する（float比較で同一、U03-S7）。
- 特徴は23列。
  - 対象時間の暦7列
  - `cnt`のlag 1・2・3・24・48・168・336h
  - 直近24h・168hの平均
  - 同時刻14日分（24h刻み）の平均
  - 直近24hの観測数
  - `t-1h`の天気5列
- 未観測のslotはNaNのまま残し、**補間しない**。平均は観測slotの和と個数で取る。`cnt`は整数なので和は加算順によらず厳密で、vectorizedと1件ずつの計算が一致する。
- 時刻は、契約の再生上の仮定に従い、名目の現地時刻をUTCとして扱う（DST変換なし）。

### 設定と契約の検査

- params：
  - `features`は`ts`・暦7列・`target_missing`。
  - 天気は`lagged_inputs`。generic features stageが`lagged_input__<c>`へ改名し、lag-only列を同区間の特徴として渡すと拒否する。
- `check_contract`は、次の場合に`LeakageError`で拒否する。
  - features設定に天気・`cnt`・`casual`・`registered`・`instant`を足した場合。
  - `casual`・`registered`・`cnt`を`lagged_inputs`として渡した場合。
  - 契約が`casual`/`registered`/`instant`/`cnt`の禁止（target・id）を外した場合。
  - 契約の`available_after`が、この特徴の使うlag（1h）より長い場合（例：`temp`を2hに変えた契約）。
- features.jsonの`lagged_inputs`は、契約のlag-only天気（各`1h`）と一致しなければ拒否する。

### 時間軸の検査（学習前、`check_time_axis`）

- train・devそれぞれについて、次をすべて検査する。
  - `ts`がaware UTCであること。
  - 時刻が正時であること。
  - 重複がなく、厳密に増加すること。
  - 1h等間隔であること。欠測時間は行として存在する必要があり、gridから行が抜けていれば拒否する。
- 加えて、次も検査する。
  - devがtrainの後に始まること。
  - `target_missing`と`cnt`の欠損が一致すること。
  - 観測値が有限かつ0以上であること。
  - 暦が時刻と一致すること（`hr`、`mnth`、日曜=0の`weekday`、`yr`=年−2011、`workingday`=平日かつ祝日でない）。
  - 観測された天気が有限であり、`weathersit`（区分の番号）が整数であること。requestでは`weathersit`を整数で送るので、pipelineとrequestが同じ値を見るための条件である。builderも整数でない`weathersit`を切り捨てず、`BuildError`で拒否する。
- 違反は全件をまとめて`TimeAxisError`にし、学習もMLflowへの記録も始めない（modelのdirectoryもexperimentも作らない）。
- 結果（各splitの先頭・末尾・grid時間数・欠測target数、境界の隙間）を`train.json`の`time_axis`に記録する。

### 基準：seasonal-naive（`naive.py`、`model.json`）

- 予測は`t-168h`（前週同時刻）の`cnt`。
- 欠けていれば固定rule **`seasonal-naive/1`** を使い、次のうち最初に得られる値をとる。
  1. `t-168h`の`cnt`
  2. `t-336h`の`cnt`
  3. trainのprofile：対象時間の暦の（曜日、時）cellにおけるtrain平均。trainの行がないcellは全体平均。
- 起点より後の値も、欠測時間の前後の補間も使わない。`fallback`は1が使えなかったときtrue。
- profileはtrainの観測時間だけでfitし、canonical JSONで保存する。

### 比較：hgb-lag（`hgb.py`、`model.skops`＋`fallback.json`）

- `HistGradientBoostingRegressor`の設定：
  - `loss=squared_error`、`max_iter=300`、`learning_rate=0.05`、`max_leaf_nodes=31`、`min_samples_leaf=20`、`l2_regularization=0`
  - `early_stopping=False`（検証分割を引かない）
  - `random_state`は実験契約の`seeds[0]`（0）
- **記録する設定＝適用する設定**（`hgb.resolve_params`）：
  - params `train.hgb`で受け付けるのは上の調整可能な6 keyだけ。型と範囲を検査し、正規化する（例：整数の学習率は1.0として適用し、そのまま記録する）。
  - 未知のkey（`max_depth`等）と固定の設定（`early_stopping`）は、無視せず`HyperparameterError`で拒否する。`train`の`seed`・`hgb`以外のkeyも拒否する。拒否は何かを読む・fitする・記録する前に起きる。
  - 解決した全keyを推定器へ渡し、構築後の`get_params()`と照合する。同じ辞書が、MLflowの`hp.*`、trial key、`train.json`の`params`、候補のconfigになる。
- fitとpredictはthreadpoolctlでOpenMP 1 threadに制限する。理由は二つ：学習は同時1件・CPU（CLAUDE.md §3）とすること、高負荷のMacでOpenMPのthreadが過剰になると極端に遅くなること（実測：制限なしでは2分で1回のfitも終わらず、制限すると約1秒）。
- 列名`FEATURE_NAMES`付きのDataFrameでfitし、`feature_names_in_`が入力列を記録・強制する。
- **必須lag**（1h・24h・168h）のどれかが欠けた起点は、モデルを使わず`seasonal-naive/1`で答える（`fallback=true`）。このruleは同じtrain profileの写しを`fallback.json`として束ねる。
- fitに使う行は、trainの観測時間のうち必須lagが揃う時間だけ（モデルが答える時間と同じ条件）。そのほかの入力（lag 336h等）のNaNは、推定器の欠損処理に任せる（補完しない）。
- 予測は0未満を0に切る。
- 保存はskops（pickle・joblibは使わない）。承認済みの型allowlistは`sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor`だけ。zipの日時・member名・`__id__`を正規化してbyte決定的にし（ADR-0021と同じ方法）、読み戻した予測が一致することを毎回確かめる。

### rolling-origin dev report（`report.py`、`dev_report.json`）

- 方式：
  - 観測targetのあるdevの全時間を起点とする（1h刻み、horizon 1h）。
  - モデルはtrainで1回だけfitし、起点ごとには再学習しない。
  - 各起点は、その時点で既知の値だけで予測する。
- 指標：
  - MAE（主）とRMSE。値はG01の`evaluation.metrics`から取る。
  - CIはG01の`evaluation.bootstrap`で計算する。契約の`ci`（`block_bootstrap`・`block: day`・2000回・95%）に従い、日を単位とするmoving blockを使う（block長は日数の立方根の切上げ）。
  - day block数が`min_samples.time_blocks`（30）未満なら`inconclusive`とし、合格扱いにしない。
- 内訳：
  - 曜日別（日曜=0）と時別のMAE・RMSE・行数
  - 契約のslice（`hr in a-b`・`<暦列> == v`を厳格に解釈し、コードとして評価しない）ごとのMAEとそのblock CI
  - coverage（devのgrid時間、評価可能時間、欠測target時間・日数）
  - fallbackの回数と段階別内訳、fallback行のMAE
- 比較モデルのreportには、基準との対応付きblock bootstrapによるMAE差（基準−比較、正なら比較が良い）を載せる。これはdevの探索値で、受入の判定（G02）ではない。
- 中身は集計値だけで、行単位のtargetや予測は載せない。

### DVC stageとMLflow（`pipeline.py`）

- `train`は次の順で処理する。
  1. 契約の検査
  2. features.jsonの検査
  3. 時間軸の検査
  4. gridと窓の作成
  5. 2モデルのfit
  6. 保存した各fileを読み戻してdev予測
  7. report
  8. MLflowへの記録
  9. `train.json`の書出し
- `predict_dev`は、artifactのdigestを照合してから読み、`predictions/<baseline|hgb>/dev.parquet`を書く。
  - 列は`row_id`・`prediction`（float64、0以上）・`fallback`（bool）で、target列は書かない。
  - 対象は評価可能なdev時間だけ。欠測targetの時間は予測せず、coverageに数える。
  - reportを計算したときの予測digestと違えばfailする。
- `STAGE_DEPS`：工程が書く・記録する値を計算または定義するproject内のfileすべて。DVCのdepsになり、`train`の一覧は`pipeline.code_digest`（trial key）に入る。
  - `train`：
    - アダプタのscore系module（`__init__`・`artifacts`・`features`・`hgb`・`models`・`naive`・`pipeline`・`report`）
    - 共有のscore系module（`canonical.py`・`skops_io.py`・`interfaces/cases.py`・`contracts/{base,contracts,registry}.py`。`contracts.py`は`ci.resamples`・`ci.level`の既定値を持つ）
    - reportの計算（`evaluation/{__init__,metrics,bootstrap}.py`・`interfaces/evaluation.py`）
    - data・evaluation契約
  - `predict_dev`：`report`と評価の計算を除く同じmoduleと、data契約。
  - `builder`・`candidate`・`predictor`・`evaldata`はDAGに入れない。
  - 工程が読み込むが値を計算しないmodule（package marker、caseの探索、paths、MLflowの記録経路とその台帳、registryが他種類の文書のためにimportするmanifest・task model）は、`NOT_VALUE_CODE`として明示する。工程のprocessが読み込んだmoduleがdeps・generic code・`NOT_VALUE_CODE`のいずれかであることを、テストが実際に工程を実行して確かめる。G04が`evaluation/`を変更しても、新しいimportがあればこのテストが止める。
- trial keyの元は次のとおり。
  - 入力features fileのdigest
  - 特徴設定
  - lagged inputs
  - params（seedとhyperparameter）
  - 前処理仕様
  - fallback rule
  - data・evaluation契約のdigest
  - train工程のcode digest

  evaluation契約を含めるのは、記録するdev指標（CI・slice）がそれに依存するため（ADR-0021の統合時の教訓：MLflowへ記録する非派生の値はkeyに含める）。同じ入力の再実行は既存のFINISHED runを再送（no-op）する。
- MLflowへの記録内容：
  - param：model id、family、seed、前処理版、horizon、窓、最小lag、fallback rule、必須lag、fit行数とdigest、trainのgrid時間・欠測数、code digest、`hp.*`、`artifact.*`
  - metric：`dev.mae`・`dev.rmse`とCI上下、`dev.rows`、`dev.coverage`、`dev.day_blocks`、`dev.fallback_rows`。比較モデルは加えて`dev.delta_mae`とCI。
  - tag：`dev.<metric>.status`
  - dataset参照：train/dev features fileのdigest
  - signature：作ったrequest例（実データ行ではない）から推定したschema
  - artifact：`model/`にmodel file・`preprocess.json`、`report/`に`dev_report.json`

### request builder（`builder.py`、エージェント側）

- F1/F2：起点の`t-336h .. t-1h`の**全時間**を昇順に出す。gridが記述しない時間（系列の開始前を含む）や未観測の時間は、`cnt`と欠けた天気をnullにする。補間しない。
- F3：`calendar`は対象時間の暦。暦のない対象時間は組めない（`BuildError`）。
- 読むのは起点より前の時間の観測と、対象時間の暦だけ。row id・対象時間の`cnt`・禁止列はrequestに入れない。
- dev parity、batch入力（`batch_table`：nullと整数型を保つArrow schemaで書く）、テストに使う。
- 信頼側（G04、`evaluation/builders.py`）は同じ規則を独自に実装する。U07で照合する。

### Predictor（`predictor.py`、`LOADERS["forecast"]`）

- 入出力schemaは`interfaces/cases.py`の`input_schema("forecast")`・`output_schema("forecast")`そのもの。束のschemaのdigestが違えばloadを拒否する。
- `InvalidInput`で拒否するもの（record番号と上位field付き、値はエラー文に出さない）：
  - 全体：listでない入力、256件超、objectでないrecord、未知・欠けたfield
  - `origin`：正時のUTC時刻でない、または年が2011〜2110の外にある（暦の`yr`＝年−2011が0〜99で表せる範囲。年1の起点では`origin − 336h`がoverflowし、batchのchunk全体が失敗していた）
  - `horizon_hours`：1以外
  - `calendar`：未知・欠け・整数でない・範囲外のfield、起点と一致しない値（`hr`・`mnth`・`weekday`・`yr`）、自己矛盾（`workingday`は「平日1〜5かつ祝日でない」ときに限り1）
  - `history`：listでない、336件超、起点以後の時刻、`t-336h`より前の時刻、正時でない時刻、重複・逆順、未知・欠けたfield、nullでも有限数でもない値（`cnt`は0以上、`weathersit`は整数）
- `workingday`の規則は、データの定義（週末でも祝日でもない日が1）そのものであり、学習時の時間軸検査と同じ規則である。train・devの14,616時間すべてがこれを満たす。信頼側builder（G04）は暦をデータ行から写すので、正当なrequestは通る。`season`は起点から正確には導けないので、範囲だけを検査する。
- 想定外のoverflow等がrecordの検査中に起きても、そのrecordだけを`InvalidInput`にする（batchの他の行を巻き込まない）。
- historyにない時間はnullの時間と同じに扱う。336件より短いhistoryも、同じ時間をnullで埋めたhistoryも、同じ予測になる。
- 出力は`{"target_time": <起点のcanonical UTC>, "prediction": float >= 0, "fallback": bool}`。
- `warmup`は作ったrequest（実データ行ではない）で推論する。

### 候補の固定（`candidate.py`）

- anomalyと同じ手順をとる（artifactとreportのdigest、train工程のcode、分割manifest、FINISHED run、MLflow registryの数値version、R02の`freeze`）。
- 束ねるもの：
  - `model/model.json`（基準）、または`model/model.skops`と`model/fallback.json`（比較）
  - `transform/preprocess.json`
- `inference_config`：
  - horizon、窓、最小lag、fallback rule、必須lag、予測の下限0、前処理版
  - devのMAEとその状態
- 既定のmodelは`hgb`（`DEFAULT_MODEL`）。

### 一時project（`testing/forecast.py`）

- `testing.fixtures.forecast`の合成データを、2012-03-12からの91日へ付け直す。暦はデータの規約に合わせて作り直す（日曜=0、`yr`、祝日1日、季節の近似）。
- 次の時間を意図的に欠測にし、D02の分割を作る。
  - devの日曜22時〜月曜1時（週境界）
  - trainの最終時間（split境界を跨ぐ1h lag）
  - 同じ月曜5時の1・2週前（両方のseasonal lagが欠ける）
- 結果はtrain 50日・dev 41日で、devは30 day block以上。
- `run_smoke(base)`（`make smoke CASE=forecast`）は、validate→split→features→train→predict_dev→freeze→serving loaderでのload→builderで組んだrequestの予測、までを縦断する。予測はdev予測fileと一致しなければならない。

## 代替案

- **起点ごとの再学習（expanding window）**：devだけで2,952回のfitになり、liteの予算（1 trialあたり10分）と「学習は同時1件」に合わない。1回のfitと、起点ごとに既知の値だけで予測する方式にした（reportに明記）。
- **欠損lagをHGBの欠損処理だけに任せる（fallbackなし）**：欠損時の振舞いが学習データの欠損分布で決まり、説明できる固定ruleにならない。必須lagが欠けたら固定ruleで答える方式にした。
- **欠測時間の線形補間・前後の平均**：欠測時間より後の観測を使うため、実験契約の禁止（「未来値による補間」）に当たる。不採用。
- **当該区間の天気（予報の代わり）**：data契約で未来情報。予報データは資産にない。直前1時間の観測値だけを使う。
- **loss=poisson**：計数に自然で、予測も正になる。devでの探索（下記）ではsquared_errorのMAEが小さかったため不採用（0未満は切る）。
- **Predictorでは`workingday`を範囲だけ検査する**（初版の判断）：初版は、起点から導けない値なので信頼側builderとの照合で正当なrequestを落とす危険がある、として範囲検査に留めた。しかし自己矛盾した暦（祝日でない火曜に`workingday=0`等）を受け付け、予測を変えてしまう（reviewで再現）。学習データはこの規則で検査しており、規則はデータの定義そのものなので、Predictorでも同じ規則を適用する方式に改めた。
- **未知のhyperparameterを無視する**：設定に書いた値が適用されないまま新しいtrialとして記録され、MLflowと候補のconfigが実際のモデルを説明しなくなる。拒否する。
- **336件未満のhistoryを拒否**：F2はbuilder側の規則。Predictorは欠けた時間をnullと同じに扱う。どちらの表現でも同じ予測になり、短い入力で予測が変わる余地を残さない。
- **欠測targetのdev時間も予測する**：評価できない予測を作るだけで、dev予測fileとlabelの対応を複雑にする。予測せずcoverageへ計上した。

## 限界

- テストは合成fixtureで構造と振る舞いを確かめるもので、性能の証拠ではない。実データでのdev値は探索の値で、受入評価（G02・G04・U07）ではない。評価契約の閾値が未決のため、受入の判定は現状inconclusiveになる。
- モデルは2012-04-30までのtrainで1回だけfitする。devの後半ほど学習時点から離れ、2012年の需要の伸び（概念drift）は`yr`と直近lagでしか追わない。profile fallbackはtrainの平均で、伸びを反映しない。
- 天気の観測も1時間の集計値で、到着の遅れは復元できない（data契約の既知の限界）。名目の現地時刻をUTCとする仮定のため、DSTの切替時刻は実時間と1時間ずれる。
- block bootstrapは日単位のmoving blockで、週を超える依存は扱わない。週末sliceは日数が少なく、fixtureでは30 block未満のため`inconclusive`になる。
- Predictorの入力検査は1 recordあたり336件の解析で、高負荷のMacで1 recordあたり約3 ms（256件で約0.8秒）。
- 実データの受入期間の暦が`hr`・`mnth`・`weekday`・`yr`の規約に従うことは、train・devの14,616時間で確かめた。受入集合は読んでいない（operator領域）。
- anomalyと同様、MLflow DBだけを消してDVC cacheが残ると、固定は`run_not_tracked`で拒否される（回復は`dvc repro -f`）。
- 評価の計算（`evaluation/metrics.py`・`bootstrap.py`）や共有moduleがcode digestに入るため、それらが変わると、学習済みのモデルは`source_mismatch`で固定できなくなり、`train`の再実行（新しいtrial）が要る。G04が`evaluation/`を変更している間はこれが起きる。モデルのbytesは同じでも、reportの値は新しいcodeで計算し直される。
- anomaly（U01）の`STAGE_DEPS`も`evaluation/metrics.py`を含まない（本taskの範囲外。主セッションへ報告した）。

## 実測（2026-11-15、実データ、devのみ）

`FACTORY_NO_NETWORK=1 uv run --frozen factory pipeline run --case forecast`（MLflowはSQLite直結）の結果：

- 初版：
  - 1回目：`dvc repro`の終了コード0、5工程を実行、11.7秒。`.factory/work/forecast/pipeline-run.json`で確認したが、この記録は2回目の実行で上書きされた。標準出力の保存に失敗したため、CLI自体の終了コードはこの回では記録できていない。
  - 2回目：CLIの終了コード0、5工程すべてcache hit、1.6秒。
- review修正後（depsとcode digestが変わったため）：
  - 1回目：CLIの終了コード0。`train`・`predict_dev`を実行し、`validate`・`split`・`features`はcache hit、30.9秒。trial keyが変わったので、MLflowには新しいrunが1モデル1件ずつ作られた（再利用なし）。
  - 2回目：CLIの終了コード0、5工程すべてcache hit、5.6秒。
  - `pipelines/forecast/dvc.lock`がこの出力を固定する。dev値は初版と同一だった（下表）。

時間軸の検査：

- train：11,664時間（2011-01-01〜2012-04-30）、欠測target 125時間
- dev：2,952時間（2012-05-01〜08-31）、欠測0時間、coverage 1.0
- 境界の隙間：0時間

fitに使った行：

- 基準のprofile：trainの観測11,539時間
- 比較：11,127時間。必須lagが欠ける412時間を除外した。

devの結果（日block 123個、block長5日、2000回、95%）：

| model | MAE（CI） | RMSE（CI） |
|---|---|---|
| seasonal-naive | 55.32（49.90〜61.85） | 94.78（85.14〜105.46） |
| hgb-lag | 36.66（35.09〜38.57） | 56.08（53.08〜59.49） |

- 比較モデルのMAE差（基準−比較）は18.66（13.99〜24.49）で、比較モデルの仮説（devのMAEが基準を下回る）はこのdev値では支持された。
- sliceのMAE（hgb-lag）：
  - 夜間（0–5時）9.59
  - 朝ピーク（6–9時）47.87
  - 日中（10–15時）37.14
  - 夕ピーク（16–19時）72.61
  - 夜（20–23時）29.40
  - 週末（36 block）34.81
  - 誤差が最大の時間は17時（MAE 103.8）。
- devには欠測時間がないため、fallbackは両モデルとも0件だった。
- 学習時間（review修正後の実行）：基準0.42秒、比較1.93秒（reportを含む）。

HistGradientBoostingの設定はdevで5通りを試して決めた（scratchで実行し、review後に同じscriptで再実行して同じ値を得た）。

| 設定 | MAE | RMSE |
|---|---|---|
| poisson | 37.2907 | 58.7684 |
| squared_error（採用） | 36.6610 | 56.0760 |
| absolute_error | 37.2921 | 57.7670 |
| poisson・600回・学習率0.03 | 37.0621 | 58.5491 |
| poisson・葉63 | 37.4734 | 59.7106 |

- 初版の表は、poissonとabsolute_errorをどちらも37.29と書いていた。これは小数2桁への丸めによるもので、値は0.0014だけ異なる（偶然の近接であり、同じ値ではない）。
- 5通りの差はMAEで1未満で、基準との差（18.66）やCI幅（約3.5）より小さい。設定の選択はdevへの小さな過適合を含みうる。
これらはdevでの探索値で、受入評価・統計的な判定（G02/G04）ではない。受入集合は読んでいない。実データでの候補の固定は行っていない（request id・予算予約を持つ実行経路がまだないため、テストの一時projectでだけ固定した）。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_forecast.py -n 4`（U03-S1〜S9の11件と、review修正の回帰3件の計14件）：

- S1 時間軸
  - 学習記録の`time_axis`が分割の実数と一致すること。
  - 行の欠落（gap、trainとdevの両方）・重複・逆順・正時でない時刻・naiveな時刻・`target_missing`の不一致・暦の時刻との不一致・`workingday`と曜日/祝日の矛盾・整数でない`weathersit`・devとtrainの重なりのそれぞれで、学習が`TimeAxisError`で止まり、modelもMLflowのexperimentも作られないこと。
  - lagged inputsの記録の欠落、天気のlagを2hにした契約を拒否すること。
- S1 打切り不変性
  - 共有の`check_point_in_time`ゲート（`available_after=1h`）を通ること。対象時間の`cnt`を読む特徴を足すとゲートが検出すること。
  - 窓の各列が時刻で引いた`t-k h`の値そのものであること。
  - 起点以後の全値（`cnt`・天気・`casual`・`registered`）を乱しても、特徴・request・両モデルの予測が変わらないこと。直前1時間の変更では変わること。
- S2 漏洩
  - 天気・`cnt`・内訳・idを特徴やlagged inputとして足すと拒否すること。禁止を外した契約、lagを延ばした契約を拒否すること。
  - generic stageの拒否と改名。
  - モデルの入力列。
  - 対象区間・その後の天気は特徴に入らず、直前の天気は入ること。
  - 対象時間の暦が特徴になること。
  - `casual`/`registered`を並べて攪乱しても、再学習のartifactと予測digestが同一であること。
  - requestの未知fieldと対象区間のentryを拒否すること。
- S3 fallback
  - devの全起点で、分割から独立に計算したruleの値と、基準・比較の予測・`fallback`が一致すること。
  - split境界・週境界・両lag欠損のfixtureの穴で各段階が使われること。
  - 隣の時間を変えても値が変わらないこと（補間しない）。
  - 両lag欠損時に（曜日、時）のtrain平均になること。
  - historyにない時間とnullの時間が同じに扱われること。
- S4 report
  - MAE・RMSE・CIの方式・回数・block長が正しいこと。
  - 曜日別・時別・sliceを、分割の暦から再計算した値と一致すること。週末が`inconclusive`になること。
  - coverageと欠測targetが予測fileに入らないこと。
  - fallbackの内訳。
  - 比較の差が独立計算と一致すること。
  - evaldataの結合。
  - 10日分では`inconclusive`になること。
  - CIが日単位で再標本化されること（振る舞いで確認）：日の中で時間の順を入れ替えてもCIは変わらず、同じ行・同じ誤差のまま日の境界を12時間ずらすとCIが変わること。行単位のbootstrapなら、どちらでも変わらない。
  - sliceの不正な定義を拒否すること。
- S5 DVC
  - 実DVCで5工程を実行し、deps（評価契約を含む）、2 runのparam（fit行数を独立計算と照合）・metric・dataset・artifact digest・report・signature、予測fileの列を確認すること。
  - 2回目は全工程cache hitであること。
  - 別processでの強制再学習が同じbytes・同じrunの再利用になること。
- S6
  - 固定候補の検証、束のschemaが`interfaces/cases.py`と同一であること、artifactとloader・skopsの型。
  - `resolve_loader`とS01の`load_predictor`経由のload、出力の型、dev予測との一致。
  - 壊した束・schemaを変えた束・別caseのmanifestの拒否。
  - 不正request 44種（起点以後の履歴、暦と起点の不一致、`workingday`と曜日/祝日の矛盾、範囲外の年の起点、horizon≠1、重複・逆順、上限超、窓外など）の拒否とrecord番号、値を出さないこと、入力の不変、整数の受理、時刻の別表記、祝日の正しい暦の受理。
- S7
  - builderのrequestがF1–F3に従うこと。
  - 全dev時間でPredictorの出力が、batch分けを変えてもdev予測fileと完全一致すること。
  - batch入力（Parquet往復）がrequestそのものであること。
  - builderが起点以後の値を読まないこと。
- S8
  - 実workerへのHTTP推論が局所のPredictorと一致すること、同じkeyの再送が保存済みの応答になること、不正requestが422になること。
  - 推論記録（request・record単位のevent・historyを含まない要約）がdurableであること。
  - batchが同じ値を出力し、不正行を同じfieldの失敗行にすること。
  - logと記録に要求値が出ないこと。
- S9
  - 実CLIの`factory smoke --case forecast`が縦断し、一時projectを消すこと。
- review修正の回帰（3件）
  - `test_out_of_range_origin_is_rejected_per_record`：年1・2010年・9999年の起点が、batchの`score_records`で該当行だけの失敗（field `origin`）になり、同じchunkの正しい行は採点されること。
  - `test_logged_hyperparameters_are_the_applied_ones`：MLflowの`hp.*`と`train.json`の`params`が、学習済み推定器の`get_params()`の値・型と一致すること。未知・固定・型違い・範囲外のhyperparameterと未知の`train` keyを、読込み・fit・記録の前に拒否すること。
  - `test_stage_code_is_tracked_by_deps_and_trial_key`：実際に`train`・`predict_dev`の工程processを走らせ、読み込まれたproject moduleがすべてdeps・generic code・`NOT_VALUE_CODE`のいずれかであること。`evaluation/bootstrap.py`の変更（block長の変更）が、新しいcode digest・trial key・run・reportになり、旧runとの`TrackingConflict`にならないこと。

## review修正（2026-11-15）

独立reviewの指摘を、次のように直した（いずれも回帰テストを追加した）。

1. 適用されないhyperparameterの記録：上の「記録する設定＝適用する設定」で修正した。
2. train工程のdepsとcode digestから評価・共有のcodeが漏れていた：`STAGE_DEPS`を拡げ、`NOT_VALUE_CODE`を明示した。
3. Predictorが自己矛盾した暦を受け付けていた：`workingday`の規則をPredictorでも適用した。
4. 年1の起点でoverflowしていた：起点の年を2011〜2110に限り、recordごとの保護を加えた。
5. `weathersit`の扱い：builderは整数に切り捨て、pipelineは元のfloatを使っていた（不一致の余地があった。再現はしていない）。時間軸の検査で整数を要求し、builderは整数でない値を拒否するようにした。
6. テストの不足：dev側のgap、`workingday`の矛盾、日blockの振る舞いの検査を追加した。block長の式をそのまま書き直していたassertionは削除した。
7. 調整表の丸め：小数4桁で再実行した値に直した。
