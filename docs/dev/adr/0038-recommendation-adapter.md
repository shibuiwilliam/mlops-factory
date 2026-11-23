# ADR-0038: レコメンデーションケースのアダプタ（清掃方針・人気順・item類似・SVD・ranking評価・一覧型のbatch出力）

- 状態：採用（2026-11-15、U04）
- 実装：
  - `src/mlops_factory/cases/recommendation/{__init__,cleaning,data,artifacts,models,requests,devmetrics,pipeline,candidate,predictor,evaldata}.py`
  - `src/mlops_factory/batch/run.py`（S03の出力型に`list[str]`・`list[float]`を追加）
  - `src/mlops_factory/testing/recommendation.py`（一時project・`run_smoke`）
  - `pipelines/recommendation/{dvc.yaml,params.yaml}`（`runner.render`で再生成）
- 検査：`tests/integration/test_recommendation.py`（U04-S1〜S7・S9・S10、レビュー修正の回帰6件）、`tests/integration/test_batch_lists.py`（U04-S8、回帰1件）
- 前提：共有interfaceの`interfaces/cases.py`（recommendationの入出力、規則R1–R3）、`interfaces/predictor.py`（`LOADERS["recommendation"]`）、`interfaces/evaluation.py`（ranking予測fileの`row_id`・`items`）、`cases/__init__.py`の入口は変更していない（ADR-0014・ADR-0034）。D02の分割（ADR-0011）、R01のMLflow adapter（ADR-0015）、R02の候補固定（ADR-0016）、P01のDVC DAG（ADR-0013）、S01–S03（ADR-0023・0025・0028）を使う。anomalyのアダプタ（ADR-0021）を手本にし、そのpackageはimportしない。

## 背景

recommendationケース（UCI Online Retail、2010-12〜2011-12の英国小売の明細）は、顧客の次の買物かごに入りそうな商品Top-10を出す。基準はtrain期間の人気順で、比較は疎行列のitem-item cosineとTruncatedSVD 32次元である。主指標はRecall@10、副指標はNDCG@10とcatalog coverage（docs/design/04-cases-data.md、契約`contracts/cases/recommendation/*.yaml`）。

設計（design-decisions §2.3・§2.4）の要求：

- 全train catalogに対してTop-Kを作る。
- future-only item（devで初めて売れた商品）は、正解から削除せずmissとcatalog外率に数える。
- 未閲覧の商品を負例にしない。
- cold-start顧客を評価母集団に含め、既知顧客と別のsliceで出す。
- liteでは「train以前にhashで選ぶ最大500顧客、全品揃えを保持」で学習を軽くする。

D02はinvoiceの最小時刻で分割した（train < 2011-09-01 ≤ dev < 2011-11-01 ≤ acceptance）。分割の前に、取消・数量≤0・単価≤0・非商品code・CustomerID欠損の行を除外している。除外の件数は重複計上で、元の総行数はmanifestに記録されていない（ADR-0011）。

ADR-0034は、推論に要る履歴をrequestに入れると決めた。requestは顧客自身の過去明細で、未清掃のまま渡す（規則R2）。清掃はモデルの方針として記録する。出力は一覧型（`items: list[str]`・`scores: list[float]`）で、S03のbatchは一覧型を保存できなかった（S03の残課題）。

## 決定

### 入力列とデータ（`data.py`）

- params `features`は`CustomerID`・`InvoiceNo`・`Quantity`・`InvoiceDate`・`UnitPrice`・`Country`で、features工程が目的変数`StockCode`を加える。
  - `data.validate.check_feature_columns`で、禁止列・id列がないことを確かめる。
  - 自由記述`Description`（契約ではtext・metadata）は、featuresにも入力viewにもない。読む側でも、列があれば`DataError`で拒否する。
  - `evaldata`と検査用builderは、split fileから明細の列だけを読む。
- catalog：清掃後のtrain明細の`StockCode`の重複なし・昇順の一覧。digestは、その一覧のcanonical JSONのSHA-256。
- 人気度：catalogの各itemについて、それを含むtrain invoice（basket）の数。
- lite顧客subset：
  - 清掃後のtrain明細を持つ顧客を`SHA-256("<seed>:<CustomerID>")`の順に並べ、先頭`max_customers`（500）人を選ぶ。trainだけから決まる。
  - item-cosineとSVDの行列はこのsubsetでfitする。
  - catalogと人気順は全train顧客から作る（「全品揃えを保持」）。
  - devは全dev顧客で評価する。
- 行列：顧客×item。重みは`log1p(その商品を含む使用可能invoice数)`で、repeat購入を数える。観測された購入だけが要素で、買わなかった商品は負例ではなく欠けている（`observed_purchases_only`）。

### 清掃の方針（`cleaning.py`、`recommendation-cleaning/1`）

- 1行に最大1つの理由を割り当てる。次の順で最初に当たったものを使う。理由が排他なので、件数の比率は足し合わせられる。
  1. `cancelled_invoice`：invoice番号が`C`で始まる。
  2. `non_product_code`：送料・手数料・手入力・testのcode。D02と同じ正規表現で、testで一致を確かめる。
  3. `non_positive_quantity`：数量≤0。
  4. `non_positive_price`：単価≤0。
  5. `missing_customer_id`：train明細だけ。
- requestでは、清掃を通った明細のうちcatalog外の商品も使わない（`outside_catalog`）。数えるが、別の商品へ写さない。
- 同じ方針を、train明細とrequestの履歴（Predictor）に同一に適用する。devの正解（subject basketの商品）には適用しない。
- 報告（`train.json`の`cleaning`、MLflow param `cleaning.train.*`・`cleaning.d02.*`）：
  - train明細に対する理由ごとの件数と比率。
  - D02の除外件数（split manifestから。pipelineがcopyしたmanifestのdigestと一致することを確かめる）。
  - D02の理由は重なり、元の総行数は記録されていない。そこで元の行に占める割合は、正確な上下限`count/(kept+Σcount) ≤ share ≤ count/(kept+count)`として出す。

### モデル（`models.py`、すべてnpz）

| model id | dir | 内容 |
|---|---|---|
| `popularity`（基準） | `baseline` | 人気度（train basketに占める割合） |
| `item-cosine` | `item-cosine` | 行列の列同士のcosine。各itemの上位50近傍を保存し、自分自身は常に1.0。履歴の重みwで`score_j = Σ_i w_i·sim(i,j)` |
| `svd-32` | `svd-32` | `TruncatedSVD(32, randomized, n_iter=7, random_state=seed)`。行列が小さいときは`min(32, min(shape)-1)`成分で、実効成分数を記録する。履歴は`u = V[:,h]·w`で畳み込み、`score = u·V` |

- 保存：npzに疎行列はCSRの3配列、stock codeは固定幅unicode配列で入れる。pickle・joblibは使わない。npzは固定日時・固定順のzipで書き、同じ配列は同じbytesになる。
- SVDは、BLASを1 threadに制限してfitする（`threadpoolctl`）。processごとのthread数で係数が変わらないようにするため。

### 順位づけ（`Ranker.recommend`。dev予測とPredictorで共有）

- 凍結したtrain catalogの全itemを順位づけ、重複なしで`min(k, catalog size)`件を返す。過去に買った商品も推薦してよい。
- 順序：model score降順 → train人気度降順 → stock code昇順（`score_desc,train_popularity_desc,stock_code_asc`）。全順序で、同点が残らない。
- fallback（R3）：
  - `customer_id`がnull → `unknown_customer`
  - 使える明細が1行もない → `no_usable_history`
  - どちらも、人気順と人気度scoreを返す。基準モデルは常に人気順で、fallbackの理由は同じ規則で返す（sliceを比べられるようにするため）。
- scoreは、BLASを使わない演算（要素積・numpyの和・`bincount`）で計算する。同じ履歴は、どのprocessでもbit単位で同じscoreになる。dev予測file・オンライン・batchの一致はこれに依存する。

### dev評価（`data.py`・`devmetrics.py`・`evaldata.py`）

- subject：
  - dev顧客ごとの最初のdev basket（`(InvoiceDate, InvoiceNo)`が最小のinvoice）。
  - idは`<CustomerID>:<InvoiceNo>`。dev予測fileの`row_id`で、G01へは`dev_row_ids`として渡す。
  - `as_of`はそのinvoiceの時刻。
- 正解：そのinvoiceの商品の重複なしの集合。catalog外の商品も削除しない。推薦できないのでmissになり、件数と比率（`outside_catalog_items`・`outside_catalog_rate`）を記録する。
- 履歴（dev予測用、vectorized）：
  - 顧客自身のtrain・devの明細のうち`InvoiceDate < as_of`のもの。
  - `(InvoiceDate, InvoiceNo)`のstable順（file順）に並べ、清掃の前に最新`RECO_MAX_HISTORY_LINES`行へ切る（R1）。
  - その後で清掃とcatalogを適用し、`log1p(invoice数)`にする。
  - Predictorがrequestから作る入力と同一であることをtestで照合する（上限を4行にして切り詰めも確かめた）。
- 検査（train工程）：
  - trainとdevの両方にあるinvoiceは0であること。1件でもあれば`TrainError`で、fitの前に止める。
  - subjectのbasketが自分の履歴に入らないこと。
- 指標：G01の`evaluation.metrics`から計算する。
  - Recall@10・NDCG@10：顧客block CI（評価契約の`cluster_bootstrap`・`CustomerID`、2,000 resample、95%）を付ける。G01の`ClusterSampler`と`rng_for(seed, label)`で同じ行を引き、subjectごとの値の平均を取る。`bootstrap.metric_interval`と同じ値になることをtestで確かめた。
  - catalog coverage：点推定だけを出す。resampleのsubjectはdev subjectの部分集合で、resampleのcoverageは点推定を超えない。percentile区間は点推定より下に偏り、devでは点推定が区間の外に出た（item-cosine：0.5106に対し区間0.4044–0.4374）。理由を`reason`に記録し、MLflow tag `dev.catalog_coverage.ci=none`とした。
  - slice：`known_customers`（清掃後のtrain明細がある顧客）と`cold_start`。
  - subject数が契約の`min_samples.subjects`（100）未満のときは`sample_warnings`に出す。
- `evaldata.dev_inputs`：
  - dev予測fileを、D02のdev splitから独立に導いた正解へ結合する。
  - G01の閾値草案に渡すもの：`y_true`（正解の一覧）、`scores`（順位の一覧）、slice、`clusters`（顧客）、`metric_params.catalog_coverage.catalog_size`、`dev_row_ids`。
  - G01の`propose_thresholds`が受け取れることをtestで確かめた。

### request builder（`requests.py`、エージェント側、R1–R3）

- 明細のframe（未清掃）とsubject `(customer, as_of)`から、顧客自身の`as_of`より前の明細を作る。
  - 順序は`(InvoiceDate, InvoiceNo)`のstable順。
  - 最新`RECO_MAX_HISTORY_LINES`行まで。
  - 取消・数量/単価≤0・非商品行もそのまま入れる。
- `customer_id`がnullなら、履歴は空（R3）。Predictorは、nullの`customer_id`に空でない履歴が付いたrequestを拒否する（下記）。
- `country`は、`as_of`より前の最新明細のCountryとする。予測対象basketのCountryは使わない（予測時点では未知とみなす）。モデルはcountryを使わない。G04の信頼側builderとの照合はU07で行う。
- batch入力用の`requests_table`は、型を明示したArrow表（`history: list<struct<…>>`）を作る。

### Predictor（`predictor.py`、`LOADERS["recommendation"]`）

- 入出力schemaは`interfaces/cases.py`の`input_schema("recommendation")`・`output_schema(...)`そのもので、束の`schema/*.json`と一致することをload時に確かめる。
- `validate`は、次の入力を拒否する（record番号・field付きの`InvalidInput`。値はエラー文に出さない）：
  - listでない入力、256件超
  - objectでないrecord、余分・欠けたfield
  - `customer_id`・`country`が1〜64文字の文字列でもnullでもない
  - `as_of`がUTC時刻文字列でない
  - `k`が整数（boolは不可）でない、または1..50の外
  - `history`がJSONのlistでない（tupleも不可）、または5,000行超
  - `customer_id`がnullなのに`history`が空でない。履歴は顧客自身の明細なので、顧客のない履歴は矛盾した入力とみなす。黙って無視すると、builderの誤りがfallbackに隠れる
  - 明細の5 fieldの型違い（数量は整数、単価は有限の数、文字列は非空）
  - `as_of`以後の明細（漏洩）
  - `(invoice_date, invoice_no)`の昇順でない明細
- 数量・単価が0や負の明細は型が正しければ受け付け、清掃方針で除外する。入力は変更しない。
- 出力は`{"items": list[str], "scores": list[float], "fallback": str}`。`warmup`は、catalogで最も人気のある商品1行の作例requestで推論する（実データ行ではない）。
- 返す前に、出力が宣言の制約を満たすことを確かめる（`models.check_ranking`、dev予測とPredictorの共通経路）。違反は`RankingInvariantError`（RuntimeError）で、出力を返さない。入力の誤りではなくbugとして扱う。制約は次のとおり。
  - itemsが`min(k, catalog size)`件の重複のないcatalog item
  - scoresが同じ件数の有限のfloatで、非増加
  - fallbackが宣言の値
  - fieldが3つだけ
- load時の拒否（`PredictorLoadError`）：次のどれかが一致しないとき。
  - case・model id
  - `candidate.json`のdigest
  - schemaのdigest
  - 各artifactのdigest
  - 前処理仕様（`transform/preprocess.json`）
  - npzの配列構成・catalogの昇順と一意性
  - `inference_config`の`catalog_size`・`catalog_digest`・`tie_break`と`config/ranking.json`
  - 候補の`recommendation-history` transformの版・params digest・code digest。code digest（`predictor_code_digest`）は、Predictorが実行する全module（`mlops_factory.canonical`、`cases.recommendation`の`__init__`・`artifacts`・`cleaning`・`data`・`models`・`predictor`、`interfaces/cases.py`）の内容のdigestである。違えば「固定後にPredictorのcodeが変わった。再固定せよ」として拒否する。codeの変更で、固定済み候補の出力が黙って変わることはない。型と例外classのためだけにimportするmodule（`contracts/manifests.py`・`interfaces/predictor.py`）は含めない。この分類はtestでASTから確かめる

### 候補の固定（`candidate.py`）

- 手順はanomaly（ADR-0021）と同じ。
  - 事前に確かめること：artifactのdigest、train工程のcode digest、split manifestの不変、trial keyのFINISHED run。
  - TrialSpec・RunRecordを先に検証してからMLflow registryへ`recommendation-<model id>`の数値versionを登録し、R02の`freeze`で束ねる。
- 束：`model/model.npz`・`transform/preprocess.json`・`config/ranking.json`。
- `TransformRef("recommendation-history")`の`code_digest`は`predictor_code_digest()`（上記の全module）で、`params_digest`は前処理仕様のdigest。当初は`cleaning`・`models`・`predictor`だけをhashしており、`data.weights`・`artifacts.read_npz`の変更がlineageに出なかった（レビュー指摘4）。
- `inference_config`（評価器が読む）：
  - `catalog_size`（int）・`catalog_digest`（str）
  - `default_k`・`max_k`・`tie_break`・`repeat_weight`・`preprocess_version`
  - `subset_profile`・`subset_customers`
- `DEFAULT_MODEL = "item-cosine"`。CLIの既定で、devの主指標（Recall@10）の点推定が最も高かった比較モデルを選んだ（svd-32との差は区間の中）。受入の判断ではない。

### DVC工程とMLflow（`pipeline.py`）

- `STAGE_DEPS` = `CODE_DEPS` + `DATA_DEPS`（`cases/recommendation/__init__.py`）。trainが読むもの、記録する値を左右するものは、すべてDVCのdepであり、trial keyにも入る。入力が変われば新しいtrialかDVCの再実行になり、古いtrial keyで別の値を再送して`TrackingConflict`で止まることはない（レビュー指摘1）。
  - trainの`CODE_DEPS`：
    - アダプタのmodule（`__init__`・`artifacts`・`cleaning`・`data`・`devmetrics`・`models`・`pipeline`）
    - 共有module `SHARED_CODE`：`canonical.py`、`interfaces/cases.py`（履歴上限）、`evaluation/metrics.py`・`evaluation/bootstrap.py`（dev指標と区間）
    - データ契約・評価契約
  - trainの`DATA_DEPS`：split manifest（`.factory/data/manifests/recommendation-split.manifest.json`、D02の除外件数を記録する）と`.factory/work/recommendation/split.json`。
  - predict_devのdeps：順位づけに使うmodule、`canonical.py`・`interfaces/cases.py`、`features.json`。
  - `candidate`・`predictor`・`evaldata`・`requests`はDAGに入れない。
  - `pipeline.code_digest`は、generic codeと`CODE_DEPS["train"]`の内容のdigest。データは、trial keyに別の項目として入れる。
- split manifestの扱い：
  - 当初は、`split.json`が名指すmanifest digestと現在のmanifestの全体一致を求め、manifestをdepにもtrial keyにも入れていなかった。D02の除外件数だけが変わると、DVCはtrainを飛ばし、freezeは`data_integrity`で拒否し、強制再学習は`TrackingConflict`で止まった。
  - 今は、`split.json`の各split fileのdigestがmanifestの記載と一致することを確かめる（違えばfitの前に`TrainError`）。読んだmanifestのdigestを`train.json`の`inputs.split_manifest`とtrial keyに記録する。
  - manifestの新版は、同じsplit fileの上でも新しいtrialになり、freezeも通る。
- params：`check_params`が`train`のparamsを検証し、既定値を埋める。fitの前に`TrainError`で止めるのは次のとき。
  - `k`が1..`RECO_MAX_K`の整数でない
  - seed・近傍数・SVD成分数・反復数・subset人数が範囲外の整数、または整数でない（boolも不可）
  - 未実装の`repeat_weight`・subset方法
- train：3モデルを`.factory/work/recommendation/model/<dir>/`へ書く（`model.npz`・`preprocess.json`・`ranking.json`・`train.json`）。devの順位は保存したfileを読み戻して作る。順位のdigestを`train.json`に記録する。
- predict_dev：
  - artifactのdigestを確かめてから`.factory/work/recommendation/predictions/<dir>/dev.parquet`を書く。
  - 列は`row_id` str、`items` list<string>、`scores` list<double>、`fallback` str。正解の列はない。
  - trainが評価した順位とdigestが違えばfailする。
- MLflow：experiment `recommendation`、1モデル1 run。
  - trial keyは次から作る。
    - 入力digest・特徴列・split manifestのdigest
    - 検証済みparams（seed・k・重み・CI seed・subset・hyperparameter）
    - 実効の評価設定（`evaluation_settings`：CIの方法・cluster key・水準・resample数・`min_samples.subjects`・slice名。契約の値だけでなく、codeの既定値も値として入る）
    - 前処理仕様・code digest
  - 同じ入力の再実行は既存runを再送し、cache hitは何もしない。trial keyに入らない実行時の差替え（monkeypatch等）で値が変わると、tracking storeが`TrackingConflict`で拒否する。上書きはしない（回帰testの対照）。
  - param：model id・family・catalog sizeとdigest・train行数とbasket数・subsetの設定と人数とdigest・清掃件数・`hp.*`・`artifact.*`。
  - metric：`dev.recall_at_10`・`dev.ndcg_at_10`（`.ci_low`・`.ci_high`）・`dev.catalog_coverage`・slice別の値と人数・catalog外の件数と率・`resource.*`。
  - signature：作例から推定したschemaだけ（履歴はarray<object>、出力はarray<string>・array<double>）。

### batchの一覧型出力（`batch/run.py`、S03の残課題）

- `OUTPUT_KINDS`に`list[str]`→`list_string`、`list[float]`→`list_float`を追加した。`ARROW_TYPES`は`list<string>`・`list<double>`。
- `_strict`は、scalarと同じ規則で一覧を検査する。
  - 値は`list`そのものであること。tuple・文字列・numpy配列は不可。0-dのobject配列が一覧を包んでいる場合も不可。当初はscalarと同じく展開して受け付けていた（レビュー指摘2）。
    - 一覧の水準では配列を展開しない。scalarの0-d配列の展開（オンラインのJSON化と同じ）は従来どおり。
    - そのため、0-dのobject配列が一覧を包むと、オンラインのJSON化は一覧として出すが、batchは拒否する。本ケースのPredictorは配列を返さない。
  - 要素はすべて宣言の型であること。`list_float`は有限のfloatで、int・bool・文字列・NaN・Infは不可。`list_string`はstrだけ。
  - 要素のNoneは不可。numpyのscalar要素は、scalarと同じく展開する（`np.float64`・0-dのfloat配列・`np.str_`）。
  - 一覧全体がPythonのNoneのときは、S03のscalarの規則（Noneはnullとして保存）とまったく同じに、nullとして保存する。空の一覧`[]`とは区別して保存する。
  - 違反は`invalid_prediction:<field>`でjobが失敗し、何も公開しない。
- batchが検査するのは型だけである。次の制約はbatchでは検査しない。batchはケースに依存しないため。
  - 重複のないitem
  - itemsとscoresの件数の一致
  - scoresの非増加
  - fallbackの宣言値
- これらは次の2か所で検査する。
  - エージェント側：Predictorが返す前に検査する（`check_ranking`、上記）。
  - 信頼側：受入評価器（G04）が、出力schemaの宣言（`order`・`values`）として検査する。
- それ以外のdtype（例：`list<float>`の綴り）は従来どおり拒否する。変換表は`code_digest`に含まれるので、この変更でbatchのjob keyは変わる（既存のjobの証拠は書き換えない）。
- オンライン（S01）と推論記録（S02）は、一覧型の出力をそのまま扱えた。
  - S01の`/v1/predict`はJSONで返す。
  - S02の`PredictionEvent.output`は`dict[Identifier, Any]`。
  - `feature_summary`は数値fieldの`k`だけで、履歴は要約に入らない。
  - serving側のコードは変更していない。
  - S01のbodyの上限は1 MiB（`DEFAULT_MAX_BODY_BYTES`）。5,000行の履歴を持つ最大のrecordは、1件で約630 KB（区切りを詰めたJSON）〜680 KB（既定の区切り）になる。そのような長い履歴は、オンラインでは1 requestに1件しか入らない（2件ではbodyの上限を超え、413 `payload_too_large`になる）。batchにはこの上限はない。

## 代替案

- **devの順位をPredictorだけで作る（vectorizedな履歴を作らない）**：dev予測fileとPredictorの一致が自明になり、ADR-0034の「学習時の特徴とrequestからの特徴の一致」を確かめられない。vectorizedな集計と、requestからの集計を別に実装して照合した。
- **D02の清掃済みsplitを信頼し、モデル側で清掃しない**：requestは未清掃（R2）で、Predictorが清掃しなければ取消や送料が推薦の根拠になる。方針をモデルに持たせ、trainとrequestに同じ方針を適用した。
- **D02の重複計上をそのまま比率にする**：元の総行数がないので割合を断定できない。正確な上下限で示した。
- **catalog coverageにもbootstrap区間を出す**：resampleでは点推定を超えないため、区間が系統的に下へ偏る。点推定と理由にした。
- **future-only itemを正解から外す**：Recallが上がり、未来の品揃えを評価から隠す。契約の`forbidden_changes`でもある。
- **cosineの自己類似を除く**：Online Retailでは同じ商品の再注文が多く、repeat購入を許す設計と合わない。自己類似1.0を全catalog itemに置いた（subset外の商品も自分自身の再購入で点がつく）。
- **未購入を0として行列に入れる・負例をsamplingする**：暗黙feedbackで、未閲覧を負例扱いしないという要求に反する。観測された購入だけを要素にした。
- **country別の人気順**：入力契約にcountryはあるが、cold-startの多くは履歴がなくcountryも不明（予測basketのCountryを使わない）。今回はcountryを検証だけして使わない。

## 限界

- testは合成のfixture（`testing/recommendation.fixture_lines`、30顧客・40商品＋cold-start 10人・future-only 4商品）で構造と振る舞いを確かめるもので、性能の証拠ではない。実データのdev指標は探索の値で、受入評価（G02/G04、U07）ではない。
- liteのsubset（500人）は、item-cosineとSVDの学習を軽くするための事前宣言で、全train顧客での比較はstandard以上で行う。subsetにない商品（実データで3,388中635）は、item-cosineでは自己類似の点だけになり、SVDでは成分が0になる。
- devの各顧客は1 subjectなので、顧客block bootstrapは実質的に行bootstrapと同じになる（受入でも同じ）。
- cold-start（dev 656人）は履歴がないので、全モデルが人気順で同じ値になる。比較はknown顧客で差が出る。
- `country`は、規則として予測basketより前の最新明細から取る。G04の信頼側builderが別の規則を採ると、U07の照合で差になる（モデルの出力には影響しない）。
- G01の汎用の`metric_interval`をcatalog coverageに適用すると、上に書いた偏りが出る。受入（G02）でcoverageの区間を判定に使うなら、別の方法が要る。
- 実データで候補の固定は行っていない（request id・予算予約を持つ実行経路がないため、testの一時projectでだけ固定した）。
- trial keyとDVCのdepは、ファイルの内容と実効の設定値から作る。実行時の差替え（monkeypatch等）は追跡できない。tracking storeが衝突として拒否するだけである。MLflow adapter（`tracking/mlflow_adapter.py`）の記録形式の変更もdepに入れていない（anomalyと同じ扱い。形式の互換はR01の責任）。
- 共有module（`canonical.py`・`interfaces/cases.py`・`evaluation/{metrics,bootstrap}.py`）を変更すると、推薦の学習は再実行になる。Predictorは、`canonical.py`・`interfaces/cases.py`・自packageの変更後に固定前の候補をloadしない（再固定が要る）。
- S01のbodyの上限（1 MiB）のため、長い履歴（最大5,000行で約630 KB）を持つrequestは、オンラインでは1件ずつ送る必要がある。

## 実測（2026-11-15、実データ、devのみ）

`uv run --frozen factory pipeline run --case recommendation`。

- 1回目：終了コード0、5工程を実行、`/usr/bin/time -l`で実時間21.45秒、最大RSS 667,189,248 bytes。
- `devmetrics`の変更（coverageを点推定にした）後の再実行：終了コード0、train・predict_devの2工程を実行、実時間13.14秒、最大RSS 656,572,416 bytes（train工程の`peak_rss_mib`は626）。
- レビュー修正の後の再実行：終了コード0。共有moduleとsplit manifestがdepに加わったため、train・predict_devの2工程を実行した。実時間29.16秒（load average約50の高負荷下）、最大RSS 666,583,040 bytes（train工程の`peak_rss_mib`は635）。trial keyはsplit manifestと評価設定を含む新しいkeyになり、新しいrunとして記録された。dev指標と順位はひとつ前の実行と同じで、下の値はこの実行のもの。
- その次の実行：全5工程がcache hit（4.7秒、高負荷下）。

MLflowはSQLite直結で、以前の実行のrun（それぞれのcode digest・trial key）も残っている。recommendationのrunは、1モデルにつき3件ある。

データの事実：

- train 225,558行（モデル側の清掃での除外は0。D02で清掃済み）、basket 11,342、train顧客3,314、catalog 3,388商品。
- subset 500人（購入要素25,462、そのうち商品のある列2,753）。
- dev subject 2,133（known 1,477、cold-start 656）。
- 正解の商品54,867件のうちcatalog外は3,814件（6.95%、1,020 subject）。
- 履歴の切詰め（5,000行超）は0件。trainとdevのbasket重複は0件。
- D02の除外件数：取消9,288、数量≤0 1,336、単価≤0 2,517、非商品code 2,950、CustomerID欠損135,080（重複計上）。元の行に占める割合の上下限は、取消で1.70%〜2.29%。

| model | Recall@10（95% CI） | NDCG@10（95% CI） | coverage | known Recall@10 | cold-start Recall@10 |
|---|---|---|---|---|---|
| popularity（基準） | 0.0357（0.0328–0.0387） | 0.0826（0.0774–0.0876） | 0.0030 | 0.0368 | 0.0332 |
| item-cosine | 0.0882（0.0813–0.0954） | 0.1619（0.1527–0.1711） | 0.5106 | 0.1126 | 0.0332 |
| svd-32 | 0.0877（0.0818–0.0941） | 0.1795（0.1703–0.1892） | 0.1308 | 0.1120 | 0.0332 |

これはdevでの探索値で、受入評価・統計的比較（G01/G02）ではない。

- 比較モデルの仮説「devのRecall@10で基準を上回る」は、この値では両モデルとも支持されている（区間は基準と重ならない）。
- item-cosineとsvd-32の差は区間の中にあり、どちらが良いとは言えない。

model fileはbaseline 123 KB、item-cosine 2.3 MB、svd-32 0.99 MB。

## 検証

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_recommendation.py \
  tests/integration/test_batch_lists.py tests/integration/test_batch.py \
  tests/scenarios/test_x09_batch_resume.py tests/integration/test_release.py
```

`tests/integration/test_recommendation.py`：

- **S1**：未清掃のfixture明細で、5理由の件数を独立に数えた値と一致すること、比率、D02と同じ非商品規則であること。`train.json`とMLflowのD02件数がmanifestと一致し、上下限が真の割合を含むこと。除外行（取消・送料・数量0・単価0・catalog外）を履歴へ足しても出力が変わらず、それだけの履歴は`no_usable_history`になること。builderが取消行をそのまま渡すこと。
- **S2**：
  - `catalog_size`・`catalog_digest`が独立に作ったcatalogと一致すること。k=50で全catalogを1回ずつ順位づけること。scoreが非増加であること。同点が人気度→codeの順であること（fixtureに人気度の同点があることも確認）。決定的であること。dev予測fileに重複がないこと。
  - repeat購入が推薦に現れること。個人化モデルが人気順と違うこと。
  - null id・新規id・使えない履歴のfallbackの理由、人気順と人気度score。cold-start subjectが`no_usable_history`の人気順であること。
- **S3**：
  - future-only itemが正解に残ること（known・cold-startの両方）。推薦に出ないこと。Recallが削除しない定義と一致すること。catalog外の件数と率。学習行列の要素数が観測された(顧客, 商品)の組の数と等しく、すべて正であること。
  - trainとdevのinvoiceが重ならないこと。履歴に自分のbasketと`as_of`以後の明細がないこと。invoiceを1件devへ混ぜると`TrainError`になること。
- **S4**：3指標の値が独立の正解とdev予測fileから計算した値と一致すること。Recall・NDCGの区間（全体とslice）が`metric_interval`とbit単位で一致すること。coverageのresample区間が点推定以下であること。slice別の人数と値。MLflow metricとtag。`propose_thresholds`がdev入力を受け取り、基準のRecallと一致すること。
- **S5**：実DVCで5工程を実行し、`dvc.yaml`のdepsを確認する。3 runのparam・metric・dataset・artifact digest・signature、予測fileの列と一覧型を確認する。2回目は全工程cache hitで、runが増えないこと。
- **S6**：
  - 束のschemaが`interfaces/cases.py`と同一であること。`inference_config`の型。artifactのloader。registry version。`resolve_loader`とS01の`load_predictor`でのload。出力のfieldと型。壊した束・別caseのmanifestの拒否。
  - 32種の不正request（`as_of`以後・上限超・順序違い・型違い・k・customer・country・`as_of`の形式・余分なfield等）がrecord番号とfield付きで拒否され、markerが文に出ず、入力が変わらないこと。境界の正しいrequestが受け付けられること。
- **S7**：builderのrequestが顧客自身の`as_of`より前の全明細を昇順に持つこと。3モデルでPredictorの出力（items・scores・fallback）がdev予測fileとbit単位で一致すること。上限4行での切詰めで、vectorizedの履歴とrequestからの入力が一致すること。
- **S9**：一時projectのcopyでS01 workerを起動し、HTTPの出力がローカルのPredictorと一致すること（known・cold-start・null idを含む31件）。S02の記録がdurableで、eventの`output`が一覧のまま入り、`feature_summary`は`k`だけであること。markerの取消行のinvoice番号がDB・logに出ないこと。S03のbatch（chunk 7行）が同じ一覧を`list<string>`・`list<double>`で保存すること。serverが拒否したrequestがbatchでは失敗行になること。
- **S10**：`python -m mlops_factory.cli.main smoke --case recommendation --profile lite`が縦断し、一時directoryを消すこと。
- レビュー修正の回帰（同じfile）：
  - `test_split_manifest_change_is_a_new_trial_not_a_conflict`（指摘1A）：
    - `dvc.yaml`のtrainのdepにsplit manifestと`split.json`があること。
    - split fileが同じでD02の除外件数だけが1増えたmanifestで再学習すると、3モデルとも新しいtrial key・新しいrunになり、`cleaning.d02.*`に新しい件数が記録されること。modelのartifactは同じであること。その後のfreezeが通ること。
    - manifestの記載とsplit fileのdigestが違えば、fitの前に`TrainError`になること。
  - `test_shared_code_change_is_a_new_trial_not_a_conflict`（指摘1B）：
    - `SHARED_CODE`がtrain・predict_devのdepにあること。
    - 対照：bootstrapの乱数streamをcode digestの変わらない形で差し替えると、`TrackingConflict`で拒否されること。
    - 同じ変更を`evaluation/bootstrap.py`のfile変更として行うと、code digestが変わり、新しいtrialとして記録されること。
  - `test_train_params_are_validated`（指摘6）：`k`（0・51・bool・float）、seedの欠落、近傍数・成分数・subset人数の0、未実装のsubset方法・重みが、`check_params`と、何も読まないうちのtrain工程とで拒否されること。
  - `test_ranking_invariants_fail_loudly`（指摘3）：
    - 重複・catalog外・件数不足・件数の不一致・増加・NaN・int・未宣言のfallback・余分なfieldの各出力が`check_ranking`で拒否されること。
    - 壊したfallback順と、NaNのscoreが、Predictorから`RankingInvariantError`として出ること。
  - `test_frozen_transform_names_every_predictor_module`（指摘4）：
    - 固定したtransformのcode digestが、Predictorの全moduleのdigestと一致すること。
    - それらのmoduleがimportする`mlops_factory`のmoduleが、すべてdigestの対象か、型のためだけのものであること（AST）。
    - `data.py`だけの変更でdigestが変わること。
    - code digestが違えば、loadが拒否されること。
  - `test_history_must_be_a_list_with_a_customer`（指摘5）：tupleの履歴、nullの`customer_id`と空でない履歴の組合せが、record番号付きで`history`の誤りになること。nullのidで空の履歴は`unknown_customer`になること。builderはnullのidに空の履歴を作ること。

`tests/integration/test_batch_lists.py`（S8）：

- 推薦の出力schemaで、空の一覧・50要素・unicode・-0.0・subnormal・最大のdouble・numpyのscalar要素・nullの一覧が変換なしに保存されること（floatはbit単位で比較）。
- 14種の違反（tuple・文字列・配列・int/bool/str/NaN/Inf/None要素・入れ子・scalarと一覧の取り違え）がjobを失敗させ、何も公開しないこと。
- `test_list_values_must_be_plain_lists`（レビュー指摘2）：
  - 一覧を包む0-dのobject配列（floatの一覧・strの一覧）、Noneを包む0-d配列、一覧を包む要素、Noneを包む要素がjobを失敗させること。
  - 一覧のnullとscalarのnullが、同じ出力の中でどれもnullとして保存されること。
  - numpyのscalar要素（`np.str_`・`np.float64`・0-dのfloat配列）が展開されて保存されること。itemsとscoresの件数が違っても保存されること（batchは型だけを検査する）。
