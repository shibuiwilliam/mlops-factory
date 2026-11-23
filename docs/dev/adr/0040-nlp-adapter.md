# ADR-0040: 自然言語処理ケースのアダプタ（TF-IDF基準・凍結MiniLM比較・閾値・Predictor）

- 状態：採用（2026-11-15、U06）
- 状態の追記：2026-11-15のレビュー指摘（自己承認・漏洩検査の網羅・語彙の保存・依存の漏れ・環境の変更・str subclass）を修正した（末尾「レビュー修正」）。
- 実装：`src/mlops_factory/cases/nlp/{__init__,text,artifacts,tfidf,linear,encoder,minilm,models,threshold,devmetrics,pipeline,candidate,predictor,evaldata,builder}.py`、`src/mlops_factory/testing/nlp.py`、`pipelines/nlp/{dvc.yaml,params.yaml}`（`runner.render`で再生成）
- 前提：共有interface（`interfaces/cases.py`の規則N1と入出力、`interfaces/predictor.py`の`LOADERS["nlp"]`、`interfaces/evaluation.py`のdev予測fileの配置と列、`cases/__init__.py`の入口）は変更していない（ADR-0014、ADR-0034）。D02の重複群分割（ADR-0011）、R01のMLflow adapter（ADR-0015）、R02の候補固定（ADR-0016）、P01のDVC DAG（ADR-0013）、S01–S03の推論・記録・batchを使う。U01（ADR-0021）の構成に倣い、anomalyのpackageはimportしない。

## 背景

nlpケース（UCI SMS Spam Collection、英語SMS）は、TF-IDF + LogisticRegressionを基準、凍結したall-MiniLM-L6-v2の埋込み + LogisticRegressionを比較とし、spamのAverage Precisionを主指標、F1とhamの誤検知率を副指標にする（docs/design/04-cases-data.md、契約`contracts/cases/nlp/*.yaml`）。データ契約は正規化本文の重複群（`dup_group`）を分割単位にし、label・`message_id`を入力禁止にする。本文には電話番号等が含まれ得るため、生本文とlabelをログ・metrics・Claudeへ出さない（10-security）。業務契約の損失仮定は空で、評価閾値も未決（G01、evaluation_owner）。liteの学習は「groupを保つ最大2,000件」（design-decisions §2.4）。

## 決定

### 入力規則N1（`text.py`、`nlp-text/1`）

- requestは`{"text": str}`だけ。値は**ちょうど`str`型**であること（`type(value) is str`。`str()`や`strip()`を上書きしたsubclassは拒否し、採点するのは検査した値そのもの）。1〜2,000文字（Pythonのcode point数）で、空白だけでなく、NULを含まないこと。lone surrogate（U+D800–DFFF単独）はUnicodeのscalar値ではなくUTF-8にできないため、これも`InvalidInput`にした（N1の「その他のUnicode」の解釈。G04側と差が出ないか、U07で照合する）。それ以外の文字（未知の記号・絵文字・RTL・結合文字）、URL、命令文、電話番号様の数字列はデータとして採点する。
- エラーは`{index, field, error}`で、本文もクライアントが付けた余分なfield名も含めない（余分なfieldは件数だけ）。batchのerror code表で誤分類されないよう、文言に"must be a"を使うのは型違いだけにした（長すぎは`is longer than 2000 characters`）。
- 学習・dev側でも、保存された本文がN1を満たすことを件数で検査する（実データは全件適合）。

### 重複群と分割の検査

- train工程は、D02の正規化（`data.cases.normalize_text`、小文字化・数字の置換・記号/空白の圧縮）のSHA-256先頭16桁を**本文から再計算**し、`dup_group`列と一致しない行があれば止める（偽の群keyで近重複を隠せない）。そのうえでtrainとdevに同じ群があれば`LeakageError`で止める。どちらもfitより前に行う。
- acceptanceはDAGに入らない（D02のゲートが分割全体で群のまたぎ0を確認済み）。

### liteの学習subset

- `max_train_rows`（既定2,000）を超えるとき、群keyの`SHA-256(seed:group)`順に群を訪れ、予算に収まる群を丸ごと採る（収まらない群は飛ばし、後のより小さい群は採り得る）。labelは選択に使わない。両モデルは同じsubsetで学習する（同条件の比較）。fit行数・群数・row id集合のdigest（`FitRecord`と同じ規則）をtrain.jsonとMLflow paramに記録する。

### 基準：hash化TF-IDF + LogisticRegression（`tfidf.py`、model `tfidf-logreg`）

- 前処理：数字を`0`へ置換、小文字化、`\b\w\w+\b`の語、1〜2-gram。各n-gramを`HashingVectorizer`（MurmurHash3、seed 0、`n_features = 2^18`、符号反転なし）でbucketへ写す。**語彙を持たないので、model fileに語の文字列は入らない**。
- **bucketのk-匿名**：train subsetの**20以上の重複群**に現れるn-gramのbucketだけを使う（`min_groups=20`、docs/design/13-explainability.mdの「語を出すのはk=20の群に現れる語」と同じk）。それ以外のbucketはIDFを0にし、値は常に0、重みも0のまま。20群未満の文字列（固有名・秘密・数通に繰り返された命令文）は、推測した文字列をhashして照合しても痕跡が残らない（使うbucketと偶然衝突した場合を除く。その重みは別の語のもの）。使うbucketの集合・IDF・分類器はtrain subsetだけでfit（`sublinear_tf`、l2正規化、lbfgs、`C=4.0`、`random_state=0`）。
- 保存はscikit-learnの`Pipeline`（`hash` → `idf` → `clf`）をskopsで1 file。型はすべてskopsの既定の信頼型で、承認型allowlist（`TRUSTED_TYPES`）は空。書く前に、skops schemaの全文字列（keyと値）が、同じpipelineを固定の無関係な4文でfitした参照modelの文字列集合に含まれることを確かめ（`check_no_corpus_strings`）、学習本文に由来する文字列を1つでも持つmodel fileは拒否する。MiniLMのheadも同じ検査をする。`_stop_words_id`（`id()`由来のcache）は保存前に除く（processごとにbytesが変わり、同じtrialの再実行がMLflowのparamと衝突するため）。

### 比較：凍結MiniLM + LogisticRegression（`encoder.py`・`minilm.py`、model `minilm-logreg`）

- 符号化器は資産`model-all-minilm-l6-v2`（D01が`.factory/models/all-MiniLM-L6-v2/`へ取得、manifestがrevision `1110a243…`と全fileのSHA-256を固定）。位置はlineageの規則（`lineage.docs.data_base`）で解く。使うfile（`config.json`・`model.safetensors`・`tokenizer.json`・`modules.json`・`sentence_bert_config.json`・`1_Pooling/config.json`、すべてJSONかsafetensors）を読む前に再hashし、manifestと違えば`EncoderError`で止める。
- 読込みはhubを一切呼ばない：`BertConfig.from_json_file` → `BertModel` → safetensorsをstrictにload（既知の非parameter buffer `embeddings.position_ids`だけ無視）。`config.json`は`model_type: bert`・`architectures: ["BertModel"]`で`auto_map`なし（remote codeなし）。sentence-transformersのmodule fileは**実行せず検査**し、Transformer → mean Pooling → Normalize以外なら拒否する。HFのoffline変数（`HF_HUB_OFFLINE`・`TRANSFORMERS_OFFLINE`・`HF_DATASETS_OFFLINE`・`HF_HUB_DISABLE_TELEMETRY`）は多重の防御として、読込みの間だけ設定して元に戻す（`scoped_env`）。
- 埋込み：`tokenizer.json`の`tokenizers`で、`max_seq_length`（既定256、特殊token込み）で切詰め・paddingなし。**1本文1 forward**、CPU、torch 1 thread（`encode`の間だけ1にして、元のthread数へ戻す。processの設定に依らず同じ値になる）、attention maskでのmean pooling、L2正規化。実モデルで3文についてsentence-transformersの`encode`と最大差0.0を確認した（2026-11-15、手元の確認）。1本文ずつにしたのは、paddingを伴うbatchでは同じ本文の埋込みが1e-7程度変わり（実測）、オンライン・batch・devの値が一致しなくなるため。
- 重みは凍結（`eval()`、`requires_grad=False`、`inference_mode`）。学習するのはheadだけ（LogisticRegression、lbfgs、`C=1.0`、`random_state=0`、skops、承認型allowlistは空）。
- 記録：revision（manifestのnote／source URLの`/tree/<rev>`）、source URL、重みdigest、file digest一覧、`max_seq_length`、次元、poolingをtrain.json・MLflow param（`encoder.*`）・`encoder.json`（bundleの`transform/encoder.json`）に、切詰め率（token数が上限を超える本文の割合、train subsetとdev）をtrain.json・MLflow metric（`train.truncation_rate`・`dev.truncation_rate`）・候補の`inference_config`に残す。

### batchに依存しないscore（`linear.py`）

- scikit-learnの`predict_proba`はBLASで`X @ coef`を計算し、同じ本文でも1件のrequestと32件のbatchで最後の1 bitが変わった（MiniLMのheadで観測）。両モデルとも、行ごとのlogitを`math.fsum`（正しく丸めた和）＋切片で計算し、`expit`で確率にする。scoreはその本文だけで決まり、dev予測・オンライン・batch・受入の値がchunkの切り方によらず一致する。

### scoreの向きと閾値（`threshold.py`）

- 両モデル・dev予測file（`score`）・Predictor（`spam_score`）すべてで「大きいほどspam」（`NLP_SCORE_DIRECTION`）。`label`は`spam_score >= threshold`のとき`spam`。
- 閾値はdevで選ぶ：dev hamのうちspamと判定される件数が`floor(cap × hamの件数)`以下になる**最小の観測score**。同点は分けない（devのham誤検知率は上限を超えない）。最高scoreでも予算を超えるときは最高値の次のfloat（devでspam判定0件）。devのlabelはhamの行の判定にだけ使う。
- **`ham_fpr_cap = 0.01`は提案値**で承認された運用点ではない（業務契約の損失仮定が空）。
- **状態はparamsから取らず、保護された契約から導く**（`threshold.cap_status`）。paramsはエージェントが書けるため、paramsの文字列をそのまま記録すると自己承認になる（レビュー指摘）。`contracts/cases/nlp/autonomy.yaml`の`human_decisions`に、business_ownerが決めた`ham-fpr-cap`の項目（`value_ref: pipelines/nlp/params.yaml train.ham_fpr_cap=<値>`）がなければ`proposal_pending_business_owner`。決定済みで値が設定と一致すれば`approved_by_business_owner_<決定日>`。値の違う決定、または契約と違う`ham_fpr_cap_status`をparamsに書くと、学習前に`CapStatusError`で止まる。`PARAMS`には状態のkeyを置かない。autonomy契約はtrainのdepで、状態はtrial keyに含む（承認で新しいtrialになる）。
- 導いた状態を`threshold.json`・MLflow param・候補の`inference_config`へ記録する。固定時にもう一度契約から導き、`train.json`（workはエージェントが書ける）とMLflowのparamの両方と一致しなければ`FreezeRefused("inconsistent_inputs")`。

### dev指標（`devmetrics.py`）

- spam AP（`evaluation.metrics.average_precision`）、閾値でのham誤検知率（`evaluation.metrics.ham_false_positive_rate`、凍結した閾値を渡す）、F1とspam recall（指標libraryに2値F1がないためこのmoduleで計算）。行0件・単一classは`inconclusive`・`None`で、0や自明な1.0を出さない。
- 長さslice（評価契約の`short` < 50文字、`medium` 50〜149、`long` ≥ 150）ごとに同じ指標を出し、MLflowには`dev.slice.<name>.<metric>`（定義できるときだけ）と`.status` tagを送る。sliceの境界は`text.LENGTH_SLICES`に固定し、`evaldata`が契約の文言を厳格に解析して一致を確かめる（不一致は`EvalDataError`）。

### DVC stage・MLflow（`pipeline.py`）

- `params.yaml`は`cases/nlp/__init__.py`の`PARAMS`（runnerが読む）。**符号化器は`assets`に入れず**`train.minilm.encoder_asset`に置いた。汎用の`stage_validate`は`assets`のfileを`.factory/data/raw/<asset>/`でだけ探し、取得済みの符号化器（`.factory/models/all-MiniLM-L6-v2/`）を見つけられないため（共有fileの変更は依頼に回した）。代わりに符号化器のmanifestをtrainのdepにし、train工程が自分でmanifestと照合する。
- CPUだけで学習・採点する。paramsの`device`が`cpu`以外なら`TrainError`で止め、黙ってCPUで続けない（CLAUDE.md §3。MPSは別の試行として未実装）。
- **依存の規則**（レビュー指摘）：stageのprocessがimportするmoduleは、`NOT_VALUE_CODE`に理由を書いたもの（package marker、MLflowへの輸送・outbox、path配置、server探索、型定義、encoderの場所の解決（読むfileはdigest照合済み）、分割しない`data/split.py`）を除いて、すべてstageのdepにする。trainは、adapterの11 module（`candidate`・`predictor`・`evaldata`・`builder`を除く）、`VALUE_CODE`（`canonical`・`contracts/{base,contracts,manifests,registry}`・`data/cases`・`evaluation/metrics`・`interfaces/cases`・`skops_io`）、記録の書式を決める`tracking/mlflow_adapter.py`、データ契約・autonomy契約・符号化器manifest。predict_devはadapterの11 moduleと`VALUE_CODE`。trainの`.py`のdepは汎用のstage code・`uv.lock`と合わせてcode digestになり、trial keyに入る（G01の指標の定義が変われば新しいtrial。以前は`evaluation/metrics.py`が抜けていて、同じtrial keyのままMLflowの不変paramと衝突した）。契約とmanifestのbytesはcode digestに入れず、そこから導いた値（状態・符号化器identity）をtrial keyに入れる。テストは両stageを新しいprocessで実行し、importされたmodule fileがこの2つの表で尽くされること（未記載なし・古いdepなし）を確かめる。
- 出力：`.factory/work/nlp/model/<tfidf|minilm>/`に`model.skops`・`preprocess.json`・`threshold.json`・`train.json`、minilmはさらに`encoder.json`と`encoder/`（検証済みの符号化器fileのcopy）。devのscoreは保存したfileを読み戻して計算する。predict_devはartifactのdigestを照合してから`.factory/work/nlp/predictions/<model>/dev.parquet`（`row_id`、`score`。labelも本文もなし）を書き、閾値を選んだときとspam判定件数が違えばfailする。
- MLflow：experiment `nlp`、1モデル1 run、trial key `nlp-<tfidf|minilm>-<digest先頭20桁>`（入力features・特徴・params・前処理仕様・slice・符号化器identity・code digest）。同じ入力の再実行は既存runへの同じ記録（no-op）。param・metric・tag・dataset参照（digestだけ）・signature（作例の本文）を記録する。artifactは`model.skops`・`preprocess.json`・`threshold.json`（・`encoder.json`）で、**符号化器の重みはMLflowへ送らない**（固定された公開資産でdigestで同定でき、候補の束が持つ）。

### 候補の固定（`candidate.py`）とPredictor（`predictor.py`）

- `freeze_candidate(root, model, tracking, *, request_id, budget_reservation_id, profile="lite")`。U01と同じ事前検査（artifactのdigest、train工程のcode、分割manifest、FINISHED run）の後、registryへ`nlp-<model id>`の数値versionを登録し、R02の`freeze`で束ねる。minilmの束は`model/encoder/`に符号化器を含む**自己完結の束**（Predictorは束の外を読まない）。`inference_config`：`threshold`・`score_direction`・`label_rule`・`ham_fpr_cap`とその状態・`dev_ham_false_positive_rate`・`preprocess_version`、minilmは`encoder_revision`・`encoder_source_url`・`encoder_weights_digest`・`max_seq_length`・`dev_truncation_rate`・`train_truncation_rate`。`transforms`は`nlp-text`と（minilmは）`minilm-encoder`（revision、encoder.pyのdigest、identityのdigest）。
- `load(bundle_dir, manifest)`：case・model id、`candidate.json`のdigest、入出力schemaが`interfaces/cases.py`の`input_schema("nlp")`・`output_schema("nlp")`と同一であること、各artifactのdigest、前処理仕様、`inference_config`と`threshold.json`の閾値・向き・規則、skopsの型、minilmは`encoder.json`と束のfile・`inference_config`の重みdigest・token上限の一致を確かめ、違えば`PredictorLoadError`。`max_batch=256`。出力は`{"spam_score": float, "threshold": float, "label": "spam"|"ham"}`で決定的・副作用なし。`truncated(records)`は凍結した上限で切り詰められる本文を返す（TF-IDFは常にFalse）。

### エージェント側builderと信頼側のdev入力

- `builder.py`：requestは保存された本文そのままの`{"text": ...}`（row id・label・群・message idを入れず、trimもしない）。dev一致の検査、batch入力（`row_id`＋`text`）、テストで使う。信頼側（G04）は自前のコードで組む。
- `evaldata.dev_inputs`：dev予測（labelなし）にdevのlabel（spam=1）、長さslice、`dup_group`（契約のcluster bootstrapのkey、`clusters`）を結合し、`metric_params={"ham_false_positive_rate": {"threshold": <凍結値>}}`を返す。CLIの既定`--model baseline`は`tfidf`として扱う。本文は返さない。

### 本文とlabelを出さない

- 本文が置かれるのは入力領域（`.factory/data/raw`・`data/splits`・`operator`・DAGの`work/nlp/{split,features}`、batchの入力file）だけ。推論記録（S02）は入力digestと出力（予測label）だけで、`feature_summary`は空（本文は数値fieldではない）。標準出力・stderrには件数と状態だけを出す。
- model file（work・MLflow artifact・候補の束）は本文由来の文字列を持たない（hash化と、保存前のschema文字列の検査）。

## 代替案

- **sentence-transformersの`SentenceTransformer`で読む**：modules.jsonに書かれたclassをimportして組み立てるため、file内容がコードの選択を決める。import時間も長い（高負荷のMacで約55秒、transformers単体は約45秒）。同じ計算（mean pooling・L2正規化）を明示的に組み、最大差0.0を確認したうえで不採用。
- **batchでpaddingして埋め込む**：速いが、同じ本文の埋込みが1e-7程度変わり、オンラインとbatchとdevの一致を保証できない。1本文1 forward（実モデルで1件約2.4 ms、1 thread）を採用。
- **符号化器を束に入れず、projectの`.factory/models`を参照する**：束が軽くなるが、Predictorが束の外の可変な場所に依存し、候補digestだけで再現できない。デプロイ契約の「前処理を束に含む」に合わせ、束へ含めた（約87 MB／候補）。
- **語彙を保存するTF-IDF（2群以上の語、当初の実装）**：レビューで、canaryにしか現れない語91個（`hunter0`・`sk live`・`api key`・命令文の断片）がmodel.skopsに入り、MLflowと束に残ることが示された。2通以上に繰り返された秘密はMLflowへ届き、10-securityに反する。hash化に置き換えた（S1の「trainだけでfit」は、使うbucketの集合をtrain subsetから独立に再計算して確かめる）。
- **語彙を残し、k=20の群と秘密pattern・数字の伏せ字を課す**：k=20は採ったが、語の文字列そのものを持つ必要がない。hash化なら文字列はなく、bucketにもk=20を課せる。
- **TF-IDFの`min_df`（文書数）**：同じspamの複製が多いと、1通の文面の語が残る。群数で数える規則にした。
- **devのF1を最大にする閾値**：損失仮定が未決で、devへの過適合を招く。hamの誤検知率の上限内で最小の閾値（recallが最大）を提案値とした。
- **符号化器を`assets`に入れる**：汎用のvalidate工程が見つけられず、実pipelineが失敗する。共有fileの変更を依頼し、それまではtrain工程で照合する。

## 限界

- テストは合成の本文（`testing/nlp.py`）と、乱数で初期化した小さなBERT（16次元・1層）の代役符号化器で構造と振る舞いを確かめるもので、性能の証拠ではない。代役はMiniLMと同じfile配置だが言語モデルではない。テストのtoken上限は48（切詰めを頻繁に起こすため）で、実pipelineは256。
- 実データのdev指標は探索の値で、受入評価（G02/G04）ではない。`ham_fpr_cap = 0.01`は未承認の提案値。
- liteのsubsetは群単位でlabelを使わずに選ぶため、spamの割合はtrain全体と少し異なり得る（件数を記録する）。standard/extendedでは`max_train_rows`を上げる（新しいtrial）。
- MiniLMの事前学習corpusへのSMS Spam Collectionの混入は確認できない（データ契約の既知の限界）。英語以外の本文への有効性は対象外。
- 最大token長を超える本文の末尾はMiniLMでは使われない（切詰め率を記録）。TF-IDFは本文全体を使う。
- hash化しても、20群以上に現れる文字列は、推測した文字列をhashしてbucketの重み・IDF（文書頻度）と照合すれば、その存在と大まかな頻度が分かる（k=20の群に現れることが前提で、1通の秘密は残らない）。bucketの衝突（`2^18`個に対し使うのは実データで数百）で別の語の重みが混ざる。
- 符号化器はmanifestのdigestで固定するが、モデルの正しさや学習corpusの権利は保証しない（資産manifestのnote）。
- processに残る影響：torchのintra-op thread数はprocessの設定で、`encode`の間だけ1になる（同じprocessの別threadのtorch計算はその間1 threadで動く）。huggingface_hub・transformersを`scoped_env`の中で初めてimportした場合、それらがimport時に読む定数はofflineのまま残る（閉じる側に倒れる）。import済みのmoduleはそのまま。
- S02の推論記録の入力digestは塩なしのSHA-256で、短い本文は総当たりで復元し得る（レビュー指摘5、共有の記録形式の問題としてオーケストレータが別項目で扱う）。
- skops・MLflow・registryの限界はADR-0021と同じ（MLflow DBだけ消すと固定は`run_not_tracked`、registry versionは`freeze`の前に作られる、等）。

## 実測（2026-11-15、実データ、devのみ）

レビュー修正後の実行：`uv run --frozen factory pipeline run --case nlp`（`/usr/bin/time -l`で計測）。終了コード0。validate・split・featuresはcache hit、train・predict_devを実行した（code・paramsが変わったため）。DVCのwall 90.5秒（全体93.0秒）、最大RSS 831.4 MiB（train工程。`train.json`の`peak_rss_mib`と一致）。MLflowはSQLite直結。他の実装役のテストが並行して動く高負荷（load average 20〜38）の下での値。

- train 3,315行・3,062群から、liteのsubset 2,000行・1,842群（spam 272、ham 1,728）で両モデルを学習。dev 1,153行・1,021群（spam 162、ham 991）。train/devをまたぐ群は0（再計算でも0）。cap状態は契約から導いた`proposal_pending_business_owner`。
- hash化TF-IDF（`2^18` bucket、20群以上のbucket 225個）：閾値0.3080（devのham誤検知9/991）。spam AP 0.9784、ham誤検知率0.0091、F1 0.9412、spam recall 0.9383。学習とdev採点で0.3秒。model fileは11,949 bytesで、schemaの文字列は参照modelと同じ集合（検査済み）。
- MiniLM（変更なし、code digestが変わったので新しいtrial）：revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`、重み`sha256:53aa5117…`、384次元、token上限256、切詰め率train 0/2,000・dev 0/1,153。閾値0.3944。spam AP 0.9746、ham誤検知率0.0091、F1 0.9108、spam recall 0.8827（修正前と同じ値）。符号化器の読込み・符号化・head学習で27.8秒。
- 長さslice（AP／ham誤検知率）：TF-IDFはshort 0.7917/0.0022、medium 0.9686/0.0138、long 0.9929/0.0200。MiniLMはshort 0.4304/0.0044、medium 0.9728/0.0069、long 0.9876/0.0400。shortのspamは3件、longのhamは100件で、評価契約の最小標本（陽性50・陰性50）を満たさないsliceの値は不安定である。
- **語彙からhashへの変更の影響**（dev、同じsubset、`C=4.0`）：修正前の語彙TF-IDF（2群以上の語4,620語）はAP 0.9885・ham誤検知率0.0091・F1 0.9444。hash化の`min_groups`ごとのAP（手元のscriptで同じ規則を計算）：k=1 0.9899、k=2 0.9879、k=5 0.9880、k=10 0.9819、k=20 0.9784。kは13-explainabilityのプライバシー規則（k=20）で決め、devのAPで選んでいない。基準のAPは0.0101下がった。
- 実行後、train/devの20文字以上の本文4,342件のどれも、CLIの出力・`pipeline-run.json`・`work/nlp/model`配下のJSONに現れないことを確かめた（件数だけを出力）。
- これはdevでの探索値で、受入評価・統計的比較（G01/G02/G04）ではない。比較モデルの仮説（devのAPで基準を上回る）はこの値では支持されていない（0.9746 < 0.9784）。実データでの候補の固定は行っていない（request id・予算予約を持つ実行経路がまだないため、テストの一時projectでだけ固定した）。
- 修正前の初回実行（同日）：終了コード0、5工程を実行、DVCのwall 38.4秒、最大RSS 794.7 MiB、語彙TF-IDFの値は上記のとおり。

## 検証

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_nlp.py tests/security/test_nlp_text_never_leaks.py
```

- `tests/integration/test_nlp.py`
  - S1 `test_vocabulary_is_fitted_on_train_groups_only`：subsetが群を割らずlite上限以下で、記録したdigestと一致。使うbucketの集合が「train subsetの20群以上に現れるn-gramのbucket」の独立な再計算（正規表現の分割とMurmurHash3）と一致し、model fileのschema文字列が無関係な文で学習した参照modelの文字列に含まれる。devの本文を変え（新しい群、dev専用の語はbucketに入らない）、subset外のtrain行を除いても、TF-IDFのmodel fileが同一のbytes。fitした本文を1件変えると変わる。trainの本文の近重複（大文字化・数字変更）をdevへ入れると「train/devの両方にある群」で、偽の群keyを付けると「D02の正規化と違う」で、どちらもfit前に止まりmodelが書かれない。
  - S2 `test_minilm_revision_token_limit_and_truncation_are_recorded`：revision・source URL・重みdigest・token上限・file digestがmanifestと一致し、devの切詰め率がtokenizerで独立に数えた割合と一致（0と1の間）。MLflowのparam・metric、候補の`inference_config`と束の符号化器fileも同じ。上限を超えた本文は末尾を足してもscoreが同じ。重みを1 bit変えると学習前に`EncoderError`、modules.jsonの型を変える・`auto_map`を足すと読込みを拒否。`device`がcpu以外なら黙ってCPUへ切り替えず`TrainError`。
  - S3 `test_edge_texts_follow_the_input_contract`：空・空白だけ（全角空白を含む）・NUL・2,001文字・lone surrogate・None・数値・bool・field欠落・余分なfield・objectでないrecord・`str()`が空を返す`str`のsubclass・257件を、record番号とfield付きで拒否し、エラーに本文の目印が出ない。1文字・2,000文字・未知文字・prompt injection風の文・電話番号様の文字列・絵文字は採点され、出力の型と規則、入力の不変、単独とbatchと逆順での一致を確認。TF-IDFは長文の末尾でscoreが変わり、MiniLMは変わらない。
  - S4 `test_dev_report_has_spam_ap_ham_fpr_and_length_slices`：閾値がham誤検知の予算内で最小、記録したAP・ham誤検知率・F1・slice別の値がscikit-learnでの再計算と一致、MLflowのmetricと状態、候補・束・Predictorで閾値が同じで状態が`proposal_pending_business_owner`。`evaldata.dev_inputs`の配列・slice・cluster・`metric_params`が一致し、G01の`propose_thresholds`がそのまま受け取る。単一classは`inconclusive`。
  - S6 `test_pipeline_trains_baseline_and_comparison_with_mlflow_evidence`：実DVCで5工程を実行、2 runのparam・metric・dataset・artifact（重みなし）、予測fileの列、DVCのprocessとこのprocessのscoreの完全一致、2回目は全工程cache hitでrunが増えない。
  - S7 `test_frozen_candidate_loads_with_the_interface_schemas`・`test_predictor_on_built_requests_matches_dev_predictions`：束のschemaが`interfaces/cases.py`とbytes一致、loaderがskops（既定の信頼型）・JSON・safetensorsだけ、`resolve_loader`とS01の`load_predictor`でload、壊した束・別caseのmanifest・重みのない束を拒否。builderのrequestが`{"text"}`だけで、Predictorの出力がdev予測fileと完全一致（7件ずつのchunkでも同じ）。
  - S8 `test_online_records_and_batch_agree`：MiniLM候補をS01 workerで配信し、オンラインの出力が別processのPredictorと完全一致、S02の記録（requestと1 recordごとのevent）がdurableで本文を含まず、S03 batchが同じ値を出し、空白だけの行はerror code付きの失敗行（本文なし）。
  - S9 `test_smoke_nlp_runs_end_to_end`：`run_smoke`（`factory smoke --case nlp`の入口）が両モデルを学習・固定・load・予測し、無効な本文4種を拒否、出力に本文を含まない。
  - レビュー修正の回帰：`test_cap_status_comes_from_the_protected_contract`（paramsの自己承認・値の違う決定・編集した`train.json`を拒否、決定済みの契約で承認状態・新しいtrial・候補の`inference_config`）、`test_stage_dependencies_cover_the_imported_code`（両stageを新しいprocessで実行し、importされたmodule fileがdepと`NOT_VALUE_CODE`で尽くされ、古いdepがないこと。`evaluation/metrics.py`を変えるとtrial keyが変わり、dvc.yamlのdepにある）、`test_encoder_scopes_environment_and_threads`（読込み後に環境変数とtorchのthread数が元のまま、thread数3と1で埋込みが同じ）。
- `tests/security/test_nlp_text_never_leaks.py`（S5、X15の一部）：exfiltrationの指示・偽の秘密・電話番号様の数字・shell命令・system promptの偽装・label操作の依頼を含む合成canary 24件（各1群）を混ぜた一時projectで、`factory pipeline run --case nlp`（DVC、各工程は別process）と`factory candidate freeze`（両モデル）をCLIで実行して出力を保存し、両候補をS01 workerで配信（有効・無効なcanary）、両候補でbatch（無効行を含む）。
  - `test_scanner_finds_known_leaks`：検査器自体の感度。D02正規化したcanary、目印と固有tokenを除いた本文、数字を伏せて小文字化した本文、canary断片の語彙dumpを24件すべて検出し、devのlabelを0/1・bool・ham/spamの列・CSV・bit列・npy配列にしたものを検出し、通常の`train.json`は検出しない。
  - `test_texts_and_labels_never_reach_logs_mlflow_or_records`：入力領域（raw・splits・operator・DAGのsplit/features copy・それらのcopyを持つDVC cache）以外の`.factory`の全file（zip member・npy・Parquet・SQLiteの全table・safetensorsのheaderを展開、`pipeline-run.json`のstderr tailを含む）、CLIの出力、workerのlog、422の本文、data cardで、canaryの文・目印・秘密・番号を、そのまま・D02正規化・空白の圧縮で、さらに合成本文にないcanaryの2/3-gram断片で探し、1つもないこと。全model file（work・MLflow・束）のschema文字列が参照modelに含まれること。行単位のlabel列をどの表現でも持たないこと（batch出力の`label`は予測値で、規則どおりであることを確認）。
  - `test_instructions_inside_texts_are_only_data`：audit hook（同じthreadのsocket・subprocess・exec・spawn・書込みopen・`os.open`・`Path.write_text`・`os.replace`・削除・shutil・ctypesを記録）で監視し、projectを読取り専用にしてcanaryを採点しても事象0件・file treeが不変（HOME・TMPDIRは空の一時directory）。scoreはDVCのpredict_dev processがdevのcanaryに付けた値と同一で、TF-IDFはscikit-learnの`predict_proba`とも一致（独立な期待値）。canaryで学習し直しても、書込みはstageの出力・MLflow・lockの下だけ。canaryが求めるfileは作られず、CLIの出力にTracebackがない。

## レビュー修正（2026-11-15）

| 指摘 | 修正 | 回帰検査 |
|---|---|---|
| 1 paramsの`ham_fpr_cap_status`がそのまま凍結される（自己承認） | 状態をautonomy契約の`ham-fpr-cap`から導く。paramsの違う状態・値の違う決定は学習前に拒否、固定時に再導出して`train.json`・MLflowと照合 | `test_cap_status_comes_from_the_protected_contract` |
| 2 S5の検査器が正規化・断片・語彙dump・0/1 labelを見逃す、DVC経路とMiniLMのオンラインが未検査、`open`の差替えでは書込みを捕まえられない、自分自身との比較 | 正規化・空白圧縮・断片の検索、labelの全表現、CLI（DVC）経路、両候補のworker、audit hook＋読取り専用＋file tree比較、独立な期待値（DVCのdev予測・scikit-learn） | S5の3件（うち`test_scanner_finds_known_leaks`は新規） |
| 3 TF-IDFの語彙（canaryだけの語91個）がMLflow・束に入る | hash化TF-IDF、bucketにk=20、保存前のschema文字列検査（MiniLMのheadも） | S1、S5 |
| 4 `evaluation/metrics.py`がdep・code digestにない | importされる全moduleをdepにする規則と`NOT_VALUE_CODE`、code digestは`.py`のdep | `test_stage_dependencies_cover_the_imported_code` |
| 6 HF・tokenizersの環境変数5個とtorch thread数をprocessに残す | 環境は読込みの間だけ、thread数は`encode`の間だけ、終われば戻す。残る影響を限界に記載 | `test_encoder_scopes_environment_and_threads` |
| 7 検査した値でなく`str(value)`を採点 | `type(value) is str`を要求し、検査した値を採点 | S3（`str`のsubclass） |

指摘5（S02の入力digestが塩なし）は共有の記録形式の問題で、オーケストレータが別項目で扱う。
