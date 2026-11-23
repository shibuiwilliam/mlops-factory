# ADR-0039: 画像認識ケースのアダプタ（PNG入力・lite標本・線形基準・小型CNN・凍結MobileNetV3の転移head）

- 状態：採用（2026-11-15、U05。2026-11-16に主セッションがU05のverify（終了0）とdoneを行った。証拠は[tasks/evidence/U05.json](../../../tasks/evidence/U05.json)）
- 実装：`src/mlops_factory/cases/vision/{__init__,png,builder,data,preprocess,runtime,artifacts,linear,cnn,transfer,models,devmetrics,pipeline,candidate,predictor,evaldata}.py`、`src/mlops_factory/testing/vision.py`、`pipelines/vision/{dvc.yaml,params.yaml}`（`runner.render(Path('.'), 'vision')`で再生成）
- 前提：共有interfaceは変更していない（ADR-0014、ADR-0034）。入出力は`interfaces/cases.py`の規則V1・V2とschema、loaderは`interfaces/predictor.py`の`LOADERS["vision"]`、dev予測fileの列は`interfaces/evaluation.py`（multiclass：`label`と`score_<k>`）。R01のMLflow adapter（ADR-0015）、R02の候補固定（ADR-0016）、P01のDVC DAG（ADR-0013）、D02の分割、B02で取得したbackbone資産を使う。U01（ADR-0021）の構成に倣い、他ケースのpackageはimportしない。

## 背景

visionケースはFashion-MNIST（28×28の8bit灰色、10クラス）を分類し、主指標はmacro-F1、副指標はaccuracyとクラス別recallである（`contracts/cases/vision/business.yaml`）。実験契約は3モデルを定める：画素の線形分類（基準、skops）、小型CNN（safetensors）、凍結したMobileNetV3-Smallの転移head（safetensors、backboneのfine-tuneは禁止）。liteではclassを保つ2,000件の学習標本とCNN 1 epochを使い、CNNと転移は同じsubsetで比べる（design-decisions §2.4）。公式test 10,000件は受入集合で、学習・devに使わない。学習と推論はCPUで行い、MPSは別の実験とする。

入力は、ケース共通の規則として先に固定されている（ADR-0034）。requestは28×28・8bit灰色のPNGのbase64（16 KiB以下）で、IHDRを画素の展開前に検査し、違反は`InvalidInput`にする（V1）。画素は生のuint8で、正規化は束の前処理だけが行う（V2）。

## 決定

### 入口と依存（`__init__.py`）

- `MODELS`：`baseline`→`linear-pixels`、`cnn`→`small-cnn`、`mobilenet`→`mobilenetv3-transfer`。`DEFAULT_MODEL = "cnn"`（`factory candidate freeze`の既定。`eval propose-thresholds`の既定`baseline`も同じ名前でそのまま動く）。
- `STAGE_DEPS["train"]`：採点・学習のmodule（`__init__`・`artifacts`・`builder`・`cnn`・`data`・`devmetrics`・`linear`・`models`・`pipeline`・`png`・`preprocess`・`runtime`・`transfer`）、**書く値・記録する値を左右する共有module**（`canonical.py`・`paths.py`・`skops_io.py`・`interfaces/cases.py`・`contracts/{base,manifests}.py`・`evaluation/metrics.py`（macro-F1・accuracy）・`lineage/docs.py`（backboneのmanifest照合））、データ契約と実験契約、**backboneのmanifestと`model.safetensors`・`config.json`**。`predict_dev`は採点のmoduleと共有の`canonical.py`・`paths.py`・`skops_io.py`・`interfaces/cases.py`。固定・推論・信頼側の評価入力（`candidate`・`predictor`・`evaldata`）はDAGに入れない。train工程がimportしても値を左右しないもの（package の`__init__.py`、契約の解析だけの`contracts/{contracts,registry,tasks}.py`、型定義の`interfaces/evaluation.py`、記録だけの`tracking/*`）は入れない。code digest（trial keyとfreeze時の照合に使う）は`STAGE_DEPS["train"]`のコードと契約から作り（共有moduleを含む）、backboneはdigestを別に記録する。
- `PARAMS`（`pipelines/vision/params.yaml`）：`assets: [fashion-mnist, vision-split]`、`train.seed: 0`（実験契約の`seeds[0]`）、`torch_threads: 2`（liteのCPUスレッド数）、`subset: {size: 2000, seed: 20261114, imbalance_ratio_limit: 1.5}`、`linear: {c: 1.0, max_iter: 200, tol: 0.0001}`、`cnn: {epochs: 1, batch_size: 64, lr: 0.001, channels: [16, 32], hflip_p: 0.5}`、`mobilenet: {backbone_asset: model-mobilenetv3_small_100, epochs: 30, batch_size: 64, lr: 0.001, weight_decay: 0.0001}`。
- **backboneを`assets`に入れなかった理由**：共有の`validate`工程は`assets`のfileを`.factory/data/raw/<asset>/`で照合するが、B02はモデルを`.factory/models/<arch>/`へ置く。入れると`validate`が「fileがない」で失敗する。代わりに`train`が、`lineage.docs.verify_data_manifest`（`model-*`資産を`.factory/models/`へ解決する共有の検査）でmanifestと全fileを照合してから読む。`validate`がこの解決を使うように直す変更は主セッションへ依頼した（下記「共有fileへの依頼」）。

### 入力の検査（`png.py`、規則V1）

1. `image_png`がstrで、文字数が`4×ceil(16384/3) = 21,848`以下（base64を復号する前に長さで拒否）。
2. 正準な標準base64（`data:`接頭辞・空白・改行・不正なpaddingは拒否、再encodeして同一）。復号後16,384 bytes以下。
3. PNG signature。最初のchunkはIHDR（長さ13）で、**宣言された幅・高さ28、bit depth 8、colour type 0、圧縮0・filter 0、非interlace**をCRCより先に検査する。続けて全chunkの長さ（残りbytesを超えれば切詰め）とCRCを確かめる。**受け付けるchunkはIHDR・連続するIDAT・最後の空のIENDだけ**で、それ以外はancillaryを含めてすべて拒否する（APNGの`acTL`/`fcTL`/`fdAT`は復号される画像を変え、`zTXt`/`iTXt`/`iCCP`は汎用decoderが展開し、`PLTE`/`tRNS`/`gAMA`/`pHYs`/`tEXt`等はこの入力では意味を持たない）。ここまで何も展開しない。
4. IDATの連結を、出力上限`28×(1+28)+1 = 813` bytesで展開する。上限を超える出力（展開爆弾。10 MBの0を圧縮した約10 KBのIDATは813 bytesで止まる）、途中で切れた・後ろに余りのあるstream、0..4以外のscanline filterを拒否する。
5. 画素は、検査し終えたこのstreamから**adapter自身が復元する**（`unfilter`：28本のscanlineのfilter 0 None・1 Sub・2 Up・3 Average・4 Paeth、1画素1 byte）。Pillow等の汎用decoderは呼ばない。検査した内容と復号する内容が同じになる。変換・resizeはしない。
- エラー文は理由だけを述べ、clientの値を引用しない。`InvalidInput`はrecord番号とfield（`image_png`、余分なfield名）を持つ。

### 前処理（`preprocess.py`、規則V2）

- `vision-pixels/1`（線形・CNN）：`(pixel/255 − mean)/std`。mean・stdは**lite学習標本の画素だけ**からfitし、`fitted_on`（行数とrow id集合のdigest）とともに`preprocess.json`へ書く。
- `vision-mobilenet/2`（転移）：**モデルカードの評価用変換**をbackboneの`config.json`（`pretrained_cfg`）から作る（timmの`resolve_data_config`＋`create_transform`と同じ規則）。`pixel/255`→`floor(input_size / crop_pct)`＝`floor(224/0.875)`＝256へカードの補間（bicubic）でresize→224へcenter crop（offset 16）→[0, 1]へclamp→灰色を3 channelへ複製→カードのchannel別mean・stdで正規化。`crop_mode`がcenter以外、補間がbicubic以外、`crop_pct`が(0, 1]の外なら拒否する。CPUで決定的にするためtorchで実装した（`interpolate`、`align_corners=False`）。timmのPIL経路との違いは、bicubicの係数（torchはa=−0.75、Pillowはa=−0.5）とresize後にuint8へ丸めないことの2点だけで、これは明示的な決定とする（PILのresizeは推論のchunkと別の数値経路になり、torch内で完結するほうが固定chunkの決定性を保てる）。最初の版（`vision-mobilenet/1`、cropなしで224へ直接resize）はdesign 04の「モデルカードの224px変換」に合わないため置き換えた。
- 束の`transform/preprocess.json`がPredictorの前処理そのもの。`config/model.json`と（torchモデルでは）safetensorsのmetadataに、学習時の前処理のdigestを記録し、束の前処理のdigestと違えばloadを拒否する（**正規化の違いを検出して配信しない**）。

### lite標本とクラス不均衡（`data.py`）

- `stratified_subset(row_ids, labels, size, seed)`：各クラスに`size × クラス比`を最大剰余法で配り（存在するクラスは最低1件）、クラス内は`sha256("<seed>:<row id>")`の順で選ぶ。row id・label・size・seedだけで決まり、fileの並びやモデルのseedに依存しない。3モデルとも同じsubsetを使い、`train.json`にrow id一覧とdigestを残す（row idだけで画素・labelは含まない）。
- `balance`：trainとsubsetのクラス別件数、最大/最小比、欠けたクラス。比が`imbalance_ratio_limit`（1.5）を超えるか欠けたクラスがあれば`imbalanced: true`とし、`train.json`・MLflow param `subset.train_imbalanced`・metric `subset.train_max_min_ratio`へ記録する。補正（重み付け・再標本）はしない。subsetに画像のないクラスがあれば`train`を止める（10クラスの出力契約を満たせない）。

### モデル

- **`linear-pixels`**（`linear.py`）：scikit-learnの`LogisticRegression`（lbfgs、`C=1.0`、`max_iter=200`、`random_state`＝seed）、BLASスレッドを`torch_threads`に制限。収束しなければ`converged: false`を記録する。skopsで保存し、U01と同じ方法でbyte決定的にする（memberの日時・順序、`__id__`の振り直し）。LogisticRegressionはskopsの既定の信頼型だけで読めるので、承認する追加型は空（`TRUSTED_TYPES = ()`）で、archiveが型を要求すればloadを拒否する。logitは`x @ coef.T + intercept`を1行ずつ計算する。
- **`small-cnn`**（`cnn.py`）：conv3×3(1→16)+ReLU+maxpool → conv3×3(16→32)+ReLU+maxpool → linear(32·7·7→10)、FP32。Adam（lr 0.001）、cross-entropy、batch 64、liteは1 epoch。初期化（PyTorch既定のkaiming uniformと同じ分布）・shuffle・augmentationはそれぞれ**局所の`torch.Generator`**（seed、seed+1、seed+2）から引き、`torch.manual_seed`は呼ばない。moduleの生成は`torch.random.fork_rng`の中で行い、globalのRNG状態を元に戻す。学習中は`torch.use_deterministic_algorithms(True)`（終了後に元の値へ戻す）。**augmentationは`fit`の中だけ**（確率0.5の左右反転）。dev採点・Predictorは反転しない。
- **`mobilenetv3-transfer`**（`transfer.py`）：
  - `resolve_backbone`：manifest（`.factory/data/manifests/model-mobilenetv3_small_100.manifest.json`）を読み、全fileをdigest照合する。revisionはsource URLの`/tree/<40桁>`（notesの`revision`と一致すること）、licenseとpublisherはmanifestから取る。`config.json`の`architecture`が`mobilenetv3_small_100`でなければ拒否する。
  - `build_backbone`：`timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=0)`（hub・network・`trust_remote_code`なし。`pretrained=False`ならhubへ接続しないので環境変数は変えない。生成は`fork_rng`の中）に、safetensorsの重みから1000クラスの`classifier.*`だけを除いてstrictにload。eval modeで全parameterの`requires_grad`をFalseにする。出力は`conv_head`後の1024次元。
  - head：`Linear(1024→10)`（局所のgeneratorで初期化）をAdam（lr 0.001、weight decay 0.0001、batch 64、30 epoch）で、subsetのbackbone特徴（一度だけ計算）に学習する。学習後にbackboneのtensorが学習前と同一であることを確かめる（違えば`train`を止める）。特徴を一度だけ計算するため、転移ではaugmentationを使わない。
  - **backboneの重みは束に含める**（`model/backbone.safetensors`、fetchしたfileをbyte単位で無変更にcopyするので、digestは資産manifestのdigestと同じ）。理由：Predictorの`load(bundle_dir, manifest)`と受入評価器（G02/G04）は検証済みの束だけを読む。digest参照にすると、束の外の`.factory/models`にPredictorが依存し、cacheの削除や再取得で固定候補が読めなくなり、R02の「束で再現・監査できる」が崩れる。費用は候補1件あたり約10 MB（liteの保存上限3 GiBに対して小さい）。

### 決定的なCPU推論（`runtime.py`、U05-S5）

- 測定（このMac、torch 2.15 CPU、2スレッド）：同じ画像のlogitが、batch 1・3とbatch 64で最後のbitが違った。batch 17・33は64と一致した。chunkの大きさを4・8・16に固定すると、位置・隣の画像・0埋めに関係なく一致した。
- そこでtorchモデルは常に**8枚の固定chunk**（最後は黒画像で埋める）で推論する。torchの呼出しはすべて`torch_threads(n)`の中で行い、スレッド数を学習時の値（`torch_threads`）にしてから、終わったら呼出し前の値へ戻す。process内のlockでこの区間を直列にするので、workerの2つの推論threadが互いのスレッド数を途中で変えることはない（同じprocessの別モデルが変えても、次の呼出しで学習時の値に戻す）。線形はlogitを1行ずつ、softmaxは全モデルでfloat64・1行ずつ計算する。これでdev予測file・1件のonline request・256件のbatch chunkが同じ値になる。
- `train`は保存したfileを読み戻してdevの確率を計算し、その配列のdigest（dtype・shape込み）を`train.json`に書く。`predict_dev`（DVCでは別process）は再びfileから計算し、digestが違えば書かずに失敗する。

### byte決定的なartifact（`artifacts.py`）

- skopsはU01と同じ正準化。safetensorsのmetadataは1 key（`factory`、canonical JSON文字列）だけにして、headerがmapの順序に依存しないようにした。npz・JSONも固定日時・canonical JSON。読込みは常にpickleなし（npzは`allow_pickle=False`、torchのtensorはsafetensorsだけ）。

### dev報告（`devmetrics.py`）

- macro-F1とaccuracyはG01の指標library（`n_classes=10`、クラスを行から推定しない）。クラス別recall、confusion matrix（行＝正解、列＝予測）、クラス別のdev件数。定義できない値（行0件、dev行のないクラス）は`inconclusive`・`None`で、0にしない。`dev_report.json`としてモデルごとに保存し、MLflowへ`dev.macro_f1`・`dev.accuracy`・`dev.recall.class_<k>`とstatus tagを記録する。

### DVC stage（`pipeline.py`）

- `train`：device `cpu`以外を拒否し、seedが実験契約のseedsにあること、3モデルのid・family・loaderが実験契約と一致すること、データ契約のlabel列を確かめる。features（`train.npz`・`dev.npz`）のshape・dtype・label範囲・row idの一意性、trainとdevが交わらないこと、**公式test（`test-<i>`）の行がないこと**を確かめる。`.factory/operator/`は一切読まない。
- 出力：`.factory/work/vision/model/<baseline|cnn|mobilenet>/`に重み（`model.skops`、`model.safetensors`、または`backbone.safetensors`＋`head.safetensors`）、`preprocess.json`、`model.json`、`dev_report.json`、`train.json`（trial key・MLflow run id・subset・fit・前処理digest・augmentationの範囲・backboneのリネージ・dev指標・devの確率のdigest・artifact digest・code digest・入力digest・時刻・資源）。
- `predict_dev`：artifact digestを照合し、devの確率を再計算してdigestを照合してから、`.factory/work/vision/predictions/<model>/dev.parquet`（`row_id` str、`label` int64、`score_0`..`score_9` float64、正解列なし）を書く。
- テストと局所的な再学習のため`train(..., only=...)`・`predict_dev(..., only=...)`で一部のモデルだけを扱える（DVCは全モデル）。

### MLflow

- experiment `vision`、1モデル1 run。trial keyは`vision-<model dir>-<digest先頭20桁>`で、入力features fileのdigest・seed・スレッド数・subsetの設定・モデルのhyperparameter・前処理版・chunk・backboneのリネージ・code digestから作る。同じ入力の再実行は既存runへ同じ記録を再送する（U01と同じ）。
- param：model id・family・seed・device・スレッド数・chunk・`subset.*`（size・seed・行数・row id digest・完全か・不均衡か）・前処理の版とdigest・augmentationの範囲・code digest・`hp.*`・`artifact.<file>`・`backbone.*`（asset・manifest・revision・license・publisher・architecture・重みとconfigのdigest）。metric：`dev.*`・`subset.train_max_min_ratio`・`fit.last_batch_loss`・`resource.*`。dataset参照はfeatures fileのdigestだけ。signatureは黒画像1枚の作例から作る（実データではない）。

### 候補の固定（`candidate.py`）

- U01と同じ事前検査（workのartifact digest、train工程のcode digest、分割manifest、FINISHED run）に加え、転移ではbackbone資産がまだmanifestと一致し、`train.json`のリネージと同じで、束へ入れる`backbone.safetensors`が資産の重みと同じdigestであることを確かめる。
- 束：`model/...`（skopsまたはsafetensors）、`transform/preprocess.json`、`config/model.json`。schemaは`interfaces.cases.input_schema("vision")`・`output_schema("vision")`と同一。
- `inference_config`：`n_classes`・`label_rule`（`argmax_of_class_probabilities`）・前処理の版とdigest・`torch_threads`・`chunk_size`・family・subsetの行数とdigest・augmentationの範囲。転移では加えて`backbone_asset`・`backbone_manifest`・`backbone_revision`・`backbone_license`・`backbone_publisher`・`backbone_architecture`・`backbone_weights_digest`・`backbone_config_digest`・`image_size`・`resize`・`crop`・`crop_pct`・`interpolation`・`channel_rule`・`timm_version`・`backbone_frozen`。`config/model.json`の`architecture`にもbackboneの重みのdigestを記録する。
- `transforms`：前処理（`vision-pixels`または`vision-mobilenet`、params digest＝束の`preprocess.json`のdigest）と、転移では`backbone.mobilenetv3_small_100`（version＝revision、params digest＝重みのdigest）。backboneのmanifestはlineageの文書storeにも入れ、digestから引けるようにした。

### Predictor（`predictor.py`、`LOADERS["vision"]`）

- `load`：case・model id、`candidate.json`、入出力schema（`interfaces/cases.py`と同一であること）、各artifactのdigestとloader、`inference_config`・候補の前処理transform（version・params digest）・`config/model.json`と束の前処理の一致、skopsの型を確かめる。転移では、**束の`backbone.safetensors`のdigestが、`inference_config.backbone_weights_digest`・`backbone.<arch>` transformのparams digest（versionは`backbone_revision`）・`config/model.json`の`architecture.backbone_weights_digest`・headのsafetensors metadataの`backbone_weights_digest`のすべてと一致すること**を確かめる（重みを差し替えてmanifestの1項目だけ書き換えた束は、記録されたrevisionのまま予測していた）。違えば`PredictorLoadError`。`max_batch = 256`。
- `validate`：V1の全検査。正規化したrecordは`{"image": (28, 28) uint8}`（生の画素）。
- `predict`：`label`（int）と`score_0`..`score_9`（float、確率の和は1±1e-6、`label`はargmax、同点は小さい番号）。`warmup`は黒画像1枚。

### エージェント側のrequest builder（`builder.py`）

- uint8画像→最小のPNG（filter 0、zlib level 9、同じ画素なら同じbytes、常にV1の範囲内）→標準base64。recordは`{"image_png": ...}`だけで、row idやlabelを含めない。batch入力（`row_id`＋`image_png`のParquet）も作る。信頼側（G04）のbuilderとは別実装で、U07で照合する。

### 信頼側のdev入力（`evaldata.py`）

- dev予測（`label`）とD02のdev正解をrow idで結合し、`scores`＝予測label、`metric_params = {"macro_f1": {"n_classes": 10}, "accuracy": {"n_classes": 10}}`、sliceは評価契約の`label == <k>`を厳格に解釈する（コードとして評価しない）。

### 検査用の一時project（`testing/vision.py`）

- `testing.fixtures.vision`の合成画像を4つのIDX file（gzip、mtime 0）として`fashion-mnist`資産にし、D02の実コードで分割する。backboneは**同じtimm構造をseed付き乱数で初期化したstand-in**（safetensors、実物と同じ`config.json`、kind `fixture`のmanifest、重みのdigestから作ったrevision）で、何もdownloadしない。一時projectにはSTAGE_DEPSの全file（共有moduleを含む）をcopyし、`subset_size`でlite標本の大きさを変えられる（テストのtemplateはtrain 270件に対して150件）。`run_smoke(base)`は3モデルの学習→dev予測→固定→serving loaderでのload→builderで作ったrequestの予測がdev予測fileと一致することを確かめる。

## 代替案

- **画素をPillowで検査・復号する**：Pillowは`MAX_IMAGE_PIXELS`を超えるまで大きな画像を受け付け、展開してから寸法を知ることになる。最初の版は自前の検査の後にPillowで復号したが、Pillowは自前の検査が無視したancillary chunkを解釈した（APNGの1×1の`fcTL`で784画素中777画素が変わり、dev 30枚すべての予測が変わった。`zTXt` 14個の15.6 KBのPNGは1件あたり14 MiBを展開した）。chunkを3種に限り、画素は自前で復元する方式に改めた。
- **ancillary chunkを許し内容を無視する**：汎用decoderを使う限り「無視した」chunkが復号結果を変えうる。V1は「それ以外はInvalidInput」としているので、許可するchunkを列挙する方式にした。PillowやG04のbuilderが書く灰色PNGはIHDR・IDAT・IENDだけである（確認済み）。
- **不正なPNGをresize・変換して受け付ける**：V1が禁じる。学習時と違う画素を黙って作ることになる。
- **backboneをdigest参照にして束に入れない**：束が自己完結しなくなる（上記）。不採用。
- **backboneを再保存（classifierを除いた形）して束に入れる**：digestが資産と一致しなくなり、「fetchした重みそのもの」をdigestで示せない。無変更のcopyにした。
- **可変batchで推論する**：batchの大きさで結果が変わることを測定した。1枚ずつの推論は1枚あたり約3倍遅い（同じMacで約73 ms対約27 ms）。固定chunkにした。
- **転移でもaugmentationを使う**：特徴を毎epoch計算し直す必要があり、liteの時間内に収まらない。不採用。
- **center cropを省いて224へ直接resizeする**（最初の版）：28×28の商品画像では縁が欠けないが、design 04の「モデルカードの224px変換」から外れ、backboneが学習時に見た尺度とも違う。カードどおりresize 256＋center crop 224に改めた（縁の約7%が切れることは限界に記す）。
- **PILでカードの変換を正確に再現する**：bicubicの係数とuint8の丸めまで一致するが、torchの外の数値経路が増え、固定chunkの決定性の検査範囲が広がる。torchで実装し、差を明記した。
- **subsetの選択にモデルのseedを使う**：seedを変えた比較でsubsetまで変わり、同じsubsetでの比較にならない。subset専用のseedにした。
- **クラス不均衡をclass weightで補正する**：Fashion-MNISTは均衡しており、補正の要否は人が決める。検出と記録だけにした。

## 限界

- テストは合成画像とランダムなstand-in backboneで構造と振る舞いを確かめるもので、性能の証拠ではない。stand-inの転移headはほぼ学習しない（特徴に情報がない）。
- 固定chunkで結果が位置に依存しないことは、このMac・torch 2.15・2スレッドでの測定に基づく経験則で、仕様上の保証ではない。別のCPUやライブラリ版で崩れれば`test_cpu_save_load_is_deterministic`と`predict_dev`のdigest照合が失敗する。スレッド数の設定はprocess全体に効く。
- 1件のonline requestでも8枚分を計算する（転移で約0.2秒、負荷下）。
- 転移の前処理はモデルカードの規則（resize 256、center crop 224、bicubic、mean/std）に従うが、timmのPIL経路とはbicubicの係数（torch a=−0.75、Pillow a=−0.5）とuint8への丸めの有無が違う。center cropで28×28画像の縁（各辺約1.75画素分）が切れる。
- ImageNetで事前学習したbackboneへのbenchmarkの混入は確認できない（データ契約の既知の限界）。license（apache-2.0）は公開元の申告で、data_ownerの確認は未決。
- 転移ではaugmentationを使わない。CNNの左右反転が妥当かは、商品の左右非対称（ボタンの向き等）を考えると仮定である。
- interlaceのPNGと、IHDR・IDAT・IEND以外のchunk（ancillaryを含む）を持つPNGは受け付けない。他の道具が`gAMA`・`pHYs`・`tEXt`等を付けた正当な画像も`InvalidInput`になる（信頼側のbuilderは同じ規則で作る必要がある）。
- スレッド数を戻すlockはこのadapterのtorch呼出しだけを直列にする。同じprocessの別のコードが並行して`torch.set_num_threads`を呼ぶことは防げない。
- devの値は探索値で、受入評価（G02/G04）ではない。評価閾値（`min_improvement`等）は未決（evaluation_owner、G01）。
- MPSは使っていない。
- liteの学習標本は2,000件で、standard/extendedの規模（10,000件・3 epoch等）は未実行。

## 実測（2026-11-15、実データ、devのみ）

レビュー指摘の修正後のcode（`vision-mobilenet/2`、局所generatorでの初期化、共有moduleを含むdeps）で再実行した値。`/usr/bin/time -l uv run --frozen factory pipeline run --case vision`（終了コード0、`train`と`predict_dev`を実行し`validate`・`split`・`features`はcache hit、runnerの`wall_seconds` 237.8秒、`time`のreal 238.6秒、最大RSS 861,306,880 bytes ≈ 821 MiB。最大のprocessは`train`で、`train.json`の`peak_rss_mib` 821.4と一致。MLflowはSQLite直結）。他の実装役の作業と並行する高負荷のMacで測った。直後の再実行は5工程すべてcache hit（`ran: []`、0.78秒）。

- 学習標本：train 54,000件からクラスごとに200件、計2,000件（trainの最大/最小比1.0、均衡）。3モデルで同じsubset。dev 6,000件（各クラス600件）。公式test（acceptance）は読んでいない。
- 基準`linear-pixels`：dev macro-F1 0.8149、accuracy 0.8143。lbfgsは`max_iter=200`で**収束しなかった**（`converged: false`を記録）。
- `small-cnn`（1 epoch、32 step）：dev macro-F1 0.6387、accuracy 0.6528。
- `mobilenetv3-transfer`（revision `76b303ec28c466e9df37f4745dfb7aef20ab87ae`、license apache-2.0、学習可能なbackbone parameter 0、head 960 step）：dev macro-F1 0.8663、accuracy 0.8665。学習工程の壁時計150.4秒（大半はsubsetとdevのbackbone特徴の計算）。
- クラス別recall（クラス0〜9）：基準 0.778/0.953/0.692/0.792/0.730/0.863/0.592/0.893/0.908/0.942、CNN 0.750/0.968/0.267/0.358/0.675/0.712/0.413/0.773/0.723/0.888、転移 0.863/0.970/0.800/0.852/0.770/0.922/0.635/0.948/0.980/0.925。
- `predict_dev`（別process）が3モデルのdevの確率を学習時のdigestどおりに再現した（不一致なら工程が失敗する）。

修正前の版（cropなしの224 resize、`torch.manual_seed`による初期化）の同じ実行では、CNN 0.6851・転移 0.8690（macro-F1）だった。CNNの差は初期化とshuffleの乱数列が変わったことによる（1 epochのCNNは乱数列に敏感で、この差を性能差と読まない）。転移の差は前処理の変更による。どちらもdevでの探索値で、受入評価・統計的比較（G01/G02）ではない。liteの1 epochのCNNは基準より低く、仮説「同じsubsetで基準を上回る」はこの値では支持されていない。転移headの値は基準より高いが、CIも評価閾値もまだない（evaluation_owner、G01）。実データでの候補の固定は行っていない（request id・予算予約を持つ実行経路がまだないため、テストの一時projectでだけ固定した）。

測定（設計判断の根拠、同じMac・高負荷時）：MobileNetV3-Smallの224 px推論は、1枚ずつで約73 ms/枚、64枚batchで約24 ms/枚、8枚の固定chunkで約27 ms/枚。

## 検証

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_vision.py -n 4
```

`tests/integration/test_vision.py`（U05-S1〜S9）：

- S1：不正なPNG 35種（切詰め、非PNG、IHDRの巨大寸法（CRC不正・正当の両方）、28×28以外、RGB・RGBA・灰色＋alpha・palette・16bit・1bit、interlace、10 MBの展開爆弾、短い・切れた・余りのあるstream、不正なfilter、CRC不正、IEND後のdata、IENDなし、PLTE・tRNS・未知のcritical chunk、16 KiB超、**16 KiB以下でancillary chunkを持つもの10種**（APNGの`acTL`＋`fcTL`・`fcTL`だけ・`fdAT`、1 MiBへ展開する`zTXt`×14・`iTXt`・`iCCP`、`tEXt`・`gAMA`・`pHYs`・`sRGB`））を、画素の復元（`unfilter`のspy）にもPillow（spy）にも届かせず、展開を1枚分に抑えて（tracemallocのpeak）拒否すること。長すぎるbase64を復号前に拒否し、`data:`接頭辞・改行・不正なpadding・非ASCIIを拒否すること。3つのPredictorがrecord番号とfieldで拒否し、正しいrecordを巻き込まず、入力を変えず、値を引用しないこと。正規化：`validate`が生のuint8を返すこと、線形・CNNのmean/stdが**lite標本（270件中150件）だけ**から（train全体やdevを含めると違う値）、転移の変換が資産の`config.json`（resize 256・center crop 224・mean/std）と一致すること、adapterを使わずに再計算した確率と一致し、正規化を外す・cropを省くと一致しないこと、前処理を変えた束をmanifest・transformを整合させても拒否すること。
- S2：乱数の不均衡label 60通りでの選択の性質（件数、各クラス1件以上、比例、fileの順序に依存せずseedには依存）。不均衡なtrain（クラス3だけ7件）とsize 100で学習し、不均衡の記録（train.json・MLflow）、subsetがtrainの部分集合で比例すること、2モデルで同じsubset、augmentationが受け取る画像がsubsetの100件×epochだけで一部を実際に反転すること、dev予測とPredictorでは呼ばれないこと、クラスが欠けると止まること。
- S3：3モデルが同じsubset、loaderが実験契約と一致、束の`backbone.safetensors`が資産と同じdigest・同じtensor（凍結）、classifierだけを除いたこと、revision（source URL）・license・重みとconfigのdigest・manifest digest（文書storeから引ける）・transformのdigestが候補とMLflowに残ること、224 px・3 channel。改変した重み・revisionのないURL・manifestのない資産の拒否。
- S4：dev報告をdev予測fileとdev正解からscikit-learnで再計算した値と一致し（macro-F1・accuracy・クラス別recall・confusion matrix）、MLflowと一致すること。trainとdevに公式testの行がないこと。`.factory/operator`を読めなくし、audit hookで開いたfileを記録しても学習が同じartifactを作り、operator配下を開かないこと。公式testの行が混じると止まること。信頼側のdev入力の結合。未定義の指標がinconclusive。
- S5：読み戻して再保存すると同じbytes、`predict_dev`の確率が学習時のdigestと一致、1件ずつ・逆順・3件ずつの予測が全件の予測と一致、別processで同じ束をloadして同じ値、**copyした projectで3モデルを学習し直すと全artifactがbyte単位で同じ・同じtrial key・既存runの再利用**、digestが違えば`predict_dev`が失敗すること。
- S6：実DVCで5工程、3 runのparam・metric・dataset・artifact digest・signature、予測fileの列と型、2回目は全工程cache hitでrunが増えないこと、trainのdepsにbackboneのfileが入ること。
- S7：束のschemaが`interfaces/cases.py`とbyte単位で同一、`verify_candidate(data=True)`、registry version、`resolve_loader`とS01の`load_predictor`、出力のfield順と型（int・float）・確率の和・argmax、壊した束・別case・別model idの拒否。builderで作ったrequestの予測がdev予測fileと完全に一致し、PNGを手で解いた画素（IDATをzlibで展開、全行filter 0）とPillowで解いた画素が元の画像と同じであること。
- S8：S01のworkerでonline推論し（予測が手元のPredictorと一致、不正なPNGは422）、S02の記録（request `ok`、record数のevent、`feature_summary`は空）に画像のbase64・画素・markerがないこと、S03のbatchが同じ値を出し、不正行はfailed row（`image_png`、`invalid_input`）になること。
- S9：`run_smoke`が3モデルを縦断し、`mlops_factory.testing.vision.run_smoke`が`make smoke CASE=vision`の入口であること。

レビュー指摘の回帰検査（2026-11-15、同じfile）：

- `test_png_reader_reconstructs_every_filter_type`：filter 0〜4を全行・行ごとに混ぜてテスト側で符号化した画像（実画像・乱数・gradient）を自前の復元が元どおりに戻し、Pillowも同じ画素を返すこと。IDATを3 chunkへ分けても同じ。Pillowが`optimize`の有無で選ぶfilterでも同じ。
- `test_apng_and_ancillary_chunks_are_refused_by_the_predictor`：dev 30枚それぞれにancillary 10種を付けたrecordを、Predictorがindex 1・`image_png`で拒否すること。`zTXt`×14のPNG 256件のbatchを、展開せず（peak 16 MiB未満。展開すれば1件14 MiB）拒否すること。
- `test_bundled_backbone_is_tied_to_its_lineage`：backboneの重みを差し替え、manifestの項目→`inference_config`→backbone transform→`config/model.json`と順に整合させても、各段でloadを拒否し、最後はheadのmetadataで拒否すること。元の束は同じ予測を返すこと。
- `test_scoring_leaves_process_state_unchanged`：呼出し側のスレッド数3・globalのRNG状態・環境変数・deterministicの設定が、3モデルの予測、CNNとheadの学習、束のloadの後も変わらないこと。予測はdev予測fileと一致し、2つのthreadで同時に予測しても同じ値になること。
- `test_stage_deps_cover_the_shared_modules`：train工程が使うmoduleを別processでimportして集め、値を左右しないもの（package `__init__`、契約の解析、型定義）以外がすべて`STAGE_DEPS["train"]`とdvc.yamlにあること。共有の`evaluation/metrics.py`を変えるとcode digestとtrial keyが変わること。
- `test_mobilenet_transform_follows_the_model_card`：`config.json`からresize 256・center crop 224・bicubic・mean/stdを作り、`crop_pct=1.0`なら224、center以外のcrop・bicubic以外の補間・`crop_pct=0`を拒否すること。

## 共有fileへの依頼

- `src/mlops_factory/pipelines/stage.py`の`stage_validate`：資産fileの基準directoryを`lineage.docs.data_base(paths, DataManifest)`で解決すれば、`model-*`資産（`.factory/models/<arch>/`）も`validate`で照合でき、visionの`PARAMS["assets"]`へ`model-mobilenetv3_small_100`を足せる（現状は`train`が照合している）。
