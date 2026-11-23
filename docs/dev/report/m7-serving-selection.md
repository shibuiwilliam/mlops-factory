# M7の推論backend選定表（V01）

2026-11-20。task V01（[ADR-0070](../adr/0070-tabular-models-and-serving-backends.md)、仕様[16-serving-backends](../../design/16-serving-backends.md)）。**この文書は新しい測定をしていない。** 数値は[m7-spike.md](m7-spike.md)（Z01）の行から写したものだけで、各セルに出所の行ID（`[S4-02]`）を付ける。出所の行が無い値、測っていない値は`not_measured`、試して失敗した値は`failed`（出所の行つき）と書く。`tests/unit/test_v01_backend_contract.py`が、すべての数値セルについて「その行が存在し、`measured`で、同じ数値である」ことを機械的に検査する。

## 1. 測定の条件と限界（spikeから）

- 合成データ・学習していない重み（CNN・推薦行列）での、速度・メモリ・ライブラリ間の一致の測定である。予測の品質ではない（spike「読み方と限界」、S4の導入）。
- 共有された1台のmachine（Apple M5 Max、RAM 128 GiB）の値。同じコマンドの再実行でbatch-1のp50が最大で約1.5倍ばらついた（S4-25）。spikeに従い、**約3倍以上の差だけ**を判断に使い、それ未満の差は採否の根拠にしない。
- 実Predictor経由の測定（S4-19）、学習済みの推薦因子での測定（S4-20）は`not_measured`。x86_64の実行は未測定（実機が無い）。
- スレッドは全て2。RSSは読込と実行の後のprocess単位の値。batch列は、表形式・CNN・推薦は1000件、MiniLMは32文のスループット。
- `sklearn`のnativeは、プロジェクトのhelper（`mlops_factory.skops_io`）経由のskops読込の値（S4-02など）。素の`import skops.io`はtorchを引き込みRSSが増える（S4-22〜S4-24）ため、比較の基準にしない。

## 2. 選定表（モデル族×候補ライブラリ）

`kind`は`candidate.v2`の`inference_backend.kind`（閉じた集合）。PyTorchはCNN・MiniLMだけの候補で、他の族の候補ではない（木・線形・boosterにPyTorchの推論は無い）。

| family | model | kind | library | batch-1 p50 | batch-1 p95 | batch throughput | RSS | agreement（最大絶対差） |
|---|---|---|---|---|---|---|---|---|
| sklearn_linear | LogisticRegression（StandardScaler付きPipeline） | sklearn | scikit-learn（skops） | 0.074 ms [S4-02] | 0.104 ms [S4-02] | 9.34M行/s [S4-02] | 194 MiB [S4-02] | 0.0 [S4-02] |
| sklearn_linear | LogisticRegression（StandardScaler付きPipeline） | onnxruntime | ONNX Runtime（skl2onnx） | 0.004 ms [S4-03] | 0.004 ms [S4-03] | 30.0M行/s [S4-03] | 58 MiB [S4-03] | 1.8e-07 [S4-03] |
| sklearn_tree | HistGradientBoosting | sklearn | scikit-learn（skops） | 0.327 ms [S4-04] | 0.761 ms [S4-04] | 751k行/s [S4-04] | 197 MiB [S4-04] | 0.0 [S4-04] |
| sklearn_tree | HistGradientBoosting | onnxruntime | ONNX Runtime（skl2onnx） | failed [S4-05] | failed [S4-05] | failed [S4-05] | failed [S4-05] | failed [S4-05] |
| sklearn_tree | IsolationForest（decision_function） | sklearn | scikit-learn（skops） | 1.544 ms [S4-06] | 1.683 ms [S4-06] | 230k行/s [S4-06] | 205 MiB [S4-06] | 0.0 [S4-06] |
| sklearn_tree | IsolationForest（decision_function） | onnxruntime | ONNX Runtime（skl2onnx） | 0.457 ms [S4-07] | 0.591 ms [S4-07] | 112k行/s [S4-07] | 75 MiB [S4-07] | 2.2e-07 [S4-07] |
| xgboost | XGBClassifier（`Booster.predict`、DMatrix） | xgboost | xgboost native | 0.071 ms [S4-08] | 0.102 ms [S4-08] | 1.89M行/s [S4-08] | 175 MiB [S4-08] | 0.0 [S4-08] |
| xgboost | XGBClassifier（`inplace_predict`） | xgboost | xgboost native | 0.033 ms [S4-09] | 0.057 ms [S4-09] | 2.18M行/s [S4-09] | 175 MiB [S4-09] | 0.0 [S4-09] |
| xgboost | XGBClassifier | onnxruntime | ONNX Runtime（onnxmltools） | 0.005 ms [S4-10] | 0.006 ms [S4-10] | 991k行/s [S4-10] | 62 MiB [S4-10] | 2.1e-07 [S4-10] |
| lightgbm | LGBMClassifier | lightgbm | lightgbm native | 0.023 ms [S4-11] | 0.070 ms [S4-11] | 388k行/s [S4-11] | 189 MiB [S4-11] | 0.0 [S4-11] |
| lightgbm | LGBMClassifier | onnxruntime | ONNX Runtime（onnxmltools） | 0.006 ms [S4-12] | 0.007 ms [S4-12] | 1.00M行/s [S4-12] | 64 MiB [S4-12] | 1.0e-07 [S4-12] |
| recommendation_matrix | 行列の内積＋上位10件（乱数の重み） | numpy | NumPy | 0.174 ms [S4-13] | 0.219 ms [S4-13] | 7.6k人/s [S4-13] | 344 MiB [S4-13] | 1.5e-05 [S4-13] |
| recommendation_matrix | 行列の内積＋上位10件（乱数の重み） | onnxruntime | ONNX Runtime（手組みのMatMul＋TopK） | 0.038 ms [S4-14] | 0.042 ms [S4-14] | 150k人/s [S4-14] | 159 MiB [S4-14] | 1.5e-05 [S4-14] |
| cnn | 小型CNN（1×28×28、乱数の重み） | torch | PyTorch CPU（safetensors） | 0.085 ms [S4-15] | 0.147 ms [S4-15] | 39.8k枚/s [S4-15] | 344 MiB [S4-15] | 0.0 [S4-15] |
| cnn | 小型CNN（1×28×28、乱数の重み） | onnxruntime | ONNX Runtime | 0.038 ms [S4-16] | 0.045 ms [S4-16] | 84.0k枚/s [S4-16] | 146 MiB [S4-16] | 3.8e-07 [S4-16] |
| minilm_embedding | all-MiniLM-L6-v2（tokenizer時間を除く） | torch | PyTorch（sentence-transformers） | 2.287 ms [S4-17] | 2.896 ms [S4-17] | 895文/s [S4-17] | 589 MiB [S4-17] | 1.3e-07 [S4-17] |
| minilm_embedding | all-MiniLM-L6-v2（tokenizer時間を除く） | onnxruntime | ONNX Runtime | 1.520 ms [S4-18] | 2.379 ms [S4-18] | 654文/s [S4-18] | 449 MiB [S4-18] | 2.1e-07 [S4-18] |
| tfidf_linear | TF-IDF＋LogisticRegression | sklearn | scikit-learn（skops） | not_measured | not_measured | not_measured | not_measured | not_measured |
| tfidf_linear | TF-IDF＋LogisticRegression | onnxruntime | ONNX Runtime | not_measured | not_measured | not_measured | not_measured | not_measured |

`tfidf_linear`の行は、spikeのS4が表形式のLogisticRegressionだけを測り、TF-IDF＋LogRegは測っていないため（S4-19が`not_measured`）、全て`not_measured`。`not_measured`のセルを根拠に採用は決めない（3章）。

## 3. 族ごとの決定

`default`は、**新しい候補**が既定で使うbackend（`registry.DEFAULT_KIND`と一致することを検査する）。`optional`は、registryに許可するが、候補ごとにparity検査と人の確認を経て選ぶbackend。M5で固定した`candidate.v1`は、記録が無く`legacy`のまま変わらない。**測定していない族のdefaultは`legacy`**（新しいbackendを採用しない）。この表の本文には数値を書かない（数値は2章の表の出所つきセルだけ）。

`区分`は、各決定が何に基づくかを分ける。`measured`＝測定した結果が決定を強いる（出所の行を「根拠の行」に示す）。`design judgement`＝測定は選択肢の差を示したが、採否は設計上の判断で決めた（測定値そのものが決めたのではない）。`not_measured`＝測定が無く、現状維持。

| family | default | optional | 制約・拒否 | 根拠の行 | 区分 | 採用の理由と危険 |
|---|---|---|---|---|---|---|
| sklearn_linear | `sklearn` | `onnxruntime` | onnxruntimeはarm64のみ。**LogisticRegressionに限る**（測ったのはそれだけ）。モデル名の無いonnxruntimeの要求は`model_required`で拒否 | S4-02、S4-03、S4-22、S2-02、S2-05、S5-02、S2-20 | default: design judgement／onnxruntimeの許可範囲: measured（S4-03） | nativeは既に1リクエスト内で無視できる遅延（S4-02）で、ONNXはbatch-1とRSSで大きく勝つ（S4-03）が、(1) 変換結果はnativeとbit一致せず予測digestが変わる、(2) onnxruntimeを記録した候補はx86_64でロードできない（wheelが無い）、(3) 変換にskl2onnx（importが重い、S2-20）が要る。**ONNX一律にはしない**。遅延かRSSが実際に不足したと測定で分かってから、候補単位で選ぶ |
| sklearn_tree | `sklearn` | `onnxruntime`（IsolationForestのみ） | **HistGradientBoostingのONNXは拒否**（変換が失敗。`REFUSED_MODELS`）。onnxruntimeはIsolationForestに限り、モデル名が無い要求は`model_required`で拒否（HGBが紛れ込まない）。arm64のみ | S4-04、S4-05、S2-41、S4-06、S4-07、S2-05 | HGBのnative固定: measured（S4-05、S2-41がfailed）／default: design judgement | HGBはnativeしか選べない。IsolationForestはbatch-1ではONNXが速いが、大batchはnativeが速い（S4-06、S4-07）ので、用途（オンライン単件かバッチか）で割れ、既定は変えない。一致はどちらも許容内 |
| xgboost | `xgboost` | `onnxruntime` | nativeはtorchを一度もimportしないprocessだけ（保守的な規則。3.1）。nativeはHomebrewのlibompが必須。onnxruntimeはarm64のみ | S4-08、S4-09、S4-10、S2-33、S2-34、S2-35、S2-47、S2-52、S2-11、S2-38、S2-05 | default: design judgement／torch非同居: measured（fitのみ）の上の保守的な規則 | nativeの`inplace_predict`は既に十分速い（S4-09）。nativeを既定にするのは、bit一致のdigest、x86_64での動作、変換工程が無いこと。危険：torchの後にfitするとprocessが落ちる（S2-33、S2-35）。読込・推論は未測定なので、`guard_process`が全ての操作を拒否する。この制約をservingの構成が守れない場合に限り、torchと同居できるONNX（S4-10、S2-38）を候補にする |
| lightgbm | `lightgbm` | `onnxruntime` | xgboostと同じ（torch非同居は保守的な規則、libomp必須、onnxruntimeはarm64のみ） | S4-11、S4-12、S2-34、S2-12、S2-35、S2-05 | default: design judgement／torch非同居: measured（fitのみ）の上の保守的な規則 | spikeはONNXを推奨した（batch-1・batchとも速くRSSも小さい。S4-11、S4-12）が、nativeも既に速く、bit一致・x86_64・変換工程無しの理由でnativeを既定にする。ONNXは、libompの導入やtorch非同居の制約が運用上重いと分かった場合の選択肢で、変換にonnxmltoolsを使う |
| recommendation_matrix | `numpy` | `onnxruntime` | onnxruntimeはarm64のみ | S4-13、S4-14、S4-19、S4-20 | default: design judgement（学習済み因子での測定が無い。S4-20） | ONNXのbatchの差は全族で最大（S4-13、S4-14）だが、**重みは学習していない乱数**で、graphは手組み、実Predictor経由は未測定（S4-19、S4-20）。現行の行列演算を維持する。学習済み因子とPredictor経由で測り直して差が残るときに再検討する |
| cnn | `torch` | `onnxruntime` | onnxruntimeはarm64のみ。変換は従来のexporter（非推奨の警告つき、S4-16の備考） | S4-15、S4-16、S4-19、S2-05 | default: design judgement（ONNXの優位は測定済みだが、重みは乱数・実Predictor未測定） | ONNXは遅延・スループット・RSSで勝つが、差は判断に使える大きさではなく、重みは乱数、実Predictor経由は未測定（S4-19）。V03が実Predictorで測り、custom op・外部data・pickleの拒否とparityを確認した上で決める。それまでPyTorch（safetensors） |
| minilm_embedding | `torch` | `onnxruntime` | onnxruntimeはarm64のみ | S4-17、S4-18、S4-19 | default: measured（差が共有機械のばらつきの範囲。S4-25） | ONNXはbatch-1だけ速く、32文のbatchでは遅く、差は共有機械のばらつきの範囲に近い（S4-17、S4-18、S4-25）。RSSの減少は大きくない。PyTorchのまま。静かな機械・実Predictorでの測り直しはV03 |
| tfidf_linear | `legacy` | - | 測定が無いのでonnxruntimeも`sklearn`のbackendも許可しない | S4-19 | not_measured | 測定していないので採用を決めない。現行の経路（legacy）のまま。V03が測ってからregistryと2章を更新する |

### 3.1 全族に共通の制約

- **boosterとtorch**：測定したのは、**torchをimportした後のbooster（xgboost・lightgbm）のfit（学習）がprocessを落とすこと**だけ（S2-33、S2-34、S2-47〜S2-52）。**torchの後の読込・推論は測っていない。** そのため規則は測定より広い保守的なもので、「boosterはtorchを一度もimportしないprocessで動かす」。`registry.guard_process`が、torchがimport済みのprocessでの`xgboost`・`lightgbm`を`BackendUnavailable`で拒否する。torchは作成の後にimportされ得るので、V02の実装は**load・warmup・predictの各々で`guard_process`を呼ぶ**（`create_backend`が返す`GuardedBackend`がそれを行う）。skopsはhelper経由でだけimportする（S2-35、S2-45〜S2-47）。**boosterを先に使ってからtorchを使う並び（S2-36）は動いたが、import順に依存する回避で、契約にしない。**
- **onnxruntimeはarm64だけ**：macOSのx86_64 wheelが1.23.2より後に無い（S2-02、S2-05、S5-02）。x86_64はnativeのまま。`registry.check_host`が拒否する。onnxruntimeを記録した候補は、x86_64のhostではロードできない。
- **変換の義務**：ONNXを採る候補は、変換元との最大絶対差を`assert_parity`で検査し、許容を超えたら拒否する。custom op・外部data・pickleは拒否する（V03-S3）。
- **記録と再検査**：候補は`inference_backend`（kind・library・version・format）を記録し、ロードしたbackendと1つでも違えば`BackendMismatch`で拒否する（生の文字列の比較。空白の除去や版の正規化はしない）。未登録のkind・module pathは`UnknownBackend`。
- **factoryの登録**：factoryは`mlops_factory/backends/`内のファイルにある関数だけが登録でき、`__module__`は信用しない（偽造を拒否する）。候補のデータからは登録できない。

### 3.2 nativeを既定にするのは設計判断である

spikeはLogisticRegression・IsolationForest・XGBoost・LightGBM・推薦の行列・CNNで、ONNX Runtimeの遅延またはRSSの優位を**測定した**（2章）。それでもnativeを既定にするのは、測定が決めたのではなく**設計判断**である。理由は、(1) 変換結果はnativeとbit一致せず（2章のagreement）、予測digestの同一性を前提にする検査（M01-S2など）が使えなくなる、(2) x86_64のmacOS wheelが1.23.2より後に無く（S2-05）、onnxruntimeを記録した候補はx86_64で動かない、(3) 変換の工程と依存（skl2onnx・onnxmltools）が増える、(4) 変換のたびにparity許容を決めて検査する負担が増える。これらの重みづけは人が見直してよい。見直す入口は、遅延またはRSSが実際に不足したと測定で分かったとき。

## 4. serving frameworkの採否（**測定していない。設計上の判断**）

BentoML・MLServer・Triton・Ray Serve・TorchServe・KServeは、**インストールも測定もしていない**。下の却下理由は、このprojectの制約から導いた**設計判断**であり、各frameworkの性能や機能の測定結果ではない。各frameworkの仕様は、このtaskでは一次資料で確認していない。

| framework | 採否 | 却下の理由（このprojectの制約から） | 測定 |
|---|---|---|---|
| BentoML | 採らない | 独自のserviceのruntimeとHTTP層を持ち込み、既存のFastAPI router・release選択・Blue/Green・A/Bと責務が重なる。推論記録をdurable化してから応答する規則（07-serving）と、起動モデル最大2の管理を、frameworkの内側へ二重に実装することになる | not_measured |
| MLServer | 採らない | 独自のREST・gRPCサーバを足し、routerと重複する。1台のMacのloopbackでは、別のサーバprocessのRSSと起動の管理が増える | not_measured |
| Triton | 採らない | 別のサーバprocessとmodel repositoryが要り、単一Macの資源（lite、Factory RSS合計の目標）と、起動モデル最大2の規則に対して過剰。routerのrelease・割付・durable記録を迂回する | not_measured |
| Ray Serve | 採らない | Rayのprocess群（head・worker）が増え、liteのRSS目標に対して重い見込み。routerとBlue/Greenに重なり、「学習は同時1件、起動モデルは最大2」を保つ管理が二重になる | not_measured |
| TorchServe | 採らない | PyTorchのモデルだけが対象で、表形式（sklearn・xgboost・lightgbm）と推薦を覆えない。別のserver processが要り、routerと重なる | not_measured |
| KServe | 採らない | Kubernetesを前提とする。このprojectはKubernetes等を使わない（03-stack） | not_measured |

- 共通の却下の軸：(1) 単一Mac・loopback、(2) 既存のrouter・Blue/Green・A/Bとの責務の重複、(3) 推論記録をdurable化してから応答（不能なら503）する規則をframeworkの外に置けないこと、(4) 起動モデル最大2と、追加のprocess・RSS。
- **採るには人の決定が要る**（ADR-0070）。再検討の入口は、routerを経由せず複数ホストへ広げる要件が出た場合など、上の軸が変わったとき。その場合は、上の却下理由ではなく、そのframeworkを同じ条件で測った値で決める。

## 5. この文書とコードの対応

- `src/mlops_factory/backends/registry.py`：`ALLOWED_KINDS`（3章の許可）、`DEFAULT_KIND`（3章のdefault）、`REFUSED_MODELS`・`check_host`・`check_process`（3.1）、`check_matches`・`BackendInfo`・`InferenceBackend`・`assert_parity`（契約）。
- 実装はV02（sklearn・xgboost・lightgbm・numpy）とV03（torch・onnxruntime）。このtaskは契約・registry・選定表だけを作り、実backendは作らない。
