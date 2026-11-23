# V03: PyTorch対ONNX Runtime、実重みでの測定

2026-11-21。task V03。**重みは実物**：M5で凍結したsmall-cnn（`candidate af6038c1...`、model.safetensors）、凍結したMiniLM encoder（`candidate 83ae9d58...`、all-MiniLM-L6-v2 revision 1110a243...）、`.factory/work/vision/model/mobilenet`で学習済みのhead + 取得済みbackbone（凍結候補ではない作業領域のファイル。読取りのみ）。**入力は合成**（乱数の画像・無害な単語列）で、実画像・実SMSは使っていない。したがって一致（agreement）は「実重み×合成入力」の値であり、実データ分布での一致ではない。

## 条件

- 共有された1台のmachine（Apple M5 Max）、測定中のload average 約10–12（18 core）。ばらつきが大きいので、spike・選定表（m7-serving-selection.md 1章）の規則「約3倍以上の差だけを判断に使う」を適用した。
- profile `lite`（スレッド上限2）。CNN・MobileNetは2スレッド（M5の`torch_threads`）、MiniLMは1スレッド（旧encoderの規則）。ONNX RuntimeはCPU provider、`intra_op_num_threads`は同じ値。
- 各（モデル×backend）を**新しいprocessで3回**。batch-1は30回のwarm-upの後に300回、p50・p95は3回の中央値。batch-32は32件（CNN・MobileNet：画像32枚、MiniLM：32文＝1文ずつ32回のforward）の件/秒。RSSは`psutil`のprocess RSS（load＋warmupの後）。
- 測るのはbackendの`predict`（モデル部分）。前処理（PNG復号・正規化・tokenizer）とsoftmaxは含まない。Predictor経由・実M5 v2候補での測定は、v2のvision・nlp候補がまだ存在しないため`not_measured`。
- ONNXへの変換：small-cnnは`torch_backend.export_small_cnn`（標準op 5種を直接書く。`onnx`パッケージ不要）、MobileNetとMiniLMは`torch.onnx.export(dynamo=False, opset=17)`（**`onnx`パッケージが要る。ロック済みの依存ではない**。測定時はscratchの`onnx 1.23.2`をPYTHONPATHに足した。ロックされた環境では`ConversionUnavailable`）。従来のexporterは「将来削除される」警告つき。

## 測定表

| id | モデル（重み） | backend | batch-1 p50 | p95 | batch-32 | RSS | 備考 |
|---|---|---|---|---|---|---|---|
| V03-M01 | small-cnn（凍結M5） | torch | 0.584 ms | 0.728 ms | 13.7k枚/s | 213 MiB | measured |
| V03-M02 | 同 | onnxruntime | 0.157 ms | 0.197 ms | 49.0k枚/s | 74 MiB | measured。torchは未import |
| V03-M03 | mobilenetv3-transfer（実backbone＋学習済みhead） | torch | 79.4 ms | 115 ms | 111 枚/s | 432 MiB | measured |
| V03-M04 | 同 | onnxruntime | 18.5 ms | 23.7 ms | 423 枚/s | 156 MiB | measured。torchは未import（backend単体） |
| V03-M05 | minilm（凍結M5のencoder） | torch | 3.42 ms | 5.15 ms | 310文/s | 636 MiB | measured |
| V03-M06 | 同 | onnxruntime | 3.43 ms | 4.01 ms | 306文/s | 339 MiB | measured。torchは未import |

比（torch/onnx）：small-cnn p50 3.7倍・batch 3.6倍・RSS 2.9倍。MobileNet p50 4.3倍・batch 3.8倍・RSS 2.8倍。MiniLM p50 1.0倍・batch 1.0倍・RSS 1.9倍。small-cnnのp50は最悪の組合せ（torch最小0.584、onnx最大0.196）で3.0倍。

コマンド（いずれもexit 0）：`m_bench.py ROOT ART MODEL BACKEND`（このディレクトリ、18回。ARTは`m_prep.py`が作る作業ディレクトリ）。出力は`bench.jsonl`。

## 変換前後の一致（実重み、合成入力）

| id | モデル | n | 最大絶対差 | 許容（定義） | label一致 | ONNXサイズ | 備考 |
|---|---|---|---|---|---|---|---|
| V03-M07 | small-cnn | 256枚 | 3.8e-06（logit） | 1e-4 | 100% | 82,607 B | measured |
| V03-M08 | mobilenetv3-transfer | 64枚 | 1.7e-05（logit） | 1e-4 | 100% | 6.1 MB | measured |
| V03-M09 | minilm | 64文（最大T=81 token） | 2.0e-07（embedding）、1.6e-07（凍結headのspam score） | 1e-5 | 100%（凍結閾値） | 90.4 MB | measured |

許容は、case契約にbackend間一致の許容が無い（`contracts/`・`cases/vision`・`cases/nlp`・`interfaces`を検索）ため、`torch_backend.PARITY_ATOL`に明示的に定義した：cnn 1e-4、minilm_embedding 1e-5。根拠はspike（S4-16・S4-18）のfloat32のずれ（約1e-7）に約100倍の余裕。実重みでの値（上表）はいずれも許容の1/25以下。変換のたびに`check_conversion`が許容とlabel一致を検査し、超えたら`ParityError`。コマンド：`m_prep.py`（exit 0）、出力は`prep.json`。

## 採否（測定値だけから）

規則（task指示）：ONNXを**既定**にするのは、(1) 一致が許容内、(2) 遅延・スループット・RSSの利得が実質的（選定表の規則で約3倍以上）、(3) servingでtorchが要らない、の全てを満たすときだけ。それ以外はtorchが既定でONNXは任意。

| registry family | モデル | (1)一致 | (2)利得≥3倍 | (3)torch不要 | 判定 |
|---|---|---|---|---|---|
| cnn | small-cnn | 満たす | 満たす（p50 3.7倍、batch 3.6倍。RSSは2.9倍で境界） | 満たす（Predictor全体を新processで実行し、torch・timm・transformersを一度もimportしない） | 単独では既定の条件を満たす |
| cnn | mobilenetv3-transfer | 満たす | 満たす | **満たさない**：前処理（bicubic resize）がtorchの仕事で、Predictorがtorchをimportする。vision Predictorはonnxruntime＋mobilenetを理由つきで拒否する | 既定にしない |
| minilm_embedding | minilm | 満たす | **満たさない**（p50 1.0倍、batch 1.0倍、RSS 1.9倍） | 満たす | 既定にしない |

**決定**：family `cnn`（small-cnn＋MobileNet）の既定は**torchのまま**、`minilm_embedding`も**torchのまま**。ONNX Runtimeは両familyで**任意**（候補ごとに明示的に記録する）。registryは変更不要（`DEFAULT_KIND`・`ALLOWED_KINDS`は既に一致。`ONNX_MODELS`は狭めない）。`tfidf_linear`は測っていないのでlegacyのまま。

測定が示した**未決の選択肢**：small-cnnだけは3条件を満たす。familyの既定はMobileNetが含まれる限りONNXにできない。**registryのfamilyを`small_cnn`と`mobilenet`に分け、`small_cnn`の既定をonnxruntimeにする**かどうかは、人の判断（V01の選定表の更新を伴う。arm64限定・bit一致の喪失・変換工程の追加という、V01が挙げた判断理由も同時に見直す）。この測定は、その判断の材料であり、決定ではない。

## 限界

- 実重み×合成入力であり、実データでの一致ではない。許容内の一致は、合成入力でのlabel一致100%で、実データのラベル一致を主張しない。
- 実M5候補のv2版（`inference_backend`つき）は存在しないので、Predictor経由の実候補測定は`not_measured`。backend単体の測定。
- 共有machine（load average約10–12）。MiniLMのp50の差（1.0倍）は雑音の範囲、small-cnnの3.7倍もspikeの「約1.5倍のばらつき」を考えると境界に近い。
- x86_64は未測定（onnxruntimeはarm64のみ）。MPSは使っていない（CPUのみ）。
- MobileNet・MiniLMの変換に必要な`onnx`パッケージはロックされていない。ONNXを採る場合、ビルド用のgroupとして足すのは人の判断（pyproject・lockは共有ファイル）。従来のexporterは削除予定なので、版の固定が要る。
